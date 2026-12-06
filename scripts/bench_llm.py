#!/usr/bin/env python3
"""Local LLM wall-clock benchmark for Keystone engines (llama-server or ninfer-serve).

Talks to an already running OpenAI-compatible server (direct port or the Berth gateway) and
reports, per case: time to first token, time to first content token, total wall clock,
prefill and decode tok/s from the server's own ``timings``, and draft acceptance.

    scripts/bench_llm.py --url http://127.0.0.1:8082 --model keystone-ninfer
    scripts/bench_llm.py --url http://127.0.0.1:9799 --api-key-file ~/.config/berth/api.key \\
        --model rvn-iq4_xs-mtp --image ref.png --video clip.mp4 --repeat 2 --json out.json

Nothing is sent anywhere but --url. Prompts are fixed, synthetic and printed with --show.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import statistics
import sys
import time
import urllib.request
from pathlib import Path

SYSTEM = ("You are a concise film director's assistant. Write vivid, concrete shot descriptions "
          "for a text-to-video model: subject, action, camera, lighting, palette, sound.")
TEXT_PROMPT = ("Write a single 120-word prompt for an 8 second shot: a lighthouse keeper climbs a spiral "
               "staircase during a storm, lantern in hand, camera following from below.")
REWRITE_PROMPT = ("Rewrite this prompt keeping every detail but changing the time of day to golden hour "
                  "and the camera to a slow dolly-in:\n\n" + TEXT_PROMPT * 3)


def _data_uri(path: Path, default_mime: str) -> str:
    mime = mimetypes.guess_type(path.name)[0] or default_mime
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_cases(args: argparse.Namespace) -> list[tuple[str, list[dict]]]:
    cases = [
        ("text", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TEXT_PROMPT}]),
        ("rewrite", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": REWRITE_PROMPT}]),
    ]
    if args.image:
        cases.append(("image", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_uri(Path(args.image), "image/png")}},
            {"type": "text", "text": "Write a 100-word video prompt that animates this picture."}]}]))
    if args.video:
        cases.append(("video", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": _data_uri(Path(args.video), "video/mp4")}},
            {"type": "text", "text": "Describe the motion in this clip, then write a 100-word prompt that continues it."}]}]))
    return cases


def run_case(args: argparse.Namespace, messages: list[dict]) -> dict:
    payload = {"model": args.model, "messages": messages, "stream": True, "max_tokens": args.max_tokens,
               "temperature": 0.6, "top_p": 0.9, "stream_options": {"include_usage": True}}
    if args.engine == "ninfer":
        payload["reasoning_effort"] = args.reasoning
    else:
        payload["chat_template_kwargs"] = {"reasoning_strength": args.reasoning}
    headers = {"Content-Type": "application/json"}
    if args.api_key_file:
        headers["Authorization"] = "Bearer " + Path(args.api_key_file).expanduser().read_text().strip()
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers, method="POST")
    t0 = time.monotonic()
    first_tok = first_content = None
    timings: dict = {}
    usage: dict = {}
    n_content = n_reason = 0
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                r, c = d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or ""
                if (r or c) and first_tok is None:
                    first_tok = time.monotonic() - t0
                if c and first_content is None:
                    first_content = time.monotonic() - t0
                n_reason += bool(r)
                n_content += bool(c)
    wall = time.monotonic() - t0
    dn, da = timings.get("draft_n"), timings.get("draft_n_accepted")
    return {
        "wall_s": round(wall, 3),
        "ttft_s": round(first_tok, 3) if first_tok is not None else None,
        "first_content_s": round(first_content, 3) if first_content is not None else None,
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
        "cached_tokens": timings.get("cache_n"),
        "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n"),
        "prefill_tok_s": round(float(timings["prompt_per_second"]), 1) if timings.get("prompt_per_second") else None,
        "decode_tok_s": round(float(timings["predicted_per_second"]), 1) if timings.get("predicted_per_second") else None,
        "draft_accept": round(da / dn, 3) if dn else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="server base URL (no /v1)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=("ninfer", "llamacpp"), default="ninfer")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--reasoning", default="none", help="reasoning effort (none keeps runs comparable)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=2, help="runs per case (the 2nd shows prefix-cache reuse)")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--json", default="", help="also write results here")
    ap.add_argument("--show", action="store_true", help="print the prompts and exit")
    args = ap.parse_args()
    cases = build_cases(args)
    if args.show:
        for name, msgs in cases:
            print(f"--- {name}\n{json.dumps(msgs, indent=1)[:2000]}")
        return 0
    results: dict[str, list[dict]] = {}
    print(f"{'case':8} {'run':>3} {'wall':>7} {'ttft':>6} {'prompt':>7} {'cached':>6} {'pp t/s':>8} {'tg t/s':>7} {'accept':>6}")
    for name, msgs in cases:
        for i in range(args.repeat):
            r = run_case(args, msgs)
            results.setdefault(name, []).append(r)
            fmt = lambda v, s="": "-" if v is None else f"{v}{s}"  # noqa: E731
            print(f"{name:8} {i + 1:>3} {fmt(r['wall_s'], 's'):>7} {fmt(r['ttft_s'], 's'):>6} "
                  f"{fmt(r['prompt_tokens']):>7} {fmt(r['cached_tokens']):>6} {fmt(r['prefill_tok_s']):>8} "
                  f"{fmt(r['decode_tok_s']):>7} {fmt(r['draft_accept']):>6}", flush=True)
    dec = [r["decode_tok_s"] for rs in results.values() for r in rs if r["decode_tok_s"]]
    if dec:
        print(f"median decode: {statistics.median(dec):.1f} tok/s")
    if args.json:
        Path(args.json).write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "api_key_file"},
                                               "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
