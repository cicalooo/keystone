"""Hugging Face Hub recipe catalog, live search, repo weight inspection, and VRAM fit helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import aiohttp

HF_API_BASE = "https://huggingface.co/api"
HF_WEB_BASE = "https://huggingface.co"
RECIPES_FILE = Path(__file__).resolve().parent / "hf_recipes.json"
WEIGHT_EXTS = (".safetensors", ".gguf")

_CATEGORY_QUERIES: dict[str, dict[str, Any]] = {
    "all": {"search": "", "filter": ""},
    "video": {"search": "minimax h3 video", "filter": ""},
    "image": {"search": "krea 2", "filter": ""},
    "lora": {"search": "krea2 lora", "filter": "lora"},
    "clip_vae": {"search": "qwen3vl vae", "filter": ""},
    "llm_gguf": {"search": "gguf qwen3 vl", "filter": "gguf"},
}


def compute_vram_fit(est_gib: float, gpu_vram_gib: float) -> dict[str, Any]:
    gpu = max(1.0, float(gpu_vram_gib or 24.0))
    need = max(0.0, float(est_gib or 0.0))
    if need <= gpu * 0.80:
        status = "fits"
        label = f"Fits {gpu:.0f} GB"
    elif need <= gpu * 1.02:
        status = "tight"
        label = f"Tight on {gpu:.0f} GB"
    else:
        status = "exceeds"
        label = f"Exceeds {gpu:.0f} GB"
    return {"status": status, "label": label, "est_gib": round(need, 2), "gpu_gib": round(gpu, 1)}


def _installed_lookup(discovered: dict[str, Any]) -> dict[str, set[str]]:
    def _basenames(items: list[str] | None) -> set[str]:
        out: set[str] = set()
        for it in items or []:
            out.add(str(it))
            out.add(Path(str(it)).name)
        return out

    return {
        "diffusion_models": _basenames(discovered.get("all_unets")),
        "text_encoders": _basenames(discovered.get("text_encoders")),
        "vae": _basenames(discovered.get("vaes")),
        "vae_approx": _basenames(discovered.get("tae_decoders")),
        "loras": _basenames(discovered.get("loras")),
        "llm": _basenames(discovered.get("llms_gguf")) | _basenames(discovered.get("mmprojs")),
    }


def suggest_subdir_for_file(repo_path: str, repo_id: str = "") -> str:
    low = f"{repo_id}/{repo_path}".lower()
    name = Path(repo_path).name.lower()
    if name.endswith(".gguf"):
        return "llm"
    if "/loras/" in low or "lora" in name or "identity_edit" in name or "general_edit" in name:
        return "loras"
    if "/vae_approx/" in low or "tae" in name:
        return "vae_approx"
    if "/vae/" in low or "vae" in name:
        return "vae"
    if "/text_encoders/" in low or "/clip/" in low or "qwen3vl" in name or "text_encoder" in name or "clip" in name:
        return "text_encoders"
    return "diffusion_models"


def parse_hf_repo_input(raw: str) -> tuple[str, str | None]:
    """Parse 'owner/repo' or a full Hugging Face URL into (repo_id, optional_file_path)."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Repository ID or Hugging Face URL is required.")
    if text.startswith("http://") or text.startswith("https://"):
        parsed = urlparse(text)
        if "huggingface.co" not in (parsed.netloc or "").lower():
            raise ValueError("URL must point to huggingface.co.")
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError("Invalid Hugging Face repository URL.")
        repo_id = f"{parts[0]}/{parts[1]}"
        file_path = None
        if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
            file_path = "/".join(parts[4:])
        return repo_id, file_path
    m = re.match(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$", text)
    if not m:
        raise ValueError("Repository must be in 'owner/name' format or a huggingface.co URL.")
    return m.group(1), None


def build_hf_resolve_url(repo_id: str, repo_path: str, revision: str = "main") -> str:
    clean_repo = repo_id.strip("/")
    clean_path = "/".join(quote(seg, safe="") for seg in repo_path.lstrip("/").split("/"))
    return f"{HF_WEB_BASE}/{clean_repo}/resolve/{revision}/{clean_path}"


def load_curated_recipes(
    discovered: dict[str, Any] | None = None,
    gpu_vram_gib: float = 24.0,
) -> list[dict[str, Any]]:
    """Load curated HF recipes and annotate each file with companion reuse & VRAM fit."""
    if not RECIPES_FILE.is_file():
        return []
    raw = json.loads(RECIPES_FILE.read_text(encoding="utf-8"))
    recipes = list(raw.get("recipes") or [])
    installed = _installed_lookup(discovered or {})

    out: list[dict[str, Any]] = []
    for rec in recipes:
        item = dict(rec)
        files_out: list[dict[str, Any]] = []
        installed_count = 0
        req_total = 0
        req_installed = 0
        for f in rec.get("files") or []:
            f_copy = dict(f)
            subdir = str(f_copy.get("subdir") or "diffusion_models")
            fname = str(f_copy.get("filename") or Path(str(f_copy.get("repo_path") or "")).name)
            is_installed = fname in installed.get(subdir, set())
            f_copy["installed"] = is_installed
            f_copy["url"] = build_hf_resolve_url(str(rec.get("repo") or ""), str(f_copy.get("repo_path") or ""))
            if is_installed:
                installed_count += 1
            if f_copy.get("required"):
                req_total += 1
                if is_installed:
                    req_installed += 1
            files_out.append(f_copy)
        item["files"] = files_out
        item["installed_count"] = installed_count
        item["required_ready"] = req_total > 0 and req_installed == req_total
        item["vram_fit"] = compute_vram_fit(float(rec.get("est_vram_gib") or 0.0), gpu_vram_gib)
        out.append(item)
    return out


async def search_models(
    query: str = "",
    *,
    category: str = "all",
    limit: int = 20,
    token: str | None = None,
    session: aiohttp.ClientSession | None = None,
) -> list[dict[str, Any]]:
    """Search Hugging Face Hub /api/models with modality/category filters."""
    cat = _CATEGORY_QUERIES.get(category, _CATEGORY_QUERIES["all"])
    effective_q = query.strip() or cat["search"]
    params: dict[str, Any] = {
        "limit": max(1, min(50, int(limit))),
        "sort": "downloads",
        "direction": "-1",
    }
    if effective_q:
        params["search"] = effective_q
    if cat["filter"]:
        params["filter"] = cat["filter"]

    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    owns_sess = session is None
    sess = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=5))
    try:
        async with sess.get(f"{HF_API_BASE}/models", params=params, headers=headers) as resp:
            if resp.status == 401:
                raise PermissionError("Hugging Face rejected the configured HF_TOKEN (401 Unauthorized).")
            resp.raise_for_status()
            rows = await resp.json()
    finally:
        if owns_sess:
            await sess.close()

    results: list[dict[str, Any]] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or r.get("modelId") or "").strip()
        if not rid:
            continue
        results.append({
            "id": rid,
            "author": rid.split("/", 1)[0] if "/" in rid else "",
            "downloads": int(r.get("downloads") or 0),
            "likes": int(r.get("likes") or 0),
            "gated": bool(r.get("gated")),
            "private": bool(r.get("private")),
            "tags": list(r.get("tags") or [])[:8],
            "last_modified": r.get("lastModified") or "",
        })
    return results


async def inspect_repo_files(
    repo_id_or_url: str,
    *,
    discovered: dict[str, Any] | None = None,
    gpu_vram_gib: float = 24.0,
    token: str | None = None,
    session: aiohttp.ClientSession | None = None,
) -> dict[str, Any]:
    """List weight-only (.safetensors/.gguf) files in an HF repo with companion reuse & VRAM fit."""
    repo_id, highlighted_file = parse_hf_repo_input(repo_id_or_url)
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    url = f"{HF_API_BASE}/models/{repo_id}/tree/main"
    owns_sess = session is None
    sess = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25, connect=5))
    try:
        async with sess.get(url, params={"recursive": "true"}, headers=headers) as resp:
            if resp.status in (401, 403):
                raise PermissionError(
                    f"Hugging Face repo {repo_id!r} requires a valid HF_TOKEN (HTTP {resp.status})."
                )
            if resp.status == 404:
                raise FileNotFoundError(f"Hugging Face repo {repo_id!r} was not found.")
            resp.raise_for_status()
            tree = await resp.json()
    finally:
        if owns_sess:
            await sess.close()

    installed = _installed_lookup(discovered or {})
    files: list[dict[str, Any]] = []
    for entry in tree or []:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        rpath = str(entry.get("path") or "")
        if not rpath.lower().endswith(WEIGHT_EXTS):
            continue
        lfs = entry.get("lfs") or {}
        size_bytes = int(lfs.get("size") or entry.get("size") or 0)
        sha256 = str(lfs.get("oid") or "")
        subdir = suggest_subdir_for_file(rpath, repo_id)
        fname = Path(rpath).name
        size_gib = round(size_bytes / (1024 ** 3), 2) if size_bytes else 0.0
        files.append({
            "repo_id": repo_id,
            "repo_path": rpath,
            "filename": fname,
            "subdir": subdir,
            "size_bytes": size_bytes,
            "size_gb": size_gib,
            "sha256": sha256,
            "url": build_hf_resolve_url(repo_id, rpath),
            "installed": fname in installed.get(subdir, set()),
            "highlighted": highlighted_file == rpath,
            "vram_fit": compute_vram_fit(size_gib * 1.2 if subdir == "diffusion_models" else size_gib, gpu_vram_gib),
        })

    files.sort(key=lambda f: (not f["highlighted"], f["subdir"], f["filename"].lower()))
    return {
        "repo_id": repo_id,
        "highlighted_file": highlighted_file,
        "files": files,
    }
