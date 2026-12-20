"""Reference Cluster: label planning, @mentions, encrypted storage, media ingest, RefMod
compile/render graphs, endpoints, and the chat flow. Everything runs in tmp_path."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))

from pipeline.config import H3GenerationRequest, PipelineConfig, write_comfy_extra_model_paths
from pipeline.h3_workflow import build_h3_workflow
from pipeline.loader import load_pipeline
from pipeline.reference_cluster import (
    ClusterError,
    find_mentions,
    finalize_prompt,
    members_signature,
    normalize_handle,
    attached_subjects_text,
    plan_references,
    refmod_ready,
    refmod_state,
    remap_labels,
    rewrite_mentions,
    slugify_handle,
)
from pipeline.refmod_workflow import build_refmod_workflow
from server.app import STREAM_TOKEN_HEADER, StudioServer, _make_media_thumbnail, create_app
from server.cluster import ClusterService
from server.store import StudioStore
from server.vault import MemoryKeyring, VaultManager


def _store(tmp_path: Path) -> StudioStore:
    return StudioStore(tmp_path / "studio.db", vault=VaultManager(tmp_path / "vault.json", keyring=MemoryKeyring()))


def _member(mid: str, kind: str, path: str = "", **kw) -> dict:
    return {"id": mid, "kind": kind, "path": path or f"/x/{mid}", "enabled": True, "size": 10, **kw}


def _subject(sid: str, handle: str, members: list[dict], *, refmod: bool = False, **kw) -> dict:
    s = {"id": sid, "handle": handle, "name": handle.title(), "category": "person", "members": members,
         "strength": 1.0, **kw}
    if refmod:
        s["refmod"] = {"status": "ready", "name": f"keystone/{sid}", "members_sig": members_signature(members)}
    return s


def _png(path: Path, size=(64, 48), color=(200, 30, 30)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def _mp4_with_audio(path: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    subprocess.run([ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=size=96x64:rate=24:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                   check=True, capture_output=True)
    return path


def _has_audio(path: Path) -> bool:
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(out.stdout.strip())


# ---------------------------------------------------------------- pure logic

def test_handles_and_mentions():
    assert slugify_handle("Dr. Ada Lovelace!") == "dr-ada-lovelace"
    assert slugify_handle("***") == "subject"
    assert normalize_handle("@Alice_01") == "alice_01"
    with pytest.raises(ClusterError):
        normalize_handle("-bad")
    text = "@alice meets @Bob:voice; mail a@b.com; <d>hi @carol</d> then @alice again and @alice:voice"
    assert find_mentions(text) == [("alice", "visual"), ("bob", "voice"), ("alice", "voice")]


def test_plan_renders_every_subject_from_its_refmod_after_the_attachments():
    atts = [{"kind": "image", "path": "/a.png"}, {"kind": "video", "path": "/a.mp4"}, {"kind": "audio", "path": "/a.wav"}]
    alice = _subject("s1", "alice", [_member("a1", "image"), _member("a2", "image"), _member("a3", "audio")], refmod=True)
    bob = _subject("s2", "bob", [_member("b1", "image"), _member("b2", "video", trim=[1.0, 3.0])], strength=0.5)
    plan = plan_references(atts, [alice, bob], soundtrack_count=1)
    by = plan.labels_by_handle
    # Per kind: wired attachments first, then each subject's RefMod references in subject order.
    assert by["alice"] == {"visual": ["<Picture 2>", "<Picture 3>"], "audio": ["<Audio 3>"]}  # 1 soundtrack + 1 audio first
    assert by["bob"] == {"visual": ["<Picture 4>", "<Video 2>"], "audio": []}
    # bob has no compiled RefMod yet: it still renders from one (generation compiles it first).
    assert plan.refmods == [{"name": "keystone/s1", "strength": 1.0, "components": "All"},
                            {"name": "keystone/s2", "strength": 0.5, "components": "All"}]
    assert not hasattr(plan, "extra_images") and not hasattr(plan, "llm_attachments")
    assert all(p.summary()["route"] == "refmod" for p in plan.subjects)


def test_refmods_do_not_count_toward_the_attachment_slots():
    """RefMods load from their compiled files, not the graph's 9/3/3 reference sockets: two
    subjects of 8 and 9 images plus full attachments still make one render."""
    nine = _subject("s1", "nine", [_member(f"a{i}", "image") for i in range(9)] + [_member("av", "audio")])
    eight = _subject("s2", "eight", [_member(f"b{i}", "image") for i in range(8)] + [_member("bv", "video")])
    atts = [{"kind": "image", "path": f"/{i}.png"} for i in range(9)] + [{"kind": "audio", "path": f"/{i}.wav"} for i in range(3)]
    plan = plan_references(atts, [nine, eight])
    by = plan.labels_by_handle
    assert by["nine"]["visual"][0] == "<Picture 10>" and by["nine"]["visual"][-1] == "<Picture 18>"
    assert by["eight"]["visual"] == [f"<Picture {i}>" for i in range(19, 27)] + ["<Video 1>"]
    assert by["nine"]["audio"] == ["<Audio 4>"]
    assert [m["name"] for m in plan.refmods] == ["keystone/s1", "keystone/s2"]
    # Attachments past the graph's sockets are not wired, so they take no label numbers.
    plan2 = plan_references(atts + [{"kind": "image", "path": "/extra.png"}], [eight])
    assert plan2.labels_by_handle["eight"]["visual"][0] == "<Picture 10>"


def test_refmod_ready_only_while_it_matches_the_media():
    members = [_member("a", "image")]
    s = _subject("s1", "alice", members, refmod=True)
    assert refmod_ready(s) and refmod_state(s) == "ready"
    s["members"] = members + [_member("b", "image")]
    assert refmod_state(s) == "stale" and not refmod_ready(s)
    assert not refmod_ready(_subject("s2", "bob", members))  # never compiled


def test_rewrite_remap_and_finalize():
    labels = {"alice": {"visual": ["<Picture 2>", "<Picture 3>"], "audio": ["<Audio 1>"]}}
    out = rewrite_mentions("@alice waves. @alice:voice says <d>hi @alice</d>", labels)
    assert out == "<Picture 2> and <Picture 3> waves. <Audio 1> says <d>hi @alice</d>"
    assert remap_labels("<Picture 2> then <Picture 3>", {"<Picture 2>": "<Picture 3>", "<Picture 3>": "<Picture 2>"}) \
        == "<Picture 3> then <Picture 2>"

    atts = [{"kind": "image", "path": "/a.png"}]
    alice = _subject("s1", "alice", [_member("a1", "image")], refmod=True)
    bob = _subject("s2", "bob", [_member("b1", "image"), _member("b2", "image")])
    # Render: each @handle becomes its RefMod's labels, after the attachment.
    fin = finalize_prompt("@alice hugs @bob in <Picture 1>.", atts, [alice, bob])
    out = fin.text
    assert fin.plan.subject_ids() == ["s1", "s2"]
    assert out == "<Picture 2> hugs <Picture 3> and <Picture 4> in <Picture 1>."

    # Older replies stored labels; ``previous`` still remaps them to the current plan.
    old = [{"id": "s1", "labels": {"visual": ["<Picture 4>"], "audio": []}}]
    assert finalize_prompt("<Picture 4> waves", atts, [alice], previous=old).text == "<Picture 2> waves"

    # A full set of attachments leaves room for any subject.
    crowd = [{"kind": "image", "path": f"/{i}.png"} for i in range(9)]
    assert finalize_prompt("@bob waves", crowd, [bob]).text == "<Picture 10> and <Picture 11> waves"


def test_llm_knows_subjects_by_name_and_notes_only():
    alice = _subject("s1", "alice", [_member("a", "image"), _member("a2", "image")],
                     description="Red coat, short hair", aliases=["Ali"])
    narrator = _subject("s3", "narrator", [_member("n", "audio")], category="voice")
    attached = attached_subjects_text(plan_references([{"kind": "image", "path": "/a.png"}], [alice, narrator]))
    assert "- @alice = Alice (person). Notes: Red coat, short hair" in attached
    assert "- @narrator = Narrator (voice; voice/sound: @narrator:voice)." in attached
    assert "You do not see its media" in attached and "image" not in attached.split("\n")[1]  # no media counts
    assert "<Picture 2>" not in attached and "Never write <Picture>/<Video>/<Audio> labels for a subject" in attached


# ---------------------------------------------------------------- store + service

def test_subjects_are_encrypted_at_rest_and_survive_reset(tmp_path):
    st = _store(tmp_path)
    saved = st.save_subject({"handle": "alice", "name": "Alice Secretname", "members": []})
    assert saved["id"].startswith("subj_") and st.get_subject(saved["id"])["name"] == "Alice Secretname"
    raw = sqlite3.connect(tmp_path / "studio.db").execute("SELECT data_json FROM subjects").fetchone()[0]
    assert "Secretname" not in str(raw)
    conv = st.create_conversation(title="t")
    st.update_conversation(conv["id"], ref_subject_ids=[saved["id"]])
    assert st.get_conversation(conv["id"])["ref_subject_ids"] == [saved["id"]]
    st.reset_all()
    assert [s["id"] for s in st.list_subjects()] == [saved["id"]]
    st.reset_all(include_subjects=True)
    assert st.list_subjects() == []


def test_cluster_service_ingest_limits_and_refmod_lifecycle(tmp_path):
    st = _store(tmp_path)
    svc = ClusterService(st, tmp_path / "state", tmp_path / "state" / "refmods", _make_media_thumbnail)
    subj = svc.create({"name": "Alice Smith", "description": "red coat"})
    assert subj["handle"] == "alice-smith"
    assert svc.create({"name": "Alice Smith"})["handle"] == "alice-smith-2"
    with pytest.raises(ClusterError):
        svc.create({"name": "Other", "handle": "alice-smith"})

    sid = subj["id"]
    subj = svc.add_member_file(sid, _png(tmp_path / "face.png"), "face.png")
    (img,) = subj["members"]
    assert Path(img["path"]).parent == svc.subject_dir(sid) and Path(img["path"]).name.startswith("mem_")
    assert "face" not in Path(img["path"]).name and Path(img["thumb_path"]).is_file()

    clip = _mp4_with_audio(tmp_path / "clip.mp4")
    if clip is not None:
        subj = svc.add_member_file(sid, clip, "clip.mp4")
        vid = next(m for m in subj["members"] if m["kind"] == "video")
        snd = next(m for m in subj["members"] if m["kind"] == "audio")
        assert not _has_audio(Path(vid["path"])), "subject clips are stored silent"
        assert snd["enabled"] is False and Path(snd["path"]).suffix == ".flac"
        subj = svc.update_member(sid, vid["id"], {"trim": [0.2, 0.8]})
        assert next(m for m in subj["members"] if m["id"] == vid["id"])["trim"] == [0.2, 0.8]

    with pytest.raises(ClusterError):
        svc.add_member_file(sid, tmp_path / "x.txt", "notes.txt")

    # RefMod: compiling -> ready -> stale when the media changes.
    svc.mark_compiling(sid, "pid-1", {"mode": "compressed"})
    out = svc.refmod_path(sid)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"x")
    subj = svc.finish_compile(sid, {"name": f"keystone/{sid}", "visual_tokens": 120, "audio_tokens": 0})
    pub = svc.public(subj)
    assert pub["refmod"]["state"] == "ready" and "route" not in pub and "use_refmod" not in pub and pub["refmod"]["visual_tokens"] == 120
    assert pub["refmod"]["settings"]["mode"] == "compressed"
    subj = svc.update_member(sid, img["id"], {"enabled": False})
    assert svc.public(subj)["refmod"]["state"] == "stale"

    # A compile the server lost track of: a file written since it started counts as done.
    svc.mark_compiling(sid, "pid-2", {})
    assert svc.recover_interrupted({"pid-2"}) == 0
    out.write_bytes(b"y")
    assert svc.recover_interrupted(set()) == 1
    assert st.get_subject(sid)["refmod"]["status"] == "ready"

    assert svc.delete(sid)
    assert not svc.subject_dir(sid).exists() and not out.exists()


# ---------------------------------------------------------------- graphs

def test_render_graph_chains_refmods_into_the_reference_encoder():
    cfg = PipelineConfig()
    req = H3GenerationRequest(
        prompt="<Picture 1> waves", mode="I2VA", ref_images=["a.png"],
        refmods=[{"name": "keystone/s1", "strength": 0.8}, {"name": "keystone/s2", "strength": 1.0, "components": "Visual"},
                 {"name": "keystone/off", "strength": 0.0}],
        subjects=[{"id": "s1", "handle": "alice"}],
    )
    graph, meta = build_h3_workflow(req, cfg)
    loads = {k: v for k, v in graph.items() if v["class_type"] == "KeystoneRefModLoad"}
    assert [v["inputs"]["refmod"] for v in loads.values()] == ["keystone/s1", "keystone/s2"]
    first, second = loads.values()
    assert "refmods" not in first["inputs"] and second["inputs"]["refmods"][0] in loads
    assert second["inputs"]["components"] == "Visual" and first["inputs"]["strength"] == 0.8
    (enc_id, enc), = [(k, v) for k, v in graph.items() if v["class_type"] == "KeystoneReferenceEncodes"]
    assert enc["inputs"]["refmods"] == [list(loads)[1], 0]
    # RefMods never take the first-frame (I2VA image-only) branch.
    assert not any(v["class_type"] == "MiniMaxH3ImageToVideo" for v in graph.values())
    assert meta["refmods"] == ["keystone/s1", "keystone/s2"] and meta["subjects"] == [{"id": "s1", "handle": "alice"}]

    only_refmods, _ = build_h3_workflow(H3GenerationRequest(prompt="x", mode="REF2VA", refmods=[{"name": "keystone/s1"}]), cfg)
    assert any(v["class_type"] == "KeystoneReferenceEncodes" for v in only_refmods.values())


def test_compile_graph_loads_enabled_media_into_create_refmod():
    subj = _subject("subj_1", "alice", [
        _member("i1", "image"), _member("i2", "image", enabled=False),
        _member("v1", "video", trim=[1.0, 2.5]), _member("a1", "audio"),
    ], category="person", description="red coat")
    staged = {"i1": "keystone/i1.png", "v1": "keystone/v1.mp4", "a1": "keystone/a1.flac"}
    graph, meta = build_refmod_workflow(subj, staged, video_vae="h3_video.safetensors", audio_vae="h3_audio.safetensors",
                                        settings={"mode": "compressed", "grid": 8})
    create = graph[meta["create_node_id"]]
    assert create["class_type"] == "KeystoneRefModCreate"
    ins = create["inputs"]
    assert ins["name"] == "keystone/subj_1" and ins["mode"] == "compressed" and ins["grid"] == 8
    assert ins["concept_type"] == "identity" and ins["description"] == "red coat"
    assert graph[ins["ref_images.ref_image_1"][0]]["inputs"]["image"] == "keystone/i1.png"
    assert "ref_images.ref_image_2" not in ins
    vid = graph[ins["ref_videos.ref_video_1"][0]]
    assert vid["class_type"] == "KeystoneLoadVideo" and vid["inputs"]["start"] == 1.0 and vid["inputs"]["trim"] == 1.5
    assert vid["inputs"]["audio"] is False and ins["ref_videos.ref_video_1"][1] == 1
    assert graph[ins["audio_vae"][0]]["inputs"]["vae_name"] == "h3_audio.safetensors"
    assert meta["counts"] == {"image": 1, "video": 1, "audio": 1}
    with pytest.raises(ValueError):
        build_refmod_workflow(_subject("s", "x", []), {}, video_vae="v", audio_vae="a")


def test_extra_model_paths_registers_keystone_refmods_first(tmp_path):
    import yaml

    (tmp_path / "store").mkdir()
    out = write_comfy_extra_model_paths([str(tmp_path / "store")], tmp_path / "extra.yaml",
                                        refmods_root=tmp_path / "state" / "refmods")
    doc = yaml.safe_load(out.read_text())
    assert list(doc)[0] == "keystone_refmods"
    assert doc["keystone_refmods"] == {"base_path": str(tmp_path / "state"), "is_default": True, "refmods": "refmods/"}
    assert doc["keystone_store_0"]["refmods"] == "refmods/"


def test_staging_keeps_video_trims_keyed_by_staged_names(tmp_path):
    pipe = load_pipeline(tmp_path / "config.json")
    pipe.config.state_dir = str(tmp_path)
    pipe.comfy.stage_media = lambda p, safe_name=None: f"keystone/{Path(p).name}"  # never touch ComfyUI input/
    req = H3GenerationRequest(prompt="x", mode="REF2VA", ref_videos=[str(tmp_path / "clip.mp4")],
                              video_trims={str(tmp_path / "clip.mp4"): [1.0, 3.0]})
    graph, _ = pipe.build_workflow(req, stage_paths=True)
    (load,) = [v for v in graph.values() if v["class_type"] == "KeystoneLoadVideo"]
    assert load["inputs"]["file"] == "keystone/clip.mp4"
    assert load["inputs"]["start"] == 1.0 and load["inputs"]["trim"] == 2.0


# ---------------------------------------------------------------- server

def _app(tmp_path: Path):
    pipe = load_pipeline(tmp_path / "config.json")
    pipe.config.state_dir = str(tmp_path / "state")
    pipe.config.comfy.comfy_root = str(tmp_path / "comfy")  # never the real ComfyUI input/output
    pipe.config.comfy.extra_model_paths_file = str(tmp_path / "extra_model_paths.yaml")
    pipe.config.berth.config_file = str(tmp_path / "berth.toml")
    pipe.config.comfy.default_video_vae = "h3_video_vae.safetensors"
    pipe.config.comfy.default_audio_vae = "h3_audio_vae.safetensors"
    pipe.comfy.start_ws_listener = AsyncMock()
    pipe.comfy.probe_capabilities = AsyncMock(return_value={"reachable": False, "nodes": {}, "ws_connected": False})
    pipe.comfy.get_queue = AsyncMock(return_value={"queue_running": [], "queue_pending": []})
    pipe.comfy.delete_history = AsyncMock(return_value=True)
    st = _store(tmp_path)
    return pipe, st, create_app(pipeline=pipe, store=st)


async def _client_headers(client) -> dict:
    m = re.search(r'<meta\s+name="keystone-stream-token"\s+content="([^"]+)"', await (await client.get("/")).text())
    return {STREAM_TOKEN_HEADER: m.group(1)}


def test_cluster_endpoints_crud_upload_and_compile_events(tmp_path):
    async def _run():
        pipe, st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        pipe.create_refmod = AsyncMock(return_value={
            "prompt_id": "pid-77", "workflow": {"9": {"class_type": "KeystoneRefModCreate", "inputs": {}}},
            "meta": {"create_node_id": "9", "settings": {"mode": "full"}, "counts": {"image": 1, "video": 0, "audio": 0}},
        })
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)
            r = await client.post("/api/cluster", headers=hdrs, json={"name": "Alice", "category": "person"})
            subj = (await r.json())["subject"]
            assert subj["handle"] == "alice" and subj["refmod"]["state"] == "none"
            sid = subj["id"]

            form = FormData()
            form.add_field("file", _png(tmp_path / "a.png").read_bytes(), filename="a.png", content_type="image/png")
            form.add_field("file", b"nope", filename="notes.txt", content_type="text/plain")
            r = await client.post(f"/api/cluster/{sid}/members", headers=hdrs, data=form)
            body = await r.json()
            assert r.status == 200 and len(body["subject"]["members"]) == 1 and body["errors"]
            member = body["subject"]["members"][0]
            assert (await client.get(member["url"])).status == 200
            assert (await client.get(member["thumb_url"])).status == 200

            r = await client.patch(f"/api/cluster/{sid}", headers=hdrs, json={"description": "red coat", "aliases": "Ali, A."})
            assert (await r.json())["subject"]["aliases"] == ["Ali", "A."]

            r = await client.post(f"/api/cluster/{sid}/refmod", headers=hdrs, json={"settings": {"mode": "full"}})
            assert r.status == 200 and (await r.json())["subject"]["refmod"]["state"] == "compiling"
            assert (await client.post(f"/api/cluster/{sid}/refmod", headers=hdrs, json={})).status == 409

            # ComfyUI finishes the compile: the node's ui text carries the details.
            out = srv.cluster.refmod_path(sid)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"refmod")
            details = {"name": f"keystone/{sid}", "path": str(out), "visual_tokens": 228, "audio_tokens": 0}
            await srv.on_comfy_event({"type": "execution_start", "data": {"prompt_id": "pid-77"}})
            await srv.on_comfy_event({"type": "executed", "data": {"prompt_id": "pid-77", "node": "9",
                                                                   "output": {"text": [json.dumps(details)]}}})
            await srv.on_comfy_event({"type": "execution_success", "data": {"prompt_id": "pid-77"}})
            listed = (await (await client.get("/api/cluster", headers=hdrs)).json())["subjects"]
            assert listed[0]["refmod"]["state"] == "ready" and listed[0]["refmod"]["visual_tokens"] == 228
            assert not srv._refmod_jobs and st.list_jobs(limit=5) == []  # compiles are not render jobs

            assert (await client.delete(f"/api/cluster/{sid}", headers=hdrs)).status == 200
            assert not out.exists() and not srv.cluster.subject_dir(sid).exists()

    asyncio.run(_run())


def test_cluster_add_members_from_pasted_local_paths(tmp_path):
    """A file manager copy the browser passed only as paths: media files are copied in,
    everything else is refused per path, and a symlink named like media is not followed."""
    async def _run():
        _pipe, _st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        src_dir = tmp_path / "pasted"
        src_dir.mkdir()
        img = _png(src_dir / "My Photo.png")
        (src_dir / "notes.txt").write_text("secret")
        (src_dir / "sneaky.png").symlink_to(src_dir / "notes.txt")
        (src_dir / "folder.png").mkdir()
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)
            sid = (await (await client.post("/api/cluster", headers=hdrs, json={"name": "Alice"})).json())["subject"]["id"]
            paths = [str(img), str(src_dir / "notes.txt"), str(src_dir / "sneaky.png"), str(src_dir / "folder.png"),
                     "relative/a.png", str(src_dir / "missing.png")]
            r = await client.post(f"/api/cluster/{sid}/members", headers=hdrs, json={"local_paths": paths})
            body = await r.json()
            assert r.status == 200, body
            members = body["subject"]["members"]
            assert [m["kind"] for m in members] == ["image"] and members[0]["filename"] == "My Photo.png"
            assert len(body["errors"]) == 5
            assert any(e.startswith("sneaky.png:") and "Unsupported" in e for e in body["errors"])
            stored = list(srv.cluster.subject_dir(sid).iterdir())
            assert img.exists() and not any(p.suffix == ".txt" for p in stored)  # copied, never moved
            assert all(b"secret" not in p.read_bytes() for p in stored if p.is_file())

            r = await client.post(f"/api/cluster/{sid}/members", headers=hdrs, json={"local_paths": [str(src_dir / "notes.txt")]})
            assert r.status == 400 and "Unsupported" in (await r.json())["error"]
            for bad in ([], "x.png", [str(img)] * 16):
                r = await client.post(f"/api/cluster/{sid}/members", headers=hdrs, json={"local_paths": bad})
                assert r.status == 400
            # the session token is still required
            r = await client.post(f"/api/cluster/{sid}/members", json={"local_paths": [str(img)]})
            assert r.status == 403

    asyncio.run(_run())


def test_generate_binds_subject_handles_to_their_refmods(tmp_path):
    pipe, st, app = _app(tmp_path)
    srv: StudioServer = app["studio_server"]
    svc = srv.cluster
    alice = svc.add_member_file(svc.create({"name": "Alice"})["id"], _png(tmp_path / "a.png"), "a.png")
    bob = svc.add_member_file(svc.create({"name": "Bob"})["id"], _png(tmp_path / "b.png"), "b.png")
    bob = st.save_subject({**bob, "refmod": {"status": "ready", "name": f"keystone/{bob['id']}",
                                             "members_sig": members_signature(bob["members"])}})
    att_path = _png(tmp_path / "scene.png")
    att = st.save_attachment({"filename": "scene.png", "kind": "image", "mime": "image/png", "path": str(att_path)})

    req, atts = srv._request_from_body({
        "prompt": "@alice and @bob dance in <Picture 1>", "mode": "T2VA", "attachment_ids": [att["id"]]})
    assert req.mode == "REF2VA" and len(atts) == 1
    assert req.prompt == "<Picture 2> and <Picture 3> dance in <Picture 1>"
    # Subject media is never wired: both render from RefMods (alice's is compiled before the render).
    assert req.ref_images == [str(att_path)] and req.ref_videos == [] and req.ref_audios == []
    assert req.refmods == [{"name": f"keystone/{alice['id']}", "strength": 1.0, "components": "All"},
                           {"name": f"keystone/{bob['id']}", "strength": 1.0, "components": "All"}]
    assert [s["handle"] for s in req.subjects] == ["alice", "bob"]

    # An older reply stored labels (written when bob's media was wired first): remapped.
    previous = [{"id": alice["id"], "labels": {"visual": ["<Picture 3>"], "audio": []}},
                {"id": bob["id"], "labels": {"visual": ["<Picture 2>"], "audio": []}}]
    req2, _ = srv._request_from_body({"prompt": "<Picture 2> lifts <Picture 3>", "subjects": previous,
                                      "attachment_ids": [att["id"]]})
    assert req2.prompt == "<Picture 3> lifts <Picture 2>"

    # Nine attachments fill the image sockets; the RefMods still fit, numbered after them.
    crowd = [st.save_attachment({"filename": f"{i}.png", "kind": "image", "mime": "image/png",
                                 "path": str(_png(tmp_path / f"{i}.png"))})["id"] for i in range(9)]
    req3, _ = srv._request_from_body({"prompt": "@alice", "attachment_ids": crowd})
    assert req3.prompt == "<Picture 10>" and len(req3.ref_images) == 9 and len(req3.refmods) == 1


def test_chat_attaches_only_the_subjects_the_user_added(tmp_path):
    """The writer is never offered other saved subjects, and one it names anyway is not attached."""
    async def _run():
        pipe, st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        alice, bob = (
            srv.cluster.add_member_file(srv.cluster.create({"name": name, "description": notes})["id"],
                                        _png(tmp_path / f"{name}.png"), f"{name}.png")
            for name, notes in (("Alice", "red coat"), ("Bob", "tall hat")))
        calls: list[dict] = []

        async def fake_enhance_prompt(**kw):
            calls.append(kw)
            yield {"type": "done", "reasoning": "", "content": "x",
                   "parsed": {"mode": kw["default_mode"], "duration": 5, "aspect_ratio": "16:9",
                              "enhanced_prompt": "@alice hugs @bob", "guide": "base"},
                   "metrics": {"elapsed_s": 0.1, "completion_tokens": 5, "tok_per_s": 50.0}}

        pipe.enhance_prompt = fake_enhance_prompt
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)

            async def send(**body):
                r = await client.post("/api/chat/stream", headers=hdrs, json={"mode": "T2VA", **body})
                events = [json.loads(line[5:]) for line in (await r.text()).split("\n\n")
                          if line.startswith("data:") and line[5:].strip() != "[DONE]"]
                user = next(e for e in events if e["type"] == "user_message")["message"]
                parsed = next(e for e in events if e["type"] == "assistant_message")["parsed"]
                return parsed, st.get_conversation(user["conversation_id"]), user

            # Naming a saved subject without @ attaches nothing, in the chat or in the render.
            parsed, conv, _ = await send(message="Alice and Bob in the rain")
            assert len(calls) == 1 and calls[0]["subject_text"] == ""
            assert parsed["enhanced_prompt"] == "Alice hugs Bob" and parsed["mode"] == "T2VA"
            assert not parsed.get("subject_ids") and conv["ref_subject_ids"] == []
            req, _ = srv._request_from_body({"prompt": parsed["enhanced_prompt"], "mode": "T2VA"})
            assert not req.refmods

            # Typing @alice attaches her, without her media, and never bob.
            parsed, conv, user = await send(message="@alice in the rain", conversation_id=conv["id"], subject_ids=[])
            assert "@alice = Alice (person). Notes: red coat" in calls[1]["subject_text"]
            assert "bob" not in calls[1]["subject_text"].lower()
            assert calls[1]["default_mode"] == "REF2VA" and calls[1]["attachments"] == []
            assert parsed["enhanced_prompt"] == "@alice hugs Bob" and parsed["mode"] == "REF2VA"
            assert parsed["subject_ids"] == conv["ref_subject_ids"] == user["h3_meta"]["subject_ids"] == [alice["id"]]

            # Removed in the composer: gone, though the chat history still names her.
            parsed, conv, _ = await send(message="Again, at night", conversation_id=conv["id"], subject_ids=[])
            assert calls[2]["subject_text"] == "" and parsed["enhanced_prompt"] == "Alice hugs Bob"
            assert not parsed.get("subject_ids") and conv["ref_subject_ids"] == []

            # Removed while the writer is still replying: the end of the reply does not put it back.
            async def remove_mid_reply(**kw):
                st.update_conversation(conv["id"], ref_subject_ids=[])
                async for ev in fake_enhance_prompt(**kw):
                    yield ev

            pipe.enhance_prompt = remove_mid_reply
            _, conv, _ = await send(message="Once more", conversation_id=conv["id"], subject_ids=[alice["id"]])
            assert conv["ref_subject_ids"] == []

    asyncio.run(_run())


def test_chat_and_render_take_two_full_subjects_as_two_refmods(tmp_path):
    """Two subjects of 9 and 8 images are two RefMods, not 17 pictures over a 9-picture limit."""
    async def _run():
        pipe, st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        svc = srv.cluster
        subjects = []
        for name, n in (("Nine", 9), ("Eight", 8)):
            sid = svc.create({"name": name})["id"]
            for i in range(n):
                svc.add_member_file(sid, _png(tmp_path / f"{name}{i}.png"), f"{name}{i}.png")
            subjects.append(st.get_subject(sid))
        nine, eight = subjects

        async def fake_enhance_prompt(**kw):
            yield {"type": "done", "reasoning": "", "content": "x",
                   "parsed": {"mode": "REF2VA", "duration": 5, "aspect_ratio": "16:9", "guide": "ref",
                              "enhanced_prompt": "@nine hugs @eight"},
                   "metrics": {"elapsed_s": 0.1, "completion_tokens": 5, "tok_per_s": 50.0}}

        pipe.enhance_prompt = fake_enhance_prompt
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)
            r = await client.post("/api/chat/stream", headers=hdrs, json={
                "message": "They hug", "mode": "REF2VA", "subject_ids": [nine["id"], eight["id"]]})
            assert r.status == 200, await r.text()
            events = [json.loads(line[5:]) for line in (await r.text()).split("\n\n")
                      if line.startswith("data:") and line[5:].strip() != "[DONE]"]
            parsed = next(e for e in events if e["type"] == "assistant_message")["parsed"]
            req, _ = srv._request_from_body({"prompt": parsed["enhanced_prompt"], "subject_ids": parsed["subject_ids"]})
        assert parsed["subject_ids"] == [nine["id"], eight["id"]]
        assert parsed["enhanced_prompt"] == "@nine hugs @eight"
        assert [m["name"] for m in req.refmods] == [f"keystone/{nine['id']}", f"keystone/{eight['id']}"]
        assert req.ref_images == []  # no subject image is wired; both load from their RefMods
        assert req.prompt.startswith("<Picture 1>, ") and "<Picture 9> hugs <Picture 10>" in req.prompt
        assert req.prompt.endswith("<Picture 17>")

    asyncio.run(_run())


def test_generate_compiles_missing_or_stale_refmods_before_the_render(tmp_path):
    """Subjects render only from RefMods: generation queues a compile for a missing or stale
    one ahead of the render (ComfyUI runs them in order), once per compile, and fails the
    renders queued behind a compile that fails."""
    async def _run():
        pipe, st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        pipe.config.comfy.default_unet = "h3.safetensors"
        pipe.config.comfy.default_clip = "h3_te.safetensors"
        compiles = iter(["cmp-1", "cmp-2"])
        pipe.create_refmod = AsyncMock(side_effect=lambda *a, **k: {
            "prompt_id": next(compiles), "workflow": {"9": {"class_type": "KeystoneRefModCreate", "inputs": {}}},
            "meta": {"create_node_id": "9", "settings": {"mode": "full"}, "counts": {"image": 1, "video": 0, "audio": 0}},
        })
        renders = iter(f"rnd-{i}" for i in range(1, 9))
        sent: list = []

        async def fake_create_video(req, stage_paths=True):
            sent.append(req)
            return {"prompt_id": next(renders), "workflow": {"1": {"class_type": "X", "inputs": {}}},
                    "meta": {"attention_preset": "auto", "cache_preset": "off", "refmods": [m["name"] for m in req.refmods]}}

        pipe.create_video = fake_create_video
        pipe.comfy.delete_queue_item = AsyncMock(return_value=True)
        svc = srv.cluster
        alice = svc.add_member_file(svc.create({"name": "Alice"})["id"], _png(tmp_path / "a.png"), "a.png")
        bob = svc.add_member_file(svc.create({"name": "Bob"})["id"], _png(tmp_path / "b.png"), "b.png")
        bob = st.save_subject({**bob, "refmod": {"status": "ready", "name": f"keystone/{bob['id']}",
                                                 "members_sig": members_signature(bob["members"])}})
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)
            body = {"prompt": "@alice and @bob walk", "mode": "REF2VA"}
            r = await client.post("/api/generate", headers=hdrs, json=body)
            data = await r.json()
            assert r.status == 200, data
            # Only alice needed a compile; the render follows it and uses both RefMods, no media.
            assert pipe.create_refmod.await_count == 1 and data["refmod_compiles"] == ["alice"]
            assert data["jobs"][0]["meta"]["refmod_wait"] == ["alice"]
            assert sent[0].prompt == "<Picture 1> and <Picture 2> walk" and sent[0].ref_images == []
            assert [m["name"] for m in sent[0].refmods] == [f"keystone/{alice['id']}", f"keystone/{bob['id']}"]
            assert st.get_subject(alice["id"])["refmod"]["status"] == "compiling"
            # A second render while alice compiles follows the same compile.
            r = await client.post("/api/generate", headers=hdrs, json=body)
            assert r.status == 200 and pipe.create_refmod.await_count == 1
            assert srv._refmod_jobs["cmp-1"]["dependents"] == ["rnd-1", "rnd-2"]

            # The compile fails: both renders come off ComfyUI's queue as errors that say why.
            await srv.on_comfy_event({"type": "execution_error",
                                      "data": {"prompt_id": "cmp-1", "exception_message": "VAE exploded"}})
            assert {c.args[0] for c in pipe.comfy.delete_queue_item.await_args_list} == {"rnd-1", "rnd-2"}
            for pid in ("rnd-1", "rnd-2"):
                job = st.get_job_by_prompt_id(pid)
                assert job["status"] == "error" and "@alice could not be compiled: VAE exploded" in job["error"]

            # Next try compiles again; this time it succeeds and the RefMod is saved.
            r = await client.post("/api/generate", headers=hdrs, json=body)
            assert r.status == 200 and pipe.create_refmod.await_count == 2
            out = svc.refmod_path(alice["id"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"refmod")
            await srv.on_comfy_event({"type": "executed", "data": {"prompt_id": "cmp-2", "node": "9", "output": {
                "text": [json.dumps({"name": f"keystone/{alice['id']}", "path": str(out), "visual_tokens": 9})]}}})
            await srv.on_comfy_event({"type": "execution_success", "data": {"prompt_id": "cmp-2"}})
            assert st.get_job_by_prompt_id("rnd-3")["status"] == "queued"  # not failed
            assert st.get_subject(alice["id"])["refmod"]["status"] == "ready"

            # Saved: later renders reuse it without compiling.
            r = await client.post("/api/generate", headers=hdrs, json=body)
            assert r.status == 200 and pipe.create_refmod.await_count == 2 and (await r.json())["refmod_compiles"] == []

            # New media makes it stale: the next render recompiles, after dropping the old file
            # (no queued render still uses it once those jobs finish).
            for j in st.list_jobs(limit=20):
                st.update_job_by_prompt_id(j["prompt_id"], status="done")
            svc.add_member_file(alice["id"], _png(tmp_path / "a2.png", color=(1, 2, 3)), "a2.png")
            with pytest.raises(StopIteration):
                next(compiles)  # both scripted compile ids are used up...
            compiles_left = iter(["cmp-3"])
            pipe.create_refmod.side_effect = lambda *a, **k: {
                "prompt_id": next(compiles_left), "workflow": {}, "meta": {
                    "create_node_id": "9", "settings": {"mode": "full"}, "counts": {"image": 2, "video": 0, "audio": 0}}}
            r = await client.post("/api/generate", headers=hdrs, json=body)
            assert r.status == 200 and (await r.json())["refmod_compiles"] == ["alice"]
            assert not out.exists()
            assert sent[-1].prompt == "<Picture 1> and <Picture 2> and <Picture 3> walk"

            # A compile that cannot be queued refuses the render with the subject and the reason.
            pipe.create_refmod.side_effect = RuntimeError("ComfyUI is down")
            svc.add_member_file(svc.create({"name": "Carol"})["id"], _png(tmp_path / "c.png"), "c.png")
            n_jobs = len(st.list_jobs(limit=50))
            r = await client.post("/api/generate", headers=hdrs, json={"prompt": "@carol waves", "mode": "REF2VA"})
            err = (await r.json())["error"]
            assert r.status == 502 and "@carol" in err and "ComfyUI is down" in err
            assert len(st.list_jobs(limit=50)) == n_jobs  # no render queued

    asyncio.run(_run())
