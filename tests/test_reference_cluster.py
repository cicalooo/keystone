"""Reference Cluster: label planning, @mentions, encrypted storage, media ingest, RefMod
compile/render graphs, endpoints, and the chat pull flow. Everything runs in tmp_path."""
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
    catalog_text,
    find_mentions,
    finalize_prompt,
    members_signature,
    normalize_handle,
    plan_references,
    refmod_state,
    remap_labels,
    render_route,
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
         "use_refmod": True, "strength": 1.0, **kw}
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


def test_plan_orders_attachments_media_then_refmod_subjects_per_kind():
    atts = [{"kind": "image", "path": "/a.png"}, {"kind": "video", "path": "/a.mp4"}, {"kind": "audio", "path": "/a.wav"}]
    alice = _subject("s1", "alice", [_member("a1", "image"), _member("a2", "image"), _member("a3", "audio")], refmod=True)
    bob = _subject("s2", "bob", [_member("b1", "image"), _member("b2", "video", trim=[1.0, 3.0])])
    plan = plan_references(atts, [alice, bob], soundtrack_count=1)
    by = plan.labels_by_handle
    # bob is media-routed: wired sockets right after the attachments; alice's RefMod follows them.
    assert by["bob"] == {"visual": ["<Picture 2>", "<Video 2>"], "audio": []}
    assert by["alice"] == {"visual": ["<Picture 3>", "<Picture 4>"], "audio": ["<Audio 3>"]}  # 1 soundtrack + 1 audio first
    assert plan.extra_images == ["/x/b1"] and plan.extra_videos == ["/x/b2"] and plan.extra_audios == []
    assert plan.video_trims == {"/x/b2": [1.0, 3.0]}
    assert plan.refmods == [{"name": "keystone/s1", "strength": 1.0, "components": "All"}]
    # The LLM sees subject media labelled exactly as the render will number it.
    assert [(a["subject_handle"], a["subject_label"]) for a in plan.llm_attachments] == [
        ("bob", "<Picture 2>"), ("alice", "<Picture 3>"), ("alice", "<Picture 4>"),
        ("bob", "<Video 2>"), ("alice", "<Audio 3>")]


def test_plan_enforces_h3_limits_only_when_subjects_add_that_kind():
    many = [{"kind": "image", "path": f"/{i}.png"} for i in range(9)]
    voice = _subject("s1", "voice", [_member("v", "audio")])
    plan_references(many, [voice])  # images already at 9: fine, the subject adds audio only
    with pytest.raises(ClusterError, match="9 pictures|10 pictures"):
        plan_references(many, [_subject("s2", "face", [_member("f", "image")])])


def test_route_follows_a_fresh_refmod():
    members = [_member("a", "image")]
    s = _subject("s1", "alice", members, refmod=True)
    assert render_route(s) == "refmod" and refmod_state(s) == "ready"
    s["members"] = members + [_member("b", "image")]
    assert refmod_state(s) == "stale" and render_route(s) == "media"
    s["members"] = members
    s["use_refmod"] = False
    assert render_route(s) == "media"


def test_rewrite_remap_and_finalize_with_pulled_and_skipped():
    labels = {"alice": {"visual": ["<Picture 2>", "<Picture 3>"], "audio": ["<Audio 1>"]}}
    out = rewrite_mentions("@alice waves. @alice:voice says <d>hi @alice</d>", labels)
    assert out == "<Picture 2> and <Picture 3> waves. <Audio 1> says <d>hi @alice</d>"
    assert remap_labels("<Picture 2> then <Picture 3>", {"<Picture 2>": "<Picture 3>", "<Picture 3>": "<Picture 2>"}) \
        == "<Picture 3> then <Picture 2>"

    atts = [{"kind": "image", "path": "/a.png"}]
    alice = _subject("s1", "alice", [_member("a1", "image")], refmod=True)   # explicit, RefMod route
    bob = _subject("s2", "bob", [_member("b1", "image")])                    # pulled, media route
    before = plan_references(atts, [alice])
    assert before.labels_by_handle["alice"]["visual"] == ["<Picture 2>"]
    # The LLM saw alice as <Picture 2> and pulled @bob from the catalog.
    fin = finalize_prompt("<Picture 2> hugs @bob.", atts, [alice], [bob], previous=before.summaries())
    # bob's wired image goes before alice's RefMod image, so alice moves to <Picture 3>.
    assert fin.text == "<Picture 3> hugs <Picture 2>."
    assert [s["handle"] for s in fin.pulled] == ["bob"] and fin.plan.subject_ids() == ["s1", "s2"]

    crowd = [{"kind": "image", "path": f"/{i}.png"} for i in range(9)]
    fin2 = finalize_prompt("@bob waves", crowd, [], [bob])
    assert fin2.text == "Bob waves" and [s["handle"] for s in fin2.skipped] == ["bob"] and not fin2.plan.subjects


def test_catalog_lists_usable_subjects_without_inventing_labels():
    subjects = [
        _subject("s1", "alice", [_member("a", "image")], description="Red coat, short hair", aliases=["Ali"]),
        _subject("s2", "empty", []),
    ]
    text = catalog_text(subjects)
    assert "@alice — Alice (also: Ali), person, 1 image: Red coat, short hair" in text
    assert "@empty" not in text and "never invent handles" in text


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
    assert pub["refmod"]["state"] == "ready" and pub["route"] == "refmod" and pub["refmod"]["visual_tokens"] == 120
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


def test_generate_expands_subjects_and_rewrites_mentions(tmp_path):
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
    assert req.ref_images == [str(att_path), alice["members"][0]["path"]]
    assert req.refmods == [{"name": f"keystone/{bob['id']}", "strength": 1.0, "components": "All"}]
    assert [s["handle"] for s in req.subjects] == ["alice", "bob"]

    # A reply written when bob was media-routed (<Picture 3>) is remapped after bob's route changed.
    previous = [{"id": bob["id"], "labels": {"visual": ["<Picture 2>"], "audio": []}},
                {"id": alice["id"], "labels": {"visual": ["<Picture 3>"], "audio": []}}]
    req2, _ = srv._request_from_body({"prompt": "<Picture 2> lifts <Picture 3>", "subjects": previous,
                                      "attachment_ids": [att["id"]]})
    assert req2.prompt == "<Picture 3> lifts <Picture 2>"

    crowd = [st.save_attachment({"filename": f"{i}.png", "kind": "image", "mime": "image/png",
                                 "path": str(_png(tmp_path / f"{i}.png"))})["id"] for i in range(9)]
    with pytest.raises(ClusterError):
        srv._request_from_body({"prompt": "@alice", "attachment_ids": crowd})


def test_chat_pulls_catalog_subject_reruns_with_its_media_and_rewrites(tmp_path):
    async def _run():
        pipe, st, app = _app(tmp_path)
        srv: StudioServer = app["studio_server"]
        alice = srv.cluster.add_member_file(srv.cluster.create({"name": "Alice", "description": "red coat"})["id"],
                                            _png(tmp_path / "a.png"), "a.png")
        calls: list[dict] = []

        async def fake_enhance_prompt(**kw):
            calls.append(kw)
            first = len(calls) == 1
            yield {"type": "content_delta", "delta": "..."}
            yield {
                "type": "done", "reasoning": "", "content": "x",
                "parsed": {"mode": kw["default_mode"], "duration": 5, "aspect_ratio": "16:9",
                           "enhanced_prompt": "@alice walks in the rain" if first else "<Picture 1> walks in the rain under @alice's umbrella",
                           "guide": "base" if kw["default_mode"] == "T2VA" else "ref"},
                "metrics": {"elapsed_s": 0.1, "completion_tokens": 5, "tok_per_s": 50.0},
            }

        pipe.enhance_prompt = fake_enhance_prompt
        async with TestClient(TestServer(app)) as client:
            hdrs = await _client_headers(client)
            r = await client.post("/api/chat/stream", headers=hdrs, json={"message": "Alice walking in the rain", "mode": "T2VA"})
            events = [json.loads(line[5:]) for line in (await r.text()).split("\n\n")
                      if line.startswith("data:") and line[5:].strip() != "[DONE]"]
            user = next(e for e in events if e["type"] == "user_message")["message"]
            conv = st.get_conversation(user["conversation_id"])
            stored_user = st.get_message(user["id"])
        assert len(calls) == 2
        assert "@alice" in calls[0]["subject_text"] and calls[0]["default_mode"] == "T2VA"
        assert calls[1]["default_mode"] == "REF2VA"
        assert [a.get("subject_label") for a in calls[1]["attachments"]] == ["<Picture 1>"]
        assert "Attached Reference Cluster subjects" in calls[1]["subject_text"]
        assert any(e["type"] == "restart" for e in events)
        done = next(e for e in events if e["type"] == "assistant_message")
        parsed = done["parsed"]
        assert parsed["mode"] == "REF2VA" and parsed["subject_ids"] == [alice["id"]]
        assert parsed["subjects_pulled"] == ["alice"]  # still credited to the LLM after the re-read
        assert parsed["enhanced_prompt"] == "<Picture 1> walks in the rain under <Picture 1>'s umbrella"
        assert conv["ref_subject_ids"] == [alice["id"]]
        assert stored_user["attachments"] == [] and stored_user["h3_meta"]["subject_ids"] == [alice["id"]]

    asyncio.run(_run())
