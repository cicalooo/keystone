"""Reference Cluster storage: subjects (vault-encrypted rows) and their media files.

Files live under ``<state_dir>/cluster/<subject_id>/``, named by member id only so
no subject name or original filename reaches the disk. Compiled RefMods live in
``<state_dir>/refmods/keystone/<subject_id>.safetensors`` (a ComfyUI ``refmods``
folder registered in extra_model_paths.yaml).
"""
from __future__ import annotations

import logging
import mimetypes
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from pipeline.reference_cluster import (
    CATEGORIES,
    H3_LIMITS,
    ROLES,
    ClusterError,
    enabled_members,
    members_signature,
    normalize_handle,
    normalize_refmod_settings,
    refmod_state,
    render_route,
    slugify_handle,
)
from pipeline.refmod_workflow import refmod_name

LOGGER = logging.getLogger("keystone.cluster")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
NAME_MAX = 80
DESCRIPTION_MAX = 2000
ALIASES_MAX = 8
DEFAULT_ROLE = {"image": "appearance", "video": "motion", "audio": "voice"}

ThumbFn = Callable[[Path, Path, str], tuple[int, int, float]]


def _int_or_none(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def kind_for(path: Path | str) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    return None


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "/usr/bin/ffmpeg"


def _run(cmd: list[str], timeout: float = 300.0) -> bool:
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.warning("[cluster] %s failed: %s", Path(cmd[0]).name, exc)
        return False
    return res.returncode == 0


def strip_video_audio(src: Path, dest: Path) -> Path:
    """Write ``src`` without audio; returns the file written (``.mp4`` after a re-encode).

    Subject clips are visual references; their sound would otherwise become an
    extra <Audio> label at render time."""
    base = [_ffmpeg(), "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-map", "0:v:0", "-an"]
    if _run(base + ["-c", "copy", str(dest)]) and dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.unlink(missing_ok=True)
    mp4 = dest.with_suffix(".mp4")
    if _run(base + ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(mp4)]) \
            and mp4.is_file() and mp4.stat().st_size > 0:
        return mp4
    mp4.unlink(missing_ok=True)
    raise ClusterError("Could not read this video (ffmpeg could not remux or re-encode it).")


def extract_audio(src: Path, dest: Path) -> bool:
    """Lossless FLAC copy of the first audio stream; False when the file has none."""
    ok = _run([_ffmpeg(), "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-map", "0:a:0",
               "-c:a", "flac", str(dest)])
    if not ok or not dest.is_file() or dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        return False
    return True


class ClusterService:
    def __init__(self, store: Any, state_dir: Path, refmods_root: Path, thumbnail: ThumbFn) -> None:
        self.store = store
        self.root = (Path(state_dir) / "cluster").resolve()
        self.refmods_root = Path(refmods_root).resolve()
        self.thumbnail = thumbnail
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    # ------------------------------------------------------------ paths

    def subject_dir(self, sid: str) -> Path:
        d = (self.root / sid).resolve()
        if not d.is_relative_to(self.root) or d == self.root:
            raise ClusterError("Invalid subject id.")
        return d

    def refmod_path(self, sid: str) -> Path:
        return (self.refmods_root / f"{refmod_name(sid)}.safetensors").resolve()

    @staticmethod
    def _is_subject_refmod(path: Path, sid: str) -> bool:
        """Only ever touch ``.../keystone/<subject id>.safetensors`` files."""
        return path.name == f"{sid}.safetensors" and path.parent.name == "keystone"

    def refmod_files(self, subject: dict[str, Any]) -> list[Path]:
        """Where this subject's RefMod may live: Keystone's folder, and the path the
        compile node reported (a ComfyUI that has not reloaded extra_model_paths.yaml
        saves under its own models/refmods)."""
        sid = str(subject["id"])
        out = [self.refmod_path(sid)]
        reported = (subject.get("refmod") or {}).get("path")
        if reported:
            p = Path(reported).expanduser().resolve()
            if self._is_subject_refmod(p, sid) and p not in out:
                out.append(p)
        return out

    def member_file(self, subject: dict[str, Any], mid: str, thumb: bool = False) -> Path | None:
        member = next((m for m in subject.get("members") or [] if m.get("id") == mid), None)
        if member is None:
            return None
        raw = member.get("thumb_path") if thumb else member.get("path")
        if not raw:
            return None
        p = Path(raw).resolve()
        return p if p.is_relative_to(self.root) and p.is_file() else None

    # ------------------------------------------------------------ public JSON

    def public(self, subject: dict[str, Any]) -> dict[str, Any]:
        sid = str(subject["id"])
        members = []
        for m in subject.get("members") or []:
            members.append({
                "id": m.get("id"),
                "kind": m.get("kind"),
                "filename": m.get("filename") or "",
                "role": m.get("role") or DEFAULT_ROLE.get(str(m.get("kind")), "other"),
                "enabled": bool(m.get("enabled", True)),
                "width": int(m.get("width") or 0),
                "height": int(m.get("height") or 0),
                "duration_s": float(m.get("duration_s") or 0.0),
                "trim": m.get("trim"),
                "note": m.get("note") or "",
                "url": f"/api/cluster/{sid}/members/{m.get('id')}",
                "thumb_url": f"/api/cluster/{sid}/members/{m.get('id')}/thumb",
            })
        rm = dict(subject.get("refmod") or {})
        cover = subject.get("cover_member_id")
        if not any(m["id"] == cover for m in members):
            visual = [m for m in members if m["kind"] in ("image", "video") and m["enabled"]]
            cover = visual[0]["id"] if visual else (members[0]["id"] if members else None)
        return {
            "id": sid,
            "handle": subject.get("handle"),
            "name": subject.get("name"),
            "category": subject.get("category"),
            "description": subject.get("description") or "",
            "aliases": list(subject.get("aliases") or []),
            "members": members,
            "cover_url": f"/api/cluster/{sid}/members/{cover}/thumb" if cover else "",
            "counts": {k: len(enabled_members(subject, (k,))) for k in ("image", "video", "audio")},
            "use_refmod": bool(subject.get("use_refmod", True)),
            "strength": float(subject.get("strength", 1.0)),
            "route": render_route(subject),
            "refmod": {
                "state": refmod_state(subject),
                "settings": normalize_refmod_settings(rm.get("settings")),
                "visual_tokens": rm.get("visual_tokens"),
                "audio_tokens": rm.get("audio_tokens"),
                "bytes": rm.get("bytes"),
                "error": rm.get("error") or "",
                "compiled_at": rm.get("compiled_at"),
                "name": rm.get("name") or "",
            },
            "created_at": subject.get("created_at"),
            "updated_at": subject.get("updated_at"),
        }

    def list_public(self) -> list[dict[str, Any]]:
        return [self.public(s) for s in self.store.list_subjects()]

    # ------------------------------------------------------------ subject fields

    def _unique_handle(self, wanted: str, sid: str | None) -> str:
        taken = {str(s.get("handle")) for s in self.store.list_subjects() if s.get("id") != sid}
        if wanted not in taken:
            return wanted
        for n in range(2, 1000):
            cand = f"{wanted[:28]}-{n}"
            if cand not in taken:
                return cand
        raise ClusterError("Could not find a free handle.")

    def apply_fields(self, subject: dict[str, Any], body: dict[str, Any], *, creating: bool) -> dict[str, Any]:
        out = dict(subject)
        if "name" in body or creating:
            name = " ".join(str(body.get("name") or "").split())[:NAME_MAX]
            if not name:
                raise ClusterError("A subject needs a name.")
            out["name"] = name
        if "handle" in body or creating:
            raw = str(body.get("handle") or "").strip()
            handle = normalize_handle(raw) if raw else slugify_handle(out["name"])
            if raw and handle in {str(s.get("handle")) for s in self.store.list_subjects() if s.get("id") != subject.get("id")}:
                raise ClusterError(f"@{handle} is already used by another subject.")
            out["handle"] = self._unique_handle(handle, subject.get("id"))
        if "category" in body or creating:
            cat = str(body.get("category") or "person").lower()
            out["category"] = cat if cat in CATEGORIES else "other"
        if "description" in body:
            out["description"] = str(body.get("description") or "").strip()[:DESCRIPTION_MAX]
        if "aliases" in body:
            raw_aliases = body.get("aliases") or []
            if isinstance(raw_aliases, str):
                raw_aliases = raw_aliases.split(",")
            aliases = []
            for a in raw_aliases:
                a = " ".join(str(a).split())[:NAME_MAX]
                if a and a not in aliases:
                    aliases.append(a)
            out["aliases"] = aliases[:ALIASES_MAX]
        if "use_refmod" in body:
            out["use_refmod"] = bool(body.get("use_refmod"))
        if "strength" in body:
            try:
                out["strength"] = round(max(0.05, min(1.0, float(body.get("strength")))), 3)
            except (TypeError, ValueError):
                raise ClusterError("strength must be a number between 0.05 and 1.") from None
        if "refmod_settings" in body:
            rm = dict(out.get("refmod") or {})
            rm["settings"] = normalize_refmod_settings(body.get("refmod_settings"))
            out["refmod"] = rm
        if "cover_member_id" in body:
            cover = str(body.get("cover_member_id") or "")
            if cover and not any(m.get("id") == cover for m in out.get("members") or []):
                raise ClusterError("Cover must be one of the subject's media.")
            out["cover_member_id"] = cover or None
        return out

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        base = {"members": [], "use_refmod": True, "strength": 1.0, "description": "", "aliases": [],
                "refmod": {"status": "none", "settings": normalize_refmod_settings(None)}}
        data = self.apply_fields(base, body, creating=True)
        saved = self.store.save_subject(data)
        self.subject_dir(saved["id"]).mkdir(parents=True, exist_ok=True)
        return saved

    def update(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        subject = self._get(sid)
        data = self.apply_fields(subject, body, creating=False)
        return self.store.save_subject(data)

    def delete(self, sid: str) -> bool:
        subject = self.store.get_subject(sid)
        if not subject:
            return False
        self.store.delete_subject(sid)
        shutil.rmtree(self.subject_dir(sid), ignore_errors=True)
        for p in self.refmod_files(subject):
            p.unlink(missing_ok=True)
        return True

    def _get(self, sid: str) -> dict[str, Any]:
        subject = self.store.get_subject(sid)
        if not subject:
            raise KeyError(sid)
        return subject

    # ------------------------------------------------------------ members

    def add_member_file(self, sid: str, src: Path, filename: str, *, move: bool = False) -> dict[str, Any]:
        """Ingest one media file (file work + store update in one call)."""
        subject = self._get(sid)
        records = self.prepare_member(sid, src, filename, members=subject.get("members") or [], move=move)
        return self.attach_members(sid, records)

    def prepare_member(self, sid: str, src: Path, filename: str, *, members: list[dict[str, Any]],
                       move: bool = False) -> list[dict[str, Any]]:
        """File work only (safe in a worker thread): copy/strip, thumbnail, probe.

        A clip is stored silent; its sound becomes a separate, disabled audio member
        the user can enable as the subject's voice."""
        kind = kind_for(filename) or kind_for(src)
        if kind is None:
            raise ClusterError("Unsupported file type. Use an image, video or audio file.")
        if sum(1 for m in members if m.get("kind") == kind) >= H3_LIMITS[kind]:
            raise ClusterError(f"A subject holds at most {H3_LIMITS[kind]} {kind} files "
                               f"(one MiniMax H3 render's worth). Remove one first.")
        d = self.subject_dir(sid)
        d.mkdir(parents=True, exist_ok=True)
        mid = f"mem_{uuid.uuid4().hex[:12]}"
        ext = Path(filename).suffix.lower() or Path(src).suffix.lower()
        dest = d / f"{mid}{ext}"
        records: list[dict[str, Any]] = []
        try:
            if kind == "video":
                dest = strip_video_audio(Path(src), dest)
            elif move:
                shutil.move(str(src), dest)
            else:
                shutil.copy2(src, dest)
            records.append(self._member_record(mid, kind, dest, filename))
            if kind == "video" and sum(1 for m in members if m.get("kind") == "audio") < H3_LIMITS["audio"]:
                aid = f"mem_{uuid.uuid4().hex[:12]}"
                apath = d / f"{aid}.flac"
                if extract_audio(Path(src), apath):
                    rec = self._member_record(aid, "audio", apath, f"{Path(filename).stem} (sound).flac")
                    rec.update({"enabled": False, "role": "voice",
                                "note": "Sound from the clip; enable it to use it as a voice or sound reference."})
                    records.append(rec)
        except Exception:
            self.discard_files(records)
            for p in d.glob(f"{mid}*"):
                p.unlink(missing_ok=True)
            raise
        finally:
            if move and kind == "video":
                Path(src).unlink(missing_ok=True)
        return records

    def discard_files(self, records: list[dict[str, Any]]) -> None:
        for rec in records:
            for key in ("path", "thumb_path"):
                if rec.get(key):
                    p = Path(rec[key]).resolve()
                    if p.is_relative_to(self.root):
                        p.unlink(missing_ok=True)

    def attach_members(self, sid: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Store update for prepared members; re-checks the limits against the current subject."""
        try:
            subject = self._get(sid)
        except KeyError:
            self.discard_files(records)
            raise
        members = list(subject.get("members") or [])
        for rec in records:
            if sum(1 for m in members if m.get("kind") == rec["kind"]) >= H3_LIMITS[rec["kind"]]:
                if rec is records[0]:
                    self.discard_files(records)
                    raise ClusterError(f"A subject holds at most {H3_LIMITS[rec['kind']]} {rec['kind']} files.")
                self.discard_files([rec])  # the optional clip sound no longer fits: drop it
                continue
            members.append(rec)
        subject["members"] = members
        first = records[0] if records else None
        if first and not subject.get("cover_member_id") and first["kind"] in ("image", "video"):
            subject["cover_member_id"] = first["id"]
        return self.store.save_subject(subject)

    def _member_record(self, mid: str, kind: str, path: Path, filename: str) -> dict[str, Any]:
        thumb = path.with_name(f"{mid}.thumb.jpg")
        try:
            w, h, dur = self.thumbnail(path, thumb, kind)
        except Exception as exc:  # unreadable media: reject rather than store a broken member
            path.unlink(missing_ok=True)
            raise ClusterError(f"Could not read {filename}: {exc}") from exc
        return {
            "id": mid,
            "kind": kind,
            "filename": Path(filename).name[:120],
            "mime": mimetypes.guess_type(path.name)[0] or "",
            "path": str(path),
            "thumb_path": str(thumb) if thumb.is_file() else "",
            "width": int(w),
            "height": int(h),
            "duration_s": round(float(dur), 2),
            "size": path.stat().st_size,
            "role": DEFAULT_ROLE[kind],
            "enabled": True,
            "trim": None,
            "added_at": time.time(),
        }

    def update_member(self, sid: str, mid: str, body: dict[str, Any]) -> dict[str, Any]:
        subject = self._get(sid)
        members = list(subject.get("members") or [])
        idx = next((i for i, m in enumerate(members) if m.get("id") == mid), None)
        if idx is None:
            raise KeyError(mid)
        m = dict(members[idx])
        if "enabled" in body:
            want = bool(body["enabled"])
            if want and not m.get("enabled", True):
                active = sum(1 for x in members if x.get("kind") == m["kind"] and x.get("enabled", True))
                if active >= H3_LIMITS[m["kind"]]:
                    raise ClusterError(f"At most {H3_LIMITS[m['kind']]} enabled {m['kind']} files per subject.")
            m["enabled"] = want
        if "role" in body:
            role = str(body.get("role") or "")
            m["role"] = role if role in ROLES else "other"
        if "note" in body:
            m["note"] = str(body.get("note") or "").strip()[:300]
        if "trim" in body:
            m["trim"] = None
            raw = body.get("trim")
            if m.get("kind") == "video" and isinstance(raw, (list, tuple)) and len(raw) == 2:
                try:
                    start, end = max(0.0, float(raw[0])), float(raw[1])
                except (TypeError, ValueError):
                    raise ClusterError("trim must be [start, end] in seconds.") from None
                if end > start:
                    m["trim"] = [round(start, 3), round(end, 3)]
        members[idx] = m
        subject["members"] = members
        return self.store.save_subject(subject)

    def move_member(self, sid: str, mid: str, offset: int) -> dict[str, Any]:
        subject = self._get(sid)
        members = list(subject.get("members") or [])
        idx = next((i for i, m in enumerate(members) if m.get("id") == mid), None)
        if idx is None:
            raise KeyError(mid)
        new = max(0, min(len(members) - 1, idx + int(offset)))
        members.insert(new, members.pop(idx))
        subject["members"] = members
        return self.store.save_subject(subject)

    def delete_member(self, sid: str, mid: str) -> dict[str, Any]:
        subject = self._get(sid)
        members = list(subject.get("members") or [])
        gone = next((m for m in members if m.get("id") == mid), None)
        if gone is None:
            raise KeyError(mid)
        for key in ("path", "thumb_path"):
            if gone.get(key):
                p = Path(gone[key]).resolve()
                if p.is_relative_to(self.root):
                    p.unlink(missing_ok=True)
        subject["members"] = [m for m in members if m.get("id") != mid]
        if subject.get("cover_member_id") == mid:
            subject["cover_member_id"] = None
        return self.store.save_subject(subject)

    # ------------------------------------------------------------ RefMod state

    def mark_compiling(self, sid: str, prompt_id: str, settings: dict[str, Any]) -> dict[str, Any]:
        subject = self._get(sid)
        rm = dict(subject.get("refmod") or {})
        rm.update({
            "status": "compiling",
            "prompt_id": prompt_id,
            "settings": normalize_refmod_settings(settings),
            "pending_sig": members_signature(subject.get("members") or []),
            "started_at": time.time(),
            "error": "",
        })
        subject["refmod"] = rm
        return self.store.save_subject(subject)

    def finish_compile(self, sid: str, details: dict[str, Any] | None, error: str = "") -> dict[str, Any] | None:
        subject = self.store.get_subject(sid)
        if not subject:
            return None
        rm = dict(subject.get("refmod") or {})
        rm.pop("prompt_id", None)
        rm.pop("started_at", None)
        sig = rm.pop("pending_sig", None)
        path = self.refmod_path(sid)
        reported = Path(str((details or {}).get("path") or "")).expanduser()
        if not path.is_file() and str(reported) not in ("", ".") and self._is_subject_refmod(reported.resolve(), sid) \
                and reported.is_file():
            path = reported.resolve()
        if error or not details or not path.is_file():
            rm.update({"status": "error", "error": error or "The RefMod file was not written."})
        else:
            rm.update({
                "status": "ready",
                "error": "",
                "name": refmod_name(sid),
                "path": str(path),
                "members_sig": sig,
                "visual_tokens": _int_or_none(details.get("visual_tokens")),
                "audio_tokens": _int_or_none(details.get("audio_tokens")),
                "bytes": path.stat().st_size,
                "compiled_at": time.time(),
                "members": details.get("members") or [],
            })
        subject["refmod"] = rm
        return self.store.save_subject(subject)

    def remove_refmod(self, sid: str) -> dict[str, Any]:
        subject = self._get(sid)
        for p in self.refmod_files(subject):
            p.unlink(missing_ok=True)
        rm = {"status": "none", "settings": normalize_refmod_settings((subject.get("refmod") or {}).get("settings"))}
        subject["refmod"] = rm
        return self.store.save_subject(subject)

    def wipe_files(self) -> int:
        """Delete every subject folder and Keystone's compiled RefMods (studio reset)."""
        removed = 0
        for base in (self.root, (self.refmods_root / "keystone").resolve()):
            if not base.is_dir():
                continue
            for item in list(base.iterdir()):
                try:
                    if item.is_dir() and not item.is_symlink():
                        removed += sum(1 for f in item.rglob("*") if f.is_file())
                        shutil.rmtree(item)
                    else:
                        item.unlink(missing_ok=True)
                        removed += 1
                except OSError as exc:
                    LOGGER.warning("[cluster] Could not remove %s: %s", item.name, exc)
        return removed

    def discard_refmod_files(self, sid: str, details: dict[str, Any] | None = None) -> None:
        """Drop a compile's output nobody wants any more (removed or deleted meanwhile)."""
        paths = [self.refmod_path(sid)]
        reported = str((details or {}).get("path") or "")
        if reported:
            p = Path(reported).expanduser().resolve()
            if self._is_subject_refmod(p, sid):
                paths.append(p)
        for p in paths:
            p.unlink(missing_ok=True)

    def recover_interrupted(self, active_prompt_ids: set[str]) -> int:
        """Compiles the server lost track of (a restart, or a vault lock when one finished):
        keep a file written since the compile started, else mark them failed."""
        n = 0
        for subject in self.store.list_subjects():
            rm = subject.get("refmod") or {}
            if rm.get("status") != "compiling" or rm.get("prompt_id") in active_prompt_ids:
                continue
            sid = str(subject["id"])
            started = float(rm.get("started_at") or 0.0)
            found = next((p for p in self.refmod_files(subject) if p.is_file() and p.stat().st_mtime >= started), None)
            if found is not None:
                self.finish_compile(sid, {"name": refmod_name(sid), "path": str(found)})
            else:
                self.finish_compile(sid, None, "The compile was interrupted (studio restarted or ComfyUI stopped). Compile again.")
            n += 1
        return n
