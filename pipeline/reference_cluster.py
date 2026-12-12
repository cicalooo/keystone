"""Reference Cluster: saved subjects (people, objects, concepts) for MiniMax H3 REF2VA.

A subject is a named entry with reference media (images, clips, audio) and an
optional compiled RefMod. Chat pulls subjects in two ways:

* explicitly: the user picks them or types ``@handle``; the LLM sees their media;
* from the catalog: the LLM writes ``@handle`` for a saved subject it was told about.

The LLM never numbers subject references itself. This module assigns the final
``<Picture N>`` / ``<Video N>`` / ``<Audio N>`` labels in the same order the
render graph builds them (see ``keystone_nodes/reference.py::_build_refs``)
and rewrites ``@handle`` mentions into those labels.

Per kind, the render order is: attachments, then subjects rendered from their
media (in subject order), then subjects rendered from a RefMod (in subject
order, after all wired sockets of that kind).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

HANDLE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# @handle or @handle:voice; not part of an e-mail address or a longer word.
MENTION_RE = re.compile(r"(?<![\w@.])@([A-Za-z0-9][A-Za-z0-9_-]{0,31})(?::(voice|audio))?(?![\w-])")
DIALOGUE_RE = re.compile(r"<d>.*?</d>", re.S | re.I)
LABEL_RE = re.compile(r"<(Picture|Video|Audio) (\d+)>")

CATEGORIES = ("person", "character", "creature", "object", "vehicle", "place", "style", "concept", "voice", "other")
ROLES = ("appearance", "outfit", "motion", "environment", "style", "voice", "sound", "other")
KINDS = ("image", "video", "audio")
H3_LIMITS = {"image": 9, "video": 3, "audio": 3}
CATALOG_MAX = 60
CATALOG_DESC_CHARS = 220
REFMOD_MODES = ("full", "compressed")
REFMOD_DEFAULTS: dict[str, Any] = {
    "mode": "full",
    "image_size": "0.4MP",
    "video_size": "0.15MP",
    "video_max_seconds": 5.0,
    "grid": 16,
    "refine_steps": 200,
    "audio_max_seconds": 15.0,
}
_LABEL_WORD = {"image": "Picture", "video": "Video", "audio": "Audio"}


class ClusterError(ValueError):
    """A subject request that cannot be honored (bad input, too many references)."""


# ---------------------------------------------------------------- validation

def slugify_handle(text: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(text or "").strip().lower()).strip("-_")
    slug = re.sub(r"-{2,}", "-", slug)[:32].strip("-_")
    return slug or "subject"


def normalize_handle(handle: str) -> str:
    h = str(handle or "").strip().lstrip("@").lower()
    if not HANDLE_RE.match(h):
        raise ClusterError("A handle is 1-32 characters: lowercase letters, digits, '-' or '_', "
                           "starting with a letter or digit.")
    return h


def normalize_refmod_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw or {}
    out = dict(REFMOD_DEFAULTS)
    mode = str(raw.get("mode") or out["mode"])
    out["mode"] = mode if mode in REFMOD_MODES else "full"
    if str(raw.get("image_size") or "") in ("0.2MP", "0.4MP", "0.6MP", "1.0MP", "2.0MP"):
        out["image_size"] = str(raw["image_size"])
    if str(raw.get("video_size") or "") in ("0.1MP", "0.15MP", "0.2MP", "0.4MP"):
        out["video_size"] = str(raw["video_size"])

    def _num(key: str, lo: float, hi: float, cast=float):
        try:
            return cast(max(lo, min(hi, float(raw.get(key, out[key])))))
        except (TypeError, ValueError):
            return out[key]

    out["video_max_seconds"] = round(_num("video_max_seconds", 0.25, 30.0), 2)
    out["grid"] = int(_num("grid", 2, 128, int)) // 2 * 2 or 2
    out["refine_steps"] = _num("refine_steps", 0, 5000, int)
    out["audio_max_seconds"] = round(_num("audio_max_seconds", 0.5, 120.0), 2)
    return out


def members_signature(members: Iterable[dict[str, Any]]) -> str:
    """Identity of the enabled media a RefMod was compiled from (stale when it changes)."""
    rows = [
        [m.get("id"), m.get("kind"), list(m.get("trim") or []), int(m.get("size") or 0)]
        for m in members if m.get("enabled", True)
    ]
    return hashlib.sha1(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]


def enabled_members(subject: dict[str, Any], kinds: Iterable[str] = KINDS) -> list[dict[str, Any]]:
    wanted = set(kinds)
    return [m for m in subject.get("members") or [] if m.get("enabled", True) and m.get("kind") in wanted]


def refmod_state(subject: dict[str, Any]) -> str:
    """none | compiling | ready | stale | error."""
    rm = subject.get("refmod") or {}
    status = str(rm.get("status") or "none")
    if status == "ready" and rm.get("members_sig") != members_signature(subject.get("members") or []):
        return "stale"
    return status


def render_route(subject: dict[str, Any]) -> str:
    """'refmod' when a fresh compiled RefMod is used, else 'media'."""
    if subject.get("use_refmod", True) and refmod_state(subject) == "ready" and (subject.get("refmod") or {}).get("name"):
        return "refmod"
    return "media"


# ---------------------------------------------------------------- mentions

def find_mentions(text: str) -> list[tuple[str, str]]:
    """Ordered unique (handle, part) pairs; part is 'visual' or 'voice'. Dialogue is ignored."""
    seen: list[tuple[str, str]] = []
    for m in MENTION_RE.finditer(DIALOGUE_RE.sub(" ", str(text or ""))):
        pair = (m.group(1).lower(), "voice" if m.group(2) else "visual")
        if pair not in seen:
            seen.append(pair)
    return seen


def mentioned_handles(text: str) -> list[str]:
    out: list[str] = []
    for handle, _ in find_mentions(text):
        if handle not in out:
            out.append(handle)
    return out


def join_labels(labels: list[str]) -> str:
    if len(labels) <= 1:
        return labels[0] if labels else ""
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def rewrite_mentions(text: str, labels_by_handle: dict[str, dict[str, list[str]]],
                     names: dict[str, str] | None = None) -> str:
    """Replace ``@handle`` / ``@handle:voice`` with reference labels, outside ``<d>`` dialogue.

    ``names`` maps handles that have no references in this render (for example a
    subject dropped for exceeding the H3 limits) to plain text."""
    def sub(m: re.Match[str]) -> str:
        entry = labels_by_handle.get(m.group(1).lower())
        if not entry:
            return (names or {}).get(m.group(1).lower(), m.group(0))
        visual, audio = entry.get("visual") or [], entry.get("audio") or []
        chosen = audio if m.group(2) else (visual or audio)
        return join_labels(chosen) if chosen else m.group(0)

    src = str(text or "")
    out, pos = [], 0
    for d in DIALOGUE_RE.finditer(src):
        out.append(MENTION_RE.sub(sub, src[pos:d.start()]))
        out.append(d.group(0))
        pos = d.end()
    out.append(MENTION_RE.sub(sub, src[pos:]))
    return "".join(out)


def remap_labels(text: str, mapping: dict[str, str]) -> str:
    """Rename ``<Picture N>``-style labels in one pass (so 2->3 and 3->2 do not collide)."""
    if not mapping or all(k == v for k, v in mapping.items()):
        return str(text or "")
    return LABEL_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), str(text or ""))


def label_mapping(previous: Iterable[dict[str, Any]] | None, plan: "ReferencePlan") -> dict[str, str]:
    """Old label -> new label for subjects whose references moved since ``previous``
    (subject summaries with ``labels``, as stored with a chat reply)."""
    current = {str(p.subject.get("id")): p.labels for p in plan.subjects}
    mapping: dict[str, str] = {}
    for prev in previous or []:
        now = current.get(str(prev.get("id")))
        if not now:
            continue
        for part in ("visual", "audio"):
            for old, new in zip((prev.get("labels") or {}).get(part) or [], now.get(part) or []):
                if old != new:
                    mapping[old] = new
    return mapping


# ---------------------------------------------------------------- reference plan

@dataclass
class SubjectPlan:
    subject: dict[str, Any]
    route: str
    labels: dict[str, list[str]] = field(default_factory=lambda: {"visual": [], "audio": []})
    members: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        s = self.subject
        return {
            "id": s.get("id"),
            "handle": s.get("handle"),
            "name": s.get("name"),
            "category": s.get("category"),
            "route": self.route,
            "labels": {k: list(v) for k, v in self.labels.items()},
        }


@dataclass
class ReferencePlan:
    subjects: list[SubjectPlan]
    counts: dict[str, int]
    extra_images: list[str]
    extra_videos: list[str]
    extra_audios: list[str]
    video_trims: dict[str, list[float]]
    refmods: list[dict[str, Any]]
    llm_attachments: list[dict[str, Any]]

    @property
    def labels_by_handle(self) -> dict[str, dict[str, list[str]]]:
        return {str(p.subject.get("handle")): p.labels for p in self.subjects}

    def subject_ids(self) -> list[str]:
        return [str(p.subject.get("id")) for p in self.subjects]

    def summaries(self) -> list[dict[str, Any]]:
        return [p.summary() for p in self.subjects]


def _attachment_counts(attachments: list[dict[str, Any]], soundtrack_count: int) -> dict[str, int]:
    return {
        "image": sum(1 for a in attachments if a.get("kind") == "image"),
        "video": sum(1 for a in attachments if a.get("kind") == "video"),
        # Kept video soundtracks take the first <Audio> numbers (see reference_audio_labels).
        "audio": soundtrack_count + sum(1 for a in attachments if a.get("kind") == "audio"),
    }


def plan_references(attachments: list[dict[str, Any]] | None, subjects: list[dict[str, Any]] | None,
                    *, soundtrack_count: int = 0, enforce_limits: bool = True) -> ReferencePlan:
    """Assign labels to subject references after the attachments, mirroring the render graph.

    ``soundtrack_count`` is the number of attachment videos whose own audio is
    kept as a reference (each takes an <Audio> label before standalone audio).
    Subject clips are stored without sound, so they never add one.
    """
    attachments = list(attachments or [])
    counts = _attachment_counts(attachments, soundtrack_count)
    added = {k: 0 for k in KINDS}
    plans = [SubjectPlan(subject=s, route=render_route(s)) for s in subjects or []]

    def take(kind: str) -> str:
        counts[kind] += 1
        added[kind] += 1
        return f"<{_LABEL_WORD[kind]} {counts[kind]}>"

    extra = {"image": [], "video": [], "audio": []}
    trims: dict[str, list[float]] = {}
    refmods: list[dict[str, Any]] = []
    llm_media: list[dict[str, Any]] = []
    # Media-routed subjects go into the wired sockets right after the attachments...
    for kind in KINDS:
        for plan in plans:
            if plan.route != "media":
                continue
            for m in enabled_members(plan.subject, (kind,)):
                label = take(kind)
                plan.labels["audio" if kind == "audio" else "visual"].append(label)
                plan.members.append(m)
                extra[kind].append(str(m["path"]))
                if kind == "video" and m.get("trim"):
                    trims[str(m["path"])] = [float(m["trim"][0]), float(m["trim"][1])]
                llm_media.append(_llm_attachment(plan.subject, m, label))
        # ...RefMod-routed subjects follow all wired references of the same kind.
        for plan in plans:
            if plan.route != "refmod":
                continue
            for m in enabled_members(plan.subject, (kind,)):
                label = take(kind)
                plan.labels["audio" if kind == "audio" else "visual"].append(label)
                plan.members.append(m)
                llm_media.append(_llm_attachment(plan.subject, m, label))
    for plan in plans:
        if plan.route == "refmod":
            refmods.append({
                "name": str(plan.subject["refmod"]["name"]),
                "strength": float(plan.subject.get("strength", 1.0) or 0.0),
                "components": "All",
            })
    if enforce_limits:
        # Soundtracks of attachment videos ride on their video and do not use an audio slot.
        used = {"image": counts["image"], "video": counts["video"], "audio": counts["audio"] - soundtrack_count}
        over = [f"{used[k]} {_LABEL_WORD[k].lower()}s (max {H3_LIMITS[k]})" for k in KINDS
                if used[k] > H3_LIMITS[k] and added[k]]
        if over:
            raise ClusterError("Too many references for one MiniMax H3 render: " + ", ".join(over)
                               + ". Disable some subject media or remove attachments.")
    return ReferencePlan(
        subjects=plans,
        counts=dict(counts),
        extra_images=extra["image"],
        extra_videos=extra["video"],
        extra_audios=extra["audio"],
        video_trims=trims,
        refmods=refmods,
        llm_attachments=llm_media,
    )


def _llm_attachment(subject: dict[str, Any], member: dict[str, Any], label: str) -> dict[str, Any]:
    """A subject member shaped like a chat attachment, for the vision LLM."""
    att = {
        "id": member.get("id"),
        "kind": member.get("kind"),
        "path": member.get("path"),
        "filename": member.get("filename") or "",
        "duration_s": member.get("duration_s") or 0.0,
        "subject_handle": subject.get("handle"),
        "subject_name": subject.get("name"),
        "subject_role": member.get("role") or "",
        "subject_label": label,
    }
    if member.get("kind") == "video" and member.get("trim"):
        att["trim_start"], att["trim_end"] = float(member["trim"][0]), float(member["trim"][1])
    return att


@dataclass
class FinalPrompt:
    text: str
    plan: ReferencePlan
    pulled: list[dict[str, Any]]
    skipped: list[dict[str, Any]]


def finalize_prompt(text: str, attachments: list[dict[str, Any]] | None, explicit: list[dict[str, Any]],
                    pulled: list[dict[str, Any]] | None = None, *, soundtrack_count: int = 0,
                    previous: Iterable[dict[str, Any]] | None = None) -> FinalPrompt:
    """Turn an LLM (or user-edited) prompt into its render form.

    Pulled subjects are added in order while they fit the H3 limits; the rest are
    skipped and their @handles become plain names. Labels of subjects in
    ``previous`` (what the prompt was written against) are remapped to the final
    plan, then every @handle is replaced with its labels. ``explicit`` must fit:
    ClusterError propagates.
    """
    chosen = list(explicit)
    plan = plan_references(attachments, chosen, soundtrack_count=soundtrack_count)
    added: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for subject in pulled or []:
        if subject in chosen or not enabled_members(subject):
            continue
        try:
            plan = plan_references(attachments, chosen + [subject], soundtrack_count=soundtrack_count)
        except ClusterError:
            skipped.append(subject)
            continue
        chosen.append(subject)
        added.append(subject)
    out = remap_labels(text, label_mapping(previous, plan))
    names = {str(s.get("handle")): str(s.get("name") or s.get("handle")) for s in skipped}
    out = rewrite_mentions(out, plan.labels_by_handle, names)
    return FinalPrompt(text=out, plan=plan, pulled=added, skipped=skipped)


# ---------------------------------------------------------------- LLM text

def _counts_text(subject: dict[str, Any]) -> str:
    n = {k: len(enabled_members(subject, (k,))) for k in KINDS}
    parts = []
    if n["image"]:
        parts.append(f"{n['image']} image{'s' if n['image'] != 1 else ''}")
    if n["video"]:
        parts.append(f"{n['video']} clip{'s' if n['video'] != 1 else ''}")
    if n["audio"]:
        parts.append(f"{n['audio']} audio")
    return ", ".join(parts) or "no media"


def _short(text: str, limit: int = CATALOG_DESC_CHARS) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def attached_subjects_text(plan: ReferencePlan) -> str:
    """System-prompt lines for subjects whose media is attached to this turn."""
    if not plan.subjects:
        return ""
    lines = ["Attached Reference Cluster subjects (their media is shown with these labels; define each as a "
             "<Subject N> in subject_definitions using the labels below):"]
    for p in plan.subjects:
        s = p.subject
        labels = []
        if p.labels["visual"]:
            labels.append("visual " + join_labels(p.labels["visual"]))
        if p.labels["audio"]:
            labels.append("audio " + join_labels(p.labels["audio"]))
        desc = _short(s.get("description") or "")
        lines.append(f"- @{s.get('handle')} = {s.get('name')} ({s.get('category')}): "
                     f"{'; '.join(labels) or 'no enabled media'}." + (f" Notes: {desc}" if desc else ""))
    return "\n".join(lines)


def catalog_text(subjects: list[dict[str, Any]]) -> str:
    """System-prompt catalog of saved subjects the LLM may pull with @handle."""
    usable = [s for s in subjects if enabled_members(s)]
    if not usable:
        return ""
    shown = usable[:CATALOG_MAX]
    lines = [
        "Reference Cluster catalog — saved subjects you may pull into this render. To use one, write its "
        "@handle exactly where its reference label belongs, e.g. `<Subject 1> is the woman in @alice, with ...`; "
        "write `@handle:voice` where its audio reference belongs. The studio attaches that subject's references "
        "and replaces each @handle with the real <Picture N>/<Video N>/<Audio N> labels after your reply. "
        "Pull a subject only when the request clearly refers to it (by name, handle, or an unambiguous "
        "description); never invent handles. You cannot see these subjects: describe them from their notes.",
    ]
    for s in shown:
        desc = _short(s.get("description") or "")
        aliases = [a for a in (s.get("aliases") or []) if a]
        alias = f" (also: {', '.join(aliases[:4])})" if aliases else ""
        lines.append(f"- @{s.get('handle')} — {s.get('name')}{alias}, {s.get('category')}, {_counts_text(s)}"
                     + (f": {desc}" if desc else ""))
    if len(usable) > len(shown):
        lines.append(f"(+{len(usable) - len(shown)} more saved subjects not listed; the user can attach them with @handle.)")
    return "\n".join(lines)


def resolve_subjects(all_subjects: list[dict[str, Any]], ids: Iterable[str] = (),
                     handles: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Ordered unique subjects: explicit ids first, then handles; unknown entries are dropped."""
    by_id = {str(s.get("id")): s for s in all_subjects}
    by_handle = {str(s.get("handle")): s for s in all_subjects}
    out: list[dict[str, Any]] = []
    for sid in ids:
        s = by_id.get(str(sid))
        if s is not None and s not in out:
            out.append(s)
    for h in handles:
        s = by_handle.get(str(h).lower().lstrip("@"))
        if s is not None and s not in out:
            out.append(s)
    return out
