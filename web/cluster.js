// Reference Cluster helpers shared by the composer and the References panel.
// Pure functions (no DOM): tested from tests/test_frontend_logic.mjs.
// MENTION_RE mirrors pipeline/reference_cluster.py so the composer previews the
// same subjects the server will attach.

export const MENTION_RE = /(?<![\w@.])@([A-Za-z0-9][A-Za-z0-9_-]{0,31})(?::(voice|audio))?(?![\w-])/g;
const DIALOGUE_RE = /<d>[\s\S]*?<\/d>/gi;
const HANDLE_CHARS = /^[A-Za-z0-9_-]*$/;

export const REFMOD_STATE_LABELS = {
  none: { label: "No RefMod", tone: "dim", hint: "Rendered from its media (VAE-encoded each render)." },
  compiling: { label: "Compiling…", tone: "info", hint: "ComfyUI is encoding this subject into a RefMod." },
  ready: { label: "RefMod ready", tone: "green", hint: "Renders reuse the saved latents: no VAE encode." },
  stale: { label: "RefMod stale", tone: "amber", hint: "Media changed since the compile: renders use the media until you compile again." },
  error: { label: "Compile failed", tone: "red", hint: "See the error, then compile again." },
};

/** Ordered unique [{handle, part}] mentions (part: "visual" | "voice"), ignoring <d>…</d> dialogue. */
export function findMentions(text) {
  const src = String(text || "").replace(DIALOGUE_RE, " ");
  const out = [];
  for (const m of src.matchAll(MENTION_RE)) {
    const handle = m[1].toLowerCase();
    const part = m[2] ? "voice" : "visual";
    if (!out.some((x) => x.handle === handle && x.part === part)) out.push({ handle, part });
  }
  return out;
}

/** Saved subjects mentioned in ``text`` (by @handle), in mention order. */
export function mentionedSubjects(text, subjects) {
  const byHandle = new Map((subjects || []).map((s) => [String(s.handle), s]));
  const out = [];
  for (const { handle } of findMentions(text)) {
    const s = byHandle.get(handle);
    if (s && !out.includes(s)) out.push(s);
  }
  return out;
}

/** The "@query" being typed at ``caret``, or null: {start, query}. */
export function mentionAtCaret(text, caret) {
  const src = String(text || "");
  const end = Math.max(0, Math.min(Number(caret) || 0, src.length));
  const at = src.lastIndexOf("@", end - 1);
  if (at < 0) return null;
  const query = src.slice(at + 1, end);
  if (query.length > 32 || !HANDLE_CHARS.test(query)) return null;
  const before = at > 0 ? src[at - 1] : "";
  if (before && /[\w@.]/.test(before)) return null;
  return { start: at, query };
}

/** Replace the "@query" at ``start`` with "@handle " and return the new text and caret. */
export function insertMention(text, caret, start, handle) {
  const src = String(text || "");
  const end = Math.max(start, Math.min(Number(caret) || 0, src.length));
  const tail = src.slice(end).replace(/^[A-Za-z0-9_-]*/, "");
  const ins = `@${handle}${tail.startsWith(" ") ? "" : " "}`;
  const next = src.slice(0, start) + ins + tail;
  // The caret goes past the space after the mention, ready for the next word.
  return { text: next, caret: start + `@${handle} `.length };
}

/** Subjects matching ``query`` (handle, name, aliases), best first. */
export function filterSubjects(subjects, query = "", { category = "", limit = 0 } = {}) {
  const q = String(query || "").trim().toLowerCase().replace(/^@/, "");
  const scored = [];
  for (const s of subjects || []) {
    if (category && s.category !== category) continue;
    const handle = String(s.handle || "").toLowerCase();
    const name = String(s.name || "").toLowerCase();
    const aliases = (s.aliases || []).map((a) => String(a).toLowerCase());
    let score = 0;
    if (!q) score = 1;
    else if (handle === q) score = 6;
    else if (handle.startsWith(q)) score = 5;
    else if (name.startsWith(q)) score = 4;
    else if (aliases.some((a) => a.startsWith(q))) score = 3;
    else if (handle.includes(q) || name.includes(q)) score = 2;
    else if (aliases.some((a) => a.includes(q)) || String(s.description || "").toLowerCase().includes(q)) score = 1;
    if (score) scored.push([score, s]);
  }
  scored.sort((a, b) => b[0] - a[0] || String(a[1].name || "").localeCompare(String(b[1].name || "")));
  const out = scored.map(([, s]) => s);
  return limit > 0 ? out.slice(0, limit) : out;
}

/**
 * Composer chips: picked subjects first, then ones only mentioned in the text.
 * Each entry: {subject, picked, mentioned}. Unknown ids are dropped.
 */
export function composerSubjectChips(pickedIds, text, subjects) {
  const byId = new Map((subjects || []).map((s) => [String(s.id), s]));
  const chips = [];
  for (const id of pickedIds || []) {
    const s = byId.get(String(id));
    if (s && !chips.some((c) => c.subject === s)) chips.push({ subject: s, picked: true, mentioned: false });
  }
  for (const s of mentionedSubjects(text, subjects)) {
    const chip = chips.find((c) => c.subject === s);
    if (chip) chip.mentioned = true;
    else chips.push({ subject: s, picked: false, mentioned: true });
  }
  return chips;
}

/** "2 images · 1 clip · 1 audio" for a subject's enabled media. */
export function subjectCountsText(counts) {
  const c = counts || {};
  const parts = [];
  if (c.image) parts.push(`${c.image} image${c.image === 1 ? "" : "s"}`);
  if (c.video) parts.push(`${c.video} clip${c.video === 1 ? "" : "s"}`);
  if (c.audio) parts.push(`${c.audio} audio`);
  return parts.join(" · ") || "no media";
}

/** Reference labels a reply assigned to a subject: "<Picture 2>, <Audio 1>". */
export function subjectLabelsText(summary) {
  const l = summary?.labels || {};
  return [...(l.visual || []), ...(l.audio || [])].join(", ");
}

export function refmodBadge(refmod) {
  const key = String(refmod?.state || "none");
  return { key, ...(REFMOD_STATE_LABELS[key] || REFMOD_STATE_LABELS.none) };
}

export function formatBytes(n) {
  const v = Number(n) || 0;
  if (v >= 1 << 30) return `${(v / (1 << 30)).toFixed(1)} GB`;
  if (v >= 1 << 20) return `${(v / (1 << 20)).toFixed(1)} MB`;
  if (v >= 1 << 10) return `${Math.round(v / (1 << 10))} KB`;
  return `${v} B`;
}

// The file types a subject takes; the server decides the kind by extension
// (server/cluster.py IMAGE_EXTS / VIDEO_EXTS / AUDIO_EXTS).
export const MEDIA_EXTS = {
  image: [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"],
  video: [".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"],
  audio: [".wav", ".mp3", ".flac", ".ogg", ".m4a"],
};
const MIME_EXT = {
  "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/bmp": ".bmp", "image/gif": ".gif",
  "video/mp4": ".mp4", "video/webm": ".webm", "video/x-matroska": ".mkv", "video/quicktime": ".mov",
  "video/x-msvideo": ".avi", "video/x-m4v": ".m4v",
  "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/vnd.wave": ".wav",
  "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/flac": ".flac", "audio/x-flac": ".flac",
  "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/aac": ".m4a",
};

/** "image" | "video" | "audio" | null for a file name or path. */
export function mediaKindForName(name) {
  const m = /\.[^./\\]+$/.exec(String(name || ""));
  const ext = m ? m[0].toLowerCase() : "";
  for (const [kind, exts] of Object.entries(MEDIA_EXTS)) if (exts.includes(ext)) return kind;
  return null;
}

/** Upload name for a File: keep a name the server can type by extension, otherwise take
 *  the extension from the MIME type (a pasted screenshot can arrive as "image" or "blob"). */
export function uploadNameFor(name, type) {
  const base = String(name || "").split(/[\\/]/).pop() || "";
  if (mediaKindForName(base)) return base;
  const ext = MIME_EXT[String(type || "").toLowerCase().split(";")[0].trim()];
  if (!ext) return base || "pasted";
  return `${base.replace(/\.[^.]*$/, "") || "pasted"}${ext}`;
}

/** Local media paths in a paste that carried no File objects: file:// lines of
 *  text/uri-list, or plain text that is nothing but absolute paths / file:// URIs
 *  (what file managers put on the clipboard). Non-media and remote URIs are dropped. */
export function clipboardLocalPaths(uriList = "", plain = "") {
  const out = [];
  const take = (line) => {
    const s = line.trim();
    let p = "";
    if (/^file:\/\//i.test(s)) {
      try {
        const u = new URL(s);
        if (!u.host || u.hostname === "localhost") p = decodeURIComponent(u.pathname);
      } catch { /* not a URI */ }
    } else if (s.startsWith("/")) {
      p = s;
    }
    if (p.startsWith("/") && mediaKindForName(p) && !out.includes(p)) out.push(p);
  };
  const uriLines = String(uriList || "").split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#"));
  uriLines.forEach(take);
  if (!out.length) {
    const lines = String(plain || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (lines.length && lines.every((l) => /^file:\/\//i.test(l) || l.startsWith("/"))) lines.forEach(take);
  }
  return out;
}

/** Subject ids + the labels a reply's prompt was written against, for /api/generate. */
export function subjectsForRender(meta) {
  const subjects = Array.isArray(meta?.subjects) ? meta.subjects.filter((s) => s && s.id) : [];
  const ids = Array.isArray(meta?.subject_ids) && meta.subject_ids.length
    ? meta.subject_ids.map(String)
    : subjects.map((s) => String(s.id));
  return { subject_ids: ids, subjects };
}
