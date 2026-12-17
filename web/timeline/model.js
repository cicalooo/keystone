// Timeline edit model (see web/timeline/README.md): pure functions over a plain project object, no DOM and
// no fetch, so the editor renders from state and undo is a snapshot stack. Clips on a track are
// contiguous: each starts where the one before it ends. Every operation returns a new project.

export const MIN_CLIP = 0.1; // seconds: the shortest clip a trim or split may leave

export function emptyProject() {
  return { version: 1, name: "Untitled cut", tracks: [{ id: "v1", kind: "video", clips: [] }] };
}

/** A loaded project if it has the expected shape, else a fresh one. */
export function normalizeProject(p) {
  const clips = p?.tracks?.[0]?.clips;
  return Array.isArray(clips) ? p : emptyProject();
}

let idSeq = 0;
const newClipId = () => `clip_${Date.now().toString(36)}${(idSeq++).toString(36)}`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const clipsOf = (p) => p.tracks[0].clips;
export const clipLength = (c) => c.out - c.in;

export function projectDuration(p) {
  return clipsOf(p).reduce((t, c) => t + clipLength(c), 0);
}

/** Start time of every clip on the main track. */
export function clipStarts(p) {
  let t = 0;
  return clipsOf(p).map((c) => {
    const start = t;
    t += clipLength(c);
    return start;
  });
}

/** The clip under timeline time t: { clip, index, start, offset }; the last clip holds the very end. null when empty. */
export function locate(p, t) {
  const clips = clipsOf(p);
  let start = 0;
  for (let i = 0; i < clips.length; i++) {
    const len = clipLength(clips[i]);
    if (t < start + len || i === clips.length - 1) {
      return { clip: clips[i], index: i, start, offset: clamp(t - start, 0, len) };
    }
    start += len;
  }
  return null;
}

/** Insert a source video ({ rel_path, url, filename, duration }) whole, at index `at` (default: the end). */
export function addClip(p, src, at = clipsOf(p).length) {
  const q = structuredClone(p);
  const duration = Math.max(MIN_CLIP, Number(src.duration) || 0);
  clipsOf(q).splice(clamp(at, 0, clipsOf(q).length), 0, {
    id: newClipId(),
    rel_path: src.rel_path,
    url: src.url,
    filename: src.filename || src.rel_path,
    duration,
    in: 0,
    out: duration,
  });
  return q;
}

/** Move the clip at `from` so it ends up at index `to`. */
export function moveClip(p, from, to) {
  if (from === to) return p;
  const q = structuredClone(p);
  const [c] = clipsOf(q).splice(from, 1);
  clipsOf(q).splice(clamp(to, 0, clipsOf(q).length), 0, c);
  return q;
}

/** Set a clip's in and/or out point (seconds into its source), kept inside the source and at least MIN_CLIP long. */
export function trimClip(p, index, { in: tin, out: tout } = {}) {
  const q = structuredClone(p);
  const c = clipsOf(q)[index];
  if (!c) return p;
  if (tin !== undefined) c.in = clamp(Number(tin) || 0, 0, c.out - MIN_CLIP);
  if (tout !== undefined) c.out = clamp(Number(tout) || 0, c.in + MIN_CLIP, c.duration);
  return q;
}

/** Cut the clip under time t in two. A cut closer than MIN_CLIP to an edge changes nothing. */
export function splitClip(p, t) {
  const hit = locate(p, t);
  if (!hit || hit.offset < MIN_CLIP || clipLength(hit.clip) - hit.offset < MIN_CLIP) return p;
  const q = structuredClone(p);
  const left = clipsOf(q)[hit.index];
  const cut = left.in + hit.offset;
  clipsOf(q).splice(hit.index + 1, 0, { ...left, id: newClipId(), in: cut });
  left.out = cut;
  return q;
}

export function removeClip(p, index) {
  if (!clipsOf(p)[index]) return p;
  const q = structuredClone(p);
  clipsOf(q).splice(index, 1);
  return q;
}

/** The clip list /api/media/concat renders for an export. */
export function exportClips(p) {
  return clipsOf(p).map((c) => ({ rel_path: c.rel_path, in: c.in, out: c.out }));
}
