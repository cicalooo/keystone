# Timeline: front-end architecture and layout

The Timeline tab is the starting point for a full in-browser video editor. This
document describes the first version (built) and the structure later features fit
into (planned).

## Goals

- Put chat renders and joined video sequences into one place, in order, and play
  them back as a single cut.
- Basic edits: reorder, trim, split, delete, undo. Export to one MP4.
- Keep the edit model separate from the DOM, so multi-track, audio and transitions
  can be added later without rewriting the UI.

## Layout

```
┌ Timeline toolbar ─────────────────────────────────────────────────────────────┐
│ Project name  │ Undo Redo │ Split  Delete │ Zoom ─○── │           Export MP4  │
├───────────────┬───────────────────────────────────────────┬───────────────────┤
│ Media bin     │ Viewer                                    │ Clip inspector    │
│ video renders │ ┌───────────────────────────────────────┐ │ name              │
│ newest first  │ │                                       │ │ In   0.00 s       │
│ + to append   │ │            program monitor            │ │ Out  4.00 s       │
│ drag to place │ │                                       │ │ Length 4.00 s     │
│               │ └───────────────────────────────────────┘ │ Open in chat …    │
│               │  ◀  ▶  ▶▶   00:04.12 / 00:18.00           │                   │
├───────────────┴───────────────────────────────────────────┴───────────────────┤
│ ruler   0s        2s        4s        6s        8s        10s                 │
│ V1  [ clip 1      ][ clip 2 ][ clip 3            ]                            │
│      ▲ playhead (click the ruler or a lane to seek)                           │
└───────────────────────────────────────────────────────────────────────────────┘
```

- **Top row:** the bin on the left (fixed width), the viewer in the middle
  (flexible), the inspector on the right (fixed width). Below 1150px the inspector
  moves under the viewer. Below 900px the bin collapses to a strip.
- **Timeline strip:** full width, with a fixed height and its own horizontal
  scroll. The track header column stays pinned at the left.
- **Alignment:** controls align left, timecodes align right and use tabular digits
  so they don't jitter while playing.

## Visual language

- **Theme tokens only.** Every Studio theme has to work, so the timeline adds no
  colours of its own:
  - clips use `--accent-soft` fill with an `--accent-border` edge;
  - the selected clip gets a 2px `--accent` edge;
  - lanes sit on `--stage-bg`;
  - the playhead uses `--red`, the editor convention for "now".
- **Clip labels:** each clip is labelled with its order number and filename. The
  content is a real sequence, so numbering carries meaning.
- **Motion:** only in response to the user (drag, trim, playhead), never ambient.

## Modules

| File | Job | Depends on |
| --- | --- | --- |
| `web/timeline/model.js` | Pure edit model and operations. No DOM, no fetch. Unit-tested. | nothing |
| `web/timeline/editor.js` | Tab UI: bin, viewer, inspector, track, keyboard. Owns the playback loop. | model.js, `api`, toast |
| `server/app.py` `/api/timeline` | `GET`/`PUT` the project JSON (`state_dir/timeline.json`). | |
| `server/app.py` `/api/media/concat` | ffmpeg render of an ordered clip list to one MP4 in the output folder. Used by Export and by video-sequence joining. | ffmpeg |

`app.js` only calls `timeline.addClip(output)` (the "Add to timeline" buttons) and
`timeline.show()` on tab switch. The editor never reaches into chat state.

### Data model (`model.js`)

```js
project = {
  version: 1,
  name: "Untitled cut",
  tracks: [
    { id: "v1", kind: "video", clips: [
      { id, rel_path, url, filename, duration, in: 0, out: 4.0 }
    ]},
  ],
}
```

- A clip plays `[in, out)` of its source. Its length is `out - in`.
- Clips on a track are **contiguous** in this version: position = sum of the
  lengths before it, so there are no gaps and no overlaps. When free placement
  arrives, clips gain a `start` field and the version number goes up.
- Operations return a **new** project (`addClip`, `moveClip`, `trimClip`,
  `splitClip`, `removeClip`), and `history` keeps snapshots for undo/redo. This
  keeps rendering a pure function of state.
- `locate(project, t)` maps timeline time to `{clip, index, offset}`. Playback,
  seeking and Split all go through it.

### Playback

- One `<video>` element plays the clip under the playhead from `in + offset`.
- On `timeupdate`, reaching `out` loads the next clip.
- The playhead is drawn with `requestAnimationFrame` from
  `clipStart + (video.currentTime - in)`.

Shortcut: switching clips can show a short gap. A second, preloaded `<video>`
(A/B swap) would remove it; add that if a gapless preview matters before export.

### Export and joining

- `POST /api/media/concat {clips:[{rel_path, in, out}], name}` re-encodes with one
  ffmpeg filter graph. Per clip it does trim/atrim, scales and pads to the first
  clip's size, and fills silence (`anullsrc`) where a clip has no audio. It then
  concatenates and writes to `output/video/`, so the result shows in Output and in
  the bin.
- A video sequence in chat joins its clips through the same endpoint with no trims.
  The joined file is stored on the sequence's last assistant message
  (`h3_meta.sequence_cut`).

## Interaction map

| Action | Mouse | Keyboard |
| --- | --- | --- |
| Play / pause | ▶ button, click viewer | Space |
| Seek | click ruler or lane | ← → (1 frame at 24 fps), Shift for 1 s |
| Select clip | click clip | |
| Reorder | drag clip body | |
| Trim | drag clip left/right edge | |
| Split at playhead | Split | S |
| Delete clip | Delete | Delete / Backspace |
| Undo / redo | buttons | Ctrl+Z / Ctrl+Shift+Z |
| Append from bin | `+` on a bin item, or drag it onto the lane | |
| Append from chat / Output | "Add to timeline" icon | |

## Roadmap (not built)

1. **Gapless preview:** the A/B `<video>` swap described above.
2. **Stills:** images on the track with a default 3s length (export with
   `-loop 1`).
3. **Free placement:** a `start` per clip, gaps, snapping to clip edges and the
   playhead.
4. **More tracks:** V2 overlays (picture in picture), separate A1/A2 audio with
   per-clip gain and fades, and unlinking a clip's audio.
5. **Transitions:** cross-dissolve as a clip-pair property, exported with
   `xfade`/`acrossfade`.
6. **Titles and text:** a text clip type, previewed on a canvas over the viewer.
7. **Several projects:** `timeline.json` becomes a list, with a picker in the
   toolbar.
8. **Send back to chat:** a timeline frame or range as a `<Picture>`/`<Video>`
   reference for the next generation.
