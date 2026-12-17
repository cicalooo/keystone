// Timeline tab (web/timeline/README.md): media bin, viewer, clip inspector and one video track, drawn from the
// pure edit model in model.js. app.js only calls show() on tab switch and add(output) from the
// "Add to timeline" buttons.
import {
  addClip, clipLength, clipStarts, emptyProject, exportClips, locate, moveClip, normalizeProject,
  projectDuration, removeClip, splitClip, trimClip,
} from "./model.js";

const FRAME = 1 / 24; // arrow-key step; MiniMax H3 renders at 24 fps
const DRAG_TYPE = "application/x-keystone-output";
const RULER_STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120];

export const SVG_ADD_TO_TIMELINE = `<svg class="ui-ico" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3 6h11M3 12h8M3 18h8"/><path d="M18 11v8M14 15h8"/></svg>`;

export function formatTime(t) {
  const s = Math.max(0, Number(t) || 0);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(2).padStart(5, "0")}`;
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function probeDuration(url) {
  return new Promise((resolve, reject) => {
    const v = document.createElement("video");
    v.preload = "metadata";
    v.muted = true;
    v.onloadedmetadata = () => (Number.isFinite(v.duration) ? resolve(v.duration) : reject(new Error("unknown length")));
    v.onerror = () => reject(new Error("the video could not be read"));
    v.src = url;
  });
}

export function createTimelineEditor({ root, api, toast }) {
  let project = emptyProject();
  let loaded = false;
  let ready = null;
  let selected = -1;
  let pxPerSec = 80;
  let playing = false;
  let playT = 0; // timeline time under the playhead
  let cur = null; // { index, start, clip } loaded in the viewer
  let exporting = false;
  let saveTimer = null;
  const past = [];
  const future = [];

  root.innerHTML = `
    <div class="tl">
      <div class="tl-toolbar">
        <input class="tl-name" type="text" aria-label="Project name" placeholder="Untitled cut" maxlength="80" />
        <div class="tl-group">
          <button type="button" class="tl-btn" data-tl="undo" title="Undo (Ctrl+Z)">↶ Undo</button>
          <button type="button" class="tl-btn" data-tl="redo" title="Redo (Ctrl+Shift+Z)">↷ Redo</button>
        </div>
        <div class="tl-group">
          <button type="button" class="tl-btn" data-tl="split" title="Split the clip under the playhead (S)">Split</button>
          <button type="button" class="tl-btn" data-tl="delete" title="Delete the selected clip (Delete)">Delete</button>
        </div>
        <label class="tl-zoom" title="Zoom the track">Zoom <input type="range" min="20" max="320" value="80" data-tl="zoom" /></label>
        <span class="tl-spacer"></span>
        <button type="button" class="create-btn" data-tl="export" title="Render the cut to one MP4 in the output folder">Export MP4</button>
      </div>
      <div class="tl-top">
        <aside class="tl-bin" aria-label="Video renders">
          <div class="tl-pane-head"><span>Renders</span><button type="button" class="tl-icon-btn" data-tl="refresh" title="Reload renders" aria-label="Reload renders">↻</button></div>
          <div class="tl-bin-list"></div>
        </aside>
        <div class="tl-viewer">
          <div class="tl-screen">
            <video playsinline></video>
            <p class="tl-screen-empty">Add clips from Renders, or use <b>Add to timeline</b> on a video in Chat or Output.</p>
          </div>
          <div class="tl-transport">
            <button type="button" class="tl-btn" data-tl="start" title="Go to start (Home)" aria-label="Go to start">⏮</button>
            <button type="button" class="tl-btn tl-play" data-tl="play" title="Play / pause (Space)" aria-label="Play">▶</button>
            <button type="button" class="tl-btn" data-tl="end" title="Go to end (End)" aria-label="Go to end">⏭</button>
            <span class="tl-time"><span data-tl-now>0:00.00</span> / <span data-tl-total>0:00.00</span></span>
          </div>
        </div>
        <aside class="tl-inspector" aria-label="Clip details"></aside>
      </div>
      <div class="tl-tracks">
        <div class="tl-track-heads"><div class="tl-ruler-head"></div><div class="tl-track-head">V1</div></div>
        <div class="tl-scroll">
          <div class="tl-canvas">
            <div class="tl-ruler" title="Click or drag to move the playhead"></div>
            <div class="tl-lane" aria-label="Video track"></div>
            <div class="tl-insert" hidden></div>
            <div class="tl-playhead"></div>
          </div>
        </div>
      </div>
    </div>`;

  const q = (sel) => root.querySelector(sel);
  const btn = (name) => q(`[data-tl="${name}"]`);
  const video = q(".tl-screen video");
  const scroll = q(".tl-scroll");
  const canvas = q(".tl-canvas");
  const ruler = q(".tl-ruler");
  const lane = q(".tl-lane");
  const insertMark = q(".tl-insert");
  const playhead = q(".tl-playhead");
  const inspector = q(".tl-inspector");
  const binList = q(".tl-bin-list");
  const clips = () => project.tracks[0].clips;

  // ---------------------------------------------------------------- state, history, persistence

  function load() {
    ready ??= api("/api/timeline")
      .then((d) => {
        project = normalizeProject(d.project);
        loaded = true;
        render();
        seek(0);
      })
      .catch((err) => {
        ready = null; // retry on next use; never save over a project that failed to load
        toast(`Could not load the timeline: ${err.message || err}`, { tone: "error" });
      });
    return ready;
  }

  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      api("/api/timeline", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project }),
      }).catch((err) => toast(`Timeline not saved: ${err.message || err}`, { tone: "error" }));
    }, 400);
  }

  function commit(next) {
    if (!loaded || next === project) return;
    past.push(project);
    if (past.length > 200) past.shift();
    future.length = 0;
    project = next;
    changed();
  }

  function changed() {
    pause();
    selected = Math.min(selected, clips().length - 1);
    render();
    seek(playT);
    scheduleSave();
  }

  function undo() {
    if (!past.length) return;
    future.push(project);
    project = past.pop();
    changed();
  }

  function redo() {
    if (!future.length) return;
    past.push(project);
    project = future.pop();
    changed();
  }

  // ---------------------------------------------------------------- drawing

  function render() {
    const total = projectDuration(project);
    q(".tl-name").value = project.name || "";
    q("[data-tl-total]").textContent = formatTime(total);
    q(".tl-screen-empty").hidden = clips().length > 0;
    const starts = clipStarts(project);
    lane.innerHTML = clips().map((c, i) => `
      <div class="tl-clip${i === selected ? " is-selected" : ""}" data-index="${i}" title="${esc(c.filename)} (${formatTime(clipLength(c))})">
        <video src="${esc(c.url)}#t=${c.in.toFixed(2)}" preload="metadata" muted playsinline tabindex="-1"></video>
        <span class="tl-clip-label"><b>${i + 1}</b> ${esc(c.filename)}</span>
        <span class="tl-trim tl-trim-in" data-edge="in" title="Drag to trim the start"></span>
        <span class="tl-trim tl-trim-out" data-edge="out" title="Drag to trim the end"></span>
      </div>`).join("");
    layout(project, starts);
    renderInspector();
    btn("undo").disabled = !past.length;
    btn("redo").disabled = !future.length;
    btn("split").disabled = !clips().length;
    btn("delete").disabled = selected < 0;
    btn("export").disabled = !clips().length || exporting;
  }

  // Geometry only (clip positions, canvas width, ruler): cheap enough to run on every drag move.
  function layout(p, starts = clipStarts(p)) {
    const total = projectDuration(p);
    const width = Math.max(scroll.clientWidth, Math.ceil((total + 4) * pxPerSec));
    canvas.style.width = `${width}px`;
    p.tracks[0].clips.forEach((c, i) => {
      const el = lane.children[i];
      if (!el) return;
      el.style.left = `${starts[i] * pxPerSec}px`;
      el.style.width = `${Math.max(2, clipLength(c) * pxPerSec)}px`;
    });
    const step = RULER_STEPS.find((s) => s * pxPerSec >= 64) || 300;
    let marks = "";
    for (let t = 0; t * pxPerSec < width; t += step) {
      marks += `<span class="tl-tick" style="left:${t * pxPerSec}px">${formatTime(t).replace(/\.00$/, "")}</span>`;
    }
    ruler.innerHTML = marks;
    drawPlayhead();
  }

  function drawPlayhead() {
    playhead.style.transform = `translateX(${playT * pxPerSec}px)`;
    q("[data-tl-now]").textContent = formatTime(playT);
  }

  function renderInspector() {
    const c = clips()[selected];
    if (!c) {
      inspector.innerHTML = `
        <div class="tl-pane-head"><span>Cut</span></div>
        <div class="tl-insp-body">
          <p class="tl-insp-summary">${clips().length} clip${clips().length === 1 ? "" : "s"}, ${formatTime(projectDuration(project))}</p>
          <dl class="tl-keys">
            <dt>Space</dt><dd>Play or pause</dd>
            <dt>S</dt><dd>Split at the playhead</dd>
            <dt>Delete</dt><dd>Remove the selected clip</dd>
            <dt>← →</dt><dd>Step one frame, Shift for 1 s</dd>
            <dt>Ctrl+Z</dt><dd>Undo, Shift to redo</dd>
          </dl>
        </div>`;
      return;
    }
    inspector.innerHTML = `
      <div class="tl-pane-head"><span>Clip ${selected + 1}</span></div>
      <div class="tl-insp-body">
        <p class="tl-insp-name" title="${esc(c.rel_path)}">${esc(c.filename)}</p>
        <label class="tl-field"><span>In</span><input type="number" step="0.05" min="0" max="${c.out.toFixed(2)}" value="${c.in.toFixed(2)}" data-field="in" /><span>s</span></label>
        <label class="tl-field"><span>Out</span><input type="number" step="0.05" min="${c.in.toFixed(2)}" max="${c.duration.toFixed(2)}" value="${c.out.toFixed(2)}" data-field="out" /><span>s</span></label>
        <p class="tl-insp-row"><span>Length</span><span>${clipLength(c).toFixed(2)} s</span></p>
        <p class="tl-insp-row"><span>Source</span><span>${c.duration.toFixed(2)} s</span></p>
        <button type="button" class="tl-btn" data-tl-remove>Remove clip</button>
      </div>`;
    inspector.querySelectorAll("[data-field]").forEach((input) => input.addEventListener("change", () => {
      commit(trimClip(project, selected, { [input.dataset.field]: Number(input.value) }));
    }));
    inspector.querySelector("[data-tl-remove]").addEventListener("click", removeSelected);
  }

  // ---------------------------------------------------------------- playback

  function seek(t) {
    playT = clamp(t, 0, projectDuration(project));
    drawPlayhead();
    const hit = locate(project, playT);
    if (!hit) {
      cur = null;
      video.removeAttribute("src");
      delete video.dataset.src;
      video.load();
      return;
    }
    cue(hit, false);
  }

  function cue(hit, autoplay) {
    cur = { index: hit.index, start: hit.start, clip: hit.clip };
    const go = () => {
      video.currentTime = hit.clip.in + hit.offset;
      if (autoplay) video.play().catch(() => {});
    };
    if (video.dataset.src !== hit.clip.url) {
      video.dataset.src = hit.clip.url;
      video.src = hit.clip.url;
      video.addEventListener("loadedmetadata", go, { once: true });
    } else if (video.readyState >= 1) {
      go();
    } else {
      video.addEventListener("loadedmetadata", go, { once: true });
    }
  }

  // shortcut: one <video> swaps source between clips, so a cut between two files can show a brief gap;
  // an A/B pair of preloaded players removes it (web/timeline/README.md, roadmap 1).
  function tick() {
    if (!playing) return;
    if (cur && !video.seeking && video.readyState >= 2) {
      const c = cur.clip;
      playT = cur.start + Math.max(0, video.currentTime - c.in);
      if (video.currentTime >= c.out - 0.01 || video.ended) {
        const next = cur.start + clipLength(c);
        if (cur.index + 1 >= clips().length) {
          pause();
          playT = projectDuration(project);
        } else {
          playT = next;
          cue(locate(project, next + 1e-4), true);
        }
      }
      drawPlayhead();
    }
    requestAnimationFrame(tick);
  }

  function play() {
    if (!clips().length) return;
    if (playT >= projectDuration(project) - 0.02) playT = 0;
    playing = true;
    btn("play").textContent = "❚❚";
    btn("play").setAttribute("aria-label", "Pause");
    cue(locate(project, playT), true);
    requestAnimationFrame(tick);
  }

  function pause() {
    if (!playing) return;
    playing = false;
    video.pause();
    btn("play").textContent = "▶";
    btn("play").setAttribute("aria-label", "Play");
  }

  // ---------------------------------------------------------------- editing

  function removeSelected() {
    if (selected < 0) return;
    commit(removeClip(project, selected));
  }

  function timeAt(clientX) {
    return Math.max(0, (clientX - canvas.getBoundingClientRect().left) / pxPerSec);
  }

  // Where a clip dropped at time t lands among `rest` (the track without the dragged clip).
  function insertIndexAt(t, rest) {
    let start = 0;
    let index = 0;
    for (const c of rest) {
      if (start + clipLength(c) / 2 < t) index++;
      start += clipLength(c);
    }
    return index;
  }

  function showInsert(index, rest) {
    const x = rest.slice(0, index).reduce((s, c) => s + clipLength(c), 0) * pxPerSec;
    insertMark.style.transform = `translateX(${x}px)`;
    insertMark.hidden = false;
  }

  async function addFromOutput(out, at) {
    await load();
    if (!loaded) return false;
    try {
      const duration = await probeDuration(out.url);
      commit(addClip(project, { ...out, duration }, at));
      return true;
    } catch (err) {
      toast(`Could not add ${out.filename}: ${err.message || err}`, { tone: "error" });
      return false;
    }
  }

  lane.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const clipEl = e.target.closest(".tl-clip");
    if (!clipEl) {
      selected = -1;
      render();
      seek(timeAt(e.clientX));
      return;
    }
    e.preventDefault();
    const index = Number(clipEl.dataset.index);
    const edge = e.target.dataset.edge;
    const orig = clips()[index];
    const rest = clips().filter((_, k) => k !== index);
    const x0 = e.clientX;
    let moved = false;
    let draft = null;
    let target = index;
    selected = index;
    lane.querySelectorAll(".tl-clip").forEach((el) => el.classList.toggle("is-selected", el === clipEl));
    renderInspector();
    btn("delete").disabled = false;
    clipEl.setPointerCapture(e.pointerId);
    const onMove = (ev) => {
      const dx = ev.clientX - x0;
      if (!moved && Math.abs(dx) < 4) return;
      moved = true;
      if (edge) {
        draft = trimClip(project, index, edge === "in" ? { in: orig.in + dx / pxPerSec } : { out: orig.out + dx / pxPerSec });
        layout(draft);
      } else {
        clipEl.classList.add("is-dragging");
        clipEl.style.transform = `translateX(${dx}px)`;
        target = insertIndexAt(timeAt(ev.clientX), rest);
        showInsert(target, rest);
      }
    };
    const onUp = () => {
      clipEl.removeEventListener("pointermove", onMove);
      insertMark.hidden = true;
      clipEl.classList.remove("is-dragging");
      clipEl.style.transform = "";
      if (draft) commit(draft);
      else if (moved && target !== index) {
        selected = target;
        commit(moveClip(project, index, target));
      } else if (!moved) seek(timeAt(x0)); // a plain click selects and moves the playhead there
    };
    clipEl.addEventListener("pointermove", onMove);
    clipEl.addEventListener("pointerup", onUp, { once: true });
    clipEl.addEventListener("pointercancel", onUp, { once: true });
  });

  ruler.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    pause();
    seek(timeAt(e.clientX));
    ruler.setPointerCapture(e.pointerId);
    const onMove = (ev) => seek(timeAt(ev.clientX));
    ruler.addEventListener("pointermove", onMove);
    ruler.addEventListener("pointerup", () => ruler.removeEventListener("pointermove", onMove), { once: true });
  });

  lane.addEventListener("dragover", (e) => {
    if (!e.dataTransfer.types.includes(DRAG_TYPE)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    showInsert(insertIndexAt(timeAt(e.clientX), clips()), clips());
  });
  lane.addEventListener("dragleave", () => { insertMark.hidden = true; });
  lane.addEventListener("drop", (e) => {
    const raw = e.dataTransfer.getData(DRAG_TYPE);
    insertMark.hidden = true;
    if (!raw) return;
    e.preventDefault();
    addFromOutput(JSON.parse(raw), insertIndexAt(timeAt(e.clientX), clips()));
  });

  // ---------------------------------------------------------------- bin

  // Bin thumbnails load only when scrolled into view (the output folder can hold hundreds of videos).
  const lazyThumbs = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (!en.isIntersecting) return;
    en.target.src = en.target.dataset.src;
    lazyThumbs.unobserve(en.target);
  }), { root: binList, rootMargin: "200px" });

  async function refreshBin() {
    let outputs = [];
    try {
      outputs = ((await api("/api/outputs")).outputs || []).filter((o) => o.kind === "video");
    } catch (err) {
      binList.innerHTML = `<p class="tl-bin-empty">Could not list renders: ${esc(err.message || err)}</p>`;
      return;
    }
    if (!outputs.length) {
      binList.innerHTML = `<p class="tl-bin-empty">No video renders yet. Videos you create in Chat appear here.</p>`;
      return;
    }
    binList.innerHTML = "";
    for (const o of outputs) {
      const item = document.createElement("div");
      item.className = "tl-bin-item";
      item.draggable = true;
      item.innerHTML = `
        <video data-src="${esc(o.url)}#t=0.1" preload="metadata" muted playsinline tabindex="-1"></video>
        <span class="tl-bin-name" title="${esc(o.rel_path)}">${esc(o.filename)}</span>
        <button type="button" class="tl-icon-btn" title="Add to timeline" aria-label="Add ${esc(o.filename)} to timeline">${SVG_ADD_TO_TIMELINE}</button>`;
      lazyThumbs.observe(item.querySelector("video"));
      item.querySelector("button").addEventListener("click", () => addFromOutput(o));
      item.addEventListener("dragstart", (e) => {
        e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(o));
        e.dataTransfer.effectAllowed = "copy";
      });
      binList.appendChild(item);
    }
  }

  // ---------------------------------------------------------------- export

  async function exportCut() {
    if (!clips().length || exporting) return;
    exporting = true;
    btn("export").disabled = true;
    btn("export").textContent = "Exporting…";
    try {
      const data = await api("/api/media/concat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clips: exportClips(project), name: "timeline" }),
      });
      toast(`Exported ${data.output.filename}. It's in Output and Renders.`);
      refreshBin();
    } catch (err) {
      toast(`Export failed: ${err.message || err}`, { tone: "error" });
    } finally {
      exporting = false;
      btn("export").textContent = "Export MP4";
      btn("export").disabled = !clips().length;
    }
  }

  // ---------------------------------------------------------------- wiring

  btn("undo").addEventListener("click", undo);
  btn("redo").addEventListener("click", redo);
  btn("split").addEventListener("click", () => commit(splitClip(project, playT)));
  btn("delete").addEventListener("click", removeSelected);
  btn("export").addEventListener("click", exportCut);
  btn("refresh").addEventListener("click", refreshBin);
  btn("play").addEventListener("click", () => (playing ? pause() : play()));
  btn("start").addEventListener("click", () => { pause(); seek(0); });
  btn("end").addEventListener("click", () => { pause(); seek(projectDuration(project)); });
  video.addEventListener("click", () => (playing ? pause() : play()));
  btn("zoom").addEventListener("input", (e) => {
    pxPerSec = Number(e.target.value);
    layout(project);
  });
  q(".tl-name").addEventListener("change", (e) => {
    const name = e.target.value.trim() || "Untitled cut";
    if (name !== project.name) commit({ ...project, name });
  });
  window.addEventListener("resize", () => { if (root.classList.contains("active")) layout(project); });

  document.addEventListener("keydown", (e) => {
    if (!root.classList.contains("active") || e.target.closest("input, textarea, select, [contenteditable='true']")) return;
    const k = e.key;
    const mod = e.ctrlKey || e.metaKey;
    if (k === " ") {
      if (e.target.closest("button")) return; // the focused button's own click handles Space
      playing ? pause() : play();
    } else if (mod && k.toLowerCase() === "z") {
      e.shiftKey ? redo() : undo();
    } else if (mod && k.toLowerCase() === "y") {
      redo();
    } else if (mod || e.altKey) {
      return;
    } else if (k === "s" || k === "S") {
      commit(splitClip(project, playT));
    } else if (k === "Delete" || k === "Backspace") {
      removeSelected();
    } else if (k === "ArrowLeft" || k === "ArrowRight") {
      pause();
      seek(playT + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 1 : FRAME));
    } else if (k === "Home") {
      pause();
      seek(0);
    } else if (k === "End") {
      pause();
      seek(projectDuration(project));
    } else {
      return;
    }
    e.preventDefault();
  });

  return {
    /** Tab opened: load the project once, refresh the bin, re-measure the track. */
    async show() {
      refreshBin();
      await load();
      layout(project);
    },
    /** Append a rendered video ({ rel_path, url, filename }) and confirm. */
    async add(out) {
      if (await addFromOutput(out)) toast(`Added ${out.filename} to the timeline.`);
    },
  };
}
