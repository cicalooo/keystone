import { toast } from "./toast.js";
// Live BBOX layout editor for MOSS Image (experimental layout prompts).
// Draft format (author's editable form): absolute px from top-left, xyxy, canvas width/height kept.
// Model prompt: abs_centralized from canvas center, yxyx, fractional edges enclosed outward.

const STORE_KEY = "keystone_moss_bbox_draft_v1";
export const BBOX_CANVAS_MULTIPLE = 16;
export const BBOX_MAX_AREA_PX = 4_000_000;

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

/** Remap box px from an old canvas to new dims proportionally (sampling-AR lock). */
export function remapBoxes(boxes, oldW, oldH, newW, newH) {
  const sx = newW / oldW;
  const sy = newH / oldH;
  for (const b of boxes || []) {
    if (Array.isArray(b?.bbox)) b.bbox = [b.bbox[0] * sx, b.bbox[1] * sy, b.bbox[2] * sx, b.bbox[3] * sy];
  }
  return boxes;
}

export function snapCanvas(w, h) {
  let width = Math.max(256, Math.round(Number(w) / BBOX_CANVAS_MULTIPLE) * BBOX_CANVAS_MULTIPLE);
  let height = Math.max(256, Math.round(Number(h) / BBOX_CANVAS_MULTIPLE) * BBOX_CANVAS_MULTIPLE);
  while (width * height > BBOX_MAX_AREA_PX) {
    if (width >= height && width > 256) width -= BBOX_CANVAS_MULTIPLE;
    else if (height > 256) height -= BBOX_CANVAS_MULTIPLE;
    else break;
  }
  return { width, height };
}

/** Compile an editable draft ({width,height,boxes:[{label,caption,text,bbox:[x0,y0,x1,y1]}]}) to the model-facing JSON prompt. */
export function compileLayoutPrompt(summaryCaption, draft) {
  const W = Number(draft?.width) || 1024;
  const H = Number(draft?.height) || 1024;
  const items = (draft?.boxes || [])
    .filter((b) => b && Array.isArray(b.bbox) && b.bbox.length === 4)
    .map((b) => {
      const [x0, y0, x1, y1] = b.bbox.map(Number);
      const item = {
        label: b.label === "text" ? "text" : "object",
        caption: String(b.caption || "").trim(),
        ...(b.label === "text" && String(b.text || "").trim() ? { text: String(b.text).trim() } : {}),
        bbox: [
          Math.floor(y0) - H / 2,
          Math.floor(x0) - W / 2,
          Math.ceil(y1) - H / 2,
          Math.ceil(x1) - W / 2,
        ],
      };
      return item;
    });
  return JSON.stringify({
    summary: { caption: String(summaryCaption || "").trim() },
    items,
    bbox_coord_space: "abs_centralized",
    bbox_format: "yxyx",
  });
}

function loadDraft() {
  try {
    const d = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
    if (d && d.width && d.height && Array.isArray(d.boxes)) return d;
  } catch { /* ignore */ }
  return null;
}

/**
 * Mount a live BBOX editor into `mount`.
 * opts: { getLastGeneratedUrl: () => string|null, onApply: (draft) => void, onChange: (draft) => void }
 * Returns { open(draft?), getDraft(), setCanvas(w,h), close() }.
 */
export function createBBoxEditor(mount, opts = {}) {
  const root = el("div", "bbox-editor");
  const toolbar = el("div", "bbox-toolbar");
  const stageWrap = el("div", "bbox-stage-wrap");
  const stage = el("div", "bbox-stage");
  const bgImg = el("img", "bbox-bg");
  bgImg.alt = "";
  const bgPlaceholder = el("div", "bbox-bg-placeholder", "No background — import an image, paste from clipboard, or use the last generated image. Boxes still work on the blank canvas.");
  const boxesLayer = el("div", "bbox-boxes");
  stage.append(bgImg, bgPlaceholder, boxesLayer);
  stageWrap.append(stage);

  const fileInput = el("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.hidden = true;

  const mkBtn = (label, title, cls = "") => {
    const b = el("button", `pill-toggle bbox-btn ${cls}`, label);
    b.type = "button";
    b.title = title;
    return b;
  };
  const btnImport = mkBtn("Import image", "Use an imported image as the editing background");
  const btnPaste = mkBtn("Paste", "Use the clipboard image (Ctrl+V also works here) as the background");
  const btnLastGen = mkBtn("Last generated", "Use the last generated image in chat as the background");
  const btnDelete = mkBtn("Delete box", "Delete the selected box");
  const btnClear = mkBtn("Clear", "Remove all boxes");
  const labelSel = el("select", "preset-select bbox-label-sel");
  for (const [v, lbl] of [["object", "Object"], ["text", "Text"]]) {
    const o = el("option", "", lbl);
    o.value = v;
    labelSel.append(o);
  }
  labelSel.title = "Box kind: text boxes carry the exact rendered text";
  const captionIn = el("input", "bbox-text-input");
  captionIn.type = "text";
  captionIn.placeholder = "Caption for selected box…";
  const textIn = el("input", "bbox-text-input");
  textIn.type = "text";
  textIn.placeholder = 'Exact text to render, e.g. EXPLORE (use \\n for a line break)';
  const canvasInfo = el("span", "bbox-canvas-info muted");
  const btnClose = mkBtn("Close", "Close without applying");
  const btnApply = mkBtn("Apply layout", "Apply: generation prompt becomes the compiled layout JSON at this canvas size", "bbox-apply-btn");
  toolbar.append(btnImport, btnPaste, btnLastGen, labelSel, captionIn, textIn, btnDelete, btnClear, canvasInfo);
  const footer = el("div", "bbox-footer");
  footer.append(el("span", "muted bbox-hint", "Drag on the canvas to draw a box · drag inside a box to move · corner handle resizes"), btnClose, btnApply);
  root.append(toolbar, stageWrap, footer, fileInput);
  mount.append(root);

  let draft = loadDraft() || { width: 1024, height: 1024, boxes: [], backgroundUrl: "" };
  let selectedId = null;
  let seq = 0;

  const persist = () => {
    try {
      const keepUrl = /^(https?:|data:|\/)/.test(draft.backgroundUrl || "") ? draft.backgroundUrl : "";
      localStorage.setItem(STORE_KEY, JSON.stringify({
        ...draft,
        backgroundUrl: keepUrl,
        // A stripped (e.g. blob:) URL must not keep blocking the auto last-generated background.
        backgroundSource: keepUrl ? draft.backgroundSource : "",
      }));
    } catch { /* quota: keep in-memory only */ }
    opts.onChange?.(structuredClone(draft));
  };

  const selected = () => draft.boxes.find((b) => b.id === selectedId) || null;

  function renderBoxes() {
    boxesLayer.innerHTML = "";
    for (const b of draft.boxes) {
      const [x0, y0, x1, y1] = b.bbox;
      const box = el("div", `bbox-box${b.id === selectedId ? " selected" : ""}${b.label === "text" ? " is-text" : ""}`);
      box.dataset.id = b.id;
      box.style.left = `${(x0 / draft.width) * 100}%`;
      box.style.top = `${(y0 / draft.height) * 100}%`;
      box.style.width = `${((x1 - x0) / draft.width) * 100}%`;
      box.style.height = `${((y1 - y0) / draft.height) * 100}%`;
      const label = el("span", "bbox-box-label", b.label === "text" && b.text ? `${b.label}: ${b.text}` : (b.caption || b.label || "object"));
      const handle = el("span", "bbox-box-handle");
      handle.dataset.role = "resize";
      box.append(label, handle);
      boxesLayer.append(box);
    }
  }

  function render() {
    stage.style.aspectRatio = `${draft.width} / ${draft.height}`;
    canvasInfo.textContent = `Canvas ${draft.width}×${draft.height} · locked to sampling aspect`;
    if (draft.backgroundUrl) {
      bgImg.src = draft.backgroundUrl;
      bgImg.classList.remove("hidden");
      bgPlaceholder.classList.add("hidden");
    } else {
      bgImg.removeAttribute("src");
      bgImg.classList.add("hidden");
      bgPlaceholder.classList.remove("hidden");
    }
    const sel = selected();
    labelSel.value = sel?.label || "object";
    captionIn.value = sel?.caption || "";
    textIn.value = sel?.text || "";
    textIn.classList.toggle("hidden", labelSel.value !== "text");
    captionIn.placeholder = sel ? "Caption for selected box…" : "Caption (draw a box first, then type here)…";
    renderBoxes();
  }

  // Background is a placement reference only: it never resizes the canvas.
  // Canvas dims are locked to the selected sampling aspect/MP by the caller
  // (lockCanvas), so a background at another aspect is letterboxed (object-fit).
  function setBackgroundUrl(url, source = "import") {
    if (!url) return;
    draft.backgroundUrl = url;
    draft.backgroundSource = source === "generated" ? "generated" : "import";
    render();
    persist();
  }
  const setBackgroundFile = (file) => {
    if (!file || !file.type?.startsWith("image/")) return;
    setBackgroundUrl(URL.createObjectURL(file), "import");
  };

  btnImport.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => { setBackgroundFile(fileInput.files?.[0]); fileInput.value = ""; });
  btnPaste.addEventListener("click", async () => {
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find((t) => t.startsWith("image/"));
        if (type) { setBackgroundFile(await item.getType(type)); return; }
      }
      toast("Clipboard does not contain an image.");
    } catch { toast("Clipboard access was denied. Use Import instead.", { tone: "error" }); }
  });
  btnLastGen.addEventListener("click", () => {
    const url = opts.getLastGeneratedUrl?.();
    if (!url) { toast("No generated image in chat yet."); return; }
    setBackgroundUrl(url, "generated");
  });
  root.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setBackgroundFile(item.getAsFile());
  });

  const nextLabel = () => labelSel.value === "text" ? "text" : "object";
  function addBox(bbox) {
    const b = { id: `b${++seq}`, label: nextLabel(), caption: "", text: "", bbox };
    draft.boxes.push(b);
    selectedId = b.id;
    render();
    persist();
    captionIn.focus();
    return b;
  }
  btnDelete.addEventListener("click", () => {
    draft.boxes = draft.boxes.filter((b) => b.id !== selectedId);
    selectedId = draft.boxes.at(-1)?.id || null;
    render(); persist();
  });
  btnClear.addEventListener("click", () => {
    draft.boxes = [];
    selectedId = null;
    render(); persist();
  });
  labelSel.addEventListener("change", () => {
    const b = selected();
    if (b) { b.label = nextLabel(); persist(); }
    render();
  });
  captionIn.addEventListener("input", () => { const b = selected(); if (b) { b.caption = captionIn.value; renderBoxes(); persist(); } });
  textIn.addEventListener("input", () => { const b = selected(); if (b) { b.text = textIn.value; renderBoxes(); persist(); } });

  // Pointer drawing / move / resize, in canvas px.
  let drag = null;
  const toCanvas = (e) => {
    const r = stage.getBoundingClientRect();
    return {
      x: Math.min(draft.width, Math.max(0, ((e.clientX - r.left) / r.width) * draft.width)),
      y: Math.min(draft.height, Math.max(0, ((e.clientY - r.top) / r.height) * draft.height)),
    };
  };
  stage.addEventListener("pointerdown", (e) => {
    if (e.target === btnApply || e.target === btnClose) return;
    const p = toCanvas(e);
    const boxEl = e.target.closest(".bbox-box");
    if (e.target.dataset.role === "resize" && boxEl) {
      const b = draft.boxes.find((x) => x.id === boxEl.dataset.id);
      if (b) { selectedId = b.id; drag = { kind: "resize", id: b.id, start: p, orig: [...b.bbox] }; }
    } else if (boxEl) {
      const b = draft.boxes.find((x) => x.id === boxEl.dataset.id);
      if (b) { selectedId = b.id; drag = { kind: "move", id: b.id, start: p, orig: [...b.bbox] }; }
    } else {
      drag = { kind: "draw", start: p };
      selectedId = addBox([p.x, p.y, p.x, p.y]).id;
    }
    stage.setPointerCapture?.(e.pointerId);
    render();
    e.preventDefault();
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const p = toCanvas(e);
    const dx = p.x - drag.start.x;
    const dy = p.y - drag.start.y;
    if (drag.kind === "draw") {
      const b = selected();
      if (b) b.bbox = [Math.min(drag.start.x, p.x), Math.min(drag.start.y, p.y), Math.max(drag.start.x, p.x), Math.max(drag.start.y, p.y)];
    } else if (drag.kind === "move") {
      const b = draft.boxes.find((x) => x.id === drag.id);
      if (b) {
        const w = drag.orig[2] - drag.orig[0];
        const h = drag.orig[3] - drag.orig[1];
        const nx = Math.min(draft.width - w, Math.max(0, drag.orig[0] + dx));
        const ny = Math.min(draft.height - h, Math.max(0, drag.orig[1] + dy));
        b.bbox = [nx, ny, nx + w, ny + h];
      }
    } else if (drag.kind === "resize") {
      const b = draft.boxes.find((x) => x.id === drag.id);
      if (b) b.bbox = [drag.orig[0], drag.orig[1], Math.max(drag.orig[0] + 8, drag.orig[2] + dx), Math.max(drag.orig[1] + 8, drag.orig[3] + dy)];
    }
    renderBoxes();
  });
  const endDrag = () => {
    if (!drag) return;
    const wasDraw = drag.kind === "draw";
    drag = null;
    const b = selected();
    if (wasDraw && b && (b.bbox[2] - b.bbox[0] < 8 || b.bbox[3] - b.bbox[1] < 8)) {
      // click without drag: seed a modest default box at the click point
      b.bbox = [b.bbox[0], b.bbox[1], Math.min(draft.width, b.bbox[0] + draft.width * 0.25), Math.min(draft.height, b.bbox[1] + draft.height * 0.25)];
    }
    render();
    persist();
  };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  btnApply.addEventListener("click", () => { opts.onApply?.(structuredClone(draft)); });
  btnClose.addEventListener("click", () => { opts.onClose?.(); });

  render();
  return {
    getDraft: () => structuredClone(draft),
    setDraft(next) {
      if (!next) return;
      draft = { width: 1024, height: 1024, boxes: [], backgroundUrl: "", ...structuredClone(next) };
      ({ width: draft.width, height: draft.height } = snapCanvas(draft.width, draft.height));
      selectedId = draft.boxes.at(-1)?.id || null;
      render(); persist();
    },
    setCanvas(w, h) {
      const s = snapCanvas(w, h);
      draft = { ...draft, ...s };
      render(); persist();
    },
    // Lock canvas to the given (sampling) dims, remapping box px proportionally.
    lockCanvas(w, h) {
      const s = snapCanvas(w, h);
      remapBoxes(draft.boxes, draft.width, draft.height, s.width, s.height);
      draft = { ...draft, ...s };
      render(); persist();
    },
    setBackgroundUrl,
  };
}
