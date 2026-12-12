// Reference Cluster UI: the References panel, the subject editor, the subject picker
// flyout (composer, lightbox, attachment chips) and @mention autocomplete.
import {
  clipboardLocalPaths,
  filterSubjects,
  formatBytes,
  insertMention,
  mentionAtCaret,
  refmodBadge,
  subjectCountsText,
  uploadNameFor,
} from "./cluster.js";

const CATEGORY_LABELS = {
  person: "Person", character: "Character", creature: "Creature", object: "Object", vehicle: "Vehicle",
  place: "Place", style: "Style", concept: "Concept", voice: "Voice", other: "Other",
};
const ROLE_LABELS = {
  appearance: "Appearance", outfit: "Outfit", motion: "Motion", environment: "Environment",
  style: "Style", voice: "Voice", sound: "Sound", other: "Other",
};
const IMAGE_SIZES = ["0.2MP", "0.4MP", "0.6MP", "1.0MP", "2.0MP"];
const VIDEO_SIZES = ["0.1MP", "0.15MP", "0.2MP", "0.4MP"];

export function createClusterUI(ctx) {
  const { state, api, escapeHtml, $ } = ctx;
  state.cluster = state.cluster || {
    subjects: [], loaded: false, limits: { image: 9, video: 3, audio: 3 },
    categories: Object.keys(CATEGORY_LABELS), roles: Object.keys(ROLE_LABELS), refmodDefaults: {},
    progress: new Map(), filter: { q: "", category: "" }, editingId: null,
  };
  const cl = state.cluster;
  let pickerEl = null;
  let pickerCleanup = null;
  const saveTimers = new Map();

  const byId = (sid) => cl.subjects.find((s) => s.id === sid) || null;

  // ------------------------------------------------------------ data

  async function load() {
    const data = await api("/api/cluster");
    cl.subjects = data.subjects || [];
    cl.limits = data.limits || cl.limits;
    cl.categories = data.categories || cl.categories;
    cl.roles = data.roles || cl.roles;
    cl.refmodDefaults = data.refmod_defaults || {};
    cl.loaded = true;
    renderPanel();
    ctx.onSubjectsChanged?.();
    return cl.subjects;
  }

  function upsert(subject) {
    if (!subject) return;
    const i = cl.subjects.findIndex((s) => s.id === subject.id);
    if (i >= 0) cl.subjects[i] = subject;
    else cl.subjects.unshift(subject);
    if (subject.refmod?.state !== "compiling") cl.progress.delete(subject.id);
  }

  function applyUpdate(msg) {
    if (msg.deleted) {
      cl.subjects = cl.subjects.filter((s) => s.id !== msg.subject_id);
      cl.progress.delete(msg.subject_id);
      if (cl.editingId === msg.subject_id) closeEditor();
    } else if (msg.subject) {
      upsert(msg.subject);
    } else {
      load().catch(() => {});  // the server could not say what changed: re-list
      return;
    }
    renderPanel();
    if (cl.editingId && cl.editingId === (msg.subject?.id || msg.subject_id)) renderEditor();
    ctx.onSubjectsChanged?.();
    if (msg.error && msg.subject?.refmod?.state === "error") ctx.toast?.(`RefMod compile failed for @${msg.subject.handle}: ${msg.error}`);
  }

  function applyProgress(msg) {
    if (!msg.subject_id) return;
    const bits = [];
    if (msg.node) bits.push(msg.node);
    if (msg.total) bits.push(`${msg.step}/${msg.total}`);
    cl.progress.set(msg.subject_id, bits.join(" · ") || "running");
    const s = byId(msg.subject_id);
    if (s && s.refmod?.state !== "compiling") s.refmod = { ...(s.refmod || {}), state: "compiling" };
    const line = document.querySelector(`[data-progress-for="${CSS.escape(msg.subject_id)}"]`);
    if (line) line.textContent = cl.progress.get(msg.subject_id);
    const edLine = $("subject-refmod-progress");
    if (edLine && cl.editingId === msg.subject_id) edLine.textContent = cl.progress.get(msg.subject_id);
  }

  async function patch(sid, body) {
    const data = await api(`/api/cluster/${sid}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    upsert(data.subject);
    return data.subject;
  }

  async function create(name, extra = {}) {
    const data = await api("/api/cluster", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, ...extra }),
    });
    upsert(data.subject);
    renderPanel();
    ctx.onSubjectsChanged?.();
    return data.subject;
  }

  async function uploadFiles(sid, files) {
    const fd = new FormData();
    for (const f of files) fd.append("file", f, uploadNameFor(f.name, f.type));
    const data = await api(`/api/cluster/${sid}/members`, { method: "POST", body: fd });
    upsert(data.subject);
    if (data.errors?.length) ctx.toast?.(data.errors.join("\n"));
    return data.subject;
  }

  /** Files a file manager copied, when the browser passed only their paths (the server is local). */
  async function addLocalPaths(sid, paths) {
    const data = await api(`/api/cluster/${sid}/members`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ local_paths: paths }),
    });
    upsert(data.subject);
    if (data.errors?.length) ctx.toast?.(data.errors.join("\n"));
    return data.subject;
  }

  /** Run one add-media request for the open editor: busy state, error line, re-render. */
  async function addMedia(sid, send) {
    const drop = $("subject-drop");
    drop?.classList.add("is-busy");
    try {
      await send();
      fieldError("");
    } catch (err) { fieldError(err.message || String(err)); }
    $("subject-drop")?.classList.remove("is-busy");
    if (cl.editingId === sid) renderEditor();
    renderPanel();
    ctx.onSubjectsChanged?.();
  }

  const isTextEntry = (el) => !!el && (el.isContentEditable || el.tagName === "TEXTAREA"
    || (el.tagName === "INPUT" && !["checkbox", "radio", "range", "button", "submit", "file", "color"].includes(el.type)));

  // Ctrl+V anywhere in the open subject editor adds the clipboard's files (images, clips,
  // audio). Text pastes into a field are left alone.
  function onPaste(e) {
    if (!isOpen()) return;
    const dt = e.clipboardData;
    if (!dt) return;
    const files = [...(dt.files || [])];
    if (!files.length) {
      for (const item of dt.items || []) {
        if (item.kind !== "file") continue;
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    const sid = cl.editingId && byId(cl.editingId) ? cl.editingId : null;
    if (files.length) {
      e.preventDefault();
      if (!sid) { fieldError("Create the subject first, then paste its media."); return; }
      addMedia(sid, () => uploadFiles(sid, files));
      return;
    }
    if (!sid || isTextEntry(document.activeElement)) return;
    const paths = clipboardLocalPaths(dt.getData("text/uri-list"), dt.getData("text/plain"));
    if (!paths.length) return;
    e.preventDefault();
    addMedia(sid, () => addLocalPaths(sid, paths));
  }

  /** Save chat media into a subject: {attachment_id} or {rel_path} (a finished render). */
  async function addFrom(sid, source) {
    const data = await api(`/api/cluster/${sid}/members`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(source),
    });
    upsert(data.subject);
    renderPanel();
    ctx.onSubjectsChanged?.();
    return data.subject;
  }

  // ------------------------------------------------------------ panel

  function renderPanel() {
    const grid = $("cluster-grid");
    if (!grid) return;
    const catSel = $("cluster-category");
    if (catSel && catSel.options.length <= 1) {
      for (const c of cl.categories) {
        const o = document.createElement("option");
        o.value = c;
        o.textContent = CATEGORY_LABELS[c] || c;
        catSel.appendChild(o);
      }
    }
    const list = filterSubjects(cl.subjects, cl.filter.q, { category: cl.filter.category });
    const count = $("cluster-count");
    if (count) count.textContent = `${cl.subjects.length} saved`;
    if (!cl.subjects.length) {
      grid.innerHTML = `<div class="cluster-empty muted">
        <p><b>No subjects yet.</b> A subject is a person, object, place or concept with its reference media
        (up to 9 images, 3 clips and 3 audio files).</p>
        <p>Its media is compiled into the subject's <b>RefMod</b>, and renders use only the RefMod: compile it here, or
        Keystone compiles it before the first render that uses the subject. Use a subject in chat by picking it under
        <b>Subjects</b> or typing <code>@handle</code>; the LLM can also pull saved subjects on its own. The LLM knows a
        subject by its name, category and notes, never by its media.</p>
      </div>`;
      return;
    }
    if (!list.length) {
      grid.innerHTML = `<div class="cluster-empty muted">No subject matches this filter.</div>`;
      return;
    }
    grid.innerHTML = "";
    for (const s of list) {
      const badge = refmodBadge(s.refmod);
      const picked = (state.subjectIds || []).includes(s.id);
      const card = document.createElement("div");
      card.className = "subject-card";
      card.innerHTML = `
        <button type="button" class="subject-cover" data-act="edit" title="Edit ${escapeHtml(s.name)}">
          ${s.cover_url ? `<img src="${escapeHtml(s.cover_url)}" alt="" loading="lazy" />` : `<span class="subject-cover-empty">${s.counts?.audio ? "♪" : "+"}</span>`}
        </button>
        <div class="subject-card-body">
          <div class="subject-card-title"><b>${escapeHtml(s.name)}</b> <span class="subject-handle">@${escapeHtml(s.handle)}</span></div>
          <div class="subject-card-meta muted">${escapeHtml(CATEGORY_LABELS[s.category] || s.category)} · ${escapeHtml(subjectCountsText(s.counts))}</div>
          <div class="subject-card-meta">
            <span class="refmod-badge tone-${badge.tone}" title="${escapeHtml(badge.hint)}">${escapeHtml(badge.label)}</span>
            ${badge.key === "compiling" ? `<span class="muted subject-progress" data-progress-for="${escapeHtml(s.id)}">${escapeHtml(cl.progress.get(s.id) || "queued")}</span>` : ""}
          </div>
        </div>
        <div class="subject-card-actions">
          <button type="button" class="mini-action${picked ? " is-on" : ""}" data-act="use">${picked ? "✓ In composer" : "Use in chat"}</button>
          <button type="button" class="mini-action" data-act="edit">Edit</button>
        </div>`;
      card.querySelectorAll('[data-act="edit"]').forEach((b) => b.addEventListener("click", () => openEditor(s.id)));
      card.querySelector('[data-act="use"]').addEventListener("click", () => {
        ctx.togglePicked?.(s.id, !picked);
        if (!picked) ctx.switchTab?.("chat");
        renderPanel();
      });
      grid.appendChild(card);
    }
  }

  function bindPanel() {
    $("cluster-search")?.addEventListener("input", (e) => { cl.filter.q = e.target.value; renderPanel(); });
    $("cluster-category")?.addEventListener("change", (e) => { cl.filter.category = e.target.value; renderPanel(); });
    $("btn-cluster-new")?.addEventListener("click", () => openEditor(null));
    $("btn-cluster-refresh")?.addEventListener("click", () => load().catch((err) => ctx.toast?.(err.message)));
    const modal = $("subject-modal");
    modal?.addEventListener("click", (e) => { if (e.target === modal) closeEditor(); });
    $("btn-close-subject-modal")?.addEventListener("click", closeEditor);
    document.addEventListener("paste", onPaste);
  }

  // ------------------------------------------------------------ editor

  function openEditor(sid) {
    cl.editingId = sid;
    renderEditor();
    $("subject-modal")?.classList.remove("hidden");
    if (!sid) setTimeout(() => $("subject-f-name")?.focus(), 30);
  }

  function closeEditor() {
    cl.editingId = null;
    const body = $("subject-modal-body");
    if (body) body.dataset.sid = "";  // a later open starts clean (no stale error or scroll)
    $("subject-modal")?.classList.add("hidden");
  }

  function isOpen() {
    return !!$("subject-modal") && !$("subject-modal").classList.contains("hidden");
  }

  function fieldError(msg) {
    const el = $("subject-error");
    if (!el) return;
    el.textContent = msg || "";
    el.classList.toggle("hidden", !msg);
  }

  function scheduleSave(sid, key, value) {
    const timerKey = `${sid}:${key}`;
    clearTimeout(saveTimers.get(timerKey));
    saveTimers.set(timerKey, setTimeout(async () => {
      saveTimers.delete(timerKey);  // sent: the server echo now carries this value
      try {
        await patch(sid, { [key]: value });
        fieldError("");
        renderPanel();
        ctx.onSubjectsChanged?.();
        const s = byId(sid);
        const title = $("subject-modal-title");
        if (title && s) title.textContent = `${s.name} · @${s.handle}`;
        if (key === "handle" && s && $("subject-f-handle")) $("subject-f-handle").value = s.handle;
      } catch (err) {
        fieldError(err.message || String(err));
      }
    }, key === "description" || key === "aliases" ? 600 : 250));
  }

  // renderEditor rebuilds the form, and it runs again on every cluster_update, which
  // includes the echo of each autosave. Keep what the user is in the middle of: the
  // focused field (value, caret, selection), fields whose save has not been sent yet,
  // the scroll position and any error shown. Only within the same subject.
  const SAVE_FIELDS = {
    name: ["subject-f-name"], handle: ["subject-f-handle"], category: ["subject-f-category"],
    aliases: ["subject-f-aliases"], description: ["subject-f-description"],
    strength: ["subject-strength"],
    refmod_settings: ["subject-rm-mode", "subject-rm-image-size", "subject-rm-video-size", "subject-rm-video-max",
      "subject-rm-audio-max", "subject-rm-grid", "subject-rm-refine"],
  };
  const fieldKey = (el) => el.id || el.dataset?.key || "";

  function captureEditor(body) {
    const sid = body.dataset.sid || "";
    const snap = { sid, values: new Map(), focusKey: "", sel: null, scrollTop: body.scrollTop, error: "" };
    if (!sid) return snap;
    const keep = new Set();
    for (const [key, ids] of Object.entries(SAVE_FIELDS)) {
      if (saveTimers.has(`${sid}:${key}`)) ids.forEach((id) => keep.add(id));
    }
    const active = document.activeElement;
    if (active && body.contains(active)) {
      snap.focusKey = fieldKey(active);
      if (snap.focusKey) keep.add(snap.focusKey);
      if (typeof active.selectionStart === "number") {
        snap.sel = [active.selectionStart, active.selectionEnd, active.selectionDirection];
      }
    }
    for (const el of body.querySelectorAll("input, textarea, select")) {
      const k = fieldKey(el);
      if (k && keep.has(k) && el.type !== "file") snap.values.set(k, el.type === "checkbox" ? el.checked : el.value);
    }
    const err = $("subject-error");
    if (err && !err.classList.contains("hidden")) snap.error = err.textContent;
    return snap;
  }

  function restoreEditor(body, snap) {
    if (!snap.sid || snap.sid !== body.dataset.sid) return;
    const find = (k) => body.querySelector(`#${CSS.escape(k)}`) || body.querySelector(`[data-key="${CSS.escape(k)}"]`);
    for (const [k, v] of snap.values) {
      const el = find(k);
      if (!el) continue;
      if (el.type === "checkbox") el.checked = v;
      else el.value = v;
    }
    const strength = $("subject-strength");
    if (strength && $("subject-strength-val")) $("subject-strength-val").textContent = Number(strength.value).toFixed(2);
    const mode = $("subject-rm-mode");
    if (mode) body.querySelectorAll(".compressed-only").forEach((el) => el.classList.toggle("hidden", mode.value !== "compressed"));
    if (snap.error) fieldError(snap.error);
    body.scrollTop = snap.scrollTop;
    const el = snap.focusKey && find(snap.focusKey);
    if (el && !el.disabled) {
      el.focus({ preventScroll: true });
      if (snap.sel && typeof el.setSelectionRange === "function") {
        try { el.setSelectionRange(...snap.sel); } catch {}
      }
    }
  }

  function optionList(values, labels, current) {
    return values.map((v) => `<option value="${escapeHtml(v)}"${v === current ? " selected" : ""}>${escapeHtml(labels?.[v] || v)}</option>`).join("");
  }

  function renderEditor() {
    const body = $("subject-modal-body");
    if (!body) return;
    const s = cl.editingId ? byId(cl.editingId) : null;
    const snap = captureEditor(body);
    body.dataset.sid = s ? s.id : "";
    const title = $("subject-modal-title");
    if (title) title.textContent = s ? `${s.name} · @${s.handle}` : "New subject";
    const foot = $("subject-modal-footer");
    if (!s) {
      body.innerHTML = `
        <div class="form-grid">
          <label class="field-label">Name
            <input type="text" id="subject-f-name" maxlength="80" placeholder="e.g. Alice, Grandpa's red bike, Neon noir" />
          </label>
          <label class="field-label">Category
            <select id="subject-f-category">${optionList(cl.categories, CATEGORY_LABELS, "person")}</select>
          </label>
        </div>
        <p class="muted subject-hint">The handle (used as <code>@handle</code> in chat) is made from the name; you can change it after creating.</p>
        <div class="subject-error hidden" id="subject-error"></div>`;
      if (foot) foot.innerHTML = `<button type="button" class="mini-action" id="btn-subject-cancel">Cancel</button>
        <button type="button" class="pill-btn" id="btn-subject-create">Create subject</button>`;
      $("btn-subject-cancel")?.addEventListener("click", closeEditor);
      const doCreate = async () => {
        const name = $("subject-f-name").value.trim();
        if (!name) { fieldError("A subject needs a name."); return; }
        try {
          const subj = await create(name, { category: $("subject-f-category").value });
          cl.editingId = subj.id;
          renderEditor();
        } catch (err) { fieldError(err.message || String(err)); }
      };
      $("btn-subject-create")?.addEventListener("click", doCreate);
      $("subject-f-name")?.addEventListener("keydown", (e) => { if (e.key === "Enter") doCreate(); });
      return;
    }

    const lim = cl.limits || {};
    const cnt = (k) => (s.members || []).filter((m) => m.kind === k).length;
    const rm = s.refmod || {};
    const rs = rm.settings || cl.refmodDefaults || {};
    const badge = refmodBadge(rm);
    const compiled = rm.compiled_at ? new Date(rm.compiled_at * 1000).toLocaleString() : "";
    const tokens = [
      rm.visual_tokens != null ? `${Number(rm.visual_tokens).toLocaleString()} visual tokens/step` : "",
      rm.audio_tokens ? `${Number(rm.audio_tokens).toLocaleString()} audio rows` : "",
      rm.bytes ? formatBytes(rm.bytes) : "",
    ].filter(Boolean).join(" · ");
    body.innerHTML = `
      <div class="subject-error hidden" id="subject-error"></div>
      <div class="settings-section">
        <h4>Subject</h4>
        <div class="form-grid">
          <label class="field-label">Name <input type="text" id="subject-f-name" maxlength="80" value="${escapeHtml(s.name)}" /></label>
          <label class="field-label">Handle <input type="text" id="subject-f-handle" maxlength="32" value="${escapeHtml(s.handle)}" title="Type @${escapeHtml(s.handle)} in chat to use this subject" /></label>
          <label class="field-label">Category <select id="subject-f-category">${optionList(cl.categories, CATEGORY_LABELS, s.category)}</select></label>
          <label class="field-label">Also known as <input type="text" id="subject-f-aliases" value="${escapeHtml((s.aliases || []).join(", "))}" placeholder="comma-separated names the LLM can match" /></label>
        </div>
        <label class="field-label">Notes for the LLM
          <textarea id="subject-f-description" rows="3" maxlength="2000" placeholder="What matters about this subject: look, outfit, voice, mannerisms. The LLM reads this when it pulls the subject from the catalog without seeing its media.">${escapeHtml(s.description || "")}</textarea>
        </label>
      </div>

      <div class="settings-section">
        <h4>Reference media <span class="muted subject-limits">${cnt("image")}/${lim.image} images · ${cnt("video")}/${lim.video} clips · ${cnt("audio")}/${lim.audio} audio</span></h4>
        <div class="subject-drop" id="subject-drop" tabindex="0" title="Drop files here, or click here and paste (Ctrl+V)">
          <input type="file" id="subject-file-input" multiple accept="image/*,video/*,audio/*" hidden />
          <button type="button" class="mini-action" id="btn-subject-add-media">+ Add media</button>
          <span class="muted">or drop or paste (Ctrl+V) files here. These files are what the subject's RefMod is compiled from. Clips are stored without sound; their sound becomes a separate audio file you can enable as the subject's voice.</span>
        </div>
        <div class="subject-members" id="subject-members"></div>
      </div>

      <div class="settings-section">
        <h4>RefMod <span class="refmod-badge tone-${badge.tone}" title="${escapeHtml(badge.hint)}">${escapeHtml(badge.label)}</span></h4>
        <p class="muted subject-hint">Renders use this subject only through its RefMod: its media encoded once and saved
          (ComfyUI-MiniMaxH3Mod format). If it is not compiled, or the media changed since, the next render compiles it first.
          <b>Compressed</b> pools the latents onto a small grid: far fewer tokens per step, softer detail.</p>
        <div class="form-grid">
          <label class="field-label">Mode <select id="subject-rm-mode">${optionList(["full", "compressed"], { full: "Full (exact latents)", compressed: "Compressed (pooled + refined)" }, rs.mode)}</select></label>
          <label class="field-label">Image size <select id="subject-rm-image-size">${optionList(IMAGE_SIZES, null, rs.image_size)}</select></label>
          <label class="field-label">Clip size <select id="subject-rm-video-size">${optionList(VIDEO_SIZES, null, rs.video_size)}</select></label>
          <label class="field-label">Clip max seconds <input type="number" id="subject-rm-video-max" min="0.25" max="30" step="0.25" value="${escapeHtml(rs.video_max_seconds)}" /></label>
          <label class="field-label">Audio max seconds <input type="number" id="subject-rm-audio-max" min="0.5" max="120" step="0.5" value="${escapeHtml(rs.audio_max_seconds)}" /></label>
          <label class="field-label compressed-only">Grid (long edge) <input type="number" id="subject-rm-grid" min="2" max="128" step="2" value="${escapeHtml(rs.grid)}" /></label>
          <label class="field-label compressed-only">Refine steps <input type="number" id="subject-rm-refine" min="0" max="5000" step="50" value="${escapeHtml(rs.refine_steps)}" /></label>
        </div>
        <div class="subject-refmod-row">
          <label class="subject-toggle">Strength <input type="range" id="subject-strength" min="0.05" max="1" step="0.05" value="${escapeHtml(s.strength)}" /> <span id="subject-strength-val">${Number(s.strength).toFixed(2)}</span></label>
        </div>
        <div class="subject-refmod-status">
          <span class="muted">${escapeHtml(tokens || (badge.key === "none" ? "Not compiled." : ""))}${compiled ? ` · compiled ${escapeHtml(compiled)}` : ""}</span>
          <span class="muted" id="subject-refmod-progress">${badge.key === "compiling" ? escapeHtml(cl.progress.get(s.id) || "queued") : ""}</span>
          ${rm.error ? `<div class="subject-error">${escapeHtml(rm.error)}</div>` : ""}
        </div>
        <div class="subject-refmod-actions">
          <button type="button" class="pill-btn" id="btn-subject-compile"${badge.key === "compiling" ? " disabled" : ""}>${badge.key === "ready" || badge.key === "stale" ? "Recompile RefMod" : "Compile RefMod"}</button>
          ${badge.key !== "none" ? `<button type="button" class="mini-action" id="btn-subject-remove-refmod">${badge.key === "compiling" ? "Cancel / reset" : "Remove RefMod"}</button>` : ""}
        </div>
      </div>`;
    if (foot) foot.innerHTML = `<button type="button" class="danger-btn" id="btn-subject-delete">Delete subject</button>
      <span class="spacer"></span>
      <button type="button" class="mini-action" id="btn-subject-use">${(state.subjectIds || []).includes(s.id) ? "✓ In composer" : "Use in chat"}</button>
      <button type="button" class="pill-btn" id="btn-subject-done">Done</button>`;

    const sid = s.id;
    $("subject-f-name").addEventListener("input", (e) => scheduleSave(sid, "name", e.target.value));
    $("subject-f-handle").addEventListener("change", (e) => scheduleSave(sid, "handle", e.target.value));
    $("subject-f-category").addEventListener("change", (e) => scheduleSave(sid, "category", e.target.value));
    $("subject-f-aliases").addEventListener("input", (e) => scheduleSave(sid, "aliases", e.target.value));
    $("subject-f-description").addEventListener("input", (e) => scheduleSave(sid, "description", e.target.value));
    $("subject-strength").addEventListener("input", (e) => {
      $("subject-strength-val").textContent = Number(e.target.value).toFixed(2);
      scheduleSave(sid, "strength", Number(e.target.value));
    });
    const rmInputs = ["subject-rm-mode", "subject-rm-image-size", "subject-rm-video-size", "subject-rm-video-max",
      "subject-rm-audio-max", "subject-rm-grid", "subject-rm-refine"];
    const readSettings = () => ({
      mode: $("subject-rm-mode").value,
      image_size: $("subject-rm-image-size").value,
      video_size: $("subject-rm-video-size").value,
      video_max_seconds: Number($("subject-rm-video-max").value),
      audio_max_seconds: Number($("subject-rm-audio-max").value),
      grid: Number($("subject-rm-grid").value),
      refine_steps: Number($("subject-rm-refine").value),
    });
    const syncCompressed = () => body.querySelectorAll(".compressed-only")
      .forEach((el) => el.classList.toggle("hidden", $("subject-rm-mode").value !== "compressed"));
    syncCompressed();
    rmInputs.forEach((id) => $(id).addEventListener("change", () => {
      syncCompressed();
      scheduleSave(sid, "refmod_settings", readSettings());
    }));
    $("btn-subject-compile").addEventListener("click", async () => {
      const btn = $("btn-subject-compile");
      btn.disabled = true;
      btn.textContent = "Queueing…";
      try {
        const data = await api(`/api/cluster/${sid}/refmod`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ settings: readSettings() }),
        });
        upsert(data.subject);
        fieldError("");
      } catch (err) {
        fieldError(err.message || String(err));
      }
      renderEditor();
      renderPanel();
    });
    $("btn-subject-remove-refmod")?.addEventListener("click", async () => {
      try {
        const data = await api(`/api/cluster/${sid}/refmod`, { method: "DELETE" });
        upsert(data.subject);
      } catch (err) { fieldError(err.message || String(err)); }
      renderEditor();
      renderPanel();
      ctx.onSubjectsChanged?.();
    });
    $("btn-subject-delete").addEventListener("click", async () => {
      if (!confirm(`Delete ${s.name} (@${s.handle}), its media and its RefMod? Chats that used it keep their text.`)) return;
      try {
        await api(`/api/cluster/${sid}`, { method: "DELETE" });
        cl.subjects = cl.subjects.filter((x) => x.id !== sid);
        ctx.togglePicked?.(sid, false);
        closeEditor();
        renderPanel();
        ctx.onSubjectsChanged?.();
      } catch (err) { fieldError(err.message || String(err)); }
    });
    $("btn-subject-use").addEventListener("click", () => {
      const on = !(state.subjectIds || []).includes(sid);
      ctx.togglePicked?.(sid, on);
      renderEditor();
      renderPanel();
    });
    $("btn-subject-done").addEventListener("click", closeEditor);

    const fileInput = $("subject-file-input");
    const doUpload = (files) => {
      if (!files?.length) return;
      const list = [...files];
      addMedia(sid, () => uploadFiles(sid, list));
    };
    $("btn-subject-add-media").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => { doUpload(fileInput.files); fileInput.value = ""; });
    const drop = $("subject-drop");
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("is-over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("is-over");
      doUpload(e.dataTransfer?.files);
    });
    renderMembers(s);
    restoreEditor(body, snap);
  }

  async function memberPatch(sid, mid, body) {
    try {
      const data = await api(`/api/cluster/${sid}/members/${mid}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      upsert(data.subject);
      fieldError("");
    } catch (err) { fieldError(err.message || String(err)); }
    renderEditor();
    renderPanel();
    ctx.onSubjectsChanged?.();
  }

  function renderMembers(s) {
    const host = $("subject-members");
    if (!host) return;
    if (!(s.members || []).length) {
      host.innerHTML = `<div class="muted subject-hint">No media yet. Add a few clear images of the subject (different angles help), a short clip for motion, or audio for its voice.</div>`;
      return;
    }
    host.innerHTML = "";
    s.members.forEach((m, idx) => {
      const row = document.createElement("div");
      row.className = `subject-member${m.enabled ? "" : " is-off"}`;
      const dims = m.width && m.height ? `${m.width}×${m.height}` : "";
      const dur = m.duration_s ? `${Number(m.duration_s).toFixed(1)}s` : "";
      const preview = m.kind === "audio"
        ? `<span class="subject-member-thumb is-audio">♪</span>`
        : `<img class="subject-member-thumb" src="${escapeHtml(m.thumb_url)}" alt="" loading="lazy" />`;
      const trim = m.trim || [];
      row.innerHTML = `
        ${preview}
        <div class="subject-member-info">
          <div><span class="att-tag">${escapeHtml(m.kind)}</span> <span class="subject-member-name">${escapeHtml(m.filename || m.id)}</span>
            <span class="att-dim">${escapeHtml([dims, dur].filter(Boolean).join(" · "))}</span></div>
          ${m.note ? `<div class="muted subject-member-note">${escapeHtml(m.note)}</div>` : ""}
          <div class="subject-member-controls">
            <label class="subject-toggle"><input type="checkbox" data-f="enabled" data-key="m:${escapeHtml(m.id)}:enabled"${m.enabled ? " checked" : ""} /> Use</label>
            <select data-f="role" data-key="m:${escapeHtml(m.id)}:role" title="What this file shows about the subject">${optionList(cl.roles, ROLE_LABELS, m.role)}</select>
            ${m.kind === "video" && m.duration_s ? `
              <label class="subject-trim">Trim <input type="number" data-f="trim0" data-key="m:${escapeHtml(m.id)}:trim0" min="0" step="0.1" value="${escapeHtml(trim[0] ?? 0)}" />–<input type="number" data-f="trim1" data-key="m:${escapeHtml(m.id)}:trim1" min="0" step="0.1" value="${escapeHtml(trim[1] ?? Number(m.duration_s).toFixed(1))}" />s</label>` : ""}
            ${m.kind !== "audio" ? `<button type="button" class="icon-btn" data-f="cover" title="Use as cover">★</button>` : ""}
            <a class="icon-btn" href="${escapeHtml(m.url)}" target="_blank" rel="noopener" title="Open file">↗</a>
            <button type="button" class="icon-btn" data-f="up" title="Move up"${idx === 0 ? " disabled" : ""}>↑</button>
            <button type="button" class="icon-btn" data-f="down" title="Move down"${idx === s.members.length - 1 ? " disabled" : ""}>↓</button>
            <button type="button" class="icon-btn" data-f="rm" title="Remove">✕</button>
          </div>
        </div>`;
      const q = (f) => row.querySelector(`[data-f="${f}"]`);
      q("enabled").addEventListener("change", (e) => memberPatch(s.id, m.id, { enabled: e.target.checked }));
      q("role").addEventListener("change", (e) => memberPatch(s.id, m.id, { role: e.target.value }));
      q("up").addEventListener("click", () => memberPatch(s.id, m.id, { move: -1 }));
      q("down").addEventListener("click", () => memberPatch(s.id, m.id, { move: 1 }));
      q("cover")?.addEventListener("click", async () => {
        try { await patch(s.id, { cover_member_id: m.id }); } catch (err) { fieldError(err.message); }
        renderPanel();
      });
      const t0 = q("trim0");
      const t1 = q("trim1");
      const applyTrim = () => {
        const a = Number(t0.value);
        const b = Number(t1.value);
        const full = a <= 0 && b >= Number(m.duration_s) - 0.05;
        memberPatch(s.id, m.id, { trim: full || !(b > a) ? null : [a, b] });
      };
      t0?.addEventListener("change", applyTrim);
      t1?.addEventListener("change", applyTrim);
      q("rm").addEventListener("click", async () => {
        if (!confirm(`Remove ${m.filename || "this file"} from ${s.name}?`)) return;
        try {
          const data = await api(`/api/cluster/${s.id}/members/${m.id}`, { method: "DELETE" });
          upsert(data.subject);
        } catch (err) { fieldError(err.message || String(err)); }
        renderEditor();
        renderPanel();
        ctx.onSubjectsChanged?.();
      });
      host.appendChild(row);
    });
  }

  // ------------------------------------------------------------ picker flyout

  function closePicker() {
    pickerCleanup?.();
    pickerCleanup = null;
    pickerEl?.remove();
    pickerEl = null;
  }

  /**
   * Subject list flyout anchored to ``anchor``.
   * mode "toggle": checkboxes bound to isOn/onToggle (composer picks);
   * mode "pick": one click calls onPick(subject); allowCreate offers "New subject".
   */
  function openPicker({ anchor, title = "Subjects", mode = "pick", isOn, onToggle, onPick, allowCreate = false }) {
    closePicker();
    if (!cl.loaded) {
      load().then(() => openPicker({ anchor, title, mode, isOn, onToggle, onPick, allowCreate })).catch(() => {});
      return;
    }
    const el = document.createElement("div");
    el.className = "subject-picker";
    el.setAttribute("role", "dialog");
    el.innerHTML = `
      <div class="subject-picker-head"><b>${escapeHtml(title)}</b>
        <button type="button" class="icon-btn" data-act="close" title="Close">✕</button></div>
      <input type="text" class="subject-picker-search" placeholder="Search name, @handle, alias…" />
      <div class="subject-picker-list"></div>
      <div class="subject-picker-foot">
        ${allowCreate ? `<button type="button" class="mini-action" data-act="new">+ New subject</button>` : ""}
        <button type="button" class="mini-action" data-act="manage">Manage References…</button>
      </div>`;
    document.body.appendChild(el);
    pickerEl = el;
    const search = el.querySelector(".subject-picker-search");
    const listEl = el.querySelector(".subject-picker-list");
    const render = () => {
      const list = filterSubjects(cl.subjects, search.value);
      if (!list.length) {
        listEl.innerHTML = `<div class="muted subject-picker-empty">${cl.subjects.length ? "No match." : "No saved subjects yet."}</div>`;
        return;
      }
      listEl.innerHTML = "";
      for (const s of list) {
        const on = mode === "toggle" && isOn?.(s.id);
        const badge = refmodBadge(s.refmod);
        const row = document.createElement("button");
        row.type = "button";
        row.className = `subject-picker-row${on ? " is-on" : ""}`;
        row.innerHTML = `
          ${s.cover_url ? `<img src="${escapeHtml(s.cover_url)}" alt="" />` : `<span class="subject-picker-thumb">${s.counts?.audio ? "♪" : "·"}</span>`}
          <span class="subject-picker-text"><b>${escapeHtml(s.name)}</b> <span class="subject-handle">@${escapeHtml(s.handle)}</span>
            <span class="muted">${escapeHtml(subjectCountsText(s.counts))}${badge.key === "ready" ? " · RefMod" : ""}</span></span>
          ${mode === "toggle" ? `<span class="subject-picker-check">${on ? "✓" : ""}</span>` : ""}`;
        row.addEventListener("click", async () => {
          if (mode === "toggle") {
            onToggle?.(s.id, !isOn?.(s.id));
            render();
          } else {
            closePicker();
            await onPick?.(s);
          }
        });
        listEl.appendChild(row);
      }
    };
    render();
    search.addEventListener("input", render);
    el.querySelector('[data-act="close"]').addEventListener("click", closePicker);
    el.querySelector('[data-act="manage"]').addEventListener("click", () => { closePicker(); ctx.switchTab?.("references"); });
    el.querySelector('[data-act="new"]')?.addEventListener("click", async () => {
      const name = (prompt("Name of the new subject:", search.value.trim()) || "").trim();
      if (!name) return;
      try {
        const subj = await create(name);
        closePicker();
        await onPick?.(subj);
      } catch (err) { ctx.toast?.(err.message || String(err)); }
    });
    // Position under/above the anchor, inside the viewport.
    const r = anchor?.getBoundingClientRect?.() || { left: 20, bottom: 80, top: 80 };
    const w = 320;
    el.style.width = `${w}px`;
    el.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left))}px`;
    const below = r.bottom + 6;
    const h = Math.min(420, window.innerHeight - 16);
    if (below + h > window.innerHeight && r.top - 6 - h > 0) el.style.bottom = `${window.innerHeight - r.top + 6}px`;
    else el.style.top = `${Math.min(below, window.innerHeight - h - 8)}px`;
    setTimeout(() => search.focus(), 0);
    const onDoc = (e) => { if (!el.contains(e.target) && e.target !== anchor && !anchor?.contains?.(e.target)) closePicker(); };
    const onKey = (e) => { if (e.key === "Escape") closePicker(); };
    setTimeout(() => document.addEventListener("mousedown", onDoc), 0);
    document.addEventListener("keydown", onKey);
    pickerCleanup = () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }

  // ------------------------------------------------------------ @mention autocomplete

  function attachAutocomplete(textarea, { onChange } = {}) {
    if (!textarea) return { hide() {}, update() {} };
    const box = document.createElement("div");
    box.className = "mention-suggest hidden";
    box.setAttribute("role", "listbox");
    textarea.parentElement?.appendChild(box);
    let items = [];
    let active = 0;
    let ctxAt = null;

    const hide = () => { box.classList.add("hidden"); items = []; ctxAt = null; };
    const choose = (s) => {
      if (!ctxAt) return;
      const r = insertMention(textarea.value, textarea.selectionStart, ctxAt.start, s.handle);
      textarea.value = r.text;
      textarea.setSelectionRange(r.caret, r.caret);
      hide();
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
      onChange?.();
    };
    const render = () => {
      box.innerHTML = "";
      items.forEach((s, i) => {
        const row = document.createElement("div");
        row.className = `mention-row${i === active ? " is-active" : ""}`;
        row.setAttribute("role", "option");
        row.innerHTML = `${s.cover_url ? `<img src="${escapeHtml(s.cover_url)}" alt="" />` : `<span class="subject-picker-thumb">·</span>`}
          <b>@${escapeHtml(s.handle)}</b> <span class="muted">${escapeHtml(s.name)} · ${escapeHtml(subjectCountsText(s.counts))}</span>`;
        row.addEventListener("mousedown", (e) => { e.preventDefault(); choose(s); });
        box.appendChild(row);
      });
    };
    const update = () => {
      if (state.activeModality === "image" || !cl.subjects.length) { hide(); return; }
      ctxAt = mentionAtCaret(textarea.value, textarea.selectionStart);
      if (!ctxAt) { hide(); return; }
      items = filterSubjects(cl.subjects, ctxAt.query, { limit: 8 });
      if (!items.length) { hide(); return; }
      active = Math.min(active, items.length - 1);
      render();
      box.classList.remove("hidden");
    };
    textarea.addEventListener("input", () => { active = 0; update(); });
    textarea.addEventListener("click", update);
    textarea.addEventListener("blur", () => setTimeout(hide, 120));
    textarea.addEventListener("keydown", (e) => {
      if (box.classList.contains("hidden") || !items.length) return;
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length;
        render();
      } else if (e.key === "Enter" || e.key === "Tab") {
        e.preventDefault();
        e.stopImmediatePropagation();
        choose(items[active]);
      } else if (e.key === "Escape") {
        e.preventDefault();
        hide();
      }
    }, true);
    return { hide, update };
  }

  return {
    load, applyUpdate, applyProgress, renderPanel, bindPanel, openEditor, closeEditor, isOpen,
    openPicker, closePicker, attachAutocomplete, addFrom, create, byId,
  };
}
