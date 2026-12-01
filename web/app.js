import { PipPreviewController, b64ToBlobUrl } from "/static/pip_preview.js";

const ASPECT_RATIO_GROUPS = [
  {
    label: "Portrait",
    ratios: ["9:16", "10:16", "2:3", "3:4", "4:5", "1:2", "9:21", "9:32", "1:3"],
  },
  {
    label: "Landscape",
    ratios: ["16:9", "16:10", "3:2", "4:3", "5:4", "2:1", "21:9", "32:9", "3:1"],
  },
  {
    label: "Square",
    ratios: ["1:1"],
  },
];

const ALL_ASPECT_RATIOS = ASPECT_RATIO_GROUPS.flatMap((g) => g.ratios);

function clampMegapixels(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0.4;
  return Math.round(Math.max(0.1, Math.min(2.0, n)) * 10) / 10;
}

function clampSteps(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return 6;
  return Math.max(1, Math.min(50, n));
}

function parseAspectRatio(ar) {
  const parts = String(ar || "9:16").split(":").map(Number);
  if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) return [parts[0], parts[1]];
  return [9, 16];
}

function solveH3Dimensions(ar, megapixels = state.megapixels || 0.4, multiple = 32) {
  const [rw, rh] = parseAspectRatio(ar);
  const total = Math.max(0.1, Number(megapixels) || 0.4) * 1_000_000;
  const scale = Math.sqrt(total / (rw * rh));
  const snap = (px) => Math.max(multiple, Math.round(px / multiple) * multiple);
  return { width: snap(rw * scale), height: snap(rh * scale) };
}

const SVG_PLUS = `<svg class="ui-ico" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M5 12h14"/></svg>`;

function snapH3Duration(seconds, snapMode = state.h3SnapMode || "nearest", fps = 24) {
  const sec = Math.max(0.21, Math.min(150, Number(seconds) || 8));
  const raw = Math.max(5, Math.round(sec * fps));
  const down = raw >= 5 ? raw - ((raw - 5) % 17) : 5;
  const up = raw >= 5 && raw % 17 === 5 ? raw : raw + (17 - ((raw - 5) % 17));
  const mode = String(snapMode || "nearest").toLowerCase();
  let snapped;
  if (mode === "down") snapped = down;
  else if (mode === "up") snapped = up;
  else snapped = (raw - down) <= (up - raw) ? down : up;
  snapped = Math.max(5, Math.min(3592, snapped));
  return { frames: snapped, seconds: Math.round((snapped / fps) * 100) / 100 };
}

const state = {
  bootstrap: null,
  conversations: [],
  activeConvId: null,
  messages: [],
  jobs: [],
  attachments: [], // Active persistent Reference Media Tray for current conversation

  // Auto-saved pipeline settings (single source of truth synced with config.json)
  mode: "T2VA",
  promptPreset: "auto_official",
  aspectRatio: "16:9",
  duration: 5,
  h3SnapMode: "nearest",
  unetName: "",
  unetWeightDtype: "default",
  computeDtype: "bf16",
  enableFp16Accumulation: true,
  clipName: "",
  clipDevice: "default",
  videoVaeName: "",
  audioVaeName: "",
  useVideoAudio: true,
  useVideoAudioTouched: false,
  pipAutoOpen: false,
  attentionPreset: "curveattn_vsa_chunked",
  attention: {
    auto_vram_guard: true,
    keep_percent: 10.0,
    keep_percent_end: -1.0,
    tau: 1.3,
    tau_end: -1.0,
    qkv_mode: "chunked",
    dense_steps: "1",
    dense_last_steps: 0,
    min_tokens: 12288,
    protect_audio: false,
    protect_prefix: false,
    dense_backend: "comfy_kitchen_int8",
    reblock_summary: "pooled",
    reblock_updates: 1,
    reblock_refresh: 2,
    smallbig_profile: "Turbo",
    smallbig_sparsity_ratio: 0.85,
    smallbig_protect: "Off",
    smallbig_stream_qkv: true,
    cache_preset: "off",
    cache_max_mib: 1024,
    cache_threshold: 0.05,
    cache_max_hits: 1,
    cache_span: "middle",
    cache_start_percent: 0.15,
    cache_end_percent: 0.85,
    cache_min_steps: 4,
    cache_temporal_guard: false,
    cache_audio_guard: true,
    cache_mode: "fingerprint",
  },
  cachePreset: "off",
  steps: 6,
  cfg: 1.0,
  seed: 0,
  lastFixedSeed: 0,
  samplerName: "er_sde",
  megapixels: 0.4,
  loraQuantizedLayers: "auto",
  loras: [], // CF Loras rows: { on: boolean, lora: string, strength: number }
  hardware: {
    profile: "auto",
    gpu_name: "Auto-detected GPU",
    vram_gib: 24.0,
    vram_guard_max_mp: 0.5,
    vram_guard_max_duration: 10.0,
    allow_vae_preview: false,
  },
  liveGpuVramGb: null,
  liveGpuName: "",
  videoMuted: localStorage.getItem("keystone_video_muted") === "1",
  chatDisplayMode: ["auto", "open", "collapsed"].includes(localStorage.getItem("keystone_chat_display"))
    ? localStorage.getItem("keystone_chat_display")
    : "auto",
  theme: localStorage.getItem("keystone_theme") || "keystone",
  cardOpenOverrides: new Map(),

  chatStreaming: false,
  chatAbortController: null,
  pendingChatRender: false,
  wsConnectedOnce: false,
  batchByMsg: new Map(),
  inlineCardUrls: new Map(),
  inlineCardWidths: new Map(),
  ws: null,
  saveTimer: null,
};

const $ = (id) => document.getElementById(id);

let streamToken = document.querySelector('meta[name="keystone-stream-token"]')?.getAttribute("content") || "";
if (streamToken === "__GLIMMER_STREAM_TOKEN__") streamToken = "";
let vaultUnlocked = true;

function authHeaders(extra = {}) {
  return streamToken ? { ...extra, "X-Keystone-Stream-Token": streamToken } : { ...extra };
}

function setVaultUI(unlocked, errMsg = "") {
  vaultUnlocked = !!unlocked;
  const overlay = $("vault-lock-overlay");
  const btn = $("btn-vault-lock");
  const dot = $("dot-vault");
  const lbl = $("vault-btn-label");
  const errEl = $("vault-error-msg");
  if (overlay) overlay.classList.toggle("hidden", vaultUnlocked);
  if (btn) btn.classList.toggle("locked", !vaultUnlocked);
  if (dot) dot.className = `dot ${vaultUnlocked ? "dot-green" : "dot-amber"}`;
  if (lbl) lbl.textContent = vaultUnlocked ? "Vault" : "Locked";
  if (errEl) {
    errEl.textContent = errMsg || "";
    errEl.classList.toggle("hidden", !errMsg);
  }
  if (!vaultUnlocked) {
    state.conversations = [];
    state.activeConvId = null;
    state.messages = [];
    state.jobs = [];
    state.attachments = [];
    if ($("conv-list")) $("conv-list").innerHTML = "";
    if ($("chat-thread")) $("chat-thread").innerHTML = "";
    if ($("attachment-strip")) $("attachment-strip").innerHTML = "";
  }
}

const pip = new PipPreviewController(async (relPath) => {
  await insertOutputAsRef(relPath);
});

async function api(path, opts = {}) {
  const headers = authHeaders(opts.headers || {});
  const res = await fetch(path, { ...opts, headers, credentials: "same-origin" });
  const data = await res.json().catch(() => ({}));
  if (res.status === 423) {
    setVaultUI(false, data.vault?.error || data.error || "Vault is locked.");
    throw new Error(data.error || "Vault is locked");
  }
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function shortModelName(name) {
  if (!name || name === "None") return "click to choose";
  const base = String(name).replace(/\\/g, "/").split("/").pop();
  return base.replace(/\.(safetensors|ckpt|pt|bin)$/i, "");
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

function getDefaultCardWidth(ar) {
  const [rw, rh] = parseAspectRatio(ar);
  const ratio = rw / rh;
  if (ratio < 0.65) return 175;
  if (ratio < 0.95) return 200;
  if (ratio <= 1.05) return 210;
  if (ratio <= 2.0) return 300;
  return 340;
}

function applyCardAspectStyle(card, ar, savedWidth = null) {
  const [rw, rh] = parseAspectRatio(ar);
  card.style.aspectRatio = `${rw} / ${rh}`;
  const w = Number.isFinite(Number(savedWidth)) && Number(savedWidth) >= 140
    ? Number(savedWidth)
    : getDefaultCardWidth(ar);
  card.style.width = `${w}px`;
}

function updateAspectButtonLabel() {
  const btn = $("btn-aspect");
  if (!btn) return;
  const dims = solveH3Dimensions(state.aspectRatio, state.megapixels);
  btn.textContent = `${state.aspectRatio} ▾`;
  btn.title = `Aspect ratio: ${state.aspectRatio} (${dims.width}×${dims.height} @ ${state.megapixels.toFixed(1)}MP)`;
}

function getEffectiveVramGib() {
  if (state.hardware?.profile === "auto" && state.liveGpuVramGb && state.liveGpuVramGb > 0) {
    return Number(state.liveGpuVramGb);
  }
  return Number(state.hardware?.vram_gib || 24);
}

function estimateVramTier(mp = state.megapixels, dur = state.duration, vramGib = getEffectiveVramGib()) {
  const base = 13.5;
  const work = Math.max(0.1, Number(mp) || 0.4) * (Math.max(1, Number(dur) || 8) / 6.0) * 8.5;
  const est = base + work;
  const ratio = est / Math.max(8, Number(vramGib) || 24);
  if (ratio <= 0.78) return { cls: "tier-ok", label: "Comfortable", estGib: est };
  if (ratio <= 0.96) return { cls: "tier-tight", label: "Tight", estGib: est };
  return { cls: "tier-oom", label: "High OOM Risk", estGib: est };
}

function formatCharCount(n) {
  const num = Number(n) || 0;
  if (num >= 1000) return `${(num / 1000).toFixed(1)}k chars`;
  return `${num} chars`;
}

const THEMES = [
  { id: "keystone", name: "Keystone Dark", short: "Keystone", tag: "Default dark slate & violet", swatches: ["#0c0c10", "#e8e8f0", "#8b5cf6"] },
  { id: "vfd", name: "VFD Vacuum Tube", short: "VFD Tube", tag: "Smoked glass & teal phosphor", swatches: ["#050A0C", "#34F5C5", "#FF6B2B"] },
  { id: "eink", name: "Raw E-Ink", short: "Raw E-Ink", tag: "Black ink on stone, 0px corners", swatches: ["#DFDFDA", "#0F0F0F", "#D90429"] },
  { id: "cyanotype", name: "Cyanotype Draft", short: "Cyanotype", tag: "Prussian blueprint & chalk lines", swatches: ["#0A2240", "#F8FAFC", "#FACC15"] },
  { id: "ironbow", name: "FLIR Ironbow", short: "Ironbow", tag: "Violet shadow & thermal gold", swatches: ["#0B0414", "#FFF6EB", "#FF7A00"] },
  { id: "brutalist", name: "Cast Brutalist", short: "Brutalist", tag: "Concrete, steel & offset rules", swatches: ["#C4C6C8", "#09090B", "#E11D48"] },
  { id: "risograph", name: "Risograph Duotone", short: "Risograph", tag: "Newsprint ink & cobalt rules", swatches: ["#EFECE4", "#121212", "#0044FF"] },
  { id: "sonar", name: "Abyssal Sonar", short: "Sonar", tag: "Submersible panel & sodium glow", swatches: ["#030811", "#E2E8F0", "#FDE047"] },
];

const FLYOUT_MAP = {
  models: { panel: "flyout-models", btn: "btn-flyout-models" },
  attention: { panel: "flyout-attention", btn: "btn-flyout-attention" },
  sampling: { panel: "flyout-sampling", btn: "btn-flyout-sampling" },
  loras: { panel: "flyout-loras", btn: "btn-flyout-loras" },
  llm: { panel: "flyout-llm", btn: "btn-flyout-llm" },
  theme: { panel: "flyout-theme", btn: "btn-flyout-theme" },
  aspect: { panel: "aspect-flyout", btn: "btn-aspect" },
};

function renderThemeFlyout() {
  const host = $("flyout-theme");
  if (!host) return;
  host.innerHTML = `
    <div class="pipe-drawer-head">
      <strong>Studio Theme</strong>
      <span class="pipe-drawer-note">Palette, geometry &amp; contrast paired</span>
    </div>
    <div class="theme-grid">
      ${THEMES.map((t) => `
        <button type="button" class="theme-card${state.theme === t.id ? " active" : ""}" data-theme-id="${escapeHtml(t.id)}">
          <div class="theme-card-top">
            <span class="theme-card-name">${escapeHtml(t.name)}</span>
            <span class="theme-card-dots">${t.swatches.map((c) => `<span style="background:${c}"></span>`).join("")}</span>
          </div>
          <span class="theme-card-sub">${escapeHtml(t.tag)}</span>
        </button>
      `).join("")}
    </div>
  `;
  host.querySelectorAll(".theme-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.themeId, true);
      closeAllFlyouts();
    });
  });
}

function applyTheme(themeId, persist = true) {
  const found = THEMES.find((t) => t.id === themeId) || THEMES[0];
  state.theme = found.id;
  if (found.id === "keystone") {
    document.documentElement.removeAttribute("data-theme");
  } else {
    document.documentElement.dataset.theme = found.id;
  }
  if (persist) {
    try { localStorage.setItem("keystone_theme", found.id); } catch {}
    scheduleAutoSave();
  }
  const lbl = $("theme-btn-label");
  if (lbl) lbl.textContent = found.short;
  const sw = $("theme-btn-swatches");
  if (sw) {
    const spans = sw.querySelectorAll("span");
    found.swatches.forEach((c, idx) => {
      if (spans[idx]) spans[idx].style.background = c;
    });
  }
  if ($("set-theme")) $("set-theme").value = found.id;
  const themePanel = $("flyout-theme");
  if (themePanel && !themePanel.classList.contains("hidden")) renderThemeFlyout();
}

function closeAllFlyouts(exceptKey = null) {
  for (const [key, cfg] of Object.entries(FLYOUT_MAP)) {
    if (key === exceptKey) continue;
    const panel = $(cfg.panel);
    const btn = $(cfg.btn);
    if (panel) panel.classList.add("hidden");
    if (btn) {
      btn.classList.remove("active", "open");
      btn.setAttribute("aria-expanded", "false");
    }
  }
}

function openFlyout(key) {
  const cfg = FLYOUT_MAP[key];
  if (!cfg) return;
  closeAllFlyouts(key);
  if (key === "aspect") renderAspectFlyout();
  else if (key === "theme") renderThemeFlyout();
  else if (key === "models" || key === "llm") renderModelStoresModal();
  const panel = $(cfg.panel);
  const btn = $(cfg.btn);
  if (panel) panel.classList.remove("hidden");
  if (btn) {
    btn.classList.add("active");
    if (key === "aspect") btn.classList.add("open");
    btn.setAttribute("aria-expanded", "true");
  }
}

function toggleFlyout(key) {
  const cfg = FLYOUT_MAP[key];
  const panel = cfg ? $(cfg.panel) : null;
  if (!panel) return;
  if (panel.classList.contains("hidden")) openFlyout(key);
  else closeAllFlyouts();
}

function autoResizeComposer() {
  const el = $("composer-input");
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(160, Math.max(22, el.scrollHeight))}px`;
}

function attachWheelStepper(containerEl, inputEl, { step = 1, shiftStep = 5, min = -Infinity, max = Infinity, decimals = 0, onChange }) {
  if (!containerEl || !inputEl) return;
  containerEl.addEventListener("wheel", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const dir = e.deltaY < 0 ? 1 : (e.deltaY > 0 ? -1 : 0);
    if (!dir) return;
    const delta = dir * (e.shiftKey ? shiftStep : step);
    const cur = parseFloat(inputEl.value);
    const base = Number.isFinite(cur) ? cur : Math.max(min, 0);
    let next = Math.max(min, Math.min(max, base + delta));
    if (decimals > 0) {
      const factor = 10 ** decimals;
      next = Math.round(next * factor) / factor;
    } else {
      next = Math.round(next);
    }
    containerEl.classList.remove("wheel-flash");
    void containerEl.offsetWidth;
    containerEl.classList.add("wheel-flash");
    clearTimeout(containerEl._wheelTimer);
    containerEl._wheelTimer = setTimeout(() => containerEl.classList.remove("wheel-flash"), 240);
    onChange(next);
  }, { passive: false });
}

function updateSeedUI() {
  const wrap = $("seed-pill-wrap");
  const btn = $("btn-seed-lock");
  const compInp = $("composer-seed");
  const pipeInp = $("pipe-seed");
  const locked = Number.isInteger(state.seed) && state.seed >= 0;
  if (wrap) wrap.classList.toggle("locked", locked);
  if (btn) {
    btn.textContent = locked ? "🔒" : "🎲";
    btn.title = locked
      ? `Fixed seed: ${state.seed} (click to switch to random -1)`
      : "Random seed (-1) — click to lock to fixed seed (default 0)";
  }
  if (compInp && document.activeElement !== compInp && Number(compInp.value) !== state.seed) {
    compInp.value = String(state.seed);
  }
  if (pipeInp && document.activeElement !== pipeInp && Number(pipeInp.value) !== state.seed) {
    pipeInp.value = String(state.seed);
  }
}

function setSeedValue(nextSeed, immediate = true) {
  const parsed = Math.trunc(Number(nextSeed));
  state.seed = Number.isFinite(parsed) && parsed >= 0 ? Math.min(1125899906842623, parsed) : -1;
  if (state.seed >= 0) state.lastFixedSeed = state.seed;
  updateSeedUI();
  scheduleAutoSave(immediate);
}

function setChatDisplayMode(mode) {
  const clean = ["auto", "open", "collapsed"].includes(mode) ? mode : "auto";
  state.chatDisplayMode = clean;
  try { localStorage.setItem("keystone_chat_display", clean); } catch {}
  state.cardOpenOverrides.clear();
  syncChatDisplayControls();
  scheduleAutoSave();
  if (!state.chatStreaming) renderChat();
}

function syncChatDisplayControls() {
  document.querySelectorAll("#chat-display-seg .chat-display-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.chatDisplayMode);
  });
  if ($("set-chat-display")) $("set-chat-display").value = state.chatDisplayMode;
}

function renderGenerationPresets() {
  const host = $("gen-preset-chips");
  if (!host) return;
  const presets = state.bootstrap?.generation_presets || {};
  const entries = Object.entries(presets);
  if (!entries.length) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `<span class="preset-chips-label">Quick Presets:</span>` + entries
    .map(([key, p]) => {
      const isMatch =
        Math.abs(Number(state.megapixels) - Number(p.megapixels)) < 0.02
        && Number(state.steps) === Number(p.steps)
        && state.attentionPreset === p.attention_preset;
      return `<button type="button" class="preset-chip${isMatch ? " active" : ""}" data-preset-key="${escapeHtml(key)}" title="${escapeHtml(p.desc || p.label)}"><span>${escapeHtml(p.label)}</span><span class="preset-chip-sub">${p.megapixels}MP · ${p.steps}st</span></button>`;
    })
    .join("");
  host.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.presetKey];
      if (!p) return;
      state.megapixels = clampMegapixels(p.megapixels);
      state.steps = clampSteps(p.steps);
      if (p.attention_preset) {
        state.attentionPreset = p.attention_preset;
        applyPresetDefaultsToAttention(state.attentionPreset);
      }
      syncControlsFromState();
      scheduleAutoSave(true);
    });
  });
}

function renderAspectFlyout() {
  const host = $("aspect-flyout");
  if (!host) return;
  const curDims = solveH3Dimensions(state.aspectRatio, state.megapixels);
  const vramGib = getEffectiveVramGib();
  const tier = estimateVramTier(state.megapixels, state.duration, vramGib);
  let html = `
    <div class="aspect-flyout-head">
      <strong>Aspect Ratio</strong>
      <div class="aspect-flyout-head-right">
        <span class="aspect-flyout-dim">${escapeHtml(state.aspectRatio)} · ${curDims.width}×${curDims.height} @ ${state.megapixels.toFixed(1)}MP</span>
        <span class="vram-tier-badge ${tier.cls}" title="Estimated VRAM load (~${tier.estGib.toFixed(1)} GiB) vs configured ${vramGib.toFixed(0)} GiB GPU">${vramGib.toFixed(0)}GB · ${escapeHtml(tier.label)}</span>
      </div>
    </div>
  `;
  for (const grp of ASPECT_RATIO_GROUPS) {
    html += `<div class="aspect-group"><div class="aspect-group-title">${escapeHtml(grp.label)}</div><div class="aspect-grid">`;
    for (const ar of grp.ratios) {
      const [rw, rh] = parseAspectRatio(ar);
      const dims = solveH3Dimensions(ar, state.megapixels);
      const maxBox = 20;
      const scale = Math.min(maxBox / rw, maxBox / rh);
      const bw = Math.max(5, Math.round(rw * scale));
      const bh = Math.max(5, Math.round(rh * scale));
      const active = ar === state.aspectRatio ? " active" : "";
      html += `
        <button type="button" class="aspect-option${active}" data-ar="${escapeHtml(ar)}" title="${escapeHtml(ar)} (${dims.width}×${dims.height})">
          <span class="aspect-shape-wrap"><span class="aspect-shape-box" style="width:${bw}px;height:${bh}px;"></span></span>
          <span class="aspect-ratio-lbl">${escapeHtml(ar)}</span>
          <span class="aspect-dim-lbl">${dims.width}×${dims.height}</span>
        </button>
      `;
    }
    html += `</div></div>`;
  }
  host.innerHTML = html;
  host.querySelectorAll(".aspect-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.aspectRatio = btn.dataset.ar || "9:16";
      updateAspectButtonLabel();
      closeAspectFlyout();
      scheduleAutoSave(true);
      flashSettingsApplied();
    });
  });
}

function closeAspectFlyout() {
  const host = $("aspect-flyout");
  const btn = $("btn-aspect");
  if (host) host.classList.add("hidden");
  if (btn) {
    btn.classList.remove("active", "open");
    btn.setAttribute("aria-expanded", "false");
  }
}

function toggleAspectFlyout() {
  toggleFlyout("aspect");
}

function setAutosaveState(kind, text) {
  const el = $("autosave-badge");
  if (!el) return;
  el.classList.remove("saving", "error");
  if (kind === "saving") el.classList.add("saving");
  else if (kind === "error") el.classList.add("error");
  el.textContent = text;
}

function flashSettingsApplied() {
  const el = $("autosave-badge");
  if (!el) return;
  el.classList.remove("error");
  el.classList.add("saving");
  el.textContent = "✓ Saved · applies next turn";
}

function buildSettingsPayload() {
  return {
    hardware: {
      profile: state.hardware.profile || "rtx_3090_24gb",
      gpu_name: state.hardware.gpu_name || "NVIDIA RTX 3090 (24 GiB)",
      vram_gib: Number(state.hardware.vram_gib || 24),
      vram_guard_max_mp: Number(state.hardware.vram_guard_max_mp || 0.5),
      vram_guard_max_duration: Number(state.hardware.vram_guard_max_duration || 10),
      allow_vae_preview: !!state.hardware.allow_vae_preview,
    },
    comfy: {
      default_unet: state.unetName,
      unet_weight_dtype: state.unetWeightDtype,
      compute_dtype: state.computeDtype,
      enable_fp16_accumulation: !!state.enableFp16Accumulation,
      default_clip: state.clipName,
      clip_device: state.clipDevice,
      default_video_vae: state.videoVaeName,
      default_audio_vae: state.audioVaeName,
    },
    attention: {
      preset: state.attentionPreset,
      cache_preset: state.cachePreset,
      ...state.attention,
    },
    generation: {
      mode: state.mode,
      prompt_preset: state.promptPreset,
      duration: Number(state.duration || 8),
      h3_snap_mode: state.h3SnapMode || "nearest",
      aspect_ratio: state.aspectRatio,
      steps: state.steps,
      cfg: state.cfg,
      seed: state.seed,
      sampler_name: state.samplerName,
      use_video_audio: !!state.useVideoAudio,
      lora_quantized_layers: state.loraQuantizedLayers,
      loras: state.loras.map((r) => ({
        on: !!r.on,
        lora: String(r.lora || ""),
        strength: round2(Number(r.strength ?? 1.0)),
      })),
    },
    cf3090: {
      megapixels: state.megapixels,
      ref_image_size: $("set-ref-image-size")?.value || "auto",
      ref_video_size: $("set-ref-video-size")?.value || "0.15MP",
      ref_qwen_size: $("set-ref-qwen-size")?.value || "0.1MP",
      encode_cache: !!$("set-encode-cache")?.checked,
    },
    live_preview: {
      enabled: $("set-lp-enabled") ? !!$("set-lp-enabled").checked : true,
      pip_auto_open: !!state.pipAutoOpen,
      tae_decoder: $("set-lp-tae")?.value || "taeh3_taehv_madebyollin.safetensors",
      max_resolution: Number($("set-lp-res")?.value || 512),
    },
    ui: {
      pip_auto_open: !!state.pipAutoOpen,
      theme: state.theme || "keystone",
      chat_display: state.chatDisplayMode || "auto",
      sidebar_collapsed: !!$("sidebar")?.classList.contains("collapsed"),
      video_muted: !!state.videoMuted,
      version: 1,
    },
    llm: {
      max_tokens: Number($("set-llm-max-tokens")?.value || 8192),
      video_fps: Number($("set-llm-vfps")?.value || 2.0),
    },
  };
}

async function flushAutoSave() {
  if (state.saveTimer) {
    clearTimeout(state.saveTimer);
    state.saveTimer = null;
  }
  setAutosaveState("saving", "Saving...");
  try {
    const res = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildSettingsPayload()),
    });
    if (res.config && state.bootstrap) {
      state.bootstrap.config = res.config;
    }
    setAutosaveState("saved", "✓ Saved");
  } catch (err) {
    console.error("Auto-save failed:", err);
    setAutosaveState("error", "Save failed");
  }
}

function scheduleAutoSave(immediate = false) {
  updateActiveBadges();
  if (state.saveTimer) clearTimeout(state.saveTimer);
  if (immediate) {
    flushAutoSave();
  } else {
    setAutosaveState("saving", "Saving...");
    state.saveTimer = setTimeout(flushAutoSave, 300);
  }
}

async function syncConversationMeta(fields) {
  if (!state.activeConvId) return;
  try {
    const updated = await api(`/api/conversations/${state.activeConvId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fields),
    });
    const idx = state.conversations.findIndex((c) => c.id === state.activeConvId);
    if (idx >= 0 && updated) {
      state.conversations[idx] = { ...state.conversations[idx], ...updated };
    }
  } catch (err) {
    console.warn("Conversation sync failed:", err);
  }
}

function getPatchSummaryText() {
  const presets = state.bootstrap?.attention_presets || {};
  const info = presets[state.attentionPreset];
  if (!info) return state.attentionPreset;
  if (info.backend === "curveattn") {
    if (info.selection === "sol-attn") {
      return `τ=${Number(state.attention.tau).toFixed(2)} · ${state.attention.qkv_mode}`;
    }
    const qkv = info.selection === "reblock" ? "native" : state.attention.qkv_mode;
    return `${Number(state.attention.keep_percent).toFixed(0)}% · ${qkv}`;
  }
  if (info.backend === "smallbig") {
    return `${state.attention.smallbig_profile} · ${Math.round(Number(state.attention.smallbig_sparsity_ratio) * 100)}%`;
  }
  return "dense";
}

function updateDurationReadout() {
  const hint = $("duration-grid-hint");
  const wrap = $("duration-pill-wrap");
  if (!hint) return;
  const snapped = snapH3Duration(state.duration, state.h3SnapMode);
  hint.textContent = `${snapped.frames}f`;
  if (wrap) {
    wrap.title = `Custom duration: ${state.duration}s → MiniMax H3 17k+5 grid (${state.h3SnapMode}): ${snapped.frames} frames (${snapped.seconds.toFixed(2)}s @ 24fps)`;
  }
}

function updateActiveBadges() {
  const presets = state.bootstrap?.attention_presets || {};
  const info = presets[state.attentionPreset];
  const activeLoraCount = state.loras.filter((r) => r.on && r.lora && Number(r.strength) !== 0).length;

  if ($("badge-attn")) $("badge-attn").textContent = info?.short_label || state.attentionPreset;
  if ($("badge-loras")) $("badge-loras").textContent = `${activeLoraCount} LoRA${activeLoraCount === 1 ? "" : "s"}`;
  if ($("sidebar-model-label")) $("sidebar-model-label").textContent = `H3 · ${state.mode}`;

  if ($("summary-models")) {
    $("summary-models").textContent = `${state.mode} · ${shortModelName(state.unetName)}`;
  }
  if ($("patch-summary")) {
    const cacheTag = state.cachePreset && state.cachePreset !== "off" ? ` · ${state.cachePreset}` : "";
    $("patch-summary").textContent = `${getPatchSummaryText()}${cacheTag}`;
  }
  if ($("summary-sampling")) {
    const smpMap = { er_sde: "ER_SDE", res4com_turbo: "RES4", euler: "Euler" };
    const smpLbl = smpMap[state.samplerName] || state.samplerName;
    $("summary-sampling").textContent = `${smpLbl} · ${state.steps}st · ${state.megapixels.toFixed(1)}MP`;
  }
  updateDurationReadout();
  updateSidebarLlmBadge();

  const lb = $("lora-count-badge");
  if (lb) {
    lb.textContent = String(activeLoraCount);
    lb.classList.toggle("has-active", activeLoraCount > 0);
  }

  const corrupted = state.bootstrap?.config?.discovered_models?.corrupted_models || [];
  const noteParts = [];
  if (info?.vram_note) noteParts.push(info.vram_note);
  if (corrupted.length) {
    noteParts.push(`Skipped ${corrupted.length} corrupt safetensors (${corrupted.join(", ")})`);
  }
  if ($("pipe-patch-note")) {
    $("pipe-patch-note").textContent = noteParts.join(" · ");
  }
}

function updateAttentionDrawerVisibility() {
  const presets = state.bootstrap?.attention_presets || {};
  const info = presets[state.attentionPreset] || { backend: "curveattn", selection: "vsa" };
  const isCurve = info.backend === "curveattn";
  const isSmallBig = info.backend === "smallbig";
  const sel = info.selection || "vsa";

  $("tuning-curveattn").classList.toggle("hidden", !isCurve);
  $("tuning-smallbig").classList.toggle("hidden", !isSmallBig);

  if (isCurve) {
    const isSol = sel === "sol-attn";
    const isReblock = sel === "reblock";
    $("wrap-att-keep").classList.toggle("hidden", isSol);
    $("wrap-att-keep-end").classList.toggle("hidden", isSol);
    $("wrap-att-tau").classList.toggle("hidden", !isSol);
    $("wrap-att-tau-end").classList.toggle("hidden", !isSol);
    $("wrap-reblock-summary").classList.toggle("hidden", !isReblock);
    $("wrap-reblock-updates").classList.toggle("hidden", !isReblock);
    $("wrap-reblock-refresh").classList.toggle("hidden", !isReblock);
    const qkvEl = $("att-qkv");
    if (isReblock) {
      qkvEl.value = "native";
      qkvEl.disabled = true;
      state.attention.qkv_mode = "native";
    } else {
      qkvEl.disabled = false;
    }
  }

  if (isSmallBig) {
    const isTurbo = $("sb-profile").value === "Turbo";
    $("sb-protect").disabled = isTurbo;
    if (isTurbo) {
      $("sb-protect").value = "Off";
      state.attention.smallbig_protect = "Off";
    }
  }

  const cacheOn = state.cachePreset !== "off" && info.supports_cache !== false;
  $("tuning-cache").classList.toggle("hidden", !cacheOn);
  const isManual = state.cachePreset === "manual";
  document.querySelectorAll("[data-cache-manual]").forEach((el) => {
    el.classList.toggle("hidden", !isManual);
  });
}

function syncControlsFromState() {
  $("pipe-mode").value = state.mode;
  $("pipe-unet").value = state.unetName;
  $("pipe-clip").value = state.clipName;
  $("pipe-vvae").value = state.videoVaeName;
  $("pipe-avae").value = state.audioVaeName;
  $("pipe-attn").value = state.attentionPreset;
  $("pipe-cache").value = state.cachePreset;
  $("preset-select").value = state.promptPreset;
  updateAspectButtonLabel();
  if ($("composer-mp")) $("composer-mp").value = state.megapixels.toFixed(1);
  if ($("composer-steps")) $("composer-steps").value = state.steps;
  $("composer-duration").value = state.duration;
  updateDurationReadout();
  const flyout = $("aspect-flyout");
  if (flyout && !flyout.classList.contains("hidden")) renderAspectFlyout();

  const a = state.attention;
  $("att-keep").value = a.keep_percent;
  $("att-keep-end").value = a.keep_percent_end;
  $("att-tau").value = a.tau;
  $("att-tau-end").value = a.tau_end;
  $("att-qkv").value = a.qkv_mode;
  $("att-dense-steps").value = a.dense_steps;
  $("att-dense-last").value = a.dense_last_steps;
  $("att-min-tokens").value = a.min_tokens;
  $("att-dense-backend").value = a.dense_backend;
  $("att-reblock-summary").value = a.reblock_summary;
  $("att-reblock-updates").value = a.reblock_updates;
  $("att-reblock-refresh").value = a.reblock_refresh;
  $("att-protect-audio").checked = !!a.protect_audio;
  $("att-protect-prefix").checked = !!a.protect_prefix;
  $("att-auto-guard").checked = !!a.auto_vram_guard;

  $("sb-profile").value = a.smallbig_profile;
  $("sb-sparsity").value = a.smallbig_sparsity_ratio;
  $("sb-protect").value = a.smallbig_protect;
  $("sb-stream-qkv").checked = !!a.smallbig_stream_qkv;
  $("sb-dense-steps").value = a.dense_steps;
  $("sb-dense-last").value = a.dense_last_steps;

  $("cache-max-mib").value = a.cache_max_mib;
  $("cache-threshold").value = a.cache_threshold;
  $("cache-span").value = a.cache_span;
  $("cache-max-hits").value = a.cache_max_hits;
  $("cache-start").value = a.cache_start_percent;
  $("cache-end").value = a.cache_end_percent;
  $("cache-min-steps").value = a.cache_min_steps;
  $("cache-mode").value = a.cache_mode;
  $("cache-temporal-guard").checked = !!a.cache_temporal_guard;
  $("cache-audio-guard").checked = !!a.cache_audio_guard;

  $("pipe-steps").value = state.steps;
  $("pipe-cfg").value = state.cfg;
  $("pipe-sampler").value = state.samplerName;
  $("pipe-mp").value = state.megapixels.toFixed(1);
  updateSeedUI();
  $("pipe-unet-dtype").value = state.unetWeightDtype;
  $("pipe-compute-dtype").value = state.computeDtype;
  $("pipe-h3-snap").value = state.h3SnapMode;
  $("pipe-clip-device").value = state.clipDevice;
  $("pipe-fp16-accum").checked = !!state.enableFp16Accumulation;
  $("lora-quant-mode").value = state.loraQuantizedLayers;

  if ($("set-hw-profile")) $("set-hw-profile").value = state.hardware.profile || "rtx_3090_24gb";
  if ($("set-hw-vram")) $("set-hw-vram").value = state.hardware.vram_gib ?? 24;
  if ($("set-hw-guard-mp")) $("set-hw-guard-mp").value = state.hardware.vram_guard_max_mp ?? 0.5;
  if ($("set-hw-guard-dur")) $("set-hw-guard-dur").value = state.hardware.vram_guard_max_duration ?? 10;
  if ($("set-hw-allow-vae-prev")) $("set-hw-allow-vae-prev").checked = !!state.hardware.allow_vae_preview;
  if ($("set-pip-auto-open")) $("set-pip-auto-open").checked = !!state.pipAutoOpen;
  syncChatDisplayControls();
  renderGenerationPresets();
  updateAttentionDrawerVisibility();
  updateActiveBadges();
  renderLoraRows();
}

function applyPresetDefaultsToAttention(presetKey) {
  const info = state.bootstrap?.attention_presets?.[presetKey];
  if (!info) return;
  if (info.backend === "curveattn") {
    if (info.keep_percent !== undefined) state.attention.keep_percent = Number(info.keep_percent);
    if (info.keep_percent_end !== undefined) state.attention.keep_percent_end = Number(info.keep_percent_end);
    if (info.tau !== undefined) state.attention.tau = Number(info.tau);
    if (info.tau_end !== undefined) state.attention.tau_end = Number(info.tau_end);
    state.attention.qkv_mode = info.selection === "reblock" ? "native" : (info.qkv_mode || "chunked");
    state.attention.dense_steps = info.dense_steps ?? "1";
    state.attention.dense_last_steps = Number(info.dense_last_steps ?? 0);
    state.attention.min_tokens = Number(info.min_tokens ?? 12288);
    state.attention.protect_audio = !!info.protect_audio;
    state.attention.protect_prefix = !!info.protect_prefix;
    state.attention.dense_backend = info.dense_backend || "comfy_kitchen_int8";
    if (info.reblock_summary) state.attention.reblock_summary = info.reblock_summary;
    if (info.reblock_updates !== undefined) state.attention.reblock_updates = Number(info.reblock_updates);
    if (info.reblock_refresh !== undefined) state.attention.reblock_refresh = Number(info.reblock_refresh);
  } else if (info.backend === "smallbig") {
    state.attention.smallbig_profile = info.profile || "Turbo";
    state.attention.smallbig_sparsity_ratio = Number(info.sparsity_ratio ?? 0.85);
    state.attention.smallbig_protect = info.protect || "Off";
    state.attention.smallbig_stream_qkv = info.stream_qkv !== false;
    state.attention.dense_steps = info.dense_steps ?? "";
    state.attention.dense_last_steps = Number(info.dense_last_steps ?? 0);
  }
}

/* ------------------ CF Loras Filterable Picker & Stack UI ------------------ */

function matchTerms(name, terms) {
  const hay = name.toLowerCase();
  const spans = [];
  for (const term of terms) {
    const at = hay.indexOf(term);
    if (at < 0) return null;
    spans.push([at, at + term.length]);
  }
  return spans;
}

function scoreMatch(name, terms, spans) {
  if (!terms.length) return 0;
  const slash = name.lastIndexOf("/") + 1;
  let s = 0;
  for (const [start] of spans) {
    if (start >= slash) s -= 1000;
    s += start;
  }
  return s + name.length * 0.01;
}

function highlightMatch(name, spans) {
  const slash = name.lastIndexOf("/") + 1;
  const merged = [];
  for (const [a, b] of [...spans].sort((p, q) => p[0] - q[0])) {
    const last = merged[merged.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else merged.push([a, b]);
  }
  const wrapDir = (text, offset) => {
    if (!text) return "";
    if (offset + text.length <= slash) return `<span class="dir">${text}</span>`;
    if (offset >= slash) return text;
    const cut = slash - offset;
    return `<span class="dir">${text.slice(0, cut)}</span>${text.slice(cut)}`;
  };
  let html = "";
  let at = 0;
  for (const [a, b] of merged) {
    html += wrapDir(escapeHtml(name.slice(at, a)), at);
    html += `<span class="hit">${escapeHtml(name.slice(a, b))}</span>`;
    at = b;
  }
  html += wrapDir(escapeHtml(name.slice(at)), at);
  return html;
}

function openLoraPicker(anchorEl, currentLora, onCommit, onCancel) {
  const dm = state.bootstrap?.config?.discovered_models || {};
  const names = dm.loras || [];
  const h3Set = new Set(dm.h3_loras || []);
  if (!names.length) {
    alert("No LoRA .safetensors files found in your configured model folders.");
    if (onCancel) onCancel();
    return;
  }

  document.querySelectorAll(".cflr-picker").forEach((n) => n.remove());

  const root = document.createElement("div");
  root.className = "cflr-picker";
  const input = document.createElement("input");
  input.type = "text";
  input.placeholder = "Type to filter LoRAs… (space-separated terms all must match)";
  input.spellcheck = false;
  const count = document.createElement("div");
  count.className = "cflr-count";
  const list = document.createElement("div");
  list.className = "cflr-list";
  root.append(input, count, list);
  document.body.appendChild(root);

  const rect = anchorEl?.getBoundingClientRect?.();
  const px = rect ? rect.left : window.innerWidth / 2 - 240;
  const py = rect ? rect.bottom + 6 : 140;
  root.style.left = `${Math.max(12, Math.min(px, window.innerWidth - 492))}px`;
  root.style.top = `${Math.max(54, Math.min(py, window.innerHeight - 340))}px`;

  let rows = [];
  let sel = 0;
  let committed = false;

  const close = () => {
    document.removeEventListener("pointerdown", onOutside, true);
    root.remove();
    if (!committed && onCancel) onCancel();
  };
  const commit = (val) => {
    committed = true;
    onCommit(val);
    close();
  };
  const onOutside = (e) => {
    if (!root.contains(e.target)) close();
  };
  const scrollToSel = () => {
    list.children[sel]?.scrollIntoView?.({ block: "nearest" });
  };

  const render = () => {
    const q = input.value.trim().toLowerCase();
    const terms = q ? q.split(/\s+/) : [];
    rows = [];
    for (const name of names) {
      const spans = matchTerms(name, terms);
      if (spans === null) continue;
      rows.push({ name, spans, s: scoreMatch(name, terms, spans) });
    }
    if (terms.length) rows.sort((a, b) => a.s - b.s);
    sel = 0;
    if (!terms.length && currentLora) {
      const at = rows.findIndex((r) => r.name === currentLora);
      if (at > 0) sel = at;
    }
    count.textContent = `${rows.length} of ${names.length} LoRAs`;
    list.replaceChildren();
    if (!rows.length) {
      const empty = document.createElement("div");
      empty.className = "cflr-empty";
      empty.textContent = "No LoRA matches that filter.";
      list.appendChild(empty);
      return;
    }
    rows.forEach((row, i) => {
      const item = document.createElement("div");
      item.className = `cflr-item${i === sel ? " sel" : ""}`;
      item.title = row.name;
      item.innerHTML = `
        <span class="cflr-item-name">${highlightMatch(row.name, row.spans)}</span>
        ${h3Set.has(row.name) ? `<span class="cflr-tag">H3</span>` : ""}
      `;
      item.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        commit(row.name);
      });
      list.appendChild(item);
    });
    scrollToSel();
  };

  const move = (delta) => {
    if (!rows.length) return;
    list.children[sel]?.classList.remove("sel");
    sel = (sel + delta + rows.length) % rows.length;
    list.children[sel]?.classList.add("sel");
    scrollToSel();
  };

  input.addEventListener("input", render);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "PageDown") { e.preventDefault(); move(10); }
    else if (e.key === "PageUp") { e.preventDefault(); move(-10); }
    else if (e.key === "Enter") { e.preventDefault(); if (rows[sel]) commit(rows[sel].name); }
    else if (e.key === "Escape") { e.preventDefault(); close(); }
    e.stopPropagation();
  });

  render();
  setTimeout(() => {
    document.addEventListener("pointerdown", onOutside, true);
    input.focus();
  }, 0);
}

function renderLoraRows() {
  const host = $("lora-rows");
  if (!host) return;
  host.innerHTML = "";
  if (!state.loras.length) {
    host.innerHTML = `<div class="lora-empty">No LoRAs stacked. Click <b>Add LoRA</b> to attach MiniMax H3 LoRAs via <code>KeystoneLoras</code>.</div>`;
    return;
  }
  state.loras.forEach((row, idx) => {
    const el = document.createElement("div");
    el.className = `lora-row${row.on ? "" : " off"}`;
    el.innerHTML = `
      <button class="lora-switch ${row.on ? "on" : ""}" title="Toggle LoRA on/off"></button>
      <button class="lora-name-btn" title="${escapeHtml(row.lora)}">${escapeHtml(shortModelName(row.lora))}</button>
      <div class="lora-strength">
        <button class="btn-str-down" title="-0.05">◀</button>
        <input type="number" step="0.05" min="-4" max="4" value="${Number(row.strength ?? 1.0).toFixed(2)}" />
        <button class="btn-str-up" title="+0.05">▶</button>
      </div>
      <button class="lora-remove-btn" title="Remove LoRA">✕</button>
    `;

    el.querySelector(".lora-switch").addEventListener("click", () => {
      row.on = !row.on;
      renderLoraRows();
      scheduleAutoSave(true);
    });
    const nameBtn = el.querySelector(".lora-name-btn");
    nameBtn.addEventListener("click", () => {
      openLoraPicker(nameBtn, row.lora, (chosen) => {
        row.lora = chosen;
        renderLoraRows();
        scheduleAutoSave(true);
      });
    });
    const strInput = el.querySelector(".lora-strength input");
    el.querySelector(".btn-str-down").addEventListener("click", () => {
      row.strength = round2(Number(row.strength ?? 1.0) - 0.05);
      strInput.value = row.strength.toFixed(2);
      scheduleAutoSave(true);
    });
    el.querySelector(".btn-str-up").addEventListener("click", () => {
      row.strength = round2(Number(row.strength ?? 1.0) + 0.05);
      strInput.value = row.strength.toFixed(2);
      scheduleAutoSave(true);
    });
    strInput.addEventListener("change", () => {
      const parsed = parseFloat(strInput.value);
      if (!Number.isNaN(parsed)) {
        row.strength = round2(parsed);
        strInput.value = row.strength.toFixed(2);
        scheduleAutoSave(true);
      }
    });
    el.querySelector(".lora-remove-btn").addEventListener("click", () => {
      state.loras.splice(idx, 1);
      renderLoraRows();
      scheduleAutoSave(true);
    });
    host.appendChild(el);
  });
}

/* ------------------ Conversations & Persistent Reference Tray ------------------ */

function renderConversations() {
  const list = $("conv-list");
  list.innerHTML = "";
  for (const c of state.conversations) {
    const el = document.createElement("div");
    el.className = `conv-item${c.id === state.activeConvId ? " active" : ""}`;
    el.innerHTML = `
      ${c.job_count ? `<span class="conv-count">${c.job_count}</span>` : ""}
      <span class="conv-title">${escapeHtml(c.title || "Untitled")}</span>
      <button class="conv-del" title="Delete conversation">✕</button>
    `;
    el.addEventListener("click", (e) => {
      if (e.target.closest(".conv-del")) return;
      selectConversation(c.id);
    });
    el.querySelector(".conv-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (state.activeConvId === c.id) {
        state.activeConvId = null;
        state.messages = [];
        state.jobs = [];
        state.attachments = [];
        renderAttachments();
      }
      await refreshConversations();
      renderChat();
    });
    list.appendChild(el);
  }
}

async function refreshConversations(query = "") {
  const data = await api(`/api/conversations${query ? `?q=${encodeURIComponent(query)}` : ""}`);
  state.conversations = data.conversations || [];
  renderConversations();
}

async function selectConversation(cid) {
  if (state.activeConvId !== cid) {
    state.cardOpenOverrides.clear();
  }
  state.activeConvId = cid;
  const conv = state.conversations.find((c) => c.id === cid);
  if (conv) {
    // Only restore per-conversation chat state (mode, preset, pinned references).
    // Never overwrite user's auto-saved UNet / CLIP / VAEs / Attention / LoRAs!
    if (conv.h3_mode) {
      state.mode = conv.h3_mode;
      $("pipe-mode").value = state.mode;
    }
    if (conv.preset && $("preset-select")) {
      state.promptPreset = conv.preset;
      $("preset-select").value = conv.preset;
    }
    state.attachments = Array.isArray(conv.ref_attachments)
      ? conv.ref_attachments.map((a) => ({
          ...a,
          url: a.url || `/api/media/${a.id}`,
          thumb_url: a.thumb_url || `/api/media/${a.id}/thumb`,
        }))
      : [];
    renderAttachments();
    updateActiveBadges();
  }
  const data = await api(`/api/conversations/${cid}/messages`);
  state.messages = data.messages || [];
  state.jobs = data.jobs || [];
  renderConversations();
  renderChat();
}

function renderAttachments() {
  const strip = $("attachment-strip");
  strip.innerHTML = "";
  if (!state.attachments.length) return;

  const hasImg = state.attachments.some((a) => a.kind === "image");
  const hasVid = state.attachments.some((a) => a.kind === "video");
  const header = document.createElement("div");
  header.className = "ref-tray-header";
  const roleLabel = state.mode === "I2VA"
    ? "I2VA: First / Last Frame Anchor (click to switch)"
    : (state.mode === "V2V_GUIDE"
      ? "V2V_GUIDE: Motion Guide + Refs (click for REF2VA)"
      : "REF2VA: <Picture i> Subject/Scene Refs (click for I2VA)");
  header.innerHTML = `
    <span>Pinned references (${state.attachments.length}) · kept across chat turns</span>
    ${hasImg && !hasVid ? `<button class="ref-role-pill" id="btn-toggle-ref-role" title="Switch how attached reference images are used">${escapeHtml(roleLabel)}</button>` : ""}
    ${state.attachments.some((a) => a.kind === "video") ? `<button class="ref-role-pill" id="btn-toggle-ref-audio" title="Keep the original reference video audio instead of generating new audio · on by default for video">${state.useVideoAudio ? "✓ Keep ref audio" : "Keep ref audio"}</button>` : ""}
    <button class="ref-clear-btn" id="btn-clear-refs" title="Remove all pinned references">Clear refs</button>
  `;
  strip.appendChild(header);
  const refAudioBtn = header.querySelector("#btn-toggle-ref-audio");
  if (refAudioBtn) refAudioBtn.addEventListener("click", () => {
    state.useVideoAudio = !state.useVideoAudio;
    state.useVideoAudioTouched = true;
    renderAttachments();
    scheduleAutoSave(true);
  });

  const roleBtn = header.querySelector("#btn-toggle-ref-role");
  if (roleBtn) {
    roleBtn.addEventListener("click", () => {
      state.mode = state.mode === "I2VA" ? "REF2VA" : "I2VA";
      $("pipe-mode").value = state.mode;
      renderAttachments();
      syncConversationMeta({ h3_mode: state.mode });
      scheduleAutoSave(true);
    });
  }
  header.querySelector("#btn-clear-refs").addEventListener("click", () => {
    state.attachments = [];
    renderAttachments();
    syncConversationMeta({ ref_attachments: [] });
  });

  let picN = 0;
  let vidN = 0;
  let audN = 0;
  state.attachments.forEach((att, idx) => {
    let tag = "";
    if (att.kind === "image") {
      picN += 1;
      tag = state.mode === "I2VA" && picN <= 2 ? (picN === 1 ? "First Frame" : "Last Frame") : `<Picture ${picN}>`;
    } else if (att.kind === "video") {
      tag = `<Video ${++vidN}>`;
    } else {
      tag = `<Audio ${++audN}>`;
    }
    const dim = att.width && att.height ? `${att.width}×${att.height}` : "";
    const chip = document.createElement("div");
    chip.className = "att-chip";
    const trimLabel = att.kind === "video" && att.trim_end != null
      ? `${fmtTrimSec(att.trim_start || 0)}–${fmtTrimSec(att.trim_end)}s`
      : "";
    chip.innerHTML = `
      ${att.kind !== "audio" ? `<img src="${escapeHtml(att.thumb_url || att.url)}" alt="" />` : `<span>♪</span>`}
      <span class="att-tag">${escapeHtml(tag)}</span>
      <span>${escapeHtml(att.filename)}</span>
      ${dim ? `<span class="att-dim">${escapeHtml(dim)}</span>` : ""}
      ${att.kind === "audio" && Number(att.duration_s) > 0 ? `<span class="att-dim" title="Audio duration">${fmtTrimSec(att.duration_s)}s</span>` : ""}
      ${trimLabel ? `<span class="att-trim-badge" title="Trimmed reference range">${escapeHtml(trimLabel)}</span>` : ""}
      ${att.kind === "video" && Number(att.duration_s) > 0 ? `<button class="composer-att-trim" title="Trim video reference">✂</button>` : ""}
      <button class="composer-att-rm" title="Remove reference">✕</button>
    `;
    const trimBtn = chip.querySelector(".composer-att-trim");
    if (trimBtn) trimBtn.addEventListener("click", () => openTrimModal(att.id));
    chip.querySelector(".composer-att-rm").addEventListener("click", () => {
      state.attachments.splice(idx, 1);
      renderAttachments();
      syncConversationMeta({ ref_attachments: state.attachments });
    });
    strip.appendChild(chip);
  });
}

function pinAttachmentToTray(att) {
  if (!att || !att.id) return;
  if (!state.attachments.some((a) => a.id === att.id)) {
    state.attachments.push({
      ...att,
      url: att.url || `/api/media/${att.id}`,
      thumb_url: att.thumb_url || `/api/media/${att.id}/thumb`,
    });
    if (att.kind === "video" && !state.useVideoAudioTouched) {
      state.useVideoAudio = true;
    }
    if (state.mode === "T2VA") {
      state.mode = "REF2VA";
      $("pipe-mode").value = "REF2VA";
      scheduleAutoSave(true);
    }
    renderAttachments();
    syncConversationMeta({ ref_attachments: state.attachments, h3_mode: state.mode });
  }
}

let _trimAttId = null;
let _trimBound = false;
let _trimDur = 0;
let _trimRaf = 0;
let _trimDrag = null;
function fmtTrimSec(s) { return `${Number(s).toFixed(1)}`; }
function trimModalEls() {
  return {
    modal: $("trim-modal"), vid: $("trim-preview"),
    sNum: $("trim-start"), eNum: $("trim-end"),
    sR: $("trim-start-r"), eR: $("trim-end-r"),
    hint: $("trim-hint"), range: $("trim-range-label"),
    frame: $("trim-frame-label"), loop: $("trim-loop"),
    timeline: $("trim-timeline"), sel: $("trim-sel"),
    exclL: $("trim-excl-left"), exclR: $("trim-excl-right"),
    hStart: $("trim-handle-start"), hEnd: $("trim-handle-end"),
    playhead: $("trim-playhead"),
  };
}
function _trimVals() {
  const { sNum, eNum } = trimModalEls();
  const dur = _trimDur > 0 ? _trimDur : (Math.max(0, parseFloat(sNum?.max) || 0) || 0);
  let s = Math.max(0, parseFloat(sNum?.value) || 0);
  let e = parseFloat(eNum?.value);
  if (!isFinite(e)) e = dur;
  e = Math.max(0, e);
  if (dur > 0) {
    s = Math.min(s, Math.max(0, dur - 0.1));
    e = Math.min(Math.max(e, s + 0.1), dur);
    if (!(e > s)) e = Math.min(dur, s + 0.1);
  } else if (!(e > s)) {
    e = s + 0.1;
  }
  return { s, e, dur };
}
function _paintTrimTimeline(s, e, dur, ct) {
  const { sel, exclL, exclR, playhead, timeline, hStart, hEnd } = trimModalEls();
  const span = dur > 0 ? dur : Math.max(e, 0.1);
  const pct = (v) => `${Math.max(0, Math.min(100, (v / span) * 100))}%`;
  if (sel) { sel.style.left = pct(s); sel.style.width = pct(Math.max(0, e - s)); }
  if (exclL) exclL.style.width = pct(s);
  if (exclR) { exclR.style.left = pct(e); exclR.style.right = "0"; }
  if (hStart) hStart.style.left = pct(s);
  if (hEnd) hEnd.style.left = pct(e);
  if (playhead && isFinite(ct)) playhead.style.left = pct(Math.max(0, ct));
  if (timeline) {
    timeline.setAttribute("aria-valuemin", "0");
    timeline.setAttribute("aria-valuemax", fmtTrimSec(span));
    timeline.setAttribute("aria-valuetext", `${fmtTrimSec(s)} to ${fmtTrimSec(e)} of ${fmtTrimSec(span)} seconds`);
  }
  if (hStart) hStart.setAttribute("aria-valuetext", `${fmtTrimSec(s)} seconds`);
  if (hEnd) hEnd.setAttribute("aria-valuetext", `${fmtTrimSec(e)} seconds`);
}
function setTrim(s, e, { seek = false } = {}) {
  const { sNum, eNum, sR, eR, vid } = trimModalEls();
  const dur = _trimDur > 0 ? _trimDur : 0;
  if (dur > 0) {
    s = Math.max(0, Math.min(Number(s) || 0, dur - 0.1));
    e = Math.min(Math.max(isFinite(Number(e)) ? Number(e) : dur, s + 0.1), dur);
  }
  if (sNum) sNum.value = fmtTrimSec(s);
  if (eNum) eNum.value = fmtTrimSec(e);
  if (sR) { sR.max = Math.max(dur, 0.1); sR.value = s; }
  if (eR) { eR.max = Math.max(dur, 0.1); eR.value = e; }
  if (seek && vid) { try { vid.currentTime = s; } catch {} }
  updateTrimLabels();
}
function updateTrimLabels() {
  const { hint, range, frame, vid } = trimModalEls();
  const { s, e } = _trimVals();
  const win = Math.max(0, e - s);
  if (range) range.textContent = `${fmtTrimSec(s)}s – ${fmtTrimSec(e)}s (${fmtTrimSec(win)}s selected)`;
  if (hint) hint.textContent = `≈${Math.max(0, Math.round(win * 2))} frames at 2fps · capped at 32 frames per reference`;
  if (frame) frame.textContent = `${fmtTrimSec(win)}s · ${Math.max(0, Math.round(win * 2))}f`;
  _paintTrimTimeline(s, e, _trimDur, vid ? vid.currentTime : s);
}
function _trimTick() {
  const { modal, vid, loop } = trimModalEls();
  if (!modal || modal.classList.contains("hidden")) return;
  const { s, e } = _trimVals();
  if (vid && !vid.paused && isFinite(vid.duration)) {
    _paintTrimTimeline(s, e, _trimDur, vid.currentTime);
    if (loop?.checked && e > s && (vid.currentTime >= e - 0.05 || vid.currentTime < s - 0.25)) {
      try { vid.currentTime = s; } catch {}
    }
  }
  _trimRaf = requestAnimationFrame(_trimTick);
}
function _trimStopTick() {
  if (_trimRaf) cancelAnimationFrame(_trimRaf);
  _trimRaf = 0;
}
function _trimSeekFromEvent(e) {
  const { timeline } = trimModalEls();
  const rect = timeline.getBoundingClientRect();
  const x = (e.clientX - rect.left) / Math.max(1, rect.width);
  return Math.max(0, Math.min(1, x)) * (_trimDur || 0);
}
function _bindTrimModalOnce() {
  if (_trimBound) return;
  _trimBound = true;
  const close = () => closeTrimModal();
  $("btn-close-trim").addEventListener("click", close);
  $("btn-cancel-trim").addEventListener("click", close);
  $("trim-modal").addEventListener("click", (e) => { if (e.target.id === "trim-modal") close(); });
  const { sNum, eNum, vid, loop, timeline, hStart, hEnd } = trimModalEls();
  const onNum = (which) => () => {
    const { s, e } = _trimVals();
    if (which === "s") setTrim(Math.min(s, e - 0.1), e, { seek: true });
    else setTrim(s, Math.max(e, s + 0.1));
    updateTrimLabels();
  };
  sNum.addEventListener("input", onNum("s"));
  eNum.addEventListener("input", onNum("e"));
  sNum.addEventListener("change", onNum("s"));
  eNum.addEventListener("change", onNum("e"));
  vid.addEventListener("loadedmetadata", () => {
    if (isFinite(vid.duration) && vid.duration > 0) {
      _trimDur = vid.duration;
      const { s, e } = _trimVals();
      setTrim(Math.min(s, _trimDur - 0.1), Math.min(Math.max(e, 0.1), _trimDur));
    }
  });
  vid.addEventListener("timeupdate", updateTrimLabels);
  vid.addEventListener("click", () => { if (vid.paused) vid.play().catch(() => {}); else vid.pause(); });
  $("btn-trim-play-sel")?.addEventListener("click", () => {
    const { s } = _trimVals();
    try { vid.currentTime = s; } catch {}
    vid.play().catch(() => {});
  });
  loop?.addEventListener("change", updateTrimLabels);
  const dragMove = (ev) => {
    if (!_trimDrag) return;
    const t = _trimSeekFromEvent(ev);
    const { s: cs, e: ce } = _trimVals();
    if (_trimDrag === "s") setTrim(Math.min(t, ce - 0.1), ce);
    else if (_trimDrag === "e") setTrim(cs, Math.max(t, cs + 0.1));
    else if (_trimDrag === "body") {
      const win = _trimDragWin || (ce - cs);
      const half = win / 2;
      let ns = Math.max(0, Math.min(t - half, _trimDur - win));
      setTrim(ns, ns + win);
    }
  };
  let _trimDragWin = 0;
  const endDrag = () => { _trimDrag = null; };
  hStart.addEventListener("pointerdown", (ev) => { _trimDrag = "s"; hStart.setPointerCapture?.(ev.pointerId); ev.preventDefault(); });
  hEnd.addEventListener("pointerdown", (ev) => { _trimDrag = "e"; hEnd.setPointerCapture?.(ev.pointerId); ev.preventDefault(); });
  timeline.addEventListener("pointerdown", (ev) => {
    if (ev.target === hStart || ev.target === hEnd) return;
    const t = _trimSeekFromEvent(ev);
    const { s: cs, e: ce } = _trimVals();
    if (t >= cs && t <= ce) {
      _trimDrag = "body";
      _trimDragWin = ce - cs;
      timeline.setPointerCapture?.(ev.pointerId);
    } else if (loop?.checked) {
      try { vid.currentTime = cs; } catch {}
      vid.play().catch(() => {});
    } else {
      try { vid.currentTime = t; } catch {}
    }
    ev.preventDefault();
  });
  timeline.addEventListener("pointermove", dragMove);
  timeline.addEventListener("pointerup", endDrag);
  timeline.addEventListener("pointercancel", endDrag);
  const nudge = (which, dir, big) => {
    const { s, e } = _trimVals();
    const d = dir * (big ? 1.0 : 0.1);
    if (which === "s") setTrim(s + d, e, { seek: true });
    else setTrim(s, e + d);
  };
  for (const [el, which] of [[hStart, "s"], [hEnd, "e"]]) {
    el.addEventListener("keydown", (kev) => {
      if (kev.key === "ArrowLeft" || kev.key === "ArrowRight") {
        nudge(which, kev.key === "ArrowRight" ? 1 : -1, kev.shiftKey);
        kev.preventDefault();
      } else if (kev.key === "Home") {
        if (which === "s") setTrim(0, _trimVals().e, { seek: true });
        else setTrim(_trimVals().s, _trimDur);
        kev.preventDefault();
      }
    });
  }
  $("btn-trim-full").addEventListener("click", () => {
    setTrim(0, _trimDur, { seek: true });
  });
  $("btn-trim-match-gen").addEventListener("click", () => {
    const { s } = _trimVals();
    setTrim(s, Math.min(_trimDur, s + Number(state.duration || 7)));
  });
  $("btn-apply-trim").addEventListener("click", () => {
    const att2 = state.attachments.find((a) => a.id === _trimAttId);
    if (!att2) { closeTrimModal(); return; }
    const { s, e } = _trimVals();
    const dur = _trimDur || Number(att2.duration_s) || 0;
    if (dur > 0 && e > s && (s > 0.05 || e < dur - 0.05)) {
      att2.trim_start = Math.round(s * 10) / 10;
      att2.trim_end = Math.round(e * 10) / 10;
    } else {
      delete att2.trim_start;
      delete att2.trim_end;
    }
    closeTrimModal();
    renderAttachments();
    syncConversationMeta({ ref_attachments: state.attachments });
  });
}
function openTrimModal(attId) {
  const att = state.attachments.find((a) => a.id === attId);
  if (!att || att.kind !== "video") return;
  _trimAttId = attId;
  _bindTrimModalOnce();
  const { modal, vid, sNum, eNum, sR, eR, loop } = trimModalEls();
  _trimDur = Number(att.duration_s) || 0;
  $("trim-modal-title").textContent = `Trim video reference — ${att.filename}`;
  vid.pause();
  vid.src = att.url || `/api/media/${att.id}`;
  vid.load();
  const s0 = Number(att.trim_start) || 0;
  const e0 = att.trim_end != null ? Number(att.trim_end) : (_trimDur || 0);
  for (const [el, v] of [[sNum, s0], [eNum, e0], [sR, s0], [eR, e0]]) {
    if (!el) continue;
    el.max = Math.max(_trimDur || e0 || 0.1, 0.1);
    el.value = v;
  }
  if (loop) loop.checked = true;
  try { vid.currentTime = s0; } catch {}
  updateTrimLabels();
  modal.classList.remove("hidden");
  _trimStopTick();
  _trimRaf = requestAnimationFrame(_trimTick);
}
function closeTrimModal() {
  _trimStopTick();
  $("trim-modal").classList.add("hidden");
  const vid = $("trim-preview");
  if (vid) { try { vid.pause(); } catch {} vid.removeAttribute("src"); vid.load?.(); }
  _trimAttId = null;
}

/* ------------------ Preview Cards & Chat Thread ------------------ */

function setGlobalVideoMuted(muted) {
  state.videoMuted = !!muted;
  try { localStorage.setItem("keystone_video_muted", state.videoMuted ? "1" : "0"); } catch {}
  document.querySelectorAll(".preview-card video").forEach((v) => {
    v.muted = state.videoMuted;
  });
  document.querySelectorAll(".btn-card-mute").forEach((b) => {
    b.textContent = state.videoMuted ? "🔇" : "🔊";
    b.title = state.videoMuted ? "Unmute inline videos" : "Mute inline videos";
  });
  scheduleAutoSave();
}

function createPreviewCardEl(job) {
  const card = document.createElement("div");
  const firstOut = (job.outputs || []).find((o) => o.kind === "video") || (job.outputs || [])[0];
  const isDone = job.status === "done" && firstOut;
  const isVideoDone = isDone && firstOut.kind === "video";
  const isErr = job.status === "error";
  const isCancelled = job.status === "cancelled";
  const resolvedSeed = job.meta && job.meta.seed !== undefined && job.meta.seed !== null ? Number(job.meta.seed) : -1;

  const cardAr = job.aspect_ratio || "9:16";
  card.className = `preview-card${isCancelled ? " is-cancelled" : ""}`;
  applyCardAspectStyle(card, cardAr, job.id ? state.inlineCardWidths.get(job.id) : null);
  card.dataset.promptId = job.prompt_id || "";
  card.dataset.jobId = job.id || "";

  const dotCls = isDone ? "dot-green" : (isErr ? "dot-red" : (isCancelled ? "dot-muted" : "dot-amber"));
  const stepText = isDone
    ? "Done"
    : (isErr
      ? "Error"
      : (isCancelled
        ? "Stopped"
        : (job.step ? `Step ${job.step}/${job.total_steps || "?"}` : (job.status || "Queued"))));

  if (isErr) card.style.borderColor = "rgba(239, 68, 68, 0.7)";
  const mediaHtml = isDone
    ? (isVideoDone
      ? `<video src="${escapeHtml(firstOut.url)}" preload="metadata" loop playsinline ${state.videoMuted ? "muted" : ""}></video>`
      : `<img src="${escapeHtml(firstOut.url)}" alt="${escapeHtml(firstOut.filename || "Output")}" />`)
    : `<video class="hidden" loop playsinline muted></video><img class="hidden" alt="" />`;
  const overlayHtml = isErr
    ? `<div style="padding:36px 10px 30px;font-size:11px;color:#fca5a5;overflow:auto;height:100%;word-break:break-word;">${escapeHtml(job.error || "ComfyUI execution failed")}</div>`
    : (isCancelled
      ? `<div class="preview-cancelled-msg">${escapeHtml(job.step ? `Stopped at step ${job.step}/${job.total_steps || "?"}` : "Generation stopped")}</div>`
      : (isDone && !isVideoDone
        ? ""
        : `<button class="preview-center-play" title="Play / Pause">▶</button>`));

  const topToolsHtml = `<div class="preview-top-right-tools">
    ${isDone && isVideoDone ? `<button type="button" class="preview-mini-ico btn-card-mute" title="${state.videoMuted ? "Unmute inline videos" : "Mute inline videos"}">${state.videoMuted ? "🔇" : "🔊"}</button>` : ""}
    <button type="button" class="preview-mini-ico btn-card-resize" title="Cycle size (Compact / Medium / Large)">⤢</button>
    ${isDone ? `<a class="preview-mini-ico btn-card-dl" href="${escapeHtml(firstOut.url)}" download="${escapeHtml(firstOut.filename || "keystone.mp4")}" title="Download output">⬇</a>` : ""}
  </div>`;

  const seedBtnHtml = isDone && Number.isFinite(resolvedSeed) && resolvedSeed >= 0
    ? `<button type="button" class="btn-card-seed" title="Click to lock seed ${resolvedSeed} for next render">#${escapeHtml(String(resolvedSeed).slice(0, 6))}</button>`
    : "";

  card.innerHTML = `
    <button class="preview-pip-btn" title="Pop out floating PiP">PiP ⧉</button>
    ${topToolsHtml}
    <button class="preview-dismiss" title="Dismiss card">✕</button>
    ${mediaHtml}
    ${overlayHtml}
    <div class="preview-bottom-bar">
      <span class="preview-step-label">${escapeHtml(stepText)}</span>
      ${isVideoDone ? `<span class="audio-tag-badge" title="MiniMax H3 synced audio">♪</span>` : ""}
      <div class="preview-bottom-actions">
        ${seedBtnHtml}
        ${isVideoDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-frame" title="Extract last frame as <Picture 1> ref for shot chaining">${SVG_PLUS}Frame</button>` : ""}
        ${isDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-ref" title="Insert render as <Video 1> ref">${SVG_PLUS}Ref</button>` : ""}
      </div>
      <span class="status-dot ${dotCls}"></span>
    </div>
    <div class="preview-resize-handle" title="Drag corner to resize"></div>
  `;

  const videoEl = card.querySelector("video");
  const playBtn = card.querySelector(".preview-center-play");
  if (videoEl) {
    videoEl.muted = state.videoMuted;
    videoEl.addEventListener("error", () => {
      if (!videoEl.src) return;
      const lbl = card.querySelector(".preview-step-label");
      if (lbl) lbl.textContent = "Media load failed";
    });
    const togglePlay = () => {
      if (!videoEl.src) return;
      if (videoEl.paused) {
        videoEl.muted = state.videoMuted;
        videoEl.play().catch(() => {});
        if (playBtn) playBtn.style.opacity = "0";
      } else {
        videoEl.pause();
        if (playBtn) playBtn.style.opacity = "1";
      }
    };
    if (playBtn) playBtn.addEventListener("click", togglePlay);
    videoEl.addEventListener("click", togglePlay);
  }

  const muteBtn = card.querySelector(".btn-card-mute");
  if (muteBtn) {
    muteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setGlobalVideoMuted(!state.videoMuted);
    });
  }

  const resizeBtn = card.querySelector(".btn-card-resize");
  if (resizeBtn) {
    resizeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const base = getDefaultCardWidth(cardAr);
      const maxParent = Math.max(260, (card.parentElement?.clientWidth || 720) - 8);
      const med = Math.min(maxParent, Math.round(base * 1.55));
      const large = Math.min(680, maxParent);
      const cur = Math.round(card.getBoundingClientRect().width || parseFloat(card.style.width) || base);
      let nextW;
      if (cur < med - 24) nextW = med;
      else if (cur < large - 24) nextW = large;
      else nextW = base;
      card.style.width = `${nextW}px`;
      if (job.id) state.inlineCardWidths.set(job.id, nextW);
    });
  }

  const resizeHandle = card.querySelector(".preview-resize-handle");
  if (resizeHandle) {
    let dragging = false;
    let startX = 0;
    let startW = 0;
    let maxW = 680;
    resizeHandle.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      startX = e.clientX;
      startW = card.getBoundingClientRect().width || parseFloat(card.style.width) || getDefaultCardWidth(cardAr);
      maxW = Math.min(760, Math.max(240, (card.parentElement?.clientWidth || 760) - 8));
      resizeHandle.setPointerCapture?.(e.pointerId);
    });
    resizeHandle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const nextW = Math.round(Math.max(140, Math.min(maxW, startW + (e.clientX - startX))));
      card.style.width = `${nextW}px`;
      if (job.id) state.inlineCardWidths.set(job.id, nextW);
    });
    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      resizeHandle.releasePointerCapture?.(e.pointerId);
    };
    resizeHandle.addEventListener("pointerup", endDrag);
    resizeHandle.addEventListener("pointercancel", endDrag);
  }

  const seedBtn = card.querySelector(".btn-card-seed");
  if (seedBtn && resolvedSeed >= 0) {
    seedBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setSeedValue(resolvedSeed, true);
    });
  }

  card.querySelector(".preview-dismiss").addEventListener("click", () => card.remove());
  card.querySelector(".preview-pip-btn").addEventListener("click", () => {
    pip.markUserOpened();
    if (isDone && firstOut) {
      pip.openForOutput({ url: firstOut.url, relPath: firstOut.rel_path, title: firstOut.filename });
    } else {
      pip.openForJob({
        jobId: job.id,
        promptId: job.prompt_id,
        title: `H3 ${job.mode} (${job.duration}s ${job.aspect_ratio})`,
        step: job.step || 0,
        total: job.total_steps || state.steps,
      });
    }
  });

  const frameBtn = card.querySelector(".btn-card-frame");
  if (frameBtn && firstOut) {
    frameBtn.addEventListener("click", async () => {
      frameBtn.disabled = true;
      try {
        await extractLastFrameAsRef(firstOut.rel_path);
      } finally {
        frameBtn.disabled = false;
      }
    });
  }

  const refBtn = card.querySelector(".btn-card-ref");
  if (refBtn && firstOut) {
    refBtn.addEventListener("click", () => insertOutputAsRef(firstOut.rel_path));
  }
  return card;
}

function isNearChatBottom() {
  const sc = $("chat-scroll");
  if (!sc) return true;
  return (sc.scrollHeight - sc.scrollTop - sc.clientHeight) < 110;
}

function scrollChatIfSticky(force = false) {
  const sc = $("chat-scroll");
  if (!sc) return;
  if (force || isNearChatBottom()) {
    sc.scrollTop = sc.scrollHeight;
  }
}

function renderChat() {
  const thread = $("chat-thread");
  thread.innerHTML = "";
  if (!state.messages.length) {
    thread.innerHTML = `
      <div class="empty-state">
        <div class="empty-title">keystone</div>
        <div class="empty-sub">llama.cpp / ninfer-serve ⇄ Berth GPU Broker ⇄ Bundled ComfyUI (Keystone Nodes)</div>
        <div class="empty-hint">
          Attach images, videos, or audio via <b>Media</b> (or drop / paste below). Your active LLM analyzes them in <b>thinking</b> as <code>&lt;Picture i&gt;</code> / <code>&lt;Video k&gt;</code> and crafts MiniMax H3 prompts across multi-turn chat.
        </div>
      </div>
    `;
    return;
  }

  const lastAssistant = [...state.messages].reverse().find((m) => m.role === "assistant");
  const lastAssistantId = lastAssistant ? lastAssistant.id : null;

  for (const m of state.messages) {
    if (m.role === "user") {
      const el = document.createElement("div");
      el.className = "msg-user";
      if (m.attachments && m.attachments.length) {
        const attWrap = document.createElement("div");
        attWrap.className = "msg-attachments";
        let p = 0;
        let v = 0;
        let au = 0;
        for (const a of m.attachments) {
          const tag = a.kind === "video" ? `<Video ${++v}>` : (a.kind === "audio" ? `<Audio ${++au}>` : `<Picture ${++p}>`);
          const chip = document.createElement("div");
          chip.className = "att-chip";
          chip.innerHTML = `
            ${a.kind !== "audio" ? `<img src="${escapeHtml(a.thumb_url || `/api/media/${a.id}/thumb`)}" alt="" />` : "<span>♪</span>"}
            <span class="att-tag">${escapeHtml(tag)}</span>
            <span>${escapeHtml(a.filename)}</span>
            <button class="att-pin-btn inline-ico-btn" title="Pin this reference back into the active tray">${SVG_PLUS}Pin</button>
          `;
          chip.querySelector(".att-pin-btn").addEventListener("click", () => pinAttachmentToTray(a));
          attWrap.appendChild(chip);
        }
        el.appendChild(attWrap);
      }
      const txt = document.createElement("div");
      txt.textContent = m.content || "(Reference media attached)";
      el.appendChild(txt);
      thread.appendChild(el);
      continue;
    }

    const meta = m.h3_meta || {};
    const metrics = m.metrics || {};
    const mode = meta.mode || state.mode;
    const dur = meta.duration || state.duration;
    const ar = meta.aspect_ratio || state.aspectRatio;
    const promptBody = meta.enhanced_prompt || m.content || "";
    const isEdited = !!(meta.original_prompt && meta.original_prompt !== promptBody);
    const batch = state.batchByMsg.get(m.id) || 1;
    const msgJobs = state.jobs
      .filter((j) => j.message_id === m.id)
      .sort((a, b) => (a.created_at || 0) - (b.created_at || 0));
    const activeJob = msgJobs.find((j) => j.status === "running" || j.status === "queued");

    const override = state.cardOpenOverrides.get(m.id) || {};
    const reasoningOpen = override.reasoning !== undefined
      ? !!override.reasoning
      : (state.chatDisplayMode === "open");
    const isLatestAssistant = m.id === lastAssistantId;
    const isLongPrompt = promptBody.length > 360 || promptBody.split("\n").length > 6;
    const defaultPromptCollapsed = state.chatDisplayMode === "collapsed"
      || (state.chatDisplayMode === "auto" && !isLatestAssistant && isLongPrompt);
    const promptCollapsed = override.prompt !== undefined
      ? !override.prompt
      : defaultPromptCollapsed;
    const showPromptToggle = isLongPrompt || state.chatDisplayMode === "collapsed" || promptCollapsed;

    const cardSnapped = snapH3Duration(dur, state.h3SnapMode);
    const el = document.createElement("div");
    el.className = "msg-assistant";
    el.dataset.messageId = m.id;
    el.innerHTML = `
      ${
        m.reasoning
          ? `<details class="reasoning-details"${reasoningOpen ? " open" : ""}><summary>💡 Reasoning <span class="reasoning-char-tag">${escapeHtml(formatCharCount(m.reasoning.length))}</span></summary><div class="reasoning-body">${escapeHtml(m.reasoning)}</div></details>`
          : ""
      }
      <div class="h3-header-badges">
        <span class="h3-badge h3-badge-mode">${escapeHtml(mode)}</span>
        <span class="h3-badge">${escapeHtml(dur)}s · ${cardSnapped.frames}f</span>
        <span class="h3-badge">${escapeHtml(ar)}</span>
        ${m.attachments?.length ? `<span class="h3-badge">${m.attachments.length} ref(s)</span>` : ""}
        ${isEdited ? `<span class="edited-badge">Edited</span>` : ""}
      </div>
      <div class="prompt-wrap">
        <div class="prompt-box${promptCollapsed ? " is-collapsed" : ""}" data-prompt-box>${escapeHtml(promptBody)}</div>
        ${showPromptToggle ? `<button type="button" class="prompt-collapse-btn" data-act="toggle-prompt">${promptCollapsed ? "Expand prompt ▾" : "Collapse ▴"}</button>` : ""}
      </div>
      <div class="msg-toolbar">
        <span class="metrics-span">
          <span>◎ ${(metrics.total_tokens || metrics.completion_tokens || 0).toLocaleString()} tokens</span>
          <span>⏱ ${metrics.elapsed_s || 0}s</span>
          <span>⚡ ${metrics.tok_per_s || 0} t/s</span>
        </span>
        <button class="tool-btn" data-act="copy" title="Copy prompt">⧉</button>
        <button class="tool-btn" data-act="edit" title="Toggle inline prompt edit">✎</button>
        ${isEdited ? `<button class="tool-btn btn-revert-prompt" data-act="revert" title="Revert to original LLM prompt">↺</button>` : ""}
        <button class="tool-btn" data-act="branch" title="Branch conversation from here">⑂</button>
        <button class="tool-btn" data-act="delete" title="Delete message">🗑</button>
        <label class="card-dur-pill" title="Custom duration in seconds (snapped to MiniMax H3 17k+5 @ 24fps)">
          <input type="number" class="card-dur-input" data-act="dur-input" min="0.5" max="60" step="0.5" value="${escapeHtml(dur)}" />
          <span>s</span>
          <span class="card-dur-frames" data-dur-frames>${cardSnapped.frames}f</span>
        </label>
        <button class="status-pill ${activeJob ? "running" : ""}" data-act="create" data-prompt-id="${escapeHtml(activeJob?.prompt_id || "")}" title="${activeJob ? "Click to stop active generation" : "Render video from this prompt"}">
          ${activeJob ? (activeJob.status === "running" ? `■ Stop (${activeJob.step || 0}/${activeJob.total_steps || state.steps})` : "■ Stop (Queued)") : "✦ Create"}
        </button>
        <button class="batch-pill" data-act="batch" title="Click to cycle batch count">×${batch}</button>
      </div>
      <div class="inline-previews" data-previews></div>
    `;

    const detailsEl = el.querySelector(".reasoning-details");
    if (detailsEl) {
      detailsEl.addEventListener("toggle", () => {
        const cur = state.cardOpenOverrides.get(m.id) || {};
        cur.reasoning = detailsEl.open;
        state.cardOpenOverrides.set(m.id, cur);
      });
    }

    const pbox = el.querySelector("[data-prompt-box]");
    const togglePromptBtn = el.querySelector('[data-act="toggle-prompt"]');
    if (togglePromptBtn) {
      togglePromptBtn.addEventListener("click", () => {
        const nowCollapsed = pbox.classList.toggle("is-collapsed");
        togglePromptBtn.textContent = nowCollapsed ? "Expand prompt ▾" : "Collapse ▴";
        const cur = state.cardOpenOverrides.get(m.id) || {};
        cur.prompt = !nowCollapsed;
        state.cardOpenOverrides.set(m.id, cur);
      });
    }

    el.querySelector('[data-act="copy"]').addEventListener("click", () => {
      navigator.clipboard?.writeText(pbox.textContent || "");
    });
    el.querySelector('[data-act="edit"]').addEventListener("click", async () => {
      const editing = pbox.getAttribute("contenteditable") === "true";
      if (!editing) {
        pbox.classList.remove("is-collapsed");
        if (togglePromptBtn) togglePromptBtn.textContent = "Collapse ▴";
        pbox.setAttribute("contenteditable", "true");
        pbox.focus();
      } else {
        pbox.setAttribute("contenteditable", "false");
        const nextPrompt = pbox.textContent.trim();
        if (!meta.original_prompt && nextPrompt !== promptBody) {
          meta.original_prompt = promptBody;
        }
        meta.enhanced_prompt = nextPrompt;
        m.h3_meta = meta;
        await api(`/api/messages/${m.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ h3_meta: meta }),
        });
        renderChat();
      }
    });
    const revertBtn = el.querySelector('[data-act="revert"]');
    if (revertBtn) {
      revertBtn.addEventListener("click", async () => {
        if (!meta.original_prompt) return;
        meta.enhanced_prompt = meta.original_prompt;
        m.h3_meta = meta;
        await api(`/api/messages/${m.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ h3_meta: meta }),
        });
        renderChat();
      });
    }
    el.querySelector('[data-act="branch"]').addEventListener("click", async () => {
      const conv = await api(`/api/messages/${m.id}/branch`, { method: "POST" });
      await refreshConversations();
      await selectConversation(conv.id);
    });
    el.querySelector('[data-act="delete"]').addEventListener("click", async () => {
      await api(`/api/messages/${m.id}`, { method: "DELETE" });
      await selectConversation(state.activeConvId);
    });
    const cardDurInput = el.querySelector('[data-act="dur-input"]');
    const cardFramesEl = el.querySelector("[data-dur-frames]");
    cardDurInput.addEventListener("input", () => {
      const parsed = parseFloat(cardDurInput.value);
      if (!Number.isNaN(parsed) && parsed > 0) {
        meta.duration = Math.max(0.5, Math.min(150, parsed));
        const sn = snapH3Duration(meta.duration, state.h3SnapMode);
        cardFramesEl.textContent = `${sn.frames}f`;
      }
    });
    cardDurInput.addEventListener("change", async () => {
      const parsed = parseFloat(cardDurInput.value);
      if (!Number.isNaN(parsed) && parsed > 0) {
        meta.duration = Math.max(0.5, Math.min(150, parsed));
        await api(`/api/messages/${m.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ h3_meta: meta }),
        }).catch(() => {});
      }
    });
    el.querySelector('[data-act="batch"]').addEventListener("click", () => {
      const next = (batch % 3) + 1;
      state.batchByMsg.set(m.id, next);
      renderChat();
    });
    el.querySelector('[data-act="create"]').addEventListener("click", async () => {
      if (activeJob) {
        await cancelActiveGeneration();
        return;
      }
      const cardAtts = (m.attachments && m.attachments.length)
        ? m.attachments
        : (mode !== "T2VA" ? state.attachments : []);
      const durVal = parseFloat(cardDurInput.value) || Number(meta.duration || dur);
      await triggerGenerate({
        prompt: pbox.textContent.trim(),
        mode: meta.mode || state.mode,
        duration: durVal,
        aspect_ratio: state.aspectRatio,
        message_id: m.id,
        attachment_ids: cardAtts.map((a) => a.id),
        batch_count: state.batchByMsg.get(m.id) || 1,
      });
    });

    const prevHost = el.querySelector("[data-previews]");
    for (const j of msgJobs) {
      prevHost.appendChild(createPreviewCardEl(j));
    }
    thread.appendChild(el);
  }

  $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
}

/* ------------------ Media Uploads, Chat Stream & Video Generation ------------------ */

async function uploadFiles(fileList) {
  const fd = new FormData();
  for (const f of fileList) fd.append("file", f);
  const res = await fetch("/api/media/upload", {
    method: "POST",
    body: fd,
    headers: authHeaders(),
    credentials: "same-origin",
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 423) {
    setVaultUI(false, data.error || "Vault is locked");
    return;
  }
  if (!res.ok) throw new Error(data.error || "Upload failed");
  for (const a of data.attachments || []) {
    state.attachments.push(a);
    if (a.kind === "video" && !state.useVideoAudioTouched) {
      state.useVideoAudio = true;
    }
  }
  if (state.attachments.length && state.mode === "T2VA") {
    state.mode = "REF2VA";
    $("pipe-mode").value = "REF2VA";
    scheduleAutoSave(true);
  }
  renderAttachments();
  await syncConversationMeta({ ref_attachments: state.attachments, h3_mode: state.mode });
}

async function insertOutputAsRef(relPath) {
  const data = await api("/api/media/from-output", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: relPath }),
  });
  if (data.attachment) {
    pinAttachmentToTray(data.attachment);
    switchTab("chat");
  }
}

async function extractLastFrameAsRef(relPath) {
  const data = await api("/api/media/last-frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: relPath }),
  });
  if (data.attachment) {
    pinAttachmentToTray(data.attachment);
    switchTab("chat");
  }
}

function setChatStreamingUI(streaming) {
  state.chatStreaming = !!streaming;
  const sendBtn = $("btn-send");
  if (!sendBtn) return;
  sendBtn.classList.toggle("streaming", state.chatStreaming);
  sendBtn.textContent = state.chatStreaming ? "■" : "↑";
  sendBtn.title = state.chatStreaming
    ? "Stop active LLM generation"
    : "Chat with active LLM to form an official MiniMax H3 prompt";
}

async function cancelActiveGeneration() {
  if (state.chatAbortController) {
    try { state.chatAbortController.abort(); } catch {}
  }
  try {
    await api("/api/cancel", { method: "POST" });
  } catch (err) {
    console.warn("Cancel request failed:", err);
  }
}

async function sendChatMessage({ autoGenerate = false } = {}) {
  if (state.chatStreaming) return;
  const input = $("composer-input");
  const text = input.value.trim();
  if (!text && !state.attachments.length) {
    if (autoGenerate) {
      const lastAssistant = [...state.messages].reverse().find((m) => m.role === "assistant");
      if (lastAssistant) {
        const meta = lastAssistant.h3_meta || {};
        const cardAtts = (lastAssistant.attachments && lastAssistant.attachments.length)
          ? lastAssistant.attachments
          : state.attachments;
        await triggerGenerate({
          prompt: meta.enhanced_prompt || lastAssistant.content || "",
          mode: meta.mode || state.mode,
          duration: Number(meta.duration || state.duration),
          aspect_ratio: state.aspectRatio,
          message_id: lastAssistant.id,
          attachment_ids: cardAtts.map((a) => a.id),
        });
      }
    }
    return;
  }
  input.value = "";
  autoResizeComposer();
  const abortCtrl = new AbortController();
  state.chatAbortController = abortCtrl;
  state.pendingChatRender = false;
  setChatStreamingUI(true);

  const attIds = state.attachments.map((a) => a.id);
  const effectiveMode = state.attachments.length
    ? (state.mode === "T2VA" ? "REF2VA" : state.mode)
    : "T2VA";
  const payload = {
    conversation_id: state.activeConvId,
    message: text,
    attachment_ids: attIds,
    attachment_trims: Object.fromEntries(
      state.attachments
        .filter((a) => a.kind === "video" && a.trim_end != null)
        .map((a) => [a.id, [Number(a.trim_start) || 0, Number(a.trim_end)]])
    ),
    preset: state.promptPreset || "auto_official",
    mode: effectiveMode,
    duration: state.duration,
    aspect_ratio: state.aspectRatio,
    megapixels: state.megapixels,
    steps: state.steps,
    h3_snap_mode: state.h3SnapMode || "nearest",
  };

  const thread = $("chat-thread");
  const empty = thread.querySelector(".empty-state");
  if (empty) empty.remove();

  const userEl = document.createElement("div");
  userEl.className = "msg-user";
  userEl.textContent = text || `(Analyze ${state.attachments.length} reference file(s))`;
  thread.appendChild(userEl);

  const liveEl = document.createElement("div");
  liveEl.className = "msg-assistant is-streaming";
  const startReasonOpen = state.chatDisplayMode !== "collapsed";
  liveEl.innerHTML = `
    <div class="stream-header">
      <div class="stream-header-left">
        <span class="stream-pulse-dot" data-stream-dot></span>
        <strong data-stream-phase>Connecting…</strong>
        <span class="muted" data-stream-status>Starting LLM stream...</span>
      </div>
      <div class="stream-meta">
        <span data-stream-chars>0 chars</span>
        <span class="stream-timer" data-stream-timer>0.0s</span>
      </div>
    </div>
    <details class="reasoning-details"${startReasonOpen ? " open" : ""} data-stream-details>
      <summary>💡 Reasoning <span class="reasoning-char-tag" data-stream-rchars>0 chars</span></summary>
      <div class="reasoning-body" data-stream-reason></div>
    </details>
    <div class="prompt-box is-streaming hidden" data-stream-content></div>
  `;
  thread.appendChild(liveEl);
  scrollChatIfSticky(true);

  const phaseEl = liveEl.querySelector("[data-stream-phase]");
  const statusEl = liveEl.querySelector("[data-stream-status]");
  const charsEl = liveEl.querySelector("[data-stream-chars]");
  const timerEl = liveEl.querySelector("[data-stream-timer]");
  const detailsEl = liveEl.querySelector("[data-stream-details]");
  const rcharsEl = liveEl.querySelector("[data-stream-rchars]");
  const reasonEl = liveEl.querySelector("[data-stream-reason]");
  const contentEl = liveEl.querySelector("[data-stream-content]");
  const dotEl = liveEl.querySelector("[data-stream-dot]");

  let userToggledReasoning = false;
  let programmaticToggle = false;
  let hasCollapsedOnContent = false;
  detailsEl.addEventListener("toggle", () => {
    if (!programmaticToggle) userToggledReasoning = true;
  });

  const tStart = performance.now();
  const tickTimer = setInterval(() => {
    timerEl.textContent = `${((performance.now() - tStart) / 1000).toFixed(1)}s`;
  }, 200);

  let streamError = null;
  let streamCancelled = false;
  let assistantEvent = null;

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      credentials: "same-origin",
      body: JSON.stringify(payload),
      signal: abortCtrl.signal,
    });
    if (resp.status === 423) {
      setVaultUI(false, "Vault is locked.");
      throw new Error("Vault is locked");
    }
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const raw of parts) {
        const line = raw.trim();
        if (!line.startsWith("data:")) continue;
        const bodyStr = line.slice(5).trim();
        if (bodyStr === "[DONE]") continue;
        let ev;
        try { ev = JSON.parse(bodyStr); } catch { continue; }
        if (ev.type === "user_message") {
          state.activeConvId = ev.conversation_id;
          // Keep state.attachments pinned in the Reference Media Tray across turns!
        } else if (ev.type === "status") {
          statusEl.textContent = ev.message || "";
        } else if (ev.type === "vision_prepared") {
          const labels = (ev.media || []).map((x) => x.label).join(", ");
          if (labels) statusEl.textContent = `Vision encoded: ${labels}`;
        } else if (ev.type === "reasoning_delta") {
          phaseEl.textContent = "Thinking…";
          reasonEl.textContent += ev.delta || "";
          rcharsEl.textContent = formatCharCount(reasonEl.textContent.length);
          charsEl.textContent = formatCharCount(reasonEl.textContent.length + contentEl.textContent.length);
          if (detailsEl.open) reasonEl.scrollTop = reasonEl.scrollHeight;
        } else if (ev.type === "content_delta") {
          phaseEl.textContent = "Writing prompt…";
          if (contentEl.classList.contains("hidden")) {
            contentEl.classList.remove("hidden");
          }
          if (state.chatDisplayMode === "auto" && !userToggledReasoning && !hasCollapsedOnContent && detailsEl.open) {
            hasCollapsedOnContent = true;
            programmaticToggle = true;
            detailsEl.open = false;
            programmaticToggle = false;
          }
          contentEl.textContent += ev.delta || "";
          charsEl.textContent = formatCharCount(reasonEl.textContent.length + contentEl.textContent.length);
          contentEl.scrollTop = contentEl.scrollHeight;
        } else if (ev.type === "cancelled") {
          streamCancelled = true;
          phaseEl.textContent = "Stopped";
          statusEl.textContent = "Stopped by user";
          statusEl.style.color = "#cbd5e1";
          contentEl.classList.remove("hidden");
          if (!contentEl.textContent.trim()) {
            contentEl.textContent = "(Generation stopped before completion)";
          }
        } else if (ev.type === "error") {
          streamError = ev.error || "Unknown LLM error";
          phaseEl.textContent = "Error";
          statusEl.textContent = `Error: ${streamError}`;
          statusEl.style.color = "#fca5a5";
          contentEl.classList.remove("hidden");
          contentEl.textContent = `Chat error: ${streamError}`;
          contentEl.style.borderColor = "rgba(239, 68, 68, 0.7)";
        } else if (ev.type === "assistant_message") {
          assistantEvent = ev;
          phaseEl.textContent = "Done";
        }
        scrollChatIfSticky(false);
      }
    }
  } catch (err) {
    if (err?.name === "AbortError" || abortCtrl.signal.aborted) {
      streamCancelled = true;
      phaseEl.textContent = "Stopped";
      statusEl.textContent = "Stopped by user";
      statusEl.style.color = "#cbd5e1";
      contentEl.classList.remove("hidden");
      if (!contentEl.textContent.trim()) {
        contentEl.textContent = "(Generation stopped before completion)";
      }
    } else {
      streamError = err.message || String(err);
      phaseEl.textContent = "Error";
      statusEl.textContent = `Error: ${streamError}`;
      statusEl.style.color = "#fca5a5";
      contentEl.classList.remove("hidden");
      contentEl.textContent = `Chat error: ${streamError}`;
      contentEl.style.borderColor = "rgba(239, 68, 68, 0.7)";
    }
  } finally {
    clearInterval(tickTimer);
    liveEl.classList.remove("is-streaming");
    contentEl.classList.remove("is-streaming");
    if (dotEl) dotEl.style.animation = "none";
    state.chatAbortController = null;
    setChatStreamingUI(false);
  }

  if (state.activeConvId && !streamError && !streamCancelled) {
    await refreshConversations();
    await selectConversation(state.activeConvId);
    if (autoGenerate && assistantEvent?.message) {
      const msg = assistantEvent.message;
      const meta = assistantEvent.parsed || msg.h3_meta || {};
      await triggerGenerate({
        prompt: meta.enhanced_prompt || msg.content || "",
        mode: meta.mode || effectiveMode,
        duration: Number(meta.duration || state.duration),
        aspect_ratio: state.aspectRatio,
        message_id: msg.id,
        attachment_ids: (msg.attachments?.length ? msg.attachments : state.attachments).map((a) => a.id),
      });
    }
  } else if (state.activeConvId && (streamCancelled || state.pendingChatRender)) {
    state.pendingChatRender = false;
    await refreshConversations().catch(() => {});
    if (!streamCancelled) {
      renderChat();
    }
  }
}

function buildWorkflowRequestBody(overrides = {}) {
  const a = state.attention;
  const presetBackend = state.bootstrap?.attention_presets?.[state.attentionPreset]?.backend || "curveattn";
  const attentionOverrides = presetBackend === "smallbig"
    ? {
        dense_steps: a.dense_steps,
        dense_last_steps: a.dense_last_steps,
        smallbig_profile: a.smallbig_profile,
        smallbig_sparsity_ratio: a.smallbig_sparsity_ratio,
        smallbig_protect: a.smallbig_protect,
        smallbig_stream_qkv: a.smallbig_stream_qkv,
      }
    : (presetBackend === "curveattn"
      ? {
          keep_percent: a.keep_percent,
          keep_percent_end: a.keep_percent_end,
          tau: a.tau,
          tau_end: a.tau_end,
          qkv_mode: a.qkv_mode,
          dense_steps: a.dense_steps,
          dense_last_steps: a.dense_last_steps,
          min_tokens: a.min_tokens,
          protect_audio: a.protect_audio,
          protect_prefix: a.protect_prefix,
          dense_backend: a.dense_backend,
          reblock_summary: a.reblock_summary,
          reblock_updates: a.reblock_updates,
          reblock_refresh: a.reblock_refresh,
        }
      : {});
  return {
    conversation_id: state.activeConvId,
    message_id: overrides.message_id || "",
    prompt: overrides.prompt ?? $("composer-input").value.trim(),
    mode: overrides.mode || state.mode,
    duration: Number(overrides.duration || state.duration || 8),
    h3_snap_mode: state.h3SnapMode || "nearest",
    aspect_ratio: overrides.aspect_ratio || state.aspectRatio,
    unet_name: state.unetName,
    unet_weight_dtype: state.unetWeightDtype,
    compute_dtype: state.computeDtype,
    enable_fp16_accumulation: !!state.enableFp16Accumulation,
    clip_name: state.clipName,
    clip_device: state.clipDevice,
    video_vae_name: state.videoVaeName,
    audio_vae_name: state.audioVaeName,
    attention_preset: state.attentionPreset,
    attention_overrides: attentionOverrides,
    cache_preset: state.cachePreset,
    cache_overrides: {
      cache_max_mib: a.cache_max_mib,
      cache_threshold: a.cache_threshold,
      cache_max_hits: a.cache_max_hits,
      cache_span: a.cache_span,
      cache_start_percent: a.cache_start_percent,
      cache_end_percent: a.cache_end_percent,
      cache_min_steps: a.cache_min_steps,
      cache_temporal_guard: a.cache_temporal_guard,
      cache_audio_guard: a.cache_audio_guard,
      cache_mode: a.cache_mode,
    },
    auto_vram_guard: !!a.auto_vram_guard,
    megapixels: state.megapixels,
    steps: state.steps,
    cfg: state.cfg,
    seed: overrides.seed !== undefined ? overrides.seed : state.seed,
    sampler_name: state.samplerName,
    loras: state.loras,
    lora_quantized_layers: state.loraQuantizedLayers,
    attachment_ids: overrides.attachment_ids ?? state.attachments.map((x) => x.id),
    attachment_trims: overrides.attachment_trims ?? Object.fromEntries(
      state.attachments
        .filter((a) => a.kind === "video" && a.trim_end != null)
        .map((a) => [a.id, [Number(a.trim_start) || 0, Number(a.trim_end)]])
    ),
    use_video_audio: !!state.useVideoAudio,
    guide_audio: !!state.useVideoAudio && (overrides.mode || state.mode) === "V2V_GUIDE",
    batch_count: overrides.batch_count || 1,
  };
}

async function triggerGenerate(overrides = {}) {
  const isDirectComposer = !overrides.message_id;
  const body = buildWorkflowRequestBody(overrides);
  if (!body.prompt) {
    alert("Enter or enhance a prompt first.");
    return;
  }
  try {
    const data = await api("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.activeConvId = data.conversation_id;
    if (isDirectComposer) {
      $("composer-input").value = "";
      autoResizeComposer();
    }
    const firstJob = (data.jobs || [])[0];
    if (firstJob) {
      pip.openForJob({
        jobId: firstJob.id,
        promptId: firstJob.prompt_id,
        title: `H3 ${firstJob.mode} (${firstJob.duration}s ${firstJob.aspect_ratio})`,
        step: 0,
        total: firstJob.total_steps || state.steps,
      });
    }
    await refreshConversations();
    await selectConversation(state.activeConvId);
    renderQueueDrawer();
  } catch (err) {
    alert(`Render submit failed: ${err.message || err}`);
  }
}

/* ------------------ Live Preview, Telemetry, Queue, Output, Berth ------------------ */

function updateInlineLivePreview(promptId, payload) {
  const card = document.querySelector(`.preview-card[data-prompt-id="${CSS.escape(promptId)}"]`);
  if (!card) return;
  const stepEl = card.querySelector(".preview-step-label");
  if (stepEl && payload.step !== undefined) {
    stepEl.textContent = payload.total ? `Step ${payload.step}/${payload.total}` : `Step ${payload.step}`;
  }
  if (!payload.image || !payload.mime) return;
  const videoEl = card.querySelector("video");
  const imgEl = card.querySelector("img");
  if (payload.mime === "video/mp4" && videoEl) {
    const oldUrl = state.inlineCardUrls.get(promptId);
    const nextUrl = b64ToBlobUrl(payload.image, "video/mp4");
    state.inlineCardUrls.set(promptId, nextUrl);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    if (imgEl) imgEl.classList.add("hidden");
    videoEl.src = nextUrl;
    videoEl.muted = true;
    videoEl.classList.remove("hidden");
    videoEl.play().catch(() => {});
  } else if (imgEl) {
    imgEl.src = `data:${payload.mime};base64,${payload.image}`;
    imgEl.classList.remove("hidden");
  }
}

function renderTelemetry(t) {
  const v = t.vram || {};
  const r = t.ram || {};
  const b = t.berth || {};
  const c = t.comfy || {};

  if (v.available && v.total_gb) {
    state.liveGpuVramGb = Number(v.total_gb);
    state.liveGpuName = String(v.name || "");
  }
  const totalVram = v.total_gb || getEffectiveVramGib();
  const vPct = totalVram ? Math.min(100, (v.used_gb / totalVram) * 100) : 0;
  const rPct = r.total_gb ? Math.min(100, (r.used_gb / r.total_gb) * 100) : 0;
  $("vram-fill").style.width = `${vPct.toFixed(1)}%`;
  $("vram-text").textContent = `${(v.used_gb ?? 0).toFixed(1)} / ${totalVram.toFixed(0)} GB`;
  $("ram-fill").style.width = `${rPct.toFixed(1)}%`;
  $("ram-text").textContent = `${(r.used_gb ?? 0).toFixed(1)} / ${(r.total_gb ?? 62).toFixed(0)} GB`;
  $("lease-pill").textContent = b.holder || "idle";
  $("queue-count").textContent = String(c.queue_total ?? 0);

  $("dot-comfy").className = `dot ${c.ws_connected ? "dot-green" : "dot-amber"}`;
  $("dot-berth").className = `dot ${b.gateway_up ? "dot-green" : "dot-amber"}`;
  $("dot-chat").className = "dot dot-green";
}

function renderQueueDrawer() {
  const host = $("queue-list");
  host.innerHTML = "";
  if (!state.jobs.length) {
    host.innerHTML = `<div class="muted">No render jobs yet.</div>`;
    return;
  }
  for (const j of state.jobs.slice(0, 30)) {
    const el = document.createElement("div");
    el.className = "queue-item";
    const loraCount = (j.meta?.loras || []).length;
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong>${escapeHtml(j.mode)} · ${j.duration}s · ${escapeHtml(j.aspect_ratio)}</strong>
        <span class="mini-badge">${escapeHtml(j.status)}</span>
      </div>
      <div class="muted">${escapeHtml(shortModelName(j.meta?.unet || ""))} · ${escapeHtml(j.attention_preset || "")}</div>
      <div class="muted">Step ${j.step || 0}/${j.total_steps || "?"} · Cache: ${escapeHtml(j.cache_preset || "off")}${loraCount ? ` · ${loraCount} LoRA(s)` : ""}</div>
      ${j.error ? `<div style="color:#fca5a5;font-size:11px;word-break:break-word;">${escapeHtml(j.error)}</div>` : ""}
    `;
    host.appendChild(el);
  }
}

async function renderOutputs() {
  const data = await api("/api/outputs");
  const grid = $("output-grid");
  grid.innerHTML = "";
  for (const item of data.outputs || []) {
    const card = document.createElement("div");
    card.className = "output-card";
    card.innerHTML = `
      ${
        item.kind === "video"
          ? `<video src="${escapeHtml(item.url)}" controls preload="metadata"></video>`
          : `<img src="${escapeHtml(item.url)}" alt="${escapeHtml(item.filename)}" />`
      }
      <div class="output-card-meta">
        <strong>${escapeHtml(item.filename)}</strong>
        <span class="muted">${item.size_mb} MB · ${escapeHtml(item.rel_path)}</span>
        <div class="output-card-actions">
          ${item.kind === "video" ? `<button class="mini-action btn-out-pip">PiP ⧉</button>` : ""}
          ${item.kind === "video" ? `<button class="mini-action inline-ico-btn btn-out-frame" title="Extract last frame as <Picture 1> ref">${SVG_PLUS}Last Frame</button>` : ""}
          <button class="mini-action inline-ico-btn btn-out-ref">${SVG_PLUS}Insert as Ref</button>
          <a class="mini-action" href="${escapeHtml(item.url)}" download="${escapeHtml(item.filename)}" title="Download file">⬇</a>
        </div>
      </div>
    `;
    const pipBtn = card.querySelector(".btn-out-pip");
    if (pipBtn) {
      pipBtn.addEventListener("click", () => { pip.markUserOpened(); pip.openForOutput({ url: item.url, relPath: item.rel_path, title: item.filename }); });
    }
    const frameBtn = card.querySelector(".btn-out-frame");
    if (frameBtn) {
      frameBtn.addEventListener("click", () => extractLastFrameAsRef(item.rel_path));
    }
    card.querySelector(".btn-out-ref").addEventListener("click", () => insertOutputAsRef(item.rel_path));
    grid.appendChild(card);
  }
}

async function renderBerthTab() {
  const t = await api("/api/berth/status");
  const b = t.berth || {};
  const g = b.glimmer_budget || {};
  const v = t.vram || {};
  const cards = $("berth-cards");
  cards.innerHTML = `
    <div class="berth-card">
      <h4>GPU Lease & Broker</h4>
      <div class="kv-row"><span>Mode</span><strong>${escapeHtml(b.mode || "local_arbiter_fallback")}</strong></div>
      <div class="kv-row"><span>Berth Daemon</span><strong>${b.daemon_up ? "Online" : "Offline (fallback active)"}</strong></div>
      <div class="kv-row"><span>Berth Gateway (:9799)</span><strong>${b.gateway_up ? "Online" : "Offline"}</strong></div>
      <div class="kv-row"><span>Active Lease Holder</span><strong>${escapeHtml(b.holder || "idle")}</strong></div>
      <div class="kv-row"><span>Squatters / Stowaways</span><strong>${(b.squatters || []).length}</strong></div>
    </div>
    <div class="berth-card">
      <h4>LLM VRAM Headroom</h4>
      <div class="kv-row"><span>Quant File Size</span><strong>${g.quant_gib ?? "--"} GiB</strong></div>
      <div class="kv-row"><span>GPU Weights (CPU embed)</span><strong>${g.gpu_weights_gib ?? "--"} GiB</strong></div>
      <div class="kv-row"><span>Vision Tower (mmproj Q8_0)</span><strong>${g.mmproj_gib ?? "--"} GiB</strong></div>
      <div class="kv-row"><span>64K q8_0 KV + SWA + Compute</span><strong>${((g.kv_global_gib || 0) + (g.swa_ring_gib || 0) + (g.compute_gib || 0)).toFixed(2)} GiB</strong></div>
      <div class="kv-row"><span>Peak LLM VRAM</span><strong>${g.peak_llm_gib ?? "--"} / ${g.card_gib ?? getEffectiveVramGib()} GiB</strong></div>
      <div class="kv-row"><span>Berth Handoff Headroom</span><strong style="color:#86efac">${g.headroom_gib ?? "--"} GiB free</strong></div>
    </div>
    <div class="berth-card">
      <h4>Live GPU Processes (${escapeHtml(v.name || state.hardware.gpu_name || "GPU")})</h4>
      ${(v.processes || []).length
        ? (v.processes || []).map((p) => `<div class="kv-row"><span>${escapeHtml(p.name || "pid")} (${p.pid})</span><strong>${p.vram_mb} MiB</strong></div>`).join("")
        : `<div class="muted">No active CUDA processes reported.</div>`}
    </div>
  `;

  const nodes = state.bootstrap?.comfy?.nodes || {};
  const chips = $("node-chips");
  chips.innerHTML = Object.entries(nodes)
    .map(([name, ok]) => `<span class="node-chip ${ok ? "ok" : "miss"}">${ok ? "✓" : "✕"} ${escapeHtml(name)}</span>`)
    .join("");
}

function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
  if (name === "comfyui") {
    const iframe = $("comfy-iframe");
    if (iframe.src === "about:blank") iframe.src = "http://127.0.0.1:8188";
  } else if (name === "output") {
    renderOutputs();
  } else if (name === "berth") {
    renderBerthTab();
  }
}

function upsertJobInState(job) {
  if (!job || !job.id) return;
  const idx = state.jobs.findIndex((j) => j.id === job.id);
  if (idx >= 0) state.jobs[idx] = job;
  else state.jobs.unshift(job);
}

function revokeInlineCardUrl(promptId) {
  if (!promptId) return;
  const oldUrl = state.inlineCardUrls.get(promptId);
  if (oldUrl) {
    URL.revokeObjectURL(oldUrl);
    state.inlineCardUrls.delete(promptId);
  }
}

function updateJobProgressInPlace(job) {
  if (!job || !job.prompt_id) return;
  const stepText = job.step ? `Step ${job.step}/${job.total_steps || state.steps}` : (job.status || "Running");
  const card = document.querySelector(`.preview-card[data-prompt-id="${CSS.escape(job.prompt_id)}"]`);
  if (card) {
    const lbl = card.querySelector(".preview-step-label");
    if (lbl) lbl.textContent = stepText;
  }
  if (job.message_id) {
    const msgEl = document.querySelector(`.msg-assistant[data-message-id="${CSS.escape(job.message_id)}"]`);
    const pill = msgEl?.querySelector('[data-act="create"]');
    if (pill && pill.classList.contains("running")) {
      pill.textContent = `■ Stop (${job.step || 0}/${job.total_steps || state.steps})`;
    }
  }
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  state.ws = ws;
  ws.onopen = () => {
    if (state.wsConnectedOnce && state.activeConvId && !state.chatStreaming) {
      const hasActive = state.jobs.some((j) => j.status === "queued" || j.status === "running");
      if (hasActive) {
        selectConversation(state.activeConvId).catch(() => {});
      }
    }
    state.wsConnectedOnce = true;
  };
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === "telemetry") {
      renderTelemetry(msg.data);
    } else if (msg.type === "job_queued" && msg.job) {
      upsertJobInState(msg.job);
      if (!state.chatStreaming && msg.job.conversation_id === state.activeConvId) {
        renderChat();
      } else if (state.chatStreaming) {
        state.pendingChatRender = true;
      }
      renderQueueDrawer();
    } else if (msg.type === "live_preview") {
      updateInlineLivePreview(msg.prompt_id, msg.payload || {});
      pip.applyLivePreview(msg.prompt_id, msg.job_id, msg.payload || {});
    } else if (msg.type === "job_progress" && msg.job) {
      upsertJobInState(msg.job);
      updateJobProgressInPlace(msg.job);
      renderQueueDrawer();
    } else if (msg.type === "job_done" && msg.job) {
      upsertJobInState(msg.job);
      revokeInlineCardUrl(msg.prompt_id);
      pip.applyJobDone(msg.prompt_id, msg.job.id, msg.outputs || msg.job.outputs || []);
      if (state.chatStreaming) {
        state.pendingChatRender = true;
      } else {
        renderChat();
      }
      renderQueueDrawer();
    } else if (msg.type === "job_cancelled" && msg.job) {
      upsertJobInState(msg.job);
      revokeInlineCardUrl(msg.prompt_id);
      pip.applyJobCancelled(msg.prompt_id, msg.job.id, msg.error || msg.job.error || "Stopped by user");
      if (state.chatStreaming) {
        state.pendingChatRender = true;
      } else {
        renderChat();
      }
      renderQueueDrawer();
    } else if (msg.type === "job_error" && msg.job) {
      upsertJobInState(msg.job);
      revokeInlineCardUrl(msg.prompt_id);
      if (msg.job.status === "cancelled") {
        pip.applyJobCancelled(msg.prompt_id, msg.job.id, msg.error || msg.job.error || "Stopped by user");
      } else {
        pip.applyJobError(msg.prompt_id, msg.job.id, msg.error || msg.job.error);
      }
      if (state.chatStreaming) {
        state.pendingChatRender = true;
      } else {
        renderChat();
      }
      renderQueueDrawer();
    }
  };
  ws.onclose = () => setTimeout(connectWs, 2000);
}

/* ------------------ Populate Selectors & Hydrate Saved Config ------------------ */

function populateModelDropdowns(discovered, comfyCfg) {
  const h3Unets = discovered?.h3_unets || [];
  const allUnets = discovered?.all_unets || h3Unets;
  const h3Set = new Set(h3Unets);
  const otherUnets = allUnets.filter((u) => !h3Set.has(u));
  let unetHtml = "";
  if (h3Unets.length) {
    unetHtml += `<optgroup label="MiniMax H3 Checkpoints">${h3Unets
      .map((u) => `<option value="${escapeHtml(u)}" title="${escapeHtml(u)}">${escapeHtml(shortModelName(u))}</option>`)
      .join("")}</optgroup>`;
  }
  if (otherUnets.length) {
    unetHtml += `<optgroup label="Other Diffusion Models">${otherUnets
      .map((u) => `<option value="${escapeHtml(u)}" title="${escapeHtml(u)}">${escapeHtml(shortModelName(u))}</option>`)
      .join("")}</optgroup>`;
  }
  if (!unetHtml && comfyCfg?.default_unet) {
    unetHtml = `<option value="${escapeHtml(comfyCfg.default_unet)}">${escapeHtml(shortModelName(comfyCfg.default_unet))}</option>`;
  }
  $("pipe-unet").innerHTML = unetHtml;

  const clips = discovered?.text_encoders?.length ? discovered.text_encoders : [comfyCfg?.default_clip].filter(Boolean);
  $("pipe-clip").innerHTML = clips
    .map((c) => `<option value="${escapeHtml(c)}" title="${escapeHtml(c)}">${escapeHtml(shortModelName(c))}</option>`)
    .join("");

  const vvaes = discovered?.video_vaes?.length ? discovered.video_vaes : (discovered?.vaes || [comfyCfg?.default_video_vae].filter(Boolean));
  $("pipe-vvae").innerHTML = vvaes
    .map((v) => `<option value="${escapeHtml(v)}" title="${escapeHtml(v)}">${escapeHtml(shortModelName(v))}</option>`)
    .join("");

  const avaes = discovered?.audio_vaes?.length ? discovered.audio_vaes : (discovered?.vaes || [comfyCfg?.default_audio_vae].filter(Boolean));
  $("pipe-avae").innerHTML = avaes
    .map((v) => `<option value="${escapeHtml(v)}" title="${escapeHtml(v)}">${escapeHtml(shortModelName(v))}</option>`)
    .join("");

  const rawTaes = discovered?.tae_decoders || [];
  const lpTae = state.bootstrap?.config?.live_preview?.tae_decoder;
  const taes = ["auto", ...new Set([...rawTaes, ...(lpTae && lpTae !== "auto" ? [lpTae] : [])])];
  $("set-lp-tae").innerHTML = taes
    .map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t === "auto" ? "auto (TAEHV if present, else latent2rgb)" : t)}</option>`)
    .join("");
}

function populateSelectors() {
  const b = state.bootstrap;
  const cfg = b.config;
  const gen = cfg.generation || {};
  const att = cfg.attention || {};

  $("preset-select").innerHTML = Object.entries(b.prompt_presets || {})
    .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.label)}</option>`)
    .join("");

  $("pipe-attn").innerHTML = Object.entries(b.attention_presets || {})
    .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.short_label || v.label)}</option>`)
    .join("");

  $("pipe-cache").innerHTML = Object.entries(b.cache_presets || {})
    .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v)}</option>`)
    .join("");

  if ($("set-hw-profile") && b.hardware_profiles) {
    $("set-hw-profile").innerHTML = Object.entries(b.hardware_profiles)
      .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.label || k)}</option>`)
      .join("");
  }

  if ($("set-theme")) {
    $("set-theme").innerHTML = THEMES
      .map((t) => `<option value="${escapeHtml(t.id)}">${escapeHtml(t.name)} — ${escapeHtml(t.tag)}</option>`)
      .join("");
    $("set-theme").value = state.theme;
  }

  populateModelDropdowns(cfg.discovered_models, cfg.comfy);

  // Hydrate unified state from saved config.json
  state.mode = gen.mode || "REF2VA";
  state.promptPreset = gen.prompt_preset || "auto_official";
  state.duration = Number(gen.duration || 8);
  state.h3SnapMode = gen.h3_snap_mode || "nearest";
  state.aspectRatio = ALL_ASPECT_RATIOS.includes(gen.aspect_ratio) ? gen.aspect_ratio : "9:16";
  state.steps = clampSteps(gen.steps ?? 6);
  state.cfg = Number(gen.cfg ?? 1.0);
  state.seed = Number.isFinite(Number(gen.seed)) ? Math.trunc(Number(gen.seed)) : 0;
  if (state.seed >= 0) state.lastFixedSeed = state.seed;
  state.samplerName = gen.sampler_name || "er_sde";
  state.megapixels = clampMegapixels(cfg.cf3090?.megapixels ?? 0.4);
  state.hardware = { ...state.hardware, ...(cfg.hardware || {}) };
  state.loraQuantizedLayers = gen.lora_quantized_layers || "auto";
  state.loras = Array.isArray(gen.loras) ? gen.loras.map((r) => ({ ...r })) : [];
  state.useVideoAudio = gen.use_video_audio ?? true;
  state.pipAutoOpen = !!(cfg.live_preview?.pip_auto_open ?? cfg.ui?.pip_auto_open ?? false);
  pip.setAutoOpen(state.pipAutoOpen);
  const uiCfg = cfg.ui || {};
  if (uiCfg.theme) state.theme = uiCfg.theme;
  if (uiCfg.chat_display) state.chatDisplayMode = uiCfg.chat_display;
  if (typeof uiCfg.video_muted === "boolean") state.videoMuted = uiCfg.video_muted;
  try {
    localStorage.setItem("keystone_theme", state.theme);
    localStorage.setItem("keystone_chat_display", state.chatDisplayMode);
    localStorage.setItem("keystone_video_muted", state.videoMuted ? "1" : "0");
    if (uiCfg.sidebar_collapsed !== undefined) {
      localStorage.setItem("keystone_sidebar_collapsed", uiCfg.sidebar_collapsed ? "1" : "0");
    }
  } catch {}
  if (typeof uiCfg.sidebar_collapsed === "boolean" && $("sidebar")) {
    $("sidebar").classList.toggle("collapsed", !!uiCfg.sidebar_collapsed);
  }

  state.unetName = cfg.comfy.default_unet;
  state.unetWeightDtype = cfg.comfy.unet_weight_dtype || "default";
  state.computeDtype = cfg.comfy.compute_dtype || "bf16";
  state.enableFp16Accumulation = cfg.comfy.enable_fp16_accumulation !== false;
  state.clipName = cfg.comfy.default_clip;
  state.clipDevice = cfg.comfy.clip_device || "default";
  state.videoVaeName = cfg.comfy.default_video_vae;
  state.audioVaeName = cfg.comfy.default_audio_vae;

  state.attentionPreset = att.preset || "curveattn_vsa_chunked";
  state.cachePreset = att.cache_preset || "off";
  state.attention = { ...state.attention, ...att };

  // Modal & LLM shared fields
  if ($("set-ref-image-size")) $("set-ref-image-size").value = cfg.cf3090.ref_image_size || "auto";
  if ($("set-ref-video-size")) $("set-ref-video-size").value = cfg.cf3090.ref_video_size || "0.15MP";
  if ($("set-ref-qwen-size")) $("set-ref-qwen-size").value = cfg.cf3090.ref_qwen_size || "0.1MP";
  if ($("set-encode-cache")) $("set-encode-cache").checked = !!cfg.cf3090.encode_cache;
  if ($("set-lp-enabled")) $("set-lp-enabled").checked = cfg.live_preview.enabled !== false;
  if ($("set-pip-auto-open")) $("set-pip-auto-open").checked = !!state.pipAutoOpen;
  if ($("set-lp-tae")) $("set-lp-tae").value = cfg.live_preview.tae_decoder;
  if ($("set-lp-res")) $("set-lp-res").value = cfg.live_preview.max_resolution;
  if ($("set-llm-max-tokens")) $("set-llm-max-tokens").value = cfg.llm.max_tokens || 8192;
  if ($("set-llm-vfps")) $("set-llm-vfps").value = cfg.llm.video_fps;

  syncControlsFromState();
}

/* ------------------ UI Event Wiring ------------------ */

function wireUI() {
  document.querySelectorAll(".tab-btn").forEach((b) =>
    b.addEventListener("click", () => switchTab(b.dataset.tab))
  );

  $("btn-toggle-sidebar").addEventListener("click", () => {
    const collapsed = $("sidebar").classList.toggle("collapsed");
    try { localStorage.setItem("keystone_sidebar_collapsed", collapsed ? "1" : "0"); } catch {}
    scheduleAutoSave();
  });

  $("btn-new-chat").addEventListener("click", async () => {
    const conv = await api("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        h3_mode: state.mode,
        preset: state.promptPreset,
        unet_name: state.unetName,
        attention_preset: state.attentionPreset,
        cache_preset: state.cachePreset,
        ref_attachments: [],
      }),
    });
    state.attachments = [];
    renderAttachments();
    await refreshConversations();
    await selectConversation(conv.id);
  });

  let searchTimer = null;
  $("conv-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refreshConversations(e.target.value), 180);
  });

  // Inline Pipeline Bar (immediate auto-save on every selection)
  $("pipe-mode").addEventListener("change", (e) => {
    state.mode = e.target.value;
    renderAttachments();
    syncConversationMeta({ h3_mode: state.mode });
    scheduleAutoSave(true);
    flashSettingsApplied();
  });
  $("pipe-unet").addEventListener("change", (e) => {
    state.unetName = e.target.value;
    scheduleAutoSave(true);
  });
  $("pipe-clip").addEventListener("change", (e) => {
    state.clipName = e.target.value;
    scheduleAutoSave(true);
  });
  $("pipe-vvae").addEventListener("change", (e) => {
    state.videoVaeName = e.target.value;
    scheduleAutoSave(true);
  });
  $("pipe-avae").addEventListener("change", (e) => {
    state.audioVaeName = e.target.value;
    scheduleAutoSave(true);
  });
  $("pipe-attn").addEventListener("change", (e) => {
    state.attentionPreset = e.target.value;
    applyPresetDefaultsToAttention(state.attentionPreset);
    syncControlsFromState();
    scheduleAutoSave(true);
  });
  $("pipe-cache").addEventListener("change", (e) => {
    state.cachePreset = e.target.value;
    state.attention.cache_preset = state.cachePreset;
    updateAttentionDrawerVisibility();
    scheduleAutoSave(true);
  });

  // Top Flyout Pill Triggers (Models, Attention, Sampling, LoRAs, LLM, Theme)
  for (const key of ["models", "attention", "sampling", "loras", "llm", "theme"]) {
    const cfg = FLYOUT_MAP[key];
    const btn = cfg ? $(cfg.btn) : null;
    if (btn) {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleFlyout(key);
      });
    }
  }
  if ($("set-theme")) {
    $("set-theme").addEventListener("change", (e) => applyTheme(e.target.value, true));
  }

  $("btn-refresh-models").addEventListener("click", async () => {
    const btn = $("btn-refresh-models");
    btn.disabled = true;
    try {
      const data = await api("/api/models");
      state.bootstrap.config.discovered_models = data.discovered_models;
      populateModelDropdowns(data.discovered_models, data.config?.comfy || data.comfy); renderModelStoresModal();
      syncControlsFromState();
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-reset-patch").addEventListener("click", () => {
    applyPresetDefaultsToAttention(state.attentionPreset);
    syncControlsFromState();
    scheduleAutoSave(true);
  });

  // Inline Attention Patch & Cache & Sampler auto-save bindings
  const bindNum = (id, setter) => {
    $(id).addEventListener("input", () => {
      const v = parseFloat($(id).value);
      if (!Number.isNaN(v)) {
        setter(v);
        scheduleAutoSave(false);
      }
    });
  };
  const bindSel = (id, setter) => {
    $(id).addEventListener("change", () => {
      setter($(id).value);
      updateAttentionDrawerVisibility();
      scheduleAutoSave(true);
    });
  };
  const bindChk = (id, setter) => {
    $(id).addEventListener("change", () => {
      setter($(id).checked);
      scheduleAutoSave(true);
    });
  };

  bindNum("att-keep", (v) => { state.attention.keep_percent = v; });
  bindNum("att-keep-end", (v) => { state.attention.keep_percent_end = v; });
  bindNum("att-tau", (v) => { state.attention.tau = v; });
  bindNum("att-tau-end", (v) => { state.attention.tau_end = v; });
  bindSel("att-qkv", (v) => { state.attention.qkv_mode = v; });
  $("att-dense-steps").addEventListener("input", (e) => { state.attention.dense_steps = e.target.value; scheduleAutoSave(false); });
  bindNum("att-dense-last", (v) => { state.attention.dense_last_steps = Math.round(v); });
  bindNum("att-min-tokens", (v) => { state.attention.min_tokens = Math.round(v); });
  bindSel("att-dense-backend", (v) => { state.attention.dense_backend = v; });
  bindSel("att-reblock-summary", (v) => { state.attention.reblock_summary = v; });
  bindNum("att-reblock-updates", (v) => { state.attention.reblock_updates = Math.round(v); });
  bindNum("att-reblock-refresh", (v) => { state.attention.reblock_refresh = Math.round(v); });
  bindChk("att-protect-audio", (v) => { state.attention.protect_audio = v; });
  bindChk("att-protect-prefix", (v) => { state.attention.protect_prefix = v; });
  bindChk("att-auto-guard", (v) => { state.attention.auto_vram_guard = v; });

  bindSel("sb-profile", (v) => { state.attention.smallbig_profile = v; });
  bindNum("sb-sparsity", (v) => { state.attention.smallbig_sparsity_ratio = v; });
  bindSel("sb-protect", (v) => { state.attention.smallbig_protect = v; });
  bindChk("sb-stream-qkv", (v) => { state.attention.smallbig_stream_qkv = v; });
  $("sb-dense-steps").addEventListener("input", (e) => { state.attention.dense_steps = e.target.value; scheduleAutoSave(false); });
  bindNum("sb-dense-last", (v) => { state.attention.dense_last_steps = Math.round(v); });

  bindNum("cache-max-mib", (v) => { state.attention.cache_max_mib = Math.round(v); });
  bindNum("cache-threshold", (v) => { state.attention.cache_threshold = v; });
  bindSel("cache-span", (v) => { state.attention.cache_span = v; });
  bindNum("cache-max-hits", (v) => { state.attention.cache_max_hits = Math.round(v); });
  bindNum("cache-start", (v) => { state.attention.cache_start_percent = v; });
  bindNum("cache-end", (v) => { state.attention.cache_end_percent = v; });
  bindNum("cache-min-steps", (v) => { state.attention.cache_min_steps = Math.round(v); });
  bindSel("cache-mode", (v) => { state.attention.cache_mode = v; });
  bindChk("cache-temporal-guard", (v) => { state.attention.cache_temporal_guard = v; });
  bindChk("cache-audio-guard", (v) => { state.attention.cache_audio_guard = v; });

  const setStepsSynced = (rawVal, immediate = false) => {
    const next = clampSteps(rawVal);
    state.steps = next;
    if ($("pipe-steps") && Number($("pipe-steps").value) !== next) $("pipe-steps").value = next;
    if ($("composer-steps") && Number($("composer-steps").value) !== next) $("composer-steps").value = next;
    renderGenerationPresets();
    scheduleAutoSave(immediate);
    flashSettingsApplied();
  };
  const setMpSynced = (rawVal, immediate = false) => {
    const next = clampMegapixels(rawVal);
    state.megapixels = next;
    const fmt = next.toFixed(1);
    if ($("pipe-mp") && $("pipe-mp").value !== fmt) $("pipe-mp").value = fmt;
    if ($("composer-mp") && $("composer-mp").value !== fmt) $("composer-mp").value = fmt;
    updateAspectButtonLabel();
    renderGenerationPresets();
    const fly = $("aspect-flyout");
    if (fly && !fly.classList.contains("hidden")) renderAspectFlyout();
    scheduleAutoSave(immediate);
    flashSettingsApplied();
  };

  $("pipe-steps").addEventListener("input", () => {
    const v = parseFloat($("pipe-steps").value);
    if (!Number.isNaN(v)) setStepsSynced(v, false);
  });
  $("pipe-steps").addEventListener("change", () => setStepsSynced($("pipe-steps").value, true));
  bindNum("pipe-cfg", (v) => { state.cfg = v; });
  bindSel("pipe-sampler", (v) => { state.samplerName = v; });
  $("pipe-mp").addEventListener("input", () => {
    const v = parseFloat($("pipe-mp").value);
    if (!Number.isNaN(v)) setMpSynced(v, false);
  });
  $("pipe-mp").addEventListener("change", () => setMpSynced($("pipe-mp").value, true));
  if ($("pipe-seed")) {
    $("pipe-seed").addEventListener("input", () => {
      const v = parseInt($("pipe-seed").value, 10);
      if (!Number.isNaN(v)) setSeedValue(v, false);
    });
    $("pipe-seed").addEventListener("change", () => setSeedValue($("pipe-seed").value, true));
  }
  if ($("composer-seed")) {
    $("composer-seed").addEventListener("input", () => {
      const v = parseInt($("composer-seed").value, 10);
      if (!Number.isNaN(v)) setSeedValue(v, false);
    });
    $("composer-seed").addEventListener("change", () => setSeedValue($("composer-seed").value, true));
  }
  if ($("btn-seed-zero")) {
    $("btn-seed-zero").addEventListener("click", () => setSeedValue(0, true));
  }
  if ($("btn-seed-rand")) {
    $("btn-seed-rand").addEventListener("click", () => setSeedValue(-1, true));
  }
  if ($("btn-seed-lock")) {
    $("btn-seed-lock").addEventListener("click", () => {
      if (state.seed >= 0) {
        setSeedValue(-1, true);
      } else {
        setSeedValue(state.lastFixedSeed >= 0 ? state.lastFixedSeed : 0, true);
      }
    });
  }
  document.querySelectorAll("#chat-display-seg .chat-display-btn").forEach((btn) => {
    btn.addEventListener("click", () => setChatDisplayMode(btn.dataset.mode));
  });
  if ($("set-chat-display")) {
    $("set-chat-display").addEventListener("change", (e) => setChatDisplayMode(e.target.value));
  }

  // Hardware Profile (hardware-agnostic, defaults to RTX 3090 24 GiB)
  if ($("set-hw-profile")) {
    $("set-hw-profile").addEventListener("change", (e) => {
      const profKey = e.target.value;
      const prof = state.bootstrap?.hardware_profiles?.[profKey];
      state.hardware.profile = profKey;
      if (prof && profKey !== "custom") {
        state.hardware.gpu_name = prof.gpu_name;
        state.hardware.vram_gib = Number(prof.vram_gib);
        state.hardware.vram_guard_max_mp = Number(prof.vram_guard_max_mp);
        state.hardware.vram_guard_max_duration = Number(prof.vram_guard_max_duration);
        state.hardware.allow_vae_preview = !!prof.allow_vae_preview;
      }
      syncControlsFromState();
      scheduleAutoSave(true);
    });
  }
  const bindHwNum = (id, field, lo, hi) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => {
      const v = parseFloat(el.value);
      if (!Number.isNaN(v)) {
        state.hardware[field] = Math.max(lo, Math.min(hi, v));
        state.hardware.profile = "custom";
        if ($("set-hw-profile")) $("set-hw-profile").value = "custom";
        const fly = $("aspect-flyout");
        if (fly && !fly.classList.contains("hidden")) renderAspectFlyout();
        scheduleAutoSave(false);
      }
    });
    el.addEventListener("change", () => scheduleAutoSave(true));
  };
  bindHwNum("set-hw-vram", "vram_gib", 4, 256);
  bindHwNum("set-hw-guard-mp", "vram_guard_max_mp", 0.1, 2.0);
  bindHwNum("set-hw-guard-dur", "vram_guard_max_duration", 1, 150);
  if ($("set-hw-allow-vae-prev")) {
    $("set-hw-allow-vae-prev").addEventListener("change", (e) => {
      state.hardware.allow_vae_preview = !!e.target.checked;
      scheduleAutoSave(true);
    });
  }
  bindSel("pipe-unet-dtype", (v) => { state.unetWeightDtype = v; });
  bindSel("pipe-compute-dtype", (v) => { state.computeDtype = v; });
  bindSel("pipe-h3-snap", (v) => { state.h3SnapMode = v; updateDurationReadout(); renderChat(); });
  bindSel("pipe-clip-device", (v) => { state.clipDevice = v; });
  bindChk("pipe-fp16-accum", (v) => { state.enableFp16Accumulation = v; });

  // CF Loras Drawer
  $("lora-quant-mode").addEventListener("change", (e) => {
    state.loraQuantizedLayers = e.target.value;
    scheduleAutoSave(true);
  });
  $("btn-add-lora").addEventListener("click", (e) => {
    openLoraPicker(e.currentTarget, "", (chosen) => {
      state.loras.push({ on: true, lora: chosen, strength: 1.0 });
      renderLoraRows();
      scheduleAutoSave(true);
    });
  });

  // Settings modal (auto-saves on every change too)
  const closeModal = () => $("settings-modal").classList.add("hidden");
  $("btn-open-settings").addEventListener("click", () => $("settings-modal").classList.remove("hidden"));
  $("btn-close-settings").addEventListener("click", closeModal);
  $("btn-save-settings").addEventListener("click", async () => {
    await flushAutoSave();
    closeModal();
  });
  for (const id of [
    "set-ref-image-size", "set-ref-video-size", "set-ref-qwen-size",
    "set-encode-cache", "set-lp-enabled", "set-lp-tae",
    "set-pip-auto-open",
  ]) {
    $(id)?.addEventListener("change", () => {
      if (id === "set-pip-auto-open") {
        state.pipAutoOpen = !!$("set-pip-auto-open")?.checked;
        pip.setAutoOpen(state.pipAutoOpen);
      }
      scheduleAutoSave(true);
    });
  }

  // Queue pane (pushes workspace content rather than hovering) & Global Stop
  $("btn-queue-drawer").addEventListener("click", () => {
    const isNowHidden = $("queue-drawer").classList.toggle("hidden");
    $("app").classList.toggle("queue-open", !isNowHidden);
    renderQueueDrawer();
  });
  $("btn-close-queue").addEventListener("click", () => {
    $("queue-drawer").classList.add("hidden");
    $("app").classList.remove("queue-open");
  });
  $("btn-global-stop").addEventListener("click", () => cancelActiveGeneration());

  // Vault Lock / Unlock controls
  $("btn-vault-lock").addEventListener("click", async () => {
    if (!vaultUnlocked) {
      $("vault-lock-overlay").classList.remove("hidden");
      return;
    }
    try {
      const res = await api("/api/vault/lock", { method: "POST" });
      if (res.stream_token) streamToken = res.stream_token;
      setVaultUI(false, "");
    } catch (err) {
      console.error("Vault lock failed:", err);
    }
  });
  $("btn-vault-unlock").addEventListener("click", async () => {
    const btn = $("btn-vault-unlock");
    btn.disabled = true;
    try {
      const res = await api("/api/vault/unlock", { method: "POST" });
      if (res.stream_token) streamToken = res.stream_token;
      setVaultUI(true, "");
      await loadInitialData();
    } catch (err) {
      setVaultUI(false, err.message || "Failed to unlock via Linux Keyring.");
    } finally {
      btn.disabled = false;
    }
  });

  // Composer controls
  $("preset-select").addEventListener("change", (e) => {
    state.promptPreset = e.target.value;
    syncConversationMeta({ preset: state.promptPreset });
    scheduleAutoSave(true);
  });
  $("btn-attach").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", async (e) => {
    if (e.target.files?.length) await uploadFiles(e.target.files);
    e.target.value = "";
  });

  const dropZone = $("drop-zone");
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) await uploadFiles(e.dataTransfer.files);
  });

  $("composer-input").addEventListener("input", autoResizeComposer);
  $("composer-input").addEventListener("paste", async (e) => {
    const files = Array.from(e.clipboardData?.files || []);
    if (files.length) {
      e.preventDefault();
      await uploadFiles(files);
    }
  });
  $("composer-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage({ autoGenerate: false });
    }
  });

  $("btn-aspect").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleFlyout("aspect");
  });
  document.addEventListener("click", (e) => {
    const target = e.target;
    if (target.closest?.(".cflr-picker") || target.closest?.("#fs-modal")) return;
    for (const cfg of Object.values(FLYOUT_MAP)) {
      const panel = $(cfg.panel);
      const btn = $(cfg.btn);
      if (panel && !panel.classList.contains("hidden")) {
        if (panel.contains(target) || btn === target || btn?.contains(target)) return;
      }
    }
    closeAllFlyouts();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const picker = document.querySelector(".cflr-picker");
    if (picker) { picker.remove(); return; }
    if ($("fs-modal") && !$("fs-modal").classList.contains("hidden")) {
      $("fs-modal").classList.add("hidden");
      return;
    }
    if ($("settings-modal") && !$("settings-modal").classList.contains("hidden")) {
      $("settings-modal").classList.add("hidden");
      return;
    }
    closeAllFlyouts();
  });

  if ($("composer-mp")) {
    $("composer-mp").addEventListener("input", () => {
      const v = parseFloat($("composer-mp").value);
      if (!Number.isNaN(v)) setMpSynced(v, false);
    });
    $("composer-mp").addEventListener("change", () => setMpSynced($("composer-mp").value, true));
  }
  if ($("composer-steps")) {
    $("composer-steps").addEventListener("input", () => {
      const v = parseFloat($("composer-steps").value);
      if (!Number.isNaN(v)) setStepsSynced(v, false);
    });
    $("composer-steps").addEventListener("change", () => setStepsSynced($("composer-steps").value, true));
  }

  $("composer-duration").addEventListener("input", () => {
    const parsed = parseFloat($("composer-duration").value);
    if (!Number.isNaN(parsed) && parsed > 0) {
      state.duration = Math.max(0.5, Math.min(150, parsed));
      updateDurationReadout();
      const fly = $("aspect-flyout");
      if (fly && !fly.classList.contains("hidden")) renderAspectFlyout();
      scheduleAutoSave(false);
    }
  });
  $("composer-duration").addEventListener("change", () => {
    const parsed = parseFloat($("composer-duration").value);
    if (Number.isNaN(parsed) || parsed <= 0) {
      $("composer-duration").value = state.duration;
      return;
    }
    state.duration = Math.max(0.5, Math.min(150, parsed));
    $("composer-duration").value = state.duration;
    updateDurationReadout();
    scheduleAutoSave(true);
    flashSettingsApplied();
  });

  // Mousewheel steppers on Resolution (MP), Steps, Duration (s), and Seed pills
  attachWheelStepper($("mp-pill-wrap"), $("composer-mp"), {
    step: 0.1,
    shiftStep: 0.2,
    min: 0.1,
    max: 2.0,
    decimals: 1,
    onChange: (next) => setMpSynced(next, false),
  });
  attachWheelStepper($("steps-pill-wrap"), $("composer-steps"), {
    step: 1,
    shiftStep: 5,
    min: 1,
    max: 50,
    decimals: 0,
    onChange: (next) => setStepsSynced(next, false),
  });
  attachWheelStepper($("duration-pill-wrap"), $("composer-duration"), {
    step: 0.5,
    shiftStep: 2.0,
    min: 0.5,
    max: 150,
    decimals: 1,
    onChange: (next) => {
      state.duration = next;
      if ($("composer-duration")) $("composer-duration").value = next;
      updateDurationReadout();
      const fly = $("aspect-flyout");
      if (fly && !fly.classList.contains("hidden")) renderAspectFlyout();
      scheduleAutoSave(false);
    },
  });
  attachWheelStepper($("seed-pill-wrap"), $("composer-seed"), {
    step: 1,
    shiftStep: 10,
    min: -1,
    max: 1125899906842623,
    decimals: 0,
    onChange: (next) => {
      if ($("composer-seed")) $("composer-seed").value = String(next);
      if ($("pipe-seed")) $("pipe-seed").value = String(next);
      setSeedValue(next, false);
    },
  });
  $("btn-send").addEventListener("click", () => {
    if (state.chatStreaming) {
      cancelActiveGeneration();
    } else {
      sendChatMessage({ autoGenerate: false });
    }
  });
  $("btn-direct-create").addEventListener("click", () => sendChatMessage({ autoGenerate: true }));

  // ComfyUI Workflow Inspector
  $("btn-inspect-workflow").addEventListener("click", async () => {
    const pre = $("workflow-json-view");
    pre.classList.toggle("hidden");
    if (!pre.classList.contains("hidden")) {
      const body = buildWorkflowRequestBody({
        prompt: $("composer-input").value.trim() || "A cinematic test shot.",
      });
      const data = await api("/api/workflow/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      pre.textContent = JSON.stringify(data, null, 2);
    }
  });

  // Output & Berth buttons
  $("btn-refresh-outputs").addEventListener("click", () => renderOutputs());
  $("btn-berth-refresh").addEventListener("click", () => renderBerthTab());
  $("btn-berth-park").addEventListener("click", async () => {
    await api("/api/berth/park-comfy", { method: "POST" });
    await renderBerthTab();
  });
  $("btn-berth-stop-llm").addEventListener("click", async () => {
    await api("/api/berth/stop-llm", { method: "POST" });
    await renderBerthTab();
  });
}

async function loadInitialData() {
  try {
    state.bootstrap = await api("/api/bootstrap");
    try { localStorage.setItem("keystone_settings_cache", JSON.stringify(state.bootstrap.config || {})); } catch {}
  } catch (err) {
    try {
      const cached = JSON.parse(localStorage.getItem("keystone_settings_cache") || "null");
      if (cached && state.bootstrap === null) {
        state.bootstrap = { config: cached, attention_presets: {}, cache_presets: {}, prompt_presets: {} };
      }
    } catch {}
    if (!state.bootstrap) throw err;
  }
  populateSelectors();
  applyTheme(state.theme, false);
  updateSidebarLlmBadge();
  const v = state.bootstrap.vault || { unlocked: true };
  setVaultUI(!!v.unlocked, v.error || "");
  if (!v.unlocked) return;
  state.conversations = state.bootstrap.conversations || [];
  state.jobs = state.bootstrap.jobs || [];
  renderConversations();
  renderQueueDrawer();
  if (state.conversations.length) {
    await selectConversation(state.conversations[0].id);
  } else {
    renderChat();
  }
}

async function init() {
  applyTheme(state.theme, false);
  try {
    if (localStorage.getItem("keystone_sidebar_collapsed") === "1") {
      $("sidebar")?.classList.add("collapsed");
    }
  } catch {}
  wireUI();
  bindKeystoneStoresUI();
  await loadInitialData();
  connectWs();
}

init().catch((err) => console.error("keystone init failed:", err));


// ==================== keystone Model Stores, LLM Switcher & Folder Picker ====================
let _fsCurrentPath = "";
let _fsTargetKind = "comfy"; // "comfy" | "llm"
let _selectedBackend = "llamacpp";

function shortLlmName(p) {
  if (!p) return "none";
  const base = String(p).split("/").pop() || p;
  return base.replace(/\.(gguf|ninfer)$/i, "");
}

function updateSidebarLlmBadge() {
  if (!state.bootstrap?.config?.llm) return;
  const llm = state.bootstrap.config.llm;
  const be = llm.backend === "ninfer" ? "ninfer" : "llama.cpp";
  const mPath = llm.backend === "ninfer" ? llm.ninfer_model_path : llm.model_path;
  const shortText = `${be} · ${shortLlmName(mPath)}`;
  const sum = $("summary-llm");
  if (sum) {
    sum.textContent = shortText;
  }
}

function setLlmBackendTab(backend) {
  _selectedBackend = backend === "ninfer" ? "ninfer" : "llamacpp";
  $("btn-backend-llamacpp")?.classList.toggle("active", _selectedBackend === "llamacpp");
  $("btn-backend-ninfer")?.classList.toggle("active", _selectedBackend === "ninfer");
  $("llm-pane-llamacpp")?.classList.toggle("hidden", _selectedBackend !== "llamacpp");
  $("llm-pane-ninfer")?.classList.toggle("hidden", _selectedBackend !== "ninfer");
}

function renderDirList(elId, dirs, kind) {
  const host = $(elId);
  if (!host) return;
  if (!dirs || !dirs.length) {
    host.innerHTML = `<div class="muted" style="font-size:12px;">No folders configured. Click Browse &amp; Add Folder…</div>`;
    return;
  }
  host.innerHTML = "";
  dirs.forEach((dir) => {
    const row = document.createElement("div");
    row.className = "dir-row";
    row.innerHTML = `<span class="dir-row-path" title="${escapeHtml(dir)}">${escapeHtml(dir)}</span>`;
    const rm = document.createElement("button");
    rm.className = "mini-action";
    rm.textContent = "Remove";
    rm.addEventListener("click", async () => {
      const next = dirs.filter((d) => d !== dir);
      await saveModelStores(kind === "comfy" ? { comfy_model_dirs: next } : { llm_model_dirs: next });
    });
    row.appendChild(rm);
    host.appendChild(row);
  });
}

function fillSelectWithItems(selId, items, currentPath, allowNoneLabel = "") {
  const sel = $(selId);
  if (!sel) return;
  sel.innerHTML = "";
  if (allowNoneLabel) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = allowNoneLabel;
    sel.appendChild(opt);
  }
  (items || []).forEach((it) => {
    const opt = document.createElement("option");
    opt.value = it.path;
    const vis = it.has_vision ? " · vision" : "";
    opt.textContent = `${it.name} (${it.size_gib} GiB${vis})`;
    sel.appendChild(opt);
  });
  if (currentPath && ![...sel.options].some((o) => o.value === currentPath)) {
    const opt = document.createElement("option");
    opt.value = currentPath;
    opt.textContent = `${shortLlmName(currentPath)} (configured)`;
    sel.appendChild(opt);
  }
  sel.value = currentPath || (sel.options[0]?.value || "");
}

function renderModelStoresModal() {
  const cfg = state.bootstrap?.config;
  if (!cfg) return;
  const stores = cfg.model_stores || { comfy_model_dirs: [], llm_model_dirs: [] };
  const disc = cfg.discovered_models || {};
  const llm = cfg.llm || {};

  renderDirList("comfy-dirs-list", stores.comfy_model_dirs || [], "comfy");
  renderDirList("llm-dirs-list", stores.llm_model_dirs || [], "llm");

  const sum = $("comfy-store-summary");
  if (sum) {
    sum.textContent = `Detected: ${(disc.all_unets || []).length} UNETs · ${(disc.text_encoders || []).length} CLIPs · ${(disc.vaes || []).length} VAEs · ${(disc.loras || []).length} LoRAs · ${(disc.tae_decoders || []).length} TAEHV`;
  }

  const be = disc.backends || {};
  const lcOk = Boolean(be.llamacpp?.available);
  const nfOk = Boolean(be.ninfer?.available);
  if ($("dot-bin-llamacpp")) $("dot-bin-llamacpp").className = `dot ${lcOk ? "dot-green" : "dot-amber"}`;
  if ($("dot-bin-ninfer")) $("dot-bin-ninfer").className = `dot ${nfOk ? "dot-green" : "dot-amber"}`;
  if ($("llm-bin-status")) {
    $("llm-bin-status").textContent = `llama-server: ${be.llamacpp?.binary || "not found"} | ninfer-serve: ${be.ninfer?.binary || "not found on PATH"}`;
  }

  setLlmBackendTab(llm.backend || "llamacpp");
  fillSelectWithItems("sel-gguf-model", disc.llm_gguf_items || [], llm.model_path || "");
  fillSelectWithItems("sel-mmproj-model", disc.mmproj_items || [], llm.mmproj_path || "", "None (text-only)");
  fillSelectWithItems("sel-ninfer-model", disc.ninfer_items || [], llm.ninfer_model_path || "");

  if ($("llm-ctx-lc")) $("llm-ctx-lc").value = llm.context_length ?? 65536;
  if ($("llm-kv-lc")) $("llm-kv-lc").value = llm.kv_cache_type || "q8_0";
  if ($("llm-think-lc")) $("llm-think-lc").value = llm.reasoning_strength || "high";
  if ($("llm-cpu-embed-lc")) $("llm-cpu-embed-lc").checked = Boolean(llm.cpu_embed);
  if ($("llm-cpu-mmproj-lc")) $("llm-cpu-mmproj-lc").checked = Boolean(llm.cpu_mmproj);

  if ($("llm-ctx-nf")) $("llm-ctx-nf").value = llm.ninfer_context_length ?? 32768;
  if ($("llm-kv-nf")) $("llm-kv-nf").value = llm.ninfer_kv_dtype || "auto";
  if ($("llm-think-nf")) $("llm-think-nf").value = llm.reasoning_strength || "high";
  if ($("llm-vres-nf")) $("llm-vres-nf").value = llm.ninfer_vision_residency || "overlay";
  if ($("llm-vmax-nf")) $("llm-vmax-nf").value = llm.ninfer_vision_max_merged ?? 768;
  if ($("llm-vision-nf")) $("llm-vision-nf").checked = Boolean(llm.ninfer_vision ?? true);

  updateSidebarLlmBadge();
}

async function saveModelStores(patch) {
  const statusEl = $("llm-apply-status");
  if (statusEl) statusEl.textContent = "Rescanning model folders & syncing ComfyUI…";
  const res = await api("/api/model-stores", { method: "POST", body: JSON.stringify(patch) });
  state.bootstrap.config = res.config;
  state.bootstrap.config.discovered_models = res.discovered_models;
  populateModelDropdowns(res.discovered_models, res.config.comfy);
  syncControlsFromState();
  renderModelStoresModal();
  if (statusEl) {
    const hot = res.comfy_reload?.ok ? "ComfyUI hot-reloaded" : "Saved for next ComfyUI start";
    statusEl.textContent = `Model stores updated (${hot}).`;
  }
}

async function openFolderPicker(kind, initialPath = "") {
  _fsTargetKind = kind;
  $("fs-modal-title").textContent = kind === "comfy" ? "Select ComfyUI Model Store Folder" : "Select LLM (GGUF / ninfer) Folder";
  $("fs-modal").classList.remove("hidden");
  await browseFs(initialPath || "");
}

async function browseFs(pathStr) {
  const q = pathStr ? `?path=${encodeURIComponent(pathStr)}` : "";
  const data = await api(`/api/fs/browse${q}`);
  _fsCurrentPath = data.current || "";
  $("fs-path-input").value = _fsCurrentPath;
  $("fs-current-label").textContent = _fsCurrentPath;
  $("fs-up-btn").disabled = !data.parent;
  $("fs-up-btn").dataset.parent = data.parent || "";

  const scHost = $("fs-shortcuts");
  scHost.innerHTML = "";
  (data.shortcuts || []).forEach((sc) => {
    const b = document.createElement("button");
    b.className = "mini-action";
    b.textContent = sc.label;
    b.addEventListener("click", () => browseFs(sc.path));
    scHost.appendChild(b);
  });

  const list = $("fs-entries");
  list.innerHTML = "";
  if (!data.entries || !data.entries.length) {
    list.innerHTML = `<div class="muted" style="padding:14px;font-size:12px;">No subdirectories here — click "Use This Folder" to select ${escapeHtml(_fsCurrentPath)}.</div>`;
    return;
  }
  data.entries.forEach((ent) => {
    const row = document.createElement("div");
    row.className = "fs-entry";
    const badges = [];
    if (ent.comfy_hint) badges.push(`<span class="fs-badge">ComfyUI</span>`);
    if (ent.gguf_count > 0) badges.push(`<span class="fs-badge gguf">${ent.gguf_count} GGUF</span>`);
    if (ent.ninfer_count > 0) badges.push(`<span class="fs-badge ninfer">${ent.ninfer_count} ninfer</span>`);
    row.innerHTML = `<span class="fs-entry-name">📁 ${escapeHtml(ent.name)}</span><div class="fs-badges">${badges.join("")}</div>`;
    row.addEventListener("click", () => browseFs(ent.path));
    list.appendChild(row);
  });
}

function bindKeystoneStoresUI() {
  $("btn-backend-llamacpp")?.addEventListener("click", () => setLlmBackendTab("llamacpp"));
  $("btn-backend-ninfer")?.addEventListener("click", () => setLlmBackendTab("ninfer"));

  $("btn-add-comfy-dir")?.addEventListener("click", () => {
    const cur = state.bootstrap?.config?.model_stores?.comfy_model_dirs?.[0] || "/mnt";
    openFolderPicker("comfy", cur);
  });
  $("btn-add-llm-dir")?.addEventListener("click", () => {
    const cur = state.bootstrap?.config?.model_stores?.llm_model_dirs?.[0] || "/mnt";
    openFolderPicker("llm", cur);
  });
  $("btn-rescan-stores")?.addEventListener("click", async () => {
    const stores = state.bootstrap?.config?.model_stores || {};
    await saveModelStores({
      comfy_model_dirs: stores.comfy_model_dirs || [],
      llm_model_dirs: stores.llm_model_dirs || [],
    });
  });

  $("btn-apply-llm")?.addEventListener("click", async () => {
    const btn = $("btn-apply-llm");
    const statusEl = $("llm-apply-status");
    btn.disabled = true;
    if (statusEl) statusEl.textContent = "Applying LLM backend & syncing Berth…";
    try {
      const payload =
        _selectedBackend === "ninfer"
          ? {
              backend: "ninfer",
              ninfer_model_path: $("sel-ninfer-model").value,
              ninfer_context_length: parseInt($("llm-ctx-nf").value || "32768", 10),
              ninfer_kv_dtype: $("llm-kv-nf").value,
              reasoning_strength: $("llm-think-nf").value,
              ninfer_vision: $("llm-vision-nf").checked,
              ninfer_vision_residency: $("llm-vres-nf").value,
              ninfer_vision_max_merged: parseInt($("llm-vmax-nf").value || "768", 10),
            }
          : {
              backend: "llamacpp",
              model_path: $("sel-gguf-model").value,
              mmproj_path: $("sel-mmproj-model").value,
              context_length: parseInt($("llm-ctx-lc").value || "65536", 10),
              kv_cache_type: $("llm-kv-lc").value,
              reasoning_strength: $("llm-think-lc").value,
              cpu_embed: $("llm-cpu-embed-lc").checked,
              cpu_mmproj: $("llm-cpu-mmproj-lc").checked,
            };
      const res = await api("/api/llm/apply", { method: "POST", body: JSON.stringify(payload) });
      state.bootstrap.config = res.config;
      state.bootstrap.config.discovered_models = res.discovered_models;
      renderModelStoresModal();
      if (statusEl) {
        const label = `${_selectedBackend} · ${shortLlmName(_selectedBackend === "ninfer" ? payload.ninfer_model_path : payload.model_path)}`;
        statusEl.textContent = res.ok
          ? (res.model_ready === false
              ? `Active (loading in background — chat starts when ready): ${label}`
              : `Active: ${label}`)
          : `Berth config warning: ${res.reload?.validation || "check config"}`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  const closeFs = () => $("fs-modal").classList.add("hidden");
  $("btn-close-fs")?.addEventListener("click", closeFs);
  $("btn-cancel-fs")?.addEventListener("click", closeFs);
  $("fs-up-btn")?.addEventListener("click", () => {
    const p = $("fs-up-btn").dataset.parent;
    if (p) browseFs(p);
  });
  $("fs-go-btn")?.addEventListener("click", () => browseFs($("fs-path-input").value.trim()));
  $("fs-path-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") browseFs($("fs-path-input").value.trim());
  });
  $("fs-select-btn")?.addEventListener("click", async () => {
    const chosen = ($("fs-path-input").value || _fsCurrentPath || "").trim();
    if (!chosen) return;
    const stores = state.bootstrap?.config?.model_stores || { comfy_model_dirs: [], llm_model_dirs: [] };
    if (_fsTargetKind === "comfy") {
      const next = [...new Set([...(stores.comfy_model_dirs || []), chosen])];
      await saveModelStores({ comfy_model_dirs: next });
    } else {
      const next = [...new Set([...(stores.llm_model_dirs || []), chosen])];
      await saveModelStores({ llm_model_dirs: next });
    }
    closeFs();
  });
}
