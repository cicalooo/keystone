import { PipPreviewController, b64ToBlobUrl } from "/static/pip_preview.js";
import {
  FALLBACK_SAMPLERS,
  FALLBACK_SCHEDULERS,
  KREA2_LOCKED,
  applyGenerationPresetToState,
  getSamplerShortLabel,
  getSchedulerShortLabel,
  normalizeSamplerName,
  normalizeSchedulerName,
} from "./sampling_utils.js";
import { estimatePreflightVram } from "./vram_preflight.js";
import { applyRemixToState, extractRemixPayload } from "./remix.js";
import { composerSubjectChips, subjectsForRender } from "./cluster.js";
import { createClusterUI } from "./cluster_ui.js";
import { enhanceModelSelect, fillModelSelect, modelSlotGroups, schemaFieldGroups } from "./model_combo.js";
import { compileLayoutPrompt, createBBoxEditor, remapBoxes, snapCanvas } from "./bbox_editor.js";
import { SEQUENCE_MAX, groupSequenceTurns, parseSequenceCount } from "./sequence.js";
import { toast } from "./toast.js";
import { SVG_ADD_TO_TIMELINE, createTimelineEditor } from "./timeline/editor.js";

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

const VIDEO_MODES = new Set(["T2VA", "I2VA", "L2VA", "REF2VA"]);
// Retired modes that may still be stored on older conversations/messages.
const LEGACY_VIDEO_MODES = { V2V_GUIDE: "REF2VA", FL2VA: "I2VA" };
const H3_IMG_MODES = new Set(["H3_IMG_T2I", "H3_IMG_I2I", "H3_IMG_REF"]);
const KREA2_MODES = new Set(["KREA2_T2I", "KREA2_EDIT"]);
const MOSS_MODES = new Set(["MOSS_T2I"]);

const ALL_ASPECT_RATIOS = ASPECT_RATIO_GROUPS.flatMap((g) => g.ratios);

function clampMegapixels(v, maxCap = null) {
  const isMoss = maxCap === 4.0 && typeof state !== "undefined" && state.activeModality === "image" && getActiveImageAdapter() === "moss_image";
  const cap = maxCap != null
    ? Number(maxCap)
    : ((typeof state !== "undefined" && state.activeModality === "image" && getActiveImageAdapter() === "minimax_h3_image") ? 16.0 : 2.0);
  const floor = isMoss ? 0.25 : cap > 2.0 ? 0.5 : 0.1;
  const n = Number(v);
  if (!Number.isFinite(n)) return isMoss ? 1.0 : cap > 2.0 ? 4.0 : 0.4;
  return Math.round(Math.max(floor, Math.min(cap, n)) * 10) / 10;
}

function getActiveMegapixels() {
  if (state.activeModality !== "image") return Number(state.megapixels || 0.4);
  const adapter = getActiveImageAdapter();
  if (adapter === "moss_image") return Number(state.moss_image?.megapixels || 1.0);
  return adapter === "minimax_h3_image"
    ? Number(state.h3_image?.megapixels || 4.0)
    : Number(state.krea2?.megapixels || 1.0);
}

function getActiveGridMultiple() {
  if (state.activeModality !== "image") return 32;
  return getActiveImageAdapter() === "minimax_h3_image" ? 32 : 16;
}

function clampSteps(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return 6;
  return Math.max(1, Math.min(50, n));
}

function parseAspectRatio(ar) {
  const parts = String(ar || "9:16").split(":").map(Number);
  if (parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1]) && parts[0] > 0 && parts[1] > 0) {
    return [parts[0], parts[1]];
  }
  return [9, 16];
}

function isValidAspectRatioStr(ar) {
  const s = String(ar || "").trim();
  const parts = s.split(":");
  if (parts.length !== 2) return false;
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return false;
  const ratio = w / h;
  return ratio >= 0.2 && ratio <= 5.0;
}

function computeSyncedAspectRatio(width, height) {
  const w0 = Math.max(1, Math.round(Number(width) || 0));
  const h0 = Math.max(1, Math.round(Number(height) || 0));
  if (!w0 || !h0) return state.aspectRatio || "16:9";
  const actual = w0 / h0;
  // Snap cleanly to an official preset when within 1.5%
  let bestPreset = null;
  let bestErr = Infinity;
  for (const cand of ALL_ASPECT_RATIOS) {
    const [cw, ch] = parseAspectRatio(cand);
    const err = Math.abs(Math.log((cw / ch) / actual));
    if (err < bestErr) {
      bestErr = err;
      bestPreset = cand;
    }
  }
  if (bestPreset && bestErr <= 0.015) return bestPreset;
  // Reduce exact fraction via GCD; if still large denominators, find best small integer ratio (<=24)
  const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
  const g = gcd(w0, h0);
  const rw = Math.round(w0 / g);
  const rh = Math.round(h0 / g);
  if (rw <= 32 && rh <= 32) {
    return `${rw}:${rh}`;
  }
  let bestPair = [rw, rh];
  let bestFracErr = Infinity;
  for (let d = 2; d <= 24; d++) {
    const n = Math.max(1, Math.round(actual * d));
    const err = Math.abs((n / d) - actual);
    if (err < bestFracErr) {
      bestFracErr = err;
      const g2 = gcd(n, d);
      bestPair = [Math.round(n / g2), Math.round(d / g2)];
    }
  }
  return `${bestPair[0]}:${bestPair[1]}`;
}

function solveH3Dimensions(ar, megapixels = state.megapixels || 0.4, multiple = 32) {
  const [rw, rh] = parseAspectRatio(ar);
  const total = Math.max(0.1, Number(megapixels) || 0.4) * 1_000_000;
  const scale = Math.sqrt(total / (rw * rh));
  const snap = (px) => Math.max(multiple, Math.round(px / multiple) * multiple);
  return { width: snap(rw * scale), height: snap(rh * scale) };
}

const SVG_PLUS = `<svg class="ui-ico" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M5 12h14"/></svg>`;
const SVG_SYNC_AR = `<svg class="ui-ico" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M8 9h3v3M16 15h-3v-3M11 9l-3 3M13 15l3-3"/></svg>`;

// The longest clip H3 is trained on (pipeline/config.py H3_MAX_DURATION_S); Sequence chains longer videos.
const H3_MAX_SECONDS = 15;

function snapH3Duration(seconds, snapMode = state.h3SnapMode || "nearest", fps = 24) {
  const sec = Math.max(0.21, Math.min(H3_MAX_SECONDS, Number(seconds) || 8));
  const raw = Math.max(5, Math.round(sec * fps));
  const down = raw >= 5 ? raw - ((raw - 5) % 17) : 5;
  const up = raw >= 5 && raw % 17 === 5 ? raw : raw + (17 - ((raw - 5) % 17));
  const mode = String(snapMode || "nearest").toLowerCase();
  let snapped;
  if (mode === "down") snapped = down;
  else if (mode === "up") snapped = up;
  else snapped = (raw - down) <= (up - raw) ? down : up;
  snapped = Math.max(5, snapped);
  return { frames: snapped, seconds: Math.round((snapped / fps) * 100) / 100 };
}

const state = {
  bootstrap: null,
  conversations: [],
  activeConvId: null,
  messages: [],
  jobs: [],
  attachments: [], // Active persistent Reference Media Tray for current conversation
  subjectIds: [], // Reference Cluster subjects picked for this conversation (video / REF2VA)
  subjectLabels: [], // labels a remixed prompt was written against ({id, labels}); sent with renders

  // Modality & Model Stacks
  activeModality: "video", // video | image
  activeVideoStackId: "minimax_h3_default",
  activeImageStackId: "krea2_turbo_studio",
  stacks: [],
  stackFilter: "all",
  stackSearch: "",
  stackSchemaCache: new Map(),
  downloads: [],
  hfRecipes: [],
  hfSearchResults: [],
  hfSelectedRepo: null,
  hfCategory: "all",
  hfRecipeCategory: "all",
  hfRepoFilter: "",
  hubSubtab: "installed",
  syncedAspectRef: null,
  customTheme: (() => {
    try {
      const parsed = JSON.parse(localStorage.getItem("keystone_custom_theme") || "{}");
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch { return {}; }
  })(),
  settingsTab: "general",
  editingStackId: null,
  pendingMissingLoraAction: null,
  krea2: {
    auto_download_edit_loras: "ask",
    preferred_lora_rank: "full",
    native_preview_enabled: true,
    native_preview_method: "auto",
    native_preview_size: 512,
    megapixels: 1.0,
    aspect_ratio: "2:3",
    steps: 8,
    batch_size: 1,
    sampler_name: "euler",
    scheduler: "simple",
    edit_profile: "identity_v2_restage",
    ref_boost: 2.0,
    ref_boost_first: 1.0,
    profile_boosts: {
      identity_v2_restage: 2.0,
      identity_v2_facelock: 1.5,
      general_v2: 4.0,
      identity_v1_2: 4.0,
      hybrid_v2: 2.5,
    },
    ref_position: "auto (recipe)",
    ref_position_first: "auto (recipe)",
    color_match: 0,
    edit_sequence: false,
    fit_mode: "fit",
    grounding_px: 768,
    prompt_preset: "krea2_auto",
    bypass_edit: false,
    loras: [],
  },
  h3_image: {
    mode: "H3_IMG_T2I",
    megapixels: 4.0,
    aspect_ratio: "2:3",
    steps: 6,
    batch_size: 1,
    sampler_name: "euler",
    scheduler: "simple",
    denoise: 0.75,
    anchor_ref_latents: true,
    match_source_size: false,
    prompt_preset: "h3_img_auto",
    loras: [],
  },
  moss_image: {
    mode: "MOSS_T2I",
    megapixels: 1.0,
    aspect_ratio: "2:3",
    steps: 8,
    batch_size: 1,
    sampler_name: "lcm",
    scheduler: "simple",
    prompt_preset: "moss_auto",
    loras: [],
    bbox: null, // applied layout draft {width,height,boxes} or null (plain T2I prose)
  },
  comfy: {
    ram_profile: "auto",
    cache_mode: "auto",
    cache_ram_active_gb: 0,
    cache_ram_inactive_gb: 0,
    cache_lru_size: 2,
    disable_pinned_memory: "auto",
    vram_headroom_gb: 1.0,
    prefetch_weights: true,
    prefetch_max_gib: 16,
  },

  // Auto-saved pipeline settings (single source of truth synced with config.json)
  mode: "T2VA",
  promptPreset: "auto_official",
  aspectRatio: "2:3",
  videoAspectRatio: "2:3",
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
  attentionPreset: "h3_auto",
  attention: {
    auto_vram_guard: true,
    keep_percent: 10.0,
    keep_percent_end: -1.0,
    tau: 1.5,
    tau_end: -1.0,
    qkv_mode: "auto",
    dense_steps: "",
    dense_last_steps: 0,
    min_tokens: 12288,
    protect_audio: true,
    protect_prefix: false,
    dense_backend: "comfy_kitchen_int8",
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
  samplerName: "res_multistep",
  scheduler: "flow_turbo",
  megapixels: 0.4,
  upscale: false, // H3 video two-pass Upscale (base MP pass -> latent upscale -> short refine)
  upscaleMp: 1.0,
  loraQuantizedLayers: "auto",
  stackLoras: {}, // stack id -> LoRA rows { on, lora, strength }; mirrors stack.defaults.loras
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
  sequenceMode: false,
  sequenceRun: null,
  chatAbortController: null,
  pendingChatRender: false,
  wsConnectedOnce: false,
  batchByMsg: new Map(),
  inlineCardUrls: new Map(),
  inlineCardWidths: new Map(),
  lightbox: { items: [], index: 0 },
  ws: null,
  saveTimer: null,
};

const $ = (id) => document.getElementById(id);

let streamToken = document.querySelector('meta[name="keystone-stream-token"]')?.getAttribute("content") || "";
if (streamToken === "__KEYSTONE_STREAM_TOKEN__") streamToken = "";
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
    state.subjectIds = [];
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
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

const timeline = createTimelineEditor({ root: $("panel-timeline"), api, toast });

// ---------- Reference Cluster (composer side) ----------
const clusterUI = createClusterUI({
  state,
  api,
  escapeHtml,
  $,
  switchTab: (name) => switchTab(name),
  toast: (msg) => toast(msg),
  togglePicked: (sid, on) => setSubjectPicked(sid, on),
  onSubjectsChanged: () => renderSubjectStrip(),
});

let composerMentions = null; // @handle autocomplete on the composer ({hide, update})

function setSubjectIds(ids, { persist = true } = {}) {
  const next = [...new Set((ids || []).map(String))];
  const changed = next.join(",") !== state.subjectIds.join(",");
  state.subjectIds = next;
  state.subjectLabels = (state.subjectLabels || []).filter((x) => next.includes(String(x.id)));
  renderSubjectStrip();
  if (changed && persist && state.activeConvId) {
    syncConversationMeta({ ref_subject_ids: state.subjectIds });
  }
}

function setSubjectPicked(sid, on) {
  const ids = state.subjectIds.filter((x) => x !== sid);
  if (on) ids.push(sid);
  setSubjectIds(ids);
  clusterUI.renderPanel();
}

function renderSubjectStrip() {
  const strip = $("subject-strip");
  const isVideo = state.activeModality !== "image";
  const subjects = state.cluster?.subjects || [];
  const chips = isVideo ? composerSubjectChips(state.subjectIds, $("composer-input")?.value || "", subjects) : [];
  $("btn-subjects")?.classList.toggle("hidden", !isVideo);
  const badge = $("subjects-count");
  if (badge) {
    const n = chips.length;
    badge.textContent = String(n);
    badge.classList.toggle("hidden", !n);
  }
  if (!strip) return;
  strip.innerHTML = "";
  strip.classList.toggle("hidden", !chips.length);
  if (!chips.length) return;
  const lbl = document.createElement("span");
  lbl.className = "subject-strip-label";
  lbl.textContent = "Subjects (REF2VA):";
  strip.appendChild(lbl);
  for (const c of chips) {
    const s = c.subject;
    const el = document.createElement("span");
    el.className = `subject-chip${c.picked ? "" : " is-mentioned"}`;
    el.title = c.picked
      ? `${s.name}: attached to every turn of this conversation until removed`
      : `${s.name}: attached because the message mentions @${s.handle}`;
    el.innerHTML = `${s.cover_url ? `<img src="${escapeHtml(s.cover_url)}" alt="" />` : `<span class="subject-chip-dot">${s.counts?.audio ? "♪" : "·"}</span>`}
      <span>${escapeHtml(s.name)}</span><span class="subject-handle">@${escapeHtml(s.handle)}</span>
      ${c.picked ? `<button type="button" title="Remove from this conversation">✕</button>` : ""}`;
    el.querySelector("button")?.addEventListener("click", () => setSubjectPicked(s.id, false));
    strip.appendChild(el);
  }
}

/** Subject chips for a chat message (user turn: what was attached). Subjects render from their
 *  RefMods, so no reference labels are shown. "pulled" marks older replies whose subjects the LLM added. */
function messageSubjectsHtml(meta, { reply = false } = {}) {
  const subjects = Array.isArray(meta?.subjects) ? meta.subjects : [];
  if (!subjects.length) return "";
  const pulled = new Set(meta?.subjects_pulled || []);
  const byId = new Map((state.cluster?.subjects || []).map((x) => [x.id, x]));
  const chips = subjects.map((s) => {
    const live = byId.get(s.id);
    const how = pulled.has(s.handle) ? " · pulled by the LLM" : "";
    return `<span class="subject-chip" title="${escapeHtml(`${s.name} (@${s.handle}) · renders from its RefMod${how}`)}">
      ${live?.cover_url ? `<img src="${escapeHtml(live.cover_url)}" alt="" />` : `<span class="subject-chip-dot">·</span>`}
      <span>@${escapeHtml(s.handle)}</span>${reply ? ` <span class="att-tag">RefMod</span>` : ""}${pulled.has(s.handle) ? ` <span class="muted">pulled</span>` : ""}</span>`;
  }).join("");
  return `<div class="msg-subjects">${chips}</div>`;
}

const isNarrowViewport = () => window.innerWidth <= 900; // matches the 900px drawer breakpoint in styles.css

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
  const mp = getActiveMegapixels();
  const dims = solveH3Dimensions(state.aspectRatio, mp, getActiveGridMultiple());
  if (state.syncedAspectRef) {
    btn.textContent = "Synced ▾";
    btn.classList.add("is-synced");
    btn.title = `Synced to ${state.syncedAspectRef.filename || "reference"} (${state.aspectRatio} · ${dims.width}×${dims.height} @ ${mp.toFixed(1)}MP)`;
  } else {
    btn.textContent = `${state.aspectRatio} ▾`;
    btn.classList.remove("is-synced");
    btn.title = `Aspect ratio: ${state.aspectRatio} (${dims.width}×${dims.height} @ ${mp.toFixed(1)}MP)`;
  }
}

function clearSyncedAspect({ reRender = false } = {}) {
  if (!state.syncedAspectRef) return;
  state.syncedAspectRef = null;
  updateAspectButtonLabel();
  if (reRender) {
    renderAttachments();
    if (!state.chatStreaming) renderChat();
  }
}

function syncAspectToAttachment(att, mediaEl = null) {
  if (!att || att.kind === "audio") return;
  const w = Number(att.width) || Number(mediaEl?.naturalWidth) || Number(mediaEl?.videoWidth) || 0;
  const h = Number(att.height) || Number(mediaEl?.naturalHeight) || Number(mediaEl?.videoHeight) || 0;
  if (!w || !h) {
    toast("Wait for reference dimensions to finish loading, then click Sync.");
    return;
  }
  const ratio = computeSyncedAspectRatio(w, h);
  state.aspectRatio = ratio;
  if (state.activeModality === "image") {
    const adapter = getActiveImageAdapter();
    if (adapter === "minimax_h3_image") state.h3_image.aspect_ratio = ratio;
    else if (adapter === "moss_image") { state.moss_image.aspect_ratio = ratio; rescaleAppliedMossBbox(); }
    else state.krea2.aspect_ratio = ratio;
  }
  state.syncedAspectRef = {
    attId: att.id,
    filename: att.filename || "reference",
    width: w,
    height: h,
    ratio,
  };
  updateAspectButtonLabel();
  const flyout = $("aspect-flyout");
  if (flyout && !flyout.classList.contains("hidden")) renderAspectFlyout();
  renderAttachments();
  if (!state.chatStreaming) renderChat();
  scheduleAutoSave(true);
  flashSettingsApplied();
}

function getEffectiveVramGib() {
  if (state.hardware?.profile === "auto" && state.liveGpuVramGb && state.liveGpuVramGb > 0) {
    return Number(state.liveGpuVramGb);
  }
  return Number(state.hardware?.vram_gib || 24);
}

function estimateVramTier(mp = state.megapixels, dur = state.duration, vramGib = getEffectiveVramGib()) {
  const isImage = state.activeModality === "image";
  const adapter = getActiveAdapterKey();
  const activeStack = getCurrentActiveStack();
  const activeLoraCount = getActiveLoras().filter((r) => r && r.on && r.lora && Number(r.strength) !== 0).length;
  return estimatePreflightVram({
    modality: isImage ? "image" : "video",
    adapter,
    megapixels: isImage ? getActiveMegapixels() : (state.upscale ? Math.max(mp, state.upscaleMp) : mp),
    duration: dur,
    vramGib,
    qkvMode: state.attention?.qkv_mode || "auto",
    unetName: isImage ? (activeStack?.components?.unet || "") : (state.unetName || ""),
    loraCount: activeLoraCount,
    refCount: (state.attachments || []).length,
  });
}

function updatePreflightVramUI() {
  const pf = estimateVramTier();
  const pill = $("sampling-vram-pill");
  if (pill) {
    pill.className = `vram-tier-badge ${pf.cls}`;
    pill.textContent = `~${pf.estGib.toFixed(1)} / ${getEffectiveVramGib().toFixed(0)}GB · ${pf.label}`;
    pill.title = pf.recommendation || `Estimated peak VRAM: ~${pf.estGib.toFixed(1)} GiB`;
  }
  const btn = $("btn-preflight-chunked");
  if (btn) {
    btn.classList.toggle("hidden", pf.action !== "chunked_qkv");
  }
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

const CUSTOM_THEME_DEFAULTS = {
  scheme: "dark",
  bg: "#0c0c10",
  bg_elev: "#131319",
  bg_card: "#16161f",
  border: "#252534",
  text: "#e8e8f0",
  text_dim: "#9292a8",
  accent: "#8b5cf6",
  text_on_accent: "#ffffff",
  green: "#22c55e",
  amber: "#f59e0b",
  red: "#ef4444",
  radius: 10,
  border_w: 1,
  font: "sans",
  blur: true,
};

const CUSTOM_THEME_PRESET_TOKENS = {
  keystone: { ...CUSTOM_THEME_DEFAULTS },
  vfd: {
    scheme: "dark", bg: "#050A0C", bg_elev: "#0B1519", bg_card: "#0B1519", border: "#163038",
    text: "#34F5C5", text_dim: "#1F9A7E", accent: "#FF6B2B", text_on_accent: "#050A0C",
    green: "#34F5C5", amber: "#FF9F43", red: "#FF4D4D", radius: 4, border_w: 1, font: "mono", blur: false,
  },
  eink: {
    scheme: "light", bg: "#DFDFDA", bg_elev: "#F5F5F0", bg_card: "#F5F5F0", border: "#1A1A1A",
    text: "#0F0F0F", text_dim: "#454540", accent: "#D90429", text_on_accent: "#FFFFFF",
    green: "#146B3A", amber: "#9A5800", red: "#D90429", radius: 0, border_w: 2, font: "sans", blur: false,
  },
  cyanotype: {
    scheme: "dark", bg: "#0A2240", bg_elev: "#0E2D54", bg_card: "#113563", border: "#2B5B94",
    text: "#F8FAFC", text_dim: "#93C5FD", accent: "#FACC15", text_on_accent: "#0A2240",
    green: "#4ADE80", amber: "#FACC15", red: "#FB7185", radius: 4, border_w: 1, font: "mono", blur: false,
  },
  ironbow: {
    scheme: "dark", bg: "#0B0414", bg_elev: "#140A24", bg_card: "#1B0D30", border: "#3B1F5C",
    text: "#FFF6EB", text_dim: "#C084FC", accent: "#FF7A00", text_on_accent: "#0B0414",
    green: "#4ADE80", amber: "#FBBF24", red: "#FB7185", radius: 8, border_w: 1, font: "sans", blur: true,
  },
  brutalist: {
    scheme: "light", bg: "#C4C6C8", bg_elev: "#DCDEDF", bg_card: "#E6E8EA", border: "#18181B",
    text: "#09090B", text_dim: "#3F3F46", accent: "#E11D48", text_on_accent: "#FFFFFF",
    green: "#15803D", amber: "#B45309", red: "#E11D48", radius: 0, border_w: 2, font: "mono", blur: false,
  },
  risograph: {
    scheme: "light", bg: "#EFECE4", bg_elev: "#F7F5EE", bg_card: "#FAF8F2", border: "#121212",
    text: "#121212", text_dim: "#52524E", accent: "#0044FF", text_on_accent: "#FFFFFF",
    green: "#007A5E", amber: "#B85C00", red: "#E63946", radius: 2, border_w: 2, font: "sans", blur: false,
  },
  sonar: {
    scheme: "dark", bg: "#030811", bg_elev: "#071222", bg_card: "#0A1930", border: "#163257",
    text: "#E2E8F0", text_dim: "#64748B", accent: "#FDE047", text_on_accent: "#030811",
    green: "#34D399", amber: "#FDE047", red: "#F87171", radius: 6, border_w: 1, font: "mono", blur: false,
  },
};

const _CUSTOM_CSS_VAR_KEYS = [
  "--bg", "--bg-elev", "--bg-panel", "--bg-topbar", "--bg-sidebar", "--bg-card",
  "--bg-input", "--bg-hover", "--bg-flyout", "--bg-pill", "--bg-pill-active", "--bg-code",
  "--backdrop", "--overlay-scrim", "--track-bg", "--stage-bg", "--border", "--border-strong",
  "--border-w", "--text", "--text-strong", "--text-dim", "--text-accent", "--text-on-accent",
  "--accent", "--accent-bright", "--accent-soft", "--accent-border", "--btn-create-bg",
  "--green", "--green-soft", "--green-border", "--green-text",
  "--amber", "--amber-soft", "--amber-border", "--amber-text",
  "--red", "--red-soft", "--red-border", "--red-text",
  "--meter-vram-bg", "--meter-ram-bg", "--card-grad", "--stream-bg",
  "--radius", "--radius-sm", "--radius-pill", "--radius-card", "--flyout-blur", "--font",
];

function normalizeCustomThemeConfig(raw = {}) {
  const out = { ...CUSTOM_THEME_DEFAULTS };
  if (!raw || typeof raw !== "object") return out;
  const colorKeys = ["bg", "bg_elev", "bg_card", "border", "text", "text_dim", "accent", "text_on_accent", "green", "amber", "red"];
  for (const k of colorKeys) {
    const v = String(raw[k] || "").trim();
    if (/^#[0-9a-fA-F]{6}$/.test(v)) out[k] = v;
  }
  out.scheme = raw.scheme === "light" ? "light" : "dark";
  out.font = ["sans", "mono", "serif"].includes(raw.font) ? raw.font : "sans";
  out.blur = raw.blur !== false;
  if (Number.isFinite(Number(raw.radius))) out.radius = Math.max(0, Math.min(20, Math.round(Number(raw.radius))));
  if (Number.isFinite(Number(raw.border_w))) out.border_w = Math.max(1, Math.min(3, Math.round(Number(raw.border_w))));
  return out;
}

function clearCustomThemeVars() {
  const st = document.documentElement.style;
  st.colorScheme = "";
  for (const k of _CUSTOM_CSS_VAR_KEYS) st.removeProperty(k);
}

function applyCustomThemeVars(rawCfg) {
  const cfg = normalizeCustomThemeConfig(rawCfg);
  const hexRgb = (h) => {
    const n = parseInt(h.slice(1, 7), 16);
    return Number.isFinite(n) ? [(n >> 16) & 255, (n >> 8) & 255, n & 255] : [12, 12, 16];
  };
  const rgba = (h, a) => {
    const [r, g, b] = hexRgb(h);
    return `rgba(${r}, ${g}, ${b}, ${a})`;
  };
  const mix = (h1, h2, t) => {
    const a = hexRgb(h1);
    const b = hexRgb(h2);
    const ch = (i) => Math.round(a[i] + (b[i] - a[i]) * t).toString(16).padStart(2, "0");
    return `#${ch(0)}${ch(1)}${ch(2)}`;
  };
  const { scheme, bg, bg_elev: bgElev, bg_card: bgCard, border, text, text_dim: textDim, accent, text_on_accent: onAcc, green, amber, red, radius, border_w: borderW, font: fontKey, blur: blurOn } = cfg;
  const st = document.documentElement.style;
  st.colorScheme = scheme;
  const vars = {
    "--bg": bg,
    "--bg-elev": bgElev,
    "--bg-panel": bgElev,
    "--bg-topbar": mix(bg, bgElev, 0.7),
    "--bg-sidebar": mix(bg, bgElev, 0.8),
    "--bg-card": bgCard,
    "--bg-input": mix(bg, bgElev, scheme === "light" ? 1.0 : 0.35),
    "--bg-hover": mix(bgCard, text, 0.08),
    "--bg-flyout": blurOn ? rgba(bgElev, 0.96) : bgElev,
    "--bg-pill": bgCard,
    "--bg-pill-active": rgba(accent, 0.2),
    "--bg-code": mix(bg, "#000000", scheme === "light" ? 0.06 : 0.25),
    "--backdrop": rgba(scheme === "light" ? "#0f172a" : "#050508", scheme === "light" ? 0.45 : 0.72),
    "--overlay-scrim": rgba(bg, 0.9),
    "--track-bg": mix(bg, border, 0.7),
    "--stage-bg": mix(bg, "#000000", scheme === "light" ? 0.08 : 0.35),
    "--border": border,
    "--border-strong": mix(border, text, 0.22),
    "--border-w": `${borderW}px`,
    "--text": text,
    "--text-strong": scheme === "light" ? mix(text, "#000000", 0.35) : mix(text, "#ffffff", 0.35),
    "--text-dim": textDim,
    "--text-accent": scheme === "light" ? mix(accent, "#000000", 0.15) : mix(accent, "#ffffff", 0.25),
    "--text-on-accent": onAcc,
    "--accent": accent,
    "--accent-bright": mix(accent, scheme === "light" ? "#000000" : "#ffffff", 0.16),
    "--accent-soft": rgba(accent, 0.16),
    "--accent-border": rgba(accent, 0.48),
    "--btn-create-bg": `linear-gradient(135deg, ${mix(accent, "#000000", 0.12)}, ${mix(accent, "#ffffff", 0.14)})`,
    "--green": green,
    "--green-soft": rgba(green, 0.14),
    "--green-border": rgba(green, 0.42),
    "--green-text": scheme === "light" ? mix(green, "#000000", 0.2) : mix(green, "#ffffff", 0.35),
    "--amber": amber,
    "--amber-soft": rgba(amber, 0.15),
    "--amber-border": rgba(amber, 0.45),
    "--amber-text": scheme === "light" ? mix(amber, "#000000", 0.2) : mix(amber, "#ffffff", 0.35),
    "--red": red,
    "--red-soft": rgba(red, 0.15),
    "--red-border": rgba(red, 0.48),
    "--red-text": scheme === "light" ? mix(red, "#000000", 0.15) : mix(red, "#ffffff", 0.35),
    "--meter-vram-bg": amber,
    "--meter-ram-bg": green,
    "--card-grad": `linear-gradient(155deg, ${rgba(accent, 0.14)} 0%, ${bgCard} 60%, ${bg} 100%)`,
    "--stream-bg": rgba(bgElev, 0.8),
    "--radius": `${radius}px`,
    "--radius-sm": `${Math.max(0, Math.round(radius * 0.7))}px`,
    "--radius-pill": `${radius <= 3 ? radius : 99}px`,
    "--radius-card": `${Math.min(20, radius + 1)}px`,
    "--flyout-blur": blurOn ? "blur(12px)" : "none",
    "--font": fontKey === "mono"
      ? `"JetBrains Mono", "Fira Code", ui-monospace, monospace`
      : (fontKey === "serif" ? `Georgia, "Times New Roman", serif` : `Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`),
  };
  for (const [k, v] of Object.entries(vars)) st.setProperty(k, v);
  return cfg;
}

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
  const ct = normalizeCustomThemeConfig(state.customTheme);
  const customSwatches = [ct.bg, ct.text, ct.accent];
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
      <button type="button" class="theme-card${state.theme === "custom" ? " active" : ""}" data-theme-id="custom" id="btn-theme-card-custom">
        <div class="theme-card-top">
          <span class="theme-card-name">Custom…</span>
          <span class="theme-card-dots">${customSwatches.map((c) => `<span style="background:${c}"></span>`).join("")}</span>
        </div>
        <span class="theme-card-sub">Open palette &amp; geometry customizer</span>
      </button>
    </div>
  `;
  host.querySelectorAll(".theme-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tid = btn.dataset.themeId;
      if (tid === "custom") {
        closeAllFlyouts();
        openCustomThemeModal();
        return;
      }
      applyTheme(tid, true);
      closeAllFlyouts();
    });
  });
}

function applyTheme(themeId, persist = true) {
  if (themeId === "custom") {
    const cleanCt = applyCustomThemeVars(state.customTheme);
    state.customTheme = cleanCt;
    state.theme = "custom";
    document.documentElement.dataset.theme = "custom";
    if (persist) {
      try {
        localStorage.setItem("keystone_theme", "custom");
        localStorage.setItem("keystone_custom_theme", JSON.stringify(cleanCt));
      } catch {}
      scheduleAutoSave();
    }
    const lbl = $("theme-btn-label");
    if (lbl) lbl.textContent = "Custom";
    const sw = $("theme-btn-swatches");
    if (sw) {
      const spans = sw.querySelectorAll("span");
      [cleanCt.bg, cleanCt.text, cleanCt.accent].forEach((c, idx) => {
        if (spans[idx]) spans[idx].style.background = c;
      });
    }
    if ($("set-theme")) $("set-theme").value = "custom";
    const themePanel = $("flyout-theme");
    if (themePanel && !themePanel.classList.contains("hidden")) renderThemeFlyout();
    return;
  }

  clearCustomThemeVars();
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
  const valOf = (x) => (typeof x === "function" ? x() : x);
  containerEl.addEventListener("wheel", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const dir = e.deltaY < 0 ? 1 : (e.deltaY > 0 ? -1 : 0);
    if (!dir) return;
    const stepVal = Number(valOf(step));
    const shiftVal = Number(valOf(shiftStep));
    const minVal = Number(valOf(min));
    const maxVal = Number(valOf(max));
    const delta = dir * (e.shiftKey ? shiftVal : stepVal);
    const cur = parseFloat(inputEl.value);
    const base = Number.isFinite(cur) ? cur : Math.max(minVal, 0);
    let next = Math.max(minVal, Math.min(maxVal, base + delta));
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
        && state.attentionPreset === p.attention_preset
        && (!p.sampler_name || state.samplerName === p.sampler_name)
        && (!p.scheduler || state.scheduler === p.scheduler);
      return `<button type="button" class="preset-chip${isMatch ? " active" : ""}" data-preset-key="${escapeHtml(key)}" title="${escapeHtml(p.desc || p.label)}"><span>${escapeHtml(p.label)}</span><span class="preset-chip-sub">${p.megapixels}MP · ${p.steps}st</span></button>`;
    })
    .join("");
  host.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.presetKey];
      if (!p) return;
      applyGenerationPresetToState(p, state, {
        clampMegapixels,
        clampSteps,
        applyPresetDefaultsToAttention,
      });
      syncControlsFromState();
      scheduleAutoSave(true);
    });
  });
}

function renderAspectFlyout() {
  const host = $("aspect-flyout");
  if (!host) return;
  const mp = getActiveMegapixels();
  const mult = getActiveGridMultiple();
  const curDims = solveH3Dimensions(state.aspectRatio, mp, mult);
  const vramGib = getEffectiveVramGib();
  const tier = state.activeModality === "image"
    ? { cls: "tier-ok", estGib: getActiveImageAdapter() === "minimax_h3_image" ? 18.5 : 16.5, label: getActiveImageAdapter() === "minimax_h3_image" ? "H3 Image" : "Krea 2" }
    : estimateVramTier(mp, state.duration, vramGib);
  const syncInfo = state.syncedAspectRef;
  const dimSummary = syncInfo
    ? `Synced (${state.aspectRatio}) · ${curDims.width}×${curDims.height} @ ${mp.toFixed(1)}MP`
    : `${state.aspectRatio} · ${curDims.width}×${curDims.height} @ ${mp.toFixed(1)}MP`;
  let html = `
    <div class="aspect-flyout-head">
      <strong>Aspect Ratio</strong>
      <div class="aspect-flyout-head-right">
        <span class="aspect-flyout-dim">${escapeHtml(dimSummary)}</span>
        ${syncInfo ? `<button type="button" class="mini-action" id="btn-aspect-unsync" title="Stop syncing with ${escapeHtml(syncInfo.filename)}">Unsync</button>` : ""}
        <span class="vram-tier-badge ${tier.cls}" title="Estimated VRAM load (~${tier.estGib.toFixed(1)} GiB) vs configured ${vramGib.toFixed(0)} GiB GPU">${vramGib.toFixed(0)}GB · ${escapeHtml(tier.label)}</span>
      </div>
    </div>
  `;
  for (const grp of ASPECT_RATIO_GROUPS) {
    html += `<div class="aspect-group"><div class="aspect-group-title">${escapeHtml(grp.label)}</div><div class="aspect-grid">`;
    for (const ar of grp.ratios) {
      const [rw, rh] = parseAspectRatio(ar);
      const dims = solveH3Dimensions(ar, mp, mult);
      const maxBox = 20;
      const scale = Math.min(maxBox / rw, maxBox / rh);
      const bw = Math.max(5, Math.round(rw * scale));
      const bh = Math.max(5, Math.round(rh * scale));
      const active = !syncInfo && ar === state.aspectRatio ? " active" : "";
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
  host.querySelector("#btn-aspect-unsync")?.addEventListener("click", (e) => {
    e.stopPropagation();
    clearSyncedAspect({ reRender: true });
    renderAspectFlyout();
  });
  host.querySelectorAll(".aspect-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.syncedAspectRef = null;
      state.aspectRatio = btn.dataset.ar || "9:16";
      if (state.activeModality === "image") {
        const imgAdapter = getActiveImageAdapter();
        if (imgAdapter === "minimax_h3_image") state.h3_image.aspect_ratio = state.aspectRatio;
        else if (imgAdapter === "moss_image") { state.moss_image.aspect_ratio = state.aspectRatio; rescaleAppliedMossBbox(); }
        else state.krea2.aspect_ratio = state.aspectRatio;
      } else {
        state.videoAspectRatio = state.aspectRatio;
      }
      updateAspectButtonLabel();
      renderAttachments();
      if (!state.chatStreaming) renderChat();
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
    active_modality: state.activeModality,
    active_video_stack_id: state.activeVideoStackId,
    active_image_stack_id: state.activeImageStackId,
    krea2: {
      auto_download_edit_loras: $("set-krea2-auto-dl")?.value || state.krea2.auto_download_edit_loras || "ask",
      preferred_lora_rank: $("set-krea2-lora-rank")?.value || state.krea2.preferred_lora_rank || "full",
      native_preview_enabled: $("set-krea2-preview-enabled") ? !!$("set-krea2-preview-enabled").checked : (state.krea2.native_preview_enabled !== false),
      native_preview_method: $("set-krea2-preview-method")?.value || state.krea2.native_preview_method || "auto",
      native_preview_size: Number($("set-krea2-preview-size")?.value || state.krea2.native_preview_size || 512),
      megapixels: Number(state.krea2.megapixels || 1.0),
      aspect_ratio: state.krea2.aspect_ratio || "16:9",
      steps: 8,
      batch_size: Number(state.krea2.batch_size || 1),
      sampler_name: "euler",
      scheduler: "simple",
      prompt_preset: state.krea2.prompt_preset || "krea2_auto",
      edit_profile: state.krea2.edit_profile || "identity_v2_restage",
      profile_boosts: state.krea2.profile_boosts || {},
      ref_boost: state.krea2.ref_boost ?? null,
      ref_boost_first: Number(state.krea2.ref_boost_first ?? 1.0),
      fit_mode: state.krea2.fit_mode || "fit",
      ref_position: state.krea2.ref_position || "auto (recipe)",
      ref_position_first: state.krea2.ref_position_first || "auto (recipe)",
      grounding_px: Number(state.krea2.grounding_px ?? 768),
      hybrid_strength: Number(state.krea2.hybrid_strength ?? 0.6),
      bypass_edit: !!state.krea2.bypass_edit,
      color_match: Number(state.krea2.color_match || 0),
      edit_sequence: !!state.krea2.edit_sequence,
      compile_dit: $("set-img-compile-dit")?.value || state.krea2.compile_dit || "off",
    },
    moss_image: {
      mode: "MOSS_T2I",
      megapixels: Number(state.moss_image.megapixels || 1.0),
      aspect_ratio: state.moss_image.aspect_ratio || "16:9",
      steps: Number(state.moss_image.steps || 8),
      batch_size: Number(state.moss_image.batch_size || 1),
      sampler_name: state.moss_image.sampler_name || "lcm",
      scheduler: state.moss_image.scheduler || "simple",
      prompt_preset: state.moss_image.prompt_preset || "moss_auto",
      compile_dit: $("set-img-compile-dit")?.value || state.moss_image.compile_dit || "off",
    },
    h3_image: {
      mode: state.h3_image.mode || "H3_IMG_T2I",
      megapixels: Number(state.h3_image.megapixels || 4.0),
      aspect_ratio: state.h3_image.aspect_ratio || "16:9",
      steps: Number(state.h3_image.steps || 6),
      batch_size: Number(state.h3_image.batch_size || 1),
      sampler_name: state.h3_image.sampler_name || "euler",
      scheduler: state.h3_image.scheduler || "simple",
      prompt_preset: state.h3_image.prompt_preset || "h3_img_auto",
      denoise: Number(state.h3_image.denoise ?? 0.75),
      anchor_ref_latents: state.h3_image.anchor_ref_latents !== false,
      match_source_size: !!state.h3_image.match_source_size,
      compile_dit: $("set-img-compile-dit")?.value || state.h3_image.compile_dit || "off",
    },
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
      default_tae_decoder: $("set-lp-tae")?.value || state.comfy.default_tae_decoder || "auto",
      ram_profile: $("set-comfy-ram-profile")?.value || state.comfy.ram_profile || "auto",
      cache_mode: $("set-comfy-cache-mode")?.value || state.comfy.cache_mode || "auto",
      cache_ram_active_gb: Number($("set-comfy-ram-active")?.value ?? state.comfy.cache_ram_active_gb ?? 0),
      cache_ram_inactive_gb: Number($("set-comfy-ram-inactive")?.value ?? state.comfy.cache_ram_inactive_gb ?? 0),
      cache_lru_size: Number($("set-comfy-lru-size")?.value || state.comfy.cache_lru_size || 2),
      disable_pinned_memory: $("set-comfy-disable-pinning")?.value || state.comfy.disable_pinned_memory || "auto",
      vram_headroom_gb: Number($("set-comfy-vram-headroom")?.value ?? state.comfy.vram_headroom_gb ?? 1.0),
      prefetch_weights: state.comfy.prefetch_weights !== false,
      prefetch_max_gib: Number(state.comfy.prefetch_max_gib ?? 16),
    },
    attention: {
      // Spread first: state.attention holds the boot-time `preset`, which must not
      // override the preset the user picked since.
      ...state.attention,
      preset: state.attentionPreset,
      cache_preset: state.cachePreset,
    },
    generation: {
      mode: state.mode,
      prompt_preset: state.promptPreset,
      duration: Number(state.duration || 5),
      h3_snap_mode: state.h3SnapMode || "nearest",
      aspect_ratio: state.videoAspectRatio || state.aspectRatio,
      steps: state.steps,
      cfg: state.cfg,
      seed: state.seed,
      sampler_name: state.samplerName,
      scheduler: state.scheduler,
      use_video_audio: !!state.useVideoAudio,
      lora_quantized_layers: state.loraQuantizedLayers,
    },
    cf3090: {
      megapixels: state.megapixels,
      upscale: !!state.upscale,
      upscale_mp: state.upscaleMp,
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
      every_n_steps: Number($("set-lp-cadence")?.value ?? 0),
    },
    ui: {
      pip_auto_open: !!state.pipAutoOpen,
      theme: state.theme || "keystone",
      custom_theme: normalizeCustomThemeConfig(state.customTheme),
      chat_display: state.chatDisplayMode || "auto",
      // On a narrow window the rail/drawer state is transient: keep the saved desktop preference.
      sidebar_collapsed: isNarrowViewport()
        ? !!state.bootstrap?.config?.ui?.sidebar_collapsed
        : !!$("sidebar")?.classList.contains("collapsed"),
      video_muted: !!state.videoMuted,
      version: 1,
    },
    llm: {
      max_tokens: Number($("set-llm-max-tokens")?.value || 8192),
      video_fps: Number($("set-llm-vfps")?.value || 2.0),
    },
  };
}

let _studioResetInFlight = false;
let _saveInFlight = false;
let _saveQueued = false;
let _suppressFlyoutCloseUntil = 0;

async function flushAutoSave() {
  if (_studioResetInFlight) return;
  if (state.saveTimer) {
    clearTimeout(state.saveTimer);
    state.saveTimer = null;
  }
  if (_saveInFlight) {
    _saveQueued = true;
    return;
  }
  _saveInFlight = true;
  setAutosaveState("saving", "Saving...");
  try {
    do {
      _saveQueued = false;
      const res = await api("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildSettingsPayload()),
      });
      if (res.config && state.bootstrap) {
        state.bootstrap.config = res.config;
        try { localStorage.setItem("keystone_settings_cache", JSON.stringify(res.config)); } catch {}
      }
      if (res.comfy_launch && state.bootstrap) {
        state.bootstrap.comfy_launch = res.comfy_launch;
        renderComfyFlagsPreview();
      }
    } while (_saveQueued && !_studioResetInFlight);
    setAutosaveState("saved", "✓ Saved");
  } catch (err) {
    console.error("Auto-save failed:", err);
    setAutosaveState("error", "Save failed");
  } finally {
    _saveInFlight = false;
  }
}

function scheduleAutoSave(immediate = false) {
  if (_studioResetInFlight) return;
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
    const a = state.attention;
    const qkv = a.qkv_mode === "auto" ? "" : ` · ${a.qkv_mode}`;
    if (info.selection === "sol-attn") return `Sol τ${Number(a.tau).toFixed(2)}${qkv}`;
    if (info.selection === "auto") return `Auto τ${Number(a.tau).toFixed(1)}/${Number(a.keep_percent).toFixed(0)}%${qkv}`;
    return `${info.short_label} ${Number(a.keep_percent).toFixed(0)}%${qkv}`;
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

function getKrea2ProfileDefaultBoost(profileKey, refCount = 1) {
  const prof = state.bootstrap?.krea2_edit_profiles?.[profileKey];
  if (prof) {
    if (refCount >= 2 && prof.composite_default_boost !== undefined && prof.composite_default_boost !== null) {
      return Number(prof.composite_default_boost);
    }
    if (prof.default_boost !== undefined && prof.default_boost !== null) {
      return Number(prof.default_boost);
    }
  }
  const fallback = {
    identity_v2_restage: refCount >= 2 ? 2.5 : 2.0,
    identity_v2_facelock: 1.5,
    general_v2: 4.0,
    identity_v1_2: 4.0,
    hybrid_v2: 2.5,
  };
  return fallback[profileKey] ?? 2.0;
}

function getEffectiveH3ImageMode() {
  const hasImg = state.attachments.some((a) => a.kind === "image");
  const cur = String(state.h3_image?.mode || "H3_IMG_T2I").toUpperCase();
  if (!hasImg) return "H3_IMG_T2I";
  return cur === "H3_IMG_I2I" || cur === "H3_IMG_REF" ? cur : "H3_IMG_REF";
}

function lastGeneratedImageUrl() {
  // Generated images live in job outputs linked to assistant messages
  // (collectChatLightboxItems), not in message attachments (user uploads).
  const items = collectChatLightboxItems();
  for (let i = items.length - 1; i >= 0; i--) {
    if (items[i].kind === "image" && items[i].url) return items[i].url;
  }
  const jobs = (state.jobs || [])
    .filter((j) => j.status === "done" && (j.outputs || []).length)
    .sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
  for (const j of jobs) {
    if (!isImageJob(j)) continue;
    for (const out of j.outputs || []) {
      if (out.kind === "image" && out.url) return out.url;
    }
  }
  const msgs = state.messages || [];
  for (let i = msgs.length - 1; i >= 0; i--) {
    const atts = msgs[i].attachments || [];
    for (let j = atts.length - 1; j >= 0; j--) {
      const a = atts[j];
      if (a.kind === "image" && a.url) return a.url;
    }
  }
  return null;
}

// BBOX canvas dims from the selected sampling aspect + MOSS megapixels.
// The sampling aspect always wins; the BBOX background image is only a
// placement reference and never drives canvas dims (or box positions 1:1).
function mossSamplingCanvasDims(arOverride = null, mpOverride = null) {
  const ar = arOverride || state.aspectRatio || state.moss_image?.aspect_ratio || "2:3";
  const [wPart, hPart] = String(ar).split(":").map(Number);
  const mp = Number(mpOverride ?? state.moss_image?.megapixels ?? 1.0) * 1_000_000;
  const ratio = (wPart || 2) / (hPart || 3);
  return snapCanvas(Math.sqrt(mp * ratio), Math.sqrt(mp / ratio));
}

// Keep an applied BBOX draft's canvas/boxes in the selected sampling aspect.
function rescaleAppliedMossBbox(arOverride = null, mpOverride = null) {
  const b = state.moss_image?.bbox;
  if (!b || !b.width || !b.height) return;
  const dims = mossSamplingCanvasDims(arOverride, mpOverride);
  if (b.width === dims.width && b.height === dims.height) return;
  const sx = dims.width / b.width;
  const sy = dims.height / b.height;
  for (const box of b.boxes || []) {
    if (Array.isArray(box.bbox)) box.bbox = [box.bbox[0] * sx, box.bbox[1] * sy, box.bbox[2] * sx, box.bbox[3] * sy];
  }
  b.width = dims.width;
  b.height = dims.height;
}

function syncMossBboxUI() {
  const badge = $("bbox-count");
  const n = Number(state.moss_image?.bbox?.boxes?.length || 0);
  if (badge) {
    badge.textContent = n ? String(n) : "";
    badge.classList.toggle("hidden", !n);
  }
  const btn = $("btn-bbox");
  if (btn) btn.title = n
    ? `MOSS BBOX layout applied (${n} box${n === 1 ? "" : "es"}) — click to edit`
    : "MOSS Image live BBOX layout editor — draw boxes over a background (imported, pasted, or last generated image)";
}

let _bboxEditor = null;
function openBBoxEditor() {
  const modal = $("bbox-modal");
  const mount = $("bbox-editor-mount");
  if (!modal || !mount) return;
  if (!_bboxEditor) {
    _bboxEditor = createBBoxEditor(mount, {
      getLastGeneratedUrl: () => lastGeneratedImageUrl(),
      onClose: () => modal.classList.add("hidden"),
      onApply: (draft) => {
        if (draft.boxes?.length) {
          state.moss_image.bbox = draft;
        } else {
          state.moss_image.bbox = null;
        }
        syncMossBboxUI();
        syncModalityUI();
        modal.classList.add("hidden");
        flashSettingsApplied();
      },
    });
  }
  const applied = state.moss_image.bbox;
  if (applied) _bboxEditor.setDraft(applied);
  // Canvas is locked to the selected sampling aspect/MP (boxes remapped if it changed);
  // the background never resizes it.
  const dims = mossSamplingCanvasDims();
  _bboxEditor.lockCanvas(dims.width, dims.height);
  // Auto-background: latest generated chat image, unless the user imported/pasted one.
  const cur = _bboxEditor.getDraft();
  if (cur.backgroundSource !== "import") {
    const url = lastGeneratedImageUrl();
    if (url && url !== cur.backgroundUrl) _bboxEditor.setBackgroundUrl(url, "generated");
  }
  modal.classList.remove("hidden");
}

function getEffectiveImageMode() {
  const adapter = getActiveImageAdapter();
  if (adapter === "moss_image") return "MOSS_T2I";
  if (adapter === "minimax_h3_image") {
    return getEffectiveH3ImageMode();
  }
  const hasImg = state.attachments.some((a) => a.kind === "image");
  return hasImg && !state.krea2.bypass_edit ? "KREA2_EDIT" : "KREA2_T2I";
}

function syncKrea2ProfileBoostUI({ resetToDefault = false } = {}) {
  const profKey = state.krea2.edit_profile || "identity_v2_restage";
  const imgCount = state.attachments.filter((a) => a.kind === "image").length;
  const profInfo = state.bootstrap?.krea2_edit_profiles?.[profKey] || {};
  const defBoost = getKrea2ProfileDefaultBoost(profKey, imgCount);

  if (resetToDefault) {
    state.krea2.profile_boosts = { ...(state.krea2.profile_boosts || {}), [profKey]: defBoost };
    state.krea2.ref_boost = defBoost;
    state.krea2.ref_boost_first = Number(profInfo.default_boost_first ?? 1.0);
    state.krea2.ref_position = profInfo.default_ref_position || "auto (recipe)";
    state.krea2.ref_position_first = profInfo.forced_ref_position || "auto (recipe)";
    scheduleAutoSave(true);
  } else {
    const userBoosts = state.krea2.profile_boosts || {};
    let resolved = userBoosts[profKey] !== undefined && userBoosts[profKey] !== null
      ? Number(userBoosts[profKey])
      : (state.krea2.ref_boost !== undefined && state.krea2.ref_boost !== null
        ? Number(state.krea2.ref_boost)
        : defBoost);
    if (profKey === "identity_v2_restage" && imgCount >= 2 && resolved === 2.0 && userBoosts[profKey] == null) {
      resolved = defBoost;
    } else if (profKey === "identity_v2_restage" && imgCount < 2 && resolved === 2.5 && userBoosts[profKey] == null) {
      resolved = defBoost;
    }
    state.krea2.ref_boost = resolved;
  }

  if (profInfo.forced_ref_position) {
    state.krea2.ref_position = profInfo.forced_ref_position;
    state.krea2.ref_position_first = profInfo.forced_ref_position;
  }

  const fmtBoost = Number(state.krea2.ref_boost ?? defBoost).toFixed(1);
  if ($("composer-ref-boost") && document.activeElement !== $("composer-ref-boost")) {
    $("composer-ref-boost").value = fmtBoost;
  }
  if ($("samp-krea2-boost") && document.activeElement !== $("samp-krea2-boost")) {
    $("samp-krea2-boost").value = fmtBoost;
  }
  if ($("samp-krea2-boost-first") && document.activeElement !== $("samp-krea2-boost-first")) {
    $("samp-krea2-boost-first").value = Number(state.krea2.ref_boost_first ?? 1.0).toFixed(1);
  }
  if ($("samp-krea2-ref-pos")) {
    $("samp-krea2-ref-pos").value = state.krea2.ref_position || "auto (recipe)";
    $("samp-krea2-ref-pos").disabled = !!profInfo.forced_ref_position;
  }
  if ($("samp-krea2-ref-pos-first")) {
    $("samp-krea2-ref-pos-first").value = state.krea2.ref_position_first || "auto (recipe)";
    $("samp-krea2-ref-pos-first").disabled = !!profInfo.forced_ref_position;
  }
  if ($("samp-krea2-fit-mode")) $("samp-krea2-fit-mode").value = state.krea2.fit_mode || "fit";
  if ($("samp-krea2-grounding-px")) $("samp-krea2-grounding-px").value = Number(state.krea2.grounding_px || 768);
  if ($("samp-krea2-color-match")) $("samp-krea2-color-match").value = Number(state.krea2.color_match || 0).toFixed(1);

  const rec = Array.isArray(profInfo.recommended_range) ? `${profInfo.recommended_range[0].toFixed(1)}–${profInfo.recommended_range[1].toFixed(1)}` : "1.0–4.0";
  const label = profInfo.label || profKey;
  if ($("krea2-edit-boost-hint")) {
    $("krea2-edit-boost-hint").textContent = `${label} · default ${defBoost.toFixed(1)} (rec ${rec})${profInfo.forced_ref_position ? " · aligned forced" : ""}`;
  }
  if ($("krea2-boost-pill-wrap")) {
    $("krea2-boost-pill-wrap").title = `Ref Boost for ${label}: ${fmtBoost} (recommended ${rec} · scroll to adjust)`;
  }
}

function setKrea2RefBoost(rawVal, immediate = false) {
  const num = Number(rawVal);
  const next = Number.isFinite(num) ? Math.round(Math.max(0.0, Math.min(10.0, num)) * 10) / 10 : 2.0;
  const profKey = state.krea2.edit_profile || "identity_v2_restage";
  state.krea2.ref_boost = next;
  state.krea2.profile_boosts = { ...(state.krea2.profile_boosts || {}), [profKey]: next };
  const fmt = next.toFixed(1);
  if ($("composer-ref-boost") && $("composer-ref-boost").value !== fmt) $("composer-ref-boost").value = fmt;
  if ($("samp-krea2-boost") && $("samp-krea2-boost").value !== fmt) $("samp-krea2-boost").value = fmt;
  if (immediate) {
    scheduleAutoSave(true);
    flashSettingsApplied();
  }
}

function updateActiveBadges() {
  const isImage = state.activeModality === "image";
  const imgAdapter = isImage ? getActiveImageAdapter() : "minimax_h3";
  const activeLoraCount = getActiveLoras().filter((r) => r.on && r.lora && Number(r.strength) !== 0).length;
  const activeStack = getCurrentActiveStack();

  if ($("summary-models")) {
    if (isImage) {
      const uName = activeStack?.components?.unet || "";
      const fallbackLbl = imgAdapter === "minimax_h3_image" ? "MiniMax H3 Image" : imgAdapter === "moss_image" ? "MOSS Image" : "Krea 2 Turbo";
      $("summary-models").textContent = `${getEffectiveImageMode()} · ${shortModelName(uName) || fallbackLbl}`;
    } else {
      $("summary-models").textContent = `${state.mode} · ${shortModelName(state.unetName)}`;
    }
  }
  if ($("patch-summary")) {
    const cacheTag = state.cachePreset && state.cachePreset !== "off" ? ` · ${state.cachePreset}` : "";
    $("patch-summary").textContent = `${getPatchSummaryText()}${cacheTag}`;
  }
  if ($("summary-sampling")) {
    const cat = state.bootstrap?.sampler_scheduler_catalog || null;
    if (isImage) {
      if (imgAdapter === "moss_image") {
        const layoutTxt = state.moss_image?.bbox?.boxes?.length ? ` · layout ${state.moss_image.bbox.boxes.length} box${state.moss_image.bbox.boxes.length === 1 ? "" : "es"}` : "";
        $("summary-sampling").textContent = `LCM/Simple · ${state.moss_image.steps || 8}st · ${Number(state.moss_image.megapixels || 1.0).toFixed(1)}MP${layoutTxt}`;
      } else if (imgAdapter === "minimax_h3_image") {
        const em = getEffectiveH3ImageMode();
        const smpLbl = getSamplerShortLabel(state.h3_image.sampler_name || "euler", cat);
        const schLbl = getSchedulerShortLabel(state.h3_image.scheduler || "simple", cat);
        const extra = em === "H3_IMG_I2I" ? ` · den ${Number(state.h3_image.denoise ?? 0.75).toFixed(2)}` : "";
        $("summary-sampling").textContent = `${smpLbl}/${schLbl} · ${state.h3_image.steps}st · ${Number(state.h3_image.megapixels).toFixed(1)}MP${extra}`;
      } else {
        const isEd = getEffectiveImageMode() === "KREA2_EDIT";
        const bTxt = isEd ? ` · boost ${Number(state.krea2.ref_boost ?? 2.0).toFixed(1)}` : "";
        $("summary-sampling").textContent = `Euler/Simple · 8st · ${Number(state.krea2.megapixels).toFixed(1)}MP${bTxt}`;
      }
    } else {
      const smpLbl = getSamplerShortLabel(state.samplerName, cat);
      const schLbl = getSchedulerShortLabel(state.scheduler, cat);
      $("summary-sampling").textContent = `${smpLbl}/${schLbl} · ${state.steps}st · ${state.megapixels.toFixed(1)}MP`;
    }
  }
  updateDurationReadout();
  updatePreflightVramUI();
  updateSidebarLlmBadge();

  const lb = $("lora-count-badge");
  if (lb) {
    lb.textContent = String(activeLoraCount);
    lb.classList.toggle("has-active", activeLoraCount > 0);
  }

  const corrupted = state.bootstrap?.config?.discovered_models?.corrupted_models || [];
  const noteParts = [];  // preset description lives under the select (#pipe-attn-hint)
  if (corrupted.length) {
    noteParts.push(`Skipped ${corrupted.length} corrupt safetensors (${corrupted.join(", ")})`);
  }
  if ($("pipe-patch-note")) {
    $("pipe-patch-note").textContent = noteParts.join(" · ");
  }
}

function updateAttentionDrawerVisibility() {
  const presets = state.bootstrap?.attention_presets || {};
  const info = presets[state.attentionPreset] || { backend: "curveattn", selection: "auto" };
  const isCurve = info.backend === "curveattn";
  const sel = info.selection || "auto";

  $("tuning-curveattn").classList.toggle("hidden", !isCurve);
  const hint = $("pipe-attn-hint");
  if (hint) hint.textContent = info.vram_note || info.desc || "";

  if (isCurve) {
    // auto shows both: τ drives Sol on ungated checkpoints, keep % drives VSA on gated ones.
    const showTau = sel === "sol-attn" || sel === "auto";
    const showKeep = sel === "vsa" || sel === "sla" || sel === "auto";
    $("wrap-att-keep").classList.toggle("hidden", !showKeep);
    $("wrap-att-keep-end").classList.toggle("hidden", !showKeep || sel === "auto");
    $("wrap-att-tau").classList.toggle("hidden", !showTau);
    $("wrap-att-tau-end").classList.toggle("hidden", !showTau || sel === "auto");
  }

  const cacheOn = state.cachePreset !== "off" && info.supports_cache !== false;
  $("tuning-cache").classList.toggle("hidden", !cacheOn);
  const isManual = state.cachePreset === "manual";
  document.querySelectorAll("[data-cache-manual]").forEach((el) => {
    el.classList.toggle("hidden", !isManual);
  });
}

function normalizeVideoMode(mode, hasAtts = state.attachments.length > 0) {
  let m = String(mode || "").toUpperCase();
  m = LEGACY_VIDEO_MODES[m] || m;
  if (!VIDEO_MODES.has(m)) return hasAtts ? "REF2VA" : "T2VA";
  if (!hasAtts && m !== "T2VA") return "T2VA";
  if (hasAtts && m === "T2VA") return "REF2VA";
  return m;
}

function normalizeVideoPreset(preset) {
  const map = state.bootstrap?.prompt_presets || {};
  if (preset && map[preset]) return preset;
  return map.auto_official ? "auto_official" : (Object.keys(map)[0] || "auto_official");
}

function getActiveVideoStack() {
  return (state.stacks || []).find((s) => s.id === state.activeVideoStackId)
    || (state.stacks || []).find((s) => s.modality === "video")
    || null;
}

function getActiveImageStack() {
  return (state.stacks || []).find((s) => s.id === state.activeImageStackId)
    || (state.stacks || []).find((s) => s.modality === "image")
    || null;
}

function getCurrentActiveStack() {
  return state.activeModality === "image" ? getActiveImageStack() : getActiveVideoStack();
}

// Each stack keeps its own LoRA list (stack.defaults.loras), so switching stacks never carries one
// model's LoRAs into another. The client copy is the source of truth while the page is open.
function getActiveLoras(stack = getCurrentActiveStack()) {
  const sid = stack?.id || "";
  if (!state.stackLoras[sid]) {
    const saved = stack?.defaults?.loras;
    state.stackLoras[sid] = Array.isArray(saved) ? saved.map((r) => ({ ...r })) : [];
  }
  return state.stackLoras[sid];
}

function patchStackLoras(stack) {
  const loras = getActiveLoras(stack).map((r) => ({
    on: !!r.on,
    lora: String(r.lora || ""),
    strength: round2(Number(r.strength ?? 1.0)),
  }));
  return api(`/api/stacks/${encodeURIComponent(stack.id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ defaults: { loras } }),
  });
}

const loraSaveTimers = {};
function saveStackLoras(stack = getCurrentActiveStack()) {
  const sid = stack?.id;
  if (!sid) return;
  clearTimeout(loraSaveTimers[sid]); // strength arrows fire fast: one save per burst
  loraSaveTimers[sid] = setTimeout(() => {
    patchStackLoras(stack).catch((err) => console.warn(`LoRA save for stack ${sid} failed:`, err));
  }, 300);
}

// Before LoRAs were per stack, one global list (generation/krea2/h3_image .loras in config.json) fed
// every stack. Give it to the stack in use once, then clear it so it never seeds another stack.
async function migrateLegacyLoras(legacy) {
  const stack = getCurrentActiveStack();
  if (!legacy.length || !stack?.id) return;
  state.stackLoras[stack.id] = legacy;
  renderLoraRows();
  try {
    await patchStackLoras(stack);
  } catch (err) {
    console.warn("Moving the legacy LoRA list onto the stack failed; keeping it for next start:", err);
    return;
  }
  try {
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ generation: { loras: [] }, krea2: { loras: [] }, h3_image: { loras: [] } }),
    });
  } catch (err) {
    console.warn("Clearing the legacy LoRA list failed:", err);
  }
}

function lorasChanged() {
  saveStackLoras();
  scheduleAutoSave(true); // badges + VRAM estimate
}

function _setSelectValueSafe(sel, val) {
  if (!sel || val == null || val === "") return;
  const sVal = String(val);
  if (![...sel.options].some((o) => o.value === sVal)) {
    const opt = document.createElement("option");
    opt.value = sVal;
    opt.textContent = shortModelName(sVal);
    opt.title = sVal;
    sel.appendChild(opt);
  }
  sel.value = sVal;
}

function hydrateVideoStateFromStack(stack) {
  if (!stack || stack.modality !== "video") return;
  const comps = stack.components || {};
  const ldr = stack.loader || {};
  if (comps.unet) state.unetName = comps.unet;
  if (comps.clip) state.clipName = comps.clip;
  if (comps.video_vae) state.videoVaeName = comps.video_vae;
  if (comps.audio_vae) state.audioVaeName = comps.audio_vae;
  if (ldr.unet_weight_dtype) state.unetWeightDtype = ldr.unet_weight_dtype;
  if (ldr.compute_dtype) state.computeDtype = ldr.compute_dtype;
  if (ldr.clip_device) state.clipDevice = ldr.clip_device;
  if (ldr.enable_fp16_accumulation !== undefined) {
    state.enableFp16Accumulation = !!ldr.enable_fp16_accumulation;
  }
  _setSelectValueSafe($("pipe-unet"), state.unetName);
  _setSelectValueSafe($("pipe-clip"), state.clipName);
  _setSelectValueSafe($("pipe-vvae"), state.videoVaeName);
  _setSelectValueSafe($("pipe-avae"), state.audioVaeName);
  if ($("pipe-unet-dtype")) $("pipe-unet-dtype").value = state.unetWeightDtype;
  if ($("pipe-compute-dtype")) $("pipe-compute-dtype").value = state.computeDtype;
  if ($("pipe-clip-device")) $("pipe-clip-device").value = state.clipDevice;
  if ($("pipe-fp16-accum")) $("pipe-fp16-accum").checked = !!state.enableFp16Accumulation;
}

function mapModeToActiveStack(candidateMode, atts = state.attachments) {
  const hasImg = (atts || []).some((a) => a.kind === "image");
  const hasAny = (atts || []).length > 0;
  const raw = String(candidateMode || "").toUpperCase();
  if (state.activeModality === "image") {
    if (getActiveImageAdapter() === "moss_image") return "MOSS_T2I";
    if (getActiveImageAdapter() === "minimax_h3_image") {
      if (!hasImg) return "H3_IMG_T2I";
      if (H3_IMG_MODES.has(raw) && raw !== "H3_IMG_T2I") return raw;
      return getEffectiveH3ImageMode();
    }
    if (hasImg && raw !== "KREA2_T2I") return "KREA2_EDIT";
    return "KREA2_T2I";
  }
  return normalizeVideoMode(raw, hasAny);
}

function getActiveAdapterKey() {
  if (state.activeModality === "image") {
    const adapter = getActiveImageAdapter();
    return adapter === "moss_image" || adapter === "minimax_h3_image" ? adapter : "krea2_turbo_kredit";
  }
  return "minimax_h3";
}

function populateSamplerSchedulerSelects(adapterKey = getActiveAdapterKey()) {
  const cat = state.bootstrap?.sampler_scheduler_catalog || {};
  const entry = cat[adapterKey] || {};
  const samplers = Array.isArray(entry.samplers) && entry.samplers.length
    ? entry.samplers
    : (FALLBACK_SAMPLERS[adapterKey] || FALLBACK_SAMPLERS.minimax_h3);
  const schedulers = Array.isArray(entry.schedulers) && entry.schedulers.length
    ? entry.schedulers
    : (FALLBACK_SCHEDULERS[adapterKey] || FALLBACK_SCHEDULERS.minimax_h3);
  const isKrea2Locked = adapterKey === "krea2_turbo_kredit" || !!entry.locked;

  const smpEl = $("pipe-sampler");
  if (smpEl) {
    smpEl.innerHTML = samplers
      .map((s) => `<option value="${escapeHtml(s.id)}" title="${escapeHtml(s.note || s.label)}">${escapeHtml(s.label)}</option>`)
      .join("");
    smpEl.disabled = isKrea2Locked;
    smpEl.title = isKrea2Locked ? "Krea 2 Turbo is locked to Euler · Simple · 8 steps" : "";
  }
  const schEl = $("pipe-scheduler");
  if (schEl) {
    schEl.innerHTML = schedulers
      .map((s) => `<option value="${escapeHtml(s.id)}" title="${escapeHtml(s.note || s.label)}">${escapeHtml(s.label)}</option>`)
      .join("");
    schEl.disabled = isKrea2Locked;
    schEl.title = isKrea2Locked ? "Krea 2 Turbo is locked to Euler · Simple · 8 steps" : "";
  }
  for (const stEl of [$("pipe-steps"), $("composer-steps")]) {
    if (stEl) {
      stEl.disabled = isKrea2Locked;
      if (isKrea2Locked) {
        stEl.title = "Krea 2 Turbo is locked to Euler · Simple · 8 steps";
      } else if (stEl.id === "composer-steps") {
        stEl.title = "Sampling steps (scroll to adjust)";
      } else {
        stEl.title = "";
      }
    }
  }
  if (isKrea2Locked) {
    state.krea2.sampler_name = KREA2_LOCKED.sampler_name;
    state.krea2.scheduler = KREA2_LOCKED.scheduler;
    state.krea2.steps = KREA2_LOCKED.steps;
  }
}

function syncModalityUI() {
  const isImage = state.activeModality === "image";
  const imgAdapter = isImage ? getActiveImageAdapter() : "minimax_h3";
  const isH3Image = isImage && imgAdapter === "minimax_h3_image";
  const isMoss = isImage && imgAdapter === "moss_image";
  const isKrea2 = isImage && imgAdapter === "krea2_turbo_kredit";
  const hasImg = state.attachments.some((a) => a.kind === "image");

  document.querySelectorAll("#modality-seg [data-modality]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.modality === state.activeModality);
  });
  $("btn-flyout-attention")?.classList.toggle("hidden", isImage);
  $("duration-pill-wrap")?.classList.toggle("hidden", isImage);
  $("batch-pill-wrap")?.classList.toggle("hidden", !isImage);
  $("krea2-profile-select")?.classList.toggle("hidden", !isKrea2);
  $("krea2-boost-pill-wrap")?.classList.toggle("hidden", !(isKrea2 && hasImg && !state.krea2.bypass_edit));
  $("h3img-mode-select")?.classList.toggle("hidden", !isH3Image);
  $("btn-bbox")?.classList.toggle("hidden", !isMoss);
  syncMossBboxUI();
  $("h3img-denoise-pill-wrap")?.classList.toggle("hidden", !(isH3Image && getEffectiveH3ImageMode() === "H3_IMG_I2I"));
  $("btn-upscale")?.classList.toggle("hidden", isImage);
  $("btn-upscale")?.setAttribute("aria-pressed", String(!!state.upscale));
  $("upscale-pill-wrap")?.classList.toggle("hidden", isImage || !state.upscale);
  if ($("composer-upscale-mp") && document.activeElement !== $("composer-upscale-mp")) $("composer-upscale-mp").value = Number(state.upscaleMp).toFixed(1);
  $("wrap-pipe-cfg")?.classList.toggle("hidden", isImage);
  $("wrap-krea2-cfg-lock")?.classList.toggle("hidden", !isImage);
  $("krea2-edit-sampling-section")?.classList.toggle("hidden", !isKrea2);
  $("h3img-sampling-section")?.classList.toggle("hidden", !isH3Image);
  $("pipe-h3-snap")?.closest(".tune-field")?.classList.toggle("hidden", isImage);
  $("gen-preset-chips")?.classList.toggle("hidden", isImage);
  populateSamplerSchedulerSelects(getActiveAdapterKey());

  // Swap prompt presets between H3 Video, Krea 2, and MiniMax H3 Image
  const b = state.bootstrap || {};
  const presetMap = isMoss
    ? (b.moss_image_prompt_presets || {})
    : (isH3Image
      ? (b.h3_image_prompt_presets || {})
      : (isImage ? (b.image_prompt_presets || {}) : (b.prompt_presets || {})));
  const ps = $("preset-select");
  if (ps && Object.keys(presetMap).length) {
    ps.innerHTML = Object.entries(presetMap)
      .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.label)}</option>`)
      .join("");
    const targetPreset = isMoss
      ? state.moss_image.prompt_preset
      : (isH3Image
        ? state.h3_image.prompt_preset
        : (isImage ? state.krea2.prompt_preset : state.promptPreset));
    ps.value = presetMap[targetPreset] ? targetPreset : Object.keys(presetMap)[0];
    syncSequenceToggle();
  }

  const mpMin = isMoss ? "0.25" : isH3Image ? "0.5" : "0.1";
  const mpMax = isMoss ? "4.0" : isH3Image ? "16.0" : "2.0";
  const mpStep = isH3Image ? "0.5" : "0.1";
  for (const el of [$("composer-mp"), $("pipe-mp")]) {
    if (el) {
      el.min = mpMin;
      el.max = mpMax;
      el.step = mpStep;
    }
  }

  if (isH3Image) {
    const h3im = state.h3_image;
    const effMode = getEffectiveH3ImageMode();
    const hmSel = $("h3img-mode-select");
    if (hmSel) hmSel.value = effMode;
    if ($("samp-h3img-mode")) $("samp-h3img-mode").value = effMode;
    const fmtDen = Number(h3im.denoise ?? 0.75).toFixed(2);
    if ($("composer-denoise") && document.activeElement !== $("composer-denoise")) $("composer-denoise").value = fmtDen;
    if ($("samp-h3img-denoise") && document.activeElement !== $("samp-h3img-denoise")) $("samp-h3img-denoise").value = fmtDen;
    if ($("samp-h3img-anchor-latents")) $("samp-h3img-anchor-latents").checked = h3im.anchor_ref_latents !== false;
    if ($("samp-h3img-match-size")) $("samp-h3img-match-size").checked = !!h3im.match_source_size;

    const fmtMp = Number(h3im.megapixels || 4.0).toFixed(1);
    if ($("composer-mp")) $("composer-mp").value = fmtMp;
    if ($("pipe-mp")) $("pipe-mp").value = fmtMp;
    if ($("composer-steps")) $("composer-steps").value = String(h3im.steps || 6);
    if ($("pipe-steps")) $("pipe-steps").value = String(h3im.steps || 6);
    if ($("composer-batch")) $("composer-batch").value = String(h3im.batch_size || 1);
    if ($("pipe-sampler")) $("pipe-sampler").value = h3im.sampler_name || "euler";
    if ($("pipe-scheduler")) $("pipe-scheduler").value = h3im.scheduler || "simple";
    if ($("wrap-krea2-cfg-lock")) {
      const pill = $("wrap-krea2-cfg-lock").querySelector(".cfg-lock-pill");
      if (pill) pill.textContent = "1.0 (H3 Image PDD)";
    }
    if ($("mp-pill-wrap")) $("mp-pill-wrap").title = "Resolution in megapixels (0.5–16.0 MP · MiniMax H3 Image · scroll to adjust)";
    if ($("composer-input")) {
      $("composer-input").placeholder = hasImg
        ? "Describe how to transform or combine <Picture 1..16> with MiniMax H3 Image..."
        : "Describe a high-resolution MiniMax H3 Image scene, or drop / paste <Picture i> refs...";
    }
  } else if (isMoss) {
    const moss = state.moss_image;
    if ($("composer-mp")) $("composer-mp").value = Number(moss.megapixels || 1.0).toFixed(1);
    if ($("pipe-mp")) $("pipe-mp").value = Number(moss.megapixels || 1.0).toFixed(1);
    if ($("composer-steps")) $("composer-steps").value = String(moss.steps || 8);
    if ($("pipe-steps")) $("pipe-steps").value = String(moss.steps || 8);
    if ($("composer-batch")) $("composer-batch").value = String(moss.batch_size || 1);
    if ($("pipe-sampler")) $("pipe-sampler").value = moss.sampler_name || "lcm";
    if ($("pipe-scheduler")) $("pipe-scheduler").value = moss.scheduler || "simple";
    if ($("wrap-krea2-cfg-lock")) {
      const pill = $("wrap-krea2-cfg-lock").querySelector(".cfg-lock-pill");
      if (pill) pill.textContent = "1.0 (MOSS Turbo)";
    }
    if ($("mp-pill-wrap")) $("mp-pill-wrap").title = "Resolution in megapixels (0.25–4.0 MP · MOSS Image · scroll to adjust)";
    if ($("composer-input")) {
      $("composer-input").placeholder = state.moss_image.bbox?.boxes?.length
        ? "Describe the overall MOSS scene — BBOX layout boxes will be applied on top…"
        : "Describe a MOSS Image scene (quote any on-image text exactly), or open BBOX for layout control…";
    }
  } else if (isImage) {
    const kp = $("krea2-profile-select");
    if (kp) {
      // Edit Sequence anchors on its own render, so it applies with Sequence on and an empty tray.
      const editSeq = kp.querySelector('option[value="edit_sequence"]');
      if (editSeq) editSeq.disabled = hasImg;
      kp.value = !hasImg && state.sequenceMode && state.krea2.edit_sequence
        ? "edit_sequence"
        : (state.krea2.bypass_edit || !hasImg ? "t2i" : (state.krea2.edit_profile || "identity_v2_restage"));
    }
    syncKrea2ProfileBoostUI();
    state.krea2.sampler_name = "euler";
    state.krea2.scheduler = "simple";
    state.krea2.steps = 8;
    if ($("composer-mp")) $("composer-mp").value = Number(state.krea2.megapixels || 1.0).toFixed(1);
    if ($("composer-steps")) $("composer-steps").value = "8";
    if ($("composer-batch")) $("composer-batch").value = String(state.krea2.batch_size || 1);
    if ($("pipe-steps")) $("pipe-steps").value = "8";
    if ($("pipe-mp")) $("pipe-mp").value = Number(state.krea2.megapixels || 1.0).toFixed(1);
    if ($("pipe-sampler")) $("pipe-sampler").value = "euler";
    if ($("pipe-scheduler")) $("pipe-scheduler").value = "simple";
    if ($("wrap-krea2-cfg-lock")) {
      const pill = $("wrap-krea2-cfg-lock").querySelector(".cfg-lock-pill");
      if (pill) pill.textContent = "1.0 · Euler · Simple · 8st (Locked)";
    }
    if ($("mp-pill-wrap")) $("mp-pill-wrap").title = "Resolution in megapixels (0.1–2.0 MP · scroll to adjust, Shift for 0.2)";
    if ($("composer-input")) {
      $("composer-input").placeholder = hasImg
        ? "Describe the Krea 2 edit or restage instruction..."
        : "Describe a Krea 2 Turbo image, or drop / paste <Picture i> to edit...";
    }
  } else {
    if ($("composer-mp")) $("composer-mp").value = state.megapixels.toFixed(1);
    if ($("composer-steps")) $("composer-steps").value = state.steps;
    if ($("pipe-steps")) $("pipe-steps").value = state.steps;
    if ($("pipe-mp")) $("pipe-mp").value = state.megapixels.toFixed(1);
    if ($("pipe-sampler")) $("pipe-sampler").value = state.samplerName;
    if ($("pipe-scheduler")) $("pipe-scheduler").value = state.scheduler;
    if ($("mp-pill-wrap")) $("mp-pill-wrap").title = "Resolution in megapixels (0.1–2.0 MP · scroll to adjust, Shift for 0.2)";
    if ($("composer-input")) {
      $("composer-input").placeholder = "Describe a scene, request a revision, or drop / paste images, videos, or audio...";
    }
  }
  updateAspectButtonLabel();
  updateActiveBadges();
}

function setModality(mod, { stackId = null, persist = true } = {}) {
  state.activeModality = mod === "image" ? "image" : "video";
  if (stackId) {
    if (state.activeModality === "image") state.activeImageStackId = stackId;
    else state.activeVideoStackId = stackId;
  }
  if (state.activeModality === "image") {
    const imgAdapter = getActiveImageAdapter();
    state.aspectRatio = imgAdapter === "minimax_h3_image"
      ? (state.h3_image.aspect_ratio || state.aspectRatio || "2:3")
      : imgAdapter === "moss_image"
        ? (state.moss_image.aspect_ratio || state.aspectRatio || "2:3")
        : (state.krea2.aspect_ratio || state.aspectRatio || "2:3");
  } else {
    const vStack = getActiveVideoStack();
    hydrateVideoStateFromStack(vStack);
    state.mode = normalizeVideoMode(state.mode, state.attachments.length > 0);
    state.promptPreset = normalizeVideoPreset(state.promptPreset);
    if ($("pipe-mode")) $("pipe-mode").value = state.mode;
    state.aspectRatio = state.videoAspectRatio || state.bootstrap?.config?.generation?.aspect_ratio || state.aspectRatio || "16:9";
  }
  syncModalityUI();
  renderLoraRows();
  renderAttachments();
  renderFlyoutStacks();
  clusterUI.closePicker();
  if (!state.messages.length) renderChat(); // the empty-chat starters follow the mode
  if (persist) scheduleAutoSave(true);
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
  $("att-protect-audio").checked = !!a.protect_audio;
  $("att-protect-prefix").checked = !!a.protect_prefix;
  $("att-auto-guard").checked = !!a.auto_vram_guard;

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

  populateSamplerSchedulerSelects(getActiveAdapterKey());
  $("pipe-steps").value = state.steps;
  $("pipe-cfg").value = state.cfg;
  $("pipe-sampler").value = state.samplerName;
  if ($("pipe-scheduler")) $("pipe-scheduler").value = state.scheduler;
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
  if ($("set-krea2-auto-dl")) $("set-krea2-auto-dl").value = state.krea2.auto_download_edit_loras || "ask";
  if ($("set-krea2-lora-rank")) $("set-krea2-lora-rank").value = state.krea2.preferred_lora_rank || "full";
  if ($("set-krea2-preview-enabled")) $("set-krea2-preview-enabled").checked = state.krea2.native_preview_enabled !== false;
  if ($("set-krea2-preview-method")) $("set-krea2-preview-method").value = state.krea2.native_preview_method || "auto";
  if ($("set-krea2-preview-size")) $("set-krea2-preview-size").value = state.krea2.native_preview_size || 512;
  if ($("set-comfy-ram-profile")) $("set-comfy-ram-profile").value = state.comfy.ram_profile || "auto";
  if ($("set-comfy-cache-mode")) $("set-comfy-cache-mode").value = state.comfy.cache_mode || "auto";
  if ($("set-comfy-ram-active")) $("set-comfy-ram-active").value = state.comfy.cache_ram_active_gb ?? 0;
  if ($("set-comfy-ram-inactive")) $("set-comfy-ram-inactive").value = state.comfy.cache_ram_inactive_gb ?? 0;
  if ($("set-comfy-lru-size")) $("set-comfy-lru-size").value = state.comfy.cache_lru_size || 2;
  if ($("set-comfy-disable-pinning")) $("set-comfy-disable-pinning").value = state.comfy.disable_pinned_memory || "auto";
  if ($("set-comfy-vram-headroom")) $("set-comfy-vram-headroom").value = state.comfy.vram_headroom_gb ?? 1.0;
  if ($("set-comfy-prefetch")) $("set-comfy-prefetch").checked = state.comfy.prefetch_weights !== false;
  if ($("set-comfy-prefetch-max")) {
    $("set-comfy-prefetch-max").value = state.comfy.prefetch_max_gib ?? 16;
    $("set-comfy-prefetch-max").disabled = state.comfy.prefetch_weights === false;
  }
  updateComfyCustomVisibility();
  renderComfyFlagsPreview();
  renderHfTokenStatus();
  syncChatDisplayControls();
  renderGenerationPresets();
  updateAttentionDrawerVisibility();
  syncModalityUI();
  renderFlyoutStacks();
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
    state.attention.qkv_mode = info.qkv_mode || "auto";
    state.attention.dense_steps = info.dense_steps ?? "";
    state.attention.dense_last_steps = Number(info.dense_last_steps ?? 0);
    state.attention.min_tokens = Number(info.min_tokens ?? 12288);
    state.attention.protect_audio = !!info.protect_audio;
    state.attention.protect_prefix = !!info.protect_prefix;
    state.attention.dense_backend = info.dense_backend || "comfy_kitchen_int8";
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
    toast("No LoRA .safetensors files found in your configured model folders.");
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
    _suppressFlyoutCloseUntil = performance.now() + 350;
    onCommit(val);
    close();
  };
  const onOutside = (e) => {
    if (!root.contains(e.target)) {
      if ($("flyout-loras")?.contains(e.target)) {
        _suppressFlyoutCloseUntil = performance.now() + 200;
      }
      close();
    }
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
      });
      item.addEventListener("click", (e) => {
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
  const activeLoras = getActiveLoras();
  const loraLabel = getCurrentActiveStack()?.name || "this stack";
  host.innerHTML = "";
  if (!activeLoras.length) {
    host.innerHTML = `<div class="lora-empty">No LoRAs stacked for ${escapeHtml(loraLabel)}. Click <b>Add LoRA</b> to attach via <code>KeystoneLoras</code>.</div>`;
    return;
  }
  activeLoras.forEach((row, idx) => {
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

    el.querySelector(".lora-switch").addEventListener("click", (e) => {
      e.stopPropagation();
      row.on = !row.on;
      renderLoraRows();
      lorasChanged();
    });
    const nameBtn = el.querySelector(".lora-name-btn");
    nameBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openLoraPicker(nameBtn, row.lora, (chosen) => {
        row.lora = chosen;
        renderLoraRows();
        lorasChanged();
      });
    });
    const strInput = el.querySelector(".lora-strength input");
    el.querySelector(".btn-str-down").addEventListener("click", (e) => {
      e.stopPropagation();
      row.strength = round2(Number(row.strength ?? 1.0) - 0.05);
      strInput.value = row.strength.toFixed(2);
      lorasChanged();
    });
    el.querySelector(".btn-str-up").addEventListener("click", (e) => {
      e.stopPropagation();
      row.strength = round2(Number(row.strength ?? 1.0) + 0.05);
      strInput.value = row.strength.toFixed(2);
      lorasChanged();
    });
    strInput.addEventListener("change", () => {
      const parsed = parseFloat(strInput.value);
      if (!Number.isNaN(parsed)) {
        row.strength = round2(parsed);
        strInput.value = row.strength.toFixed(2);
        lorasChanged();
      }
    });
    el.querySelector(".lora-remove-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      activeLoras.splice(idx, 1);
      renderLoraRows();
      lorasChanged();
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
        state.subjectIds = [];
        state.subjectLabels = [];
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

async function selectConversation(cid, { restoreConvSettings = true } = {}) {
  if (isNarrowViewport()) $("sidebar")?.classList.add("collapsed"); // close the drawer once a chat is picked
  const switching = state.activeConvId !== cid;
  if (switching) {
    state.cardOpenOverrides.clear();
    state.syncedAspectRef = null;
    updateAspectButtonLabel();
  }
  state.activeConvId = cid;
  const conv = state.conversations.find((c) => c.id === cid);
  if (conv) {
    // Route per-conversation mode & preset to the matching modality without
    // polluting Video state with Image modes/presets (and vice versa).
    // Restore per-conversation mode only when user opens a conversation; boot and
    // post-turn refreshes keep saved config.json / live toggles intact.
    if (restoreConvSettings && switching && conv.h3_mode) {
      let mUpper = String(conv.h3_mode).toUpperCase();
      mUpper = LEGACY_VIDEO_MODES[mUpper] || mUpper;
      if (VIDEO_MODES.has(mUpper)) {
        state.mode = mUpper;
        if ($("pipe-mode")) $("pipe-mode").value = state.mode;
      } else if (H3_IMG_MODES.has(mUpper)) {
        state.h3_image.mode = mUpper;
      }
    }
    if (restoreConvSettings && switching && conv.preset) {
      const b = state.bootstrap || {};
      if (b.h3_image_prompt_presets?.[conv.preset]) {
        state.h3_image.prompt_preset = conv.preset;
      } else if (b.image_prompt_presets?.[conv.preset]) {
        state.krea2.prompt_preset = conv.preset;
      } else if (b.prompt_presets?.[conv.preset]) {
        state.promptPreset = conv.preset;
      }
    }
    state.attachments = Array.isArray(conv.ref_attachments)
      ? conv.ref_attachments.map((a) => ({
          ...a,
          url: a.url || `/api/media/${a.id}`,
          thumb_url: a.thumb_url || `/api/media/${a.id}/thumb`,
        }))
      : [];
    if (switching) state.subjectLabels = [];
    state.subjectIds = Array.isArray(conv.ref_subject_ids) ? conv.ref_subject_ids.map(String) : [];
    syncModalityUI();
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
  renderSubjectStrip();
  const strip = $("attachment-strip");
  strip.innerHTML = "";
  if (!state.attachments.length) return;

  const hasImg = state.attachments.some((a) => a.kind === "image");
  const hasVid = state.attachments.some((a) => a.kind === "video");
  const isImageMod = state.activeModality === "image";
  const isH3Img = isImageMod && getActiveImageAdapter() === "minimax_h3_image";
  const header = document.createElement("div");
  header.className = "ref-tray-header";
  const roleLabel = isImageMod
    ? (isH3Img
      ? (state.h3_image.mode === "H3_IMG_I2I"
        ? "H3_IMG_I2I: Source <Picture 1> + Denoise (click for Ref-to-Image)"
        : "H3_IMG_REF: <Picture 1..16> Refs (click for I2I Denoise)")
      : (state.krea2.bypass_edit
        ? "KREA2_T2I: Bypassing refs (click to enable Edit)"
        : "KREA2_EDIT: <Picture 1> Base/Scene · <Picture 2> Subject"))
    : (hasVid
      ? "REF2VA: Video/Subject Ref · edits & swaps"
      : (state.mode === "I2VA"
        ? "I2VA: First (+ Last) Frame (click for Last Frame only)"
        : (state.mode === "L2VA"
          ? "L2VA: Last Frame Anchor (click for REF2VA)"
          : "REF2VA: <Picture i> Subject/Scene Refs (click for First Frame)")));
  header.innerHTML = `
    <span>Pinned references (${state.attachments.length}) · kept across chat turns</span>
    ${(isImageMod && hasImg) || (!isImageMod && hasImg && !hasVid) ? `<button class="ref-role-pill" id="btn-toggle-ref-role" title="Switch how attached references are used (applies to the next turn)">${escapeHtml(roleLabel)}</button>` : ""}
    ${!isImageMod && hasVid ? `<span class="ref-role-pill is-static" title="Video references always use REF2VA">${escapeHtml(roleLabel)}</span>` : ""}
    ${!isImageMod && hasVid ? `<button class="ref-role-pill" id="btn-toggle-ref-audio" title="Keep the original reference video audio instead of generating new audio · on by default for video">${state.useVideoAudio ? "✓ Keep ref audio" : "Keep ref audio"}</button>` : ""}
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
      if (state.activeModality === "image") {
        if (getActiveImageAdapter() === "minimax_h3_image") {
          state.h3_image.mode = state.h3_image.mode === "H3_IMG_I2I" ? "H3_IMG_REF" : "H3_IMG_I2I";
        } else {
          state.krea2.bypass_edit = !state.krea2.bypass_edit;
        }
        syncModalityUI();
        renderAttachments();
        scheduleAutoSave(true);
        return;
      }
      const cycle = { REF2VA: "I2VA", I2VA: "L2VA", L2VA: "REF2VA" };
      state.mode = cycle[normalizeVideoMode(state.mode, true)] || "REF2VA";
      $("pipe-mode").value = state.mode;
      renderAttachments();
      updateActiveBadges();
      syncConversationMeta({ h3_mode: state.mode });
      scheduleAutoSave(true);
    });
  }
  header.querySelector("#btn-clear-refs").addEventListener("click", () => {
    state.attachments = [];
    clearSyncedAspect();
    if (state.activeModality !== "image" && state.mode !== "T2VA") {
      state.mode = "T2VA";
      $("pipe-mode").value = "T2VA";
    }
    syncModalityUI();
    renderAttachments();
    updateActiveBadges();
    syncConversationMeta({ ref_attachments: [], h3_mode: state.mode });
    scheduleAutoSave(true);
  });

  let picN = 0;
  let vidN = 0;
  let audN = 0;
  state.attachments.forEach((att, idx) => {
    let tag = "";
    if (att.kind === "image") {
      picN += 1;
      tag = state.mode === "I2VA" && picN <= 2
        ? (picN === 1 ? "First Frame" : "Last Frame")
        : (state.mode === "L2VA" && picN === 1 ? "Last Frame" : `<Picture ${picN}>`);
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
    const isVisual = att.kind !== "audio";
    const isSynced = !!(state.syncedAspectRef && state.syncedAspectRef.attId === att.id);
    chip.innerHTML = `
      ${isVisual ? `<img src="${escapeHtml(att.thumb_url || att.url)}" alt="" />` : `<span>♪</span>`}
      <span class="att-tag">${escapeHtml(tag)}</span>
      <span>${escapeHtml(att.filename)}</span>
      ${dim ? `<span class="att-dim">${escapeHtml(dim)}</span>` : ""}
      ${att.kind === "audio" && Number(att.duration_s) > 0 ? `<span class="att-dim" title="Audio duration">${fmtTrimSec(att.duration_s)}s</span>` : ""}
      ${trimLabel ? `<span class="att-trim-badge" title="Trimmed reference range">${escapeHtml(trimLabel)}</span>` : ""}
      ${isVisual ? `<button type="button" class="composer-att-sync${isSynced ? " active" : ""}" title="${isSynced ? "Aspect ratio synced to this reference" : "Sync output aspect ratio to this reference"}">${SVG_SYNC_AR}</button>` : ""}
      ${att.kind === "video" && Number(att.duration_s) > 0 ? `<button class="composer-att-trim" title="Trim video reference">✂</button>` : ""}
      <button class="composer-att-trim composer-att-subject" title="Save to a Reference Cluster subject">☆</button>
      <button class="composer-att-rm" title="Remove reference">✕</button>
    `;
    const syncBtn = chip.querySelector(".composer-att-sync");
    const imgThumb = chip.querySelector("img");
    if (syncBtn) syncBtn.addEventListener("click", () => syncAspectToAttachment(att, imgThumb));
    const trimBtn = chip.querySelector(".composer-att-trim:not(.composer-att-subject)");
    if (trimBtn) trimBtn.addEventListener("click", () => openTrimModal(att.id));
    const subjBtn = chip.querySelector(".composer-att-subject");
    subjBtn.addEventListener("click", () => clusterUI.openPicker({
      anchor: subjBtn,
      title: `Save ${att.filename || "reference"} to…`,
      allowCreate: true,
      onPick: async (subject) => {
        try {
          await clusterUI.addFrom(subject.id, { attachment_id: att.id });
          clusterUI.openEditor(subject.id);
        } catch (err) { toast(`Could not save to @${subject.handle}: ${err.message || err}`, { tone: "error" }); }
      },
    }));
    chip.querySelector(".composer-att-rm").addEventListener("click", () => {
      const removedId = att.id;
      state.attachments.splice(idx, 1);
      if (state.syncedAspectRef?.attId === removedId && !state.attachments.some((a) => a.id === removedId)) {
        clearSyncedAspect();
      }
      if (!state.attachments.length && state.activeModality !== "image" && state.mode !== "T2VA") {
        state.mode = "T2VA";
        $("pipe-mode").value = "T2VA";
        scheduleAutoSave(true);
      }
      syncModalityUI();
      renderAttachments();
      updateActiveBadges();
      syncConversationMeta({ ref_attachments: state.attachments, h3_mode: state.mode });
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
    if (state.activeModality !== "image" && state.mode === "T2VA") {
      state.mode = "REF2VA";
      $("pipe-mode").value = "REF2VA";
      scheduleAutoSave(true);
    }
    syncModalityUI();
    renderAttachments();
    updateActiveBadges();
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

function getActiveImageAdapter() {
  const st = (state.stacks || []).find((s) => s.id === state.activeImageStackId)
    || (state.stacks || []).find((s) => s.modality === "image")
    || null;
  return st?.adapter || "krea2_turbo_kredit";
}

function isImageJob(job, targetOut = null) {
  if (targetOut && targetOut.kind) {
    return targetOut.kind !== "video";
  }
  const m = String(job?.mode || "").toUpperCase();
  if (m.startsWith("KREA2") || m.startsWith("H3_IMG") || m.startsWith("MOSS")) return true;
  if (job?.meta?.modality === "image") return true;
  const adp = String(job?.meta?.adapter || "");
  return adp === "krea2_turbo_kredit" || adp === "minimax_h3_image" || adp === "moss_image";
}

function formatJobTitleLabel(job) {
  const m = String(job?.mode || "").toUpperCase();
  const ar = job?.aspect_ratio || "16:9";
  if (m.startsWith("KREA2")) return `Krea 2 ${m} (${ar})`;
  if (m.startsWith("H3_IMG")) return `H3 Image ${m} (${ar})`;
  return `H3 ${job?.mode || "REF2VA"} (${job?.duration ?? 5}s ${ar})`;
}

function collectChatLightboxItems() {
  const items = [];
  for (const m of state.messages || []) {
    if (m.role !== "assistant") continue;
    const msgMeta = m.h3_meta || {};
    const msgPrompt = msgMeta.enhanced_prompt || m.content || "";
    const msgJobs = (state.jobs || [])
      .filter((j) => j.message_id === m.id && j.status === "done" && (j.outputs || []).length)
      .sort((a, b) => (a.created_at || 0) - (b.created_at || 0));
    for (const j of msgJobs) {
      for (const out of (j.outputs || [])) {
        items.push({
          url: out.url,
          relPath: out.rel_path,
          filename: out.filename || "Output",
          kind: out.kind || (isImageJob(j, out) ? "image" : "video"),
          prompt: msgPrompt,
          mode: j.mode || msgMeta.mode || "",
          aspect_ratio: j.aspect_ratio || msgMeta.aspect_ratio || "",
          seed: j.meta?.seed,
          meta: j.meta || msgMeta,
        });
      }
    }
  }
  return items;
}

function renderLightboxCurrent() {
  const items = state.lightbox.items || [];
  if (!items.length) return;
  const idx = Math.max(0, Math.min(items.length - 1, state.lightbox.index));
  state.lightbox.index = idx;
  const item = items[idx];
  const isVideo = item.kind === "video";

  const stage = $("lb-stage");
  const imgEl = $("lb-img");
  const vidEl = $("lb-video");
  stage?.classList.remove("is-zoomed");

  $("lb-title").textContent = item.filename || "Generation";
  const parts = [];
  if (item.mode) parts.push(item.mode);
  if (item.aspect_ratio) parts.push(item.aspect_ratio);
  if (item.meta?.width && item.meta?.height) parts.push(`${item.meta.width}×${item.meta.height}`);
  if (item.meta?.ref_boost !== undefined && item.meta?.ref_boost !== null && String(item.mode).startsWith("KREA2_EDIT")) {
    parts.push(`boost=${item.meta.ref_boost}`);
  }
  if (item.seed !== undefined && item.seed !== null && Number(item.seed) >= 0) {
    parts.push(`#${item.seed}`);
  }
  $("lb-meta").textContent = parts.join(" · ") || (isVideo ? "Video" : "Image");
  $("lb-counter").textContent = items.length > 1 ? `${idx + 1} / ${items.length}` : "";

  const dl = $("lb-btn-dl");
  if (dl) {
    dl.href = item.url || "#";
    dl.download = item.filename || (isVideo ? "keystone.mp4" : "keystone.png");
  }

  $("lb-btn-remix")?.classList.toggle("hidden", !extractRemixPayload(item.meta));
  $("lb-btn-edit")?.classList.toggle("hidden", isVideo || !item.relPath);
  $("lb-btn-ref")?.classList.toggle("hidden", !item.relPath);
  $("lb-btn-subject")?.classList.toggle("hidden", !item.relPath);
  $("lb-btn-frame")?.classList.toggle("hidden", !isVideo || !item.relPath);
  $("lb-btn-pip")?.classList.toggle("hidden", !item.url);

  if ($("lb-prev")) $("lb-prev").disabled = idx <= 0;
  if ($("lb-next")) $("lb-next").disabled = idx >= items.length - 1;
  if ($("lb-caption")) $("lb-caption").textContent = item.prompt || item.relPath || "";

  if (isVideo) {
    if (imgEl) {
      imgEl.classList.add("hidden");
      imgEl.removeAttribute("src");
    }
    if (vidEl) {
      vidEl.src = item.url;
      vidEl.muted = state.videoMuted;
      vidEl.classList.remove("hidden");
      if (state.lightbox.startTime && Number.isFinite(state.lightbox.startTime)) {
        const st = state.lightbox.startTime;
        vidEl.onloadedmetadata = () => {
          if (st > 0 && st < (vidEl.duration || Infinity)) vidEl.currentTime = st;
          vidEl.play().catch(() => {});
        };
      } else {
        vidEl.onloadedmetadata = () => vidEl.play().catch(() => {});
      }
      state.lightbox.startTime = 0;
    }
  } else {
    if (vidEl) {
      try { vidEl.pause(); } catch {}
      vidEl.removeAttribute("src");
      vidEl.load();
      vidEl.classList.add("hidden");
    }
    if (imgEl) {
      imgEl.src = item.url;
      imgEl.alt = item.filename || "Generated image";
      imgEl.classList.remove("hidden");
    }
  }
}

function openLightbox(items, startIndex = 0, { startTime = 0 } = {}) {
  if (!items || !items.length) return;
  state.lightbox.items = items;
  state.lightbox.index = Math.max(0, Math.min(items.length - 1, startIndex));
  state.lightbox.startTime = Number(startTime) || 0;
  $("media-lightbox")?.classList.remove("hidden");
  renderLightboxCurrent();
}

function closeLightbox() {
  const modal = $("media-lightbox");
  if (!modal || modal.classList.contains("hidden")) return;
  modal.classList.add("hidden");
  const vidEl = $("lb-video");
  if (vidEl) {
    try { vidEl.pause(); } catch {}
    vidEl.removeAttribute("src");
    vidEl.load();
    vidEl.classList.add("hidden");
  }
  const imgEl = $("lb-img");
  if (imgEl) {
    imgEl.classList.add("hidden");
    imgEl.removeAttribute("src");
  }
  $("lb-stage")?.classList.remove("is-zoomed");
}

function stepLightbox(delta) {
  const items = state.lightbox.items || [];
  if (items.length <= 1) return;
  const next = state.lightbox.index + delta;
  if (next < 0 || next >= items.length) return;
  state.lightbox.index = next;
  state.lightbox.startTime = 0;
  renderLightboxCurrent();
}

function wireLightboxUI() {
  const modal = $("media-lightbox");
  if (!modal) return;
  $("lb-btn-close")?.addEventListener("click", closeLightbox);
  $("lb-prev")?.addEventListener("click", (e) => { e.stopPropagation(); stepLightbox(-1); });
  $("lb-next")?.addEventListener("click", (e) => { e.stopPropagation(); stepLightbox(1); });
  $("lb-stage")?.addEventListener("click", (e) => {
    if (e.target === $("lb-stage")) closeLightbox();
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeLightbox();
  });
  $("lb-img")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("lb-stage")?.classList.toggle("is-zoomed");
  });
  $("lb-btn-remix")?.addEventListener("click", () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.meta) return;
    closeLightbox();
    remixFromMeta(cur.meta);
  });
  $("lb-btn-edit")?.addEventListener("click", async () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.relPath) return;
    closeLightbox();
    await stageImageForKrea2Edit(cur.relPath);
  });
  $("lb-btn-ref")?.addEventListener("click", async () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.relPath) return;
    closeLightbox();
    await stageImageForRef(cur.relPath);
  });
  $("lb-btn-subject")?.addEventListener("click", () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.relPath) return;
    clusterUI.openPicker({
      anchor: $("lb-btn-subject"),
      title: "Save this output to…",
      allowCreate: true,
      onPick: async (subject) => {
        try {
          await clusterUI.addFrom(subject.id, { rel_path: cur.relPath });
          toast(`Saved to ${subject.name} (@${subject.handle}).`);
        } catch (err) { toast(`Could not save to @${subject.handle}: ${err.message || err}`, { tone: "error" }); }
      },
    });
  });
  $("lb-btn-frame")?.addEventListener("click", async () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.relPath) return;
    closeLightbox();
    await extractLastFrameAsRef(cur.relPath);
  });
  $("lb-btn-pip")?.addEventListener("click", () => {
    const cur = (state.lightbox.items || [])[state.lightbox.index];
    if (!cur?.url) return;
    pip.markUserOpened();
    pip.openForOutput({ url: cur.url, relPath: cur.relPath, title: cur.filename, kind: cur.kind });
  });
}

function createPreviewCardEl(job, outputItem = null) {
  const card = document.createElement("div");
  const targetOut = outputItem || (job.outputs || []).find((o) => o.kind === "video") || (job.outputs || [])[0];
  const isDone = job.status === "done" && targetOut;
  const isImgCard = isImageJob(job, targetOut);
  const isVideoDone = isDone && !isImgCard;
  const isImgDone = isDone && isImgCard;
  const isErr = job.status === "error";
  const isCancelled = job.status === "cancelled";
  const resolvedSeed = job.meta && job.meta.seed !== undefined && job.meta.seed !== null ? Number(job.meta.seed) : -1;

  const cardAr = job.aspect_ratio || "9:16";
  card.className = `preview-card ${isImgCard ? "is-image-card" : "is-video-card"}${isCancelled ? " is-cancelled" : ""}`;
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
        : (job.step ? stepLabel(job, job.total_steps || "?")
          : (job.status === "queued" && job.meta?.refmod_wait?.length
            ? `Compiling RefMod (${job.meta.refmod_wait.map((h) => `@${h}`).join(", ")})…`
            : (job.status || "Queued")))));

  if (isErr) card.style.borderColor = "var(--red-border)";
  const mediaHtml = isDone
    ? (isVideoDone
      ? `<video src="${escapeHtml(targetOut.url)}" preload="metadata" loop playsinline ${state.videoMuted ? "muted" : ""}></video>`
      : `<img src="${escapeHtml(targetOut.url)}" alt="${escapeHtml(targetOut.filename || "Output")}" title="Click to open Lightbox" />`)
    : (isImgCard
      ? `<img class="hidden" alt="Live preview" />`
      : `<video class="hidden" loop playsinline muted></video><img class="hidden" alt="" />`);
  const overlayHtml = isErr
    ? `<div style="padding:36px 10px 30px;font-size:11px;color:var(--red-text);overflow:auto;height:100%;word-break:break-word;">${escapeHtml(job.error || "ComfyUI execution failed")}</div>`
    : (isCancelled
      ? `<div class="preview-cancelled-msg">${escapeHtml(job.step ? `Stopped at step ${job.step}/${job.total_steps || "?"}` : "Generation stopped")}</div>`
      : (isImgCard
        ? ""
        : `<button class="preview-center-play" title="Play / Pause">▶</button>`));

  const defaultDlName = isImgCard ? "keystone.png" : "keystone.mp4";
  const topToolsHtml = `<div class="preview-top-right-tools">
    ${isVideoDone ? `<button type="button" class="preview-mini-ico btn-card-mute" title="${state.videoMuted ? "Unmute inline videos" : "Mute inline videos"}">${state.videoMuted ? "🔇" : "🔊"}</button>` : ""}
    ${isVideoDone ? `<button type="button" class="preview-mini-ico btn-card-timeline" title="Add to timeline" aria-label="Add to timeline">${SVG_ADD_TO_TIMELINE}</button>` : ""}
    ${isDone ? `<button type="button" class="preview-mini-ico btn-card-lightbox" title="Open in Lightbox viewer">⛶</button>` : ""}
    <button type="button" class="preview-mini-ico btn-card-resize" title="Cycle size (Compact / Medium / Large)">⤢</button>
    ${isDone ? `<a class="preview-mini-ico btn-card-dl" href="${escapeHtml(targetOut.url)}" download="${escapeHtml(targetOut.filename || defaultDlName)}" title="Download output">⬇</a>` : ""}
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
        ${isImgDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-krea-edit" title="Edit this image in active Image stack">Edit</button>` : ""}
        ${isImgDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-h3-ref" title="Append to composer tray as <Picture i> reference">${SVG_PLUS}Ref</button>` : ""}
        ${isImgDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-i2va-first" title="Use as the First Frame (MiniMax H3 I2VA)">First frame</button>` : ""}
        ${isImgDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-i2va-last" title="Use as the Last Frame (I2VA with a first frame, otherwise L2VA)">Last frame</button>` : ""}
        ${isVideoDone ? `<button type="button" class="mini-action inline-ico-btn btn-card-ref" title="Insert render as <Video 1> ref">${SVG_PLUS}Ref</button>` : ""}
      </div>
      <span class="status-dot ${dotCls}"></span>
    </div>
    <div class="preview-resize-handle" title="Drag corner to resize"></div>
  `;

  const openCardInLightbox = (startTime = 0) => {
    if (!isDone || !targetOut) return;
    const items = collectChatLightboxItems();
    const matchIdx = items.findIndex((it) => it.url === targetOut.url);
    if (matchIdx >= 0) {
      openLightbox(items, matchIdx, { startTime });
    } else {
      openLightbox([{
        url: targetOut.url,
        relPath: targetOut.rel_path,
        filename: targetOut.filename || "Output",
        kind: targetOut.kind || (isImgCard ? "image" : "video"),
        prompt: job.meta?.enhanced_prompt || "",
        mode: job.mode || "",
        aspect_ratio: job.aspect_ratio || "",
        seed: resolvedSeed >= 0 ? resolvedSeed : undefined,
        meta: job.meta || {},
      }], 0, { startTime });
    }
  };

  const videoEl = card.querySelector("video");
  const imgEl = card.querySelector("img");
  const playBtn = card.querySelector(".preview-center-play");
  if (videoEl) {
    videoEl.muted = state.videoMuted;
    videoEl.addEventListener("error", () => {
      if (!videoEl.src) return;
      const lbl = card.querySelector(".preview-step-label");
      if (lbl) lbl.textContent = "Media load failed";
    });
    const togglePlay = (e) => {
      e?.stopPropagation?.();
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
    videoEl.addEventListener("click", (e) => {
      if (isDone) {
        e.stopPropagation();
        const curTime = videoEl.currentTime || 0;
        if (!videoEl.paused) {
          videoEl.pause();
          if (playBtn) playBtn.style.opacity = "1";
        }
        openCardInLightbox(curTime);
      } else {
        togglePlay(e);
      }
    });
  }
  if (imgEl && isDone) {
    imgEl.addEventListener("click", (e) => {
      e.stopPropagation();
      openCardInLightbox(0);
    });
  }
  card.querySelector(".btn-card-lightbox")?.addEventListener("click", (e) => {
    e.stopPropagation();
    openCardInLightbox(videoEl ? (videoEl.currentTime || 0) : 0);
  });

  card.querySelector(".btn-card-timeline")?.addEventListener("click", (e) => {
    e.stopPropagation();
    timeline.add({ rel_path: targetOut.rel_path, url: targetOut.url, filename: targetOut.filename });
  });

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
    if (isDone && targetOut) {
      pip.openForOutput({ url: targetOut.url, relPath: targetOut.rel_path, title: targetOut.filename, kind: targetOut.kind });
    } else {
      pip.openForJob({
        jobId: job.id,
        promptId: job.prompt_id,
        title: formatJobTitleLabel(job),
        step: job.step || 0,
        total: job.total_steps || state.steps,
      });
    }
  });

  const frameBtn = card.querySelector(".btn-card-frame");
  if (frameBtn && targetOut) {
    frameBtn.addEventListener("click", async () => {
      frameBtn.disabled = true;
      try {
        await extractLastFrameAsRef(targetOut.rel_path);
      } finally {
        frameBtn.disabled = false;
      }
    });
  }

  const refBtn = card.querySelector(".btn-card-ref");
  if (refBtn && targetOut) {
    refBtn.addEventListener("click", () => insertOutputAsRef(targetOut.rel_path));
  }
  const kreaEditBtn = card.querySelector(".btn-card-krea-edit");
  if (kreaEditBtn && targetOut) {
    kreaEditBtn.addEventListener("click", () => stageImageForKrea2Edit(targetOut.rel_path));
  }
  const h3RefBtn = card.querySelector(".btn-card-h3-ref");
  if (h3RefBtn && targetOut) {
    h3RefBtn.addEventListener("click", () => stageImageForRef(targetOut.rel_path));
  }
  const i2vaFirstBtn = card.querySelector(".btn-card-i2va-first");
  if (i2vaFirstBtn && targetOut) {
    i2vaFirstBtn.addEventListener("click", () => stageImageForVideoH3(targetOut.rel_path, "I2VA", "first"));
  }
  const i2vaLastBtn = card.querySelector(".btn-card-i2va-last");
  if (i2vaLastBtn && targetOut) {
    i2vaLastBtn.addEventListener("click", () => stageImageForVideoH3(targetOut.rel_path, "I2VA", "last"));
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

const EMPTY_STARTERS = {
  video: [
    ["A street musician plays a slow saxophone solo in the rain, neon reflecting in the puddles"],
    ["6 clips of a courier chase across night rooftops in the rain", true],
    ["A slow orbit around a vintage motorcycle parked in the desert at golden hour"],
  ],
  image: [
    ["Editorial portrait of a ceramicist in her studio, soft window light, 85mm"],
    ["10 images of a photoshoot with a red-haired woman in a Japanese mall", true],
    ["Isometric cutaway of a lighthouse, muted palette, clean linework"],
  ],
};
const IMAGE_ADAPTER_NAMES = { krea2_turbo_kredit: "Krea 2", minimax_h3_image: "MiniMax H3 Image", moss_image: "MOSS Image" };

// Empty conversation: say what happens next for the active mode and offer prompts to start from.
function renderEmptyChat(thread) {
  const isImage = state.activeModality === "image";
  const model = isImage ? (IMAGE_ADAPTER_NAMES[getActiveImageAdapter()] || "image") : "MiniMax H3";
  thread.innerHTML = `
    <div class="empty-state">
      <h2 class="empty-title">${isImage ? "Describe an image" : "Describe a video"}</h2>
      <p class="empty-hint">Keystone turns your idea into a ${escapeHtml(model)} prompt, and <b>Create</b> renders it. Drop in images, video or audio to use as references.</p>
      <div class="empty-starters">
        ${EMPTY_STARTERS[isImage ? "image" : "video"].map(([text, seq]) => `
          <button type="button" class="empty-starter" data-sequence="${seq ? "1" : ""}">
            <span>${escapeHtml(text)}</span>${seq ? `<span class="empty-starter-tag">Sequence</span>` : ""}
          </button>`).join("")}
      </div>
    </div>
  `;
  thread.querySelectorAll(".empty-starter").forEach((btn) => btn.addEventListener("click", () => {
    const input = $("composer-input");
    input.value = btn.querySelector("span").textContent;
    autoResizeComposer();
    if (btn.dataset.sequence && !state.sequenceMode) setSequenceMode(true);
    input.focus();
  }));
}

// One user bubble; `text` overrides the stored content (a sequence run shows its request once).
function renderUserMessageEl(m, text = m.content) {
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
      const isVisual = a.kind !== "audio";
      const isSynced = !!(state.syncedAspectRef && state.syncedAspectRef.attId === a.id);
      chip.innerHTML = `
        ${isVisual ? `<img src="${escapeHtml(a.thumb_url || `/api/media/${a.id}/thumb`)}" alt="" />` : "<span>♪</span>"}
        <span class="att-tag">${escapeHtml(tag)}</span>
        <span>${escapeHtml(a.filename)}</span>
        ${isVisual ? `<button type="button" class="composer-att-sync${isSynced ? " active" : ""}" title="${isSynced ? "Aspect ratio synced to this reference" : "Sync output aspect ratio to this reference"}">${SVG_SYNC_AR}</button>` : ""}
        <button class="att-pin-btn inline-ico-btn" title="Pin this reference back into the active tray">${SVG_PLUS}Pin</button>
      `;
      const syncBtn = chip.querySelector(".composer-att-sync");
      const imgThumb = chip.querySelector("img");
      if (syncBtn) syncBtn.addEventListener("click", () => syncAspectToAttachment(a, imgThumb));
      chip.querySelector(".att-pin-btn").addEventListener("click", () => pinAttachmentToTray(a));
      attWrap.appendChild(chip);
    }
    el.appendChild(attWrap);
  }
  const txt = document.createElement("div");
  txt.textContent = text || "(Reference media attached)";
  el.appendChild(txt);
  const subjHtml = messageSubjectsHtml(m.h3_meta);
  if (subjHtml) el.insertAdjacentHTML("beforeend", subjHtml);
  return el;
}

// One assistant prompt card (badges, prompt, toolbar). Render cards go in its [data-previews] host,
// or a sequence run's contact sheet takes them.
function renderAssistantEl(m, lastAssistantId) {
  const meta = m.h3_meta || {};
  const metrics = m.metrics || {};
  const mode = meta.mode || state.mode;
  const isImagePromptCard = meta.modality === "image"
    || String(mode || "").toUpperCase().startsWith("KREA2")
    || String(mode || "").toUpperCase().startsWith("H3_IMG");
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
  const secondBadge = isImagePromptCard
    ? (meta.edit_profile && meta.edit_profile !== "none" ? `<span class="h3-badge">${escapeHtml(meta.edit_profile)}</span>` : "")
    : `<span class="h3-badge">${escapeHtml(dur)}s · ${cardSnapped.frames}f</span>`;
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
      ${secondBadge}
      <span class="h3-badge">${escapeHtml(ar)}</span>
      ${m.attachments?.length ? `<span class="h3-badge">${m.attachments.length} ref(s)</span>` : ""}
      ${isEdited ? `<span class="edited-badge">Edited</span>` : ""}
    </div>
    ${isImagePromptCard ? "" : messageSubjectsHtml(meta, { reply: true })}
    <div class="prompt-wrap">
      <div class="prompt-box${promptCollapsed ? " is-collapsed" : ""}" data-prompt-box>${escapeHtml(promptBody)}</div>
      ${showPromptToggle ? `<button type="button" class="prompt-collapse-btn" data-act="toggle-prompt">${promptCollapsed ? "Expand prompt ▾" : "Collapse ▴"}</button>` : ""}
    </div>
    ${meta.notes?.length && !isEdited ? `<div class="prompt-notes" role="note">⚠ ${meta.notes.map(escapeHtml).join("<br>⚠ ")}</div>` : ""}
    <div class="msg-toolbar">
      <span class="metrics-span">
        <span>◎ ${(metrics.total_tokens || metrics.completion_tokens || 0).toLocaleString()} tokens</span>
        <span>⏱ ${metrics.elapsed_s || 0}s</span>
        <span title="${metrics.decode_tok_per_s ? `Generation ${metrics.decode_tok_per_s} t/s · prompt ${metrics.prefill_tokens ?? "?"} tok at ${metrics.prefill_tok_per_s ?? "?"} t/s (wall-clock average ${metrics.tok_per_s || 0} t/s)` : "Wall-clock average"}">⚡ ${metrics.decode_tok_per_s || metrics.tok_per_s || 0} t/s</span>
        ${metrics.draft_tokens ? `<span title="Speculative decoding: ${metrics.draft_accepted}/${metrics.draft_tokens} drafted tokens accepted">⇉ ${Math.round((metrics.draft_accept_rate || 0) * 100)}% drafts</span>` : ""}
      </span>
      <button class="tool-btn" data-act="copy" title="Copy prompt">⧉</button>
      <button class="tool-btn" data-act="edit" title="Toggle inline prompt edit">✎</button>
      ${isEdited ? `<button class="tool-btn btn-revert-prompt" data-act="revert" title="Revert to original LLM prompt">↺</button>` : ""}
      <button class="tool-btn" data-act="branch" title="Branch conversation from here">⑂</button>
      <button class="tool-btn" data-act="delete" title="Delete message" aria-label="Delete message"><svg class="ui-ico" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg></button>
      <label class="card-dur-pill${isImagePromptCard ? " hidden" : ""}" title="Custom duration in seconds (snapped to MiniMax H3 17k+5 @ 24fps)">
        <input type="number" class="card-dur-input" data-act="dur-input" min="0.5" max="${H3_MAX_SECONDS}" step="0.5" value="${escapeHtml(dur)}" />
        <span>s</span>
        <span class="card-dur-frames" data-dur-frames>${cardSnapped.frames}f</span>
      </label>
      <button class="status-pill ${activeJob ? "running" : ""}" data-act="create" data-prompt-id="${escapeHtml(activeJob?.prompt_id || "")}" title="${activeJob ? "Click to stop active generation" : (isImagePromptCard ? "Render image from this prompt" : "Render video from this prompt")}">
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
    if (!confirm("Delete this message? Rendered files stay in Output.")) return;
    await api(`/api/messages/${m.id}`, { method: "DELETE" });
    await selectConversation(state.activeConvId);
  });
  const cardDurInput = el.querySelector('[data-act="dur-input"]');
  const cardFramesEl = el.querySelector("[data-dur-frames]");
  cardDurInput.addEventListener("input", () => {
    const parsed = parseFloat(cardDurInput.value);
    if (!Number.isNaN(parsed) && parsed > 0) {
      meta.duration = Math.max(0.5, Math.min(H3_MAX_SECONDS, parsed));
      const sn = snapH3Duration(meta.duration, state.h3SnapMode);
      cardFramesEl.textContent = `${sn.frames}f`;
    }
  });
  cardDurInput.addEventListener("change", async () => {
    const parsed = parseFloat(cardDurInput.value);
    if (!Number.isNaN(parsed) && parsed > 0) {
      meta.duration = Math.max(0.5, Math.min(H3_MAX_SECONDS, parsed));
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
      await cancelActiveGeneration("render");
      return;
    }
    const isImageMod = state.activeModality === "image";
    const curStack = getCurrentActiveStack();
    const activeAdapter = isImageMod ? getActiveImageAdapter() : "minimax_h3";
    const cardAtts = (m.attachments && m.attachments.length)
      ? m.attachments
      : ((mode !== "T2VA" && mode !== "KREA2_T2I" && mode !== "H3_IMG_T2I") ? state.attachments : []);
    const durVal = parseFloat(cardDurInput.value) || Number(meta.duration || dur);
    await triggerGenerate({
      modality: state.activeModality,
      adapter: activeAdapter,
      stack_id: curStack?.id || (isImageMod ? state.activeImageStackId : state.activeVideoStackId),
      prompt: pbox.textContent.trim(),
      mode: mapModeToActiveStack(meta.mode || mode, cardAtts),
      edit_profile: isImageMod && activeAdapter === "krea2_turbo_kredit"
        ? (meta.edit_profile && meta.edit_profile !== "none" ? meta.edit_profile : state.krea2.edit_profile)
        : undefined,
      duration: durVal,
      aspect_ratio: state.aspectRatio,
      message_id: m.id,
      attachment_ids: cardAtts.map((a) => a.id),
      batch_count: state.batchByMsg.get(m.id) || 1,
      ...subjectsForRender(meta),
    });
  });
  return { el, msgJobs };
}

function previewCardsFor(msgJobs) {
  return msgJobs.flatMap((j) => (j.status === "done" && (j.outputs || []).length > 1
    ? j.outputs.map((out) => createPreviewCardEl(j, out))
    : [createPreviewCardEl(j)]));
}

const videoOutputOf = (job) => (job?.outputs || []).find((o) => /\.(mp4|webm|mkv|mov)$/i.test(o.rel_path || ""));

// Newest finished clip of each written item, in sequence order (items without one are skipped).
function sequenceClipPaths(assistants) {
  return assistants.map((m) => {
    const done = state.jobs.filter((j) => j.message_id === m.id && j.status === "done" && videoOutputOf(j));
    done.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    return videoOutputOf(done[0])?.rel_path;
  }).filter(Boolean);
}

// Join a video sequence's clips into one MP4 and keep it on the run's last prompt (h3_meta.sequence_cut).
async function joinSequenceClips(relPaths, assistant) {
  const data = await api("/api/media/concat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips: relPaths.map((rel_path) => ({ rel_path })), name: "sequence" }),
  });
  const shown = state.messages.find((m) => m.id === assistant.id);
  const msg = shown || assistant;
  // PATCH replaces h3_meta whole: without the prompt's own meta in hand, writing would wipe it.
  if (msg.h3_meta && typeof msg.h3_meta === "object") {
    msg.h3_meta = { ...msg.h3_meta, sequence_cut: data.output };
    await api(`/api/messages/${msg.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ h3_meta: msg.h3_meta }),
    });
  }
  if (shown) renderChat();
  return data.output;
}

// A sequence run as one turn: the request once, a contact sheet of every render in order (plus the
// joined cut for video), and the per-item prompt cards folded underneath.
function renderSequenceRun(run, lastAssistantId) {
  const userEl = renderUserMessageEl(run.items[0].user, run.request);
  userEl.insertAdjacentHTML("beforeend", `<div class="seq-user-tag">${run.total}-${escapeHtml(run.noun)} sequence</div>`);
  const written = run.items.filter((it) => it.assistant);
  if (!written.length) return [userEl];

  const lastAssistant = written[written.length - 1].assistant;
  const lastMeta = lastAssistant.h3_meta || {};
  const isVideo = run.noun === "clip";
  const clipPaths = isVideo ? sequenceClipPaths(written.map((it) => it.assistant)) : [];
  const cut = lastMeta.sequence_cut;
  const key = `seq:${run.items[0].user.id}`;
  const turn = document.createElement("div");
  turn.className = "msg-assistant seq-turn";
  turn.innerHTML = `
    <div class="h3-header-badges">
      <span class="h3-badge h3-badge-mode">${escapeHtml(lastMeta.mode || state.mode)}</span>
      <span class="h3-badge">${escapeHtml(lastMeta.aspect_ratio || state.aspectRatio)}</span>
      ${written.length < run.total ? `<span class="h3-badge">${written.length} of ${run.total} written</span>` : ""}
      ${clipPaths.length >= 2 ? `<button type="button" class="mini-action seq-join" title="Join the finished clips, in order, into one video">${cut ? "Join again" : "Join clips"}</button>` : ""}
    </div>
    ${cut ? `
      <figure class="seq-cut">
        <video src="${escapeHtml(cut.url)}" controls preload="metadata" playsinline></video>
        <figcaption>
          <span>Full sequence</span>
          <button type="button" class="preview-mini-ico seq-cut-timeline" title="Add to timeline" aria-label="Add to timeline">${SVG_ADD_TO_TIMELINE}</button>
          <a class="preview-mini-ico" href="${escapeHtml(cut.url)}" download="${escapeHtml(cut.filename)}" title="Download" aria-label="Download">⬇</a>
        </figcaption>
      </figure>` : ""}
    <div class="seq-sheet"></div>
    <details class="seq-prompts"${state.cardOpenOverrides.get(key)?.prompts ? " open" : ""}>
      <summary>${written.length === 1 ? "1 prompt" : `${written.length} prompts`}</summary>
      <div class="seq-prompt-list"></div>
    </details>
  `;
  const sheet = turn.querySelector(".seq-sheet");
  const list = turn.querySelector(".seq-prompt-list");
  const details = turn.querySelector(".seq-prompts");
  details.addEventListener("toggle", () => state.cardOpenOverrides.set(key, { prompts: details.open }));
  for (const it of written) {
    const { el, msgJobs } = renderAssistantEl(it.assistant, lastAssistantId);
    list.appendChild(el);
    const meta = it.assistant.h3_meta || {};
    const tile = document.createElement("figure");
    tile.className = "seq-tile";
    tile.innerHTML = `
      <div class="seq-tile-media"></div>
      <figcaption>
        <span class="seq-tile-num">${it.index}</span>
        <button type="button" class="seq-tile-text" title="Show this prompt">${escapeHtml(meta.enhanced_prompt || it.assistant.content || "")}</button>
      </figcaption>`;
    const media = tile.querySelector(".seq-tile-media");
    const cards = previewCardsFor(msgJobs);
    if (cards.length) {
      media.append(...cards);
    } else if (state.sequenceRun) {
      // Mid-run: images render once every prompt is written, so a manual Create here would swap the GPU early.
      media.innerHTML = `<div class="seq-tile-empty"><span>Renders after writing</span></div>`;
    } else {
      media.innerHTML = `<div class="seq-tile-empty"><span>Not rendered</span><button type="button" class="mini-action">✦ Create</button></div>`;
      media.querySelector("button").addEventListener("click", () => el.querySelector('[data-act="create"]').click());
    }
    tile.querySelector(".seq-tile-text").addEventListener("click", () => {
      details.open = true;
      el.scrollIntoView({ block: "center" });
    });
    sheet.appendChild(tile);
  }
  turn.querySelector(".seq-cut-timeline")?.addEventListener("click", () => timeline.add(cut));
  const joinBtn = turn.querySelector(".seq-join");
  joinBtn?.addEventListener("click", async () => {
    joinBtn.disabled = true;
    joinBtn.textContent = "Joining…";
    try {
      await joinSequenceClips(clipPaths, lastAssistant);
    } catch (err) {
      toast(`Could not join the clips: ${err.message || err}`, { tone: "error" });
      joinBtn.disabled = false;
      joinBtn.textContent = cut ? "Join again" : "Join clips";
    }
  });
  return [userEl, turn];
}

function renderChat() {
  const thread = $("chat-thread");
  thread.innerHTML = "";
  if (!state.messages.length) {
    renderEmptyChat(thread);
    return;
  }

  const lastAssistant = [...state.messages].reverse().find((m) => m.role === "assistant");
  const lastAssistantId = lastAssistant ? lastAssistant.id : null;

  for (const item of groupSequenceTurns(state.messages)) {
    if (item.run) {
      thread.append(...renderSequenceRun(item, lastAssistantId));
      continue;
    }
    if (item.role === "user") {
      thread.appendChild(renderUserMessageEl(item));
      continue;
    }
    const { el, msgJobs } = renderAssistantEl(item, lastAssistantId);
    el.querySelector("[data-previews]").append(...previewCardsFor(msgJobs));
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
  if (state.attachments.length && state.activeModality !== "image" && state.mode === "T2VA") {
    state.mode = "REF2VA";
    $("pipe-mode").value = "REF2VA";
    scheduleAutoSave(true);
  }
  syncModalityUI();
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

async function stageImageForKrea2Edit(relPath) {
  const data = await api("/api/media/from-output", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: relPath }),
  });
  if (data.attachment) {
    const activeAdapter = getActiveImageAdapter();
    state.krea2.bypass_edit = false;
    setModality("image", { persist: true });
    state.attachments = [{
      ...data.attachment,
      url: data.attachment.url || `/api/media/${data.attachment.id}`,
      thumb_url: data.attachment.thumb_url || `/api/media/${data.attachment.id}/thumb`,
    }];
    if (activeAdapter === "minimax_h3_image") {
      state.h3_image.mode = state.h3_image.mode === "H3_IMG_I2I" ? "H3_IMG_I2I" : "H3_IMG_REF";
    }
    syncModalityUI();
    renderAttachments();
    await syncConversationMeta({
      ref_attachments: state.attachments,
      h3_mode: activeAdapter === "minimax_h3_image" ? state.h3_image.mode : "KREA2_EDIT",
    });
    switchTab("chat");
  }
}

async function stageImageForRef(relPath) {
  const data = await api("/api/media/from-output", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: relPath }),
  });
  if (data.attachment) {
    if (state.activeModality === "image") {
      if (getActiveImageAdapter() === "krea2_turbo_kredit") {
        state.krea2.bypass_edit = false;
      } else if (state.h3_image.mode === "H3_IMG_T2I") {
        state.h3_image.mode = "H3_IMG_REF";
      }
      if (!state.attachments.some((a) => a.id === data.attachment.id)) {
        state.attachments.push({
          ...data.attachment,
          url: data.attachment.url || `/api/media/${data.attachment.id}`,
          thumb_url: data.attachment.thumb_url || `/api/media/${data.attachment.id}/thumb`,
        });
      }
      syncModalityUI();
      renderAttachments();
      await syncConversationMeta({ ref_attachments: state.attachments });
    } else {
      pinAttachmentToTray(data.attachment);
    }
    switchTab("chat");
  }
}

async function stageImageForVideoH3(relPath, targetMode = "REF2VA", slot = "first") {
  const data = await api("/api/media/from-output", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rel_path: relPath }),
  });
  if (data.attachment) {
    const att = {
      ...data.attachment,
      url: data.attachment.url || `/api/media/${data.attachment.id}`,
      thumb_url: data.attachment.thumb_url || `/api/media/${data.attachment.id}/thumb`,
    };
    let nextMode = targetMode;
    if (targetMode === "I2VA") {
      // Frame anchors: keep the existing first/last frame, replace the chosen slot.
      const prevMode = normalizeVideoMode(state.mode, state.attachments.length > 0);
      const imgs = state.attachments.filter((a) => a.kind === "image");
      let first = prevMode === "I2VA" ? (imgs[0] || null) : null;
      let last = prevMode === "I2VA" ? (imgs[1] || null) : (prevMode === "L2VA" ? (imgs[0] || null) : null);
      if (slot === "last") last = att;
      else first = att;
      state.attachments = [first, last].filter(Boolean);
      nextMode = first ? "I2VA" : "L2VA";
    } else if (!state.attachments.some((a) => a.id === att.id)) {
      state.attachments.push(att);
    }
    state.mode = nextMode;
    if ($("pipe-mode")) $("pipe-mode").value = nextMode;
    setModality("video", { persist: true });
    syncModalityUI();
    renderAttachments();
    await syncConversationMeta({ ref_attachments: state.attachments, h3_mode: nextMode });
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
  const busy = state.chatStreaming || !!state.sequenceRun; // Stop stays up between sequence turns
  sendBtn.classList.toggle("streaming", busy);
  sendBtn.textContent = busy ? "■" : "↑";
  sendBtn.title = busy
    ? "Stop active LLM generation"
    : "Chat with active LLM to form an official MiniMax H3 prompt";
}

// scope: "chat" = stop the streaming LLM turn only; "render" = stop ComfyUI jobs only;
// "all" = both (global stop). A render's Stop must not end a chat turn that is running.
async function cancelActiveGeneration(scope = "all") {
  if (scope !== "render" && state.chatAbortController) {
    try { state.chatAbortController.abort(); } catch {}
  }
  try {
    await api("/api/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope }),
    });
  } catch (err) {
    console.warn("Cancel request failed:", err);
  }
}

// Queue the render of a written turn ({ message, meta, fallbackMode }) with the live stack settings;
// `extra` overrides individual request fields.
function generateFromTurn({ message, meta, fallbackMode }, extra = {}) {
  const atts = message.attachments?.length ? message.attachments : state.attachments;
  const mod = state.activeModality;
  const adapter = mod === "image" ? getActiveImageAdapter() : "minimax_h3";
  return triggerGenerate({
    modality: mod,
    adapter,
    stack_id: getCurrentActiveStack()?.id || (mod === "image" ? state.activeImageStackId : state.activeVideoStackId),
    prompt: meta.enhanced_prompt || message.content || "",
    mode: mapModeToActiveStack(meta.mode || fallbackMode, atts),
    edit_profile: mod === "image" && adapter === "krea2_turbo_kredit"
      ? (meta.edit_profile && meta.edit_profile !== "none" ? meta.edit_profile : state.krea2.edit_profile)
      : undefined,
    duration: Number(meta.duration || state.duration),
    aspect_ratio: state.aspectRatio,
    message_id: message.id,
    attachment_ids: atts.map((a) => a.id),
    ...subjectsForRender(meta),
    ...extra,
  });
}

function composerSubmit(autoGenerate) {
  if (state.sequenceRun) return;
  const text = $("composer-input").value.trim();
  if (state.sequenceMode && text) return sendSequence(text, autoGenerate);
  return sendChatMessage({ autoGenerate });
}

// Writer contract per preset slot: [default, Sequence contract]. The Sequence toggle swaps every
// slot to its sequence contract and gives the previous ones back when turned off.
const SEQUENCE_CONTRACTS = {
  video: ["auto_official", "video_sequence"],
  krea2: ["krea2_auto", "krea2_sequence"],
  h3_image: ["h3_img_auto", "h3_img_sequence"],
  moss_image: ["moss_auto", "moss_sequence"],
};

function setSequenceMode(on) {
  const prev = state.presetsBeforeSequence || {};
  for (const [slot, [auto, seq]] of Object.entries(SEQUENCE_CONTRACTS)) {
    const cur = slot === "video" ? state.promptPreset : state[slot].prompt_preset;
    if (on && cur !== seq) prev[slot] = cur;
    if (!on && cur !== seq) continue; // a slot already moved off its sequence contract keeps that pick
    const next = on ? seq : (prev[slot] || auto);
    if (slot === "video") state.promptPreset = next;
    else state[slot].prompt_preset = next;
  }
  state.presetsBeforeSequence = prev;
  syncModalityUI(); // re-derives the toggle from the contract now shown
  $("preset-select").dispatchEvent(new Event("change")); // persist + tag the conversation, as a pick would
}

// The Sequence toggle mirrors the active writer's contract, so a saved or hand-picked
// Sequence contract lights it and any other contract turns it off.
function syncSequenceToggle() {
  const shown = $("preset-select")?.value;
  state.sequenceMode = Object.values(SEQUENCE_CONTRACTS).some(([, seq]) => seq === shown);
  $("btn-sequence")?.setAttribute("aria-pressed", String(state.sequenceMode));
}

// Wait for a render to finish: the finished job, or null if it failed, was cancelled or the run stopped.
async function waitForJob(job, run) {
  if (!job?.id) return null;
  let cur = job;
  while (!["done", "error", "cancelled"].includes(cur.status)) {
    if (run.stopped) return null;
    await new Promise((r) => setTimeout(r, 1000));
    cur = state.jobs.find((j) => j.id === job.id) || cur;
  }
  return cur.status === "done" ? cur : null;
}

// Wait for a clip's render, then extract its last frame as an image attachment (null if it failed or
// the sequence was stopped).
async function lastFrameOf(job, run) {
  const out = videoOutputOf(await waitForJob(job, run));
  if (!out) return null;
  try {
    const data = await api("/api/media/last-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: out.rel_path }),
    });
    return data.attachment || null;
  } catch (err) {
    toast(`Video sequence stopped: could not grab the last frame (${err.message || err}).`, { tone: "error" });
    return null;
  }
}

// Edit Sequence renders: Identity V1.2 at neutral boost, and the source's tone so a render-of-a-render
// does not burn.
const ANCHORED_RENDER = { edit_profile: "identity_v1_2", ref_boost: 1.0, color_match: 1.0, bypass_edit: false };

// Render a written Krea 2 image turn and stage its result as the Identity Edit reference for the rest of
// the run (null if the render failed or the run stopped).
async function identityAnchorOf(turn, run) {
  const jobs = await generateFromTurn(turn);
  const done = await waitForJob(jobs?.[0], run);
  const out = (done?.outputs || []).find((o) => /\.(png|jpe?g|webp)$/i.test(o.rel_path || ""));
  if (!out) {
    if (!run.stopped) toast("Sequence stopped: image 1 did not render, so there is no reference for the rest.", { tone: "error" });
    return null;
  }
  try {
    const { attachment: att } = await api("/api/media/from-output", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: out.rel_path }),
    });
    return att ? { ...att, url: att.url || `/api/media/${att.id}`, thumb_url: att.thumb_url || `/api/media/${att.id}/thumb` } : null;
  } catch (err) {
    toast(`Sequence stopped: could not use image 1 as the reference (${err.message || err}).`, { tone: "error" });
    return null;
  }
}

// Smart sequence: one writer turn per item, each seeing the earlier ones in history.
// Images: every prompt first, then every render, so the GPU swaps LLM -> diffusion once.
// Krea 2 Edit Sequence: image 1 renders first and every later image is edited from it, so one person
// carries through the set.
// Video + Create: each clip renders before the next is written, the next opens on its last frame, and
// once the last clip is done they are joined into one video.
async function sendSequence(text, autoGenerate) {
  const total = parseSequenceCount(text);
  if (!total) {
    toast(`Sequence is on: say how many in the prompt, e.g. "10 images of a photoshoot…" (2–${SEQUENCE_MAX}).`);
    return;
  }
  const run = (state.sequenceRun = { stopped: false });
  const chain = autoGenerate && state.activeModality === "video";
  const baseAtts = state.attachments.slice();
  const baseMode = state.mode;
  // Reference media and subjects stay on every clip; first/last-frame anchors give way to the new frame.
  const keepRefs = normalizeVideoMode(baseMode, baseAtts.length > 0) === "REF2VA" || state.subjectIds.length > 0;
  // Edit Sequence needs an empty tray: references of your own already anchor every image.
  const editSequence = autoGenerate && state.activeModality === "image" && state.krea2.edit_sequence
    && getActiveImageAdapter() === "krea2_turbo_kredit" && !baseAtts.some((a) => a.kind === "image");
  const baseKrea2 = { bypass_edit: state.krea2.bypass_edit, edit_profile: state.krea2.edit_profile };
  const turns = [];
  let frame = null;
  let anchorTurn = null; // image 1, already rendered as the anchor
  let lastClipJob = null;
  let swapped = false;
  try {
    for (let index = 1; index <= total && !run.stopped; index++) {
      if (frame) {
        state.attachments = keepRefs ? [...baseAtts, frame] : [frame];
        state.mode = keepRefs ? "REF2VA" : "I2VA";
        swapped = true;
        renderAttachments();
      }
      const turn = await sendChatMessage({
        text,
        sequence: { index, total, continues: !!(frame || anchorTurn) },
      });
      if (!turn) break;
      turns.push(turn);
      if (editSequence && index === 1) {
        if (getActiveImageStack()?.readiness?.edit_lora_status?.identity_v1_2?.present === false) {
          toast("Edit Sequence needs the Krea 2 Identity Edit V1.2 LoRA, which is not installed, so each image is written on its own. Install it from Models → Curated Recipes.");
        } else {
          const anchor = await identityAnchorOf(turn, run);
          if (!anchor) break;
          anchorTurn = turn;
          state.attachments = [anchor];
          Object.assign(state.krea2, { bypass_edit: false, edit_profile: ANCHORED_RENDER.edit_profile });
          swapped = true;
          renderAttachments();
        }
      }
      if (!chain) continue;
      const jobs = await generateFromTurn(turn);
      lastClipJob = jobs?.[0];
      if (index === total) break;
      frame = await lastFrameOf(lastClipJob, run);
      if (!frame) break;
    }
    if (chain && turns.length === total && await waitForJob(lastClipJob, run)) {
      const paths = sequenceClipPaths(turns.map((t) => t.message));
      if (paths.length === total) {
        await joinSequenceClips(paths, turns[total - 1].message)
          .catch((err) => toast(`The clips rendered, but joining them failed: ${err.message || err}`, { tone: "error" }));
      }
    }
    // A stopped or failed image sequence renders nothing; its written turns keep their own render buttons.
    // Queued inside the run so anchored images render with Identity Edit on, whatever the composer had.
    if (autoGenerate && !chain && turns.length === total) {
      for (const turn of turns) {
        if (run.stopped) break;
        if (turn !== anchorTurn) await generateFromTurn(turn, anchorTurn ? ANCHORED_RENDER : {});
      }
    }
  } finally {
    state.sequenceRun = null;
    setChatStreamingUI(state.chatStreaming);
    if (!state.chatStreaming && state.messages.length) renderChat(); // placeholders drop their mid-run wording
    if (swapped) {
      state.attachments = baseAtts;
      state.mode = baseMode;
      Object.assign(state.krea2, baseKrea2);
      syncModalityUI(); // the edit-profile picker follows the restored tray
      renderAttachments();
      await syncConversationMeta({ ref_attachments: baseAtts, h3_mode: baseMode });
    }
  }
}

async function sendChatMessage({ autoGenerate = false, text: sequenceText, sequence } = {}) {
  if (state.chatStreaming) return null;
  const input = $("composer-input");
  const text = sequenceText ?? input.value.trim();
  const pickedSubjects = state.activeModality === "image" ? [] : state.subjectIds.slice();
  if (!text && !state.attachments.length && !pickedSubjects.length) {
    if (autoGenerate) {
      const lastAssistant = [...state.messages].reverse().find((m) => m.role === "assistant");
      if (lastAssistant) {
        await generateFromTurn({ message: lastAssistant, meta: lastAssistant.h3_meta || {}, fallbackMode: state.mode });
      }
    }
    return;
  }
  input.value = "";
  autoResizeComposer();
  composerMentions?.hide();
  const abortCtrl = new AbortController();
  state.chatAbortController = abortCtrl;
  state.pendingChatRender = false;
  setChatStreamingUI(true);

  const isImageMod = state.activeModality === "image";
  const imgAdapter = isImageMod ? getActiveImageAdapter() : "minimax_h3";
  const isH3Img = isImageMod && imgAdapter === "minimax_h3_image";
  const attIds = state.attachments.map((a) => a.id);
  const effectiveMode = isImageMod
    ? getEffectiveImageMode()
    : normalizeVideoMode(state.mode, state.attachments.length > 0);
  const payload = {
    conversation_id: state.activeConvId,
    message: text,
    modality: state.activeModality,
    adapter: isImageMod ? imgAdapter : "minimax_h3",
    stack_id: isImageMod ? state.activeImageStackId : state.activeVideoStackId,
    edit_profile: state.krea2.edit_profile || "identity_v2_restage",
    attachment_ids: attIds,
    attachment_trims: Object.fromEntries(
      state.attachments
        .filter((a) => a.kind === "video" && a.trim_end != null)
        .map((a) => [a.id, [Number(a.trim_start) || 0, Number(a.trim_end)]])
    ),
    preset: isH3Img
      ? (state.h3_image.prompt_preset || "h3_img_auto")
      : (isImageMod && imgAdapter === "moss_image"
        ? (state.moss_image.prompt_preset || "moss_auto")
        : (isImageMod ? (state.krea2.prompt_preset || "krea2_auto") : normalizeVideoPreset(state.promptPreset))),
    mode: effectiveMode,
    duration: state.duration,
    aspect_ratio: state.aspectRatio,
    megapixels: isH3Img ? state.h3_image.megapixels : (isImageMod && imgAdapter === "moss_image" ? state.moss_image.megapixels : (isImageMod ? state.krea2.megapixels : state.megapixels)),
    steps: isH3Img ? state.h3_image.steps : (isImageMod && imgAdapter === "moss_image" ? state.moss_image.steps : (isImageMod ? state.krea2.steps : state.steps)),
    h3_snap_mode: state.h3SnapMode || "nearest",
    use_video_audio: !!state.useVideoAudio,
  };
  if (!isImageMod) payload.subject_ids = pickedSubjects;
  if (sequence) payload.sequence = sequence;

  const thread = $("chat-thread");
  const empty = thread.querySelector(".empty-state");
  if (empty) empty.remove();

  const userEl = document.createElement("div");
  userEl.className = "msg-user";
  userEl.textContent = text || (state.attachments.length
    ? `(Analyze ${state.attachments.length} reference file(s))`
    : `(Analyze ${pickedSubjects.length} saved subject(s))`);
  if (!(sequence?.index > 1)) thread.appendChild(userEl); // a run shows its request once

  const liveEl = document.createElement("div");
  liveEl.className = "msg-assistant is-streaming";
  const startReasonOpen = state.chatDisplayMode !== "collapsed";
  liveEl.innerHTML = `
    <div class="stream-header">
      <div class="stream-header-left">
        <span class="stream-pulse-dot" data-stream-dot></span>
        ${sequence ? `<span class="h3-badge">${sequence.index} of ${sequence.total}</span>` : ""}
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
          if (!sequence) userEl.textContent = ev.message?.content || userEl.textContent; // keep a run's request untagged
          // Keep state.attachments pinned in the Reference Media Tray across turns!
          // Subjects (picked + @mentioned) stay with the conversation the same way.
          if (!isImageMod) setSubjectIds(ev.message?.h3_meta?.subject_ids || [], { persist: false });
        } else if (ev.type === "status") {
          statusEl.textContent = ev.message || "";
        } else if (ev.type === "vision_prepared") {
          const labels = (ev.media || []).map((x) => x.label).join(", ");
          if (labels) statusEl.textContent = `Vision encoded: ${labels}`;
          if (ev.warning) toast(ev.warning, { ms: 10000 });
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
          statusEl.style.color = "var(--text-dim)";
          contentEl.classList.remove("hidden");
          if (!contentEl.textContent.trim()) {
            contentEl.textContent = "(Generation stopped before completion)";
          }
        } else if (ev.type === "error") {
          streamError = ev.error || "Unknown LLM error";
          phaseEl.textContent = "Error";
          statusEl.textContent = `Error: ${streamError}`;
          statusEl.style.color = "var(--red-text)";
          contentEl.classList.remove("hidden");
          contentEl.textContent = `Chat error: ${streamError}`;
          contentEl.style.borderColor = "var(--red-border)";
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
      statusEl.style.color = "var(--text-dim)";
      contentEl.classList.remove("hidden");
      if (!contentEl.textContent.trim()) {
        contentEl.textContent = "(Generation stopped before completion)";
      }
    } else {
      streamError = err.message || String(err);
      phaseEl.textContent = "Error";
      statusEl.textContent = `Error: ${streamError}`;
      statusEl.style.color = "var(--red-text)";
      contentEl.classList.remove("hidden");
      contentEl.textContent = `Chat error: ${streamError}`;
      contentEl.style.borderColor = "var(--red-border)";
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
    // The mode toggles are user-owned: never copy a turn's mode back into them (a change
    // made while the turn was streaming must carry into the next turn).
    // A failed refresh/re-render must never swallow the auto-render that follows.
    try {
      await refreshConversations();
      await selectConversation(state.activeConvId);
    } catch (err) {
      console.error("Post-turn refresh failed:", err);
    }
    const msg = assistantEvent?.message;
    const turn = msg ? { message: msg, meta: assistantEvent.parsed || msg.h3_meta || {}, fallbackMode: effectiveMode } : null;
    if (autoGenerate && turn) await generateFromTurn(turn);
    return turn;
  } else if (state.activeConvId && (streamCancelled || state.pendingChatRender)) {
    state.pendingChatRender = false;
    await refreshConversations().catch(() => {});
    if (!streamCancelled) {
      renderChat();
    }
  }
  return null;
}

function buildWorkflowRequestBody(overrides = {}) {
  const rawMode = String(overrides.mode || "").toUpperCase();
  const explicitMod = overrides.modality ? String(overrides.modality).toLowerCase() : "";
  const isImage = explicitMod === "image"
    ? true
    : (explicitMod === "video"
      ? false
      : (rawMode.startsWith("KREA2") || rawMode.startsWith("H3_IMG") || rawMode.startsWith("MOSS") || state.activeModality === "image"));
  if (isImage) {
    let stack = (overrides.stack_id ? (state.stacks || []).find((s) => s.id === overrides.stack_id) : null)
      || getActiveImageStack();
    const explicitAdapter = overrides.adapter ? String(overrides.adapter) : "";
    const requestedAdapter = explicitAdapter
      || stack?.adapter
      || (rawMode.startsWith("MOSS") ? "moss_image" : rawMode.startsWith("H3_IMG") ? "minimax_h3_image" : "krea2_turbo_kredit");
    if (requestedAdapter && stack?.adapter !== requestedAdapter) {
      stack = (state.stacks || []).find((s) => s.adapter === requestedAdapter) || stack;
    }
    const activeAdapter = explicitAdapter || stack?.adapter || requestedAdapter || "krea2_turbo_kredit";
    const comps = stack?.components || {};
    const loader = stack?.loader || {};
    const defs = stack?.defaults || {};

    if (activeAdapter === "moss_image") {
      const moss = state.moss_image;
      const rawPrompt = overrides.prompt ?? $("composer-input").value.trim();
      // Sampling aspect/MP always wins over the BBOX draft dims (background is
      // only a placement reference): rescale boxes into the effective canvas.
      const effectiveAr = overrides.aspect_ratio || state.aspectRatio || moss.aspect_ratio || "2:3";
      let bbox = null;
      if (overrides.bbox?.boxes?.length) {
        bbox = structuredClone(overrides.bbox);
        const dims = mossSamplingCanvasDims(effectiveAr, overrides.megapixels ?? null);
        remapBoxes(bbox.boxes, bbox.width, bbox.height, dims.width, dims.height);
        bbox.width = dims.width;
        bbox.height = dims.height;
      } else if (moss.bbox?.boxes?.length) {
        rescaleAppliedMossBbox(effectiveAr, overrides.megapixels ?? null);
        bbox = moss.bbox;
      }
      return {
        modality: "image",
        adapter: "moss_image",
        stack_id: stack?.id || state.activeImageStackId,
        conversation_id: state.activeConvId,
        message_id: overrides.message_id || "",
        prompt: bbox ? compileLayoutPrompt(rawPrompt, bbox) : rawPrompt,
        mode: "MOSS_T2I",
        aspect_ratio: effectiveAr,
        megapixels: Number(overrides.megapixels ?? moss.megapixels ?? 1.0),
        width: overrides.width ?? bbox?.width ?? null,
        height: overrides.height ?? bbox?.height ?? null,
        steps: Number(overrides.steps ?? moss.steps ?? 8),
        seed: overrides.seed !== undefined ? overrides.seed : state.seed,
        batch_count: Number(overrides.batch_count ?? overrides.batch_size ?? moss.batch_size ?? 1),
        sampler_name: moss.sampler_name || "lcm",
        scheduler: moss.scheduler || "simple",
        unet_name: comps.unet || "",
        unet_weight_dtype: loader.unet_weight_dtype || "default",
        compute_dtype: loader.compute_dtype || "bf16",
        enable_fp16_accumulation: loader.enable_fp16_accumulation !== false,
        clip_name: comps.clip || "",
        clip_device: loader.clip_device || "default",
        vae_name: comps.vae || "",
        loras: getActiveLoras(stack),
        lora_quantized_layers: state.loraQuantizedLayers,
        attachment_ids: overrides.attachment_ids ?? state.attachments.map((x) => x.id),
      };
    }

    if (activeAdapter === "minimax_h3_image") {
      const h3im = state.h3_image;
      const imgLoras = getActiveLoras(stack);
      return {
        modality: "image",
        adapter: "minimax_h3_image",
        stack_id: stack?.id || state.activeImageStackId,
        conversation_id: state.activeConvId,
        message_id: overrides.message_id || "",
        prompt: overrides.prompt ?? $("composer-input").value.trim(),
        mode: overrides.mode || getEffectiveH3ImageMode(),
        aspect_ratio: overrides.aspect_ratio || state.aspectRatio || h3im.aspect_ratio || "16:9",
        megapixels: Number(overrides.megapixels ?? h3im.megapixels ?? 4.0),
        steps: Number(overrides.steps ?? h3im.steps ?? 6),
        seed: overrides.seed !== undefined ? overrides.seed : state.seed,
        batch_count: Number(overrides.batch_count ?? overrides.batch_size ?? h3im.batch_size ?? 1),
        denoise: Number(overrides.denoise ?? h3im.denoise ?? 0.75),
        anchor_ref_latents: overrides.anchor_ref_latents ?? (h3im.anchor_ref_latents !== false),
        match_source_size: overrides.match_source_size ?? !!h3im.match_source_size,
        sampler_name: h3im.sampler_name || "euler",
        scheduler: h3im.scheduler || "simple",
        unet_name: comps.unet || "",
        unet_weight_dtype: loader.unet_weight_dtype || "default",
        compute_dtype: loader.compute_dtype || "bf16",
        enable_fp16_accumulation: loader.enable_fp16_accumulation !== false,
        clip_name: comps.clip || "",
        clip_device: loader.clip_device || "default",
        vae_name: comps.vae || "",
        loras: imgLoras,
        lora_quantized_layers: state.loraQuantizedLayers,
        attachment_ids: overrides.attachment_ids ?? state.attachments.map((x) => x.id),
      };
    }

    const effProfile = overrides.edit_profile || state.krea2.edit_profile || "identity_v2_restage";
    const attIds = overrides.attachment_ids ?? state.attachments.map((x) => x.id);
    const imgCount = state.attachments.filter((x) => x.kind === "image" && attIds.includes(x.id)).length;
    const resolvedBoost = overrides.ref_boost !== undefined
      ? Number(overrides.ref_boost)
      : (state.krea2.ref_boost !== undefined && state.krea2.ref_boost !== null
        ? Number(state.krea2.ref_boost)
        : getKrea2ProfileDefaultBoost(effProfile, imgCount));
    const k2Loras = getActiveLoras(stack);
    return {
      modality: "image",
      adapter: "krea2_turbo_kredit",
      stack_id: stack?.id || state.activeImageStackId,
      conversation_id: state.activeConvId,
      message_id: overrides.message_id || "",
      prompt: overrides.prompt ?? $("composer-input").value.trim(),
      mode: overrides.mode || getEffectiveImageMode(),
      aspect_ratio: overrides.aspect_ratio || state.aspectRatio || state.krea2.aspect_ratio,
      megapixels: Number(overrides.megapixels ?? state.krea2.megapixels ?? 1.0),
      steps: 8,
      seed: overrides.seed !== undefined ? overrides.seed : state.seed,
      batch_size: Number(overrides.batch_size ?? overrides.batch_count ?? state.krea2.batch_size ?? 1),
      sampler_name: "euler",
      scheduler: "simple",
      unet_name: comps.unet || "",
      unet_weight_dtype: loader.unet_weight_dtype || "default",
      compute_dtype: loader.compute_dtype || "bf16",
      enable_fp16_accumulation: loader.enable_fp16_accumulation !== false,
      clip_name: comps.clip || "",
      clip_device: loader.clip_device || "default",
      vae_name: comps.vae || "",
      edit_profile: effProfile,
      edit_loras: comps.edit_loras || {},
      hybrid_strength: Number(state.krea2.hybrid_strength ?? 0.6),
      ref_boost: resolvedBoost,
      ref_boost_first: Number(state.krea2.ref_boost_first ?? 1.0),
      grounding_px: Number(state.krea2.grounding_px ?? 768),
      fit_mode: state.krea2.fit_mode || "fit",
      ref_position: state.krea2.ref_position || "auto (recipe)",
      ref_position_first: state.krea2.ref_position_first || "auto (recipe)",
      bypass_edit: !!(overrides.bypass_edit ?? state.krea2.bypass_edit),
      color_match: Number(overrides.color_match ?? state.krea2.color_match ?? 0),
      loras: k2Loras,
      lora_quantized_layers: state.loraQuantizedLayers,
      attachment_ids: attIds,
    };
  }
  const vStack = (overrides.stack_id ? (state.stacks || []).find((s) => s.id === overrides.stack_id) : null)
    || getActiveVideoStack();
  const vComps = vStack?.components || {};
  const vLoader = vStack?.loader || {};
  const vidAttIds = overrides.attachment_ids ?? state.attachments.map((x) => x.id);
  const vidMode = normalizeVideoMode(overrides.mode || state.mode, vidAttIds.length > 0);
  const a = state.attention;
  const presetBackend = state.bootstrap?.attention_presets?.[state.attentionPreset]?.backend || "curveattn";
  const attentionOverrides = presetBackend === "curveattn"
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
        }
      : {};
  return {
    modality: "video",
    stack_id: vStack?.id || state.activeVideoStackId,
    conversation_id: state.activeConvId,
    message_id: overrides.message_id || "",
    prompt: overrides.prompt ?? $("composer-input").value.trim(),
    mode: vidMode,
    duration: Number(overrides.duration || state.duration || 5),
    h3_snap_mode: state.h3SnapMode || "nearest",
    aspect_ratio: overrides.aspect_ratio || state.aspectRatio,
    unet_name: vComps.unet || state.unetName,
    unet_weight_dtype: vLoader.unet_weight_dtype || state.unetWeightDtype,
    compute_dtype: vLoader.compute_dtype || state.computeDtype,
    enable_fp16_accumulation: vLoader.enable_fp16_accumulation !== undefined
      ? !!vLoader.enable_fp16_accumulation
      : !!state.enableFp16Accumulation,
    clip_name: vComps.clip || state.clipName,
    clip_device: vLoader.clip_device || state.clipDevice,
    video_vae_name: vComps.video_vae || state.videoVaeName,
    audio_vae_name: vComps.audio_vae || state.audioVaeName,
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
    upscale: !!state.upscale,
    upscale_mp: state.upscaleMp,
    steps: state.steps,
    cfg: state.cfg,
    seed: overrides.seed !== undefined ? overrides.seed : state.seed,
    sampler_name: state.samplerName,
    scheduler: state.scheduler,
    loras: getActiveLoras(vStack),
    lora_quantized_layers: state.loraQuantizedLayers,
    attachment_ids: vidAttIds,
    attachment_trims: overrides.attachment_trims ?? Object.fromEntries(
      state.attachments
        .filter((a) => a.kind === "video" && a.trim_end != null)
        .map((a) => [a.id, [Number(a.trim_start) || 0, Number(a.trim_end)]])
    ),
    use_video_audio: !!state.useVideoAudio,
    batch_count: overrides.batch_count || 1,
    // Reference Cluster: a reply's subjects (with the labels its prompt was written
    // against), else the composer's picks; @handles in the prompt are found server-side.
    subject_ids: overrides.subject_ids ?? (overrides.message_id ? [] : state.subjectIds.slice()),
    subjects: overrides.subjects ?? (overrides.message_id ? [] : (state.subjectLabels || [])),
  };
}

function hideMissingLoraBanner() {
  const el = $("missing-lora-banner");
  if (el) {
    el.classList.add("hidden");
    el.innerHTML = "";
  }
}

function _snapshotPendingOverrides(overrides = {}, builtBody = null) {
  const b = builtBody || buildWorkflowRequestBody(overrides);
  const snap = {
    prompt: overrides.prompt ?? b.prompt,
    attachment_ids: Array.isArray(overrides.attachment_ids) ? [...overrides.attachment_ids] : [...(b.attachment_ids || [])],
    attachment_trims: overrides.attachment_trims ?? b.attachment_trims,
    mode: overrides.mode ?? b.mode,
    adapter: overrides.adapter ?? b.adapter,
    stack_id: overrides.stack_id ?? b.stack_id,
    edit_profile: overrides.edit_profile ?? b.edit_profile,
    aspect_ratio: overrides.aspect_ratio ?? b.aspect_ratio,
    megapixels: overrides.megapixels ?? b.megapixels,
    steps: overrides.steps ?? b.steps,
    batch_count: overrides.batch_count ?? b.batch_count,
  };
  if (overrides.message_id) snap.message_id = overrides.message_id;
  if (overrides.conversation_id) snap.conversation_id = overrides.conversation_id;
  return snap;
}

function updateMissingLoraProgress() {
  const pending = state.pendingMissingLoraAction;
  const el = $("missing-lora-banner");
  if (!pending || !pending.autoStarted || !el || el.classList.contains("hidden")) return;
  const needed = pending.filenames || [];
  if (!needed.length) return;
  let totalDone = 0;
  let totalSize = 0;
  for (const fn of needed) {
    const dl = state.downloads.find((d) => d.filename === fn);
    if (!dl) continue;
    totalDone += Number(dl.bytes_done || 0);
    totalSize += Number(dl.bytes_total || dl.expected_size || 0);
  }
  const pct = totalSize > 0 ? Math.min(100, Math.round((totalDone / totalSize) * 100)) : 0;
  const lbl = el.querySelector("#missing-lora-progress-lbl");
  if (lbl) lbl.textContent = `${pct}%`;
}

function showMissingLoraBanner(missingInfo, overrides = {}, opts = {}) {
  const el = $("missing-lora-banner");
  if (!el || !missingInfo) return;
  const autoStarted = !!opts.autoStarted;
  const downloads = Array.isArray(opts.downloads) ? opts.downloads : [];
  const errMsg = String(opts.error || "");
  const expectedNames = Object.values(missingInfo.expected_filenames || {}).join(", ");
  const curRank = state.krea2.preferred_lora_rank || "full";
  el.classList.remove("hidden");

  if (autoStarted) {
    el.innerHTML = `
      <span class="missing-lora-msg">↓ Downloading Edit LoRA: <code>${escapeHtml(expectedNames || missingInfo.profile)}</code> (<span id="missing-lora-progress-lbl">0%</span> · auto-starting generation when ready)</span>
      <button type="button" class="mini-action" id="btn-view-lora-transfers">View Transfers</button>
      <button type="button" class="mini-action" id="btn-dismiss-missing-lora">Cancel Wait</button>
    `;
    updateMissingLoraProgress();
    $("btn-view-lora-transfers")?.addEventListener("click", () => {
      switchTab("models");
      switchHubSubtab("transfers");
    });
    $("btn-dismiss-missing-lora")?.addEventListener("click", async () => {
      for (const dl of downloads) {
        if (dl?.id && dl.status !== "done") {
          api(`/api/downloads/${encodeURIComponent(dl.id)}/cancel`, { method: "POST" }).catch(() => {});
        }
      }
      state.pendingMissingLoraAction = null;
      hideMissingLoraBanner();
    });
    return;
  }

  el.innerHTML = `
    <span class="missing-lora-msg">⚠ ${errMsg ? escapeHtml(errMsg) : `Missing Edit LoRA: <code>${escapeHtml(expectedNames || missingInfo.profile)}</code>`}</span>
    <select class="preset-select" id="missing-lora-rank-sel" title="Choose LoRA rank to fetch">
      <option value="full"${curRank === "full" ? " selected" : ""}>Full Rank (default)</option>
      <option value="r128"${curRank === "r128" ? " selected" : ""}>r128 (balanced)</option>
      <option value="r64"${curRank === "r64" ? " selected" : ""}>r64 (low VRAM)</option>
    </select>
    <button type="button" class="create-btn btn-sm" id="btn-fetch-missing-lora">Download from Hugging Face &amp; Run</button>
    <button type="button" class="mini-action" id="btn-dismiss-missing-lora">Dismiss</button>
  `;
  $("btn-dismiss-missing-lora")?.addEventListener("click", () => {
    state.pendingMissingLoraAction = null;
    hideMissingLoraBanner();
  });
  $("btn-fetch-missing-lora")?.addEventListener("click", async () => {
    const rank = $("missing-lora-rank-sel")?.value || "full";
    const btn = $("btn-fetch-missing-lora");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Downloading…";
    }
    const filesToGet = [];
    for (const slot of (missingInfo.missing_slots || [])) {
      const candidates = (missingInfo.files || []).filter((f) => f.slot === `edit_loras.${slot}`);
      const match = candidates.find((f) => f.rank === rank) || candidates[0];
      if (match) filesToGet.push(match.filename);
    }
    const snapOverrides = _snapshotPendingOverrides(overrides);
    state.pendingMissingLoraAction = { overrides: snapOverrides, filenames: filesToGet, missingInfo, autoStarted: false };
    try {
      const res = await api("/api/downloads/recipe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          recipe_id: missingInfo.recipe_id || "krea2_edit_loras",
          rank,
          filenames: filesToGet,
          bind_stack_id: state.activeImageStackId,
        }),
      });
      const resDls = res.downloads || [];
      resDls.forEach(upsertDownloadInState);
      renderTransferPill();
      if (resDls.length && resDls.every((d) => d.status === "done")) {
        state.pendingMissingLoraAction = null;
        hideMissingLoraBanner();
        await triggerGenerate(snapOverrides);
        return;
      }
      if (btn) btn.textContent = "Downloading in background…";
    } catch (err) {
      state.pendingMissingLoraAction = null;
      toast(`Failed to start LoRA download: ${err.message || err}`, { tone: "error" });
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Download from Hugging Face & Run";
      }
    }
  });
}

async function triggerGenerate(overrides = {}) {
  const isDirectComposer = !overrides.message_id;
  const body = buildWorkflowRequestBody(overrides);
  if (!body.prompt) {
    toast("Enter or enhance a prompt first.");
    return;
  }
  const snapOverrides = _snapshotPendingOverrides(overrides, body);
  try {
    const data = await api("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (data.status === "downloading_edit_loras") {
      const dls = data.downloads || [];
      dls.forEach(upsertDownloadInState);
      renderTransferPill();
      const fnames = dls.map((d) => d.filename);
      if (dls.length && dls.every((d) => d.status === "done")) {
        state.pendingMissingLoraAction = null;
        hideMissingLoraBanner();
        await triggerGenerate(snapOverrides);
        return;
      }
      state.pendingMissingLoraAction = {
        overrides: snapOverrides,
        filenames: fnames,
        missingInfo: data.missing_lora,
        autoStarted: true,
      };
      showMissingLoraBanner(data.missing_lora, snapOverrides, { autoStarted: true, downloads: dls });
      return;
    }
    hideMissingLoraBanner();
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
        title: formatJobTitleLabel(firstJob),
        step: 0,
        total: firstJob.total_steps || state.steps,
      });
    }
    await refreshConversations();
    await selectConversation(state.activeConvId);
    renderQueueDrawer();
    return data.jobs || [];
  } catch (err) {
    if (err?.status === 409 && err?.data?.code === "missing_edit_lora") {
      showMissingLoraBanner(err.data.missing_lora, snapOverrides);
      return;
    }
    toast(`Render submit failed: ${err.message || err}`, { tone: "error" });
  }
}

/* ------------------ Live Preview, Telemetry, Queue, Output, Berth ------------------ */

// "Pass 2/2 · Step 1/4" during a two-pass Upscale, plain "Step 1/4" otherwise.
function stepLabel(o, total) {
  return `${o.pass ? `${o.pass} · ` : ""}Step ${o.step}${total ? `/${total}` : ""}`;
}

function updateInlineLivePreview(promptId, payload) {
  const card = document.querySelector(`.preview-card[data-prompt-id="${CSS.escape(promptId)}"]`);
  if (!card) return;
  const stepEl = card.querySelector(".preview-step-label");
  if (stepEl) {
    const srcTag = payload.source === "comfy_native" ? " · Native" : "";
    if (payload.step !== undefined) {
      stepEl.textContent = stepLabel(payload, payload.total) + srcTag;
    } else if (payload.source === "comfy_native") {
      stepEl.textContent = "Native Preview";
    }
  }
  if (!payload.image || !payload.mime) return;
  const videoEl = card.querySelector("video");
  const imgEl = card.querySelector("img");
  const playBtn = card.querySelector(".preview-center-play");
  if (payload.mime === "video/mp4" && videoEl) {
    card.classList.remove("is-image-card");
    card.classList.add("is-video-card");
    const oldUrl = state.inlineCardUrls.get(promptId);
    const nextUrl = b64ToBlobUrl(payload.image, "video/mp4");
    state.inlineCardUrls.set(promptId, nextUrl);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    if (imgEl) imgEl.classList.add("hidden");
    videoEl.src = nextUrl;
    videoEl.muted = true;
    videoEl.classList.remove("hidden");
    if (playBtn) playBtn.style.opacity = "0";
    videoEl.play().catch(() => {});
  } else if (imgEl) {
    card.classList.remove("is-video-card");
    card.classList.add("is-image-card");
    if (videoEl) {
      try { videoEl.pause(); } catch {}
      videoEl.classList.add("hidden");
    }
    if (playBtn) playBtn.classList.add("hidden");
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

function remixFromMeta(jobOrMeta) {
  const remix = extractRemixPayload(jobOrMeta);
  if (!remix) return false;
  if (remix.modality === "image") {
    const matchStack = (state.stacks || []).find(
      (s) => s.modality === "image" && s.adapter === remix.adapter
    );
    if (matchStack) state.activeImageStackId = matchStack.id;
  }
  applyRemixToState(remix, state);
  getActiveLoras().splice(0, Infinity, ...remix.loras.map((r) => ({ ...r })));
  saveStackLoras();
  renderLoraRows();
  const input = $("composer-input");
  if (input) {
    input.value = remix.prompt;
    autoResizeComposer();
  }
  renderSubjectStrip();
  if (state.activeConvId && remix.modality === "video") syncConversationMeta({ ref_subject_ids: state.subjectIds });
  syncControlsFromState();
  scheduleAutoSave(true);
  closeAllFlyouts();
  switchTab("studio");
  input?.focus();
  flashSettingsApplied();
  return true;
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
    const isImg = isImageJob(j);
    const hasRemix = !!extractRemixPayload(j);
    const headerTitle = isImg
      ? `${j.mode} · ${j.aspect_ratio}`
      : `${j.mode} · ${j.duration}s · ${j.aspect_ratio}`;
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <strong>${escapeHtml(headerTitle)}</strong>
        <span style="display:flex;align-items:center;gap:6px;">
          ${hasRemix ? `<button type="button" class="mini-action btn-job-remix" title="Restore prompt & settings into composer">↺ Remix</button>` : ""}
          <span class="mini-badge">${escapeHtml(j.status)}</span>
        </span>
      </div>
      <div class="muted">${escapeHtml(shortModelName(j.meta?.unet || ""))} · ${escapeHtml(j.attention_preset || "")}</div>
      <div class="muted">Step ${j.step || 0}/${j.total_steps || "?"}${!isImg ? ` · Cache: ${escapeHtml(j.cache_preset || "off")}` : ""}${loraCount ? ` · ${loraCount} LoRA(s)` : ""}</div>
      ${j.error ? `<div style="color:var(--red-text);font-size:11px;word-break:break-word;">${escapeHtml(j.error)}</div>` : ""}
    `;
    if (hasRemix) {
      el.querySelector(".btn-job-remix")?.addEventListener("click", () => remixFromMeta(j));
    }
    host.appendChild(el);
  }
}

async function renderOutputs() {
  const data = await api("/api/outputs");
  const grid = $("output-grid");
  grid.innerHTML = "";
  const rawOutputs = data.outputs || [];
  if (!rawOutputs.length) {
    grid.innerHTML = `<div class="output-empty">No renders yet. Images and videos you create in Chat show up here.</div>`;
    return;
  }
  const lbItems = rawOutputs.map((it) => ({
    url: it.url,
    relPath: it.rel_path,
    filename: it.filename,
    kind: it.kind || "image",
    prompt: it.job_meta?.prompt || `${it.rel_path} (${it.size_mb} MB)`,
    mode: it.job_meta?.mode || (it.kind === "video" ? "Video Output" : "Image Output"),
    aspect_ratio: it.job_meta?.aspect_ratio || "",
    seed: it.job_meta?.seed,
    meta: it.job_meta || {},
  }));
  rawOutputs.forEach((item, idx) => {
    const hasRemix = !!extractRemixPayload(item.job_meta);
    const card = document.createElement("div");
    card.className = "output-card";
    card.innerHTML = `
      ${
        item.kind === "video"
          ? `<video src="${escapeHtml(item.url)}" controls preload="metadata"></video>`
          : `<img src="${escapeHtml(item.url)}" alt="${escapeHtml(item.filename)}" title="Click to open Lightbox" />`
      }
      <div class="output-card-meta">
        <strong>${escapeHtml(item.filename)}</strong>
        <span class="muted">${item.size_mb} MB · ${escapeHtml(item.rel_path)}</span>
        <div class="output-card-actions">
          <button class="mini-action btn-out-lightbox" title="Open in Lightbox">⛶</button>
          ${hasRemix ? `<button class="mini-action btn-out-remix" title="Restore prompt, seed, sampler, and LoRAs into composer">↺ Remix</button>` : ""}
          ${item.kind === "video" ? `<button class="mini-action btn-out-pip">PiP ⧉</button>` : ""}
          ${item.kind === "video" ? `<button class="mini-action inline-ico-btn btn-out-timeline" title="Add to timeline" aria-label="Add to timeline">${SVG_ADD_TO_TIMELINE}</button>` : ""}
          ${item.kind === "video" ? `<button class="mini-action inline-ico-btn btn-out-frame" title="Extract last frame as <Picture 1> ref for shot chaining">${SVG_PLUS}Frame</button>` : ""}
          <button class="mini-action inline-ico-btn btn-out-ref" title="${item.kind === "video" ? "Insert render as <Video 1> ref" : "Append to composer tray as <Picture i> reference"}">${SVG_PLUS}Ref</button>
          <a class="mini-action" href="${escapeHtml(item.url)}" download="${escapeHtml(item.filename)}" title="Download file">⬇</a>
        </div>
      </div>
    `;
    card.querySelector(".btn-out-lightbox")?.addEventListener("click", () => openLightbox(lbItems, idx));
    if (hasRemix) {
      card.querySelector(".btn-out-remix")?.addEventListener("click", () => remixFromMeta(item.job_meta));
    }
    if (item.kind !== "video") {
      card.querySelector("img")?.addEventListener("click", () => openLightbox(lbItems, idx));
    }
    const pipBtn = card.querySelector(".btn-out-pip");
    if (pipBtn) {
      pipBtn.addEventListener("click", () => { pip.markUserOpened(); pip.openForOutput({ url: item.url, relPath: item.rel_path, title: item.filename, kind: item.kind }); });
    }
    card.querySelector(".btn-out-timeline")?.addEventListener("click", () => timeline.add(item));
    const frameBtn = card.querySelector(".btn-out-frame");
    if (frameBtn) {
      frameBtn.addEventListener("click", () => extractLastFrameAsRef(item.rel_path));
    }
    card.querySelector(".btn-out-ref").addEventListener("click", () => insertOutputAsRef(item.rel_path));
    grid.appendChild(card);
  });
}

async function renderBerthTab() {
  const t = await api("/api/berth/status");
  const b = t.berth || {};
  const g = b.glimmer_budget || {};
  const v = t.vram || {};
  const llmCfg = state.bootstrap?.config?.llm || {};
  const [ctxLen, kvType] = {
    ninfer: [llmCfg.ninfer_context_length || 32768, llmCfg.ninfer_kv_dtype || "int8"],
    basalt: [llmCfg.basalt_context_length || 32768, llmCfg.basalt_kv || "int8"],
  }[b.active_backend || llmCfg.backend] || [llmCfg.context_length || 32768, llmCfg.kv_cache_type || "q8_0"];
  const leaseList = (b.leases || [])
    .map((l) => `${l.engine || l.as || l.name || "?"}:${l.state || "?"}`)
    .join(", ");
  const otherMib = Number(b.other_apps_mib || 0);
  const usableGiB = b.usable_lease_mib ? (Number(b.usable_lease_mib) / 1024).toFixed(2) : "--";
  const cards = $("berth-cards");
  cards.innerHTML = `
    <div class="berth-card">
      <h4>GPU Lease & Broker</h4>
      <div class="kv-row"><span>Mode</span><strong>${escapeHtml(b.mode || "local_arbiter_fallback")}</strong></div>
      <div class="kv-row"><span>Berth Daemon</span><strong>${b.daemon_up ? "Online" : "Offline (fallback active)"}</strong></div>
      <div class="kv-row"><span>Berth Gateway (:9799)</span><strong>${b.gateway_up ? "Online" : "Offline"}</strong></div>
      <div class="kv-row"><span>Active Lease Holder</span><strong>${escapeHtml(b.holder || "idle")}</strong></div>
      <div class="kv-row"><span>Leases</span><strong>${escapeHtml(leaseList || "none")}</strong></div>
      <div class="kv-row"><span>Desktop / Other Apps</span><strong>${otherMib} MiB (usable ${usableGiB} GiB)</strong></div>
      <div class="kv-row"><span>Squatters / Stowaways</span><strong>${(b.squatters || []).length}</strong></div>
    </div>
    <div class="berth-card">
      <h4>LLM VRAM Headroom</h4>
      <div class="kv-row"><span>Quant File Size</span><strong>${g.quant_gib ?? "--"} GiB</strong></div>
      <div class="kv-row"><span>GPU Weights (CPU embed)</span><strong>${g.gpu_weights_gib ?? "--"} GiB</strong></div>
      <div class="kv-row"><span>Vision Tower (mmproj)</span><strong>${g.mmproj_gib ?? "--"} GiB</strong></div>
      ${g.draft_gib ? `<div class="kv-row"><span>Draft Model (Speculative)</span><strong>${g.draft_gib} GiB</strong></div>` : ""}
      ${b.speculation?.type && b.speculation.type !== "none" ? `<div class="kv-row"><span>Active Speculation</span><strong>${escapeHtml(b.speculation.type)}</strong></div>` : ""}
      ${b.speculation?.fit_level ? `<div class="kv-row" title="The last launch ran out of GPU memory (other apps held VRAM), so it relaunched with less on the GPU. The full plan returns on a cold start 15 minutes later, or when LLM settings are applied."><span>GPU Memory Fallback</span><strong style="color:var(--amber)">Level ${Number(b.speculation.fit_level)}: ${escapeHtml(b.speculation.fit_fallback || "")}</strong></div>` : ""}
      <div class="kv-row"><span>${Math.round(ctxLen / 1024)}K ${escapeHtml(kvType)} KV + SWA + Compute</span><strong>${((g.kv_global_gib || 0) + (g.swa_ring_gib || 0) + (g.compute_gib || 0)).toFixed(2)} GiB</strong></div>
      <div class="kv-row"><span>Peak LLM VRAM</span><strong>${g.peak_llm_gib ?? "--"} / ${g.card_gib ?? getEffectiveVramGib()} GiB</strong></div>
      <div class="kv-row"><span>Berth Handoff Headroom</span><strong style="color:var(--green)">${g.headroom_gib ?? "--"} GiB free</strong></div>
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

function activeTabName() {
  const panel = document.querySelector(".tab-panel.active");
  return panel ? panel.id.replace(/^panel-/, "") : "";
}

let refreshAllInFlight = null;
async function refreshAllModels() {
  if (refreshAllInFlight) return refreshAllInFlight;
  const btn = $("btn-refresh-all");
  btn?.classList.remove("done", "failed");
  btn?.classList.add("busy");
  if (btn) btn.disabled = true;
  refreshAllInFlight = (async () => {
    try {
      const data = await api("/api/models?reload=1");
      if (data.config) {
        const discovered = data.discovered_models;
        state.bootstrap.config = { ...state.bootstrap.config, ...data.config, discovered_models: discovered };
      } else {
        state.bootstrap.config.discovered_models = data.discovered_models;
      }
      if (Array.isArray(data.stacks)) state.stacks = data.stacks;
      populateModelDropdowns(data.discovered_models, data.config?.comfy || data.comfy);
      renderModelStoresModal();
      syncControlsFromState();
      const tab = activeTabName();
      if (tab === "output") renderOutputs();
      else if (tab === "berth") renderBerthTab();
      else if (tab === "models") renderModelsHubTab();
      const n = Object.values(data.discovered_models || {}).reduce((a, v) => a + (Array.isArray(v) ? v.length : 0), 0);
      const reload = data.comfy_reload || {};
      const comfyNote = reload.ok ? "ComfyUI reloaded" : reload.skipped ? "ComfyUI not running" : "ComfyUI reload failed";
      if (btn) btn.title = `Refreshed ${new Date().toLocaleTimeString()} · ${n} model files · ${comfyNote}`;
      btn?.classList.add(reload.ok || reload.skipped ? "done" : "failed");
    } catch (err) {
      btn?.classList.add("failed");
      if (btn) btn.title = `Refresh failed: ${err?.message || err}`;
    } finally {
      btn?.classList.remove("busy");
      if (btn) btn.disabled = false;
      setTimeout(() => btn?.classList.remove("done", "failed"), 2500);
      refreshAllInFlight = null;
    }
  })();
  return refreshAllInFlight;
}

let berthPollTimer = null;
function setBerthPolling(on) {
  if (on && !berthPollTimer) {
    berthPollTimer = setInterval(() => {
      if (document.hidden || activeTabName() !== "berth") return;
      renderBerthTab().catch?.(() => {});
    }, 5000);
  } else if (!on && berthPollTimer) {
    clearInterval(berthPollTimer);
    berthPollTimer = null;
  }
}

function switchTab(name) {
  setBerthPolling(name === "berth");
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
    b.setAttribute("aria-selected", String(b.dataset.tab === name));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
  if (name === "comfyui") {
    const iframe = $("comfy-iframe");
    if (iframe.src === "about:blank") iframe.src = "http://127.0.0.1:8188";
  } else if (name === "output") {
    renderOutputs();
  } else if (name === "timeline") {
    timeline.show();
  } else if (name === "berth") {
    renderBerthTab();
  } else if (name === "references") {
    clusterUI.load().catch((err) => console.warn("Reference Cluster load failed:", err));
  } else if (name === "models") {
    renderModelsHubTab();
    // The refresh button lives in the Chat pipeline bar, so the hub rescans on open
    // (picks up files copied in by hand; downloads already rescan server-side).
    refreshAllModels();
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
  const stepText = job.step ? stepLabel(job, job.total_steps || state.steps) : (job.status || "Running");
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
      if (activeTabName() === "output") renderOutputs();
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
    } else if ((msg.type === "download_queued" || msg.type === "download_progress" || msg.type === "download_paused" || msg.type === "download_cancelled" || msg.type === "download_error") && msg.download) {
      upsertDownloadInState(msg.download);
      renderTransferPill();
      renderHubDownloads();
      updateMissingLoraProgress();
      if ((msg.type === "download_error" || msg.type === "download_cancelled") && state.pendingMissingLoraAction) {
        const pending = state.pendingMissingLoraAction;
        if ((pending.filenames || []).includes(msg.download.filename)) {
          state.pendingMissingLoraAction = null;
          const failMsg = msg.type === "download_cancelled"
            ? `LoRA download cancelled (${msg.download.filename}).`
            : `LoRA download failed (${msg.download.filename}): ${msg.download.error || "network error"}`;
          if (pending.missingInfo) {
            showMissingLoraBanner(pending.missingInfo, pending.overrides, { error: failMsg });
          } else {
            hideMissingLoraBanner();
          }
        }
      }
    } else if (msg.type === "download_done" && msg.download) {
      upsertDownloadInState(msg.download);
      if (msg.discovered_models && state.bootstrap?.config) {
        state.bootstrap.config.discovered_models = msg.discovered_models;
      }
      if (Array.isArray(msg.stacks)) {
        state.stacks = msg.stacks;
      }
      renderTransferPill();
      renderFlyoutStacks();
      renderHubDownloads();
      renderHfRecipes();
      renderHubInstalled();
      if (state.pendingMissingLoraAction) {
        const pending = state.pendingMissingLoraAction;
        const needed = pending.filenames || [];
        const allDone = !needed.length || needed.every((fn) => state.downloads.some((d) => d.filename === fn && d.status === "done"));
        if (allDone) {
          state.pendingMissingLoraAction = null;
          hideMissingLoraBanner();
          triggerGenerate(pending.overrides).catch(() => {});
        }
      }
    } else if (msg.type === "cluster_update") {
      clusterUI.applyUpdate(msg);
    } else if (msg.type === "refmod_progress") {
      clusterUI.applyProgress(msg);
    } else if (msg.type === "studio_reset") {
      if (!_studioResetInFlight) {
        try {
          Object.keys(localStorage).filter((k) => k.startsWith("keystone_")).forEach((k) => localStorage.removeItem(k));
        } catch {}
        window.location.reload();
      }
    }
  };
  ws.onclose = () => setTimeout(connectWs, 2000);
}

/* ------------------ Populate Selectors & Hydrate Saved Config ------------------ */

function populateModelDropdowns(discovered, comfyCfg) {
  // Every model file of each type, the MiniMax H3 name matches first.
  const disc = discovered || {};
  const fill = (id, slot, current, fallback) => {
    const g = modelSlotGroups(disc, "minimax_h3", slot);
    if (!g.suggested.length && !g.others.length && fallback) g.others = [fallback];
    fillModelSelect($(id), { ...g, current: current || fallback || "" });
  };
  fill("pipe-unet", "unet", state.unetName, comfyCfg?.default_unet);
  fill("pipe-clip", "clip", state.clipName, comfyCfg?.default_clip);
  fill("pipe-vvae", "video_vae", state.videoVaeName, comfyCfg?.default_video_vae);
  fill("pipe-avae", "audio_vae", state.audioVaeName, comfyCfg?.default_audio_vae);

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
      .join("") + `<option value="custom">Custom… — User palette &amp; geometry</option>`;
    $("set-theme").value = state.theme;
  }
  if ($("set-config-path-display") && b.paths?.config_path) {
    $("set-config-path-display").textContent = b.paths.config_path;
    $("set-config-path-display").title = b.paths.config_path;
  }

  populateModelDropdowns(cfg.discovered_models, cfg.comfy);

  // Hydrate unified state from saved config.json + stacks.json
  state.stacks = Array.isArray(b.stacks) ? b.stacks : [];
  state.stackLoras = {};
  state.downloads = Array.isArray(b.downloads) ? b.downloads : [];
  state.activeModality = b.active_modality || cfg.active_modality || "video";
  state.activeVideoStackId = b.active_video_stack_id || cfg.active_video_stack_id || "minimax_h3_default";
  state.activeImageStackId = b.active_image_stack_id || cfg.active_image_stack_id || "krea2_turbo_studio";
  const k2Stack = (state.stacks || []).find((s) => s.adapter === "krea2_turbo_kredit");
  const ed = k2Stack?.edit_defaults || {};
  if (cfg.krea2) {
    state.krea2 = {
      ...state.krea2,
      ...(ed.active_profile ? { edit_profile: ed.active_profile } : {}),
      ...(ed.profile_boosts ? { profile_boosts: { ...state.krea2.profile_boosts, ...ed.profile_boosts } } : {}),
      ...(ed.ref_boost_first !== undefined ? { ref_boost_first: Number(ed.ref_boost_first) } : {}),
      ...(ed.fit_mode ? { fit_mode: ed.fit_mode } : {}),
      ...(ed.ref_position ? { ref_position: ed.ref_position } : {}),
      ...(ed.ref_position_first ? { ref_position_first: ed.ref_position_first } : {}),
      ...(ed.grounding_px !== undefined ? { grounding_px: Number(ed.grounding_px) } : {}),
      ...cfg.krea2,
    };
  }
  if (cfg.h3_image) {
    state.h3_image = { ...state.h3_image, ...cfg.h3_image };
  }
  if (cfg.moss_image) {
    state.moss_image = { ...state.moss_image, ...cfg.moss_image };
  }
  if (cfg.comfy) {
    state.comfy = { ...state.comfy, ...cfg.comfy };
  }
  state.mode = normalizeVideoMode(gen.mode, false);
  state.promptPreset = normalizeVideoPreset(gen.prompt_preset);
  state.duration = Math.min(H3_MAX_SECONDS, Number(gen.duration || 5));
  state.h3SnapMode = gen.h3_snap_mode || "nearest";
  state.videoAspectRatio = isValidAspectRatioStr(gen.aspect_ratio) ? gen.aspect_ratio : "9:16";
  const imgAr = getActiveImageAdapter() === "minimax_h3_image" ? state.h3_image.aspect_ratio : getActiveImageAdapter() === "moss_image" ? state.moss_image.aspect_ratio : state.krea2.aspect_ratio;
  state.aspectRatio = state.activeModality === "image"
    ? (isValidAspectRatioStr(imgAr) ? imgAr : "16:9")
    : state.videoAspectRatio;
  state.steps = clampSteps(gen.steps ?? 6);
  state.cfg = Number(gen.cfg ?? 1.0);
  state.seed = Number.isFinite(Number(gen.seed)) ? Math.trunc(Number(gen.seed)) : 0;
  if (state.seed >= 0) state.lastFixedSeed = state.seed;
  const cat = b.sampler_scheduler_catalog || null;
  state.samplerName = normalizeSamplerName(gen.sampler_name, "minimax_h3", cat);
  state.scheduler = normalizeSchedulerName(gen.scheduler, "minimax_h3", cat);
  state.krea2.sampler_name = KREA2_LOCKED.sampler_name;
  state.krea2.scheduler = KREA2_LOCKED.scheduler;
  state.krea2.steps = KREA2_LOCKED.steps;
  state.megapixels = clampMegapixels(cfg.cf3090?.megapixels ?? 0.4);
  state.upscale = !!cfg.cf3090?.upscale;
  state.upscaleMp = clampMegapixels(cfg.cf3090?.upscale_mp ?? 1.0);
  state.hardware = { ...state.hardware, ...(cfg.hardware || {}) };
  state.loraQuantizedLayers = gen.lora_quantized_layers || "auto";
  const rawGenLoras = Array.isArray(gen.loras) ? gen.loras.map((r) => ({ ...r })) : [];
  const legacyImgLoras = Array.isArray(state.krea2.loras) && state.krea2.loras.length
    ? state.krea2.loras.map((r) => ({ ...r }))
    : (Array.isArray(state.h3_image.loras) ? state.h3_image.loras.map((r) => ({ ...r })) : []);
  migrateLegacyLoras(rawGenLoras.length ? rawGenLoras : legacyImgLoras);
  state.useVideoAudio = gen.use_video_audio ?? true;
  if (gen.use_video_audio === false) {
    state.useVideoAudioTouched = true;
  }
  state.pipAutoOpen = !!(cfg.live_preview?.pip_auto_open ?? cfg.ui?.pip_auto_open ?? false);
  pip.setAutoOpen(state.pipAutoOpen);
  const uiCfg = cfg.ui || {};
  if (uiCfg.custom_theme && typeof uiCfg.custom_theme === "object" && Object.keys(uiCfg.custom_theme).length) {
    state.customTheme = normalizeCustomThemeConfig(uiCfg.custom_theme);
  }
  if (uiCfg.theme) state.theme = uiCfg.theme;
  if (uiCfg.chat_display) state.chatDisplayMode = uiCfg.chat_display;
  if (typeof uiCfg.video_muted === "boolean") state.videoMuted = uiCfg.video_muted;
  try {
    localStorage.setItem("keystone_theme", state.theme);
    localStorage.setItem("keystone_custom_theme", JSON.stringify(normalizeCustomThemeConfig(state.customTheme)));
    localStorage.setItem("keystone_chat_display", state.chatDisplayMode);
    localStorage.setItem("keystone_video_muted", state.videoMuted ? "1" : "0");
    if (uiCfg.sidebar_collapsed !== undefined) {
      localStorage.setItem("keystone_sidebar_collapsed", uiCfg.sidebar_collapsed ? "1" : "0");
    }
  } catch {}
  if (typeof uiCfg.sidebar_collapsed === "boolean" && $("sidebar")) {
    // A narrow window starts on the rail whatever the desktop preference says (expanded there is a drawer over the stage).
    $("sidebar").classList.toggle("collapsed", !!uiCfg.sidebar_collapsed || isNarrowViewport());
  }

  const initVidStack = getActiveVideoStack();
  const initVComps = initVidStack?.components || {};
  const initVLdr = initVidStack?.loader || {};
  state.unetName = initVComps.unet || cfg.comfy.default_unet;
  state.unetWeightDtype = initVLdr.unet_weight_dtype || cfg.comfy.unet_weight_dtype || "default";
  state.computeDtype = initVLdr.compute_dtype || cfg.comfy.compute_dtype || "bf16";
  state.enableFp16Accumulation = initVLdr.enable_fp16_accumulation !== undefined
    ? !!initVLdr.enable_fp16_accumulation
    : cfg.comfy.enable_fp16_accumulation !== false;
  state.clipName = initVComps.clip || cfg.comfy.default_clip;
  state.clipDevice = initVLdr.clip_device || cfg.comfy.clip_device || "default";
  state.videoVaeName = initVComps.video_vae || cfg.comfy.default_video_vae;
  state.audioVaeName = initVComps.audio_vae || cfg.comfy.default_audio_vae;

  state.attentionPreset = (att.preset && b.attention_presets?.[att.preset]) ? att.preset : "h3_auto";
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
  if ($("set-lp-cadence")) $("set-lp-cadence").value = String(cfg.live_preview.every_n_steps ?? 0);
  if ($("set-img-compile-dit")) $("set-img-compile-dit").value = cfg.krea2?.compile_dit || cfg.h3_image?.compile_dit || "off";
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

  $("btn-open-output-folder")?.addEventListener("click", () => openSystemPath("output"));
  $("btn-open-config-path")?.addEventListener("click", () => openSystemPath("config"));
  $("btn-open-state-path")?.addEventListener("click", () => openSystemPath("state"));

  $("btn-open-reset-modal")?.addEventListener("click", () => {
    $("reset-confirm-modal")?.classList.remove("hidden");
  });
  const closeResetModal = () => $("reset-confirm-modal")?.classList.add("hidden");
  $("btn-close-reset-modal")?.addEventListener("click", closeResetModal);
  $("btn-cancel-reset")?.addEventListener("click", closeResetModal);
  $("reset-confirm-modal")?.addEventListener("click", (e) => {
    if (e.target?.id === "reset-confirm-modal") closeResetModal();
  });
  $("btn-confirm-reset")?.addEventListener("click", async () => {
    const btn = $("btn-confirm-reset");
    _studioResetInFlight = true;
    if (state.saveTimer) {
      clearTimeout(state.saveTimer);
      state.saveTimer = null;
    }
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Resetting…";
    }
    try {
      await api("/api/system/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true, include_cluster: !!$("reset-include-cluster")?.checked }),
      });
      try {
        Object.keys(localStorage)
          .filter((k) => k.startsWith("keystone_"))
          .forEach((k) => localStorage.removeItem(k));
      } catch {}
      closeResetModal();
      $("settings-modal")?.classList.add("hidden");
      window.location.reload();
    } catch (err) {
      _studioResetInFlight = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Remove Data & Reset";
      }
      toast(`Reset failed: ${err.message || err}`, { tone: "error" });
    }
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
    state.subjectIds = [];
    state.subjectLabels = [];
    renderAttachments();
    await refreshConversations();
    await selectConversation(conv.id);
  });

  let searchTimer = null;
  $("conv-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refreshConversations(e.target.value), 180);
  });

  // Type-to-filter boxes on every stack model dropdown (the Stack Overrides schema adds its own).
  for (const id of [
    "pipe-unet", "pipe-clip", "pipe-vvae", "pipe-avae",
    "se-krea2-unet", "se-krea2-clip", "se-krea2-vae", "se-lora-id-v2", "se-lora-gen-v2", "se-lora-id-v12",
    "se-h3img-unet", "se-h3img-clip", "se-h3img-vae",
    "se-h3-unet", "se-h3-clip", "se-h3-vvae", "se-h3-avae",
  ]) {
    enhanceModelSelect($(id));
  }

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
    syncActiveH3StackOverrides();
    scheduleAutoSave(true);
  });
  $("pipe-clip").addEventListener("change", (e) => {
    state.clipName = e.target.value;
    syncActiveH3StackOverrides();
    scheduleAutoSave(true);
  });
  $("pipe-vvae").addEventListener("change", (e) => {
    state.videoVaeName = e.target.value;
    syncActiveH3StackOverrides();
    scheduleAutoSave(true);
  });
  $("pipe-avae").addEventListener("change", (e) => {
    state.audioVaeName = e.target.value;
    syncActiveH3StackOverrides();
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
    $("set-theme").addEventListener("change", (e) => {
      const val = e.target.value;
      if (val === "custom") {
        openCustomThemeModal();
        return;
      }
      applyTheme(val, true);
    });
  }
  $("btn-customize-theme")?.addEventListener("click", () => openCustomThemeModal());
  wireCustomThemeModal();

  // One refresh for everything model-related: rescans folders, hot-reloads ComfyUI's
  // model lists, then re-renders stacks, dropdowns, the LLM flyout and any open tab.
  $("btn-refresh-all")?.addEventListener("click", () => refreshAllModels());

  // Modality Toggle (Video | Image), Krea 2 Profile, Batch & Stack Switcher
  document.querySelectorAll("#modality-seg [data-modality]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setModality(btn.dataset.modality, { persist: true });
      flashSettingsApplied();
    });
  });
  $("krea2-profile-select")?.addEventListener("change", (e) => {
    const val = e.target.value;
    state.krea2.edit_sequence = val === "edit_sequence";
    if (val === "edit_sequence") {
      if (!state.sequenceMode) setSequenceMode(true); // the option only means something in a Sequence run
    } else if (val === "t2i") {
      state.krea2.bypass_edit = true;
    } else {
      state.krea2.bypass_edit = false;
      state.krea2.edit_profile = val;
    }
    syncModalityUI();
    renderAttachments();
    scheduleAutoSave(true);
    flashSettingsApplied();
  });
  $("h3img-mode-select")?.addEventListener("change", (e) => {
    state.h3_image.mode = e.target.value;
    syncModalityUI();
    renderAttachments();
    syncConversationMeta({ h3_mode: state.h3_image.mode });
    scheduleAutoSave(true);
    flashSettingsApplied();
  });
  if ($("composer-ref-boost")) {
    $("composer-ref-boost").addEventListener("input", () => {
      const v = parseFloat($("composer-ref-boost").value);
      if (!Number.isNaN(v)) setKrea2RefBoost(v, false);
    });
    $("composer-ref-boost").addEventListener("change", () => setKrea2RefBoost($("composer-ref-boost").value, true));
    attachWheelStepper($("krea2-boost-pill-wrap"), $("composer-ref-boost"), {
      step: 0.1, shiftStep: 0.5, min: 0.0, max: 10.0, decimals: 1,
      onChange: (next) => setKrea2RefBoost(next, true),
    });
  }
  if ($("composer-denoise")) {
    const setH3ImgDenoise = (raw, immediate = false) => {
      const n = Number(raw);
      const next = Number.isFinite(n) ? Math.round(Math.max(0.05, Math.min(1.0, n)) * 20) / 20 : 0.75;
      state.h3_image.denoise = next;
      const fmt = next.toFixed(2);
      if ($("composer-denoise").value !== fmt) $("composer-denoise").value = fmt;
      if ($("samp-h3img-denoise") && $("samp-h3img-denoise").value !== fmt) $("samp-h3img-denoise").value = fmt;
      updateActiveBadges();
      scheduleAutoSave(immediate);
    };
    $("composer-denoise").addEventListener("input", () => setH3ImgDenoise($("composer-denoise").value, false));
    $("composer-denoise").addEventListener("change", () => setH3ImgDenoise($("composer-denoise").value, true));
    attachWheelStepper($("h3img-denoise-pill-wrap"), $("composer-denoise"), {
      step: 0.05, shiftStep: 0.1, min: 0.05, max: 1.0, decimals: 2,
      onChange: (next) => setH3ImgDenoise(next, true),
    });
    $("samp-h3img-denoise")?.addEventListener("input", () => setH3ImgDenoise($("samp-h3img-denoise").value, false));
    $("samp-h3img-denoise")?.addEventListener("change", () => setH3ImgDenoise($("samp-h3img-denoise").value, true));
  }
  $("samp-h3img-mode")?.addEventListener("change", (e) => {
    state.h3_image.mode = e.target.value;
    syncModalityUI();
    renderAttachments();
    scheduleAutoSave(true);
  });
  $("samp-h3img-anchor-latents")?.addEventListener("change", (e) => {
    state.h3_image.anchor_ref_latents = !!e.target.checked;
    scheduleAutoSave(true);
  });
  $("samp-h3img-match-size")?.addEventListener("change", (e) => {
    state.h3_image.match_source_size = !!e.target.checked;
    scheduleAutoSave(true);
  });
  $("samp-krea2-boost")?.addEventListener("input", () => {
    const v = parseFloat($("samp-krea2-boost").value);
    if (!Number.isNaN(v)) setKrea2RefBoost(v, false);
  });
  $("samp-krea2-boost")?.addEventListener("change", () => setKrea2RefBoost($("samp-krea2-boost").value, true));
  $("samp-krea2-boost-first")?.addEventListener("change", (e) => {
    const n = Math.round(Math.max(0, Math.min(10, Number(e.target.value) || 1.0)) * 10) / 10;
    state.krea2.ref_boost_first = n;
    scheduleAutoSave(true);
  });
  $("samp-krea2-ref-pos")?.addEventListener("change", (e) => {
    state.krea2.ref_position = e.target.value;
    scheduleAutoSave(true);
  });
  $("samp-krea2-ref-pos-first")?.addEventListener("change", (e) => {
    state.krea2.ref_position_first = e.target.value;
    scheduleAutoSave(true);
  });
  $("samp-krea2-fit-mode")?.addEventListener("change", (e) => {
    state.krea2.fit_mode = e.target.value;
    scheduleAutoSave(true);
  });
  $("samp-krea2-grounding-px")?.addEventListener("change", (e) => {
    const px = Math.max(0, Math.min(2048, Math.round(Number(e.target.value) || 768)));
    state.krea2.grounding_px = px;
    scheduleAutoSave(true);
  });
  $("samp-krea2-color-match")?.addEventListener("change", (e) => {
    state.krea2.color_match = Math.round(Math.max(0, Math.min(1, Number(e.target.value) || 0)) * 100) / 100;
    e.target.value = state.krea2.color_match.toFixed(1);
    scheduleAutoSave(true);
  });
  $("btn-reset-krea2-profile")?.addEventListener("click", () => {
    syncKrea2ProfileBoostUI({ resetToDefault: true });
    updateActiveBadges();
    flashSettingsApplied();
  });
  if ($("composer-batch")) {
    const setBatch = (raw, immediate = false) => {
      const next = Math.max(1, Math.min(4, Math.round(Number(raw) || 1)));
      if (getActiveImageAdapter() === "minimax_h3_image") state.h3_image.batch_size = next;
      else state.krea2.batch_size = next;
      $("composer-batch").value = String(next);
      scheduleAutoSave(immediate);
    };
    $("composer-batch").addEventListener("input", () => setBatch($("composer-batch").value, false));
    $("composer-batch").addEventListener("change", () => setBatch($("composer-batch").value, true));
    attachWheelStepper($("batch-pill-wrap"), $("composer-batch"), {
      step: 1, shiftStep: 1, min: 1, max: 4, decimals: 0,
      onChange: (next) => setBatch(next, false),
    });
  }
  document.querySelectorAll("#stack-modality-filter [data-stack-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.stackFilter = btn.dataset.stackFilter || "all";
      document.querySelectorAll("#stack-modality-filter [data-stack-filter]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderFlyoutStacks();
    });
  });
  $("stack-search-input")?.addEventListener("input", (e) => {
    state.stackSearch = e.target.value || "";
    renderFlyoutStacks();
  });
  $("btn-flyout-search-hf")?.addEventListener("click", () => {
    closeAllFlyouts();
    state.hubSubtab = "hf";
    switchTab("models");
  });
  $("btn-open-model-hub")?.addEventListener("click", () => {
    closeAllFlyouts();
    state.hubSubtab = "installed";
    switchTab("models");
  });
  $("btn-transfer-pill")?.addEventListener("click", () => {
    state.hubSubtab = "transfers";
    switchTab("models");
  });
  $("set-krea2-auto-dl")?.addEventListener("change", (e) => {
    state.krea2.auto_download_edit_loras = e.target.value;
    scheduleAutoSave(true);
  });
  $("set-krea2-lora-rank")?.addEventListener("change", (e) => {
    state.krea2.preferred_lora_rank = e.target.value;
    scheduleAutoSave(true);
  });
  bindModelsHubUI();

  $("btn-preflight-chunked")?.addEventListener("click", () => {
    state.attention.qkv_mode = "chunked";
    syncControlsFromState();
    scheduleAutoSave(true);
    flashSettingsApplied();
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
  bindChk("att-protect-audio", (v) => { state.attention.protect_audio = v; });
  bindChk("att-protect-prefix", (v) => { state.attention.protect_prefix = v; });
  bindChk("att-auto-guard", (v) => { state.attention.auto_vram_guard = v; });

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
    if (state.activeModality === "image" && getActiveImageAdapter() === "krea2_turbo_kredit") {
      state.krea2.steps = 8;
      if ($("pipe-steps")) $("pipe-steps").value = "8";
      if ($("composer-steps")) $("composer-steps").value = "8";
      return;
    }
    const next = clampSteps(rawVal);
    if (state.activeModality === "image") {
      if (getActiveImageAdapter() === "moss_image") state.moss_image.steps = next;
      else state.h3_image.steps = next;
    } else {
      state.steps = next;
    }
    if ($("pipe-steps") && Number($("pipe-steps").value) !== next) $("pipe-steps").value = next;
    if ($("composer-steps") && Number($("composer-steps").value) !== next) $("composer-steps").value = next;
    renderGenerationPresets();
    scheduleAutoSave(immediate);
    flashSettingsApplied();
  };
  const setMpSynced = (rawVal, immediate = false) => {
    const imgAdapterNow = state.activeModality === "image" ? getActiveImageAdapter() : null;
    const isH3Img = imgAdapterNow === "minimax_h3_image";
    const isMossImg = imgAdapterNow === "moss_image";
    const next = isMossImg
      ? (() => { const n = Math.round(Math.max(0.25, Math.min(4.0, Number(rawVal) || 1.0)) * 10) / 10; return n; })()
      : clampMegapixels(rawVal, isH3Img ? 16.0 : 2.0);
    if (state.activeModality === "image") {
      if (isMossImg) state.moss_image.megapixels = next;
      else if (isH3Img) state.h3_image.megapixels = next;
      else state.krea2.megapixels = next;
    } else {
      state.megapixels = next;
    }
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
  bindSel("pipe-sampler", (v) => {
    if (state.activeModality === "image") {
      if (getActiveImageAdapter() === "moss_image") state.moss_image.sampler_name = v;
      else if (getActiveImageAdapter() === "minimax_h3_image") state.h3_image.sampler_name = v;
      else {
        state.krea2.sampler_name = "euler";
        if ($("pipe-sampler")) $("pipe-sampler").value = "euler";
      }
    } else {
      state.samplerName = v;
    }
    renderGenerationPresets();
  });
  bindSel("pipe-scheduler", (v) => {
    if (state.activeModality === "image") {
      if (getActiveImageAdapter() === "moss_image") state.moss_image.scheduler = v;
      else if (getActiveImageAdapter() === "minimax_h3_image") state.h3_image.scheduler = v;
      else {
        state.krea2.scheduler = "simple";
        if ($("pipe-scheduler")) $("pipe-scheduler").value = "simple";
      }
    } else {
      state.scheduler = v;
    }
    renderGenerationPresets();
  });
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
  bindSel("pipe-unet-dtype", (v) => { state.unetWeightDtype = v; syncActiveH3StackOverrides(); });
  bindSel("pipe-compute-dtype", (v) => { state.computeDtype = v; syncActiveH3StackOverrides(); });
  bindSel("pipe-h3-snap", (v) => { state.h3SnapMode = v; updateDurationReadout(); renderChat(); });
  bindSel("pipe-clip-device", (v) => { state.clipDevice = v; syncActiveH3StackOverrides(); });
  bindChk("pipe-fp16-accum", (v) => { state.enableFp16Accumulation = v; syncActiveH3StackOverrides(); });

  // CF Loras Drawer
  $("lora-quant-mode").addEventListener("change", (e) => {
    state.loraQuantizedLayers = e.target.value;
    scheduleAutoSave(true);
  });
  $("btn-add-lora").addEventListener("click", (e) => {
    e.stopPropagation();
    openLoraPicker(e.currentTarget, "", (chosen) => {
      getActiveLoras().push({ on: true, lora: chosen, strength: 1.0 });
      renderLoraRows();
      lorasChanged();
    });
  });

  // Settings modal (tabbed, auto-saves on every change too)
  const closeModal = () => $("settings-modal").classList.add("hidden");
  $("btn-open-settings").addEventListener("click", () => openSettingsModal("general"));
  $("btn-close-settings").addEventListener("click", closeModal);
  $("btn-save-settings").addEventListener("click", async () => {
    await flushAutoSave();
    closeModal();
  });
  document.querySelectorAll("#settings-tab-seg [data-settings-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchSettingsTab(btn.dataset.settingsTab));
  });
  for (const id of [
    "set-ref-image-size", "set-ref-video-size", "set-ref-qwen-size",
    "set-encode-cache", "set-lp-enabled", "set-lp-tae", "set-lp-res", "set-lp-cadence",
    "set-img-compile-dit",
    "set-pip-auto-open",
    "set-krea2-preview-enabled", "set-krea2-preview-method", "set-krea2-preview-size",
    "set-comfy-ram-profile", "set-comfy-cache-mode", "set-comfy-disable-pinning",
    "set-comfy-ram-active", "set-comfy-ram-inactive", "set-comfy-lru-size", "set-comfy-vram-headroom",
    "set-comfy-prefetch", "set-comfy-prefetch-max",
    "set-llm-max-tokens", "set-llm-vfps",
  ]) {
    $(id)?.addEventListener("change", () => {
      if (id === "set-pip-auto-open") {
        state.pipAutoOpen = !!$("set-pip-auto-open")?.checked;
        pip.setAutoOpen(state.pipAutoOpen);
      }
      if (id === "set-krea2-preview-enabled") {
        state.krea2.native_preview_enabled = !!$("set-krea2-preview-enabled")?.checked;
      } else if (id === "set-krea2-preview-method") {
        state.krea2.native_preview_method = $("set-krea2-preview-method")?.value || "auto";
      } else if (id === "set-krea2-preview-size") {
        state.krea2.native_preview_size = Number($("set-krea2-preview-size")?.value || 512);
      } else if (id === "set-comfy-ram-profile") {
        state.comfy.ram_profile = $("set-comfy-ram-profile")?.value || "auto";
        updateComfyCustomVisibility();
      } else if (id === "set-comfy-cache-mode") {
        state.comfy.cache_mode = $("set-comfy-cache-mode")?.value || "auto";
        updateComfyCustomVisibility();
      } else if (id === "set-comfy-disable-pinning") {
        state.comfy.disable_pinned_memory = $("set-comfy-disable-pinning")?.value || "auto";
      } else if (id === "set-comfy-ram-active") {
        state.comfy.cache_ram_active_gb = Number($("set-comfy-ram-active")?.value || 0);
      } else if (id === "set-comfy-ram-inactive") {
        state.comfy.cache_ram_inactive_gb = Number($("set-comfy-ram-inactive")?.value || 0);
      } else if (id === "set-comfy-lru-size") {
        state.comfy.cache_lru_size = Number($("set-comfy-lru-size")?.value || 2);
      } else if (id === "set-comfy-vram-headroom") {
        state.comfy.vram_headroom_gb = Number($("set-comfy-vram-headroom")?.value ?? 1.0);
      } else if (id === "set-comfy-prefetch") {
        state.comfy.prefetch_weights = !!$("set-comfy-prefetch")?.checked;
        if ($("set-comfy-prefetch-max")) $("set-comfy-prefetch-max").disabled = !state.comfy.prefetch_weights;
      } else if (id === "set-img-compile-dit") {
        const cm = $("set-img-compile-dit")?.value || "off";
        state.krea2.compile_dit = cm;
        state.h3_image.compile_dit = cm;
      } else if (id === "set-comfy-prefetch-max") {
        state.comfy.prefetch_max_gib = Math.max(0, Math.min(64, Number($("set-comfy-prefetch-max")?.value ?? 16)));
      }
      scheduleAutoSave(true);
    });
  }
  $("btn-set-hf-token-save")?.addEventListener("click", async () => {
    const inp = $("set-hf-token-input");
    const token = (inp?.value || "").trim();
    if (!token) return;
    const res = await api("/api/hf/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    if (state.bootstrap) state.bootstrap.hf_token = res.hf_token;
    if (inp) inp.value = "";
    renderHfTokenStatus();
    flashSettingsApplied();
  });
  $("btn-set-hf-token-clear")?.addEventListener("click", async () => {
    const res = await api("/api/hf/token", { method: "DELETE" });
    if (state.bootstrap) state.bootstrap.hf_token = res.hf_token;
    renderHfTokenStatus();
    flashSettingsApplied();
  });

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

  // Server restart: only the Studio process cycles (supervisor relaunches it);
  // the in-memory session dies with it, so poll / until it answers, then reload for a fresh one.
  $("btn-restart-server")?.addEventListener("click", async (e) => {
    if (!confirm("Restart the Keystone server?\n\nOnly the Studio server restarts — ComfyUI and Berth keep running. The page reloads once it is back.")) return;
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      const res = await api("/api/system/restart", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true }),
      });
      if (!res?.restarting) throw new Error("Server did not accept the restart request.");
      $("restart-btn-label").textContent = "Restarting…";
      const deadline = Date.now() + 90_000;
      const poll = async () => {
        if (Date.now() > deadline) {
          btn.disabled = false;
          $("restart-btn-label").textContent = "Restart";
          toast("Server has not come back within 90s. Reload the page manually, or check the start_stack terminal.", { tone: "error", ms: 20000 });
          return;
        }
        try {
          const r = await fetch("/", { credentials: "same-origin" });
          if (r.ok) { window.location.reload(); return; }
        } catch {}
        setTimeout(poll, 1000);
      };
      setTimeout(poll, 1200);
    } catch (err) {
      console.error("Server restart failed:", err);
      btn.disabled = false;
      toast(err?.message || "Server restart failed.", { tone: "error" });
    }
  });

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
  $("btn-vault-rotate")?.addEventListener("click", async () => {
    const btn = $("btn-vault-rotate");
    const statusEl = $("vault-rotate-status");
    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Rotating DEK & re-encrypting database…";
    try {
      const res = await api("/api/vault/rotate", { method: "POST" });
      if (statusEl) {
        statusEl.textContent = `Rotated (key ${res.dek_id || "ok"} · ${res.reencrypted_fields ?? 0} fields re-encrypted)`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Rotation failed: ${err.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // Composer controls
  $("preset-select").addEventListener("change", (e) => {
    if (state.activeModality === "image") {
      if (getActiveImageAdapter() === "moss_image") {
        state.moss_image.prompt_preset = e.target.value;
        syncConversationMeta({ preset: state.moss_image.prompt_preset });
      } else if (getActiveImageAdapter() === "minimax_h3_image") {
        state.h3_image.prompt_preset = e.target.value;
        syncConversationMeta({ preset: state.h3_image.prompt_preset });
      } else {
        state.krea2.prompt_preset = e.target.value;
        syncConversationMeta({ preset: state.krea2.prompt_preset });
      }
    } else {
      state.promptPreset = e.target.value;
      syncConversationMeta({ preset: state.promptPreset });
    }
    syncSequenceToggle();
    scheduleAutoSave(true);
  });
  $("btn-attach").addEventListener("click", () => $("file-input").click());
  $("btn-bbox")?.addEventListener("click", openBBoxEditor);
  $("bbox-modal")?.addEventListener("click", (e) => { if (e.target.id === "bbox-modal") $("bbox-modal").classList.add("hidden"); });
  $("btn-subjects")?.addEventListener("click", () => clusterUI.openPicker({
    anchor: $("btn-subjects"),
    title: "Subjects for this conversation",
    mode: "toggle",
    isOn: (sid) => state.subjectIds.includes(sid),
    onToggle: (sid, on) => setSubjectPicked(sid, on),
  }));
  composerMentions = clusterUI.attachAutocomplete($("composer-input"), { onChange: renderSubjectStrip });
  $("composer-input")?.addEventListener("input", renderSubjectStrip);
  clusterUI.bindPanel();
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
      composerSubmit(false);
    }
  });

  $("btn-aspect").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleFlyout("aspect");
  });
  document.addEventListener("click", (e) => {
    if (performance.now() < _suppressFlyoutCloseUntil) return;
    const target = e.target;
    const path = typeof e.composedPath === "function" ? e.composedPath() : [target];
    if (path.some((n) => n instanceof Element && (n.classList?.contains("cflr-picker") || n.id === "fs-modal"))) return;
    for (const cfg of Object.values(FLYOUT_MAP)) {
      const panel = $(cfg.panel);
      const btn = $(cfg.btn);
      if (panel && !panel.classList.contains("hidden")) {
        if (path.includes(panel) || path.includes(btn) || panel.contains(target) || btn === target || btn?.contains(target)) return;
      }
    }
    closeAllFlyouts();
  });
  window.addEventListener("pagehide", () => {
    if (_studioResetInFlight || !state.bootstrap?.config) return;
    if (state.saveTimer || _saveQueued) {
      if (state.saveTimer) {
        clearTimeout(state.saveTimer);
        state.saveTimer = null;
      }
      _saveQueued = false;
      try {
        fetch("/api/settings", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          credentials: "same-origin",
          keepalive: true,
          body: JSON.stringify(buildSettingsPayload()),
        }).catch(() => {});
      } catch {}
    }
  });
  wireLightboxUI();
  document.addEventListener("keydown", (e) => {
    const lb = $("media-lightbox");
    const lbOpen = lb && !lb.classList.contains("hidden");
    if (lbOpen) {
      if (e.key === "Escape") {
        e.preventDefault();
        closeLightbox();
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepLightbox(-1);
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stepLightbox(1);
        return;
      }
      if (e.key === " ") {
        const vid = $("lb-video");
        if (vid && !vid.classList.contains("hidden")) {
          e.preventDefault();
          if (vid.paused) vid.play().catch(() => {});
          else vid.pause();
          return;
        }
      }
    }
    if (e.key !== "Escape") return;
    const picker = document.querySelector(".cflr-picker");
    if (picker) { picker.remove(); return; }
    if ($("fs-modal") && !$("fs-modal").classList.contains("hidden")) {
      $("fs-modal").classList.add("hidden");
      return;
    }
    if ($("reset-confirm-modal") && !$("reset-confirm-modal").classList.contains("hidden")) {
      $("reset-confirm-modal").classList.add("hidden");
      return;
    }
    if ($("custom-theme-modal") && !$("custom-theme-modal").classList.contains("hidden")) {
      closeCustomThemeModal(false);
      return;
    }
    if ($("stack-editor-modal") && !$("stack-editor-modal").classList.contains("hidden")) {
      $("stack-editor-modal").classList.add("hidden");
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
      state.duration = Math.max(0.5, Math.min(H3_MAX_SECONDS, parsed));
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
    state.duration = Math.max(0.5, Math.min(H3_MAX_SECONDS, parsed));
    $("composer-duration").value = state.duration;
    updateDurationReadout();
    scheduleAutoSave(true);
    flashSettingsApplied();
  });

  // Mousewheel steppers on Resolution (MP), Steps, Duration (s), and Seed pills
  attachWheelStepper($("mp-pill-wrap"), $("composer-mp"), {
    step: () => (state.activeModality === "image" && getActiveImageAdapter() === "minimax_h3_image" ? 0.5 : 0.1),
    shiftStep: () => (state.activeModality === "image" && getActiveImageAdapter() === "minimax_h3_image" ? 1.0 : 0.2),
    min: () => (state.activeModality === "image" && getActiveImageAdapter() === "minimax_h3_image" ? 0.5 : 0.1),
    max: () => (state.activeModality === "image" && getActiveImageAdapter() === "minimax_h3_image" ? 16.0 : 2.0),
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
    max: H3_MAX_SECONDS,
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
    if (state.chatStreaming || state.sequenceRun) {
      if (state.sequenceRun) state.sequenceRun.stopped = true;
      cancelActiveGeneration("chat");
    } else {
      composerSubmit(false);
    }
  });
  $("btn-direct-create").addEventListener("click", () => composerSubmit(true));
  $("btn-sequence").addEventListener("click", () => setSequenceMode(!state.sequenceMode));
  const setUpscale = (on, mp = state.upscaleMp, immediate = true) => {
    state.upscale = !!on;
    state.upscaleMp = Math.max(0.5, Math.min(2.0, clampMegapixels(mp)));
    syncModalityUI();
    updatePreflightVramUI();
    scheduleAutoSave(immediate);
  };
  $("btn-upscale")?.addEventListener("click", () => setUpscale(!state.upscale));
  $("composer-upscale-mp")?.addEventListener("change", () => setUpscale(true, $("composer-upscale-mp").value));
  attachWheelStepper($("upscale-pill-wrap"), $("composer-upscale-mp"), {
    step: 0.1,
    shiftStep: 0.2,
    min: 0.5,
    max: 2.0,
    decimals: 1,
    onChange: (next) => setUpscale(true, next, false),
  });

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
  renderTransferPill();
  applyTheme(state.theme, false);
  updateSidebarLlmBadge();
  const v = state.bootstrap.vault || { unlocked: true };
  setVaultUI(!!v.unlocked, v.error || "");
  if (!v.unlocked) return;
  clusterUI.load().catch((err) => console.warn("Reference Cluster load failed:", err));
  state.conversations = state.bootstrap.conversations || [];
  state.jobs = state.bootstrap.jobs || [];
  renderConversations();
  renderQueueDrawer();
  if (state.conversations.length) {
    await selectConversation(state.conversations[0].id, { restoreConvSettings: false });
  } else {
    renderChat();
  }
}

async function init() {
  applyTheme(state.theme, false);
  try {
    const sidebarPref = localStorage.getItem("keystone_sidebar_collapsed");
    // No explicit pref on a narrow viewport: start on the rail; expanding there opens the drawer.
    if (sidebarPref === "1" || (sidebarPref === null && window.innerWidth <= 900)) {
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

function shortLlmName(p) {
  if (!p) return "none";
  const base = String(p).split("/").pop() || p;
  return base.replace(/\.(gguf|ninfer|basalt)$/i, "");
}

function updateSidebarLlmBadge() {
  if (!state.bootstrap?.config?.llm) return;
  const llm = state.bootstrap.config.llm;
  const shortText = llm.backend === "ninfer"
    ? `NInfer · ${shortLlmName(llm.ninfer_model_path)}`
    : llm.backend === "basalt"
    ? `Basalt · ${shortLlmName(llm.basalt_model_path)}`
    : `llama.cpp · ${shortLlmName(llm.model_path)}`;
  const sum = $("summary-llm");
  if (sum) {
    sum.textContent = shortText;
  }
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

function _appendGroupedOptions(sel, items, makeLabel) {
  const list = items || [];
  const groups = new Map();
  list.forEach((it) => {
    const g = it.group || "Root";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(it);
  });
  const useGroups = groups.size > 1 || (groups.size === 1 && !groups.has("Root"));
  for (const [gname, entries] of groups.entries()) {
    const parent = useGroups ? document.createElement("optgroup") : sel;
    if (useGroups) parent.label = gname;
    entries.forEach((it) => {
      const opt = document.createElement("option");
      opt.value = it.path;
      opt.textContent = makeLabel(it);
      parent.appendChild(opt);
    });
    if (useGroups) sel.appendChild(parent);
  }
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
  _appendGroupedOptions(sel, items, (it) => {
    const tags = Array.isArray(it.badges) && it.badges.length
      ? ` · ${it.badges.join(" · ")}`
      : `${it.has_vision ? " · vision" : ""}${it.mtp ? " · MTP" : ""}${it.dflash ? " · DFlash" : ""}${it.spec_type ? ` · ${it.spec_type.replace(/^draft-/, "").toUpperCase()}` : ""}`;
    return `${it.name} (${it.size_gib} GiB${tags})`;
  });
  if (currentPath && ![...sel.options].some((o) => o.value === currentPath)) {
    const opt = document.createElement("option");
    opt.value = currentPath;
    opt.textContent = `${shortLlmName(currentPath)} (configured)`;
    sel.appendChild(opt);
  }
  sel.value = currentPath || (sel.options[0]?.value || "");
}

let _llmPaneBackend = "";

function setLlmBackendPane(backend) {
  _llmPaneBackend = ["ninfer", "basalt"].includes(backend) ? backend : "llamacpp";
  const ni = _llmPaneBackend === "ninfer";
  for (const name of ["llamacpp", "ninfer", "basalt"]) {
    const on = name === _llmPaneBackend;
    $(`llm-pane-${name}`)?.classList.toggle("hidden", !on);
    const b = $(`btn-backend-${name}`);
    if (!b) continue;
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", on ? "true" : "false");
  }
  // The video FPS field means frames-per-second sampled for either engine.
  $("row-ninfer-drafter")?.classList.toggle("hidden", !ni || $("llm-spec-ni")?.value !== "dspine");
}

function fillNinferSelect(selId, items, currentPath, noneLabel = "") {
  const sel = $(selId);
  if (!sel) return;
  sel.innerHTML = "";
  if (noneLabel) {
    const o = document.createElement("option");
    o.value = "";
    o.textContent = noneLabel;
    sel.appendChild(o);
  }
  _appendGroupedOptions(sel, items, (it) => {
    const tags = (it.badges || []).length ? ` · ${it.badges.join(" · ")}` : "";
    return `${it.name} (${it.size_gib} GiB${tags})`;
  });
  if (currentPath && ![...sel.options].some((o) => o.value === currentPath)) {
    const o = document.createElement("option");
    o.value = currentPath;
    o.textContent = `${shortLlmName(currentPath)} (configured)`;
    sel.appendChild(o);
  }
  sel.value = currentPath || (sel.options[0]?.value || "");
}

function syncSpecSelectOptions(selId, supportedModes) {
  const sel = $(selId);
  if (!sel || !Array.isArray(supportedModes) || !supportedModes.length) return;
  const byMode = new Map(supportedModes.map((m) => [m.mode, m]));
  [...sel.options].forEach((opt) => {
    if (!opt.dataset.baseLabel) opt.dataset.baseLabel = opt.textContent;
    const info = byMode.get(opt.value);
    if (!info) return;
    if (opt.value === "auto") {
      opt.textContent = info.label || opt.dataset.baseLabel;
      opt.disabled = false;
      opt.title = info.reason || "";
      return;
    }
    const alwaysOn = opt.value === "off" || opt.value === "ngram-mod" || opt.value === "lookup";
    opt.disabled = !alwaysOn && !info.available;
    opt.title = info.reason || "";
    opt.textContent = opt.disabled
      ? `${opt.dataset.baseLabel} (unavailable)`
      : (info.recommended ? `${opt.dataset.baseLabel} ★` : opt.dataset.baseLabel);
  });
}

function updateLlamacppBadges() {
  const el = $("llamacpp-model-badges");
  const items = state.bootstrap?.config?.discovered_models?.llm_gguf_items || [];
  const it = items.find((x) => x.path === $("sel-gguf-model")?.value);
  if (!it) {
    if (el) el.textContent = items.length ? "" : "No .gguf models found in the LLM folders.";
    return;
  }
  syncSpecSelectOptions("llm-spec-lc", it.supported_spec_modes || []);
  if (!el) return;
  const parts = [];
  if (it.arch) parts.push(`arch: ${it.arch}`);
  if (it.quant_label) parts.push(`quant: ${it.quant_label}`);
  if (it.context_length) parts.push(`max ctx: ${Math.round(it.context_length / 1024)}K`);
  if (it.companion_mmproj) parts.push(`vision: ${shortLlmName(it.companion_mmproj)}`);
  if (it.spec_summary) parts.push(`spec: ${it.spec_summary}`);
  if (it.is_fp4_emulated) parts.push("⚠ FP4 runs emulated on RTX 3090 (slow)");
  el.textContent = parts.join(" · ");
}

function updateNinferBadges() {
  const el = $("ninfer-model-badges");
  const items = state.bootstrap?.config?.discovered_models?.ninfer_items || [];
  const it = items.find((x) => x.path === $("sel-ninfer-model")?.value);
  if (!it) {
    if (el) el.textContent = items.length ? "" : "No .ninfer models found in the LLM folders.";
    return;
  }
  syncSpecSelectOptions("llm-spec-ni", it.supported_spec_modes || []);
  if (!el) return;
  const comps = (it.components || []).join(", ");
  const specStr = it.spec_summary ? ` · spec: ${it.spec_summary}` : "";
  el.textContent = `Components: ${comps || "unknown"}${specStr}${it.source === "filename" ? " (from filename)" : ""}`;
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
  if ($("dot-bin-llamacpp")) $("dot-bin-llamacpp").className = `dot ${lcOk ? "dot-green" : "dot-amber"}`;

  const niOk = Boolean(be.ninfer?.available);
  if ($("dot-bin-ninfer")) $("dot-bin-ninfer").className = `dot ${niOk ? "dot-green" : "dot-amber"}`;
  if ($("dot-bin-basalt")) $("dot-bin-basalt").className = `dot ${be.basalt?.available ? "dot-green" : "dot-amber"}`;
  if ($("llm-bin-status")) {
    $("llm-bin-status").textContent = `llama-server: ${be.llamacpp?.binary || "not found"} · ninfer-serve: ${be.ninfer?.binary || "not found"} · basalt: ${be.basalt?.binary || "not found"}`;
  }
  fillNinferSelect("sel-ninfer-model", disc.ninfer_items || [], llm.ninfer_model_path || "");
  fillNinferSelect("sel-ninfer-ngram", disc.ninfer_ngram_tables || [], llm.ninfer_ngram_table || "", "auto (beside the model)");
  const drafterPool = (disc.ninfer_drafters && disc.ninfer_drafters.length) ? disc.ninfer_drafters : (disc.ninfer_items || []);
  fillNinferSelect("sel-ninfer-drafter", drafterPool, llm.ninfer_draft_model || "", "None");
  if ($("llm-ctx-ni")) $("llm-ctx-ni").value = llm.ninfer_context_length ?? 32768;
  if ($("llm-kv-ni")) $("llm-kv-ni").value = llm.ninfer_kv_dtype || "int8";
  if ($("llm-think-ni")) $("llm-think-ni").value = llm.reasoning_strength || "high";
  if ($("llm-spec-ni")) $("llm-spec-ni").value = llm.ninfer_spec || "auto";
  if ($("llm-experts-ni")) $("llm-experts-ni").value = llm.ninfer_expert_residency || "auto";
  if ($("llm-vis-res-ni")) $("llm-vis-res-ni").value = llm.ninfer_vision_residency || "auto";
  if ($("llm-draft-ni")) $("llm-draft-ni").value = llm.ninfer_draft_tokens ?? 0;
  if ($("llm-ngram-draft-ni")) $("llm-ngram-draft-ni").value = llm.ninfer_ngram_draft_tokens ?? -1;
  if ($("llm-vision-ni")) $("llm-vision-ni").checked = llm.ninfer_vision !== false;
  if ($("llm-native-video-ni")) $("llm-native-video-ni").checked = llm.ninfer_native_video !== false;
  if ($("llm-fast-prefill-ni")) $("llm-fast-prefill-ni").checked = llm.ninfer_fast_prefill !== false;
  if ($("llm-no-prefill-a8-ni")) $("llm-no-prefill-a8-ni").checked = llm.ninfer_no_prefill_a8 === true;
  if ($("llm-prefill-cublas-ni")) $("llm-prefill-cublas-ni").checked = llm.ninfer_prefill_cublas !== false;
  if ($("llm-suspend-ni")) $("llm-suspend-ni").checked = llm.ninfer_suspend !== false;
  fillNinferSelect("sel-basalt-model", disc.basalt_items || [], llm.basalt_model_path || "");
  if ($("llm-ctx-ba")) $("llm-ctx-ba").value = llm.basalt_context_length ?? 32768;
  if ($("llm-kv-ba")) $("llm-kv-ba").value = llm.basalt_kv || "int8";
  if ($("llm-think-ba")) $("llm-think-ba").value = llm.reasoning_strength || "high";
  if ($("llm-vision-ba")) $("llm-vision-ba").checked = llm.basalt_vision !== false;
  setLlmBackendPane(_llmPaneBackend || llm.backend || "llamacpp");
  updateNinferBadges();

  fillSelectWithItems("sel-gguf-model", disc.llm_gguf_items || [], llm.model_path || "");
  fillSelectWithItems("sel-mmproj-model", disc.mmproj_items || [], llm.mmproj_path || "", "None (text-only)");
  fillSelectWithItems("sel-draft-model", disc.draft_gguf_items || [], llm.draft_model_path || "", "auto (beside / compatible model, or none)");

  if ($("llm-ctx-lc")) $("llm-ctx-lc").value = llm.context_length ?? 32768;
  if ($("llm-kv-lc")) $("llm-kv-lc").value = llm.kv_cache_type || "q8_0";
  if ($("llm-think-lc")) $("llm-think-lc").value = llm.reasoning_strength || "high";
  // Older configs say "ngram" (no <option> for it): show it as the ngram-mod it runs as.
  if ($("llm-spec-lc")) $("llm-spec-lc").value = (llm.speculation === "ngram" ? "ngram-mod" : llm.speculation) || "auto";
  if ($("llm-draft-max-lc")) $("llm-draft-max-lc").value = llm.spec_draft_n_max ?? 0;
  if ($("llm-cache-reuse-lc")) $("llm-cache-reuse-lc").value = llm.cache_reuse ?? 256;
  if ($("llm-cpu-embed-lc")) $("llm-cpu-embed-lc").checked = Boolean(llm.cpu_embed);
  if ($("llm-cpu-mmproj-lc")) $("llm-cpu-mmproj-lc").checked = Boolean(llm.cpu_mmproj);
  updateLlamacppBadges();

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
  $("fs-modal-title").textContent = kind === "comfy" ? "Select ComfyUI Model Store Folder" : "Select LLM (GGUF) Folder";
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
    row.innerHTML = `<span class="fs-entry-name">📁 ${escapeHtml(ent.name)}</span><div class="fs-badges">${badges.join("")}</div>`;
    row.addEventListener("click", () => browseFs(ent.path));
    list.appendChild(row);
  });
}

function bindKeystoneStoresUI() {
  $("btn-add-comfy-dir")?.addEventListener("click", () => {
    const cur = state.bootstrap?.config?.model_stores?.comfy_model_dirs?.[0] || "/mnt";
    openFolderPicker("comfy", cur);
  });
  $("btn-add-llm-dir")?.addEventListener("click", () => {
    const cur = state.bootstrap?.config?.model_stores?.llm_model_dirs?.[0] || "/mnt";
    openFolderPicker("llm", cur);
  });

  $("btn-backend-llamacpp")?.addEventListener("click", () => setLlmBackendPane("llamacpp"));
  $("btn-backend-ninfer")?.addEventListener("click", () => setLlmBackendPane("ninfer"));
  $("btn-backend-basalt")?.addEventListener("click", () => setLlmBackendPane("basalt"));
  document.querySelectorAll("[data-llm-preset]").forEach((b) => {
    b.addEventListener("click", async () => {
      const statusEl = $("llm-apply-status");
      const label = b.textContent.replace(/^Preset:\s*/, "").trim();
      if (statusEl) statusEl.textContent = `Applying preset ${label}…`;
      try {
        const res = await api("/api/llm/preset", { method: "POST", body: JSON.stringify({ preset: b.dataset.llmPreset }) });
        state.bootstrap.config = res.config;
        state.bootstrap.config.discovered_models = res.discovered_models;
        const be = res.config?.llm?.backend;
        if (be) setLlmBackendPane(be);
        renderModelStoresModal();
        if (statusEl) statusEl.textContent = res.ok
          ? `Preset active: ${label}${res.note ? ` · ${res.note}` : res.model_ready === false ? " · loading in background (chat starts when ready)" : ""}`
          : (res.note || res.error || "Preset failed — check config");
      } catch (err) {
        if (statusEl) statusEl.textContent = `Preset error: ${err.message}`;
      }
    });
  });
  $("sel-gguf-model")?.addEventListener("change", () => {
    const items = state.bootstrap?.config?.discovered_models?.llm_gguf_items || [];
    const it = items.find((x) => x.path === $("sel-gguf-model")?.value);
    if (it && $("sel-mmproj-model")) {
      $("sel-mmproj-model").value = it.companion_mmproj || "";
    }
    if ($("sel-draft-model")) {
      $("sel-draft-model").value = "";
    }
    updateLlamacppBadges();
  });
  $("sel-ninfer-model")?.addEventListener("change", () => {
    const items = state.bootstrap?.config?.discovered_models?.ninfer_items || [];
    const it = items.find((x) => x.path === $("sel-ninfer-model")?.value);
    if (it && $("sel-ninfer-ngram")) {
      $("sel-ninfer-ngram").value = it.companion_ngram_table || "";
    }
    updateNinferBadges();
  });
  $("llm-spec-ni")?.addEventListener("change", () => setLlmBackendPane(_llmPaneBackend));

  $("btn-apply-llm")?.addEventListener("click", async () => {
    const btn = $("btn-apply-llm");
    const statusEl = $("llm-apply-status");
    const ni = _llmPaneBackend === "ninfer";
    const ba = _llmPaneBackend === "basalt";
    btn.disabled = true;
    if (statusEl) statusEl.textContent = `Applying ${ni ? "NInfer" : ba ? "Basalt" : "llama.cpp"} config & syncing Berth…`;
    try {
      const maxTokens = Number($("set-llm-max-tokens")?.value || 8192);
      const videoFps = Number($("set-llm-vfps")?.value || 2.0);
      const payload = ni
        ? {
            backend: "ninfer",
            ninfer_model_path: $("sel-ninfer-model").value,
            ninfer_ngram_table: $("sel-ninfer-ngram").value,
            ninfer_context_length: parseInt($("llm-ctx-ni").value || "32768", 10),
            ninfer_kv_dtype: $("llm-kv-ni").value,
            reasoning_strength: $("llm-think-ni").value,
            max_tokens: maxTokens,
            video_fps: videoFps,
            ninfer_spec: $("llm-spec-ni").value || "auto",
            ninfer_expert_residency: $("llm-experts-ni").value || "auto",
            ninfer_vision_residency: $("llm-vis-res-ni")?.value || "auto",
            ninfer_draft_tokens: parseInt($("llm-draft-ni").value || "0", 10),
            ninfer_ngram_draft_tokens: parseInt($("llm-ngram-draft-ni").value || "-1", 10),
            ninfer_draft_model: $("sel-ninfer-drafter").value,
            ninfer_vision: $("llm-vision-ni").checked,
            ninfer_native_video: $("llm-native-video-ni").checked,
            ninfer_fast_prefill: $("llm-fast-prefill-ni")?.checked ?? true,
            ninfer_no_prefill_a8: $("llm-no-prefill-a8-ni")?.checked ?? false,
            ninfer_prefill_cublas: $("llm-prefill-cublas-ni")?.checked ?? true,
            ninfer_suspend: $("llm-suspend-ni").checked,
          }
        : ba
        ? {
            backend: "basalt",
            basalt_model_path: $("sel-basalt-model").value,
            basalt_context_length: parseInt($("llm-ctx-ba").value || "32768", 10),
            basalt_kv: $("llm-kv-ba").value,
            basalt_vision: $("llm-vision-ba").checked,
            reasoning_strength: $("llm-think-ba").value,
            max_tokens: maxTokens,
            video_fps: videoFps,
          }
        : {
            backend: "llamacpp",
            model_path: $("sel-gguf-model").value,
            mmproj_path: $("sel-mmproj-model").value,
            draft_model_path: $("sel-draft-model")?.value || "",
            context_length: parseInt($("llm-ctx-lc").value || "32768", 10),
            kv_cache_type: $("llm-kv-lc").value,
            reasoning_strength: $("llm-think-lc").value,
            max_tokens: maxTokens,
            video_fps: videoFps,
            speculation: $("llm-spec-lc")?.value || "auto",
            spec_draft_n_max: parseInt($("llm-draft-max-lc")?.value || "0", 10),
            cache_reuse: parseInt($("llm-cache-reuse-lc")?.value || "256", 10),
            cpu_embed: $("llm-cpu-embed-lc").checked,
            cpu_mmproj: $("llm-cpu-mmproj-lc").checked,
          };
      const res = await api("/api/llm/apply", { method: "POST", body: JSON.stringify(payload) });
      state.bootstrap.config = res.config;
      state.bootstrap.config.discovered_models = res.discovered_models;
      renderModelStoresModal();
      if (statusEl) {
        const sp = res.speculation || {};
        const fmtSpec = (s) => {
          const t = s.type || "";
          const n = s.draft_n_max ? ` ×${s.draft_n_max}` : "";
          if (t === "draft-mtp") return `MTP${n}`;
          if (t === "draft-dflash") return `DFlash${n}`;
          if (t === "draft-dflash2") return `DFlash2${n}`;
          if (t === "draft-dspark") return `DSpark${n}`;
          if (t === "draft-lilicorr") return `LiLiCorr${n}`;
          return t;
        };
        const specTag = sp.type && sp.type !== "none"
          ? ` · ${fmtSpec(sp)}${sp.source === "filename" ? " (from filename)" : ""}`
          : (sp.detail ? ` · speculation off (${sp.detail})` : "");
        const label = ni
          ? `NInfer · ${shortLlmName(payload.ninfer_model_path)}${specTag}${sp.expert_residency ? ` · experts: ${sp.expert_residency}` : ""}${sp.suspend ? " · suspends on render" : ""}`
          : `${ba ? "Basalt" : "llama.cpp"} · ${shortLlmName(payload.basalt_model_path || payload.model_path)}${specTag}`;
        statusEl.textContent = res.ok
          ? (res.note
              ? `${label} · ${res.note}`
              : (res.model_ready === false
                  ? `Active (loading in background — chat starts when ready): ${label}`
                  : `Active: ${label}`))
          : (res.note || `Berth config warning: ${res.reload?.validation || "check config"}`);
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


// ==================== Model Stacks, HF Hub & Resumable Transfers ====================

function upsertDownloadInState(dl) {
  if (!dl || !dl.id) return;
  const idx = state.downloads.findIndex((d) => d.id === dl.id);
  if (idx >= 0) state.downloads[idx] = dl;
  else state.downloads.unshift(dl);
}

function fmtBytes(n) {
  const num = Number(n || 0);
  if (num >= 1024 ** 3) return `${(num / (1024 ** 3)).toFixed(2)} GB`;
  if (num >= 1024 ** 2) return `${(num / (1024 ** 2)).toFixed(1)} MB`;
  if (num >= 1024) return `${(num / 1024).toFixed(0)} KB`;
  return `${num} B`;
}

function renderTransferPill() {
  const pill = $("btn-transfer-pill");
  const txt = $("transfer-pill-text");
  if (!pill || !txt) return;
  const active = state.downloads.filter((d) => d.status === "downloading" || d.status === "queued");
  if (!active.length) {
    pill.classList.add("hidden");
    return;
  }
  pill.classList.remove("hidden");
  let done = 0;
  let total = 0;
  for (const d of active) {
    done += Number(d.bytes_done || 0);
    total += Number(d.bytes_total || d.expected_size || 0);
  }
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  txt.textContent = `↓ ${active.length} (${pct}%)`;
}

function switchSettingsTab(tab = "general") {
  state.settingsTab = tab || "general";
  document.querySelectorAll("#settings-tab-seg [data-settings-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.settingsTab === state.settingsTab);
  });
  ["general", "preview", "comfy", "vault"].forEach((k) => {
    $(`settings-pane-${k}`)?.classList.toggle("hidden", k !== state.settingsTab);
  });
}

function openSettingsModal(tab = "general") {
  switchSettingsTab(tab);
  updateComfyCustomVisibility();
  renderComfyFlagsPreview();
  renderHfTokenStatus();
  $("settings-modal")?.classList.remove("hidden");
}

function updateComfyCustomVisibility() {
  const prof = $("set-comfy-ram-profile")?.value || state.comfy.ram_profile || "auto";
  const cmode = $("set-comfy-cache-mode")?.value || state.comfy.cache_mode || "auto";
  const isCustom = prof === "custom";
  $("set-comfy-custom-grid")?.classList.toggle("hidden", !isCustom);
  if (isCustom) {
    $("wrap-comfy-lru-size")?.classList.toggle("hidden", cmode !== "lru");
    const showRam = cmode === "ram" || cmode === "auto";
    $("wrap-comfy-ram-active")?.classList.toggle("hidden", !showRam);
    $("wrap-comfy-ram-inactive")?.classList.toggle("hidden", !showRam);
  }
}

function renderComfyFlagsPreview() {
  const cl = state.bootstrap?.comfy_launch;
  const codeEl = $("set-comfy-flags-preview");
  const hwEl = $("set-comfy-hw-detected");
  const badgeEl = $("set-comfy-mode-badge");
  if (!cl) return;
  if (codeEl) codeEl.textContent = cl.summary || (cl.flags || []).join(" ") || "—";
  if (hwEl) hwEl.textContent = `${cl.total_ram_gb ?? "?"} GiB RAM · ${cl.vram_gib ?? "?"} GiB VRAM`;
  if (badgeEl) {
    const p = cl.ram_profile || state.comfy.ram_profile || "auto";
    badgeEl.textContent = p.charAt(0).toUpperCase() + p.slice(1);
  }
}

async function syncActiveH3StackOverrides() {
  const sid = state.activeVideoStackId;
  if (!sid) return;
  try {
    const res = await api(`/api/stacks/${encodeURIComponent(sid)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        components: {
          unet: state.unetName,
          clip: state.clipName,
          video_vae: state.videoVaeName,
          audio_vae: state.audioVaeName,
        },
        loader: {
          unet_weight_dtype: state.unetWeightDtype,
          compute_dtype: state.computeDtype,
          clip_device: state.clipDevice,
          enable_fp16_accumulation: !!state.enableFp16Accumulation,
        },
      }),
    });
    if (Array.isArray(res.stacks)) {
      state.stacks = res.stacks;
      renderFlyoutStacks();
      renderHubInstalled();
    }
  } catch (err) {
    console.warn("H3 stack sync skipped:", err);
  }
}

function renderFlyoutStacks() {
  const host = $("flyout-stack-cards");
  if (!host) return;
  const filterMod = state.stackFilter || "all";
  const q = (state.stackSearch || "").trim().toLowerCase();
  const visible = (state.stacks || []).filter((st) => {
    if (filterMod !== "all" && st.modality !== filterMod) return false;
    if (q && !(`${st.name} ${st.engine_badge} ${st.id}`.toLowerCase().includes(q))) return false;
    return true;
  });

  host.innerHTML = "";
  if (!visible.length) {
    host.innerHTML = `<div class="muted" style="font-size:12px;padding:8px;">No matching stacks. Search Hugging Face or open Model Hub.</div>`;
  } else {
    for (const st of visible) {
      const isActive = st.modality === state.activeModality && (
        (st.modality === "image" && st.id === state.activeImageStackId) ||
        (st.modality === "video" && st.id === state.activeVideoStackId)
      );
      const r = st.readiness || { ready: true, missing: [], missing_loras: [] };
      const missLora = (r.missing_loras || [])[0];
      let pillHtml = `<span class="readiness-pill ok">● Ready</span>`;
      if (!r.ready) {
        pillHtml = `<span class="readiness-pill warn">⚠ Missing core</span>`;
      } else if (st.adapter === "krea2_turbo_kredit" && missLora) {
        pillHtml = `<span class="readiness-pill warn">⚠ Missing ${escapeHtml(missLora.slot)}</span>`;
      }
      const card = document.createElement("div");
      card.className = `stack-card${isActive ? " active" : ""}`;
      card.innerHTML = `
        <div class="stack-card-top">
          <span class="stack-badge ${st.modality === "image" ? "img" : "vid"}">${st.modality === "image" ? "IMG" : "VID"}</span>
          <strong class="stack-card-name">${escapeHtml(st.name || st.id)}</strong>
          <span class="muted stack-vram">${Number(st.est_vram_gib || 16).toFixed(0)} GB</span>
        </div>
        <div class="stack-card-bottom">
          <span class="muted">${escapeHtml(st.engine_badge || st.adapter || "")}</span>
          <div class="stack-card-tools">
            ${pillHtml}
            <button type="button" class="mini-action btn-flyout-edit-stack" title="Edit stack weights & defaults">Edit</button>
          </div>
        </div>
      `;
      card.querySelector(".btn-flyout-edit-stack").addEventListener("click", (e) => {
        e.stopPropagation();
        closeAllFlyouts();
        openStackEditor({ stack: st });
      });
      card.addEventListener("click", () => {
        setModality(st.modality, { stackId: st.id, persist: true });
      });
      host.appendChild(card);
    }
  }

  const active = getCurrentActiveStack();
  if (active) {
    loadAndRenderStackOverrides(active);
  }
}

async function loadAndRenderStackOverrides(stack) {
  if (!stack) return;
  const h3Box = $("h3-explicit-overrides");
  const dynBox = $("stack-schema-overrides");
  const sumEl = $("stack-override-summary");
  if (sumEl) sumEl.textContent = `· ${stack.name}`;

  if (stack.adapter === "minimax_h3") {
    h3Box?.classList.remove("hidden");
    dynBox?.classList.add("hidden");
    return;
  }
  h3Box?.classList.add("hidden");
  if (!dynBox) return;
  dynBox.classList.remove("hidden");

  let schema = state.stackSchemaCache.get(stack.id);
  if (!schema) {
    try {
      const res = await api(`/api/stacks/${encodeURIComponent(stack.id)}/schema`);
      schema = res.schema;
      if (schema) state.stackSchemaCache.set(stack.id, schema);
    } catch {
      schema = null;
    }
  }
  if (!schema || !Array.isArray(schema.fields)) return;

  const getVal = (obj, path) => path.split(".").reduce((acc, k) => (acc ? acc[k] : undefined), obj);
  dynBox.innerHTML = "";
  for (const f of schema.fields) {
    const curVal = getVal(stack, f.key);
    if (f.type === "checkbox") {
      const lbl = document.createElement("label");
      lbl.className = "tune-check";
      lbl.innerHTML = `<input type="checkbox" ${curVal ? "checked" : ""} /> ${escapeHtml(f.label)}`;
      lbl.querySelector("input").addEventListener("change", (e) => patchStackField(stack.id, f.key, !!e.target.checked));
      dynBox.appendChild(lbl);
      continue;
    }
    const wrap = document.createElement("label");
    wrap.className = "tune-field" + (f.key.startsWith("components.") ? " tune-field-wide" : "");
    wrap.innerHTML = `<span>${escapeHtml(f.label)}</span>`;
    if (f.type === "select") {
      const sel = document.createElement("select");
      wrap.appendChild(sel);
      if (f.key.startsWith("components.")) {
        fillModelSelect(sel, { ...schemaFieldGroups(f), current: curVal ? String(curVal) : "" });
        enhanceModelSelect(sel);
      } else {
        const opts = [...new Set([...(f.options || []), ...(curVal ? [String(curVal)] : [])])];
        sel.innerHTML = opts
          .map((o) => `<option value="${escapeHtml(o)}">${escapeHtml(o ? shortModelName(o) : "(none)")}</option>`)
          .join("");
        sel.value = curVal ?? "";
      }
      sel.addEventListener("change", () => patchStackField(stack.id, f.key, sel.value));
    } else {
      const inp = document.createElement("input");
      inp.type = "number";
      if (f.min !== undefined) inp.min = String(f.min);
      if (f.max !== undefined) inp.max = String(f.max);
      if (f.step !== undefined) inp.step = String(f.step);
      if (f.placeholder) inp.placeholder = String(f.placeholder);
      inp.value = curVal === null || curVal === undefined ? "" : String(curVal);
      inp.addEventListener("change", () => {
        const raw = inp.value.trim();
        if (!raw && f.placeholder) {
          patchStackField(stack.id, f.key, null);
        } else {
          patchStackField(stack.id, f.key, Number(raw));
        }
      });
      wrap.appendChild(inp);
    }
    dynBox.appendChild(wrap);
  }
}

async function patchStackField(stackId, dotPath, value) {
  const parts = dotPath.split(".");
  const body = {};
  let cur = body;
  for (let i = 0; i < parts.length - 1; i++) {
    cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
  const res = await api(`/api/stacks/${encodeURIComponent(stackId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (Array.isArray(res.stacks)) {
    state.stacks = res.stacks;
  }
  if (dotPath === "edit_defaults.active_profile") {
    state.krea2.edit_profile = value;
    syncModalityUI();
  } else if (dotPath.startsWith("edit_defaults.profile_boosts.")) {
    const pk = dotPath.split(".")[2];
    if (pk) {
      state.krea2.profile_boosts = { ...(state.krea2.profile_boosts || {}), [pk]: value };
      syncKrea2ProfileBoostUI();
      updateActiveBadges();
    }
  } else if (dotPath === "edit_defaults.ref_boost" || dotPath === "edit_defaults.ref_boost_first" || dotPath === "edit_defaults.ref_position" || dotPath === "edit_defaults.ref_position_first" || dotPath === "edit_defaults.fit_mode" || dotPath === "edit_defaults.grounding_px") {
    const k = dotPath.split(".")[1];
    state.krea2[k] = value;
    syncKrea2ProfileBoostUI();
    updateActiveBadges();
  }
  renderFlyoutStacks();
  renderHubInstalled();
  flashSettingsApplied();
}

function switchHubSubtab(sub) {
  const valid = ["installed", "recipes", "hf", "transfers"];
  state.hubSubtab = valid.includes(sub) ? sub : "installed";
  document.querySelectorAll("#hub-subtab-seg [data-hub-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.hubTab === state.hubSubtab);
  });
  valid.forEach((k) => {
    $(`hub-pane-${k}`)?.classList.toggle("hidden", k !== state.hubSubtab);
  });
}

async function renderModelsHubTab() {
  switchHubSubtab(state.hubSubtab);
  renderHubInstalled();
  renderHfTokenStatus();
  renderHubDownloads();
  renderModelStoresModal();
  if (!state.hfRecipes.length) {
    try {
      const res = await api("/api/hf/recipes");
      state.hfRecipes = res.recipes || [];
    } catch {}
  }
  renderHfRecipes();
}

function _toggleStackEditorAdapter(adapter) {
  const isKrea = adapter === "krea2_turbo_kredit";
  const isH3Img = adapter === "minimax_h3_image";
  const isMoss = adapter === "moss_image";
  const isH3Vid = adapter === "minimax_h3";
  $("se-krea2-weights")?.classList.toggle("hidden", !isKrea);
  $("se-h3img-weights")?.classList.toggle("hidden", !isH3Img);
  $("se-moss-weights")?.classList.toggle("hidden", !isMoss);
  $("se-h3-weights")?.classList.toggle("hidden", !isH3Vid);
}

function openStackEditor({ stack = null, duplicateFrom = null } = {}) {
  const modal = $("stack-editor-modal");
  if (!modal) return;
  const disc = state.bootstrap?.config?.discovered_models || {};
  const src = stack || duplicateFrom;
  const isEdit = !!stack;
  state.editingStackId = isEdit ? stack.id : null;

  const adapter = src?.adapter || "krea2_turbo_kredit";
  const comps = src?.components || {};
  const ldr = src?.loader || {};

  $("stack-editor-title").textContent = isEdit
    ? `Edit Stack · ${stack.name || stack.id}`
    : (duplicateFrom ? `Duplicate Stack · ${duplicateFrom.name}` : "Create Custom Model Stack");
  $("se-adapter").value = adapter;
  $("se-adapter").disabled = isEdit || !!duplicateFrom;
  _toggleStackEditorAdapter(adapter);

  const defaultName = adapter === "moss_image"
    ? "Custom MOSS Image Stack"
    : (adapter === "minimax_h3_image"
      ? "Custom H3 Image Stack"
      : (adapter === "minimax_h3" ? "Custom H3 Video Stack" : "Custom Krea 2 Stack"));
  const defaultBadge = adapter === "moss_image"
    ? "Keystone + MOSS Image"
    : (adapter === "minimax_h3_image"
      ? "Keystone + H3 Image"
      : (adapter === "minimax_h3" ? "Keystone + H3" : "Keystone + Kredit V3"));
  $("se-name").value = isEdit
    ? (src.name || src.id)
    : (duplicateFrom ? `${duplicateFrom.name || duplicateFrom.id} (Copy)` : defaultName);
  $("se-badge").value = src?.engine_badge || defaultBadge;
  $("se-vram").value = Number(src?.est_vram_gib || (adapter === "krea2_turbo_kredit" ? 16.5 : 18.5));
  $("se-id-label").textContent = isEdit ? `id: ${stack.id}` : "id: auto-generated on save";

  // Every model file of each type for every adapter, the adapter's name matches first.
  const fillSlot = (id, adapterId, slot, current, blank = true) =>
    fillModelSelect($(id), { ...modelSlotGroups(disc, adapterId, slot), current: current || "", blank });
  const el = comps.edit_loras || {};
  fillSlot("se-krea2-unet", "krea2_turbo_kredit", "unet", comps.unet);
  fillSlot("se-krea2-clip", "krea2_turbo_kredit", "clip", comps.clip);
  fillSlot("se-krea2-vae", "krea2_turbo_kredit", "vae", comps.vae);
  fillSlot("se-lora-id-v2", "krea2_turbo_kredit", "edit_loras.identity_v2", el.identity_v2);
  fillSlot("se-lora-gen-v2", "krea2_turbo_kredit", "edit_loras.general_v2", el.general_v2);
  fillSlot("se-lora-id-v12", "krea2_turbo_kredit", "edit_loras.identity_v1_2", el.identity_v1_2);

  fillSlot("se-moss-unet", "moss_image", "unet", comps.unet);
  fillSlot("se-moss-clip", "moss_image", "clip", comps.clip);
  fillSlot("se-moss-vae", "moss_image", "vae", comps.vae);

  fillSlot("se-h3img-unet", "minimax_h3_image", "unet", comps.unet);
  fillSlot("se-h3img-clip", "minimax_h3_image", "clip", comps.clip);
  fillSlot("se-h3img-vae", "minimax_h3_image", "vae", comps.vae);

  fillSlot("se-h3-unet", "minimax_h3", "unet", comps.unet);
  fillSlot("se-h3-clip", "minimax_h3", "clip", comps.clip);
  fillSlot("se-h3-vvae", "minimax_h3", "video_vae", comps.video_vae);
  fillSlot("se-h3-avae", "minimax_h3", "audio_vae", comps.audio_vae);

  $("se-unet-dtype").value = ldr.unet_weight_dtype || "default";
  $("se-compute-dtype").value = ldr.compute_dtype || "bf16";
  if ($("se-clip-device")) $("se-clip-device").value = ldr.clip_device || "default";
  if ($("se-fp16-accum")) $("se-fp16-accum").checked = ldr.enable_fp16_accumulation !== false;

  modal.dataset.duplicateFrom = duplicateFrom ? duplicateFrom.id : "";
  modal.classList.remove("hidden");
}

async function saveStackEditor(activate = false) {
  const modal = $("stack-editor-modal");
  const name = ($("se-name")?.value || "").trim();
  if (!name) {
    toast("Stack name is required.");
    return;
  }
  const adapter = $("se-adapter")?.value || "krea2_turbo_kredit";
  const modality = (adapter === "krea2_turbo_kredit" || adapter === "minimax_h3_image" || adapter === "moss_image") ? "image" : "video";
  const isEdit = !!state.editingStackId;
  const existing = isEdit ? (state.stacks || []).find((s) => s.id === state.editingStackId) : null;
  const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 36) || "custom_stack";
  const sid = isEdit ? state.editingStackId : `${slug}_${Date.now().toString(36).slice(-4)}`;

  const components = adapter === "krea2_turbo_kredit"
    ? {
        unet: $("se-krea2-unet")?.value || "",
        clip: $("se-krea2-clip")?.value || "",
        vae: $("se-krea2-vae")?.value || "",
        edit_loras: {
          identity_v2: $("se-lora-id-v2")?.value || "",
          general_v2: $("se-lora-gen-v2")?.value || "",
          identity_v1_2: $("se-lora-id-v12")?.value || "",
        },
      }
    : (adapter === "moss_image"
      ? {
          unet: $("se-moss-unet")?.value || "",
          clip: $("se-moss-clip")?.value || "",
          vae: $("se-moss-vae")?.value || "",
        }
      : (adapter === "minimax_h3_image"
        ? {
            unet: $("se-h3img-unet")?.value || "",
            clip: $("se-h3img-clip")?.value || "",
            vae: $("se-h3img-vae")?.value || "",
          }
        : {
            unet: $("se-h3-unet")?.value || "",
            clip: $("se-h3-clip")?.value || "",
            video_vae: $("se-h3-vvae")?.value || "",
            audio_vae: $("se-h3-avae")?.value || "",
          }));

  const defaultBadge = adapter === "moss_image"
    ? "Keystone + MOSS Image"
    : (adapter === "minimax_h3_image"
      ? "Keystone + H3 Image"
      : (adapter === "krea2_turbo_kredit" ? "Keystone + Kredit V3" : "Keystone + H3"));
  const payload = {
    ...(existing || {}),
    id: sid,
    name,
    modality,
    adapter,
    engine_badge: ($("se-badge")?.value || "").trim() || defaultBadge,
    builtin: existing ? !!existing.builtin : false,
    est_vram_gib: Number($("se-vram")?.value || 16.5),
    components,
    loader: {
      ...(existing?.loader || {}),
      unet_weight_dtype: $("se-unet-dtype")?.value || "default",
      compute_dtype: $("se-compute-dtype")?.value || "bf16",
      clip_device: $("se-clip-device")?.value || existing?.loader?.clip_device || "default",
      enable_fp16_accumulation: $("se-fp16-accum") ? !!$("se-fp16-accum").checked : (existing?.loader?.enable_fp16_accumulation !== false),
    },
    activate: !!activate,
  };
  // The live LoRA list, not the stack's possibly older copy (LoRA edits save on their own).
  if (existing?.defaults) payload.defaults = { ...existing.defaults, loras: getActiveLoras(existing) };
  if (existing?.edit_defaults) payload.edit_defaults = existing.edit_defaults;

  let res;
  if (isEdit) {
    res = await api(`/api/stacks/${encodeURIComponent(sid)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } else {
    res = await api("/api/stacks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }
  if (Array.isArray(res.stacks)) state.stacks = res.stacks;
  state.stackSchemaCache.delete(sid);
  if (activate) {
    setModality(modality, { stackId: sid, persist: true });
  } else if (isEdit && sid === state.activeImageStackId && state.activeModality === "image") {
    setModality("image", { stackId: sid, persist: false });
  } else if (isEdit && sid === state.activeVideoStackId) {
    hydrateVideoStateFromStack(getActiveVideoStack());
    updateActiveBadges();
  }
  modal?.classList.add("hidden");
  renderFlyoutStacks();
  renderHubInstalled();
  flashSettingsApplied();
}

function renderHubInstalled() {
  const host = $("hub-installed-grid");
  if (!host) return;
  const disc = state.bootstrap?.config?.discovered_models || {};
  host.innerHTML = "";

  for (const st of state.stacks || []) {
    const r = st.readiness || { ready: true, missing: [], edit_lora_status: {} };
    const comps = st.components || {};
    const isActive = st.modality === state.activeModality && (
      (st.modality === "image" && st.id === state.activeImageStackId) ||
      (st.modality === "video" && st.id === state.activeVideoStackId)
    );
    const card = document.createElement("div");
    card.className = "berth-card";
    const rows = st.adapter === "krea2_turbo_kredit"
      ? [
          ["UNET", comps.unet || "(missing)"],
          ["CLIP", comps.clip || "(missing)"],
          ["VAE", comps.vae || "(missing)"],
          ["Identity V2", r.edit_lora_status?.identity_v2?.filename || "missing"],
          ["General V2", r.edit_lora_status?.general_v2?.filename || "missing"],
          ["Identity V1.2", r.edit_lora_status?.identity_v1_2?.filename || "missing"],
        ]
      : (st.adapter === "moss_image"
        ? [
            ["UNET", comps.unet || "(missing)"],
            ["CLIP (Qwen3.5 9B)", comps.clip || "(missing)"],
            ["VAE (FLUX.2)", comps.vae || "(missing)"],
            ["Precision", `${st.loader?.compute_dtype || "bf16"} · ${st.loader?.unet_weight_dtype || "default"}`],
          ]
        : (st.adapter === "minimax_h3_image"
          ? [
              ["UNET", comps.unet || "(missing)"],
              ["CLIP", comps.clip || "(missing)"],
              ["Image VAE", comps.vae || "(missing)"],
              ["Precision", `${st.loader?.compute_dtype || "bf16"} · ${st.loader?.unet_weight_dtype || "default"}`],
            ]
          : [
              ["UNET", comps.unet || "(missing)"],
              ["CLIP", comps.clip || "(missing)"],
              ["Video VAE", comps.video_vae || "(missing)"],
              ["Audio VAE", comps.audio_vae || "(missing)"],
            ]));
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <div style="display:flex;align-items:center;gap:6px;min-width:0;">
          <span class="stack-badge ${st.modality === "image" ? "img" : "vid"}">${st.modality === "image" ? "IMG" : "VID"}</span>
          <h4 style="margin:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(st.name)}">${escapeHtml(st.name)}</h4>
        </div>
        <div class="stack-card-tools">
          ${isActive ? `<span class="readiness-pill ok">Active</span>` : ""}
          <span class="readiness-pill ${r.ready ? "ok" : "warn"}">${r.ready ? "● Ready" : "⚠ Incomplete"}</span>
        </div>
      </div>
      ${rows.map(([k, v]) => `<div class="kv-row"><span>${escapeHtml(k)}</span><strong title="${escapeHtml(v)}">${escapeHtml(shortModelName(v))}</strong></div>`).join("")}
      <div class="stack-card-actions">
        <button type="button" class="create-btn btn-sm btn-activate-stack">${isActive ? "Open in Chat" : "Use Stack"}</button>
        <button type="button" class="mini-action btn-edit-stack">Edit</button>
        <button type="button" class="mini-action btn-dup-stack">Duplicate</button>
        ${st.builtin ? "" : `<button type="button" class="mini-action btn-del-stack">Delete</button>`}
      </div>
    `;
    card.querySelector(".btn-activate-stack").addEventListener("click", () => {
      setModality(st.modality, { stackId: st.id, persist: true });
      switchTab("chat");
    });
    card.querySelector(".btn-edit-stack").addEventListener("click", () => openStackEditor({ stack: st }));
    card.querySelector(".btn-dup-stack").addEventListener("click", () => openStackEditor({ duplicateFrom: st }));
    card.querySelector(".btn-del-stack")?.addEventListener("click", async () => {
      if (!confirm(`Delete custom stack "${st.name}"? Weight files on disk will not be removed.`)) return;
      const res = await api(`/api/stacks/${encodeURIComponent(st.id)}`, { method: "DELETE" });
      if (Array.isArray(res.stacks)) state.stacks = res.stacks;
      if (res.active_video_stack_id) {
        state.activeVideoStackId = res.active_video_stack_id;
        hydrateVideoStateFromStack(getActiveVideoStack());
      }
      if (res.active_image_stack_id) state.activeImageStackId = res.active_image_stack_id;
      updateActiveBadges();
      renderFlyoutStacks();
      renderHubInstalled();
    });
    host.appendChild(card);
  }

  const inv = document.createElement("div");
  inv.className = "berth-card";
  inv.innerHTML = `
    <h4>Local Weight Inventory</h4>
    <div class="kv-row"><span>Krea 2 UNETs</span><strong>${(disc.krea2_unets || []).length}</strong></div>
    <div class="kv-row"><span>Krea 2 Edit LoRAs</span><strong>${Object.values(disc.krea2_edit_loras || {}).flat().length}</strong></div>
    <div class="kv-row"><span>MiniMax H3 Image UNETs</span><strong>${(disc.h3_image_unets || []).length}</strong></div>
    <div class="kv-row"><span>MiniMax H3 Video UNETs</span><strong>${(disc.h3_unets || []).length}</strong></div>
    <div class="kv-row"><span>LLM GGUFs</span><strong>${(disc.llms_gguf || []).length}</strong></div>
  `;
  host.appendChild(inv);
}

function renderHfTokenStatus() {
  const st = state.bootstrap?.hf_token || {};
  const label = st.vault_locked
    ? "Vault locked"
    : (st.configured ? `Saved (${st.hint || "encrypted"})` : "Not configured");
  document.querySelectorAll(".hf-token-status-text").forEach((el) => {
    el.textContent = label;
  });
  const setBadge = $("set-hf-token-status");
  if (setBadge) {
    setBadge.textContent = label;
    setBadge.className = `readiness-pill ${st.configured ? "ok" : "warn"}`;
  }
  const clr = $("btn-set-hf-token-clear");
  if (clr) clr.classList.toggle("hidden", !st.configured);
}

function renderHfRecipes() {
  const host = $("hf-recipes-grid");
  if (!host) return;
  host.innerHTML = "";
  const catFilter = state.hfRecipeCategory || "all";
  const list = (state.hfRecipes || []).filter((rec) => {
    if (catFilter === "all") return true;
    const cat = String(rec.category || rec.modality || "").toLowerCase();
    return cat === catFilter.toLowerCase();
  });
  for (const rec of list) {
    const card = document.createElement("div");
    card.className = "hf-recipe-card";
    const fit = rec.vram_fit || { status: "fits", label: "Fits" };
    const files = rec.files || [];
    const allInstalled = files.length > 0 && files.every((f) => f.installed);
    const hasTemplate = !!rec.stack_template;
    let ctaLabel = hasTemplate
      ? (rec.required_ready ? "Download Missing" : "Download & Register Stack")
      : "Download Missing LoRAs";
    if (allInstalled) ctaLabel = "✓ All Installed";

    const filesHtml = files.map((f) => {
      const cands = Array.isArray(f.local_candidates) ? f.local_candidates : [];
      const showLocalPicker = hasTemplate && f.slot && cands.length > 0;
      const defaultOpt = f.installed
        ? `Use installed (${shortModelName(f.matched_local || f.filename)})`
        : "Download from HF";
      const localPickerHtml = showLocalPicker
        ? `<select class="hf-local-select" data-slot="${escapeHtml(f.slot)}" data-fname="${escapeHtml(f.filename)}" title="Choose a self-downloaded local model for this slot (including MiniMax H3 Video weights)">
            <option value="">${escapeHtml(defaultOpt)}</option>
            ${cands.map((c) => `<option value="${escapeHtml(c)}">Local: ${escapeHtml(shortModelName(c))}</option>`).join("")}
          </select>`
        : "";
      return `
      <div class="hf-file-row" data-fname="${escapeHtml(f.filename)}" data-slot="${escapeHtml(f.slot || "")}">
        <div class="hf-file-main">
          <span class="hf-file-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</span>
          <span class="hf-file-meta">${f.size_gb > 0 ? `${f.size_gb} GB` : "size unknown"} · ${escapeHtml(f.subdir)}/</span>
          ${localPickerHtml}
        </div>
        <div class="hf-file-actions">
          ${f.installed
            ? `<span class="readiness-pill ok">✓ Installed</span>`
            : `<button type="button" class="mini-action btn-dl-one" data-fname="${escapeHtml(f.filename)}">Download</button>`}
        </div>
      </div>`;
    }).join("");

    card.innerHTML = `
      <div class="stack-card-top">
        <span class="stack-badge ${rec.modality === "image" ? "img" : "vid"}">${escapeHtml(rec.category || rec.modality)}</span>
        <strong class="stack-card-name" title="${escapeHtml(rec.name)}">${escapeHtml(rec.name)}</strong>
        <span class="readiness-pill ${fit.status === "fits" ? "ok" : "warn"}">${escapeHtml(fit.label)}</span>
      </div>
      <div class="muted" style="font-size:12px;">${escapeHtml(rec.description || "")}</div>
      <div class="hf-files-list">${filesHtml}</div>
      <div class="hf-recipe-foot">
        <span class="muted hf-recipe-repo" title="${escapeHtml(rec.repo)}">${escapeHtml(rec.repo)}</span>
        <button type="button" class="${allInstalled ? "mini-action" : "create-btn btn-sm"} btn-dl-recipe" ${allInstalled ? "disabled" : ""}>${ctaLabel}</button>
      </div>
    `;

    const ctaBtn = card.querySelector(".btn-dl-recipe");
    const getLocalBindings = () => {
      const out = {};
      card.querySelectorAll(".hf-local-select").forEach((sel) => {
        const slot = sel.dataset.slot;
        const val = (sel.value || "").trim();
        if (slot && val) out[slot] = val;
      });
      return out;
    };
    const updateRecipeCardCta = () => {
      const bindings = getLocalBindings();
      const hasBindings = Object.keys(bindings).length > 0;
      const missingCount = files.filter((f) => !f.installed && !(f.slot && bindings[f.slot])).length;

      card.querySelectorAll(".hf-file-row").forEach((row) => {
        const fname = row.dataset.fname;
        const slot = row.dataset.slot;
        const fObj = files.find((x) => x.filename === fname);
        const actions = row.querySelector(".hf-file-actions");
        if (!fObj || !actions) return;
        const picked = slot ? bindings[slot] : "";
        if (picked) {
          actions.innerHTML = `<span class="readiness-pill ok">✓ Local Selected</span>`;
        } else if (fObj.installed) {
          actions.innerHTML = `<span class="readiness-pill ok">✓ Installed</span>`;
        } else {
          actions.innerHTML = `<button type="button" class="mini-action btn-dl-one" data-fname="${escapeHtml(fObj.filename)}">Download</button>`;
        }
      });
      wirePerFileDownloads();

      if (!ctaBtn) return;
      if (missingCount === 0 && !hasBindings) {
        ctaBtn.className = "mini-action btn-dl-recipe";
        ctaBtn.disabled = true;
        ctaBtn.textContent = "✓ All Installed";
      } else if (missingCount === 0 && hasBindings) {
        ctaBtn.className = "create-btn btn-sm btn-dl-recipe";
        ctaBtn.disabled = false;
        ctaBtn.textContent = "Apply Local & Register Stack";
      } else {
        ctaBtn.className = "create-btn btn-sm btn-dl-recipe";
        ctaBtn.disabled = false;
        ctaBtn.textContent = hasBindings
          ? "Apply Local & Download Missing"
          : (hasTemplate ? (rec.required_ready ? "Download Missing" : "Download & Register Stack") : "Download Missing LoRAs");
      }
    };
    const wirePerFileDownloads = () => {
      card.querySelectorAll(".btn-dl-one").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const fname = btn.dataset.fname;
          const fObj = files.find((x) => x.filename === fname);
          if (!fObj) return;
          const res = await api("/api/downloads", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              repo_id: rec.repo,
              repo_path: fObj.repo_path,
              subdir: fObj.subdir,
              filename: fObj.filename,
              url: fObj.url,
              size_bytes: Math.round(Number(fObj.size_gb || 0) * (1024 ** 3)),
              bind_stack_id: rec.stack_template?.id || state.activeImageStackId,
              bind_slot: fObj.slot || "",
            }),
          });
          if (res.download) upsertDownloadInState(res.download);
          renderTransferPill();
          renderHubDownloads();
        });
      });
    };

    card.querySelectorAll(".hf-local-select").forEach((sel) => {
      sel.addEventListener("change", updateRecipeCardCta);
    });
    if (ctaBtn) {
      ctaBtn.addEventListener("click", async () => {
        const localBindings = getLocalBindings();
        const res = await api("/api/downloads/recipe", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            recipe_id: rec.id,
            rank: state.krea2.preferred_lora_rank || "full",
            register_stack: hasTemplate,
            local_bindings: localBindings,
          }),
        });
        (res.downloads || []).forEach(upsertDownloadInState);
        if (Array.isArray(res.stacks)) state.stacks = res.stacks;
        renderTransferPill();
        renderFlyoutStacks();
        renderHubInstalled();
        renderHubDownloads();
        if (Object.keys(res.bound_local || {}).length) {
          flashSettingsApplied();
        }
        if (!(res.downloads || []).length && !Object.keys(res.bound_local || {}).length) {
          toast("All required files for this recipe are already installed.");
        }
      });
    }
    wirePerFileDownloads();
    host.appendChild(card);
  }
}

async function runHfSearchOrInspect() {
  const raw = ($("hf-search-input")?.value || "").trim();
  const resHost = $("hf-search-results");
  if (!resHost) return;
  if (raw.startsWith("http://") || raw.startsWith("https://") || /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(raw)) {
    await inspectHfRepo(raw);
    return;
  }
  resHost.innerHTML = `<div class="muted" style="padding:8px;">Searching Hugging Face…</div>`;
  try {
    const data = await api(`/api/hf/search?q=${encodeURIComponent(raw)}&category=${encodeURIComponent(state.hfCategory || "all")}`);
    state.hfSearchResults = data.results || [];
    resHost.innerHTML = "";
    if (!state.hfSearchResults.length) {
      resHost.innerHTML = `<div class="muted" style="padding:8px;">No repositories found.</div>`;
      return;
    }
    for (const r of state.hfSearchResults) {
      const isSel = state.hfSelectedRepo?.repo_id === r.id;
      const row = document.createElement("div");
      row.className = `hf-search-item${isSel ? " active" : ""}`;
      row.dataset.repoId = r.id;
      row.innerHTML = `
        <div class="hf-file-main">
          <span class="hf-file-name" title="${escapeHtml(r.id)}">${escapeHtml(r.id)}</span>
          <span class="hf-file-meta">↓ ${r.downloads} · ♥ ${r.likes}${r.gated ? " · 🔒 gated" : ""}</span>
        </div>
        <button type="button" class="mini-action">Inspect Weights</button>
      `;
      row.querySelector("button").addEventListener("click", () => {
        resHost.querySelectorAll(".hf-search-item").forEach((el) => el.classList.toggle("active", el.dataset.repoId === r.id));
        inspectHfRepo(r.id);
      });
      resHost.appendChild(row);
    }
  } catch (err) {
    resHost.innerHTML = `<div style="color:var(--red-text);padding:8px;">${escapeHtml(err.message || err)}</div>`;
  }
}

function renderHfRepoInspectorFiles() {
  const insp = $("hf-repo-inspector");
  const data = state.hfSelectedRepo;
  if (!insp || !data) return;
  const allFiles = data.files || [];
  const q = (state.hfRepoFilter || "").trim().toLowerCase();
  const shown = q
    ? allFiles.filter((f) => `${f.filename} ${f.subdir}`.toLowerCase().includes(q))
    : allFiles;

  let listEl = insp.querySelector(".hf-inspector-list");
  if (!listEl) {
    insp.innerHTML = `
      <div class="hf-inspector-head">
        <div class="hf-inspector-title-row">
          <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(data.repo_id)}">${escapeHtml(data.repo_id)}</strong>
          <span class="muted" style="font-size:11px;white-space:nowrap;">${allFiles.length} weights</span>
        </div>
        <input type="text" class="hf-inspector-filter" id="hf-repo-filter-input" placeholder="Filter files in repo..." value="${escapeHtml(state.hfRepoFilter || "")}" autocomplete="off" />
      </div>
      <div class="hf-files-list hf-inspector-list"></div>
    `;
    listEl = insp.querySelector(".hf-inspector-list");
    $("hf-repo-filter-input")?.addEventListener("input", (e) => {
      state.hfRepoFilter = e.target.value || "";
      renderHfRepoInspectorFiles();
    });
  }
  listEl.innerHTML = "";
  if (!shown.length) {
    listEl.innerHTML = `<div class="muted" style="padding:8px;font-size:12px;">No matching files.</div>`;
    return;
  }
  for (const f of shown) {
    const sizeText = f.size_gb > 0 ? `${f.size_gb} GB` : "size unknown";
    const row = document.createElement("div");
    row.className = "hf-file-row";
    row.innerHTML = `
      <div class="hf-file-main">
        <span class="hf-file-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</span>
        <span class="hf-file-meta">${sizeText}${f.vram_fit?.label ? ` · ${escapeHtml(f.vram_fit.label)}` : ""}</span>
      </div>
      <div class="hf-file-actions">
        <select class="preset-select hf-subdir-sel">
          ${["diffusion_models", "text_encoders", "vae", "vae_approx", "loras", "llm"].map((sd) => `<option value="${sd}"${sd === f.subdir ? " selected" : ""}>${sd}/</option>`).join("")}
        </select>
        ${f.installed
          ? `<span class="readiness-pill ok">✓ Installed</span>`
          : `<button type="button" class="create-btn btn-sm">Download</button>`}
      </div>
    `;
    const btn = row.querySelector("button");
    if (btn) {
      btn.addEventListener("click", async () => {
        const subdir = row.querySelector(".hf-subdir-sel").value;
        const res = await api("/api/downloads", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            repo_id: f.repo_id,
            repo_path: f.repo_path,
            subdir,
            filename: f.filename,
            url: f.url,
            sha256: f.sha256,
            size_bytes: f.size_bytes,
          }),
        });
        if (res.download) upsertDownloadInState(res.download);
        renderTransferPill();
        renderHubDownloads();
      });
    }
    listEl.appendChild(row);
  }
}

async function inspectHfRepo(repoOrUrl) {
  const insp = $("hf-repo-inspector");
  if (!insp) return;
  insp.classList.remove("hidden");
  insp.innerHTML = `<div class="muted" style="padding:8px;">Inspecting ${escapeHtml(repoOrUrl)}…</div>`;
  try {
    const data = await api(`/api/hf/repo?repo=${encodeURIComponent(repoOrUrl)}`);
    state.hfSelectedRepo = data;
    state.hfRepoFilter = "";
    const files = data.files || [];
    if (!files.length) {
      insp.innerHTML = `<div class="muted" style="padding:8px;">No .safetensors or .gguf files found in ${escapeHtml(data.repo_id)}.</div>`;
      return;
    }
    insp.innerHTML = "";
    renderHfRepoInspectorFiles();
  } catch (err) {
    insp.innerHTML = `<div style="color:var(--red-text);padding:8px;">${escapeHtml(err.message || err)}</div>`;
  }
}

function renderHubDownloads() {
  const host = $("hub-downloads-list");
  if (!host) return;
  host.innerHTML = "";
  if (!state.downloads.length) {
    host.innerHTML = `<div class="muted" style="font-size:12px;">No active or recent Hugging Face downloads.</div>`;
    return;
  }
  for (const d of state.downloads) {
    const total = Number(d.bytes_total || d.expected_size || 0);
    const done = Number(d.bytes_done || 0);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : (d.status === "done" ? 100 : 0);
    const row = document.createElement("div");
    row.className = "download-row";
    row.innerHTML = `
      <div class="download-row-top">
        <strong>${escapeHtml(d.filename)}</strong>
        <span class="muted">${escapeHtml(d.status)} · ${fmtBytes(done)}${total ? ` / ${fmtBytes(total)}` : ""} (${pct}%)${d.speed_bps ? ` · ${fmtBytes(d.speed_bps)}/s` : ""}</span>
      </div>
      <div class="dl-progress-track"><div class="dl-progress-fill" style="width:${pct}%"></div></div>
      ${d.error ? `<div style="color:var(--red-text);font-size:11px;">${escapeHtml(d.error)}</div>` : ""}
      <div class="download-row-actions">
        ${d.status === "downloading" ? `<button type="button" class="mini-action btn-dl-pause">Pause</button>` : ""}
        ${(d.status === "paused" || d.status === "error") ? `<button type="button" class="mini-action btn-dl-resume">Resume</button>` : ""}
        ${d.status !== "done" && d.status !== "cancelled" ? `<button type="button" class="mini-action btn-dl-cancel">Cancel</button>` : ""}
      </div>
    `;
    row.querySelector(".btn-dl-pause")?.addEventListener("click", async () => {
      const r = await api(`/api/downloads/${encodeURIComponent(d.id)}/pause`, { method: "POST" });
      if (r.download) upsertDownloadInState(r.download);
      renderTransferPill();
      renderHubDownloads();
    });
    row.querySelector(".btn-dl-resume")?.addEventListener("click", async () => {
      const r = await api(`/api/downloads/${encodeURIComponent(d.id)}/resume`, { method: "POST" });
      if (r.download) upsertDownloadInState(r.download);
      renderTransferPill();
      renderHubDownloads();
    });
    row.querySelector(".btn-dl-cancel")?.addEventListener("click", async () => {
      const r = await api(`/api/downloads/${encodeURIComponent(d.id)}/cancel`, { method: "POST" });
      if (r.download) upsertDownloadInState(r.download);
      renderTransferPill();
      renderHubDownloads();
    });
    host.appendChild(row);
  }
}

function bindModelsHubUI() {
  document.querySelectorAll("#hub-subtab-seg [data-hub-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchHubSubtab(btn.dataset.hubTab));
  });
  $("btn-new-stack")?.addEventListener("click", () => openStackEditor({}));
  document.querySelectorAll(".btn-hf-token-settings").forEach((btn) => {
    btn.addEventListener("click", () => openSettingsModal("vault"));
  });
  document.querySelectorAll("#hf-recipe-cat-seg [data-recipe-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.hfRecipeCategory = btn.dataset.recipeCat || "all";
      document.querySelectorAll("#hf-recipe-cat-seg [data-recipe-cat]").forEach((b) => b.classList.toggle("active", b === btn));
      renderHfRecipes();
    });
  });
  $("btn-close-stack-editor")?.addEventListener("click", () => $("stack-editor-modal")?.classList.add("hidden"));
  $("btn-se-cancel")?.addEventListener("click", () => $("stack-editor-modal")?.classList.add("hidden"));
  $("se-adapter")?.addEventListener("change", (e) => {
    const adp = e.target.value;
    _toggleStackEditorAdapter(adp);
    $("se-badge").value = adp === "krea2_turbo_kredit"
      ? "Keystone + Kredit V3"
      : (adp === "minimax_h3_image" ? "Keystone + H3 Image" : "Keystone + H3");
    $("se-vram").value = adp === "krea2_turbo_kredit" ? 16.5 : 18.5;
  });
  $("btn-se-save")?.addEventListener("click", () => saveStackEditor(false));
  $("btn-se-save-activate")?.addEventListener("click", () => saveStackEditor(true));

  document.querySelectorAll("#hf-cat-seg [data-hf-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.hfCategory = btn.dataset.hfCat || "all";
      document.querySelectorAll("#hf-cat-seg [data-hf-cat]").forEach((b) => b.classList.toggle("active", b === btn));
      runHfSearchOrInspect();
    });
  });
  $("btn-hf-search")?.addEventListener("click", () => runHfSearchOrInspect());
  $("hf-search-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runHfSearchOrInspect();
  });
}

async function openSystemPath(target) {
  try {
    const res = await api("/api/system/open-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target }),
    });
    if (!res.opened && res.path) {
      toast(`Folder location: ${res.path}`, { ms: 12000 });
    }
  } catch (err) {
    toast(`Could not open ${target} folder: ${err.message || err}`, { tone: "error" });
  }
}

let _ctPrevState = null;
let _ctWorking = null;
const _CT_COLOR_FIELDS = [
  ["bg", "Background"],
  ["bg_elev", "Elevated / Sidebar"],
  ["bg_card", "Card Surface"],
  ["border", "Borders & Rules"],
  ["text", "Primary Text"],
  ["text_dim", "Muted Text"],
  ["accent", "Primary Accent"],
  ["text_on_accent", "Text on Accent"],
  ["green", "Success / Ready"],
  ["amber", "Warning / VRAM"],
  ["red", "Error / Stop"],
];

function _renderCustomThemeFields(cfg) {
  const grid = $("ct-color-grid");
  if (!grid) return;
  grid.innerHTML = _CT_COLOR_FIELDS.map(([key, label]) => `
    <div class="ct-color-field">
      <span>${escapeHtml(label)}</span>
      <div class="ct-color-inputs">
        <input type="color" data-ct-color="${escapeHtml(key)}" value="${escapeHtml(cfg[key])}" />
        <input type="text" data-ct-hex="${escapeHtml(key)}" value="${escapeHtml(cfg[key])}" maxlength="7" />
      </div>
    </div>
  `).join("");
  if ($("ct-scheme")) $("ct-scheme").value = cfg.scheme;
  if ($("ct-font")) $("ct-font").value = cfg.font;
  if ($("ct-radius")) $("ct-radius").value = String(cfg.radius);
  if ($("ct-radius-val")) $("ct-radius-val").textContent = String(cfg.radius);
  if ($("ct-border-w")) $("ct-border-w").value = String(cfg.border_w);
  if ($("ct-blur")) $("ct-blur").checked = cfg.blur !== false;

  const previewWorking = () => {
    document.documentElement.dataset.theme = "custom";
    _ctWorking = applyCustomThemeVars(_ctWorking);
  };
  grid.querySelectorAll("[data-ct-color]").forEach((inp) => {
    inp.addEventListener("input", () => {
      const k = inp.dataset.ctColor;
      _ctWorking[k] = inp.value;
      const hexInp = grid.querySelector(`[data-ct-hex="${k}"]`);
      if (hexInp) hexInp.value = inp.value;
      previewWorking();
    });
  });
  grid.querySelectorAll("[data-ct-hex]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const k = inp.dataset.ctHex;
      const val = inp.value.trim();
      if (/^#[0-9a-fA-F]{6}$/.test(val)) {
        _ctWorking[k] = val;
        const colInp = grid.querySelector(`[data-ct-color="${k}"]`);
        if (colInp) colInp.value = val;
        previewWorking();
      } else {
        inp.value = _ctWorking[k];
      }
    });
  });
}

function openCustomThemeModal() {
  const modal = $("custom-theme-modal");
  if (!modal) return;
  _ctPrevState = {
    theme: state.theme,
    customTheme: normalizeCustomThemeConfig(state.customTheme),
  };
  const hasSavedCustom = state.customTheme && Object.keys(state.customTheme).length > 0;
  const seedKey = state.theme !== "custom" && CUSTOM_THEME_PRESET_TOKENS[state.theme]
    ? state.theme
    : "keystone";
  _ctWorking = normalizeCustomThemeConfig(
    hasSavedCustom ? state.customTheme : CUSTOM_THEME_PRESET_TOKENS[seedKey]
  );

  const presetSel = $("ct-base-preset");
  if (presetSel) {
    presetSel.innerHTML = THEMES
      .map((t) => `<option value="${escapeHtml(t.id)}">${escapeHtml(t.name)}</option>`)
      .join("");
    presetSel.value = seedKey;
  }
  _renderCustomThemeFields(_ctWorking);
  document.documentElement.dataset.theme = "custom";
  _ctWorking = applyCustomThemeVars(_ctWorking);
  modal.classList.remove("hidden");
}

function closeCustomThemeModal(save = false) {
  const modal = $("custom-theme-modal");
  if (!modal) return;
  modal.classList.add("hidden");
  if (save) {
    state.customTheme = normalizeCustomThemeConfig(_ctWorking);
    applyTheme("custom", true);
    flashSettingsApplied();
  } else if (_ctPrevState) {
    state.customTheme = normalizeCustomThemeConfig(_ctPrevState.customTheme);
    applyTheme(_ctPrevState.theme, false);
  }
  _ctPrevState = null;
}

function wireCustomThemeModal() {
  if (!$("custom-theme-modal")) return;
  $("btn-close-custom-theme")?.addEventListener("click", () => closeCustomThemeModal(false));
  $("btn-ct-cancel")?.addEventListener("click", () => closeCustomThemeModal(false));
  $("btn-ct-apply")?.addEventListener("click", () => closeCustomThemeModal(true));
  $("btn-ct-reset")?.addEventListener("click", () => {
    _ctWorking = normalizeCustomThemeConfig(CUSTOM_THEME_DEFAULTS);
    _renderCustomThemeFields(_ctWorking);
    document.documentElement.dataset.theme = "custom";
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("btn-ct-load-preset")?.addEventListener("click", () => {
    const pid = $("ct-base-preset")?.value || "keystone";
    _ctWorking = normalizeCustomThemeConfig(CUSTOM_THEME_PRESET_TOKENS[pid] || CUSTOM_THEME_DEFAULTS);
    _renderCustomThemeFields(_ctWorking);
    document.documentElement.dataset.theme = "custom";
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("ct-scheme")?.addEventListener("change", (e) => {
    if (!_ctWorking) return;
    _ctWorking.scheme = e.target.value === "light" ? "light" : "dark";
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("ct-font")?.addEventListener("change", (e) => {
    if (!_ctWorking) return;
    _ctWorking.font = e.target.value;
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("ct-radius")?.addEventListener("input", (e) => {
    if (!_ctWorking) return;
    _ctWorking.radius = Number(e.target.value);
    if ($("ct-radius-val")) $("ct-radius-val").textContent = String(_ctWorking.radius);
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("ct-border-w")?.addEventListener("change", (e) => {
    if (!_ctWorking) return;
    _ctWorking.border_w = Number(e.target.value);
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
  $("ct-blur")?.addEventListener("change", (e) => {
    if (!_ctWorking) return;
    _ctWorking.blur = !!e.target.checked;
    _ctWorking = applyCustomThemeVars(_ctWorking);
  });
}
