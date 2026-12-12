import { KREA2_LOCKED, normalizeSamplerName, normalizeSchedulerName } from "./sampling_utils.js";

export function extractRemixPayload(jobOrMeta) {
  if (!jobOrMeta || typeof jobOrMeta !== "object") return null;
  const meta = (jobOrMeta.meta && typeof jobOrMeta.meta === "object") ? jobOrMeta.meta : jobOrMeta;
  const prompt = String(meta.prompt || jobOrMeta.prompt || "").trim();
  if (!prompt) return null;

  const rawMode = String(meta.mode || jobOrMeta.mode || "").toUpperCase();
  const explicitModality = String(meta.modality || jobOrMeta.modality || "").toLowerCase();
  const modality = explicitModality === "image" || rawMode.startsWith("KREA2") || rawMode.startsWith("H3_IMG")
    ? "image"
    : "video";

  let adapter = String(meta.adapter || "");
  if (!adapter) {
    if (modality === "image") {
      adapter = rawMode.startsWith("H3_IMG") ? "minimax_h3_image" : "krea2_turbo_kredit";
    } else {
      adapter = "minimax_h3";
    }
  }

  const loras = Array.isArray(meta.user_loras)
    ? meta.user_loras
    : (Array.isArray(meta.loras) ? meta.loras : []);

  return {
    prompt,
    modality,
    adapter,
    mode: rawMode || (modality === "image" ? (adapter === "minimax_h3_image" ? "H3_IMG_T2I" : "KREA2_T2I") : "T2VA"),
    seed: meta.seed !== undefined && meta.seed !== null ? Math.trunc(Number(meta.seed)) : 0,
    steps: Number(meta.steps || jobOrMeta.total_steps || (adapter === "krea2_turbo_kredit" ? KREA2_LOCKED.steps : 6)),
    cfg: meta.cfg !== undefined && meta.cfg !== null ? Number(meta.cfg) : 1.0,
    sampler_name: normalizeSamplerName(meta.sampler_name, adapter),
    scheduler: normalizeSchedulerName(meta.scheduler, adapter),
    megapixels: Number(meta.megapixels || (adapter === "minimax_h3_image" ? 4.0 : (modality === "image" ? 1.0 : 0.4))),
    aspect_ratio: String(meta.aspect_ratio || jobOrMeta.aspect_ratio || ""),
    duration: Number(meta.requested_duration_s || meta.duration || jobOrMeta.duration || 5.0),
    attention_preset: String(meta.attention_preset || jobOrMeta.attention_preset || ""),
    cache_preset: String(meta.cache_preset || jobOrMeta.cache_preset || ""),
    edit_profile: meta.edit_profile && meta.edit_profile !== "none" ? String(meta.edit_profile) : "",
    ref_boost: meta.ref_boost !== undefined && meta.ref_boost !== null ? Number(meta.ref_boost) : null,
    denoise: meta.denoise !== undefined && meta.denoise !== null ? Number(meta.denoise) : null,
    anchor_ref_latents: meta.anchor_ref_latents,
    match_source_size: meta.match_source_size,
    loras: loras
      .filter((r) => r && r.lora)
      .map((r) => ({ on: r.on !== false, lora: String(r.lora), strength: Number(r.strength ?? 1.0) })),
    // Reference Cluster subjects the render used, with the labels its prompt names them by.
    subjects: modality === "video" && Array.isArray(meta.subjects)
      ? meta.subjects.filter((x) => x && x.id).map((x) => ({ ...x, labels: { ...(x.labels || {}) } }))
      : [],
  };
}

export function applyRemixToState(remix, state) {
  if (!remix || !state) return null;
  state.activeModality = remix.modality;
  if (remix.seed !== undefined && Number.isFinite(remix.seed) && remix.seed >= 0) {
    state.seed = remix.seed;
    state.lastFixedSeed = remix.seed;
  }
  state.loras = Array.isArray(remix.loras) ? remix.loras.map((r) => ({ ...r })) : [];
  if (remix.aspect_ratio) {
    state.aspectRatio = remix.aspect_ratio;
  }

  if (remix.modality === "image") {
    if (remix.adapter === "minimax_h3_image") {
      state.h3_image.mode = remix.mode || "H3_IMG_T2I";
      state.h3_image.megapixels = remix.megapixels;
      state.h3_image.steps = Math.max(1, Math.min(50, Math.round(remix.steps || 6)));
      state.h3_image.sampler_name = normalizeSamplerName(remix.sampler_name, "minimax_h3_image");
      state.h3_image.scheduler = normalizeSchedulerName(remix.scheduler, "minimax_h3_image");
      if (remix.aspect_ratio) state.h3_image.aspect_ratio = remix.aspect_ratio;
      if (remix.denoise !== null && Number.isFinite(remix.denoise)) state.h3_image.denoise = remix.denoise;
      if (remix.anchor_ref_latents !== undefined) state.h3_image.anchor_ref_latents = !!remix.anchor_ref_latents;
      if (remix.match_source_size !== undefined) state.h3_image.match_source_size = !!remix.match_source_size;
    } else {
      state.krea2.megapixels = remix.megapixels;
      state.krea2.steps = KREA2_LOCKED.steps;
      state.krea2.sampler_name = KREA2_LOCKED.sampler_name;
      state.krea2.scheduler = KREA2_LOCKED.scheduler;
      if (remix.aspect_ratio) state.krea2.aspect_ratio = remix.aspect_ratio;
      if (remix.edit_profile) state.krea2.edit_profile = remix.edit_profile;
      if (remix.ref_boost !== null && Number.isFinite(remix.ref_boost)) state.krea2.ref_boost = remix.ref_boost;
    }
  } else {
    state.mode = remix.mode || "T2VA";
    state.megapixels = remix.megapixels;
    state.steps = Math.max(1, Math.min(50, Math.round(remix.steps || 6)));
    state.cfg = Math.max(1.0, Number(remix.cfg || 1.0));
    state.duration = Math.max(0.5, Math.min(150, Number(remix.duration || 5.0)));
    state.samplerName = normalizeSamplerName(remix.sampler_name, "minimax_h3");
    state.scheduler = normalizeSchedulerName(remix.scheduler, "minimax_h3");
    if (remix.aspect_ratio) state.videoAspectRatio = remix.aspect_ratio;
    if (remix.attention_preset) state.attentionPreset = remix.attention_preset;
    if (remix.cache_preset) state.cachePreset = remix.cache_preset;
    const subjects = Array.isArray(remix.subjects) ? remix.subjects : [];
    state.subjectIds = subjects.map((x) => String(x.id));
    state.subjectLabels = subjects;
  }
  return remix;
}
