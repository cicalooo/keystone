export const KREA2_LOCKED = Object.freeze({
  sampler_name: "euler",
  scheduler: "simple",
  steps: 8,
});

export const LEGACY_SAMPLER_ALIASES = Object.freeze({
  res4com_turbo: "res_multistep",
  keystone_turbo: "res_multistep",
});

export const FALLBACK_SAMPLERS = Object.freeze({
  minimax_h3: [
    { id: "res_multistep", label: "RES Multistep (2nd-order · Recommended)", short_label: "RES-M" },
    { id: "er_sde", label: "ER-SDE (ODE · 3rd-order)", short_label: "ER-SDE" },
    { id: "euler", label: "Euler (1st-order RF)", short_label: "Euler" },
    { id: "dpmpp_2m", label: "DPM++ 2M (2nd-order ODE)", short_label: "2M" },
    { id: "deis", label: "DEIS (Exp. Integrator)", short_label: "DEIS" },
    { id: "uni_pc", label: "UniPC (Predictor-Corrector)", short_label: "UniPC" },
    { id: "lcm", label: "LCM (Distilled Turbo)", short_label: "LCM" },
    { id: "euler_ancestral", label: "Euler Ancestral (Stochastic)", short_label: "Euler-A" },
    { id: "res_multistep_ancestral", label: "RES Multistep Ancestral", short_label: "RES-MA" },
  ],
  minimax_h3_image: [
    { id: "euler", label: "Euler (PDD Native · Recommended)", short_label: "Euler" },
    { id: "res_multistep", label: "RES Multistep (2nd-order)", short_label: "RES-M" },
    { id: "er_sde", label: "ER-SDE (ODE · 3rd-order)", short_label: "ER-SDE" },
    { id: "dpmpp_2m", label: "DPM++ 2M (2nd-order ODE)", short_label: "2M" },
    { id: "deis", label: "DEIS (Exp. Integrator)", short_label: "DEIS" },
    { id: "lcm", label: "LCM (Distilled Turbo)", short_label: "LCM" },
    { id: "euler_ancestral", label: "Euler Ancestral (Stochastic)", short_label: "Euler-A" },
  ],
  krea2_turbo_kredit: [
    { id: "euler", label: "Euler (Krea 2 Locked)", short_label: "Euler" },
  ],
  moss_image: [
    { id: "lcm", label: "LCM (DMD2 Turbo · Trained Sampler)", short_label: "LCM" },
  ],
});

export const FALLBACK_SCHEDULERS = Object.freeze({
  minimax_h3: [
    { id: "flow_turbo", label: "Flow Turbo (Low-Step H3 · Recommended)", short_label: "FlowTurbo" },
    { id: "beta", label: "Beta (Balanced Structure + Detail)", short_label: "Beta" },
    { id: "power_shift", label: "Power Shift (H3 Video)", short_label: "PowerShift" },
    { id: "simple", label: "Simple (Uniform Shift Grid)", short_label: "Simple" },
    { id: "sgm_uniform", label: "SGM Uniform", short_label: "SGM" },
    { id: "linear_quadratic", label: "Linear Quadratic", short_label: "LinQuad" },
    { id: "normal", label: "Normal", short_label: "Normal" },
  ],
  minimax_h3_image: [
    { id: "simple", label: "Simple (PDD Native · Recommended)", short_label: "Simple" },
    { id: "sgm_uniform", label: "SGM Uniform", short_label: "SGM" },
    { id: "beta", label: "Beta", short_label: "Beta" },
    { id: "power_shift", label: "Power Shift", short_label: "PowerShift" },
    { id: "flow_turbo", label: "Flow Turbo", short_label: "FlowTurbo" },
    { id: "linear_quadratic", label: "Linear Quadratic", short_label: "LinQuad" },
  ],
  krea2_turbo_kredit: [
    { id: "simple", label: "Simple (Krea 2 Locked)", short_label: "Simple" },
  ],
  moss_image: [
    { id: "simple", label: "Simple (DMD2 Turbo)", short_label: "Simple" },
  ],
});

export function normalizeSamplerName(name, adapter = "minimax_h3", catalog = null) {
  if (adapter === "krea2_turbo_kredit") return KREA2_LOCKED.sampler_name;
  const list = catalog?.[adapter]?.samplers || FALLBACK_SAMPLERS[adapter] || FALLBACK_SAMPLERS.minimax_h3;
  const allowed = new Set(list.map((s) => s.id));
  const raw = String(name || "").trim().toLowerCase();
  const mapped = LEGACY_SAMPLER_ALIASES[raw] || raw;
  return allowed.has(mapped) ? mapped : (catalog?.[adapter]?.default_sampler || list[0]?.id || "res_multistep");
}

export function normalizeSchedulerName(name, adapter = "minimax_h3", catalog = null) {
  if (adapter === "krea2_turbo_kredit") return KREA2_LOCKED.scheduler;
  const list = catalog?.[adapter]?.schedulers || FALLBACK_SCHEDULERS[adapter] || FALLBACK_SCHEDULERS.minimax_h3;
  const allowed = new Set(list.map((s) => s.id));
  const raw = String(name || "").trim().toLowerCase();
  return allowed.has(raw) ? raw : (catalog?.[adapter]?.default_scheduler || list[0]?.id || "flow_turbo");
}

export function getSamplerShortLabel(id, catalog = null) {
  for (const entry of Object.values(catalog || {})) {
    const hit = (entry?.samplers || []).find((s) => s.id === id);
    if (hit?.short_label) return hit.short_label;
  }
  for (const list of Object.values(FALLBACK_SAMPLERS)) {
    const hit = list.find((s) => s.id === id);
    if (hit?.short_label) return hit.short_label;
  }
  return id || "RES-M";
}

export function getSchedulerShortLabel(id, catalog = null) {
  for (const entry of Object.values(catalog || {})) {
    const hit = (entry?.schedulers || []).find((s) => s.id === id);
    if (hit?.short_label) return hit.short_label;
  }
  for (const list of Object.values(FALLBACK_SCHEDULERS)) {
    const hit = list.find((s) => s.id === id);
    if (hit?.short_label) return hit.short_label;
  }
  return id || "FlowTurbo";
}

export function applyGenerationPresetToState(preset, state, { clampMegapixels, clampSteps, applyPresetDefaultsToAttention } = {}) {
  if (!preset || !state) return;
  state.megapixels = clampMegapixels ? clampMegapixels(preset.megapixels) : Number(preset.megapixels || 0.4);
  state.steps = clampSteps ? clampSteps(preset.steps) : Number(preset.steps || 6);
  if (preset.cfg !== undefined) state.cfg = Number(preset.cfg);
  if (preset.sampler_name) state.samplerName = normalizeSamplerName(preset.sampler_name, "minimax_h3");
  if (preset.scheduler) state.scheduler = normalizeSchedulerName(preset.scheduler, "minimax_h3");
  if (preset.attention_preset) {
    state.attentionPreset = preset.attention_preset;
    if (typeof applyPresetDefaultsToAttention === "function") {
      applyPresetDefaultsToAttention(state.attentionPreset);
    }
  }
}
