import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  KREA2_LOCKED,
  applyGenerationPresetToState,
  getSamplerShortLabel,
  getSchedulerShortLabel,
  normalizeSamplerName,
  normalizeSchedulerName,
} from "../web/sampling_utils.js";
import { estimatePreflightVram, estimateUnetBaseGib } from "../web/vram_preflight.js";
import { applyRemixToState, extractRemixPayload } from "../web/remix.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("sampling_utils enforces Krea 2 lock and migrates legacy res4com_turbo", () => {
  assert.equal(normalizeSamplerName("res4com_turbo", "minimax_h3"), "res_multistep");
  assert.equal(normalizeSamplerName("keystone_turbo", "minimax_h3"), "res_multistep");
  assert.equal(normalizeSamplerName("er_sde", "minimax_h3"), "er_sde");
  assert.equal(normalizeSchedulerName("ddim_uniform", "minimax_h3"), "flow_turbo");

  // Krea 2 is always euler + simple + 8 steps
  assert.equal(normalizeSamplerName("er_sde", "krea2_turbo_kredit"), "euler");
  assert.equal(normalizeSchedulerName("power_shift", "krea2_turbo_kredit"), "simple");
  assert.equal(KREA2_LOCKED.steps, 8);

  assert.equal(getSamplerShortLabel("res_multistep"), "RES-M");
  assert.equal(getSchedulerShortLabel("flow_turbo"), "FlowTurbo");

  const st = { megapixels: 0.4, steps: 6, cfg: 2.0, samplerName: "euler", scheduler: "simple", attentionPreset: "h3_dense" };
  applyGenerationPresetToState(
    { megapixels: 0.8, steps: 8, cfg: 1.0, sampler_name: "res_multistep", scheduler: "power_shift", attention_preset: "h3_sol_quality" },
    st,
    { clampMegapixels: (x) => Number(x), clampSteps: (x) => Number(x) }
  );
  assert.equal(st.megapixels, 0.8);
  assert.equal(st.steps, 8);
  assert.equal(st.cfg, 1.0);
  assert.equal(st.samplerName, "res_multistep");
  assert.equal(st.scheduler, "power_shift");
  assert.equal(st.attentionPreset, "h3_sol_quality");
});

test("vram_preflight estimates quantization footprints and recommends chunked QKV on heavy runs", () => {
  assert.ok(estimateUnetBaseGib("minimax_h3_w4a8.safetensors", "minimax_h3") < estimateUnetBaseGib("minimax_h3_bf16.safetensors", "minimax_h3"));

  const comfortable = estimatePreflightVram({
    modality: "video",
    megapixels: 0.4,
    duration: 5,
    vramGib: 24,
    qkvMode: "auto",
  });
  assert.equal(comfortable.cls, "tier-ok");
  assert.equal(comfortable.action, null);

  const heavyNative = estimatePreflightVram({
    modality: "video",
    megapixels: 1.2,
    duration: 12,
    vramGib: 24,
    qkvMode: "native",
  });
  const heavyChunked = estimatePreflightVram({
    modality: "video",
    megapixels: 1.2,
    duration: 12,
    vramGib: 24,
    qkvMode: "chunked",
  });
  assert.ok(heavyNative.estGib > heavyChunked.estGib);
  assert.equal(heavyNative.action, "chunked_qkv");
});

test("remix restores video, H3 image, and keeps Krea 2 strictly locked", () => {
  const baseState = () => ({
    activeModality: "video",
    mode: "T2VA",
    megapixels: 0.4,
    steps: 6,
    cfg: 1.0,
    duration: 5,
    seed: 0,
    lastFixedSeed: 0,
    samplerName: "res_multistep",
    scheduler: "flow_turbo",
    videoAspectRatio: "16:9",
    aspectRatio: "16:9",
    attentionPreset: "h3_auto",
    cachePreset: "off",
    loras: [],
    krea2: { megapixels: 1.0, steps: 8, sampler_name: "euler", scheduler: "simple", aspect_ratio: "16:9", edit_profile: "identity_v2_restage", ref_boost: 2.0 },
    h3_image: { mode: "H3_IMG_T2I", megapixels: 4.0, steps: 6, sampler_name: "euler", scheduler: "simple", aspect_ratio: "16:9", denoise: 0.75 },
  });

  // 1. Video remix with legacy res4com_turbo migrates cleanly
  const vidRemix = extractRemixPayload({
    mode: "REF2VA",
    aspect_ratio: "9:16",
    duration: 8,
    total_steps: 8,
    attention_preset: "h3_sol_quality",
    cache_preset: "turbo_safe",
    meta: {
      prompt: "Rainy neon alley tracking shot",
      seed: 12345,
      sampler_name: "res4com_turbo",
      scheduler: "power_shift",
      megapixels: 0.8,
      cfg: 1.0,
      loras: [{ on: true, lora: "cinematic.safetensors", strength: 0.7 }],
    },
  });
  assert.ok(vidRemix);
  const stV = baseState();
  applyRemixToState(vidRemix, stV);
  assert.equal(stV.activeModality, "video");
  assert.equal(stV.samplerName, "res_multistep");
  assert.equal(stV.scheduler, "power_shift");
  assert.equal(stV.steps, 8);
  assert.equal(stV.seed, 12345);
  assert.equal(stV.loras.length, 1);

  // 2. Krea 2 remix keeps euler + simple + 8 steps even if tampered metadata is passed
  const k2Remix = extractRemixPayload({
    modality: "image",
    adapter: "krea2_turbo_kredit",
    mode: "KREA2_EDIT",
    prompt: "Editorial portrait",
    steps: 24,
    sampler_name: "er_sde",
    scheduler: "power_shift",
    megapixels: 1.5,
    aspect_ratio: "3:4",
    edit_profile: "general_v2",
    ref_boost: 3.5,
  });
  const stK = baseState();
  applyRemixToState(k2Remix, stK);
  assert.equal(stK.activeModality, "image");
  assert.equal(stK.krea2.sampler_name, "euler");
  assert.equal(stK.krea2.scheduler, "simple");
  assert.equal(stK.krea2.steps, 8);
  assert.equal(stK.krea2.megapixels, 1.5);
  assert.equal(stK.krea2.edit_profile, "general_v2");
  assert.equal(stK.krea2.ref_boost, 3.5);
});

test("web HTML/JS static and dynamic ID integrity check", () => {
  const html = fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8");
  const js = fs.readFileSync(path.join(ROOT, "web", "app.js"), "utf8");

  const staticIds = [...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]);
  const counts = new Map();
  for (const id of staticIds) counts.set(id, (counts.get(id) || 0) + 1);
  const dups = [...counts.entries()].filter(([, c]) => c > 1).map(([id]) => id);
  assert.deepEqual(dups, [], `Duplicate HTML IDs: ${dups.join(", ")}`);

  const dynIds = new Set([...js.matchAll(/id="([a-zA-Z0-9_-]+)"/g)].map((m) => m[1]));
  const allIds = new Set([...staticIds, ...dynIds]);
  const refs = new Set([...js.matchAll(/\$\("([^"]+)"\)/g)].map((m) => m[1]));
  const missing = [...refs].filter((id) => !allIds.has(id)).sort();
  assert.deepEqual(missing, [], `JS $() refs missing from DOM: ${missing.join(", ")}`);

  assert.ok(!html.includes("res4com_turbo") && !html.includes("KeystoneTurboPreset"));
});
