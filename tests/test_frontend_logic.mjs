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
import {
  MEDIA_EXTS,
  clipboardLocalPaths,
  composerSubjectChips,
  filterSubjects,
  findMentions,
  insertMention,
  mediaKindForName,
  mentionAtCaret,
  refmodBadge,
  subjectCountsText,
  subjectsForRender,
  uploadNameFor,
} from "../web/cluster.js";
import { compileLayoutPrompt, remapBoxes, snapCanvas } from "../web/bbox_editor.js";
import { SEQUENCE_MAX, groupSequenceTurns, parseSequenceCount, sequenceOf } from "../web/sequence.js";
import {
  addClip, clipStarts, emptyProject, exportClips, locate, moveClip, normalizeProject, projectDuration,
  removeClip, splitClip, trimClip,
} from "../web/timeline/model.js";
import {
  filterModelItems,
  highlightLabel,
  matchesTerms,
  modelFolder,
  modelLabel,
  modelSlotGroups,
  queryTerms,
  schemaFieldGroups,
} from "../web/model_combo.js";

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
  assert.equal(vidRemix.loras.length, 1); // the app puts these on the remixed stack
  assert.equal("loras" in stV, false);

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
  const js = fs.readFileSync(path.join(ROOT, "web", "app.js"), "utf8")
    + fs.readFileSync(path.join(ROOT, "web", "cluster_ui.js"), "utf8");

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

const SUBJECTS = [
  { id: "s1", handle: "alice", name: "Alice Moreau", aliases: ["Ali"], category: "person", counts: { image: 2 }, description: "red coat" },
  { id: "s2", handle: "bike", name: "Grandpa's bike", aliases: [], category: "vehicle", counts: { image: 1, video: 1 } },
  { id: "s3", handle: "narrator", name: "Narrator", aliases: ["voice of god"], category: "voice", counts: { audio: 1 } },
];

test("cluster mentions mirror the server: no e-mails, no dialogue, :voice part", () => {
  assert.deepEqual(
    findMentions("@Alice rides @bike; mail me@x.com <d>hi @narrator</d> then @narrator:voice and @alice"),
    [{ handle: "alice", part: "visual" }, { handle: "bike", part: "visual" }, { handle: "narrator", part: "voice" }],
  );
  assert.equal(mentionAtCaret("hello @al", 9).query, "al");
  assert.equal(mentionAtCaret("hello @al", 9).start, 6);
  assert.equal(mentionAtCaret("mail me@al", 10), null);
  assert.equal(mentionAtCaret("no mention", 5), null);
  assert.equal(mentionAtCaret("@", 1).query, "");
  const ins = insertMention("hi @al and more", 6, 3, "alice");
  assert.equal(ins.text, "hi @alice and more");
  assert.equal(ins.caret, "hi @alice ".length);
  const ins2 = insertMention("@alxyz", 3, 0, "alice");
  assert.equal(ins2.text, "@alice ");
});

test("cluster filtering ranks handle, name, alias, then substring matches", () => {
  assert.deepEqual(filterSubjects(SUBJECTS, "al").map((s) => s.id), ["s1"]);
  assert.deepEqual(filterSubjects(SUBJECTS, "voice").map((s) => s.id), ["s3"]);
  assert.deepEqual(filterSubjects(SUBJECTS, "").map((s) => s.id), ["s1", "s2", "s3"]);
  assert.deepEqual(filterSubjects(SUBJECTS, "", { category: "vehicle" }).map((s) => s.id), ["s2"]);
  assert.deepEqual(filterSubjects(SUBJECTS, "coat").map((s) => s.id), ["s1"]);
  assert.equal(filterSubjects(SUBJECTS, "", { limit: 2 }).length, 2);
});

test("composer subject chips: picked first, then mentioned; unknown ids dropped", () => {
  const chips = composerSubjectChips(["s2", "gone"], "@alice on @bike", SUBJECTS);
  assert.deepEqual(chips.map((c) => [c.subject.id, c.picked, c.mentioned]), [["s2", true, true], ["s1", false, true]]);
  assert.equal(subjectCountsText({ image: 2, video: 1, audio: 1 }), "2 images · 1 clip · 1 audio");
  assert.equal(subjectCountsText({}), "no media");
  assert.equal(refmodBadge({ state: "stale" }).tone, "amber");
  assert.equal(refmodBadge(null).key, "none");
});

test("renders and remix carry a reply's subjects with their labels", () => {
  const meta = {
    mode: "REF2VA",
    prompt: "<Picture 1> rides <Picture 2>",
    subjects: [{ id: "s1", handle: "alice", labels: { visual: ["<Picture 1>"], audio: [] } },
      { id: "s2", handle: "bike", labels: { visual: ["<Picture 2>"], audio: [] } }],
  };
  assert.deepEqual(subjectsForRender(meta).subject_ids, ["s1", "s2"]);
  assert.deepEqual(subjectsForRender({ subject_ids: ["s9"] }), { subject_ids: ["s9"], subjects: [] });
  const remix = extractRemixPayload(meta);
  assert.equal(remix.subjects.length, 2);
  const st = { h3_image: {}, krea2: {}, subjectIds: [], subjectLabels: [] };
  applyRemixToState(remix, st);
  assert.deepEqual(st.subjectIds, ["s1", "s2"]);
  assert.equal(st.subjectLabels[1].labels.visual[0], "<Picture 2>");
  const img = extractRemixPayload({ mode: "KREA2_T2I", prompt: "x", subjects: meta.subjects });
  assert.deepEqual(img.subjects, []);
});

test("pasted media: upload names from MIME, local paths from file-manager copies", () => {
  // The client's extension lists must match the server's, which types members by extension.
  const py = fs.readFileSync(path.join(ROOT, "server", "cluster.py"), "utf8");
  for (const [kind, name] of [["image", "IMAGE_EXTS"], ["video", "VIDEO_EXTS"], ["audio", "AUDIO_EXTS"]]) {
    const m = py.match(new RegExp(`^${name} = \\{([^}]*)\\}`, "m"));
    assert.ok(m, `${name} not found in server/cluster.py`);
    const server = [...m[1].matchAll(/"([^"]+)"/g)].map((x) => x[1]).sort();
    assert.deepEqual([...MEDIA_EXTS[kind]].sort(), server, `${kind} extensions drifted from server/cluster.py`);
  }

  assert.equal(mediaKindForName("/a/b/Clip.MOV"), "video");
  assert.equal(mediaKindForName("voice.m4a"), "audio");
  assert.equal(mediaKindForName("notes.txt"), null);
  assert.equal(mediaKindForName("archive.png.zip"), null);

  assert.equal(uploadNameFor("shot.png", "image/png"), "shot.png");
  assert.equal(uploadNameFor("image", "image/png"), "image.png");
  assert.equal(uploadNameFor("blob", "audio/mpeg"), "blob.mp3");
  assert.equal(uploadNameFor("", "video/quicktime"), "pasted.mov");
  assert.equal(uploadNameFor("clip.bin", "video/webm; codecs=vp9"), "clip.webm");
  assert.equal(uploadNameFor("doc.pdf", "application/pdf"), "doc.pdf");  // left for the server to refuse

  // text/uri-list from a file manager: comments skipped, %-escapes decoded, non-media and remote dropped
  assert.deepEqual(
    clipboardLocalPaths("# copied\r\nfile:///home/u/My%20Pics/a.png\r\nfile:///home/u/notes.txt\r\nhttps://x.test/b.png\r\nfile://localhost/srv/v.mp4\r\nfile://otherhost/c.png", ""),
    ["/home/u/My Pics/a.png", "/srv/v.mp4"]);
  // plain text counts only when every line is a path or file:// URI
  assert.deepEqual(clipboardLocalPaths("", "/home/u/a.wav\nfile:///home/u/b.flac\n/home/u/a.wav"), ["/home/u/a.wav", "/home/u/b.flac"]);
  assert.deepEqual(clipboardLocalPaths("", "see /home/u/a.png for the look"), []);
  assert.deepEqual(clipboardLocalPaths("", "relative/a.png"), []);
  assert.deepEqual(clipboardLocalPaths("", ""), []);
});

test("stack model slots list every file of their type, name matches first", () => {
  const disc = {
    all_unets: ["minimax_h3_ref2va.safetensors", "krea2_turbo.safetensors", "flux/flux_dev.safetensors", "my_tune.safetensors"],
    h3_unets: ["minimax_h3_ref2va.safetensors"],
    krea2_unets: ["krea2_turbo.safetensors", "gone.safetensors"],
    h3_image_unets: [],
    vaes: ["sol_vae.safetensors", "audio_vae.safetensors", "ae.safetensors"],
    audio_vaes: ["audio_vae.safetensors"],
    loras: ["krea2_identity_edit_v2.safetensors", "style.safetensors"],
    krea2_edit_loras: { identity_v2: ["krea2_identity_edit_v2.safetensors"] },
  };
  const h3 = modelSlotGroups(disc, "minimax_h3", "unet");
  assert.deepEqual(h3.suggested, ["minimax_h3_ref2va.safetensors"]);
  assert.deepEqual(h3.others, ["krea2_turbo.safetensors", "flux/flux_dev.safetensors", "my_tune.safetensors"]);
  assert.equal(h3.noun, "diffusion models");
  // suggestions not on disk any more are dropped; no suggestions → everything in "others"
  assert.deepEqual(modelSlotGroups(disc, "krea2_turbo_kredit", "unet").suggested, ["krea2_turbo.safetensors"]);
  assert.equal(modelSlotGroups(disc, "minimax_h3_image", "unet").others.length, 4);
  const avae = modelSlotGroups(disc, "minimax_h3", "audio_vae");
  assert.deepEqual([...avae.suggested, ...avae.others], ["audio_vae.safetensors", "sol_vae.safetensors", "ae.safetensors"]);
  const lora = modelSlotGroups(disc, "krea2_turbo_kredit", "edit_loras.identity_v2");
  assert.deepEqual(lora, { suggested: ["krea2_identity_edit_v2.safetensors"], others: ["style.safetensors"], noun: "LoRAs" });
  assert.deepEqual(modelSlotGroups({}, "minimax_h3", "unet"), { suggested: [], others: [], noun: "diffusion models" });

  const f = schemaFieldGroups({ options: ["", "b", "a", "c"], suggested: ["b"], noun: "LoRAs" });
  assert.deepEqual(f, { blank: true, suggested: ["b"], others: ["a", "c"], noun: "LoRAs" });
});

test("model filter: every typed word must match, separators optional, matches highlighted", () => {
  const items = [
    { value: "minimax_h3_ref2va_int8.safetensors", label: "minimax_h3_ref2va_int8" },
    { value: "minimax_h3_image_pruned.safetensors", label: "minimax_h3_image_pruned" },
    { value: "krea2/krea2_turbo.safetensors", label: "krea2_turbo" },
  ];
  const names = (q) => filterModelItems(items, q).map((it) => it.label);
  assert.equal(names("").length, 3);
  assert.deepEqual(names("h3"), ["minimax_h3_ref2va_int8", "minimax_h3_image_pruned"]);
  assert.deepEqual(names("H3 IMAGE"), ["minimax_h3_image_pruned"]);
  assert.deepEqual(names("h3image"), ["minimax_h3_image_pruned"]);
  assert.deepEqual(names("int8 ref"), ["minimax_h3_ref2va_int8"]);
  assert.deepEqual(names("krea2/"), ["krea2_turbo"]);      // folder part of the path counts
  assert.deepEqual(names("sdxl"), []);
  assert.deepEqual(queryTerms("  A  b "), ["a", "b"]);
  assert.equal(matchesTerms("flux-dev.fp8", ["fluxdev"]), true);

  assert.equal(highlightLabel("minimax_h3_image", ["h3", "image"]), "minimax_<mark>h3</mark>_<mark>image</mark>");
  assert.equal(highlightLabel("a<b>", ["b"]), "a&lt;<mark>b</mark>&gt;");
  assert.equal(highlightLabel("aaa", ["aa"]), "<mark>aa</mark>a");
  assert.equal(modelLabel("flux/flux_dev.safetensors"), "flux_dev");
  assert.equal(modelFolder("a/b/c.safetensors"), "a/b");
  assert.equal(modelFolder("c.safetensors"), "");
});

test("MOSS BBOX compiler converts xyxy draft to centralized yxyx (author example)", () => {
  const json = JSON.parse(compileLayoutPrompt("A travel poster.", {
    width: 1536,
    height: 1024,
    boxes: [
      { label: "text", caption: "Large title.", text: "EXPLORE", bbox: [176, 224, 800, 864] },
      { label: "object", caption: "Mountain.", text: "ignored for objects", bbox: [0, 0, 1536, 100] },
    ],
  }));
  assert.equal(json.bbox_coord_space, "abs_centralized");
  assert.equal(json.bbox_format, "yxyx");
  assert.equal(json.summary.caption, "A travel poster.");
  assert.deepEqual(json.items[0].bbox, [-288, -592, 352, 32]); // author's worked example
  assert.equal(json.items[0].text, "EXPLORE");
  assert.equal("text" in json.items[1], false);
  assert.deepEqual(snapCanvas(1535, 1023), { width: 1536, height: 1024 });
});

test("MOSS BBOX lockCanvas remap scales boxes proportionally to the new sampling canvas", () => {
  const boxes = [{ bbox: [176, 224, 800, 864] }];
  remapBoxes(boxes, 1536, 1024, 768, 1152); // 16:9-ish -> 2:3 at half width
  assert.deepEqual(boxes[0].bbox, [88, 252, 400, 972]);
});

test("smart sequence reads the item count from prose", () => {
  assert.equal(parseSequenceCount("Create 10 images of a photoshoot with a red haired woman in Japanese Mall"), 10);
  assert.equal(parseSequenceCount("ten candid fashion photos, golden hour"), 10);
  assert.equal(parseSequenceCount("a 6-panel comic of a cat stealing toast"), 6);
  assert.equal(parseSequenceCount("Twenty-four stills from a heist movie"), 24);
  assert.equal(parseSequenceCount("a dozen portraits of the same knight"), 12);
  assert.equal(parseSequenceCount("shot on 35mm film, 8 shots of a rainy street"), 8);
  assert.equal(parseSequenceCount("a 4k image of a fox"), 0);
  assert.equal(parseSequenceCount("one image of a fox"), 0);
  assert.equal(parseSequenceCount("a woman in a mall"), 0);
  assert.equal(parseSequenceCount("200 images of rain"), SEQUENCE_MAX);
});

test("a sequence run folds into one entry; other messages pass through", () => {
  const ask = "4 images of a photoshoot";
  const u = (id, k, n = 4, text = ask) => ({ id, role: "user", content: `[Image ${k}/${n}] ${text}`, h3_meta: { sequence: { index: k, total: n, noun: "image", request: text } } });
  const legacy = (id, k) => ({ id, role: "user", content: `[Clip ${k}/2] chase` }); // written before the meta existed
  const a = (id) => ({ id, role: "assistant", content: "p" });
  const msgs = [
    { id: "p0", role: "user", content: "hello" }, a("p1"),
    u("u1", 1), a("a1"), u("u2", 2), a("a2"), u("u3", 3), // turn 3 stopped before its reply
    u("v1", 1, 3, "other"), a("b1"), // a new request starts a new run
    legacy("l1", 1), a("c1"), legacy("l2", 2), a("c2"),
    { id: "x", role: "user", content: "next" },
  ];
  const out = groupSequenceTurns(msgs);
  assert.deepEqual(out.map((e) => (e.run ? `run:${e.request}:${e.items.length}` : e.id)),
    ["p0", "p1", `run:${ask}:3`, "run:other:1", "run:chase:2", "x"]);
  assert.deepEqual(out[2].items.map((it) => [it.index, it.assistant?.id ?? null]), [[1, "a1"], [2, "a2"], [3, null]]);
  assert.equal(out[4].noun, "clip");
  assert.equal(sequenceOf(a("z")), null);
  assert.equal(sequenceOf({ role: "user", content: "[Image 1/2] x" }).request, "x");
});

test("timeline model: add, split, trim, move, remove and export stay contiguous", () => {
  const src = (n, d) => ({ rel_path: `video/${n}.mp4`, url: `/api/outputs/video/${n}.mp4`, filename: `${n}.mp4`, duration: d });
  let p = addClip(addClip(emptyProject(), src("a", 4)), src("b", 2));
  assert.equal(projectDuration(p), 6);
  p = splitClip(p, 1.5); // a -> [0, 1.5) + [1.5, 4)
  assert.deepEqual(exportClips(p), [
    { rel_path: "video/a.mp4", in: 0, out: 1.5 }, { rel_path: "video/a.mp4", in: 1.5, out: 4 }, { rel_path: "video/b.mp4", in: 0, out: 2 }]);
  assert.equal(splitClip(p, 1.52), p); // a cut too close to an edge is a no-op
  p = trimClip(p, 2, { in: 0.5, out: 99 }); // out clamps to the source length
  assert.deepEqual([p.tracks[0].clips[2].in, p.tracks[0].clips[2].out], [0.5, 2]);
  p = trimClip(p, 0, { out: 0 }); // never shorter than MIN_CLIP
  assert.ok(Math.abs(p.tracks[0].clips[0].out - 0.1) < 1e-9);
  assert.deepEqual(clipStarts(p).map((t) => +t.toFixed(3)), [0, 0.1, 2.6]);
  const hit = locate(p, 2.7);
  assert.equal(hit.index, 2);
  assert.ok(Math.abs(hit.offset - 0.1) < 1e-9);
  assert.equal(locate(p, 99).index, 2); // past the end holds the last clip
  const before = p;
  p = moveClip(p, 2, 0);
  assert.equal(p.tracks[0].clips[0].filename, "b.mp4");
  assert.equal(before.tracks[0].clips[0].filename, "a.mp4"); // operations never mutate their input
  p = removeClip(p, 0);
  assert.equal(p.tracks[0].clips.length, 2);
  assert.deepEqual(normalizeProject({ nope: true }), emptyProject());
  assert.equal(normalizeProject(p), p);
});
