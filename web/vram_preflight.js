export function estimateUnetBaseGib(unetName = "", adapter = "minimax_h3") {
  const n = String(unetName || "").toLowerCase();
  if (adapter === "krea2_turbo_kredit") {
    if (/(nvfp4|mxfp4|fp4|int4|w4a8)/.test(n)) return 9.5;
    if (/(bf16|fp16|f16)/.test(n)) return 21.0;
    return 13.5;
  }
  if (adapter === "minimax_h3_image") {
    if (/(nvfp4|mxfp4|fp4|int4|w4a8)/.test(n)) return 10.5;
    if (/(bf16|fp16|f16)/.test(n)) return 23.0;
    return 15.0;
  }
  if (/(nvfp4|mxfp4|fp4|int4|w4a8)/.test(n)) return 10.5;
  if (/(w6a8|int8|fp8)/.test(n)) return 13.5;
  if (/(bf16|fp16|f16)/.test(n)) return 24.0;
  return 13.5;
}

export function estimatePreflightVram({
  modality = "video",
  adapter = "minimax_h3",
  megapixels = 0.4,
  duration = 5.0,
  vramGib = 24.0,
  qkvMode = "auto",
  unetName = "",
  loraCount = 0,
  refCount = 0,
} = {}) {
  const cardGib = Math.max(8, Number(vramGib) || 24);
  const activeLoras = Math.max(0, Number(loraCount) || 0);
  const refs = Math.max(0, Math.min(8, Number(refCount) || 0));
  const qkv = String(qkvMode || "auto").toLowerCase();
  const base = estimateUnetBaseGib(unetName, modality === "image" ? adapter : "minimax_h3");

  let work = 0;
  if (modality === "image") {
    if (adapter === "minimax_h3_image") {
      work = Math.max(0.5, Number(megapixels) || 4.0) * 1.15;
    } else {
      work = Math.max(0.1, Number(megapixels) || 1.0) * 2.1;
    }
  } else {
    const mp = Math.max(0.1, Number(megapixels) || 0.4);
    const dur = Math.max(1, Number(duration) || 5);
    let rawWork = mp * (dur / 6.0) * 8.5;
    const heavy = mp > 0.5 || dur > 8.5;
    if (qkv === "chunked" || (qkv === "auto" && heavy)) {
      rawWork *= 0.72;
    }
    work = rawWork;
  }

  const estGib = Math.round((base + work + activeLoras * 0.15 + refs * 0.35) * 10) / 10;
  const ratio = estGib / cardGib;

  let cls = "tier-ok";
  let label = "Comfortable";
  let recommendation = "";
  let action = null;

  if (ratio > 0.94) {
    cls = "tier-oom";
    label = "High OOM Risk";
    if (modality !== "image" && qkv !== "chunked") {
      recommendation = "Switch QKV streaming to chunked or lower MP / duration.";
      action = "chunked_qkv";
    } else {
      recommendation = "Lower Megapixels or duration to avoid CUDA OOM.";
      action = "lower_mp";
    }
  } else if (ratio > 0.78) {
    cls = "tier-tight";
    label = "Tight";
    if (modality !== "image" && (qkv === "native" || qkv === "owned_bf16")) {
      recommendation = "Peak memory is tight; chunked QKV gives extra headroom.";
      action = "chunked_qkv";
    } else {
      recommendation = "Close to card capacity; avoid extra background GPU load.";
    }
  }

  return { estGib, ratio, cls, label, recommendation, action };
}
