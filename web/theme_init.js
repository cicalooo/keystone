(() => {
  try {
    const valid = ["keystone", "vfd", "eink", "cyanotype", "ironbow", "brutalist", "risograph", "sonar", "custom"];
    const saved = localStorage.getItem("keystone_theme");
    if (!saved || !valid.includes(saved) || saved === "keystone") return;
    document.documentElement.dataset.theme = saved;
    if (saved !== "custom") return;

    const raw = JSON.parse(localStorage.getItem("keystone_custom_theme") || "{}");
    const c = (k, fb) => (typeof raw[k] === "string" && /^#[0-9a-fA-F]{3,8}$/.test(raw[k].trim()) ? raw[k].trim() : fb);
    const hexRgb = (h) => {
      let s = h.replace("#", "");
      if (s.length === 3) s = s.split("").map((ch) => ch + ch).join("");
      const n = parseInt(s.slice(0, 6), 16);
      return Number.isFinite(n) ? [(n >> 16) & 255, (n >> 8) & 255, n & 255] : [12, 12, 16];
    };
    const rgba = (h, a) => {
      const [r, g, b] = hexRgb(h);
      return `rgba(${r}, ${g}, ${b}, ${a})`;
    };
    const mix = (h1, h2, t) => {
      const a = hexRgb(h1), b = hexRgb(h2);
      const ch = (i) => Math.round(a[i] + (b[i] - a[i]) * t).toString(16).padStart(2, "0");
      return `#${ch(0)}${ch(1)}${ch(2)}`;
    };

    const scheme = raw.scheme === "light" ? "light" : "dark";
    const bg = c("bg", "#0c0c10");
    const bgElev = c("bg_elev", "#131319");
    const bgCard = c("bg_card", "#16161f");
    const border = c("border", "#252534");
    const text = c("text", "#e8e8f0");
    const textDim = c("text_dim", "#9292a8");
    const accent = c("accent", "#8b5cf6");
    const onAcc = c("text_on_accent", "#ffffff");
    const green = c("green", "#22c55e");
    const amber = c("amber", "#f59e0b");
    const red = c("red", "#ef4444");
    const radius = Math.max(0, Math.min(20, Number.isFinite(Number(raw.radius)) ? Number(raw.radius) : 10));
    const borderW = Math.max(1, Math.min(3, Number.isFinite(Number(raw.border_w)) ? Number(raw.border_w) : 1));
    const fontKey = ["sans", "mono", "serif"].includes(raw.font) ? raw.font : "sans";
    const blurOn = raw.blur !== false;

    const root = document.documentElement.style;
    root.colorScheme = scheme;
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
      "--bg-code": mix(bg, scheme === "light" ? "#000000" : "#000000", scheme === "light" ? 0.06 : 0.25),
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
    for (const [k, v] of Object.entries(vars)) root.setProperty(k, v);
  } catch {}
})();
