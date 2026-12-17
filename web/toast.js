// Non-blocking notices in place of alert(). tone "info" fades on its own; "error" stays longer
// and is announced assertively. The live region exists before the first notice so it is read out.
let host = null;
function ensureHost() {
  if (host) return host;
  host = document.createElement("div");
  host.className = "toast-host";
  host.setAttribute("aria-live", "polite");
  document.body.appendChild(host);
  return host;
}
if (typeof document !== "undefined") ensureHost(); // node tests import modules that import this

export function toast(message, { tone = "info", ms } = {}) {
  const el = document.createElement("div");
  el.className = `toast toast-${tone}`;
  if (tone === "error") el.setAttribute("role", "alert");
  const text = document.createElement("span");
  text.textContent = message;
  const close = document.createElement("button");
  close.type = "button";
  close.className = "toast-close";
  close.setAttribute("aria-label", "Dismiss");
  close.textContent = "✕";
  close.addEventListener("click", () => el.remove());
  el.append(text, close);
  ensureHost().appendChild(el);
  setTimeout(() => el.remove(), ms ?? (tone === "error" ? 9000 : 3500));
  return el;
}
