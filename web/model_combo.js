/* Type-to-filter model dropdowns for the stack selectors.
 *
 * enhanceModelSelect() puts a filter box in front of an existing <select>. The select stays in
 * the DOM as the source of truth: existing code keeps setting .value / innerHTML and listening
 * for "change", and the filter box follows it.
 */

// Mirrors _SLOT_SOURCES in pipeline/stacks.py (tests/test_stacks.py keeps the two in sync).
// Every slot offers every file of its type ("all"); "suggested" lists, per adapter, the
// name-matched discovery lists to show first. Dotted keys index nested lists.
// slot-sources:begin
export const SLOT_SOURCES = {
  "unet": {
    "all": "all_unets",
    "noun": "diffusion models",
    "suggested": {
      "minimax_h3": ["h3_unets"],
      "minimax_h3_image": ["h3_image_unets"],
      "krea2_turbo_kredit": ["krea2_unets"],
      "moss_image": ["moss_unets"]
    }
  },
  "clip": {
    "all": "text_encoders",
    "noun": "text encoders",
    "suggested": {
      "minimax_h3": ["h3_clips"],
      "minimax_h3_image": ["h3_clips"],
      "krea2_turbo_kredit": ["krea2_clips"],
      "moss_image": ["moss_clips"]
    }
  },
  "vae": {
    "all": "vaes",
    "noun": "VAEs",
    "suggested": {"minimax_h3_image": ["h3_image_vaes"], "krea2_turbo_kredit": ["krea2_vaes"], "moss_image": ["moss_vaes"]}
  },
  "video_vae": {"all": "vaes", "noun": "VAEs", "suggested": {"minimax_h3": ["video_vaes"]}},
  "audio_vae": {"all": "vaes", "noun": "VAEs", "suggested": {"minimax_h3": ["audio_vaes"]}},
  "edit_loras.identity_v2": {
    "all": "loras",
    "noun": "LoRAs",
    "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.identity_v2"]}
  },
  "edit_loras.general_v2": {
    "all": "loras",
    "noun": "LoRAs",
    "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.general_v2"]}
  },
  "edit_loras.identity_v1_2": {
    "all": "loras",
    "noun": "LoRAs",
    "suggested": {"krea2_turbo_kredit": ["krea2_edit_loras.identity_v1_2"]}
  }
};
// slot-sources:end

const esc = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

const dedupe = (...lists) => [...new Set(lists.flat().filter((x) => x != null && x !== "").map(String))];

function discoveredList(disc, dotted) {
  let cur = disc;
  for (const part of dotted.split(".")) cur = cur && typeof cur === "object" ? cur[part] : undefined;
  return Array.isArray(cur) ? cur.map(String) : [];
}

/** File name without folder or weight extension. */
export function modelLabel(value) {
  const base = String(value || "").replace(/\\/g, "/").split("/").pop();
  return base.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, "");
}

/** Sub-folder of a model path relative to its model dir ("" at the top level). */
export function modelFolder(value) {
  const parts = String(value || "").replace(/\\/g, "/").split("/");
  return parts.slice(0, -1).join("/");
}

/** Every discovered file for a stack slot: { suggested, others, noun }. */
export function modelSlotGroups(disc, adapter, slot) {
  const src = SLOT_SOURCES[slot];
  if (!src) return { suggested: [], others: [], noun: "models" };
  const d = disc || {};
  const all = discoveredList(d, src.all);
  let suggested = dedupe(...(src.suggested[adapter] || []).map((k) => discoveredList(d, k)));
  if (all.length) {
    const present = new Set(all);
    suggested = suggested.filter((s) => present.has(s));
  }
  const picked = new Set(suggested);
  return { suggested, others: all.filter((v) => !picked.has(v)), noun: src.noun };
}

/** Same grouping from a server schema field ({ options, suggested, noun }). */
export function schemaFieldGroups(field) {
  const opts = (field?.options || []).map(String);
  const sugg = new Set((field?.suggested || []).map(String));
  return {
    blank: opts.includes(""),
    suggested: opts.filter((o) => o && sugg.has(o)),
    others: opts.filter((o) => o && !sugg.has(o)),
    noun: field?.noun || "models",
  };
}

/**
 * Fill a <select> with a slot's files: "Suggested" then "Other <noun>" groups (no groups when
 * one side is empty), an optional "(none)" first, and the current value kept even when the
 * file is no longer on disk.
 */
export function fillModelSelect(sel, { suggested = [], others = [], noun = "models", current = "", blank = false } = {}) {
  if (!sel) return;
  const opt = (v) => `<option value="${esc(v)}" title="${esc(v)}">${esc(modelLabel(v))}</option>`;
  const known = new Set([...suggested, ...others]);
  let html = blank ? `<option value="">(none)</option>` : "";
  if (current && !known.has(current)) {
    html += `<optgroup label="Not found in the model folders">${opt(current)}</optgroup>`;
  }
  if (suggested.length && others.length) {
    html += `<optgroup label="Suggested">${suggested.map(opt).join("")}</optgroup>`;
    html += `<optgroup label="${esc(`Other ${noun}`)}">${others.map(opt).join("")}</optgroup>`;
  } else {
    html += [...suggested, ...others].map(opt).join("");
  }
  sel.innerHTML = html;
  // An empty slot shows "(none)" or an empty box, never a model it isn't using.
  if (current) sel.value = current;
  else sel.selectedIndex = blank ? 0 : -1;
}

/* ---------------- filtering (pure, unit-tested) ---------------- */

export function queryTerms(query) {
  return String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
}

const squash = (s) => String(s).toLowerCase().replace(/[\s_\-./\\]+/g, "");

/** Every term must appear in the text; "h3image" also matches "h3_image". */
export function matchesTerms(text, terms) {
  const low = String(text).toLowerCase();
  const sq = squash(text);
  return terms.every((t) => low.includes(t) || sq.includes(squash(t)));
}

export function filterModelItems(items, query) {
  const terms = queryTerms(query);
  if (!terms.length) return items.slice();
  return items.filter((it) => matchesTerms(`${it.label} ${it.value}`, terms));
}

/** Escaped label with the literal term matches wrapped in <mark>. */
export function highlightLabel(label, terms) {
  const text = String(label);
  const low = text.toLowerCase();
  const marks = new Array(text.length).fill(false);
  for (const t of terms) {
    if (!t) continue;
    let at = low.indexOf(t);
    while (at !== -1) {
      for (let k = at; k < at + t.length; k++) marks[k] = true;
      at = low.indexOf(t, at + t.length);
    }
  }
  let out = "";
  let open = false;
  for (let i = 0; i < text.length; i++) {
    if (marks[i] !== open) {
      out += marks[i] ? "<mark>" : "</mark>";
      open = marks[i];
    }
    out += esc(text[i]);
  }
  return open ? `${out}</mark>` : out;
}

/* ---------------- the combobox ---------------- */

let comboSeq = 0;
const PAGE = 8;

/**
 * Put a type-to-filter box in front of a <select>. Returns the controller; enhancing the same
 * select again returns the existing one.
 */
export function enhanceModelSelect(sel, { placeholder = "Type to filter…" } = {}) {
  if (!sel) return null;
  if (sel._modelCombo) return sel._modelCombo;
  const doc = sel.ownerDocument;
  const win = doc.defaultView;
  const id = `model-combo-${++comboSeq}`;

  const wrap = doc.createElement("div");
  wrap.className = "model-combo";
  const input = doc.createElement("input");
  input.type = "text";
  input.className = "model-combo-input";
  input.placeholder = placeholder;
  input.autocomplete = "off";
  input.spellcheck = false;
  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-expanded", "false");
  input.setAttribute("aria-controls", `${id}-list`);
  if (sel.id) input.dataset.for = sel.id;

  const list = doc.createElement("div");
  list.className = "model-combo-list";
  list.id = `${id}-list`;
  list.setAttribute("role", "listbox");
  // The popover top layer escapes overflow clipping in the flyout and the modal, while the list
  // stays inside them in the DOM, so their outside-click handlers treat clicks here as inside.
  const usePopover = typeof list.showPopover === "function";
  if (usePopover) list.popover = "manual";
  else list.hidden = true;

  sel.parentNode.insertBefore(wrap, sel);
  wrap.append(input, list, sel);
  sel.classList.add("model-combo-native");
  sel.tabIndex = -1;
  sel.setAttribute("aria-hidden", "true");

  const st = { open: false, filtering: false, items: [], view: [], active: -1 };

  const readItems = () =>
    [...sel.options].map((o, index) => ({
      index,
      value: o.value,
      label: o.textContent.trim() || "(none)",
      title: o.title || o.value,
      group: o.parentElement && o.parentElement.tagName === "OPTGROUP" ? o.parentElement.label : "",
      disabled: o.disabled,
    }));

  const selectedLabel = () => {
    const o = sel.options[sel.selectedIndex];
    return o ? o.textContent.trim() : "";
  };

  function syncDisplay() {
    const o = sel.options[sel.selectedIndex];
    if (!st.open || !st.filtering) input.value = selectedLabel();
    input.title = o ? o.title || o.value : "";
    input.disabled = sel.disabled;
    if (st.open) {
      st.items = readItems();
      render();
    }
  }

  function setActive(i, scroll = true) {
    const rows = list.querySelectorAll(".model-combo-option");
    if (!rows.length) {
      st.active = -1;
      input.removeAttribute("aria-activedescendant");
      return;
    }
    st.active = Math.max(0, Math.min(rows.length - 1, i));
    rows.forEach((r, k) => r.classList.toggle("is-active", k === st.active));
    const row = rows[st.active];
    input.setAttribute("aria-activedescendant", row.id);
    if (scroll) row.scrollIntoView({ block: "nearest" });
  }

  function render() {
    const q = st.filtering ? input.value : "";
    const terms = queryTerms(q);
    st.view = filterModelItems(st.items, q).filter((it) => !it.disabled);
    list.textContent = "";
    if (!st.view.length) {
      const empty = doc.createElement("div");
      empty.className = "model-combo-empty";
      empty.textContent = st.items.length ? `Nothing matches “${q.trim()}”` : "No models found";
      list.append(empty);
      setActive(-1);
      return;
    }
    let group = null;
    st.view.forEach((it, i) => {
      if (it.group !== group) {
        if (it.group) {
          const h = doc.createElement("div");
          h.className = "model-combo-group";
          h.setAttribute("role", "presentation");
          h.textContent = it.group;
          list.append(h);
        } else if (group !== null) {
          const sep = doc.createElement("div");
          sep.className = "model-combo-sep";
          sep.setAttribute("role", "presentation");
          list.append(sep);
        }
        group = it.group;
      }
      const row = doc.createElement("div");
      row.className = "model-combo-option";
      row.id = `${id}-opt-${i}`;
      row.dataset.index = String(i);
      row.setAttribute("role", "option");
      const selected = it.index === sel.selectedIndex;
      row.setAttribute("aria-selected", String(selected));
      row.classList.toggle("is-selected", selected);
      row.title = it.title;
      const name = doc.createElement("span");
      name.className = "model-combo-name";
      name.innerHTML = highlightLabel(it.label, terms);
      row.append(name);
      const dir = modelFolder(it.value);
      if (dir) {
        const d = doc.createElement("span");
        d.className = "model-combo-dir";
        d.textContent = dir;
        row.append(d);
      }
      list.append(row);
    });
    if (st.active < 0 || st.active >= st.view.length) st.active = 0;
    setActive(st.active, false);
  }

  function position() {
    if (!st.open) return;
    if (!input.isConnected) {
      close();
      return;
    }
    const r = input.getBoundingClientRect();
    const vw = win.innerWidth;
    const vh = win.innerHeight;
    if (r.bottom < 0 || r.top > vh || (!r.width && !r.height)) {
      close();
      return;
    }
    const below = vh - r.bottom - 8;
    const above = r.top - 8;
    const up = below < 180 && above > below;
    const maxH = Math.max(96, Math.min(340, up ? above : below));
    const width = Math.min(Math.max(r.width, 300), vw - 16);
    const left = Math.max(8, Math.min(r.left, vw - width - 8));
    Object.assign(list.style, {
      left: `${left}px`,
      width: `${width}px`,
      maxHeight: `${maxH}px`,
      top: up ? "auto" : `${r.bottom + 4}px`,
      bottom: up ? `${vh - r.top + 4}px` : "auto",
    });
  }

  function open() {
    if (st.open || sel.disabled) return;
    st.open = true;
    st.filtering = false;
    st.items = readItems();
    st.active = Math.max(0, st.items.filter((it) => !it.disabled).findIndex((it) => it.index === sel.selectedIndex));
    input.setAttribute("aria-expanded", "true");
    wrap.classList.add("is-open");
    render();
    if (usePopover) {
      try {
        list.showPopover();
      } catch {}
    } else {
      list.hidden = false;
    }
    position();
    setActive(st.active);
    win.addEventListener("scroll", position, true);
    win.addEventListener("resize", position);
  }

  function close() {
    if (!st.open) return;
    st.open = false;
    st.filtering = false;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    wrap.classList.remove("is-open");
    if (usePopover) {
      try {
        list.hidePopover();
      } catch {}
    } else {
      list.hidden = true;
    }
    win.removeEventListener("scroll", position, true);
    win.removeEventListener("resize", position);
    syncDisplay();
  }

  function commit(item) {
    close();
    if (!item || item.index === sel.selectedIndex) return;
    sel.selectedIndex = item.index;
    sel.dispatchEvent(new Event("input", { bubbles: true }));
    sel.dispatchEvent(new Event("change", { bubbles: true }));
  }

  // Start a fresh search when typing over the displayed model name.
  function startFiltering() {
    if (!st.filtering) {
      input.value = "";
      st.filtering = true;
    }
  }

  input.addEventListener("click", () => {
    if (st.open && !st.filtering) close();
    else open();
  });
  input.addEventListener("input", () => {
    if (!st.open) open();
    st.filtering = true;
    st.active = 0;
    render();
    position();
  });
  input.addEventListener("paste", () => startFiltering());
  input.addEventListener("keydown", (e) => {
    const k = e.key;
    if (k.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      startFiltering();
      return;
    }
    if (k === "Backspace" || k === "Delete") {
      if (!st.filtering) {
        e.preventDefault();
        startFiltering();
        if (!st.open) open();
        st.filtering = true;
        render();
      }
      return;
    }
    if (k === "ArrowDown" || k === "ArrowUp" || k === "PageDown" || k === "PageUp") {
      e.preventDefault();
      if (!st.open) {
        open();
        return;
      }
      const step = k === "ArrowDown" ? 1 : k === "ArrowUp" ? -1 : k === "PageDown" ? PAGE : -PAGE;
      setActive(st.active + step);
      return;
    }
    if ((k === "Home" || k === "End") && st.open && !st.filtering) {
      e.preventDefault();
      setActive(k === "Home" ? 0 : st.view.length - 1);
      return;
    }
    if (k === "Enter") {
      e.preventDefault();
      if (!st.open) open();
      else if (st.active >= 0) commit(st.view[st.active]);
      else close();
      return;
    }
    if (k === "Escape" && st.open) {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    if (k === "Tab" && st.open) {
      if (st.filtering && st.active >= 0) commit(st.view[st.active]);
      else close();
    }
  });
  input.addEventListener("blur", () => close());

  // Keep focus in the input while using the list, and stop the surrounding <label> from
  // forwarding option clicks back to the input.
  list.addEventListener("mousedown", (e) => e.preventDefault());
  list.addEventListener("click", (e) => {
    e.preventDefault();
    const row = e.target.closest(".model-combo-option");
    if (row) commit(st.view[Number(row.dataset.index)]);
  });
  list.addEventListener("mousemove", (e) => {
    const row = e.target.closest(".model-combo-option");
    if (row && Number(row.dataset.index) !== st.active) setActive(Number(row.dataset.index), false);
  });

  // Follow programmatic changes to the select: .value / .selectedIndex, rebuilt options, disabled.
  const proto = win.HTMLSelectElement.prototype;
  for (const prop of ["value", "selectedIndex"]) {
    const d = Object.getOwnPropertyDescriptor(proto, prop);
    Object.defineProperty(sel, prop, {
      configurable: true,
      enumerable: true,
      get() {
        return d.get.call(this);
      },
      set(v) {
        d.set.call(this, v);
        syncDisplay();
      },
    });
  }
  new win.MutationObserver(syncDisplay).observe(sel, {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: ["disabled", "label", "selected"],
  });
  sel.addEventListener("change", syncDisplay);

  syncDisplay();
  const ctl = { input, list, select: sel, open, close, sync: syncDisplay };
  sel._modelCombo = ctl;
  return ctl;
}
