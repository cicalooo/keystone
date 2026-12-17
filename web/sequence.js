// Smart sequence: how many items the prose asks for ("10 images of…", "a dozen portraits").

export const SEQUENCE_MAX = 50;

const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
  "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50 };
const WORD_RE = new RegExp(
  `\\b(${Object.keys(TENS).join("|")})(?:[- ](${WORDS.slice(1, 10).join("|")}))?\\b|\\b(${WORDS.join("|")}|dozen)\\b`,
  "gi",
);
// A number, up to three words, then an item noun; "35mm photo" / "4k image" do not count.
const COUNT_RE = /\b(\d{1,3})[\s-]+(?:[a-z'-]+\s+){0,3}?(?:images?|photo(?:graph)?s?|pictures?|pics?|shots?|frames?|panels?|scenes?|clips?|videos?|renders?|variations?|versions?|portraits?|stills?|slides?)\b/i;

/** The item count asked for in `text`, clamped to 2..SEQUENCE_MAX; 0 when none (or fewer than 2). */
export function parseSequenceCount(text) {
  const digits = String(text || "").replace(WORD_RE, (_, tens, unit, word) => {
    if (tens) return String(TENS[tens.toLowerCase()] + (unit ? WORDS.indexOf(unit.toLowerCase()) : 0));
    return word.toLowerCase() === "dozen" ? "12" : String(WORDS.indexOf(word.toLowerCase()));
  });
  const n = Number(digits.match(COUNT_RE)?.[1] || 0);
  return n >= 2 ? Math.min(n, SEQUENCE_MAX) : 0;
}

const TAG_RE = /^\[(Image|Clip) (\d+)\/(\d+)\] ([\s\S]*)$/;

/** A sequence user turn's {index, total, noun, request}: from its meta, else the "[Image k/N] …" tag
 *  that turns written before the meta existed carry. null for any other message. */
export function sequenceOf(m) {
  if (m?.role !== "user") return null;
  const hit = TAG_RE.exec(m.content || "");
  const s = m.h3_meta?.sequence;
  if (s?.index && s?.total) {
    return { index: Number(s.index), total: Number(s.total), noun: s.noun || (hit?.[1] === "Clip" ? "clip" : "image"), request: s.request ?? hit?.[4] ?? m.content };
  }
  return hit ? { index: Number(hit[2]), total: Number(hit[3]), noun: hit[1].toLowerCase(), request: hit[4] } : null;
}

/** Fold each sequence run (turns k, k+1, … of one request) into a single entry
 *  { run: true, request, total, noun, items: [{ index, user, assistant }] }; other messages pass through. */
export function groupSequenceTurns(messages) {
  const out = [];
  let run = null;
  for (const m of messages) {
    const seq = sequenceOf(m);
    if (m.role === "user") {
      const last = run?.items[run.items.length - 1];
      if (seq && last && seq.total === run.total && seq.request === run.request && seq.index === last.index + 1) {
        run.items.push({ index: seq.index, user: m, assistant: null });
        continue;
      }
      run = seq ? { run: true, request: seq.request, total: seq.total, noun: seq.noun, items: [{ index: seq.index, user: m, assistant: null }] } : null;
      out.push(run || m);
      continue;
    }
    const item = run?.items[run.items.length - 1];
    if (item && !item.assistant && m.role === "assistant") {
      item.assistant = m;
      continue;
    }
    run = null;
    out.push(m);
  }
  return out;
}
