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
