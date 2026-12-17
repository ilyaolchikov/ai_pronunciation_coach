export const REFERENCE_PLAYBACK_RATE = 0.4;

const soundExamples = new Map<string, [spelling: string, example: string]>([
  ["θ", ["th", "think"]], ["ð", ["th", "this"]], ["ɹ", ["r", "red"]],
  ["ʃ", ["sh", "she"]], ["ʒ", ["s", "measure"]], ["tʃ", ["ch", "chair"]],
  ["dʒ", ["j", "jump"]], ["ŋ", ["ng", "sing"]], ["j", ["y", "yes"]],
  ["l", ["l", "leaf"]], ["v", ["v", "van"]], ["w", ["w", "warm"]],
  ["b", ["b", "bed"]], ["d", ["d", "dog"]], ["f", ["f", "fish"]],
  ["g", ["g", "go"]], ["ɡ", ["g", "go"]], ["h", ["h", "hat"]],
  ["k", ["k", "kite"]], ["m", ["m", "moon"]], ["n", ["n", "net"]],
  ["p", ["p", "pen"]], ["s", ["s", "sun"]], ["t", ["t", "top"]], ["z", ["z", "zoo"]],
  ["eɪ", ["ay", "day"]], ["aɪ", ["igh", "light"]], ["oʊ", ["oa", "boat"]],
  ["aʊ", ["ow", "now"]], ["ɔɪ", ["oy", "boy"]], ["æ", ["a", "cat"]],
  ["ɛ", ["e", "bed"]], ["ɪ", ["i", "sit"]], ["i", ["ee", "see"]],
  ["ʊ", ["oo", "foot"]], ["u", ["oo", "food"]], ["ʌ", ["u", "cup"]],
  ["ɑ", ["o", "hot"]], ["ɔ", ["aw", "law"]], ["ə", ["a", "about"]],
  ["ɝ", ["er", "her"]], ["ɜ˞", ["er", "her"]], ["ɚ", ["er", "teacher"]], ["ə˞", ["er", "teacher"]],
]);

export function soundLabel(sound: string) {
  const example = soundExamples.get(sound);
  return example ? `${example[0]} as in ${example[1]} /${sound}/` : `/${sound}/`;
}

function soundCue(sound: string) {
  const example = soundExamples.get(sound);
  return example ? `the “${example[0]}” sound (as in “${example[1]}”)` : undefined;
}

export function repeatWord(word: string) {
  return `Say “${word}” slowly, then read the whole sentence again.`;
}

export function learnerTip(tip: string) {
  // Saved attempts store the coach's English templates as text.
  const unclear = /^Listen to \/([^/]+)\/ in “([^”]+)” and try it again; it did not sound quite right\.$/u.exec(tip);
  if (unclear) {
    const [, sound, word] = unclear;
    const example = soundExamples.get(sound);
    return example
      ? `Say “${word}” slowly. Focus on the “${example[0]}” sound in “${example[1]}”.`
      : repeatWord(word);
  }

  const retry = /^Try “([^”]+)” again(?:; some of its sounds were off|\. .+the model could not determine a reliable correction)\.$/u.exec(tip);
  if (retry) return repeatWord(retry[1]);

  return tip.replace(/\/([^/\s]+)\//gu, (notation: string, sound: string) => soundCue(sound) ?? notation)
    .replace(/; ([a-z])/g, (_, first: string) => `. ${first.toUpperCase()}`);
}
