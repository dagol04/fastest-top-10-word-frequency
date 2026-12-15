// Fastest Top-10 Word Frequency Sprint in Node
//
// Strategy: read the whole input as a Buffer once and scan its bytes in one
// tight loop. Words of up to 10 letters are packed into a single exact
// integer (base 27, digits 1..26, so the packing is injective and the word
// length is recoverable) and counted in a custom open-addressing hash table
// over typed arrays -- no string is allocated per occurrence. Equality is
// the packed integer itself, i.e. the full word, never a hash alone.
// Words longer than 10 letters (rare, but up to 3,000 letters sharing long
// prefixes) are counted in a Map keyed by the actual string, so hash
// collisions of any flavour cannot merge distinct words, and the word
// "constructor" is just another key. Counts live in an Int32Array, so
// counts past 65,535 are exact.
//
// Selection: one pass over the table finds the 10th-highest count; entries
// above it are in, entries equal to it compete lexicographically (byte
// order, a prefix word first) for the remaining places. Long-word entries
// are merged in before the final ordering of at most a handful of rows.

import { readdirSync, readFileSync, writeFileSync } from 'node:fs';

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const fileName = readdirSync(inDir)[0];
const id = fileName.endsWith('.in') ? fileName.slice(0, -3) : fileName;
const buf = readFileSync(inDir + '/' + fileName);
const n = buf.length;

// --- hash table for packed short words -------------------------------------
let cap = 65536;
let mask = cap - 1;
let keys = new Float64Array(cap); // 0 = empty slot; packed words are >= 1
let counts = new Int32Array(cap);
let distinct = 0;

function grow() {
  const oldKeys = keys;
  const oldCounts = counts;
  cap *= 2;
  mask = cap - 1;
  keys = new Float64Array(cap);
  counts = new Int32Array(cap);
  for (let i = 0; i < oldKeys.length; i++) {
    const k = oldKeys[i];
    if (k === 0) continue;
    let slot = Math.imul(k, 2654435761) & mask;
    while (keys[slot] !== 0) slot = (slot + 1) & mask;
    keys[slot] = k;
    counts[slot] = oldCounts[i];
  }
}

const longWords = new Map(); // word string -> count, for words > 10 letters

// --- scan -------------------------------------------------------------------
// Input bytes are only a-z (97..122) and whitespace (9, 10, 13, 32), all
// below 97, so one comparison classifies each byte.
let i = 0;
while (i < n) {
  let c = buf[i];
  if (c < 97) {
    i++;
    continue;
  }
  const start = i;
  let pack = 0;
  let len = 0;
  do {
    pack = pack * 27 + (c - 96);
    len++;
    i++;
    if (i >= n) break;
    c = buf[i];
  } while (c >= 97);

  if (len <= 10) {
    let slot = Math.imul(pack, 2654435761) & mask;
    for (;;) {
      const k = keys[slot];
      if (k === pack) {
        counts[slot]++;
        break;
      }
      if (k === 0) {
        keys[slot] = pack;
        counts[slot] = 1;
        distinct++;
        if (distinct * 2 > cap) grow();
        break;
      }
      slot = (slot + 1) & mask;
    }
  } else {
    const word = buf.toString('latin1', start, i);
    longWords.set(word, (longWords.get(word) | 0) + 1);
  }
}

// --- decode a packed word ---------------------------------------------------
function decode(pack) {
  const codes = [];
  let p = pack;
  while (p > 0) {
    const d = p % 27;
    codes.push(d + 96);
    p = (p - d) / 27;
  }
  codes.reverse();
  return String.fromCharCode(...codes);
}

// Lexicographic (byte) order on packed words without decoding both fully
// into strings is fiddly; candidates here are few except in giant ties,
// where decoding is still cheap relative to the scan.
function lexLess(packA, packB) {
  return decode(packA) < decode(packB);
}

// --- selection --------------------------------------------------------------
// Collect every entry as [count, wordString] only if there are few; the
// common path keeps just the boundary competition.
const totalDistinct = distinct + longWords.size;
let rows; // [word, count]

if (totalDistinct <= 10) {
  rows = [];
  for (let s = 0; s < cap; s++) {
    if (keys[s] !== 0) rows.push([decode(keys[s]), counts[s]]);
  }
  for (const [word, count] of longWords) rows.push([word, count]);
} else {
  // 10th-highest count value across both stores.
  const topCounts = []; // descending, at most 10
  const offerCount = (count) => {
    if (topCounts.length === 10 && count <= topCounts[9]) return;
    let j = topCounts.length;
    while (j > 0 && topCounts[j - 1] < count) j--;
    topCounts.splice(j, 0, count);
    if (topCounts.length > 10) topCounts.pop();
  };
  for (let s = 0; s < cap; s++) {
    if (keys[s] !== 0) offerCount(counts[s]);
  }
  for (const count of longWords.values()) offerCount(count);
  const threshold = topCounts[9];

  const above = []; // count > threshold: definitely in (at most 9 of them)
  const tiedShort = []; // packed words with count == threshold
  const tiedLong = []; // [word, count] with count == threshold
  for (let s = 0; s < cap; s++) {
    const k = keys[s];
    if (k === 0) continue;
    const count = counts[s];
    if (count > threshold) above.push([decode(k), count]);
    else if (count === threshold) tiedShort.push(k);
  }
  for (const [word, count] of longWords) {
    if (count > threshold) above.push([word, count]);
    else if (count === threshold) tiedLong.push([word, count]);
  }

  const places = 10 - above.length;
  // Keep the `places` lexicographically smallest tied words.
  const tied = [];
  for (const pack of tiedShort) {
    if (tied.length === places) {
      // find current maximum
      let maxAt = 0;
      for (let j = 1; j < tied.length; j++) {
        if (lexLess(tied[maxAt].pack, tied[j].pack)) maxAt = j;
      }
      if (!lexLess(pack, tied[maxAt].pack)) continue;
      tied[maxAt] = { pack, word: null };
    } else {
      tied.push({ pack, word: null });
    }
  }
  for (const [word] of tiedLong) {
    if (tied.length === places) {
      let maxAt = 0;
      for (let j = 1; j < tied.length; j++) {
        const wj = tied[j].word ?? decode(tied[j].pack);
        const wm = tied[maxAt].word ?? decode(tied[maxAt].pack);
        if (wm < wj) maxAt = j;
      }
      const wm = tied[maxAt].word ?? decode(tied[maxAt].pack);
      if (!(word < wm)) continue;
      tied[maxAt] = { pack: 0, word };
    } else {
      tied.push({ pack: 0, word });
    }
  }
  rows = above.concat(
    tied.map((t) => [t.word ?? decode(t.pack), threshold]),
  );
}

rows.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));

let out = '';
for (const [word, count] of rows) out += word + ' ' + count + '\n';
writeFileSync(outDir + '/' + id + '.out', out);
