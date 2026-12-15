// Fastest Top-10 Word Frequency Sprint in Node
//
// main.ts is a one-line shim requiring this file: Node's type-stripping
// transform of a full-size .ts entry costs measurable CPU on every run,
// and this bounty is scored on CPU net of a do-nothing entry.
//
// The input is read once as a Buffer (plus one sentinel whitespace byte, so
// the scan loop needs no end-of-buffer check) and scanned byte by byte.
// Input bytes are only a-z (97..122) and whitespace (9, 10, 13, 32, all
// below 97), so one comparison classifies each byte.
//
// Words of up to 20 letters are packed into two exact integers, packA for
// letters 1-10 and packB for letters 11-20. The packing is left-aligned
// base 27: letter i (digit 1..26) contributes digit * 27^(9-i). That makes
// the numeric order of the packed pair exactly the lexicographic byte
// order of the word, prefix words first (a shorter word's missing letters
// contribute 0, less than any real digit), so tie-breaking at the 10th
// place is a numeric comparison and no string is ever built for a short
// word except the final answer rows. The scan maintains the multiplier by
// repeatedly multiplying by 1/27; that sequence lands exactly on the
// powers 27^9, 27^8, ..., 27^0 in double arithmetic, and every packed
// value is an integer below 27^10 < 2^53, so packing is exact and
// injective -- equality of the pair is equality of the whole word, never
// a hash alone.
//
// Packed words are counted in a custom open-addressing hash table over
// typed arrays (keysA, keysB, counts). Counts are Int32, so counts past
// 65,535 stay exact, and "constructor" is just another packed key. A
// compact entry list (packA, packB, slot) is kept beside the table so
// growing the table and the final selection scan the distinct words, not
// the whole table.
//
// Words longer than 20 letters (up to 3,000, sharing long prefixes) keep
// their first 20 letters packed, plus length and a rolling hash of the
// tail. They live in buckets keyed by a mix of all of that; a bucket hit
// is only accepted after comparing the actual tail bytes, so words that
// collide under any hash are still counted separately.
//
// Selection: one pass over the distinct words finds the 10th-highest
// count; words above it are in, words equal to it compete
// lexicographically (the packed numeric order, or string order for long
// words) for the remaining places.

const { readdirSync, readFileSync, writeFileSync } = require('node:fs');

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const fileName = readdirSync(inDir)[0];
const id = fileName.endsWith('.in') ? fileName.slice(0, -3) : fileName;
const raw = readFileSync(inDir + '/' + fileName);
const n = raw.length;
const buf = Buffer.allocUnsafe(n + 1);
raw.copy(buf);
buf[n] = 32; // sentinel whitespace: terminates a word at end of file

// --- hash table for packed words (<= 20 letters) ---------------------------
let cap = 65536;
while (cap * 8 < n && cap < 262144) cap *= 2;
let mask = cap - 1;
let keysA = new Float64Array(cap); // 0 = empty slot; packed words are >= 27^9
let keysB = new Float64Array(cap);
let counts = new Int32Array(cap);

// Compact list of distinct packed words, for growing and selection.
let eCap = 32768;
let eA = new Float64Array(eCap);
let eB = new Float64Array(eCap);
let eSlot = new Int32Array(eCap);
let distinct = 0;

function growTable() {
  const oldCounts = counts;
  cap *= 2;
  mask = cap - 1;
  keysA = new Float64Array(cap);
  keysB = new Float64Array(cap);
  counts = new Int32Array(cap);
  for (let idx = 0; idx < distinct; idx++) {
    const a = eA[idx];
    const b = eB[idx];
    let slot = (Math.imul(a, 2654435761) ^ Math.imul(b, 2246822519)) & mask;
    while (keysA[slot] !== 0) slot = (slot + 1) & mask;
    keysA[slot] = a;
    keysB[slot] = b;
    counts[slot] = oldCounts[eSlot[idx]];
    eSlot[idx] = slot;
  }
}

function growEntries() {
  eCap *= 2;
  const nA = new Float64Array(eCap);
  nA.set(eA);
  eA = nA;
  const nB = new Float64Array(eCap);
  nB.set(eB);
  eB = nB;
  const nS = new Int32Array(eCap);
  nS.set(eSlot);
  eSlot = nS;
}

// --- long words (> 20 letters) ---------------------------------------------
const lA = [];
const lB = [];
const lLen = [];
const lHash = [];
const lStart = [];
const lCount = [];
const lBuckets = new Map(); // mixed hash -> array of long-entry indexes

// --- scan -------------------------------------------------------------------
const MULT0 = 27 ** 9;
const INV27 = 0.037037037037037035; // 1/27; mult sequence hits 27^k exactly

let i = 0;
while (i < n) {
  let c = buf[i];
  if (c < 97) {
    i++;
    continue;
  }
  const start = i;
  let packA = 0;
  let packB = 0;
  let len = 0;
  let mult = MULT0;
  let tail = 5381;
  do {
    if (len < 10) {
      packA += (c - 96) * mult;
      mult *= INV27;
    } else if (len < 20) {
      if (len === 10) mult = MULT0;
      packB += (c - 96) * mult;
      mult *= INV27;
    } else {
      tail = (Math.imul(tail, 33) ^ c) | 0;
    }
    len++;
    i++;
    c = buf[i]; // sentinel guarantees this read is in bounds
  } while (c >= 97);

  if (len <= 20) {
    let slot = (packB === 0
      ? Math.imul(packA, 2654435761)
      : Math.imul(packA, 2654435761) ^ Math.imul(packB, 2246822519)) & mask;
    for (;;) {
      const a = keysA[slot];
      if (a === packA && keysB[slot] === packB) {
        counts[slot]++;
        break;
      }
      if (a === 0) {
        keysA[slot] = packA;
        keysB[slot] = packB;
        counts[slot] = 1;
        if (distinct === eCap) growEntries();
        eA[distinct] = packA;
        eB[distinct] = packB;
        eSlot[distinct] = slot;
        distinct++;
        if (distinct * 4 > cap * 3) growTable();
        break;
      }
      slot = (slot + 1) & mask;
    }
  } else {
    const bucketKey =
      (Math.imul(packA, 2654435761) ^
        Math.imul(packB, 2246822519) ^
        tail ^
        len) |
      0;
    let bucket = lBuckets.get(bucketKey);
    let found = -1;
    if (bucket) {
      for (const idx of bucket) {
        if (
          lA[idx] === packA &&
          lB[idx] === packB &&
          lLen[idx] === len &&
          lHash[idx] === tail
        ) {
          // Same first 20 letters, length and tail hash: only the actual
          // tail bytes decide whether this is the same word.
          const other = lStart[idx];
          let equal = true;
          for (let p = 20; p < len; p++) {
            if (buf[start + p] !== buf[other + p]) {
              equal = false;
              break;
            }
          }
          if (equal) {
            found = idx;
            break;
          }
        }
      }
    }
    if (found >= 0) {
      lCount[found]++;
    } else {
      const idx = lA.length;
      lA.push(packA);
      lB.push(packB);
      lLen.push(len);
      lHash.push(tail);
      lStart.push(start);
      lCount.push(1);
      if (bucket) bucket.push(idx);
      else lBuckets.set(bucketKey, [idx]);
    }
  }
}

// --- decode a packed half-word ----------------------------------------------
const MULT = [];
for (let k = 0; k < 10; k++) MULT.push(27 ** (9 - k));

function decodeHalf(key) {
  const codes = [];
  let k = key;
  for (let pos = 0; pos < 10 && k > 0; pos++) {
    const m = MULT[pos];
    const d = Math.floor(k / m);
    if (d === 0) break;
    codes.push(d + 96);
    k -= d * m;
  }
  return String.fromCharCode(...codes);
}

function wordOf(a, b) {
  return b === 0 ? decodeHalf(a) : decodeHalf(a) + decodeHalf(b);
}

// Long words as [word, count] rows (only built once, after counting).
const longRows = [];
for (let j = 0; j < lA.length; j++) {
  longRows.push([buf.toString('latin1', lStart[j], lStart[j] + lLen[j]), lCount[j]]);
}

// --- selection --------------------------------------------------------------
let rows;
if (distinct + longRows.length <= 10) {
  rows = [];
  for (let j = 0; j < distinct; j++) {
    rows.push([wordOf(eA[j], eB[j]), counts[eSlot[j]]]);
  }
  for (const row of longRows) rows.push(row);
} else {
  // 10th-highest count value across both stores.
  const topCounts = [];
  const offer = (count) => {
    if (topCounts.length === 10 && count <= topCounts[9]) return;
    let k = topCounts.length;
    while (k > 0 && topCounts[k - 1] < count) k--;
    topCounts.splice(k, 0, count);
    if (topCounts.length > 10) topCounts.pop();
  };
  for (let j = 0; j < distinct; j++) offer(counts[eSlot[j]]);
  for (const row of longRows) offer(row[1]);
  const threshold = topCounts[9];

  const above = []; // count > threshold: definitely in (at most 9 of them)
  let places = 10;
  for (let j = 0; j < distinct; j++) {
    const count = counts[eSlot[j]];
    if (count > threshold) {
      above.push([wordOf(eA[j], eB[j]), count]);
      places--;
    }
  }
  for (const row of longRows) {
    if (row[1] > threshold) {
      above.push(row);
      places--;
    }
  }

  // The `places` lexicographically smallest words tied at the threshold.
  // Packed pairs compare numerically in lexicographic order; long words
  // compare as strings against the decoded packed candidates.
  const tied = []; // {a, b, word} -- word null until a long word needs it
  for (let j = 0; j < distinct; j++) {
    if (counts[eSlot[j]] !== threshold) continue;
    const a = eA[j];
    const b = eB[j];
    if (tied.length < places) {
      tied.push({ a, b, word: null });
      continue;
    }
    let maxAt = 0;
    for (let k = 1; k < tied.length; k++) {
      if (
        tied[k].a > tied[maxAt].a ||
        (tied[k].a === tied[maxAt].a && tied[k].b > tied[maxAt].b)
      ) {
        maxAt = k;
      }
    }
    if (a < tied[maxAt].a || (a === tied[maxAt].a && b < tied[maxAt].b)) {
      tied[maxAt] = { a, b, word: null };
    }
  }
  for (const row of longRows) {
    if (row[1] !== threshold) continue;
    const word = row[0];
    if (tied.length < places) {
      tied.push({ a: 0, b: 0, word });
      continue;
    }
    let maxAt = 0;
    for (let k = 1; k < tied.length; k++) {
      const wk = tied[k].word ?? wordOf(tied[k].a, tied[k].b);
      const wm = tied[maxAt].word ?? wordOf(tied[maxAt].a, tied[maxAt].b);
      if (wk > wm) maxAt = k;
    }
    if (word < (tied[maxAt].word ?? wordOf(tied[maxAt].a, tied[maxAt].b))) {
      tied[maxAt] = { a: 0, b: 0, word };
    }
  }
  rows = above.concat(
    tied.map((t) => [t.word ?? wordOf(t.a, t.b), threshold]),
  );
}

rows.sort((x, y) => y[1] - x[1] || (x[0] < y[0] ? -1 : 1));

let out = '';
for (const row of rows) out += row[0] + ' ' + row[1] + '\n';
writeFileSync(outDir + '/' + id + '.out', out);
