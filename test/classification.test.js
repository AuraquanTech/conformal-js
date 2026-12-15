import test from 'node:test';
import assert from 'node:assert/strict';
import { calibrate, createCalibrator, conformalSet } from '../src/conformal.js';
import { lacScores, apsScores, multiclassSet, createClassConditionalCalibrator } from '../src/classification.js';

test('LAC and APS scores: original order, ties, one injected draw', () => {
  const p = Object.freeze([0.25, 0.5, 0.25]);
  assert.deepEqual(lacScores(p), [0.75, 0.5, 0.75]);
  assert.deepEqual(apsScores(p), [0.75, 0.5, 1]);
  assert.deepEqual(apsScores(p, { randomized: false }), [0.75, 0.5, 1]);
  let draws = 0;
  const options = { randomized: true, rng: () => { draws++; return 0.5; } };
  assert.deepEqual(apsScores(p, options), [0.625, 0.25, 0.875]);
  assert.equal(draws, 1);
  assert.deepEqual(apsScores(p, { randomized: true, rng: () => 0 }), [0.5, 0, 0.75]);
  assert.deepEqual(apsScores([0, 1, 0]), [1, 1, 1]);
  assert.deepEqual(p, [0.25, 0.5, 0.25]);
});

test('probability validation: dense, finite, bounded entries, no normalization', () => {
  for (const fn of [lacScores, apsScores]) {
    for (const bad of [null, '0.5,0.5', {}, [0.5, '0.5'], Object.assign(new Array(3), { 0: 1, 2: 0 }),
      new BigInt64Array(0), new BigUint64Array(0), new DataView(new ArrayBuffer(8))]) {
      assert.throws(() => fn(bad), TypeError);
    }
    for (const bad of [[], [1], [NaN, 1], [Infinity, 0], [-0.1, 1], [1.1, 0],
    [0.25, 0.25], [0.5, 0.5001], [-3, 1, 2], [0.5, 0.2], [1.5, -0.5]]) {
      assert.throws(() => fn(bad), RangeError);
    }
    // Entry validation remains mandatory even if the sum check cannot fail.
    assert.throws(() => fn([1.5, -0.5], { sumTolerance: 100 }), RangeError);
    assert.throws(() => fn(new Float64Array(new SharedArrayBuffer(16))), TypeError);
    const typed = new Float32Array([0.5, 0.25, 0.25]);
    assert.deepEqual(fn(typed), fn(Array.from(typed)));
    assert.deepEqual(Array.from(typed), [0.5, 0.25, 0.25]);
  }
});

test('sumTolerance options: configurable, strict types, original scores preserved', () => {
  const p = [0.5, 0.500001];
  for (const fn of [lacScores, apsScores]) {
    assert.doesNotThrow(() => fn(p));
    assert.throws(() => fn(p, { sumTolerance: 1e-9 }), RangeError);
    assert.throws(() => fn(p, { sumTolerance: 0 }), RangeError);
    assert.doesNotThrow(() => fn([0.5, 0.5], { sumTolerance: 0 }));
    assert.doesNotThrow(() => fn([0.5, 0.51], { sumTolerance: 0.02 }));
    for (const sumTolerance of [NaN, Infinity, -Infinity, -1]) {
      assert.throws(() => fn(p, { sumTolerance }), RangeError);
    }
    for (const sumTolerance of ['0.1', null, {}, true]) {
      assert.throws(() => fn(p, { sumTolerance }), TypeError);
    }
    for (const options of [null, [], 1, 'strict']) assert.throws(() => fn(p, options), TypeError);
  }
  assert.deepEqual(lacScores(p), [1 - p[0], 1 - p[1]]);
  assert.deepEqual(apsScores(p), [p[0] + p[1], p[1]]);
  assert.ok(apsScores(p)[0] > 1); // No clipping.
  assert.deepEqual(apsScores(p, { sumTolerance: 1e-4, randomized: true, rng: () => 0.5 }),
    [p[1] + 0.5 * p[0], 0.5 * p[1]]);
});

// Mulberry32, deterministic 32-bit seeds. Separate data and APS streams.
function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let z = Math.imul(state ^ (state >>> 15), state | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

test('Float32 softmax and six-decimal rounded probabilities are accepted', () => {
  const rng = seeded(0x82F10A01);
  for (const K of [3, 10, 100, 1000]) {
    for (let trial = 0; trial < 32; trial++) {
      const logits = Array.from({ length: K }, () => 16 * rng() - 8);
      const max = Math.max(...logits);
      const exp = Float32Array.from(logits, x => Math.exp(x - max));
      let sum = 0;
      for (const x of exp) sum = Math.fround(sum + x);
      const p = Float32Array.from(exp, x => x / sum);
      const snapshot = Array.from(p);
      assert.deepEqual(lacScores(p), snapshot.map(x => 1 - x));
      assert.equal(apsScores(p).length, K);
      const rounded = snapshot.map(x => Number(x.toFixed(6)));
      assert.equal(lacScores(rounded).length, K);
      assert.equal(apsScores(rounded).length, K);
      assert.deepEqual(Array.from(p), snapshot);
    }
  }
  const p = new Float32Array([0.1, 0.2, 0.7]);
  assert.deepEqual(lacScores(p), Array.from(p, x => 1 - x));
  assert.equal(apsScores(p).length, 3);
});

test('default sumTolerance is capped at 1e-3 so long vectors cannot bypass the check', () => {
  const zeros = new Float64Array(1000000);
  for (const fn of [lacScores, apsScores]) {
    assert.throws(() => fn(zeros), RangeError);
    const long = new Float64Array(2000).fill(1 / 2000);
    long[0] += 1.5e-3; // inside K*1e-6 = 2e-3, outside the 1e-3 cap
    assert.throws(() => fn(long), RangeError);
    assert.equal(fn(long, { sumTolerance: 2e-3 }).length, 2000);
    long[0] -= 1e-3; // 5e-4 off: inside the cap
    assert.equal(fn(long).length, 2000);
  }
});

test('typed array validation cannot be bypassed with shadowed tags or lengths', () => {
  const bigint = new BigInt64Array(0);
  Object.defineProperty(bigint, Symbol.toStringTag, { value: 'Float64Array' });
  assert.throws(() => createClassConditionalCalibrator(bigint, [], 2), TypeError);
  assert.throws(() => createClassConditionalCalibrator(new BigUint64Array(0), [], 2), TypeError);
  const shared = new Float64Array(new SharedArrayBuffer(16));
  Object.defineProperty(shared, 'buffer', { value: new ArrayBuffer(16) });
  assert.throws(() => lacScores(shared), TypeError);
  const hidden = new Float64Array([0.5, 0.5]);
  Object.defineProperty(hidden, 'length', { value: 0 });
  assert.throws(() => createClassConditionalCalibrator(hidden, [], 2), TypeError);
  const detached = new Float64Array([0.5, 0.5]);
  structuredClone(detached.buffer, { transfer: [detached.buffer] });
  assert.throws(() => createClassConditionalCalibrator(detached, [], 2), TypeError);
});

test('APS rejects invalid RNG configuration and validates before drawing', () => {
  const p = [0.5, 0.5];
  for (const options of [null, [], 1, { randomized: 'true' }, { randomized: true },
    { randomized: true, rng: 1 }, { rng: () => 0.5 }, { randomized: false, rng: () => 0.5 }]) {
    assert.throws(() => apsScores(p, options), TypeError);
  }
  for (const x of [NaN, Infinity, -Infinity, -0.1, 1, 1.1]) {
    assert.throws(() => apsScores(p, { randomized: true, rng: () => x }), RangeError);
  }
  assert.throws(() => apsScores(p, { randomized: true, rng: () => '0.5' }), TypeError);
  let draws = 0;
  const options = { randomized: true, rng: () => { draws++; return 0.5; } };
  assert.throws(() => apsScores([0.1, 0.1], options), RangeError);
  assert.throws(() => apsScores(p, { ...options, sumTolerance: -1 }), RangeError);
  assert.equal(draws, 0);
});

test('prediction sets: inclusive, empty, full, non-prefix and binary equivalence', () => {
  const scores = Object.freeze([0.5, 0.75, 1]);
  assert.deepEqual(multiclassSet(scores, 0), []);
  assert.deepEqual(multiclassSet(scores, 0.75), [0, 1]);
  assert.deepEqual(multiclassSet(scores, Infinity), [0, 1, 2]);
  assert.deepEqual(multiclassSet(scores, new Float64Array([0, Infinity, 1])), [1, 2]);
  assert.deepEqual(multiclassSet(lacScores([1, 0]), Infinity), [0, 1]);
  for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    for (const q of [0, 0.25, 0.5, 1, Infinity]) {
      const { include0, include1 } = conformalSet(p, q);
      assert.deepEqual(multiclassSet(lacScores([1 - p, p]), q), [0, 1].filter(c => c === 0 ? include0 : include1));
    }
  }
  for (const q of [NaN, -1, -Infinity, [0], [0, 0, 0, 0], [0, 0, NaN], [0, 0, -1]]) {
    assert.throws(() => multiclassSet(scores, q), RangeError);
  }
  for (const q of [null, '1', {}, [0, 0, '1'], Object.assign(new Array(3), { 0: 0, 2: 1 })]) {
    assert.throws(() => multiclassSet(scores, q), TypeError);
  }
  for (const s of [[], [NaN], [Infinity], [-1]]) assert.throws(() => multiclassSet(s, Infinity), RangeError);
  assert.throws(() => multiclassSet(Object.assign(new Array(3), { 0: 0, 2: 1 }), Infinity), TypeError);
});

test('class-conditional calibration matches isolated core calibrators and snapshots', () => {
  const scores = new Float64Array([0.6, 0.2, 0.4, 0.4]);
  const labels = new Uint8Array([0, 1, 0, 0]);
  const groups = [[0.6, 0.4, 0.4], [0.2], []];
  const c = createClassConditionalCalibrator(scores, labels, 3);
  assert.equal(c.classCount, 3);
  assert.equal(c.sampleSize, 4);
  assert.ok(Object.isFrozen(c));
  scores.fill(99); labels.fill(2);
  for (const a of [0, 0.1, 0.25, 0.5, 0.9]) {
    assert.deepEqual(c.thresholds(a), groups.map(g => calibrate(g, a)));
    for (let i = 0; i < groups.length; i++) {
      assert.equal(c.threshold(i, a), calibrate(groups[i], a));
      assert.deepEqual(c.summary(i, a), createCalibrator(groups[i]).summary(a));
    }
  }
  assert.equal(c.summary(0, 0).status, 'full-coverage-request');
  assert.equal(c.summary(1, 0.1).status, 'insufficient-data');
  assert.equal(c.summary(2, 0).status, 'empty-calibration');
  c.thresholds(0.5).fill(99);
  c.summary(0, 0.5).qHat = 99;
  assert.deepEqual(c.thresholds(0.5), [0.4, 0.2, Infinity]);
  assert.deepEqual(multiclassSet([0.5, 0.25, 1], c.thresholds(0.5)), [2]);
  const permuted = createClassConditionalCalibrator([0.4, 0.4, 0.2, 0.6], [0, 0, 1, 0], 3);
  assert.deepEqual(permuted.thresholds(0.5), c.thresholds(0.5));
  assert.deepEqual(createClassConditionalCalibrator([], [], 2).thresholds(0.5), [Infinity, Infinity]);
});

test('class-conditional inputs and queries reject invalid types and domains', () => {
  for (const n of [0, 1, 2.5, 65537, NaN, Infinity]) {
    assert.throws(() => createClassConditionalCalibrator([], [], n), RangeError);
  }
  assert.throws(() => createClassConditionalCalibrator([], [], '2'), TypeError);
  assert.throws(() => createClassConditionalCalibrator([0], [], 2), RangeError);
  for (const x of [-1, 0.5, 2, NaN, Infinity]) assert.throws(() => createClassConditionalCalibrator([0], [x], 2), RangeError);
  for (const x of ['0', null, undefined]) assert.throws(() => createClassConditionalCalibrator([0], [x], 2), TypeError);
  for (const x of [-1, NaN, Infinity]) assert.throws(() => createClassConditionalCalibrator([x], [0], 2), RangeError);
  assert.throws(() => createClassConditionalCalibrator([0], new BigInt64Array(1), 2), TypeError);
  assert.throws(() => createClassConditionalCalibrator(new Array(1), [0], 2), TypeError);
  const c = createClassConditionalCalibrator([], [], 2);
  for (const x of [-1, 2, 0.5, NaN, Infinity]) {
    assert.throws(() => c.threshold(x, 0.1), RangeError);
    assert.throws(() => c.summary(x, 0.1), RangeError);
  }
  assert.throws(() => c.threshold('0', 0.1), TypeError);
  for (const a of [-1, 1, NaN, Infinity]) {
    assert.throws(() => c.threshold(0, a), RangeError);
    assert.throws(() => c.summary(0, a), RangeError);
    assert.throws(() => c.thresholds(a), RangeError);
  }
  assert.throws(() => c.thresholds('0.1'), TypeError);
});

test('legacy binary64 rank boundaries are intentionally unchanged', () => {
  for (const [n, alpha, rank] of [
    [2, 0.3333333333333333, 2],
    [9, 0.29999999999999993, 8], [9, 0.3, 7], [9, 0.30000000000000004, 7],
    [99, 0.4099999999999999, 60], [99, 0.41, 60], [99, 0.41000000000000003, 59],
  ]) {
    const s = Array.from({ length: n }, (_, i) => i);
    const c = createClassConditionalCalibrator(s, new Uint8Array(n), 2);
    assert.equal(createCalibrator(s).summary(alpha).rank, rank);
    assert.equal(c.summary(0, alpha).rank, rank);
    assert.equal(c.threshold(0, alpha), s[rank - 1]);
  }
});

// Joint law with a fixed imperfect predictor; class 2 has low true-class scores
// in probability space. All three true-class probabilities are continuous in
// the ideal model. Randomized APS also uses independent continuous uniforms.
function conditionalRow(y, rng) {
  const p = [0, 0, 0];
  p[y] = [0.65, 0.35, 0.02][y] + [0.25, 0.25, 0.23][y] * rng();
  p[(y + 1) % 3] = (1 - p[y]) * rng();
  p[(y + 2) % 3] = 1 - p[y] - p[(y + 1) % 3];
  return p;
}
function example(rng) {
  const u = rng();
  const y = u < 0.7 ? 0 : u < 0.9 ? 1 : 2;
  return { y, p: conditionalRow(y, rng) };
}
const TRIALS = 10000;
const ALPHA = 0.1;
// 6 marginal checks (3 methods x 2 sizes) + 6 conditional checks (2 x 3).
const FAMILY = 12;
const rank90 = n => Math.ceil(9 * (n + 1) / 10);

// Exact discrete binomial tails, not a normal/Hoeffding approximation.
// For misses M~Binomial(T,a/(a+b)), the integer numerator of P(M=i)
// is C(T,i)*a^i*b^(T-i). The recurrence below uses exact BigInt arithmetic.
// Reject on inclusive tail <= 1/(1000*FAMILY) for a one-sided check, or
// <= 1/(2000*FAMILY) in either tail for a two-sided check. Bonferroni gives
// family-wise false rejection <=0.001 under the ideal independent-trial
// model. Deterministic APS can have atoms, so only excess misses reject.
// Fixed PRNG and binary64 simulations are diagnostics, not theorem proofs.
function binomialLimits(n, k, twoSided) {
  const a = BigInt(n + 1 - k); const b = BigInt(k);
  if (a === 0n) return [0, 0];
  const T = BigInt(TRIALS);
  const total = (a + b) ** T;
  const divisor = BigInt(1000 * FAMILY * (twoSided ? 2 : 1));
  let weight = b ** T;
  let cumulative = 0n;
  let low = twoSided ? -1 : 0;
  let high = TRIALS;
  for (let i = 0; i <= TRIALS; i++) {
    if ((total - cumulative) * divisor <= total) { high = i - 1; break; }
    cumulative += weight;
    if (low === -1 && cumulative * divisor > total) low = i;
    if (i < TRIALS) {
      const j = BigInt(i);
      weight = weight * (T - j) * a / ((j + 1n) * b);
    }
  }
  return [low, high];
}

// All these scenarios have k/(n+1)=0.9; cache by the chosen size and sidedness.
const limitsCache = new Map();
function checkCoverage(t, name, misses, n, twoSided) {
  const k = rank90(n);
  const key = `${n}:${twoSided}`;
  if (!limitsCache.has(key)) limitsCache.set(key, binomialLimits(n, k, twoSided));
  const [low, high] = limitsCache.get(key);
  t.diagnostic(`${name}: coverage=${1 - misses / TRIALS}, misses=${misses}, target=${k / (n + 1)}, accepted=[${low},${high}]`);
  assert.ok(misses >= low && misses <= high, `${name}: ${misses} misses outside [${low},${high}]`);
  return [low, high];
}

for (const n of [19, 99]) {
  test(`seeded marginal coverage, n=${n}, fresh calibration each trial`, { timeout: 15000 }, t => {
    const data = seeded(n === 19 ? 0x12345678 : 0x22224567);
    const rng = seeded(n === 19 ? 0x87654321 : 0x76542222);
    const options = { randomized: true, rng };
    const misses = [0, 0, 0];
    let badLowRank = 0; let badHighRank = 0;
    for (let trial = 0; trial < TRIALS; trial++) {
      const l = []; const a = []; const d = [];
      for (let i = 0; i < n; i++) {
        const { y, p } = example(data);
        l.push(lacScores(p)[y]);
        a.push(apsScores(p, options)[y]);
        d.push(apsScores(p)[y]);
      }
      const { y, p } = example(data);
      const s = [lacScores(p), apsScores(p, options), apsScores(p)];
      const calibration = [l, a, d];
      for (let j = 0; j < s.length; j++) {
        if (!multiclassSet(s[j], calibrate(calibration[j], ALPHA)).includes(y)) misses[j]++;
      }
      if (n === 19) {
        const sorted = l.slice().sort((x, z) => x - z);
        if (!multiclassSet(s[0], sorted[16]).includes(y)) badLowRank++; // rank 17
        if (!multiclassSet(s[0], sorted[18]).includes(y)) badHighRank++; // rank 19
      }
    }
    const [low, high] = checkCoverage(t, 'LAC', misses[0], n, true);
    checkCoverage(t, 'randomized APS', misses[1], n, true);
    checkCoverage(t, 'deterministic APS', misses[2], n, false);
    if (n === 19) {
      assert.ok(badLowRank > high, 'undercoverage control escaped');
      assert.ok(badHighRank < low, 'overcoverage control escaped');
      t.diagnostic(`rank 17 control: coverage=${1 - badLowRank / TRIALS}`);
      t.diagnostic(`rank 19 control: coverage=${1 - badHighRank / TRIALS}`);
    }
  });
}

test('seeded class-conditional LAC and randomized APS, fresh trials per class', { timeout: 15000 }, t => {
  const rng = seeded(0x5EEDC0DE);
  const options = { randomized: true, rng: seeded(0x0BADA551) };
  const counts = [39, 19, 9];
  const lacMisses = [0, 0, 0]; const apsMisses = [0, 0, 0];
  let pooledMisses = 0;
  for (let trial = 0; trial < TRIALS; trial++) {
    const l = []; const a = []; const labels = [];
    for (let c = 0; c < counts.length; c++) {
      for (let i = 0; i < counts[c]; i++) {
        const p = conditionalRow(c, rng);
        l.push(lacScores(p)[c]);
        a.push(apsScores(p, options)[c]);
        labels.push(c);
      }
    }
    const qL = createClassConditionalCalibrator(l, labels, 3).thresholds(ALPHA);
    const qA = createClassConditionalCalibrator(a, labels, 3).thresholds(ALPHA);
    const pooled = calibrate(l, ALPHA);
    for (let c = 0; c < counts.length; c++) {
      const p = conditionalRow(c, rng);
      const ls = lacScores(p); const as = apsScores(p, options);
      if (!multiclassSet(ls, qL).includes(c)) lacMisses[c]++;
      if (!multiclassSet(as, qA).includes(c)) apsMisses[c]++;
      if (c === 2 && !multiclassSet(ls, pooled).includes(c)) pooledMisses++;
    }
  }
  let rareHigh = 0;
  for (let c = 0; c < counts.length; c++) {
    const [, high] = checkCoverage(t, `class ${c} LAC`, lacMisses[c], counts[c], true);
    checkCoverage(t, `class ${c} randomized APS`, apsMisses[c], counts[c], true);
    if (c === 2) rareHigh = high;
  }
  assert.ok(pooledMisses > rareHigh, 'pooled rare-class negative control escaped');
  t.diagnostic(`pooled class 2 control: coverage=${1 - pooledMisses / TRIALS}`);
});
