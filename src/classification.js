// conformal-js. MIT License; see LICENSE.
import { createCalibrator } from './conformal.js';

/** @typedef {import('./conformal.js').NumericArray} NumericArray */
/** @typedef {import('./conformal.js').CalibrationSummary} CalibrationSummary */
/** @typedef {() => number} RandomSource */
/** @typedef {{sumTolerance?:number}} ProbabilityOptions */
/** @typedef {ProbabilityOptions & ({randomized?:false,rng?:never}|{randomized:true,rng:RandomSource})} APSOptions */
/** @typedef {{readonly classCount:number,readonly sampleSize:number,threshold:(label:number,alpha:number)=>number,summary:(label:number,alpha:number)=>CalibrationSummary,thresholds:(alpha:number)=>number[]}} ClassConditionalCalibrator */

const MAX_CLASSES = 65536;
// Default unit-sum tolerance: 1e-6 per entry, capped so that a long vector
// cannot make the check vacuous (K=1e6 would otherwise accept an all-zero vector).
const SUM_TOLERANCE_PER_ENTRY = 1e-6;
const SUM_TOLERANCE_CAP = 1e-3;

/** @param {unknown} x @param {string} name @returns {asserts x is number} */
function finite(x, name) {
  if (typeof x !== 'number') throw new TypeError(`${name} must be a number`);
  if (!Number.isFinite(x)) throw new RangeError(`${name} must be finite`);
}
/** @param {unknown} xs @param {string} name @returns {asserts xs is NumericArray} */
function arrayType(xs, name) {
  if (Array.isArray(xs)) return;
  if (!ArrayBuffer.isView(xs)) throw new TypeError(`${name} must be a numeric array`);
  const proto = Object.getPrototypeOf(Uint8Array.prototype);
  const tag = Object.getOwnPropertyDescriptor(proto, Symbol.toStringTag)?.get?.call(xs);
  if (typeof tag !== 'string' || tag === 'BigInt64Array' || tag === 'BigUint64Array') {
    throw new TypeError(`${name} must contain numbers`);
  }
  const buffer = Object.getOwnPropertyDescriptor(proto, 'buffer')?.get?.call(xs);
  try {
    Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength')?.get?.call(buffer);
    Uint8Array.prototype.values.call(xs); // Reject detached/out-of-bounds views.
  } catch {
    throw new TypeError(`${name} must use an attached, nonshared buffer`);
  }
  const length = Object.getOwnPropertyDescriptor(proto, 'length')?.get?.call(xs);
  if (!('length' in xs) || xs.length !== length) throw new TypeError(`${name} has an invalid length`);
}
/** @param {NumericArray} xs @param {number} i @param {string} name @returns {number} */
function element(xs, i, name) {
  if (!Object.prototype.hasOwnProperty.call(xs, i)) throw new TypeError(`${name}[${i}] is missing`);
  const x = xs[i];
  if (typeof x !== 'number') throw new TypeError(`${name}[${i}] must be a number`);
  return x;
}
/** @param {unknown} options */
function checkOptions(options) {
  if (!options || typeof options !== 'object' || Object.prototype.toString.call(options) !== '[object Object]') {
    throw new TypeError('options must be an object');
  }
}
/** @param {NumericArray} probabilities @param {ProbabilityOptions} options @returns {number[]} */
function probabilityCopy(probabilities, options) {
  arrayType(probabilities, 'probabilities');
  checkOptions(options);
  const K = probabilities.length;
  if (K < 2) throw new RangeError('at least two probabilities are required');
  const tolerance = options.sumTolerance === undefined
    ? Math.min(K * SUM_TOLERANCE_PER_ENTRY, SUM_TOLERANCE_CAP) : options.sumTolerance;
  finite(tolerance, 'sumTolerance');
  if (tolerance < 0) throw new RangeError('sumTolerance must be nonnegative');
  const p = new Array(K);
  let sum = 0; let correction = 0;
  for (let i = 0; i < K; i++) {
    const x = element(probabilities, i, 'probabilities');
    finite(x, `probabilities[${i}]`);
    if (x < 0 || x > 1) throw new RangeError(`probabilities[${i}] must be in [0,1]`);
    p[i] = x;
    // Compensated sum for validation only; no normalization or clipping.
    const y = x - correction;
    const next = sum + y;
    correction = (next - sum) - y;
    sum = next;
  }
  if (Math.abs(sum - 1) > tolerance) throw new RangeError('probability sum exceeds sumTolerance');
  return p;
}
/** @param {number} x @param {string} name */
function checkThreshold(x, name) {
  if (typeof x !== 'number') throw new TypeError(`${name} must be a number`);
  if (Number.isNaN(x) || x < 0) throw new RangeError(`${name} must be nonnegative (Infinity is allowed)`);
}
/** @param {number} x @param {number} classCount @param {string} name */
function checkLabel(x, classCount, name) {
  finite(x, name);
  if (!Number.isSafeInteger(x) || x < 0 || x >= classCount) throw new RangeError(`${name} must be an integer class index`);
}

/**
 * LAC scores s(x,c)=1-p[c], in original class-index order.
 * Sadinle, Lei & Wasserman (2019), Section 4.3, Theorem 16.
 * Calibrate true-label scores with k=ceil((n+1)*(1-alpha)), or Infinity
 * if k>n. Under exchangeability and a fixed scoring rule, the exact-rank
 * marginal coverage floor is k/(n+1); legacy binary64 rank policy applies.
 * Sum tolerance defaults to min(K*1e-6, 1e-3); values are not normalized or clipped.
 * @param {NumericArray} probabilities @param {ProbabilityOptions} [options]
 * @returns {number[]}
 */
export function lacScores(probabilities, options = {}) {
  return probabilityCopy(probabilities, options).map(p => 1 - p);
}

/**
 * APS: preceding probability mass + u*p[c], with u=1 by default.
 * Romano, Sesia & Candes (2020), Sections 2.1-2.2, Theorem 1
 * (randomized construction); deterministic scores use the split rank argument.
 * Same rank and assumptions as LAC; randomization also needs independent
 * uniform draws across observations, shared across labels of one observation.
 * Ties ordered by ascending class index. Same mode in calibration/prediction.
 * Sum tolerance defaults to min(K*1e-6, 1e-3). No normalization or clipping: accepted
 * near-unit-sum inputs can produce scores above 1.
 * @param {NumericArray} probabilities @param {APSOptions} [options]
 * @returns {number[]}
 */
export function apsScores(probabilities, options = {}) {
  const p = probabilityCopy(probabilities, options);
  const { randomized, rng } = options;
  if (randomized !== undefined && typeof randomized !== 'boolean') throw new TypeError('randomized must be a boolean');
  if (randomized === true && typeof rng !== 'function') throw new TypeError('rng must be a function');
  if (randomized !== true && rng !== undefined) throw new TypeError('rng requires randomized:true');
  const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
  let u = 1;
  if (randomized === true) {
    u = rng();
    finite(u, 'rng result');
    if (u < 0 || u >= 1) throw new RangeError('rng result must be in [0,1)');
  }
  const scores = new Array(p.length);
  let preceding = 0;
  for (const c of order) {
    scores[c] = preceding + u * p[c];
    preceding += p[c];
  }
  return scores;
}

/**
 * Include each finite nonnegative score <= its scalar or per-class threshold.
 * Infinity includes every candidate; empty sets are valid. Ascending indices.
 * @param {NumericArray} scores @param {number|NumericArray} qHat @returns {number[]}
 */
export function multiclassSet(scores, qHat) {
  arrayType(scores, 'scores');
  if (!scores.length) throw new RangeError('scores must not be empty');
  if (typeof qHat === 'number') checkThreshold(qHat, 'qHat');
  else {
    arrayType(qHat, 'qHat');
    if (qHat.length !== scores.length) throw new RangeError('score and threshold lengths must match');
  }
  /** @type {number[]} */
  const included = [];
  for (let i = 0; i < scores.length; i++) {
    const s = element(scores, i, 'scores');
    finite(s, `scores[${i}]`);
    if (s < 0) throw new RangeError(`scores[${i}] must be nonnegative`);
    const q = typeof qHat === 'number' ? qHat : element(qHat, i, 'qHat');
    checkThreshold(q, `qHat[${i}]`);
    if (s <= q) included.push(i);
  }
  return included;
}

/**
 * Label-conditional split calibration (Vovk, 2012, Section 4, Proposition 3).
 * For class c, rank k_c=ceil((n_c+1)*(1-alpha)), or Infinity if k_c>n_c.
 * Under within-class exchangeability and a fixed scoring rule, the coverage
 * floor conditional on the true label is k_c/(n_c+1), using the legacy rank.
 * Absent classes use Infinity, never a pooled fallback. Copies all scores.
 * @param {NumericArray} calibScores @param {NumericArray} labels
 * @param {number} classCount @returns {Readonly<ClassConditionalCalibrator>}
 */
export function createClassConditionalCalibrator(calibScores, labels, classCount) {
  arrayType(calibScores, 'calibScores');
  arrayType(labels, 'labels');
  finite(classCount, 'classCount');
  if (!Number.isSafeInteger(classCount) || classCount < 2 || classCount > MAX_CLASSES) {
    throw new RangeError('classCount must be an integer in [2,65536]');
  }
  if (calibScores.length !== labels.length) throw new RangeError('score and label lengths must match');
  /** @type {number[][]} */
  const groups = Array.from({ length: classCount }, () => []);
  for (let i = 0; i < calibScores.length; i++) {
    const s = element(calibScores, i, 'calibScores');
    const c = element(labels, i, 'labels');
    finite(s, `calibScores[${i}]`);
    if (s < 0) throw new RangeError(`calibScores[${i}] must be nonnegative`);
    checkLabel(c, classCount, `labels[${i}]`);
    groups[c].push(s);
  }
  const empty = createCalibrator([]);
  const byClass = groups.map(g => g.length ? createCalibrator(g) : empty);
  return Object.freeze({
    classCount,
    sampleSize: calibScores.length,
    threshold(label, alpha) {
      checkLabel(label, classCount, 'label');
      return byClass[label].threshold(alpha);
    },
    summary(label, alpha) {
      checkLabel(label, classCount, 'label');
      return byClass[label].summary(alpha);
    },
    thresholds(alpha) {
      return byClass.map(c => c.threshold(alpha));
    },
  });
}
