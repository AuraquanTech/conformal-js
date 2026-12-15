// conformal-js. MIT License; see LICENSE.
// JSON-safe persistence only. No statistical inference or calibration is done.

/** @typedef {import('./conformal.js').CalibrationSummary} CalibrationSummary */
/** @typedef {{schemaVersion:1,type:'threshold',kind:'finite',value:number}|{schemaVersion:1,type:'threshold',kind:'unbounded'}} TaggedThreshold */
/** @typedef {{schemaVersion:1,type:'interval',kind:'finite',lower:number,upper:number}|{schemaVersion:1,type:'interval',kind:'unbounded'}} TaggedInterval */
/** @typedef {{schemaVersion:1,type:'calibration-summary',sampleSize:number,alpha:number,rank:number,qHat:TaggedThreshold,status:CalibrationSummary['status']}} TaggedCalibrationSummary */
/** @typedef {{schemaVersion:1,type:'threshold-vector',values:TaggedThreshold[]}} TaggedThresholdVector */

/** @param {unknown} x @param {string} name @returns {number} */
function numberValue(x, name) {
  if (typeof x !== 'number') throw new TypeError(`${name} must be a number`);
  if (Number.isNaN(x)) throw new RangeError(`${name} must not be NaN`);
  return x === 0 ? 0 : x; // Canonicalize signed zero for JSON.
}
/** @param {unknown} x @param {string} name @returns {number} */
function finite(x, name) {
  const value = numberValue(x, name);
  if (!Number.isFinite(value)) throw new RangeError(`${name} must be finite`);
  return value;
}
/** @param {unknown} x @returns {number} */
function thresholdValue(x) {
  const value = numberValue(x, 'qHat');
  if (value < 0) throw new RangeError('qHat must be nonnegative (Infinity is allowed)');
  return value;
}
/** @param {unknown} x @param {string} name @returns {Record<string,unknown>} */
function record(x, name) {
  if (!x || typeof x !== 'object' || Array.isArray(x)) throw new TypeError(`${name} must be an object record`);
  const proto = Object.getPrototypeOf(x);
  // Plain records (any realm) and null-prototype records; class instances are rejected.
  if (proto !== null && Object.getPrototypeOf(proto) !== null) throw new TypeError(`${name} must be a plain object record`);
  /** @type {Record<string,unknown>} */
  const copy = Object.create(null);
  for (const key of Reflect.ownKeys(x)) {
    if (typeof key !== 'string') throw new RangeError(`${name} contains an unexpected symbol key`);
    const d = Object.getOwnPropertyDescriptor(x, key);
    if (!d || !('value' in d) || !d.enumerable) throw new TypeError(`${name} must contain enumerable data fields`);
    copy[key] = d.value;
  }
  return copy;
}
/** @param {unknown} x @param {string} name @returns {unknown[]} */
function denseArray(x, name) {
  if (!Array.isArray(x)) throw new TypeError(`${name} must be an array`);
  const length = x.length;
  const keys = Reflect.ownKeys(x);
  if (keys.length > length + 1) throw new RangeError(`${name} contains unexpected fields`);
  const copy = new Array(length);
  for (let i = 0; i < length; i++) {
    const d = Object.getOwnPropertyDescriptor(x, String(i));
    if (!d || !('value' in d) || !d.enumerable) throw new TypeError(`${name}[${i}] must be an own data entry`);
    copy[i] = d.value;
  }
  return copy;
}
/** @param {Record<string,unknown>} x @param {readonly string[]} expected */
function exactKeys(x, expected) {
  for (const key of Object.keys(x)) {
    if (!expected.includes(key)) throw new RangeError(`unexpected field: ${key}`);
  }
  for (const key of expected) {
    if (!Object.prototype.hasOwnProperty.call(x, key)) throw new TypeError(`missing field: ${key}`);
  }
}
/** @param {Record<string,unknown>} x @param {string} type */
function header(x, type) {
  if (typeof x.schemaVersion !== 'number') throw new TypeError('schemaVersion must be a number');
  if (x.schemaVersion !== 1) throw new RangeError('unsupported schemaVersion');
  if (typeof x.type !== 'string') throw new TypeError('type must be a string');
  if (x.type !== type) throw new RangeError(`expected type: ${type}`);
}
/** @param {Record<string,unknown>} x @returns {'finite'|'unbounded'} */
function kind(x) {
  if (typeof x.kind !== 'string') throw new TypeError('kind must be a string');
  if (x.kind !== 'finite' && x.kind !== 'unbounded') throw new RangeError('unknown kind');
  return x.kind;
}

/** JSON-safe tag for a nonnegative threshold, including positive Infinity.
 * @param {number} qHat @returns {TaggedThreshold}
 */
export function serializeThreshold(qHat) {
  const value = thresholdValue(qHat);
  return value === Infinity ? { schemaVersion: 1, type: 'threshold', kind: 'unbounded' }
    : { schemaVersion: 1, type: 'threshold', kind: 'finite', value };
}
/** @param {unknown} value @returns {number} */
export function deserializeThreshold(value) {
  const x = record(value, 'threshold');
  header(x, 'threshold');
  if (kind(x) === 'unbounded') {
    exactKeys(x, ['schemaVersion', 'type', 'kind']);
    return Infinity;
  }
  exactKeys(x, ['schemaVersion', 'type', 'kind', 'value']);
  return thresholdValue(finite(x.value, 'value'));
}

/** JSON-safe tag for a finite closed interval or [-Infinity,Infinity].
 * @param {readonly [number,number]} interval @returns {TaggedInterval}
 */
export function serializeInterval(interval) {
  if (!Array.isArray(interval)) throw new TypeError('interval must be an array');
  if (interval.length !== 2) throw new RangeError('interval must contain two endpoints');
  const endpoints = denseArray(interval, 'interval');
  const lower = numberValue(endpoints[0], 'lower');
  const upper = numberValue(endpoints[1], 'upper');
  if (lower === -Infinity && upper === Infinity) return { schemaVersion: 1, type: 'interval', kind: 'unbounded' };
  if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) {
    throw new RangeError('interval must be finite and ordered, or fully unbounded');
  }
  return { schemaVersion: 1, type: 'interval', kind: 'finite', lower, upper };
}
/** @param {unknown} value @returns {[number,number]} */
export function deserializeInterval(value) {
  const x = record(value, 'interval');
  header(x, 'interval');
  if (kind(x) === 'unbounded') {
    exactKeys(x, ['schemaVersion', 'type', 'kind']);
    return [-Infinity, Infinity];
  }
  exactKeys(x, ['schemaVersion', 'type', 'kind', 'lower', 'upper']);
  const lower = finite(x.lower, 'lower');
  const upper = finite(x.upper, 'upper');
  if (lower > upper) throw new RangeError('lower must not exceed upper');
  return [lower, upper];
}

/** @param {Record<string,unknown>} x @param {number} qHat @returns {CalibrationSummary} */
function summaryFields(x, qHat) {
  const sampleSize = finite(x.sampleSize, 'sampleSize');
  const alpha = finite(x.alpha, 'alpha');
  const rank = finite(x.rank, 'rank');
  if (!Number.isSafeInteger(sampleSize) || sampleSize < 0) throw new RangeError('invalid sampleSize');
  if (alpha < 0 || alpha >= 1) throw new RangeError('alpha must be in [0,1)');
  if (!Number.isInteger(rank) || rank < 1 || rank > sampleSize + 1) throw new RangeError('invalid rank');
  // Do not recompute rank from alpha: wire v1 is independent of rank policy.
  const status = sampleSize === 0 ? 'empty-calibration' : alpha === 0
    ? 'full-coverage-request' : rank > sampleSize ? 'insufficient-data' : 'finite';
  if (typeof x.status !== 'string') throw new TypeError('status must be a string');
  if (x.status !== status || (status === 'finite') !== Number.isFinite(qHat)) {
    throw new RangeError('inconsistent calibration summary');
  }
  return { sampleSize, alpha, rank, qHat, status };
}
/** @param {CalibrationSummary} summary @returns {TaggedCalibrationSummary} */
export function serializeCalibrationSummary(summary) {
  const x = record(summary, 'summary');
  exactKeys(x, ['sampleSize', 'alpha', 'rank', 'qHat', 'status']);
  const s = summaryFields(x, thresholdValue(x.qHat));
  return {
    schemaVersion: 1, type: 'calibration-summary', sampleSize: s.sampleSize,
    alpha: s.alpha, rank: s.rank, qHat: serializeThreshold(s.qHat), status: s.status,
  };
}
/** @param {unknown} value @returns {CalibrationSummary} */
export function deserializeCalibrationSummary(value) {
  const x = record(value, 'summary');
  header(x, 'calibration-summary');
  exactKeys(x, ['schemaVersion', 'type', 'sampleSize', 'alpha', 'rank', 'qHat', 'status']);
  return summaryFields(x, deserializeThreshold(x.qHat));
}

/** JSON-safe nonempty plain threshold array, preserving order and Infinity.
 * @param {readonly number[]} thresholds @returns {TaggedThresholdVector}
 */
export function serializeThresholds(thresholds) {
  const entries = denseArray(thresholds, 'thresholds');
  if (!entries.length) throw new RangeError('thresholds must not be empty');
  return {
    schemaVersion: 1, type: 'threshold-vector',
    values: entries.map(q => serializeThreshold(thresholdValue(q))),
  };
}
/** Strictly decode a vector of individually tagged thresholds.
 * @param {unknown} value @returns {number[]}
 */
export function deserializeThresholds(value) {
  const x = record(value, 'threshold-vector');
  header(x, 'threshold-vector');
  exactKeys(x, ['schemaVersion', 'type', 'values']);
  const entries = denseArray(x.values, 'values');
  if (!entries.length) throw new RangeError('values must not be empty');
  return entries.map(deserializeThreshold);
}
