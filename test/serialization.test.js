import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { calibrate, createCalibrator, conformalInterval } from '../src/conformal.js';
import { createClassConditionalCalibrator } from '../src/classification.js';
import {
  serializeThreshold, deserializeThreshold, serializeInterval, deserializeInterval,
  serializeCalibrationSummary, deserializeCalibrationSummary, serializeThresholds, deserializeThresholds,
} from '../src/serialization.js';

const json = x => JSON.parse(JSON.stringify(x));

test('threshold round trips preserve finite values and positive Infinity', () => {
  const qs = [0, Number.MIN_VALUE, 0.75, Number.MAX_VALUE, Infinity, calibrate([], 0.1)];
  for (const q of qs) assert.equal(deserializeThreshold(json(serializeThreshold(q))), q);
  assert.equal(serializeThreshold(-0).value, 0); // Strict assertion before JSON.
  assert.equal(deserializeThreshold(json(serializeThreshold(-0))), 0);
  assert.deepEqual(serializeThreshold(Infinity), { schemaVersion: 1, type: 'threshold', kind: 'unbounded' });
  assert.deepEqual(serializeThreshold(0.75), { schemaVersion: 1, type: 'threshold', kind: 'finite', value: 0.75 });
  assert.equal(JSON.stringify({ qHat: Infinity }), '{"qHat":null}');
});

test('threshold serialization rejects wrong types and domains', () => {
  for (const q of [null, undefined, '1', {}, [], 1n]) assert.throws(() => serializeThreshold(q), TypeError);
  for (const q of [NaN, -1, -Infinity]) assert.throws(() => serializeThreshold(q), RangeError);
  const good = serializeThreshold(1);
  for (const value of [null, [], 1, '1', new Date(), { ...good, value: null },
    { ...good, value: '1' }, { ...good, schemaVersion: '1' }, { ...good, kind: 1 },
    { schemaVersion: 1, type: 'threshold', kind: 'finite' }]) {
    assert.throws(() => deserializeThreshold(value), TypeError);
  }
  for (const value of [{ ...good, value: Infinity }, { ...good, value: NaN },
  { ...good, value: -1 }, { ...good, schemaVersion: 2 }, { ...good, kind: 'other' },
  { ...good, type: 'interval' }, { ...good, extra: true }, { ...serializeThreshold(Infinity), value: 1 }]) {
    assert.throws(() => deserializeThreshold(value), RangeError);
  }
  assert.throws(() => deserializeThreshold(Object.create(good)), TypeError);
  const accessor = { ...good };
  Object.defineProperty(accessor, 'value', { enumerable: true, get() { throw new Error('must not read getter'); } });
  assert.throws(() => deserializeThreshold(accessor), TypeError);
  assert.equal(deserializeThreshold(Object.freeze({ ...good })), 1);
  assert.equal(deserializeThreshold(Object.assign(Object.create(null), good)), 1);
});

test('interval round trips: signed finite bounds, point intervals, full unboundedness', () => {
  for (const interval of [[-Number.MAX_VALUE, Number.MAX_VALUE], [-2, -1], [0, 0],
  [Number.MIN_VALUE, Number.MIN_VALUE], [-Infinity, Infinity], conformalInterval(7, Infinity)]) {
    assert.deepEqual(deserializeInterval(json(serializeInterval(Object.freeze(interval)))), interval);
  }
  assert.equal(serializeInterval([-0, 0]).lower, 0);
  assert.deepEqual(deserializeInterval(json(serializeInterval([-0, 0]))), [0, 0]);
  assert.deepEqual(serializeInterval([-Infinity, Infinity]), { schemaVersion: 1, type: 'interval', kind: 'unbounded' });
  assert.deepEqual(serializeInterval([-2, 1]), { schemaVersion: 1, type: 'interval', kind: 'finite', lower: -2, upper: 1 });
});

test('intervals reject one-sided Infinity, malformed endpoints and wrong tags', () => {
  for (const interval of [null, {}, '1,2', [0, '1'], new Array(2), new Float64Array([1, 2])]) {
    assert.throws(() => serializeInterval(interval), TypeError);
  }
  for (const interval of [[], [1], [1, 2, 3], [2, 1], [NaN, 1], [-Infinity, 1],
  [1, Infinity], [Infinity, Infinity], [-Infinity, -Infinity]]) {
    assert.throws(() => serializeInterval(interval), RangeError);
  }
  const good = serializeInterval([-1, 1]);
  for (const value of [{ ...good, lower: null }, { ...good, upper: '1' },
  { schemaVersion: 1, type: 'interval', kind: 'finite', lower: 0 }]) {
    assert.throws(() => deserializeInterval(value), TypeError);
  }
  for (const value of [{ ...good, lower: 2 }, { ...good, upper: Infinity }, { ...good, lower: NaN },
  { ...good, schemaVersion: 0 }, serializeThreshold(Infinity), { ...serializeInterval([-Infinity, Infinity]), lower: 0 }]) {
    assert.throws(() => deserializeInterval(value), RangeError);
  }
  assert.throws(() => deserializeThreshold(good), RangeError);
});

test('all four real calibration statuses and precedence survive JSON', () => {
  const c = createCalibrator([0.1, 0.2, 0.3]);
  const empty = createCalibrator([]);
  const summaries = [c.summary(0.5), c.summary(0.05), empty.summary(0.1), c.summary(0), empty.summary(0)];
  assert.deepEqual(summaries.map(s => s.status), [
    'finite', 'insufficient-data', 'empty-calibration', 'full-coverage-request', 'empty-calibration',
  ]);
  for (const s of summaries) {
    const tag = serializeCalibrationSummary(Object.freeze(s));
    assert.equal(tag.qHat.kind, Number.isFinite(s.qHat) ? 'finite' : 'unbounded');
    assert.deepEqual(deserializeCalibrationSummary(json(tag)), s);
  }
  // rank===sampleSize is still finite, not insufficient data.
  const boundary = createCalibrator(Array.from({ length: 9 }, (_, i) => i)).summary(0.1);
  assert.equal(boundary.rank, boundary.sampleSize);
  assert.equal(boundary.status, 'finite');
  assert.deepEqual(deserializeCalibrationSummary(json(serializeCalibrationSummary(boundary))), boundary);
});

test('summary decoding preserves recorded ranks independently of rank policy', () => {
  const s = createCalibrator([1, 2]).summary(0.3333333333333333);
  assert.equal(s.rank, 2);
  const alternate = { ...s, rank: 3, qHat: Infinity, status: 'insufficient-data' };
  assert.deepEqual(deserializeCalibrationSummary(json(serializeCalibrationSummary(alternate))), alternate);
  const d = createCalibrator(Array.from({ length: 9 }, (_, i) => i)).summary(0.3);
  assert.equal(d.rank, 7);
  const other = { ...d, rank: 8, qHat: 7 };
  assert.deepEqual(deserializeCalibrationSummary(json(serializeCalibrationSummary(other))), other);
});

test('summary validation: structural and semantic checks, no rank recomputation', () => {
  const s = createCalibrator([0.1, 0.2, 0.3]).summary(0.5);
  const good = serializeCalibrationSummary(s);
  const unbounded = serializeThreshold(Infinity);
  for (const delta of [{ rank: 0 }, { rank: 5 }, { rank: 1.5 }, { rank: NaN },
  { sampleSize: -1 }, { sampleSize: 2.5 }, { sampleSize: Infinity },
  { alpha: -0.1 }, { alpha: 1 }, { alpha: NaN }, { status: 'empty-calibration' }, { status: 'unknown' },
  { qHat: unbounded }, { rank: 4 }, { alpha: 0 }, { sampleSize: 0 }, { extra: true }]) {
    assert.throws(() => deserializeCalibrationSummary({ ...good, ...delta }), RangeError);
  }
  // Isolate the upper-bound check: status and qHat would otherwise be valid.
  const impossible = { ...good, rank: good.sampleSize + 2, status: 'insufficient-data', qHat: unbounded };
  assert.throws(() => deserializeCalibrationSummary(impossible), RangeError);
  assert.throws(() => serializeCalibrationSummary({ ...s, rank: s.sampleSize + 2, status: 'insufficient-data', qHat: Infinity }), RangeError);
  for (const delta of [{ sampleSize: '3' }, { alpha: null }, { rank: '2' }, { status: 1 }, { qHat: null }]) {
    assert.throws(() => deserializeCalibrationSummary({ ...good, ...delta }), TypeError);
  }
  assert.throws(() => serializeCalibrationSummary({ ...s, qHat: Infinity }), RangeError);
  assert.throws(() => serializeCalibrationSummary({ ...s, qHat: null }), TypeError);
  assert.throws(() => serializeCalibrationSummary({ ...s, rank: 0 }), RangeError);
  assert.throws(() => deserializeCalibrationSummary({ ...good, schemaVersion: 2 }), RangeError);
  deserializeCalibrationSummary(good).qHat = 99;
  assert.deepEqual(deserializeCalibrationSummary(good), s);
});

test('threshold-vector round trips preserve order, missing classes and Infinity', () => {
  const c = createClassConditionalCalibrator([0.25, 0.5], [0, 1], 3);
  const qs = Object.freeze(c.thresholds(0.5));
  assert.deepEqual(qs, [0.25, 0.5, Infinity]);
  const tag = serializeThresholds(qs);
  assert.deepEqual(tag, { schemaVersion: 1, type: 'threshold-vector', values: qs.map(serializeThreshold) });
  assert.deepEqual(deserializeThresholds(json(tag)), qs);
  const edge = [Number.MIN_VALUE, Infinity, Number.MAX_VALUE, 0, Infinity];
  assert.deepEqual(deserializeThresholds(json(serializeThresholds(edge))), edge);
  assert.equal(serializeThresholds([-0]).values[0].value, 0);
  deserializeThresholds(tag).fill(99);
  assert.deepEqual(deserializeThresholds(tag), qs);
  const all = c.thresholds(0);
  assert.deepEqual(deserializeThresholds(json(serializeThresholds(all))), all);
});

test('threshold-vector validation rejects malformed vectors and nested tags', () => {
  for (const x of [null, {}, '1,2', new Float64Array([1, 2]), [0, '1'], new Array(2)]) {
    assert.throws(() => serializeThresholds(x), TypeError);
  }
  for (const x of [[], [NaN], [-Infinity], [-1], Object.assign([1], { extra: true })]) {
    assert.throws(() => serializeThresholds(x), RangeError);
  }
  const good = serializeThresholds([0, Infinity]);
  for (const x of [null, { ...good, values: null }, { ...good, values: [0] }, { ...good, values: [null] },
    { ...good, values: new Array(1) }, { schemaVersion: 1, type: 'threshold-vector' }]) {
    assert.throws(() => deserializeThresholds(x), TypeError);
  }
  for (const x of [{ ...good, values: [] }, { ...good, extra: true }, { ...good, schemaVersion: 2 },
  { ...good, values: [serializeInterval([0, 1])] }, { ...good, values: [{ ...serializeThreshold(Infinity), value: 1 }] },
  { ...good, values: [{ ...serializeThreshold(1), value: NaN }] }]) {
    assert.throws(() => deserializeThresholds(x), RangeError);
  }
  const accessor = [serializeThreshold(1)];
  Object.defineProperty(accessor, '0', { enumerable: true, get() { throw new Error('must not read getter'); } });
  assert.throws(() => deserializeThresholds({ ...good, values: accessor }), TypeError);
});

test('all decoders reject class instances even with otherwise valid fields', () => {
  class ValidLooking { constructor(fields) { Object.assign(this, fields); } }
  for (const [decode, tag] of [
    [deserializeThreshold, serializeThreshold(1)],
    [deserializeInterval, serializeInterval([0, 1])],
    [deserializeCalibrationSummary, serializeCalibrationSummary(createCalibrator([1]).summary(0.5))],
    [deserializeThresholds, serializeThresholds([1, Infinity])],
  ]) assert.throws(() => decode(new ValidLooking(tag)), TypeError);
  assert.throws(() => deserializeThresholds({ schemaVersion: 1, type: 'threshold-vector', values: [new ValidLooking(serializeThreshold(1))] }), TypeError);
});

test('plain records and arrays created in another realm are accepted', () => {
  const foreign = code => vm.runInNewContext(code);
  assert.equal(deserializeThreshold(foreign('({schemaVersion:1,type:"threshold",kind:"finite",value:2})')), 2);
  assert.deepEqual(deserializeInterval(foreign('({schemaVersion:1,type:"interval",kind:"unbounded"})')), [-Infinity, Infinity]);
  assert.deepEqual(deserializeThresholds(foreign('({schemaVersion:1,type:"threshold-vector",values:[{schemaVersion:1,type:"threshold",kind:"unbounded"}]})')), [Infinity]);
  assert.deepEqual(serializeThresholds(foreign('[0.5, Infinity]')).values.map(v => v.kind), ['finite', 'unbounded']);
  assert.throws(() => deserializeThreshold(foreign('new (class T { constructor() { Object.assign(this, {schemaVersion:1,type:"threshold",kind:"finite",value:2}); } })()')), TypeError);
});

test('wire keys and nested tags have fixed ordering for deterministic JSON', () => {
  assert.equal(JSON.stringify(serializeThreshold(1)), '{"schemaVersion":1,"type":"threshold","kind":"finite","value":1}');
  assert.equal(JSON.stringify(serializeThreshold(Infinity)), '{"schemaVersion":1,"type":"threshold","kind":"unbounded"}');
  assert.equal(JSON.stringify(serializeInterval([0, 1])), '{"schemaVersion":1,"type":"interval","kind":"finite","lower":0,"upper":1}');
  assert.equal(JSON.stringify(serializeInterval([-Infinity, Infinity])), '{"schemaVersion":1,"type":"interval","kind":"unbounded"}');
  const s = createCalibrator([1]).summary(0.5);
  const expected = '{"schemaVersion":1,"type":"calibration-summary","sampleSize":1,"alpha":0.5,"rank":1,"qHat":{"schemaVersion":1,"type":"threshold","kind":"finite","value":1},"status":"finite"}';
  assert.equal(JSON.stringify(serializeCalibrationSummary(s)), expected);
  const reversed = Object.fromEntries(Object.entries(s).reverse());
  assert.equal(JSON.stringify(serializeCalibrationSummary(reversed)), expected);
  assert.equal(JSON.stringify(serializeThresholds([0, Infinity])), '{"schemaVersion":1,"type":"threshold-vector","values":[{"schemaVersion":1,"type":"threshold","kind":"finite","value":0},{"schemaVersion":1,"type":"threshold","kind":"unbounded"}]}');
});
