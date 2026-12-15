export type CalibrationSummary = import('./conformal.js').CalibrationSummary;
export type TaggedThreshold =
  | { schemaVersion: 1; type: 'threshold'; kind: 'finite'; value: number }
  | { schemaVersion: 1; type: 'threshold'; kind: 'unbounded' };
export type TaggedInterval =
  | { schemaVersion: 1; type: 'interval'; kind: 'finite'; lower: number; upper: number }
  | { schemaVersion: 1; type: 'interval'; kind: 'unbounded' };
export interface TaggedCalibrationSummary {
  schemaVersion: 1;
  type: 'calibration-summary';
  sampleSize: number;
  alpha: number;
  rank: number;
  qHat: TaggedThreshold;
  status: CalibrationSummary['status'];
}
export interface TaggedThresholdVector {
  schemaVersion: 1;
  type: 'threshold-vector';
  values: TaggedThreshold[];
}
export function serializeThreshold(qHat: number): TaggedThreshold;
export function deserializeThreshold(value: unknown): number;
export function serializeInterval(interval: readonly [number, number]): TaggedInterval;
export function deserializeInterval(value: unknown): [number, number];
export function serializeCalibrationSummary(summary: CalibrationSummary): TaggedCalibrationSummary;
export function deserializeCalibrationSummary(value: unknown): CalibrationSummary;
/** A nonempty plain array, including the result of thresholds(alpha). */
export function serializeThresholds(thresholds: readonly number[]): TaggedThresholdVector;
export function deserializeThresholds(value: unknown): number[];
