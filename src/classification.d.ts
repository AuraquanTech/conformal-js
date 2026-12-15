export type NumericArray = import('./conformal.js').NumericArray;
export type CalibrationSummary = import('./conformal.js').CalibrationSummary;
export type RandomSource = () => number;
export interface ProbabilityOptions { sumTolerance?: number; }
export type APSOptions = ProbabilityOptions & (
  | { randomized?: false; rng?: never }
  | { randomized: true; rng: RandomSource }
);
export interface ClassConditionalCalibrator {
  readonly classCount: number;
  readonly sampleSize: number;
  threshold(label: number, alpha: number): number;
  summary(label: number, alpha: number): CalibrationSummary;
  thresholds(alpha: number): number[];
}
/** Unit-sum tolerance defaults to min(K*1e-6, 1e-3). No normalization. */
export function lacScores(probabilities: NumericArray, options?: ProbabilityOptions): number[];
/** Randomization requires an injected RNG. No normalization or clipping. */
export function apsScores(probabilities: NumericArray, options?: APSOptions): number[];
export function multiclassSet(scores: NumericArray, qHat: number | NumericArray): number[];
export function createClassConditionalCalibrator(
  calibScores: NumericArray, labels: NumericArray, classCount: number
): Readonly<ClassConditionalCalibrator>;
