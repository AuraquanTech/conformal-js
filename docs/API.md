# API contracts

## Numeric input

Arrays (including readonly arrays) and numeric typed arrays are accepted. Inputs must be dense and finite. BigInt arrays, DataView, shared-buffer arrays, strings, NaN and infinity in observations are rejected. Large inputs require memory proportional to their length; callers must impose their own upload/request limits. No external model adapter is required.

| Function | Contract | Empty input | Cost |
|---|---|---|---|
| quantile(scores,q) | q in [0,1], nearest-rank order statistic; signed finite values allowed | Error | O(n log n) time, O(n) memory |
| calibrate(scores,alpha) | Finite nonnegative scores; alpha in [0,1) | Infinity | O(n log n) time, O(n) memory |
| createCalibrator(scores) | Same score contract; immutable copied snapshot | Explicit empty-calibration status | O(n log n) setup, O(1) query, O(n) storage |
| conformalSet(pHat,qHat) | pHat in [0,1], qHat nonnegative or Infinity; returns include0/include1 | Not applicable | O(1) |
| conformalInterval(yHat,qHat) | finite prediction, nonnegative radius or Infinity; returns [lower,upper] | Not applicable | O(1) |
| createWelford() | Creates {n:0,mean:0,m2:0} | Not applicable | O(1) |
| welfordUpdate(state,x) | Mutates a valid state; finite x; numeric validation precedes mutation | First observation allowed | O(1) |
| welfordStats(state,{ddof}) | ddof 0 (population, default) or 1 (sample); requires n > ddof | Error | O(1) |
| ksStatistic(a,b) | Finite samples; handles ties in the empirical statistic | Error | Sorting dominates |
| ksPValue(D,n,m) | D in [0,1]; positive safe-integer sizes; continuous independent samples | Error | Bounded series |
| bernoulliNonconformity(pHat,y) | pHat in [0,1], y exactly 0 or 1 | Not applicable | O(1) |
| brierScore(pHat,y) | Binary squared error for one pair, not multiclass summed Brier | Not applicable | O(1) |
| expectedCalibrationError(pHats,ys,bins) | Same-length nonempty arrays; binary labels; bins integer 1..65536 | Error | O(n+B) time, O(B) memory |
| clamp(x,lo,hi) | All finite, lo <= hi | Not applicable | O(1) |

### Calibration states

`finite`: the requested rank exists.
`insufficient-data`: the requested rank exceeds the sample count; threshold is Infinity.
`empty-calibration`: no calibration observations; threshold is Infinity, no empirical evidence claimed.
`full-coverage-request`: alpha=0 requires the full output space; threshold is Infinity.

Boundary calculations use JavaScript double precision and the actual numeric alpha supplied. The rank is `Math.ceil((n + 1) * (1 - alpha))`, evaluated in binary64. Relative to the exact binary64 value of alpha, the selected rank k satisfies k/(n+1) > 1 - alpha - 2^-52, so the coverage floor is short of 1 - alpha by less than 2.3e-16 in the worst case. For an alpha written as a decimal literal with at most six fractional digits, and an ordinary array length, the selected rank is never below the rank for that exact decimal; it can be one higher, which is more conservative. That decimal statement does not extend to arbitrary decimals: with more digits and very large n the rank can fall one below the exact-decimal rank (for example n = 69339736, alpha = 0.00738327), still within the 2^-52 bound. Scores use an inclusive `<=` threshold, so ties are conservative. No randomized tie-breaking or conditional-coverage guarantee is implemented.

### Binary sets

A result may contain neither label, one label, or both. The library does not silently insert the most likely label into an empty set. That would change the method. Neither set size nor a KS p-value is the probability that a specific AI answer is correct.

### ECE semantics

This is positive-class binary ECE: sum over equal-width bins of bin fraction times abs(mean predicted probability minus mean label). Bins are [b/B,(b+1)/B), with 1 included in the final bin. It is not top-label confidence ECE, not multiclass ECE, and not proof that predictions are calibrated. More bins are not necessarily better.

### Errors and persistence

TypeError reports an input of the wrong type. RangeError reports an invalid domain or detected overflow. Welford numeric failures do not update its state; arbitrary proxies/accessors/frozen partial-state objects are not supported mutable states. Other functions do not mutate supplied arrays.

JavaScript JSON does not represent Infinity. Persist `qHat === Infinity` with an explicit status/tag rather than treating JSON null as zero; the `conformal-js/serialization` subpath provides such tags (see below). Metadata alone cannot establish that calibration data were honestly held out. Data leakage, selection effects, distribution shift and subgroup performance remain caller responsibilities.

### Multiclass sets and class-conditional calibration (`conformal-js/classification`)

`lacScores(probabilities, options?)` returns 1 - p[c] for every class. `apsScores(probabilities, options?)` returns the cumulative probability mass down to and including each class, ordered by descending probability with ties broken by ascending class index; with `{ randomized: true, rng }` the class's own mass is multiplied by one draw u in [0,1) taken from the injected `rng`, shared by all classes of that observation. There is no `Math.random`. Use the same scoring mode for calibration and prediction: calibrate on the true-label score of each held-out example with `calibrate` or `createCalibrator`, then call `multiclassSet(scores, qHat)`, which returns the ascending class indices whose score is `<= qHat`. `qHat` may be one number or one threshold per class. Sets can be empty; `Infinity` includes every class.

Probability vectors need at least two finite entries in [0,1]. Their sum must be within `sumTolerance` of 1; the default is min(K * 1e-6, 1e-3) for K classes, which accepts Float32 softmax output and probabilities rounded to six decimals at the tested sizes (3 to 1,000 classes). Very long rounded vectors can lose more than 1e-3 of mass and need an explicit `sumTolerance`. The check is a guard against passing logits or truncated vectors. Vectors are never normalized or clipped, so an accepted vector that sums slightly above 1 can produce an APS score slightly above 1. The coverage statement does not depend on the sum.

`createClassConditionalCalibrator(calibScores, labels, classCount)` calibrates each true class on its own scores. `threshold(label, alpha)`, `summary(label, alpha)` and `thresholds(alpha)` use the same rank rule and the same four states as `createCalibrator`. A class with no calibration examples has threshold `Infinity` and state `empty-calibration`; there is no pooled fallback. `classCount` is an integer from 2 to 65536.

### Tagged JSON (`conformal-js/serialization`)

`serializeThreshold`, `serializeInterval`, `serializeCalibrationSummary` and `serializeThresholds` return plain objects that survive `JSON.stringify`; the matching `deserialize*` functions return the original values, including `Infinity` and `[-Infinity, Infinity]`. Every object carries `schemaVersion: 1` and a `type`, with keys in a fixed order. Decoders are strict: unknown versions, types, kinds or fields, missing fields, strings in place of numbers, class instances, accessors, a bare `null` and inconsistent summaries are rejected, with TypeError for a wrong type and RangeError for a wrong value. A summary's `rank` is checked against 1..sampleSize+1 and its status, never recomputed from alpha. Negative zero is written as zero. Only fully unbounded intervals are supported; one-sided infinite intervals are rejected. A valid tag says nothing about how the calibration data were collected.

### Modules

The package is ESM with explicit TypeScript declarations. The root entry point `conformal-js` is a single file with no imports and is unchanged from 0.2.0. `conformal-js/classification` and `conformal-js/serialization` are separate subpath modules; they are not re-exported from the root or its default object. There is no CommonJS export; use import or dynamic import. No Deno, Bun, Safari or Firefox certification is implied by this interface.
