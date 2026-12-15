# Mathematical specification and public-method references

This document states the implemented mathematics and the public references it follows.

## Static split conformal prediction

For n held-out nonnegative conformity scores, let k = ceil((n+1)(1-alpha)), with 0 <= alpha < 1. Sort scores and take the k-th smallest score. If k > n, use +Infinity. Empty calibration also returns +Infinity with explicit status.

For binary classification, s(p,0)=p and s(p,1)=1-p. Include a label exactly when its score is <= qHat. For regression, use absolute residuals from a fixed model and report [prediction-qHat,prediction+qHat].

The marginal coverage statement requires exchangeable calibration/test examples and a score rule fixed without using those calibration labels to train or select it. It is not a conditional probability about any particular answer. Ties can make coverage conservative. The package does not implement automatic handling of time series, distribution drift, data leakage, multiple testing, or groupwise coverage. It cannot certify exchangeability from input arrays.

Primary reference: Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv:2107.07511, especially Section 1 and Appendix D:
https://arxiv.org/html/2107.07511v6

Implementation note: the integer rank is selected directly, avoiding a second floating-point quantile calculation. The nearest-rank general quantile is not NumPy's default interpolated quantile.

Numerical note: the rank is computed as ceil((n+1)(1-alpha)) in binary64. With u = 2^-53, the computed product is (n+1)(1-alpha)(1+d1)(1+d2) with |d1|,|d2| <= u, and the ceiling is at least that product, so k/(n+1) >= (1-alpha)(1-u)^2 > 1 - alpha - 2^-52 for the binary64 value of alpha.

## Multiclass prediction sets

For a fixed classifier that outputs a probability vector p over K classes, two score functions are provided.

LAC: s(x,c) = 1 - p_c. Reference: Sadinle, Lei and Wasserman (2019), *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*, Section 4.3 and Theorem 16, which thresholds the estimated class probability directly; https://arxiv.org/abs/1609.00451

APS: order classes by descending p (ties by ascending class index). For the class at position r, s(x,c) = (sum of p over positions before r) + U * p_c, with U = 1 in the deterministic form and one U ~ Uniform[0,1) per observation, shared across its classes, in the randomized form. Reference: Romano, Sesia and Candes (2020), *Classification with Valid and Adaptive Coverage*, Sections 2.1-2.2 and Theorem 1; https://arxiv.org/abs/2006.02544 . That paper's Algorithm 1 words the calibration order statistic as the "largest" value; this package uses the ascending k-th smallest score defined above, which is what the rank argument requires for these score orientations.

In both cases, calibrate on the true-label scores of n held-out examples with k = ceil((n+1)(1-alpha)) and include every class whose score is <= the k-th smallest calibration score (+Infinity if k > n). Under exchangeability of calibration and test examples, a score rule fixed independently of them, and the same score construction in calibration and prediction, P(Y in C(X)) >= k/(n+1) >= 1 - alpha up to the numerical note above. When the scores are almost surely distinct the probability equals k/(n+1). Deterministic APS scores can tie, which can only raise coverage. The randomized form additionally assumes the draws are independent uniforms; an injected seeded generator gives reproducibility, not that assumption. These are marginal statements over the calibration sample and the test point. They do not say the probabilities are calibrated, that sets are as small as possible, or that a singleton is correct with any stated probability.

## Class-conditional calibration

For each class c, let n_c be the number of calibration examples whose true label is c, and take the k_c-th smallest of their scores with k_c = ceil((n_c+1)(1-alpha)), or +Infinity if k_c > n_c. A class is included when its score is <= its own threshold. Under exchangeability within each class and a fixed score rule, P(Y in C(X) | Y = c) >= k_c/(n_c+1) for every class with positive probability. A finite threshold needs n_c >= ceil(1/alpha) - 1. Absent and under-sampled classes get +Infinity rather than a pooled threshold, because pooling removes the conditional guarantee. Reference: Vovk (2012), *Conditional Validity of Inductive Conformal Predictors*, Section 4 and Proposition 3; https://arxiv.org/abs/1209.2673 . See also Angelopoulos and Bates, Section 4.2. Only the label taxonomy is implemented; feature-dependent or overlapping groups are not.

## Mean and variance

Welford state contains n, mean, and m2 (sum of squared deviations). Update with delta=x-mean, mean'=mean+delta/(n+1), m2'=m2+delta*(x-mean'). Population variance is m2/n; sample variance is m2/(n-1). The latter requires n>=2. Finite arithmetic overflow is rejected. This is floating-point arithmetic, not an arbitrary-precision algorithm.

Original methodological reference: B. P. Welford (1962), *Note on a Method for Calculating Corrected Sums of Squares and Products*, Technometrics 4(3), 419-420, DOI 10.1080/00401706.1962.10490022. Numerical reference checks use NumPy var on fixed fixtures, not a claim that every input is exactly represented.

## Two-sample KS

The empirical statistic is max_x |F_A(x)-F_B(x)| and treats tied observations together. Its p-value helper evaluates the limiting Kolmogorov survival function at lambda=(sqrt(n*m/(n+m)) + .12 + .11/sqrt(n*m/(n+m)))*D. This common finite-size-adjusted asymptotic approximation is not an exact finite-n test.

For larger lambda, evaluate 2*sum((-1)^(k-1)*exp(-2*k*k*lambda*lambda)). For small lambda, use the complementary theta-series form to avoid cancellation. The core survival function is cross-checked against scipy.special.kolmogorov. Matching that function does NOT turn this into scipy.stats.ks_2samp's exact two-sample p-value.

Primary implementation documentation:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.kolmogorov.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html

P-values assume independent continuous samples. Discreteness, ties, repeated testing and temporal dependence need separate treatment. A large p-value does not prove no drift; a small one does not establish the cause of a difference.

## Binary diagnostics

Brier loss for one observed binary outcome is (p-y)^2. ECE here bins positive-class probabilities in equal-width bins and sums weighted absolute probability/outcome discrepancies. This is deliberately narrower than a generic calibration metric claim.

Primary context and estimator distinctions:
https://proceedings.mlr.press/v70/guo17a.html
https://arxiv.org/abs/2109.03480

## Scope

No adaptive or online significance updates, learned policies, or automatic remediation are included. The software measures outputs; it does not decide what action to take. Function-level public-literature support is not a freedom-to-operate opinion.
