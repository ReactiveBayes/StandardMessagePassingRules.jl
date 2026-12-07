# Changelog

All notable changes to StandardMessagePassingRules.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Belief-propagation message update rules for `NormalMeanPrecision`:
  - Towards `:τ`: exact closed-form Gaussian convolution over `:out` and `:μ` (`PointMass` and
    `UnivariateNormalDistributionsFamily`, including improper Gaussian messages), returning a
    `GammaShapeRate` (for two distinct point masses) or a `ContinuousUnivariateLogPdf` on the
    positive half-line.
  - Towards `:out` and `:μ` given a `GammaDistributionsFamily` message on `:τ`: exact Student-t
    (`c + sqrt(b / a) * TDist(2a)`) when the other Gaussian edge is a `PointMass`, and exact
    analytical Gaussian marginalisation (absorbing `τ^(1/2)` into `Gamma(a + 1/2, b)`) followed by
    1D integration over `τ` via the `BayesBase` expectation protocol (`ctx.expectation` or
    `ExpectationDynamicRouter()`) when the other Gaussian edge is a
    `UnivariateNormalDistributionsFamily`.

## [1.1.2]

### Performance Improvements

- Project multivariate Gaussian messages in precision form through `dot` using a linear solve,
  avoiding construction of the full covariance matrix.

## [1.1.1]

### Fixed

- A message in weighted-mean form whose integral through the noise of a Gaussian node diverges,
  where `W + Σ⁻¹` is not positive definite, goes through by the same natural-parameter formulas
  instead of throwing an `ArgumentError`: for an invertible `W`, the precision `(W⁻¹ + Σ)⁻¹`, as in
  1.0. Loopy Gaussian belief propagation, such as over `GaussianCoupling` factors, sends such
  messages on the way to proper beliefs, and 1.1.0 stopped it at the first one. Only a singular
  `I + W Σ`, where the message would have an infinite precision, throws.

## [1.1.0]

### Changed

- The rules of `NormalMeanVariance`, `NormalMeanPrecision`, `MvNormalMeanCovariance` and
  `MvNormalMeanPrecision` towards `μ` and `out` between their two Gaussian edges compute with a
  message in weighted-mean form, an `(Mv)NormalWeightedMeanPrecision`, in natural parameters:
  `W' = (I + W Σ)⁻¹ W` and `ξ' = (I + W Σ)⁻¹ ξ`, and return an
  `(Mv)NormalWeightedMeanPrecision`. This holds for a noise given as a message, `m[:v]`, `m[:τ]`,
  `m[:Σ]` or `m[:Λ]`, and for one given as a marginal, `q[:v]`, `q[:τ]`, `q[:Σ]` or `q[:Λ]`,
  which uses the noise's variational expectation (RxInfer passes a constant noise as a
  marginal). Such a message may be improper. For example, a site of cavity propagation
  (RxInfer's `LaplacePropagation()` and `ExpectationPropagation()`) may have a singular or
  indefinite precision. The rules propagate it exactly wherever the integral over the other
  edge exists, that is, where `W + Σ⁻¹` is positive definite, and threw an `ArgumentError`
  elsewhere (no longer so in 1.1.1). Before, the multivariate nodes went through the message's moments, which silently
  replaced an indefinite precision with a positive definite one. Other messages are handled as
  before. A proper message in weighted-mean form now comes out in weighted-mean form, for
  example `NormalWeightedMeanPrecision(4/3, 1/3)` where it used to be the equal
  `NormalMeanVariance(4.0, 3.0)`.
- The compat on ExponentialFamily is 2.9.3, whose `mean(loggamma, d)` for the Gamma family
  includes Binet's remainder, so the average energies of the Gamma nodes with a random shape
  are no longer too low.

## [1.0.0] - 2026-10-12

The first release: the standard nodes (the distributions, arithmetic, logic, the mixtures and Probit), developed in the
[ReactiveMP](https://github.com/ReactiveBayes/ReactiveMP.jl) repository, whose history this
repository keeps.

[1.1.1]: https://github.com/ReactiveBayes/StandardMessagePassingRules.jl/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/ReactiveBayes/StandardMessagePassingRules.jl/releases/tag/v1.1.0
[1.0.0]: https://github.com/ReactiveBayes/StandardMessagePassingRules.jl/releases/tag/v1.0.0
