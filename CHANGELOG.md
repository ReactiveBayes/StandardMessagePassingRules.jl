# Changelog

All notable changes to StandardMessagePassingRules.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0]

### Performance Improvements

- Project multivariate Gaussian messages in precision form through `dot` using a linear solve,
  avoiding construction of the full covariance matrix.

## [1.0.0] - 2026-10-12

The first release: the standard nodes (the distributions, arithmetic, logic, the mixtures and Probit), developed in the
[ReactiveMP](https://github.com/ReactiveBayes/ReactiveMP.jl) repository, whose history this
repository keeps.

[Unreleased]: https://github.com/ReactiveBayes/StandardMessagePassingRules.jl/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ReactiveBayes/StandardMessagePassingRules.jl/releases/tag/v1.0.0
