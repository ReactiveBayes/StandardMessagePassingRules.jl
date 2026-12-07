# Exact belief-propagation helpers for `NormalMeanPrecision`:
# - towards `:τ`: exact closed-form Gaussian convolution over `:out` and `:μ` (proper or improper);
# - towards `:out` / `:μ` with a `PointMass` other Gaussian: exact Student-t (proper Gamma) or
#   exact closed-form unnormalised Student-t kernel (improper Gamma);
# - towards `:out` / `:μ` with a Gaussian other input and a Gamma precision: exact analytical
#   Gaussian marginalisation, absorbing `τ^(1/2)` into `Gamma(a + 1/2, b)` and integrating over `τ`
#   with the BayesBase expectation backend (`ctx.expectation` or `ExpectationDynamicRouter()`).

struct PrecisionLikelihood{T <: Real}
    diff2::T
    variance::T
end

function (f::PrecisionLikelihood)(τ)
    τ > 0 || return oftype(float(τ), -Inf)
    denom = 1 + f.variance * τ
    return (log(τ) - log(denom) - τ * f.diff2 / denom - log2π) / 2
end

struct ImproperPointPrecisionLikelihood{T <: Real}
    y::T
    ξ::T
    w::T
end

function (f::ImproperPointPrecisionLikelihood)(τ)
    τ > 0 || return oftype(float(τ), -Inf)
    d = f.w + τ
    d > 0 || return oftype(float(τ), -Inf)
    return (log(τ) - log(d) - τ * abs2(f.y) + abs2(τ * f.y + f.ξ) / d) / 2
end

struct ImproperPairPrecisionLikelihood{T <: Real}
    ξ1::T
    w1::T
    ξ2::T
    w2::T
end

function (f::ImproperPairPrecisionLikelihood)(τ)
    τ > 0 || return oftype(float(τ), -Inf)
    (f.w1 + τ > 0 && f.w2 + τ > 0) || return oftype(float(τ), -Inf)
    detH = f.w1 * f.w2 + (f.w1 + f.w2) * τ
    detH > 0 || return oftype(float(τ), -Inf)
    quad = ((f.w2 + τ) * abs2(f.ξ1) + 2 * τ * f.ξ1 * f.ξ2 + (f.w1 + τ) * abs2(f.ξ2)) / detH
    return (log(τ) - log(detH) + quad) / 2
end

function normal_precision_bp_message(m_point::PointMass, m_normal::UnivariateNormalDistributionsFamily)
    y = float(mean(m_point))
    ξ, w = weightedmean_precision(m_normal)
    ξf, wf = float(ξ), float(w)
    if isfinite(wf) && wf > 0
        m_n, v_n = ξf / wf, inv(wf)
        T = promote_type(typeof(y), typeof(m_n), typeof(v_n))
        return ContinuousUnivariateLogPdf(DomainSets.HalfLine(), PrecisionLikelihood(T(abs2(y - m_n)), T(v_n)))
    end
    T = promote_type(typeof(y), typeof(ξf), typeof(wf))
    return ContinuousUnivariateLogPdf(DomainSets.HalfLine(), ImproperPointPrecisionLikelihood(T(y), T(ξf), T(wf)))
end

function normal_precision_bp_message(m_out::UnivariateNormalDistributionsFamily, m_μ::UnivariateNormalDistributionsFamily)
    ξ1, w1 = weightedmean_precision(m_out)
    ξ2, w2 = weightedmean_precision(m_μ)
    ξ1f, w1f, ξ2f, w2f = float(ξ1), float(w1), float(ξ2), float(w2)
    if isfinite(w1f) && w1f > 0 && isfinite(w2f) && w2f > 0
        m1, v1 = ξ1f / w1f, inv(w1f)
        m2, v2 = ξ2f / w2f, inv(w2f)
        T = promote_type(typeof(m1), typeof(v1), typeof(m2), typeof(v2))
        return ContinuousUnivariateLogPdf(DomainSets.HalfLine(), PrecisionLikelihood(T(abs2(m1 - m2)), T(v1 + v2)))
    end
    T = promote_type(typeof(ξ1f), typeof(w1f), typeof(ξ2f), typeof(w2f))
    return ContinuousUnivariateLogPdf(DomainSets.HalfLine(), ImproperPairPrecisionLikelihood(T(ξ1f), T(w1f), T(ξ2f), T(w2f)))
end

function normal_precision_bp_message(m_out::PointMass, m_μ::PointMass)
    y = float(mean(m_out))
    μ = float(mean(m_μ))
    r = abs2(y - μ) / 2
    r > 0 && return GammaShapeRate(convert(typeof(r), 1.5), r)
    return ContinuousUnivariateLogPdf(DomainSets.HalfLine(), PrecisionLikelihood(zero(r), zero(r)))
end

# Student-t marginal when one Gaussian edge is a PointMass and τ is Gamma.
struct ImproperStudentTLogPdf{T <: Real}
    center::T
    shape::T
    rate::T
end

function (f::ImproperStudentTLogPdf)(x)
    a_eff = f.shape + 0.5
    a_eff > 0 || return oftype(float(x), -Inf)
    arg = f.rate + abs2(x - f.center) / 2
    arg > 0 || return oftype(float(x), -Inf)
    return -a_eff * log(arg)
end

function normal_gamma_point_bp_message(m_point::PointMass, m_τ::GammaDistributionsFamily)
    c = float(mean(m_point))
    a = float(shape(m_τ))
    b = float(rate(m_τ))
    if a > 0 && b > 0
        return c + sqrt(b / a) * TDist(2 * a)
    end
    T = promote_type(typeof(c), typeof(a), typeof(b))
    return ContinuousUnivariateLogPdf(DomainSets.FullSpace(), ImproperStudentTLogPdf(T(c), T(a), T(b)))
end

# Dual-safe online logsumexp accumulation: keeps primal comparisons while preserving derivatives.
@inline function _nmp_logsumexp_step(m, s, v)
    if v > m
        return v, isfinite(m) ? s * exp(m - v) + one(s) : one(s)
    end
    return m, isfinite(v) ? s + exp(v - m) : s
end

# Precomputed 1D Gamma mixture of Gaussians:
#   log ∫ N(x | mean, var + 1/τ) Γ(τ | a, b) dτ ≈ log Σ_k exp(c1[k] + c2[k] * (x - mean)^2)
struct NormalGammaMarginalLogPdf{T <: Real}
    mean::T
    c1::Vector{T}
    c2::Vector{T}
end

Base.:(==)(a::NormalGammaMarginalLogPdf, b::NormalGammaMarginalLogPdf) =
    a.mean == b.mean && a.c1 == b.c1 && a.c2 == b.c2

function (f::NormalGammaMarginalLogPdf)(x)
    c1, c2 = f.c1, f.c2
    isempty(c1) && return oftype(float(x), -Inf)
    dx2 = abs2(x - f.mean)
    @inbounds m = c1[1] + c2[1] * dx2
    s = one(m)
    @inbounds for k in 2:length(c1)
        m, s = _nmp_logsumexp_step(m, s, c1[k] + c2[k] * dx2)
    end
    isfinite(m) || return m
    return m + log(s)
end

struct ConstantZeroLogPdf end
(::ConstantZeroLogPdf)(x) = zero(float(x))

struct DivergentMarginalLogPdf end
(::DivergentMarginalLogPdf)(x) = oftype(float(x), -Inf)

function _gamma_expectation_points(ctx, g::Gamma{Float64})
    backend = (ctx === nothing || ctx.expectation === nothing) ? BayesBase.ExpectationDynamicRouter() : ctx.expectation
    chosen = BayesBase.which_expectation_backend(backend, Any, typeof(g))
    isnothing(chosen) && throw(
        ArgumentError(
            "The belief-propagation rule for `NormalMeanPrecision` with a normal and a Gamma message requires an expectation backend for `Gamma`. " *
                "Load `ExpectationApproximations` or supply one via `ctx.expectation`."
        )
    )
    return BayesBase.prepare_expectation(chosen, g)
end

function normal_gamma_bp_message(ctx, m_normal::UnivariateNormalDistributionsFamily, m_τ::GammaDistributionsFamily)
    ξ, w = weightedmean_precision(m_normal)
    ξf, wf = float(ξ), float(w)
    a, b = float(shape(m_τ)), float(rate(m_τ))
    T = promote_type(typeof(ξf), typeof(wf), typeof(a), typeof(b))
    # Flat normal message (w == 0, ξ == 0) with a proper Gamma integrates to a constant.
    if wf == 0 && ξf == 0 && isfinite(a) && isfinite(b) && a > 0 && b > 0
        return ContinuousUnivariateLogPdf(DomainSets.FullSpace(), ConstantZeroLogPdf())
    end
    # Outside w > 0, b > 0, a > -1/2 the marginal integral over (μ, τ) diverges to +∞:
    # - w < 0 (or w == 0, ξ != 0) creates an exp(+C / (τ + w)) pole at τ → (-w)⁺;
    # - b <= 0 diverges as τ → +∞;
    # - a <= -1/2 diverges as τ → 0⁺.
    if !(isfinite(wf) && wf > 0 && isfinite(a) && isfinite(b) && b > 0 && a > -0.5)
        return ContinuousUnivariateLogPdf(DomainSets.FullSpace(), DivergentMarginalLogPdf())
    end
    # Absorb τ^(1/2) from N(x | m0, s0 + τ⁻¹) into the Gamma measure:
    #   τ^(1/2) Γ(τ | a, b) = (Γ(a + 1/2) / (Γ(a) √b)) Γ(τ | a + 1/2, b),
    # which keeps a_eff = a + 1/2 > 0 even for small positive or improper (-1/2 < a <= 0) shapes.
    a_eff = a + 0.5
    ps = _gamma_expectation_points(ctx, Gamma(Float64(a_eff), inv(Float64(b))))
    m0 = T(ξf / wf)
    s0 = T(inv(wf))
    logC = a > 0 ? T(loggamma(a_eff) - loggamma(a) - log(b) / 2) : zero(T)
    c1 = Vector{T}(undef, length(ps.points))
    c2 = Vector{T}(undef, length(ps.points))
    @inbounds for k in eachindex(ps.points, ps.weights)
        τ = T(ps.points[k])
        wk = T(ps.weights[k])
        denom = one(T) + s0 * τ
        c1[k] = (wk > 0 ? log(wk) : T(-Inf)) + logC - (log(denom) + T(log2π)) / 2
        c2[k] = -τ / (2 * denom)
    end
    return ContinuousUnivariateLogPdf(DomainSets.FullSpace(), NormalGammaMarginalLogPdf(m0, c1, c2))
end
