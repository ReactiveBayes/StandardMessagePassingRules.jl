# NormalMeanPrecision's variational rules take E[τ], which is right for a precision: naive VMP,
# exp E_q[log N(out | μ, 1/τ)], is linear in τ. So unlike NormalMeanVariance there is nothing
# to correct. `GammaShapeRate(3, 2)` has mean 3/2.

@testitem "rules:NormalMeanPrecision:out" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions

    @test_message_update_rule(
        node = NormalMeanPrecision, target = :out,
        cases = [
            (m = (μ = PointMass(1.0), τ = PointMass(2.0)),) => NormalMeanPrecision(1.0, 2.0),
            (m = (μ = NormalMeanVariance(0.0, 1.0), τ = PointMass(2.0)),) => ExpectedWithLogScale(NormalMeanPrecision(0.0, 2 / 3), 0),
            (q = (μ = PointMass(1.0), τ = PointMass(2.0)),) => NormalMeanPrecision(1.0, 2.0),
            (q = (μ = NormalMeanVariance(1.0, 2.0), τ = GammaShapeRate(3.0, 2.0)),) => NormalMeanPrecision(1.0, 1.5),
            (m = (μ = PointMass(-1.0),), q = (τ = GammaShapeRate(3.0, 2.0),)) => NormalMeanPrecision(-1.0, 1.5),
            (m = (μ = NormalMeanVariance(0.0, 1.0),), q = (τ = GammaShapeRate(3.0, 2.0),)) => NormalMeanPrecision(0.0, 0.6),
        ],
    )
end

@testitem "rules:NormalMeanPrecision:μ" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions

    @test_message_update_rule(
        node = NormalMeanPrecision, target = :μ,
        cases = [
            (m = (out = PointMass(1.0), τ = PointMass(2.0)),) => NormalMeanPrecision(1.0, 2.0),
            (m = (out = NormalMeanVariance(0.0, 1.0), τ = PointMass(2.0)),) => ExpectedWithLogScale(NormalMeanVariance(0.0, 1.5), 0),
            (q = (out = PointMass(1.0), τ = PointMass(2.0)),) => NormalMeanPrecision(1.0, 2.0),
            (q = (out = NormalMeanVariance(1.0, 2.0), τ = GammaShapeRate(3.0, 2.0)),) => NormalMeanPrecision(1.0, 1.5),
            (m = (out = PointMass(-1.0),), q = (τ = GammaShapeRate(3.0, 2.0),)) => NormalMeanPrecision(-1.0, 1.5),
            (m = (out = NormalMeanVariance(0.0, 1.0),), q = (τ = GammaShapeRate(3.0, 2.0),)) => NormalMeanVariance(0.0, 1 + 2 / 3),
        ],
    )
end

@testitem "rules:NormalMeanPrecision:τ" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions

    @test_message_update_rule(
        node = NormalMeanPrecision, target = :τ,
        cases = [
            # θ = 2 / (1 + 2 + 1²)
            (q = (out = NormalMeanVariance(1.0, 1.0), μ = NormalMeanVariance(0.0, 2.0)),) => Gamma(1.5, 0.5),
            # θ = 2 / (1 - 2·0.5 + 2 + 1²)
            (clusters = ((:out, :μ) => MvNormalMeanCovariance([1.0, 0.0], [1.0 0.5; 0.5 2.0]),),) => Gamma(1.5, 2 / 3),
        ],
    )
end

@testitem "rules:NormalMeanPrecision:marginals" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions

    @test_marginal_update_rule(
        node = NormalMeanPrecision, target = (:out, :μ),
        cases = [
            (m = (out = NormalMeanVariance(1.0, 1.0), μ = NormalMeanVariance(2.0, 0.5)), q = (τ = PointMass(2.0),)) =>
                MvNormalWeightedMeanPrecision([1.0, 4.0], [3.0 -2.0; -2.0 4.0]),
        ],
    )
end

@testitem "rules:NormalMeanPrecision:average-energy" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions
    using StatsFuns: log2π

    @test_average_energy(
        node = NormalMeanPrecision,
        cases = [
            (q = (out = NormalMeanVariance(0.0, 1.0), μ = NormalMeanVariance(1.0, 2.0), τ = PointMass(2.0)),) =>
                (log2π - log(2.0) + 2.0 * (2.0 + 1.0 + 1.0)) / 2,
            (clusters = ((:out, :μ) => MvNormalMeanCovariance([0.0, 1.0], [1.0 0.2; 0.2 2.0]),), q = (τ = PointMass(2.0),)) =>
                (log2π - log(2.0) + 2.0 * (1.0 + 2.0 - 0.4 + 1.0)) / 2,
        ],
    )
end

@testitem "rules:NormalMeanPrecision:verification" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, ExponentialFamily, BayesBase, Distributions

    @verify_message_update_rule(node = NormalMeanPrecision, target = :out, m = (μ = NormalMeanVariance(0.5, 1.5), τ = PointMass(2.0)))
    @verify_message_update_rule(node = NormalMeanPrecision, target = :μ, m = (out = NormalMeanVariance(-1.0, 0.5), τ = PointMass(3.0)))
    @verify_message_update_rule(node = NormalMeanPrecision, target = :out, q = (μ = NormalMeanVariance(1.0, 2.0), τ = GammaShapeRate(3.0, 2.0)))
    @verify_message_update_rule(node = NormalMeanPrecision, target = :μ, q = (out = NormalMeanVariance(1.0, 2.0), τ = GammaShapeRate(3.0, 2.0)))
    @verify_message_update_rule(node = NormalMeanPrecision, target = :τ, q = (out = NormalMeanVariance(1.0, 1.0), μ = NormalMeanVariance(0.0, 2.0)))
end

@testitem "rules:NormalMeanPrecision:split-marginals" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesTestUtils, MessagePassingRulesBase, ExponentialFamily, BayesBase, Distributions

    # A point-mass message splits the cluster; the precision adds E[τ].
    @test_marginal_update_rule(
        node = NormalMeanPrecision, target = (:out, :μ),
        cases = [
            (m = (out = PointMass(1.0), μ = NormalMeanPrecision(0.0, 1.0)), q = (τ = GammaShapeRate(3.0, 2.0),)) =>
                FactorizedCluster((:out,) => PointMass(1.0), (:μ,) => NormalWeightedMeanPrecision(1.5, 2.5)),
            (m = (out = NormalMeanPrecision(0.0, 1.0), μ = PointMass(1.0)), q = (τ = PointMass(2.0),)) =>
                FactorizedCluster((:out,) => NormalWeightedMeanPrecision(2.0, 3.0), (:μ,) => PointMass(1.0)),
        ],
    )
    @test_marginal_update_rule(
        node = NormalMeanPrecision, target = (:out, :μ, :τ),
        cases = [
            (m = (out = NormalMeanPrecision(0.0, 1.0), μ = PointMass(1.0), τ = PointMass(2.0)),) =>
                FactorizedCluster((:out,) => NormalWeightedMeanPrecision(2.0, 3.0), (:μ,) => PointMass(1.0), (:τ,) => PointMass(2.0)),
            (m = (out = PointMass(1.0), μ = NormalMeanPrecision(0.0, 1.0), τ = PointMass(2.0)),) =>
                FactorizedCluster((:out,) => PointMass(1.0), (:μ,) => NormalWeightedMeanPrecision(2.0, 3.0), (:τ,) => PointMass(2.0)),
            (m = (out = NormalMeanVariance(1.0, 1.0), μ = NormalMeanVariance(2.0, 0.5), τ = PointMass(0.5)),) =>
                FactorizedCluster((:out, :μ) => MvNormalWeightedMeanPrecision([1.0, 4.0], [1.5 -0.5; -0.5 2.5]), (:τ,) => PointMass(0.5)),
        ],
    )
end

@testitem "rules:NormalMeanPrecision:belief-propagation" tags = [:rules] begin
    using StandardMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, Distributions, ExpectationApproximations, HCubature
    using StatsFuns: log2π

    # 1. Towards :τ — exact Gaussian convolution over :out and :μ
    m_pp = getresult(call_message_update_rule(NormalMeanPrecision, :τ; m = (out = PointMass(2.0), μ = PointMass(0.5))))
    @test m_pp isa GammaShapeRate
    @test shape(m_pp) ≈ 1.5 && rate(m_pp) ≈ abs2(2.0 - 0.5) / 2

    # PointMass with equal mean -> zero rate -> ContinuousUnivariateLogPdf
    m_pp0 = getresult(call_message_update_rule(NormalMeanPrecision, :τ; m = (out = PointMass(1.0), μ = PointMass(1.0))))
    @test m_pp0 isa ContinuousUnivariateLogPdf
    @test logpdf(m_pp0, 2.5) ≈ (log(2.5) - log2π) / 2

    # PointMass + Normal, Normal + PointMass, Normal + Normal (m and q PointMass)
    for (kw, d2, s) in (
        ((; m = (out = PointMass(2.0), μ = NormalMeanVariance(0.5, 1.5))), abs2(2.0 - 0.5), 1.5),
        ((; q = (out = PointMass(2.0),), m = (μ = NormalMeanVariance(0.5, 1.5),)), abs2(2.0 - 0.5), 1.5),
        ((; m = (out = NormalMeanVariance(2.0, 0.8), μ = PointMass(0.5))), abs2(2.0 - 0.5), 0.8),
        ((; m = (out = NormalMeanVariance(2.0, 0.8),), q = (μ = PointMass(0.5),)), abs2(2.0 - 0.5), 0.8),
        ((; m = (out = NormalMeanVariance(2.0, 0.8), μ = NormalMeanVariance(0.5, 1.5))), abs2(2.0 - 0.5), 2.3),
    )
        msg = getresult(call_message_update_rule(NormalMeanPrecision, :τ; kw...))
        @test msg isa ContinuousUnivariateLogPdf
        for τ in (0.05, 0.5, 2.0, 10.0)
            @test logpdf(msg, τ) ≈ logpdf(Normal(0.0, sqrt(s + inv(τ))), sqrt(d2)) rtol = 1.0e-12
        end
        @test !insupport(msg, -0.5)
    end

    # Improper Gaussian(s) towards :τ stay finite where precision matrix is positive definite
    m_imp1 = getresult(call_message_update_rule(NormalMeanPrecision, :τ; m = (out = PointMass(1.0), μ = NormalWeightedMeanPrecision(0.2, -0.5))))
    @test logpdf(m_imp1, 0.3) == -Inf
    @test isfinite(logpdf(m_imp1, 2.0))
    m_imp2 = getresult(call_message_update_rule(NormalMeanPrecision, :τ; m = (out = NormalMeanVariance(1.0, -5.0), μ = NormalMeanVariance(0.5, 2.0))))
    @test logpdf(m_imp2, 0.1) == -Inf
    @test isfinite(logpdf(m_imp2, 2.0))

    # 2. Towards :out and :μ with PointMass (m or q) + Gamma -> exact Student-t
    for (target, kw) in (
        (:out, (; m = (μ = PointMass(1.5), τ = GammaShapeRate(3.0, 2.0)))),
        (:out, (; q = (μ = PointMass(1.5),), m = (τ = GammaShapeRate(3.0, 2.0),))),
        (:μ, (; m = (out = PointMass(1.5), τ = GammaShapeRate(3.0, 2.0)))),
        (:μ, (; q = (out = PointMass(1.5),), m = (τ = GammaShapeRate(3.0, 2.0),))),
    )
        msg = getresult(call_message_update_rule(NormalMeanPrecision, target; kw...))
        expected = 1.5 + sqrt(2.0 / 3.0) * TDist(6.0)
        for x in (-1.0, 1.5, 3.2)
            @test logpdf(msg, x) ≈ logpdf(expected, x) rtol = 1.0e-12
        end
    end

    # Improper Gamma + PointMass -> closed-form unnormalised Student-t kernel
    m_imp_st = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = PointMass(1.0), τ = GammaShapeRate(2.0, -0.1))))
    @test m_imp_st isa ContinuousUnivariateLogPdf
    @test logpdf(m_imp_st, 1.0) == -Inf
    @test logpdf(m_imp_st, 2.0) ≈ -2.5 * log(-0.1 + 0.5) rtol = 1.0e-12

    # 3. Towards :out and :μ with Normal + Gamma -> 1D BayesBase expectation matching HCubature
    m_n = NormalMeanVariance(0.8, 1.2)
    ctx_ea = MessagePassingRulesBase.RuleContext(expectation = ExpectationApproximations.EADefault())
    for g in (GammaShapeRate(2.5, 1.5), GammaShapeRate(0.01, 0.01), GammaShapeRate(15.0, 3.0))
        a, b = shape(g), rate(g)
        for (target, m_args) in ((:out, (μ = m_n, τ = g)), (:μ, (out = m_n, τ = g)))
            # Works both with explicit ctx.expectation and via ExpectationDynamicRouter()
            msg_ctx = getresult(call_message_update_rule(NormalMeanPrecision, target; m = m_args, ctx = ctx_ea))
            msg_dyn = getresult(call_message_update_rule(NormalMeanPrecision, target; m = m_args))
            @test msg_ctx isa ContinuousUnivariateLogPdf
            @test msg_dyn isa ContinuousUnivariateLogPdf
            for x in (-1.5, 0.8, 3.5)
                # Reference 1D integral in u = log τ (smooth even for tiny shape a = 0.01)
                a_eff = a + 0.5
                u_lo = log(a_eff / b) - 45.0 / a_eff
                u_hi = log((a_eff + 45.0 + sqrt(90.0 * a_eff + 45.0)) / b)
                val, _ = hquadrature(max(u_lo, -650.0), u_hi; rtol = 1.0e-10) do u
                    τ = exp(u)
                    return exp(logpdf(Normal(mean(m_n), sqrt(var(m_n) + inv(τ))), x) + logpdf(Gamma(a, inv(b)), τ) + u)
                end
                @test logpdf(msg_ctx, x) ≈ log(val) rtol = 1.0e-7
                @test logpdf(msg_dyn, x) ≈ log(val) rtol = 1.0e-7
            end
        end
    end

    # Convergent improper Gamma (-1/2 < a <= 0, b > 0) matches unnormalised integral up to a constant
    g_imp = GammaShapeRate(-0.2, 1.5)
    msg_imp_a = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = m_n, τ = g_imp), ctx = ctx_ea))
    ref_imp(x) = begin
        val, _ = hquadrature(-120.0, 15.0; rtol = 1.0e-10) do u
            τ = exp(u)
            return exp(logpdf(Normal(mean(m_n), sqrt(var(m_n) + inv(τ))), x) + (-0.2 - 1.0) * u - 1.5 * τ + u)
        end
        log(val)
    end
    @test (logpdf(msg_imp_a, 3.5) - logpdf(msg_imp_a, 0.8)) ≈ (ref_imp(3.5) - ref_imp(0.8)) rtol = 1.0e-8

    # Flat normal message (w == 0, ξ == 0) + proper Gamma -> constant zero log-density
    msg_flat = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = NormalWeightedMeanPrecision(0.0, 0.0), τ = GammaShapeRate(2.0, 1.0))))
    @test logpdf(msg_flat, -5.0) == 0.0 && logpdf(msg_flat, 5.0) == 0.0

    # Divergent improper cases (w < 0, b <= 0, a <= -1/2) return -Inf rather than a spurious finite value
    msg_ing = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = NormalMeanVariance(1.0, -50.0), τ = GammaShapeRate(2.5, 1.5))))
    @test logpdf(msg_ing, 1.0) == -Inf
    msg_neg_rate = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = m_n, τ = GammaShapeRate(2.5, -0.05))))
    @test logpdf(msg_neg_rate, 2.5) == -Inf
    msg_neg_shape = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = m_n, τ = GammaShapeRate(-0.6, 1.5))))
    @test logpdf(msg_neg_shape, 1.0) == -Inf

    # Zero allocations when evaluating NormalGammaMarginalLogPdf
    msg_fast = getresult(call_message_update_rule(NormalMeanPrecision, :out; m = (μ = m_n, τ = GammaShapeRate(2.5, 1.5)), ctx = ctx_ea))
    eval_lp(d, x) = @allocated logpdf(d, x)
    eval_lp(msg_fast, 1.0)
    @test eval_lp(msg_fast, 1.0) == 0
end
