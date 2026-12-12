using KeldyshContraction, Test
import KeldyshContraction as KC

@qfields c6_ψ::Boson c6_χ::Boson

function c6_hs_interaction()
    ψc = c6_ψ[Classical]
    ψq = c6_ψ[Quantum]
    χc = c6_χ[Classical]
    χq = c6_χ[Quantum]
    forward = (1 // 2) * ψc^2 * bar(χq) + ψc * ψq * bar(χc) + (1 // 2) * ψq^2 * bar(χq)
    return ChargedInteractionLagrangian(
        -im * (forward + bar(forward)), c6_ψ => 1, c6_χ => 2; parameter=:h
    )
end

function c6_microscopic_interaction()
    c = c6_ψ[Classical]
    q = c6_ψ[Quantum]
    plus = KC.Regularisation.Plus
    minus = KC.Regularisation.Minus
    elastic = -(1 // 2) * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2))
    loss =
        (1 // 2) *
        im *
        (
            bar(c) * bar(q) * (c(minus)^2 + q(minus)^2) -
            c(plus) * q(plus) * (bar(c)^2 + bar(q)^2) +
            2 * bar(c) * bar(q) * (c(plus) * q(plus) + c(minus) * q(minus))
        )
    return InteractionLagrangian(elastic, :g) + InteractionLagrangian(loss, :γ)
end

# Lorentzian single-particle propagator with thermal distribution F(ω) = coth(β ω / 2).
function c6_lorentzian_propagator(p, ω; Γ=0.4, β=0.7)
    ε = (p[1]^2 + p[2]^2) / 2.0 + 0.5
    GR = 1.0 / (ω - ε + im * Γ / 2.0)
    GA = conj(GR)
    A = Γ / ((ω - ε)^2 + (Γ / 2.0)^2)
    F = coth(β * ω / 2.0)
    return KC.PhysicalPropagatorData(GR, GA, A, F)
end

@testset "non-perturbative resummed pair response and FDT (#416)" begin
    # Strong-coupling regime where |λ Ω_R| ~ O(1) (naive weak expansion diverges).
    g = 1.8
    γ = 0.9
    ΩK = complex(0.3, -1.1)
    ΩR = complex(0.7, -0.8)
    ΩA = conj(ΩR)

    Dreg = @inferred KC.evaluate_resummed_pair_response(g, γ, ΩK, ΩR, ΩA)
    @test Dreg isa KC.ResummedPairResponseValue{ComplexF64}

    λ = g - im * γ
    λbar = g + im * γ
    D0 = ComplexF64[-2γ (-im * λ); (-im * λbar) 0.0]
    Ω = ComplexF64[0.0 ΩA; ΩR ΩK]
    Dreg_mat = ComplexF64[
        KC.keldysh_component(Dreg) KC.retarded_component(Dreg)
        KC.advanced_component(Dreg) 0.0
    ]
    D = D0 + Dreg_mat
    @test D ≈ D0 + D0 * Ω * D rtol = 1e-13

    # Coherent limit (γ = 0): if Ω satisfies FDT Ω_K = F_pair * (Ω_R - Ω_A), then
    # D_reg^K = F_pair * (D_reg^R - D_reg^A) holds non-perturbatively.
    F_pair = 2.3
    ΩK_eq = F_pair * (ΩR - ΩA)
    Dreg_coh = @inferred KC.evaluate_resummed_pair_response(g, 0.0, ΩK_eq, ΩR, ΩA)
    @test KC.keldysh_component(Dreg_coh) ≈
        F_pair * (KC.retarded_component(Dreg_coh) - KC.advanced_component(Dreg_coh)) rtol =
        1e-13
end

@testset "resummed C5 collision integrand and weak-coupling limit (#416)" begin
    Γ2 = TwoPIEffectiveAction(c6_hs_interaction(), Val(2), Val(3))
    composite = KC.twopi_composite_fourier_self_energy(
        Γ2, c6_ψ, c6_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    response_collision = off_shell_collision_expression(
        kinetic_expression(KC.response_aware_wigner_transform(composite))
    )
    pol = KC.response_polarization(response_collision)

    prop_model = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
        c6_lorentzian_propagator(p, ω)
    end
    pol_integrand = @inferred KC.pair_polarization_integrand(pol, prop_model)
    @test pol_integrand isa KC.PairPolarizationIntegrand

    # Pointwise pair-bubble integrand is type-stable and zero-allocation on tuples.
    bubble_p = ((0.8, -0.3), (0.5, 0.7))
    bubble_ω = (1.6, 0.9)
    Ω_pt = @inferred pol_integrand(bubble_p, bubble_ω)
    @test Ω_pt isa KC.ResummedPairResponseValue{ComplexF64}
    @test (@allocated pol_integrand(bubble_p, bubble_ω)) == 0

    # Use a fixed internal pair-bubble coordinate (q1_fixed, ω1_fixed) to form a pointwise
    # pair-polarization oracle Ω(P, Ω_pair) directly from the generated polarization integrand.
    q1_fixed = (0.3, -0.4)
    ω1_fixed = 0.7
    pol_model = KC.PairPolarizationModel(ComplexF64) do P, Ω_pair
        pol_integrand((P, q1_fixed), (Ω_pair, ω1_fixed))
    end

    g0 = 0.7
    γ0 = 0.4
    resummed = @inferred KC.resummed_response_collision_integrand(
        response_collision, g0, γ0, prop_model, pol_model
    )
    @test resummed isa KC.ResummedResponseCollisionIntegrand
    @test KC.target_family(resummed) === c6_ψ

    offset_fn = KC.collision_offset(resummed)
    dist_fn = KC.collision_distribution_coefficient(resummed)

    k_val = (0.6, 0.2)
    q_val = (-0.2, 0.5)
    ωk = 1.1
    ωq = 0.8
    outer_p = (k_val, q_val)
    outer_ω = (ωk, ωq)

    off_val = @inferred offset_fn(outer_p, outer_ω)
    dist_val = @inferred dist_fn(outer_p, outer_ω)
    @test isfinite(off_val) && !iszero(off_val)
    @test isfinite(dist_val) && !iszero(dist_val)
    @test (@allocated offset_fn(outer_p, outer_ω)) == 0
    @test (@allocated dist_fn(outer_p, outer_ω)) == 0

    # Non-perturbative resummation differs from the naive O(ε²) weak scaling at O(1) coupling.
    ε = 1e-5
    resummed_weak = KC.resummed_response_collision_integrand(
        response_collision, ε * g0, ε * γ0, prop_model, pol_model
    )
    weak_off_scaled = KC.collision_offset(resummed_weak)(outer_p, outer_ω) / ε^2
    weak_dist_scaled =
        KC.collision_distribution_coefficient(resummed_weak)(outer_p, outer_ω) / ε^2
    @test isfinite(weak_off_scaled)
    @test isfinite(weak_dist_scaled)
    @test !isapprox(off_val, weak_off_scaled; rtol=1e-2)

    # Check exact O(ε²) convergence as ε -> 0 (O(ε) subleading residual halves with ε/2).
    ε2 = ε / 2.0
    resummed_weak2 = KC.resummed_response_collision_integrand(
        response_collision, ε2 * g0, ε2 * γ0, prop_model, pol_model
    )
    weak_off_scaled2 = KC.collision_offset(resummed_weak2)(outer_p, outer_ω) / ε2^2
    weak_dist_scaled2 =
        KC.collision_distribution_coefficient(resummed_weak2)(outer_p, outer_ω) / ε2^2
    @test weak_off_scaled ≈ weak_off_scaled2 rtol = 1e-3
    @test weak_dist_scaled ≈ weak_dist_scaled2 rtol = 1e-3
end
