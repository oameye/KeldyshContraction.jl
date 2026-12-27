using KeldyshContraction, LinearAlgebra, Test
using KeldyshContraction: ChargedInteractionLagrangian
using KeldyshContraction: kinetic_expression, off_shell_collision, spectral_dispersive
import KeldyshContraction as KC

@qfields sm_ψ_up::Fermion sm_ψ_dn::Fermion sm_χ::Boson

function _sm_spin_half_hs_lagrangian()
    ψu1, ψu2 = sm_ψ_up[One], sm_ψ_up[Two]
    ψd1, ψd2 = sm_ψ_dn[One], sm_ψ_dn[Two]
    χc, χq = sm_χ[Classical], sm_χ[Quantum]
    # U(1)-conserving charged cubic pairing vertex in Larkin-Ovchinnikov / symmetric Keldysh
    # basis (arXiv:2610.19083 SupMat Sec. 1, Eqs. S6-S9).
    forward =
        (1 // 2) * (ψu1 * ψd2 + ψu2 * ψd1) * bar(χc) +
        (1 // 2) * (ψu1 * ψd1 + ψu2 * ψd2) * bar(χq)
    backward =
        (1 // 2) * (bar(ψd1) * bar(ψu2) + bar(ψd2) * bar(ψu1)) * χc +
        (1 // 2) * (bar(ψd1) * bar(ψu1) + bar(ψd2) * bar(ψu2)) * χq
    return ChargedInteractionLagrangian(
        -im * (forward + backward), sm_ψ_up => 1, sm_ψ_dn => 1, sm_χ => 2; parameter=:h
    )
end

function _sm_group_by_physical_momentum(
    collision::KC.ResponseAwareOffShellCollisionExpression
)
    E_off = typeof(KC.collision_offset(collision))
    E_dist = typeof(KC.collision_distribution_coefficient(collision))
    ctx = KC.wigner_context(collision)
    groups = Dict{KC.LinearMomentum,Tuple{E_off,E_dist}}()
    for (term, coeff) in KC.collision_offset(collision)
        m_ψ = KC.momentum(only(KC.kinetic_lines(term)))
        off_g, _ = get!(groups, m_ψ) do
            return (E_off(ctx), E_dist(ctx))
        end
        push!(off_g, term, coeff)
    end
    for (term, coeff) in KC.collision_distribution_coefficient(collision)
        m_ψ = KC.momentum(only(KC.kinetic_lines(term)))
        _, dist_g = get!(groups, m_ψ) do
            return (E_off(ctx), E_dist(ctx))
        end
        push!(dist_g, term, coeff)
    end
    return [
        (
            m_ψ,
            typeof(collision)(
                off_g,
                dist_g,
                KC.order(collision),
                collision.response,
                collision.polarization,
                KC.target_family(collision),
                ctx,
            ),
        ) for (m_ψ, (off_g, dist_g)) in groups
    ]
end

@testset "arXiv:2610.19083 SupMat Sec. 1: exact spin-1/2 2PI Γ₂, Σ_ψ & Σ_χ" begin
    L_hs = _sm_spin_half_hs_lagrangian()
    @test KC.statistics(L_hs) === Mixed
    @test KC.field_charge(L_hs, sm_ψ_up) == 1
    @test KC.field_charge(L_hs, sm_ψ_dn) == 1
    @test KC.field_charge(L_hs, sm_χ) == 2

    Γ2 = @inferred TwoPIEffectiveAction(L_hs, Val(2), Val(3))
    terms = KC.twopi_terms(Γ2)
    # 4 forward x 4 backward U(1)-conserving cubic pairings yield 16 canonical 2PI vacuum
    # graphs, each carrying one ψ_↑, one ψ_↓, and one χ line with exact weight -1/4.
    @test length(terms) == 16
    for (diagram, coeff) in terms
        @test coeff == -1 // 4
        families = [KC.name(KC.field_family(c.out)) for c in KC.twopi_contractions(diagram)]
        @test count(==(:sm_ψ_up), families) == 1
        @test count(==(:sm_ψ_dn), families) == 1
        @test count(==(:sm_χ), families) == 1
    end

    # Physical 2PI self-energies Σ_ψ↑, Σ_ψ↓ (fermionic LO) and Σ_χ (bosonic pair bubble).
    Σ_ψu = SelfEnergy(Γ2, sm_ψ_up)
    Σ_ψd = SelfEnergy(Γ2, sm_ψ_dn)
    Σ_χ = SelfEnergy(Γ2, sm_χ)

    for Σ_f in (Σ_ψu, Σ_ψd)
        @test length(KC.retarded_component(Σ_f).diagrams) == 2
        @test length(KC.advanced_component(Σ_f).diagrams) == 2
        @test length(KC.keldysh_component(Σ_f).diagrams) == 3
        @test all(==(1 // 4 * im), values(KC.retarded_component(Σ_f).diagrams))
        @test all(==(1 // 4 * im), values(KC.advanced_component(Σ_f).diagrams))
        @test all(==(1 // 4 * im), values(KC.keldysh_component(Σ_f).diagrams))
        @test sum(values(KC.retarded_component(Σ_f).diagrams)) == 1 // 2 * im
        @test sum(values(KC.advanced_component(Σ_f).diagrams)) == 1 // 2 * im
        @test sum(values(KC.keldysh_component(Σ_f).diagrams)) == 3 // 4 * im
        # Fermionic Larkin-Ovchinnikov matrix is upper-triangular [[R, K], [0, A]].
        @test isempty(KC.matrix(Σ_f)[2, 1])
    end

    @test length(KC.retarded_component(Σ_χ).diagrams) == 2
    @test length(KC.advanced_component(Σ_χ).diagrams) == 2
    @test length(KC.keldysh_component(Σ_χ).diagrams) == 3
    @test all(==(-1 // 4 * im), values(KC.retarded_component(Σ_χ).diagrams))
    @test all(==(-1 // 4 * im), values(KC.advanced_component(Σ_χ).diagrams))
    @test all(==(-1 // 4 * im), values(KC.keldysh_component(Σ_χ).diagrams))
    @test sum(values(KC.retarded_component(Σ_χ).diagrams)) == -1 // 2 * im
    @test sum(values(KC.advanced_component(Σ_χ).diagrams)) == -1 // 2 * im
    @test sum(values(KC.keldysh_component(Σ_χ).diagrams)) == -3 // 4 * im
    # Bosonic Keldysh self-energy has vanishing (cl, cl) entry.
    @test isempty(KC.matrix(Σ_χ)[1, 1])
end

@testset "arXiv:2610.19083 SupMat Eqs. S45-S47 & S61: pair response & Zeno 1/γ" begin
    # 1. Exact algebraic HS Dyson identities (Eqs. S45-S47) verified directly on KC's
    #    evaluate_resummed_pair_response and evaluate_full_pair_response.
    #    Convention map from SupMat u = g + iγ₂, T^R = u / (1 + u Σ^R), D^R = T^R - u
    #    to KC λ = g - iγ₂ = conj(u), Q_R = 1 + iλ Ω_R:
    #      Ω_R = -i conj(Σ^R),  Ω_A = -conj(Ω_R) = -i Σ^R,  Ω_K = -2 Σ^F,
    #    yielding D_reg^R = -i D^A_supmat, D_reg^A = -i D^R_supmat, D_reg^K = -2 D^F_supmat.
    g = 0.8
    γ2 = 1.3
    u = complex(g, γ2)
    ubar = conj(u)
    ΣR = complex(-0.4, -0.7)
    ΣA = conj(ΣR)
    ΣF = complex(0.0, -0.9)

    TR = u / (1.0 + u * ΣR)
    TA = conj(TR)
    DR_supmat = TR - u
    DA_supmat = TA - ubar
    DF_supmat = -TR * ΣF * TA - γ2 * (1.0 - abs2(TR) / abs2(u))

    ΩR_kc = -im * conj(ΣR)
    ΩA_kc = -conj(ΩR_kc)
    ΩK_kc = -2.0 * ΣF

    Dreg_kc = @inferred KC.evaluate_resummed_pair_response(g, γ2, ΩK_kc, ΩR_kc, ΩA_kc)
    Dfull_kc = @inferred KC.evaluate_full_pair_response(g, γ2, ΩK_kc, ΩR_kc, ΩA_kc)
    @test KC.retarded_component(Dreg_kc) ≈ -im * DA_supmat rtol = 1e-13
    @test KC.advanced_component(Dreg_kc) ≈ -im * DR_supmat rtol = 1e-13
    @test KC.keldysh_component(Dreg_kc) ≈ -2.0 * DF_supmat rtol = 1e-13

    # Exact tadpole cancellation D_full = D_0 + D_reg and SupMat Eq. (S47) combinations.
    λ = complex(g, -γ2)
    @test KC.retarded_component(Dfull_kc) ≈ -im * λ + KC.retarded_component(Dreg_kc) rtol =
        1e-13
    @test KC.advanced_component(Dfull_kc) ≈ -im * conj(λ) + KC.advanced_component(Dreg_kc) rtol =
        1e-13
    @test KC.keldysh_component(Dfull_kc) ≈ -2.0 * γ2 + KC.keldysh_component(Dreg_kc) rtol =
        1e-13

    Σρ = ΣR - ΣA
    Dρ_kc = im * (KC.advanced_component(Dreg_kc) - KC.retarded_component(Dreg_kc))
    DF_kc = -0.5 * KC.keldysh_component(Dreg_kc)
    @test DF_kc + 0.5im * Dρ_kc ≈ -TR * (ΣF + 0.5im * Σρ) * TA rtol = 1e-13
    @test DF_kc - 0.5im * Dρ_kc ≈
        -TR * (ΣF - 0.5im * Σρ) * TA - 2.0 * γ2 * (1.0 - abs2(TR) / abs2(u)) rtol = 1e-13

    # 2. 3D vacuum optical theorem (SupMat Eq. S61) evaluated directly through KC's
    #    evaluate_full_pair_response for purely dissipative scattering a = -i a'' (g = 0,
    #    γ₂ = 4π a'', 3D bubble Ω_R = k / (4π), Ω_A = -k / (4π), Ω_K = k / (2π)).
    a_pp = 2.5
    γ_vac = 4.0 * pi * a_pp
    for k in (0.2, 1.0, 3.7)
        ΩR_3d = complex(k / (4.0 * pi), 0.0)
        ΩA_3d = -ΩR_3d
        Dfull_vac = KC.evaluate_full_pair_response(0.0, γ_vac, ΩR_3d - ΩA_3d, ΩR_3d, ΩA_3d)
        Dfull_in = KC.evaluate_full_pair_response(0.0, γ_vac, 0.0im, ΩR_3d, ΩA_3d)

        # D_full^A = -i T^R, so σ_tot = Re(D_full^A) / k, σ_el = |D_full^A|² / (4π),
        # and the inelastic part from D_full^K(Ω_K = 0) gives σ_in = -Re(D_full^K) / (2k).
        DA = KC.advanced_component(Dfull_vac)
        σ_tot = real(DA) / k
        σ_el = abs2(DA) / (4.0 * pi)
        σ_in = -real(KC.keldysh_component(Dfull_in)) / (2.0 * k)
        @test σ_in > 0.0
        @test σ_el + σ_in ≈ σ_tot rtol = 1e-13
        @test σ_el / σ_in ≈ k * a_pp rtol = 1e-13
    end

    # 3. Large-γ₂ quantum Zeno 1/γ₂ scaling via KC's evaluate_full_pair_response.
    ΩR_z = complex(0.5, 0.0)
    ΩA_z = -ΩR_z
    γ_z1 = 1e4
    γ_z2 = 2e4
    Dfull_z1 = KC.evaluate_full_pair_response(0.0, γ_z1, 0.0im, ΩR_z, ΩA_z)
    Dfull_z2 = KC.evaluate_full_pair_response(0.0, γ_z2, 0.0im, ΩR_z, ΩA_z)
    DK_z1 = real(KC.keldysh_component(Dfull_z1))
    DK_z2 = real(KC.keldysh_component(Dfull_z2))
    @test DK_z1 < 0.0 && DK_z2 < 0.0
    @test DK_z1 ≈ -2.0 / (real(ΩR_z)^2 * γ_z1) rtol = 1e-3
    @test DK_z1 / DK_z2 ≈ 2.0 rtol = 1e-3
end

@testset "arXiv:2610.19083 SupMat: spin-1/2 composite response & Zeno rate" begin
    Γ2 = TwoPIEffectiveAction(_sm_spin_half_hs_lagrangian(), Val(2), Val(3))
    composite = @inferred KC.twopi_composite_fourier_self_energy(
        Γ2, sm_ψ_up, sm_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    wigner = @inferred KC.response_aware_wigner_transform(composite)
    kinetic = @inferred kinetic_expression(wigner)
    collision = @inferred off_shell_collision(kinetic)

    @test KC.statistics(collision) === Mixed
    @test KC.target_family(collision) == KC.promote_family(Mixed, sm_ψ_up)
    @test KC.response_family(collision) == KC.promote_family(Mixed, sm_χ)
    @test_throws ArgumentError spectral_dispersive(collision)

    # Outer ψ_↑ collision carries only physical ψ_↓ lines; nested pair polarization carries
    # only fermionic ψ_↑ and ψ_↓ lines (no χ statistical lines anywhere).
    for expr in
        (KC.collision_offset(collision), KC.collision_distribution_coefficient(collision))
        for (term, _) in expr
            line = only(KC.kinetic_lines(term))
            @test KC.name(line.family) === :sm_ψ_dn
        end
    end
    pol = KC.response_polarization(collision)
    for expr in
        (KC.keldysh_component(pol), KC.retarded_component(pol), KC.advanced_component(pol))
        for (term, _) in expr
            for line in KC.kinetic_lines(term)
                @test KC.name(line.family) in (:sm_ψ_up, :sm_ψ_dn)
            end
        end
    end

    # Pointwise zero-allocation check and weak-coupling O(ε²) scaling on KC's evaluators.
    fermi_prop = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
        ε = 0.5 * (p[1]^2 + p[2]^2) + 0.5
        Γ_p = 0.4
        GR = 1.0 / (ω - ε + im * 0.5 * Γ_p)
        A_sp = Γ_p / ((ω - ε)^2 + (0.5 * Γ_p)^2)
        F_fd = tanh(0.7 * ω / 2.0)
        return KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F_fd)
    end
    pol_integrand = @inferred KC.pair_polarization_integrand(pol, fermi_prop)
    @test (@allocated pol_integrand(((0.6, 0.2), (-0.3, 0.4)), (1.1, 0.7))) == 0

    pol_oracle = KC.PairPolarizationModel(ComplexF64) do P, Ω_pair
        return pol_integrand((P, (0.3, -0.4)), (Ω_pair, 0.7))
    end
    res_coll = @inferred KC.resummed_response_collision_integrand(
        collision, 0.8, 0.6, fermi_prop, pol_oracle
    )
    pt_p = ((0.5, 0.2), (-0.2, 0.5))
    pt_ω = (1.1, 0.8)
    @test isfinite(@inferred KC.collision_offset(res_coll)(pt_p, pt_ω))
    @test isfinite(@inferred KC.collision_distribution_coefficient(res_coll)(pt_p, pt_ω))
    @test (@allocated KC.collision_offset(res_coll)(pt_p, pt_ω)) == 0
    @test (@allocated KC.collision_distribution_coefficient(res_coll)(pt_p, pt_ω)) == 0

    # Weak-coupling O(ε²) expansion matches the leading SupMat D_reg^(2) series.
    ε1, ε2 = 1e-3, 5e-4
    res_w1 = KC.resummed_response_collision_integrand(
        collision, ε1 * 0.8, ε1 * 0.6, fermi_prop, pol_oracle
    )
    res_w2 = KC.resummed_response_collision_integrand(
        collision, ε2 * 0.8, ε2 * 0.6, fermi_prop, pol_oracle
    )
    @test KC.collision_offset(res_w1)(pt_p, pt_ω) / ε1^2 ≈
        KC.collision_offset(res_w2)(pt_p, pt_ω) / ε2^2 rtol = 1e-2
    @test KC.collision_distribution_coefficient(res_w1)(pt_p, pt_ω) / ε1^2 ≈
        KC.collision_distribution_coefficient(res_w2)(pt_p, pt_ω) / ε2^2 rtol = 1e-2

    # Frequency-integrated KC resummed_response_collision_integrand check:
    # For a causal pair-bubble closure Ω_R(Ω_pair) = c0 / (1 - i Ω_pair / Λ),
    # Ω_A = -conj(Ω_R), Ω_K = (Ω_R - Ω_A) + 4 c0 n0² / (1 + (Ω_pair / Λ)²), verify:
    # (a) exact vacuum stability (n0 = 0 => zero collision rate), and
    # (b) dilute spin-up loss rate -2 γ n0² + Im ∫ (dω_↓/2π)(offset + F_↑ dist)
    #     matches -2 γ_eff(γ) n0² with peak at γ = 1/c0 and Zeno suppression above 1/c0.
    grouped_coll = _sm_group_by_physical_momentum(collision)
    c0 = 0.25
    Γ0 = 1e-3
    half_Γ = 0.5 * Γ0
    Λ = 1000.0
    h_u = 0.4
    u_grid = -40.0:h_u:40.0
    t_nodes = Tuple(half_Γ * sinh(u) for u in u_grid)
    w_nodes = Tuple((h_u / (2.0 * pi)) * half_Γ * cosh(u) for u in u_grid)

    k_pt = (1.0, 0.5)
    q_pt = (-0.5, 1.0)
    ω_k = 0.5 * (k_pt[1]^2 + k_pt[2]^2)
    ε_q = 0.5 * (q_pt[1]^2 + q_pt[2]^2)

    function integrate_fermi_reg(γ::Float64, n0::Float64)
        F0 = 1.0 - 2.0 * n0
        prop = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
            ε = 0.5 * (p[1]^2 + p[2]^2)
            GR = 1.0 / (ω - ε + im * half_Γ)
            A_sp = Γ0 / ((ω - ε)^2 + half_Γ^2)
            return KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F0)
        end
        pol_m = KC.PairPolarizationModel(ComplexF64) do _, Ω_pair
            w_uv = Ω_pair / Λ
            ΩR = c0 / (1.0 - im * w_uv)
            ΩA = -conj(ΩR)
            ΩK = (ΩR - ΩA) + (4.0 * c0 * n0^2) / (1.0 + w_uv^2)
            return KC.ResummedPairResponseValue(ΩK, ΩR, ΩA)
        end
        res_groups = [
            (
                Float64(m_ψ[1]),
                Float64(m_ψ[2]),
                KC.resummed_response_collision_integrand(sub, 0.0, γ, prop, pol_m),
            ) for (m_ψ, sub) in grouped_coll
        ]
        acc = zero(ComplexF64)
        for j in eachindex(t_nodes)
            ω_q = ε_q + t_nodes[j]
            val = zero(ComplexF64)
            for (c1, c2, res) in res_groups
                l = ((q_pt[1] - c1 * k_pt[1]) / c2, (q_pt[2] - c1 * k_pt[2]) / c2)
                ω_l = (ω_q - c1 * ω_k) / c2
                val +=
                    KC.collision_offset(res)((k_pt, l), (ω_k, ω_l)) +
                    F0 * KC.collision_distribution_coefficient(res)((k_pt, l), (ω_k, ω_l))
            end
            acc += w_nodes[j] * val
        end
        return acc
    end

    # Vacuum stability: n0 = 0 gives zero collision rate even at strong coupling.
    vac_int = integrate_fermi_reg(4.0, 0.0)
    @test abs(vac_int) < 1e-8

    # Dilute loss rate across weak, peak (γ = 1/c0 = 4.0), and Zeno (γ = 12.0) regimes.
    n0 = 5e-4
    rates = Dict{Float64,Float64}()
    for γ_val in (0.1, 4.0, 12.0)
        reg_int = integrate_fermi_reg(γ_val, n0)
        @test abs(real(reg_int)) < 1e-5 * abs(imag(reg_int))
        total_rate = -2.0 * γ_val * n0^2 + imag(reg_int)
        Dfull = KC.evaluate_full_pair_response(
            0.0, γ_val, 0.0im, complex(c0, 0.0), complex(-c0, 0.0)
        )
        γ_eff = -real(KC.keldysh_component(Dfull)) / 2.0
        @test total_rate < 0.0
        @test total_rate ≈ -2.0 * γ_eff * n0^2 rtol = 2e-2
        rates[γ_val] = -total_rate
    end
    @test rates[4.0] > rates[0.1] > 0.0
    @test 0.0 < rates[12.0] < rates[4.0]
end

@testset "arXiv:2610.19083 SupMat: 3D breathing-mode stability via KC response" begin
    # Analytic 3D harmonic-trap breathing-mode closure in {r², r⋅p, p²} (m = ω_0 = T = 1)
    # for dilute spin-1/2 two-body loss ∂_t n_↑ = -2 γ_eff n_↑ n_↓, driven by KC's
    # evaluate_full_pair_response, FrequencyDependentProjectedOperator, and
    # solve_collective_mode_pole.
    A = 0.4
    M0 = A / (2.0 * pi)^1.5
    N = A
    G_3d = N .* [15.0 0.0 9.0; 0.0 3.0 0.0; 9.0 0.0 15.0]
    S_3d = N .* [0.0 6.0 0.0; -6.0 0.0 6.0; 0.0 -6.0 0.0]
    K1_3d = pi^1.5 * M0^2 .* [-15.0 0.0 -18.0; 0.0 -3.0 0.0; -18.0 0.0 -48.0]
    basis_3d = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))

    # Collisionless 3D monopole pole lies at Ω = 2 ω_0 with zero damping.
    free_poles = KC.collective_mode_poles(S_3d, G_3d)
    free_pole = free_poles[argmax(KC.mode_frequency.(free_poles))]
    @test KC.mode_frequency(free_pole) ≈ 2.0 rtol = 1e-13
    @test abs(KC.mode_damping(free_pole)) < 1e-13

    c0 = 0.25
    function solve_3d_resummed_pole(γ::Float64)
        Dfull = KC.evaluate_full_pair_response(
            0.0, γ, 0.0im, complex(c0, 0.0), complex(-c0, 0.0)
        )
        γ_eff = -real(KC.keldysh_component(Dfull)) / 2.0
        op = KC.FrequencyDependentProjectedOperator(basis_3d) do _
            return S_3d + γ_eff * K1_3d
        end
        return KC.solve_collective_mode_pole(op, G_3d, 2.0 - 1e-4im)
    end

    # Weak coupling matches exact 3D perturbative damping Γ_B^(1) = (13 / (16 √2)) γ M_0.
    p_weak = solve_3d_resummed_pole(1e-3)
    @test KC.is_stable_mode(p_weak)
    @test KC.mode_frequency(p_weak) ≈ 2.0 atol = 1e-4
    @test KC.mode_damping(p_weak) ≈ (13.0 / (16.0 * sqrt(2.0))) * 1e-3 * M0 rtol = 1e-3

    # Stable (Im(Ω) < 0) across peak (γ = 1/c0) and deep quantum Zeno (1/γ) regimes.
    p_peak = solve_3d_resummed_pole(1.0 / c0)
    p_zeno1 = solve_3d_resummed_pole(1e3)
    p_zeno2 = solve_3d_resummed_pole(2e3)
    for p in (p_peak, p_zeno1, p_zeno2)
        @test KC.is_stable_mode(p)
        @test imag(KC.complex_pole(p)) < 0.0
    end
    @test KC.mode_damping(p_peak) > KC.mode_damping(p_weak) > 0.0
    @test 0.0 < KC.mode_damping(p_zeno2) < KC.mode_damping(p_zeno1)
    @test KC.mode_damping(p_zeno1) < KC.mode_damping(p_peak)
    @test KC.mode_damping(p_zeno1) / KC.mode_damping(p_zeno2) ≈ 2.0 rtol = 2e-2
end
