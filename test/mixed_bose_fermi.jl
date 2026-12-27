using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian, ChargedInteractionLagrangian
using KeldyshContraction: kinetic_expression, off_shell_collision
using SymbolicUtils: arguments
import KeldyshContraction as KC

@qfields mbf_ψ::Fermion mbf_ψ_up::Fermion mbf_ψ_dn::Fermion mbf_φ::Boson mbf_χ::Boson

@testset "Mixed Bose-Fermi field algebra and rendering" begin
    ψ1 = mbf_ψ[One]
    ψ2 = mbf_ψ[Two]
    φc = mbf_φ[Classical]
    φq = mbf_φ[Quantum]

    # Bosons commute with fermions; fermions anticommute with fermions.
    @test ψ1 * φc == φc * ψ1
    @test (ψ1 * φc) isa KC.QMul{Int,Mixed}
    @test (ψ1 * ψ2) * φc == -(ψ2 * ψ1) * φc
    @test ψ1 * (φc * ψ2) == -(ψ2 * φc) * ψ1

    # Grassmann nilpotency applies to fermionic fields, not bosonic fields.
    @test iszero((ψ1 * φc) * ψ1)
    @test !iszero((ψ1 * φc) * φc)
    @test length((ψ1 * φc * φc).args_nc) == 3

    # Cross-statistics QAdd promotion and bar conjugation.
    sum_expr = ψ1 * bar(ψ1) + φc * bar(φc)
    @test sum_expr isa KC.QAdd{Int,Mixed}
    @test length(sum_expr.arguments) == 2
    @test bar(ψ1 * φc) == bar(ψ1) * bar(φc)

    # Plain, LaTeX, and Typst rendering of Mixed products.
    prod_expr = ψ1 * bar(φq)
    @test !isempty(sprint(show, prod_expr))
    @test occursin("1", KC.latex_string(prod_expr))
    @test occursin("P", KC.latex_string(prod_expr))
    @test occursin("^1", KC.typst_string(prod_expr))
    @test occursin("^P", KC.typst_string(prod_expr))

    # Individual field families must be Boson or Fermion; Mixed is produced by promotion.
    @test_throws ArgumentError FieldFamily{Mixed}(:x)
end

@testset "Yukawa Bose-Fermi InteractionLagrangian: DressedPropagator, SelfEnergy & 2PI" begin
    # U(1)-conserving Bose-Fermi Keldysh density-density interaction (n_ψ+ n_φ+ - n_ψ- n_φ-):
    #   L ∝ (bar(ψ)_1 ψ_2 + bar(ψ)_2 ψ_1)(bar(φ)_c φ_q + bar(φ)_q φ_c)
    #     + (bar(ψ)_1 ψ_1 + bar(ψ)_2 ψ_2)(bar(φ)_c φ_c + bar(φ)_q φ_q)
    ψ1, ψ2 = mbf_ψ[One], mbf_ψ[Two]
    φc, φq = mbf_φ[Classical], mbf_φ[Quantum]
    L_bf = InteractionLagrangian(
        (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(φc) * φq + bar(φq) * φc) +
        (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(φc) * φc + bar(φq) * φq),
        :g,
    )
    @test KC.statistics(L_bf) === Mixed

    # First-order Hartree self-energy for both fermionic target ψ and bosonic target φ.
    G_ψ = DressedPropagator(L_bf, Val(1), Val(3); target=mbf_ψ)
    Σ_ψ = SelfEnergy(G_ψ)
    @test !isempty(KC.retarded_component(Σ_ψ))
    @test !isempty(KC.advanced_component(Σ_ψ))
    @test size(KC.matrix(G_ψ)) == (2, 2)
    @test size(KC.matrix(Σ_ψ)) == (2, 2)
    # Fermionic target has upper-triangular LO matrix [[R, K], [0, A]].
    @test isempty(KC.matrix(G_ψ)[2, 1])
    @test isempty(KC.matrix(Σ_ψ)[2, 1])

    G_φ = DressedPropagator(L_bf, Val(1), Val(3); target=mbf_φ)
    Σ_φ = SelfEnergy(G_φ)
    @test !isempty(KC.retarded_component(Σ_φ))
    @test !isempty(KC.advanced_component(Σ_φ))
    # Bosonic target has Keldysh matrix [[K, R], [A, 0]] and [[0, A], [R, K]].
    @test isempty(KC.matrix(G_φ)[2, 2])
    @test isempty(KC.matrix(Σ_φ)[1, 1])

    # Direct SelfEnergy(L, ...) and Fourier SelfEnergy(fourier_transform(G)) paths.
    Σ_ψ_direct = SelfEnergy(L_bf, Val(1), Val(3); target=mbf_ψ)
    Σ_φ_direct = SelfEnergy(L_bf, Val(1), Val(3); target=mbf_φ)
    @test KC.retarded_component(Σ_ψ_direct) == KC.retarded_component(Σ_ψ)
    @test KC.advanced_component(Σ_ψ_direct) == KC.advanced_component(Σ_ψ)
    @test KC.retarded_component(Σ_φ_direct) == KC.retarded_component(Σ_φ)
    @test KC.advanced_component(Σ_φ_direct) == KC.advanced_component(Σ_φ)

    GF_ψ = fourier_transform(G_ψ)
    ΣF_ψ = SelfEnergy(GF_ψ)
    @test size(KC.matrix(GF_ψ)) == (2, 2) && isempty(KC.matrix(GF_ψ)[2, 1])
    @test size(KC.matrix(ΣF_ψ)) == (2, 2) && isempty(KC.matrix(ΣF_ψ)[2, 1])
    GF_φ = fourier_transform(G_φ)
    ΣF_φ = SelfEnergy(GF_φ)
    @test size(KC.matrix(GF_φ)) == (2, 2) && isempty(KC.matrix(GF_φ)[2, 2])
    @test size(KC.matrix(ΣF_φ)) == (2, 2) && isempty(KC.matrix(ΣF_φ)[1, 1])

    # Missing target on Mixed interaction throws clearly.
    @test_throws ArgumentError DressedPropagator(L_bf, Val(1), Val(3))

    # Certify 2PI SelfEnergy(Γ2, target) matches perturbative SelfEnergy(DressedPropagator(...; simplify=false))
    # for BOTH bosonic target φ (+i derivative factor) and fermionic target ψ (-i derivative factor)!
    Σ_φ_raw = SelfEnergy(
        DressedPropagator(L_bf, Val(1), Val(3); target=mbf_φ, simplify=false)
    )
    Σ_ψ_raw = SelfEnergy(
        DressedPropagator(L_bf, Val(1), Val(3); target=mbf_ψ, simplify=false)
    )
    Γ2_bf = TwoPIEffectiveAction(L_bf, Val(1), Val(2))
    @test !isempty(KC.twopi_terms(Γ2_bf))
    Σ_φ_2pi = SelfEnergy(Γ2_bf, mbf_φ)
    Σ_ψ_2pi = SelfEnergy(Γ2_bf, mbf_ψ)
    @test KC.retarded_component(Σ_φ_2pi) == KC.retarded_component(Σ_φ_raw)
    @test KC.advanced_component(Σ_φ_2pi) == KC.advanced_component(Σ_φ_raw)
    @test KC.keldysh_component(Σ_φ_2pi) == KC.keldysh_component(Σ_φ_raw)
    @test KC.retarded_component(Σ_ψ_2pi) == KC.retarded_component(Σ_ψ_raw)
    @test KC.advanced_component(Σ_ψ_2pi) == KC.advanced_component(Σ_ψ_raw)
    @test KC.keldysh_component(Σ_ψ_2pi) == KC.keldysh_component(Σ_ψ_raw)

    # Direct twopi_fourier_self_energy parity for both bosonic (φ) and fermionic (ψ) targets.
    ΣF_φ_raw = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_bf, Val(1), Val(3); target=mbf_φ, simplify=false)
        ),
    )
    ΣF_ψ_raw = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_bf, Val(1), Val(3); target=mbf_ψ, simplify=false)
        ),
    )
    ΣF_φ_2pi = KC.twopi_fourier_self_energy(Γ2_bf, mbf_φ)
    ΣF_ψ_2pi = KC.twopi_fourier_self_energy(Γ2_bf, mbf_ψ)
    @test KC.retarded_component(ΣF_φ_2pi) == KC.retarded_component(ΣF_φ_raw)
    @test KC.advanced_component(ΣF_φ_2pi) == KC.advanced_component(ΣF_φ_raw)
    @test KC.keldysh_component(ΣF_φ_2pi) == KC.keldysh_component(ΣF_φ_raw)
    @test KC.retarded_component(ΣF_ψ_2pi) == KC.retarded_component(ΣF_ψ_raw)
    @test KC.advanced_component(ΣF_ψ_2pi) == KC.advanced_component(ΣF_ψ_raw)
    @test KC.keldysh_component(ΣF_ψ_2pi) == KC.keldysh_component(ΣF_ψ_raw)
end

@testset "Spin-1/2 Fermion + Boson HS pairing vertex (arXiv:2610.19083)" begin
    ψu1, ψu2 = mbf_ψ_up[One], mbf_ψ_up[Two]
    ψd1, ψd2 = mbf_ψ_dn[One], mbf_ψ_dn[Two]
    χc, χq = mbf_χ[Classical], mbf_χ[Quantum]

    # Larkin-Ovchinnikov pairing vertex:
    #   (ψ_{↑+} ψ_{↓+} bar(χ_+) - ψ_{↑-} ψ_{↓-} bar(χ_-))
    #   ∝ (ψ_{↑1} ψ_{↓2} + ψ_{↑2} ψ_{↓1}) bar(χ_c) + (ψ_{↑1} ψ_{↓1} + ψ_{↑2} ψ_{↓2}) bar(χ_q)
    #   plus conjugate (bar(ψ)_{↓1} bar(ψ)_{↑2} + bar(ψ)_{↓2} bar(ψ)_{↑1}) χ_c
    #   + (bar(ψ)_{↓1} bar(ψ)_{↑1} + bar(ψ)_{↓2} bar(ψ)_{↑2}) χ_q.
    forward =
        (1 // 2) * (ψu1 * ψd2 + ψu2 * ψd1) * bar(χc) +
        (1 // 2) * (ψu1 * ψd1 + ψu2 * ψd2) * bar(χq)
    backward =
        (1 // 2) * (bar(ψd1) * bar(ψu2) + bar(ψd2) * bar(ψu1)) * χc +
        (1 // 2) * (bar(ψd1) * bar(ψu1) + bar(ψd2) * bar(ψu2)) * χq

    L_hs = ChargedInteractionLagrangian(
        -im * (forward + backward), mbf_ψ_up => 1, mbf_ψ_dn => 1, mbf_χ => 2; parameter=:h
    )
    @test KC.statistics(L_hs) === Mixed
    @test KC.field_charge(L_hs, mbf_ψ_up) == 1
    @test KC.field_charge(L_hs, mbf_ψ_dn) == 1
    @test KC.field_charge(L_hs, mbf_χ) == 2

    Γ2 = TwoPIEffectiveAction(L_hs, Val(2), Val(3))
    @test !isempty(KC.twopi_terms(Γ2))

    # Both fermionic self-energy Σ_ψ↑ (1 fermion line + 1 boson line) and bosonic pair
    # polarization Σ_χ (2 fermion lines) are generated with all physical RAK components.
    Σ_ψu = SelfEnergy(Γ2, mbf_ψ_up)
    Σ_χ = SelfEnergy(Γ2, mbf_χ)
    @test !isempty(KC.keldysh_component(Σ_ψu))
    @test !isempty(KC.retarded_component(Σ_ψu))
    @test !isempty(KC.advanced_component(Σ_ψu))
    @test !isempty(KC.keldysh_component(Σ_χ))
    @test !isempty(KC.retarded_component(Σ_χ))
    @test !isempty(KC.advanced_component(Σ_χ))

    # Certify second-order particle-particle vs particle-hole Grassmann signs:
    # 1. Pairing (particle-particle) bubble has two parallel fermion lines (no closed loop),
    #    so the retarded pair polarization matches the identical bosonic pairing bubble (+1).
    @qfields mbf_b_up::Boson mbf_b_dn::Boson
    buc, buq = mbf_b_up[Classical], mbf_b_up[Quantum]
    bdc, bdq = mbf_b_dn[Classical], mbf_b_dn[Quantum]
    b_fwd =
        (1 // 2) * (buc * bdq + buq * bdc) * bar(χc) +
        (1 // 2) * (buc * bdc + buq * bdq) * bar(χq)
    L_hs_boson = ChargedInteractionLagrangian(
        -im * (b_fwd + bar(b_fwd)), mbf_b_up => 1, mbf_b_dn => 1, mbf_χ => 2; parameter=:h
    )
    Γ2_boson = TwoPIEffectiveAction(L_hs_boson, Val(2), Val(3))
    Σ_χ_boson = SelfEnergy(Γ2_boson, mbf_χ)
    fermion_R_sum = sum(values(KC.retarded_component(Σ_χ).diagrams))
    boson_R_sum = sum(values(KC.retarded_component(Σ_χ_boson).diagrams))
    @test fermion_R_sum == -1 // 2 * im
    @test fermion_R_sum == boson_R_sum

    # 2. Particle-hole (density) bubble has a closed fermion loop, contributing an extra -1
    #    relative to the identical bosonic particle-hole bubble.
    ph_fermion = ChargedInteractionLagrangian(
        -im * (
            (1 // 2) * (bar(ψu1) * ψu2 + bar(ψu2) * ψu1) * (χq + bar(χq)) +
            (1 // 2) * (bar(ψu1) * ψu1 + bar(ψu2) * ψu2) * (χc + bar(χc))
        ),
        mbf_ψ_up => 1,
        mbf_χ => 0;
        parameter=:h,
    )
    ph_boson = ChargedInteractionLagrangian(
        -im * (
            (1 // 2) * (bar(buc) * buq + bar(buq) * buc) * (χc + bar(χc)) +
            (1 // 2) * (bar(buc) * buc + bar(buq) * buq) * (χq + bar(χq))
        ),
        mbf_b_up => 1,
        mbf_χ => 0;
        parameter=:h,
    )
    Σ_ph_f = SelfEnergy(TwoPIEffectiveAction(ph_fermion, Val(2), Val(3)), mbf_χ)
    Σ_ph_b = SelfEnergy(TwoPIEffectiveAction(ph_boson, Val(2), Val(3)), mbf_χ)
    ph_f_sum = sum(values(KC.retarded_component(Σ_ph_f).diagrams))
    ph_b_sum = sum(values(KC.retarded_component(Σ_ph_b).diagrams))
    @test !iszero(ph_f_sum)
    @test ph_f_sum == -ph_b_sum

    # 3. Full end-to-end Mixed 2PI -> composite Fourier -> response-aware Wigner ->
    #    off-shell collision -> zero-allocation resummed evaluator for spin-1/2 fermions!
    composite = KC.twopi_composite_fourier_self_energy(
        Γ2, mbf_ψ_up, mbf_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    @test KC.statistics(composite) === Mixed
    wigner_resp = KC.response_aware_wigner_transform(composite)
    kinetic_resp = kinetic_expression(wigner_resp)
    collision_resp = off_shell_collision(kinetic_resp)
    @test KC.statistics(collision_resp) === Mixed

    # Swapping arguments (fermionic response family) is rejected cleanly.
    @test_throws ArgumentError KC.twopi_composite_fourier_self_energy(Γ2, mbf_χ, mbf_ψ_up)

    # Spin-resolved Fermi-Dirac Lorentzian propagator model: F_F(ω) = tanh(β ω / 2).
    # Distinct shifts for ψ_↑ vs ψ_↓ verify multi-component routing.
    β_fd = 0.7
    fermi_prop = KC.PhysicalPropagatorModel(ComplexF64, Float64) do fam, p, ω
        shift = KC.name(fam) === :mbf_ψ_up ? 0.5 : 0.9
        ε = (p[1]^2 + p[2]^2) / 2.0 + shift
        Γ0 = 0.4
        GR = 1.0 / (ω - ε + im * Γ0 / 2.0)
        A_sp = Γ0 / ((ω - ε)^2 + (Γ0 / 2.0)^2)
        F_fd = tanh(β_fd * ω / 2.0)
        KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F_fd)
    end
    pol_integrand = @inferred KC.pair_polarization_integrand(
        KC.response_polarization(collision_resp), fermi_prop
    )
    Ω_pt = @inferred pol_integrand(((0.6, 0.2), (-0.3, 0.4)), (1.1, 0.7))
    @test Ω_pt isa KC.ResummedPairResponseValue{ComplexF64}
    @test (@allocated pol_integrand(((0.6, 0.2), (-0.3, 0.4)), (1.1, 0.7))) == 0

    pol_model = KC.PairPolarizationModel(ComplexF64) do P, Ω_pair
        pol_integrand((P, (0.3, -0.4)), (Ω_pair, 0.7))
    end
    res_coll = @inferred KC.resummed_response_collision_integrand(
        collision_resp, 0.8, 0.6, fermi_prop, pol_model
    )
    @test res_coll isa KC.ResummedResponseCollisionIntegrand{Mixed}
    off_fn = KC.collision_offset(res_coll)
    dist_fn = KC.collision_distribution_coefficient(res_coll)
    pt_p = ((0.5, 0.2), (-0.2, 0.5))
    pt_ω = (1.1, 0.8)
    off_val = @inferred off_fn(pt_p, pt_ω)
    dist_val = @inferred dist_fn(pt_p, pt_ω)
    @test isfinite(off_val) && !iszero(off_val)
    @test isfinite(dist_val) && !iszero(dist_val)
    @test (@allocated off_fn(pt_p, pt_ω)) == 0
    @test (@allocated dist_fn(pt_p, pt_ω)) == 0

    # Weak-coupling O(ε²) scaling check: at (ε g, ε γ) with ε ≪ 1, D_reg ~ O(ε²).
    res_w1 = KC.resummed_response_collision_integrand(
        collision_resp, 1e-2 * 0.8, 1e-2 * 0.6, fermi_prop, pol_model
    )
    res_w2 = KC.resummed_response_collision_integrand(
        collision_resp, 1e-3 * 0.8, 1e-3 * 0.6, fermi_prop, pol_model
    )
    @test KC.collision_offset(res_w1)(pt_p, pt_ω) /
          KC.collision_offset(res_w2)(pt_p, pt_ω) ≈ 100.0 rtol = 1e-2
    @test KC.collision_distribution_coefficient(res_w1)(pt_p, pt_ω) /
          KC.collision_distribution_coefficient(res_w2)(pt_p, pt_ω) ≈ 100.0 rtol = 1e-2

    # Exact analytical oracle check for both offset and distribution_coefficient:
    # With basis (k, P) = (pt_p[1], pt_p[2]) and (ω, Ω) = (pt_ω[1], pt_ω[2]), the routed
    # spin-down propagator lives at (P - k, Ω - ω) and the pair response at (P, Ω):
    #   offset = -(i/4) D_reg^K A_↓ F_↓ + (1/4) (D_reg^R G^A_↓ + D_reg^A G^R_↓)
    #   dist   = -(i/4) A_↓ (D_reg^K - (D_reg^R - D_reg^A) F_↓)
    Ω_ref = pol_integrand((pt_p[2], (0.3, -0.4)), (pt_ω[2], 0.7))
    Dreg_ref = KC.evaluate_resummed_pair_response(0.8, 0.6, Ω_ref)
    q_dn = (pt_p[2][1] - pt_p[1][1], pt_p[2][2] - pt_p[1][2])
    ω_dn = pt_ω[2] - pt_ω[1]
    ε_dn = (q_dn[1]^2 + q_dn[2]^2) / 2.0 + 0.9
    GR_dn = 1.0 / (ω_dn - ε_dn + im * 0.2)
    GA_dn = conj(GR_dn)
    A_dn = 0.4 / ((ω_dn - ε_dn)^2 + 0.04)
    F_dn = tanh(β_fd * ω_dn / 2.0)
    off_expected =
        -(im / 4.0) * KC.keldysh_component(Dreg_ref) * A_dn * F_dn +
        (1.0 / 4.0) *
        (KC.retarded_component(Dreg_ref) * GA_dn + KC.advanced_component(Dreg_ref) * GR_dn)
    dist_expected =
        -(im / 4.0) *
        A_dn *
        (
            KC.keldysh_component(Dreg_ref) -
            (KC.retarded_component(Dreg_ref) - KC.advanced_component(Dreg_ref)) * F_dn
        )
    @test off_val ≈ off_expected rtol = 1e-13
    @test dist_val ≈ dist_expected rtol = 1e-13
end

@testset "Mixed LagrangianSum target_family and DressedPropagator" begin
    ψ1, ψ2 = mbf_ψ[One], mbf_ψ[Two]
    φc, φq = mbf_φ[Classical], mbf_φ[Quantum]

    L_bf1 = InteractionLagrangian(
        (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(φc) * φq + bar(φq) * φc) +
        (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(φc) * φc + bar(φq) * φq),
        :g1,
    )
    L_bf2 = InteractionLagrangian(
        (1 // 2) * (
            (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(φc) * φq + bar(φq) * φc) -
            (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(φc) * φc + bar(φq) * φq)
        ),
        :g2,
    )
    Ls = L_bf1 + L_bf2
    @test Ls isa KC.LagrangianSum{Rational{Int},Mixed}

    @test @inferred(KC.target_family(Ls, mbf_ψ)) == KC.promote_family(Mixed, mbf_ψ)
    @test @inferred(KC.target_family(Ls, mbf_φ)) == KC.promote_family(Mixed, mbf_φ)
    @test @inferred(KC.target_family(Ls, KC.promote_family(Mixed, mbf_ψ))) ==
        KC.promote_family(Mixed, mbf_ψ)
    @test_throws ArgumentError KC.target_family(Ls, mbf_χ)
    @test_throws ArgumentError KC.target_family(Ls, KC.promote_family(Mixed, mbf_χ))

    Gsum_ψ = DressedPropagator(Ls, Val(1), Val(3); target=mbf_ψ, simplify=false)
    Gsum_φ = DressedPropagator(Ls, Val(1), Val(3); target=mbf_φ, simplify=false)
    @test Gsum_ψ[:g1] ==
        DressedPropagator(L_bf1, Val(1), Val(3); target=mbf_ψ, simplify=false)
    @test Gsum_ψ[:g2] ==
        DressedPropagator(L_bf2, Val(1), Val(3); target=mbf_ψ, simplify=false)
    @test Gsum_φ[:g1] ==
        DressedPropagator(L_bf1, Val(1), Val(3); target=mbf_φ, simplify=false)
    @test Gsum_φ[:g2] ==
        DressedPropagator(L_bf2, Val(1), Val(3); target=mbf_φ, simplify=false)

    @test_throws ArgumentError DressedPropagator(Ls, Val(1), Val(3))
    @test_throws ArgumentError DressedPropagator(Ls, Val(1), Val(3); target=mbf_χ)
end
