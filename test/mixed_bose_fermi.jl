using KeldyshContraction, Test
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

    # Missing target on Mixed interaction throws clearly.
    @test_throws ArgumentError DressedPropagator(L_bf, Val(1), Val(3))

    # Certify 2PI SelfEnergy(Γ2, target) matches perturbative SelfEnergy(DressedPropagator(...; simplify=false))
    # for BOTH bosonic target φ (+i derivative factor) and fermionic target ψ (-i derivative factor)!
    Σ_φ_raw = SelfEnergy(DressedPropagator(L_bf, Val(1), Val(3); target=mbf_φ, simplify=false))
    Σ_ψ_raw = SelfEnergy(DressedPropagator(L_bf, Val(1), Val(3); target=mbf_ψ, simplify=false))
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
    forward = (1 // 2) * (ψu1 * ψd2 + ψu2 * ψd1) * bar(χc) +
              (1 // 2) * (ψu1 * ψd1 + ψu2 * ψd2) * bar(χq)
    backward = (1 // 2) * (bar(ψd1) * bar(ψu2) + bar(ψd2) * bar(ψu1)) * χc +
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
end
