using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using SymbolicUtils: @syms
import KeldyshContraction as KC

@testset "BackgroundField and BackgroundPolynomial algebra" begin
    φc = KC.BackgroundField(:φ, Classical)
    φq = KC.BackgroundField(:φ, Quantum)
    φr = KC.BackgroundField(:ϕ, Classical; is_real=true)

    @test bar(φc) == conj(φc)
    @test bar(φc) != φc
    @test bar(bar(φc)) == φc
    @test bar(φr) == φr
    @test conj(φr) == φr

    @syms χ_sym
    χc = KC.BackgroundField(χ_sym, Classical)
    @test χc == KC.BackgroundField(:χ_sym, Classical)

    p = (1 // 2) * φc^2 * bar(φq) + 3 * im * φc * bar(φc)
    @test p isa KC.BackgroundPolynomial{KC.ComplexRationals}
    @test !iszero(p)
    @test iszero(p - p)
    @test conj(φc * bar(φq)) == bar(φc) * φq
    @test conj(im * φc) == -im * bar(φc)

    dp = @inferred KC.differentiate_background(p, bar(φq))
    @test dp == (1 // 2) * φc^2
    @test KC.differentiate_background(φc^3, φc) == 3 * φc^2
    @test iszero(KC.differentiate_background(p, φq))

    p_phys = @inferred KC.set_quantum_background_zero(p)
    @test p_phys == 3 * im * φc * bar(φc)

    p_sub = @inferred KC.substitute_background(dp, φc => 2)
    @test p_sub == convert(KC.BackgroundPolynomial{KC.ComplexRationals}, 2)

    # Atomic differentiation and zero-division edge cases
    @test @inferred(KC.differentiate_background(φc, φc)) ==
        one(KC.BackgroundPolynomial{Int})
    @test iszero(@inferred(KC.differentiate_background(φc, φq)))
    z = zero(KC.BackgroundPolynomial{Int})
    @test_throws DivideError z / z
    @test_throws DivideError z // z
    @test_throws DivideError inv(z)

    # Number interface: real, imag, isreal on BackgroundPolynomial
    p_c = KC.BackgroundPolynomial(φc)
    p_r = KC.BackgroundPolynomial(φr)
    p_abs2 = φc * bar(φc)
    @test !isreal(p_c)
    @test isreal(p_r)
    @test isreal(p_abs2)
    @test isreal(z)
    @test isreal(KC.BackgroundPolynomial{Int}(3))
    @test !isreal(KC.BackgroundPolynomial{Complex{Int}}(3im))

    re_c = @inferred real(p_c)
    im_c = @inferred imag(p_c)
    @test re_c isa KC.BackgroundPolynomial{Rational{Int}}
    @test im_c isa KC.BackgroundPolynomial{KC.ComplexRationals}
    @test re_c == (1 // 2) * (φc + bar(φc))
    @test im_c == (-im // 2) * (φc - bar(φc))
    @test isreal(re_c)
    @test isreal(im_c)
    @test re_c + im * im_c == p_c

    @test @inferred(real(p_r)) == p_r
    @test iszero(@inferred(imag(p_r)))
    @test @inferred(real(im * p_r)) == zero(KC.BackgroundPolynomial{KC.ComplexRationals})
    @test @inferred(imag(im * p_r)) == p_r

    re_p = @inferred real(p)
    im_p = @inferred imag(p)
    @test isreal(re_p)
    @test isreal(im_p)
    @test re_p + im * im_p == p
    @test real(conj(p)) == re_p
    @test imag(conj(p)) == -im_p
    @test iszero(@inferred(real(z)))
    @test iszero(@inferred(imag(z)))
    @test real(typeof(p_c)) === typeof(re_c)
    p_f = 1.5 * φc + 0.5im * bar(φc)
    @test @inferred(real(p_f)) isa KC.BackgroundPolynomial{ComplexF64}
    @test @inferred(imag(p_f)) isa KC.BackgroundPolynomial{ComplexF64}
    @test real(p_f) + im * imag(p_f) == p_f
end

@qfields real_φ::Boson

@testset "Real scalar φ^4 shift, 1-point EOM, and 2PI self-energy" begin
    c, q = real_φ[Classical], real_φ[Quantum]
    # -(1/4!)(φ_+^4 - φ_-^4) = -(1/12)(φ_c^3 φ_q + φ_c φ_q^3)
    L_real_expr = -(1 // 12) * (c^3 * q + c * q^3)
    shifted = @inferred KC.shift_field(L_real_expr, real_φ => :φ; is_real=true)

    φc = KC.BackgroundField(:φ, Classical; is_real=true)
    φq = KC.BackgroundField(:φ, Quantum; is_real=true)

    # L_0(φ_c, φ_q)
    L0 = @inferred KC.classical_lagrangian(shifted)
    @test L0 == -(1 // 12) * (φc^3 * φq + φc * φq^3)

    # Fluctuation sectors at φ_q = 0
    L1 = KC.fluctuation_sector(shifted, 1; physical_background=true)
    L2 = KC.fluctuation_sector(shifted, 2; physical_background=true)
    L3 = KC.fluctuation_sector(shifted, 3; physical_background=true)
    L4 = KC.fluctuation_sector(shifted, 4; physical_background=true)

    @test only(KC.terms(L1)) == (-(1 // 12) * φc^3) * q
    # Mass shift: -(1/4) φ_c^2 δφ_c δφ_q  (= -(λ φ_0^2 / 2) δφ_c δφ_q for φ_c = √2 φ_0)
    @test only(KC.terms(L2)) == (-(1 // 4) * φc^2) * c * q
    # Cubic: -(1/4) φ_c δφ_c^2 δφ_q - (1/12) φ_c δφ_q^3
    @test Set(KC.terms(L3)) ==
        Set(KC.terms((-(1 // 4) * φc) * c^2 * q + (-(1 // 12) * φc) * q^3))
    # Quartic: unchanged
    @test Set(KC.terms(L4)) == Set(KC.terms(convert(typeof(L4), L_real_expr)))

    # 1-point EOM: ∂L/∂φ_q |_{φ_q = 0} -> tree -(1/12) φ_c^3, 1-loop tadpole -(i/4) φ_c G^K
    eom = @inferred KC.one_point_eom(shifted, φq; parameter=:λ)
    @test KC.parameters(eom) == KC.parameter_monomial(:λ)
    @test KC.tree_level_eom(eom) == -(1 // 12) * φc^3

    tadpoles = KC.tadpole_terms(eom)
    @test length(tadpoles) == 1
    tad_key, tad_coeff = only(tadpoles)
    @test tad_key.edgetype === KC.PropagatorType.Keldysh
    @test tad_key.kind === KC.TadpoleKind.Anomalous
    @test tad_coeff == -(im // 4) * φc
    # Exact 3:1 ratio between 1-loop tadpole (λ φ G / 2) and tree term (λ φ^3 / 6)
    @test tad_coeff * φc^2 == 3 * im * KC.tree_level_eom(eom)

    # Paired-orientation real-background 2PI Beliaev/sunset self-energy
    paired_expr = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L_paired = InteractionLagrangian(paired_expr, :λ)
    L_paired_shifted = @inferred KC.shift_field(L_paired, real_φ => :φ; is_real=true)

    L3_paired = KC.fluctuation_sector(L_paired_shifted, 3; physical_background=true)
    Γ2_cubic = @inferred TwoPIEffectiveAction(L3_paired, Val(2), Val(3))
    Σ_beliaev = @inferred SelfEnergy(Γ2_cubic, real_φ)
    @test !iszero(KC.retarded_component(Σ_beliaev))
    @test !iszero(KC.advanced_component(Σ_beliaev))
    @test !iszero(KC.keldysh_component(Σ_beliaev))
    @test all(
        coeff -> iszero(KC.differentiate_background(coeff, φq)),
        values(KC.retarded_component(Σ_beliaev).diagrams),
    )
    @test all(
        coeff ->
            !iszero(
                KC.differentiate_background(KC.differentiate_background(coeff, φc), φc)
            ),
        values(KC.retarded_component(Σ_beliaev).diagrams),
    )

    L4_paired = KC.fluctuation_sector(L_paired_shifted, 4; physical_background=true)
    Γ2_quartic = @inferred TwoPIEffectiveAction(L4_paired, Val(2), Val(4))
    Σ_sunset = @inferred SelfEnergy(Γ2_quartic, real_φ)
    @test !iszero(KC.retarded_component(Σ_sunset))
    @test !iszero(KC.keldysh_component(Σ_sunset))
end

@qfields bec_ψ::Boson

@testset "Complex bosonic BEC: Gross-Pitaevskii, HFP, Bogoliubov, and Beliaev-Landau 2PI" begin
    c, q = bec_ψ[Classical], bec_ψ[Quantum]
    # -(g/2)(|ψ_+|^4 - |ψ_-|^4) in Keldysh (cl, q) basis
    L_bec_expr = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L_bec = InteractionLagrangian(L_bec_expr, :g)
    L_shifted = @inferred KC.shift_field(L_bec, bec_ψ => :φ)

    φc = KC.BackgroundField(:φ, Classical)
    φq = KC.BackgroundField(:φ, Quantum)

    # 1. Tree-level Gross-Pitaevskii + 1-loop Hartree-Fock-Popov 1-point EOM
    eom = @inferred KC.one_point_eom(L_shifted, bar(φq))
    @test KC.parameters(eom) == KC.parameter_monomial(:g)

    # Tree-level GP: -(1/2) |φ_c|^2 φ_c  (= -√2 |φ_0|^2 φ_0 for φ_c = √2 φ_0)
    @test KC.tree_level_eom(eom) == -(1 // 2) * φc^2 * bar(φc)

    # 1-loop HFP: normal density -i φ_c G^K(x,x) and anomalous pairing -(i/2) bar(φ_c) F^K(x,x)
    tadpoles = KC.tadpole_terms(eom)
    @test length(tadpoles) == 2

    normal_entries = [(k, v) for (k, v) in tadpoles if k.kind === KC.TadpoleKind.Normal]
    anom_entries = [(k, v) for (k, v) in tadpoles if k.kind === KC.TadpoleKind.Anomalous]
    @test length(normal_entries) == 1
    @test length(anom_entries) == 1

    normal_key, normal_coeff = only(normal_entries)
    anom_key, anom_coeff = only(anom_entries)
    @test normal_key.edgetype === KC.PropagatorType.Keldysh
    @test anom_key.edgetype === KC.PropagatorType.Keldysh
    @test normal_coeff == -im * φc
    @test anom_coeff == -(im // 2) * bar(φc)
    # Exact 2:1 Hartree-Fock-Popov ratio (2 g n_nc φ + g m_anom φ^*)
    @test normal_coeff * bar(φc) == 2 * anom_coeff * φc

    # 2. Bogoliubov quadratic sector L_2 at φ_q = 0
    L2_phys = KC.fluctuation_sector(L_shifted, 2; physical_background=true)
    expected_L2 = KC.collect_qadd_terms(
        (-φc * bar(φc)) * (c * bar(q) + bar(c) * q) +
        (-(1 // 2) * φc^2) * bar(c) * bar(q) +
        (-(1 // 2) * bar(φc)^2) * c * q,
    )
    @test Set(KC.terms(L2_phys.lagrangian)) == Set(KC.terms(expected_L2))

    # 3. Beliaev-Landau cubic 2PI effective action and self-energy (Σ_BL ∝ |φ_c|^2 G G)
    L3_phys = KC.fluctuation_sector(L_shifted, 3; physical_background=true)
    Γ2_BL = @inferred TwoPIEffectiveAction(L3_phys, Val(2), Val(3))
    @test !iszero(Γ2_BL)
    @test KC.order(Γ2_BL) == 2
    @test KC.parameters(Γ2_BL) == KC.parameter_monomial(:g)^2

    Σ_BL = @inferred SelfEnergy(Γ2_BL, bec_ψ)
    @test !iszero(KC.retarded_component(Σ_BL))
    @test !iszero(KC.advanced_component(Σ_BL))
    @test !iszero(KC.keldysh_component(Σ_BL))

    # Exact diagram counts and coefficients of the Beliaev-Landau self-energy
    abs2_φc = φc * bar(φc)
    @test length(KC.retarded_component(Σ_BL)) == 3
    @test length(KC.advanced_component(Σ_BL)) == 3
    @test length(KC.keldysh_component(Σ_BL)) == 6

    ret_vals = sort(
        [last(only(v.terms)) for v in values(KC.retarded_component(Σ_BL).diagrams)];
        by=x -> (real(x), imag(x)),
    )
    adv_vals = sort(
        [last(only(v.terms)) for v in values(KC.advanced_component(Σ_BL).diagrams)];
        by=x -> (real(x), imag(x)),
    )
    kel_vals = sort(
        [last(only(v.terms)) for v in values(KC.keldysh_component(Σ_BL).diagrams)];
        by=x -> (real(x), imag(x)),
    )
    @test ret_vals == fill(convert(KC.ComplexRationals, im), 3)
    @test adv_vals == fill(convert(KC.ComplexRationals, im), 3)
    @test kel_vals == KC.ComplexRationals[im // 2, im // 2, im // 2, im, im, im]

    for comp in (
        KC.retarded_component(Σ_BL), KC.advanced_component(Σ_BL), KC.keldysh_component(Σ_BL)
    )
        for coeff in values(comp.diagrams)
            @test length(coeff.terms) == 1
            mon, _ = only(coeff.terms)
            @test mon == only(abs2_φc.terms)[1]
        end
    end

    # Exact Keldysh Hermiticity of the Beliaev-Landau self-energy
    @test isequal(adjoint(KC.advanced_component(Σ_BL)), KC.retarded_component(Σ_BL))
    @test isequal(adjoint(KC.keldysh_component(Σ_BL)), -1 * KC.keldysh_component(Σ_BL))

    # 4. Quartic sunset sector L_4 matches unshifted 2PI sunset diagram by diagram
    L4_phys = KC.fluctuation_sector(L_shifted, 4; physical_background=true)
    Γ2_4 = @inferred TwoPIEffectiveAction(L4_phys, Val(2), Val(4))
    Σ_4 = @inferred SelfEnergy(Γ2_4, bec_ψ)
    Σ_unshifted = SelfEnergy(TwoPIEffectiveAction(L_bec, Val(2), Val(4)), bec_ψ)
    @test length(KC.retarded_component(Σ_4)) == length(KC.retarded_component(Σ_unshifted))
    @test length(KC.keldysh_component(Σ_4)) == length(KC.keldysh_component(Σ_unshifted))
    for (d, c_unshifted) in KC.retarded_component(Σ_unshifted)
        @test KC.retarded_component(Σ_4).diagrams[d] ==
            convert(KC.BackgroundPolynomial{KC.ComplexRationals}, c_unshifted)
    end

    # 5. Coupled 2PI condensate EOM: δΓ_2[φ, G] / δbar(φ_q) |_{φ_q = 0}
    L3_full = KC.fluctuation_sector(L_shifted, 3; physical_background=false)
    Γ2_BL_full = @inferred TwoPIEffectiveAction(L3_full, Val(2), Val(3))

    # Direct differentiate_background on TwoPIEffectiveAction
    dΓ2 = @inferred KC.differentiate_background(Γ2_BL_full, bar(φq))
    @test !iszero(dΓ2)
    @test KC.order(dΓ2) == 2

    eom_2pi = @inferred KC.one_point_eom(Γ2_BL_full, bar(φq))
    @test !iszero(eom_2pi)
    @test length(eom_2pi) == 3
    @test KC.order(eom_2pi) == 2
    @test KC.parameters(eom_2pi) == KC.parameter_monomial(:g)^2
    @test KC.field_families(eom_2pi) == [bec_ψ]

    # Every surviving 2PI condensate EOM diagram is linear in φ_c with exact coefficients
    eom_vals = sort(
        [last(only(v.terms)) for v in values(KC.twopi_eom_terms(eom_2pi))];
        by=x -> (real(x), imag(x)),
    )
    @test eom_vals == KC.ComplexRationals[1 // 2, 1 // 2, 1]
    for coeff in values(KC.twopi_eom_terms(eom_2pi))
        @test length(coeff.terms) == 1
        mon, _ = only(coeff.terms)
        @test mon == KC.BackgroundMonomial(φc)
    end
end

@qfields yuk_ψ::Fermion yuk_χ::Boson

@testset "shift_field rule variants, fermionic guard, and physical tadpole flag" begin
    c, q = bec_ψ[Classical], bec_ψ[Quantum]
    φc = KC.BackgroundField(:φ, Classical)
    φq = KC.BackgroundField(:φ, Quantum)

    # Explicit tuple rule family => (φc, φq) matches symbol rule family => :φ
    @test Set(KC.terms(KC.shift_field(c * bar(q), bec_ψ => (φc, φq)))) ==
        Set(KC.terms(KC.shift_field(c * bar(q), bec_ψ => :φ)))

    # Field-level rule field => bg shifts only that Keldysh component (and its bar)
    shifted_c_only = KC.shift_field(c * bar(q), c => φc)
    @test Set(KC.terms(shifted_c_only)) == Set(KC.terms(φc * bar(q) + c * bar(q)))

    # Scalar / BackgroundField / BackgroundPolynomial family rule shifts ONLY Classical
    shifted_scalar = KC.shift_field(c * bar(q), bec_ψ => 3)
    @test Set(KC.terms(shifted_scalar)) == Set(KC.terms(3 * bar(q) + c * bar(q)))
    shifted_bg_only = KC.shift_field(c * bar(q), bec_ψ => φc)
    @test Set(KC.terms(shifted_bg_only)) == Set(KC.terms(φc * bar(q) + c * bar(q)))

    # quantum=false shifts only Classical even for Symbol rules
    shifted_no_q = KC.shift_field(c * bar(q), bec_ψ => :φ; quantum=false)
    @test Set(KC.terms(shifted_no_q)) == Set(KC.terms(φc * bar(q) + c * bar(q)))

    # one_point_eom respects physical::Bool for unregularised equal-time R/A tadpoles
    expr_with_ra = φq * (c * bar(c) + c * bar(q) + q * bar(c) + q * bar(q))
    eom_phys = KC.one_point_eom(KC.collect_qadd_terms(expr_with_ra), φq; physical=true)
    eom_formal = KC.one_point_eom(KC.collect_qadd_terms(expr_with_ra), φq; physical=false)
    @test length(KC.tadpole_terms(eom_phys)) == 1
    @test only(keys(KC.tadpole_terms(eom_phys))).edgetype === KC.PropagatorType.Keldysh
    @test length(KC.tadpole_terms(eom_formal)) == 3
    @test Set(t.edgetype for t in keys(KC.tadpole_terms(eom_formal))) == Set([
        KC.PropagatorType.Keldysh, KC.PropagatorType.Retarded, KC.PropagatorType.Advanced
    ])

    # Shifting fermionic fields by a commuting c-number background is rejected
    ψ1 = yuk_ψ[One]
    @test_throws ArgumentError KC.shift_field(bar(ψ1) * ψ1, yuk_ψ => :η)
    @test_throws ArgumentError KC.shift_field(bar(ψ1) * ψ1, ψ1 => :η)
    @test_throws ArgumentError KC.shift_field(yuk_χ[Classical] * bar(ψ1) * ψ1, yuk_ψ => :η)

    # Duplicate shift rules for the same (family, keldysh) are rejected; distinct components allowed
    @test_throws ArgumentError KC.shift_field(c * bar(q), bec_ψ => :φ, bec_ψ => :χ)
    @test_throws ArgumentError KC.shift_field(c * bar(q), c => φc, c => 2 * φc)
    @test_throws ArgumentError KC.shift_field(c * bar(q), c => φc, bar(c) => bar(φc))
    @test_throws ArgumentError KC.shift_field(c * bar(q), bec_ψ => :φ, c => φc)
    @test Set(KC.terms(KC.shift_field(c * bar(q), c => φc, q => φq))) ==
        Set(KC.terms(KC.shift_field(c * bar(q), bec_ψ => :φ)))
end

@testset "Mixed Bose-Fermi Yukawa condensate shift" begin
    ψ1, ψ2 = yuk_ψ[One], yuk_ψ[Two]
    χc, χq = yuk_χ[Classical], yuk_χ[Quantum]

    # Yukawa interaction in Keldysh basis: χ_c (bar(ψ)_1 ψ_1 + bar(ψ)_2 ψ_2) + χ_q (bar(ψ)_2 ψ_1 + bar(ψ)_1 ψ_2)
    yukawa_expr =
        (1 // 2) * (χc * (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) + χq * (bar(ψ2) * ψ1 + bar(ψ1) * ψ2))
    shifted_yuk = @inferred KC.shift_field(yukawa_expr, yuk_χ => :χ0; is_real=true)

    χ0c = KC.BackgroundField(:χ0, Classical; is_real=true)
    χ0q = KC.BackgroundField(:χ0, Quantum; is_real=true)

    # Zero tree-level term (no pure bosonic potential in Yukawa vertex)
    @test iszero(KC.classical_lagrangian(shifted_yuk))

    # 2-fluctuation sector at χ0_q = 0 is the exact fermion mass shift (1/2) χ0_c (bar(ψ)_1 ψ_1 + bar(ψ)_2 ψ_2)
    L2_fermion = KC.fluctuation_sector(shifted_yuk, 2; physical_background=true)
    expected_mass = KC.promote_qadd(
        KC.BackgroundPolynomial{Rational{Int}},
        Mixed,
        KC.collect_qadd_terms(((1 // 2) * χ0c) * (bar(ψ1) * ψ1 + bar(ψ2) * ψ2)),
    )
    @test Set(KC.terms(L2_fermion)) == Set(KC.terms(expected_mass))

    # The shifted fermion mass term is a valid U(1)-conserving InteractionLagrangian
    L_mass = InteractionLagrangian(L2_fermion, :g)
    @test KC.field_families(L_mass) == [KC.promote_family(Mixed, yuk_ψ)]

    # 3-fluctuation sector at χ0_q = 0 recovers the original Yukawa interaction
    L3_yuk = KC.fluctuation_sector(shifted_yuk, 3; physical_background=true)
    @test Set(KC.terms(L3_yuk)) == Set(KC.terms(convert(typeof(L3_yuk), yukawa_expr)))

    # 1-point EOM for χ: fermion scalar condensate tadpole ⟨bar(ψ)_2 ψ_1⟩ = -i G_F^K
    eom_χ = @inferred KC.one_point_eom(shifted_yuk, χ0q; parameter=:g)
    @test iszero(KC.tree_level_eom(eom_χ))
    tads = KC.tadpole_terms(eom_χ)
    @test length(tads) == 1
    tad_key, tad_coeff = only(tads)
    @test tad_key.kind === KC.TadpoleKind.Normal
    @test tad_key.edgetype === KC.PropagatorType.Keldysh
    @test tad_coeff == convert(KC.BackgroundPolynomial{KC.ComplexRationals}, -im // 2)
end
