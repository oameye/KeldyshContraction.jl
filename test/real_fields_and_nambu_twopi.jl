using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
import KeldyshContraction as KC

function _has_anomalous_contraction(contractions)
    return any(
        c -> !KC.is_self_conjugate(c.out) && KC.orientation(c.out) === KC.orientation(c.in),
        contractions,
    )
end

@testset "Part A: Native Self-Conjugate (Real / Majorana) Fields" begin
    @testset "FieldFamily constructors, bar invariance, and algebra" begin
        φ = KC.real_field(:sc_φ)
        φ_kw = FieldFamily{Boson}(:sc_φ; self_conjugate=true)
        φ_fn = FieldFamily(:sc_φ, Boson; self_conjugate=true)
        φ_complex = FieldFamily{Boson}(:sc_φ)

        @test φ == φ_kw == φ_fn
        @test KC.is_self_conjugate(φ)
        @test !KC.is_self_conjugate(φ_complex)
        @test φ != φ_complex
        @test hash(φ) != hash(φ_complex)

        φc, φq = φ[Classical], φ[Quantum]
        @test KC.is_self_conjugate(φc)
        @test KC.is_self_conjugate(φq)
        @test bar(φc) === φc
        @test bar(φq) === φq
        @test bar(φc * φq) == φc * φq

        χ = KC.real_field(:sc_χ, Fermion)
        @test KC.is_self_conjugate(χ)
        @test KC.statistics(χ) === Fermion
        χ1, χ2 = χ[One], χ[Two]
        @test bar(χ1) === χ1
        @test bar(χ2) === χ2
        # Majorana Grassmann anticommutation and nilpotency
        @test χ1 * χ2 == -(χ2 * χ1)
        @test iszero(χ1 * χ1)
        @test iszero(χ2 * χ2)
    end

    @testset "Real scalar φ^4 1-loop tadpole and 2-loop sunset" begin
        φ = KC.real_field(:phi4_real)
        φc, φq = φ[Classical], φ[Quantum]

        # Microscopic S_int = -(λ/4!)(φ_+^4 - φ_-^4) = -(λ/12)(φ_c^3 φ_q + φ_c φ_q^3)
        L_phi4 = InteractionLagrangian(-(1 // 12) * (φc^3 * φq + φc * φq^3), :λ)

        # 1-loop tadpole via DressedPropagator, direct SelfEnergy, and 2PI Effective Action
        G1 = DressedPropagator(L_phi4, Val(1), Val(3); simplify=false)
        Σ1_from_G = SelfEnergy(G1)
        Σ1_direct = SelfEnergy(L_phi4, Val(1), Val(3); simplify=false)
        Σ1_skel = KC.skeleton_self_energy(G1)

        Γ2_1 = @inferred TwoPIEffectiveAction(L_phi4, Val(1), Val(2))
        Σ1_twopi = @inferred SelfEnergy(Γ2_1)
        Σ1_twopi_explicit = @inferred SelfEnergy(Γ2_1, φ)

        # Exact textbook tadpole coefficients: Σ^R = Σ^A = +i/4 G^K, Σ^K = +i/2 G^R
        @test last(only(KC.retarded_component(Σ1_from_G))) == (1 // 4) * im
        @test last(only(KC.advanced_component(Σ1_from_G))) == (1 // 4) * im
        @test last(only(KC.keldysh_component(Σ1_from_G))) == (1 // 2) * im

        # Direct 1PI, skeleton, and 2PI self-energies agree diagram-by-diagram
        for Σref in (Σ1_direct, Σ1_skel, Σ1_twopi, Σ1_twopi_explicit)
            @test KC.retarded_component(Σref) == KC.retarded_component(Σ1_from_G)
            @test KC.advanced_component(Σref) == KC.advanced_component(Σ1_from_G)
            @test KC.keldysh_component(Σref) == KC.keldysh_component(Σ1_from_G)
        end

        # Under simplify=true (default), real scalar G^R(1,1) = G^A(1,1) = 0 cancels 1-loop Σ^K
        G1_simp = DressedPropagator(L_phi4, Val(1), Val(3))
        Σ1_simp = SelfEnergy(G1_simp)
        Σ1_direct_simp = SelfEnergy(L_phi4, Val(1), Val(3))
        @test iszero(KC.keldysh_component(Σ1_simp))
        @test iszero(KC.keldysh_component(Σ1_direct_simp))
        @test KC.retarded_component(Σ1_simp) == KC.retarded_component(Σ1_from_G)
        @test KC.advanced_component(Σ1_simp) == KC.advanced_component(Σ1_from_G)
        @test KC.retarded_component(Σ1_direct_simp) == KC.retarded_component(Σ1_from_G)
        @test KC.advanced_component(Σ1_direct_simp) == KC.advanced_component(Σ1_from_G)

        # 1-loop twopi_fourier_self_energy preserves Σ^R, Σ^A, and full Σ^K
        Σ1F_twopi = @inferred KC.twopi_fourier_self_energy(Γ2_1, φ)
        Σ1F_ref = SelfEnergy(fourier_transform(G1))
        @test !iszero(KC.advanced_component(Σ1F_twopi))
        @test KC.retarded_component(Σ1F_twopi) == KC.retarded_component(Σ1F_ref)
        @test KC.advanced_component(Σ1F_twopi) == KC.advanced_component(Σ1F_ref)
        @test KC.keldysh_component(Σ1F_twopi) == KC.keldysh_component(Σ1F_ref)

        # 1-loop amputated_leg_indices and adjoint(Σ)
        d1 = only(keys(KC.retarded_component(Σ1_from_G).diagrams))
        @test KC.amputated_leg_indices(d1) == (1, 1)
        @test adjoint(KC.retarded_component(Σ1_from_G)) == KC.advanced_component(Σ1_from_G)

        # 2-loop sunset: exact Keldysh coefficient -1/24 on G^K(1,2)^3 and full 2PI/skeleton parity
        G2 = DressedPropagator(L_phi4, Val(2), Val(5); simplify=false)
        Σ2_skel = KC.skeleton_self_energy(G2)
        Γ2_2 = @inferred TwoPIEffectiveAction(L_phi4, Val(2), Val(4))
        Σ2_twopi = @inferred SelfEnergy(Γ2_2)

        @test KC.keldysh_component(Σ2_twopi) == KC.keldysh_component(Σ2_skel)
        @test KC.retarded_component(Σ2_twopi) == KC.retarded_component(Σ2_skel)
        @test KC.advanced_component(Σ2_twopi) == KC.advanced_component(Σ2_skel)

        # 2-loop sunset skeleton is unchanged under simplify=true (no equal-time causal loops)
        Σ2_skel_simp = KC.skeleton_self_energy(DressedPropagator(L_phi4, Val(2), Val(5)))
        @test KC.keldysh_component(Σ2_skel_simp) == KC.keldysh_component(Σ2_twopi)
        @test KC.retarded_component(Σ2_skel_simp) == KC.retarded_component(Σ2_twopi)
        @test KC.advanced_component(Σ2_skel_simp) == KC.advanced_component(Σ2_twopi)

        # 2-loop twopi_fourier_self_energy matches Fourier skeleton diagram-by-diagram
        Σ2F_twopi = @inferred KC.twopi_fourier_self_energy(Γ2_2, φ)
        Σ2F_ref = KC.skeleton_self_energy(fourier_transform(G2))
        @test KC.retarded_component(Σ2F_twopi) == KC.retarded_component(Σ2F_ref)
        @test KC.advanced_component(Σ2F_twopi) == KC.advanced_component(Σ2F_ref)
        @test KC.keldysh_component(Σ2F_twopi) == KC.keldysh_component(Σ2F_ref)

        # 2-loop undirected amputated_leg_indices and Hermiticity adjoint(Σ^R) == Σ^A
        for comp in (
            KC.retarded_component(Σ2_twopi),
            KC.advanced_component(Σ2_twopi),
            KC.keldysh_component(Σ2_twopi),
        )
            for diag in keys(comp.diagrams)
                @test KC.amputated_leg_indices(diag) == (1, 2)
            end
        end
        @test adjoint(KC.retarded_component(Σ2_twopi)) == KC.advanced_component(Σ2_twopi)
        @test adjoint(KC.advanced_component(Σ2_twopi)) == KC.retarded_component(Σ2_twopi)
        @test adjoint(KC.keldysh_component(Σ2_twopi)) ==
            (-1) * KC.keldysh_component(Σ2_twopi)

        # Locate the pure G^K(1,2)^3 sunset diagram in Σ^K
        pure_k_terms = [
            coeff for (diag, coeff) in KC.keldysh_component(Σ2_twopi) if
            all(KC.is_keldysh, KC.contractions(diag))
        ]
        @test length(pure_k_terms) == 1
        @test only(pure_k_terms) == -(1 // 24)
    end

    @testset "Real scalar φ^3 cubic interaction" begin
        φ = KC.real_field(:phi3_real)
        φc, φq = φ[Classical], φ[Quantum]

        # Real cubic interaction L = -(g/2) φ_c^2 φ_q - (g/6) φ_q^3 (odd field count = 3)
        L_phi3 = InteractionLagrangian(-(1 // 2) * φc^2 * φq - (1 // 6) * φq^3, :g)
        G_phi3 = DressedPropagator(L_phi3, Val(2), Val(4); simplify=false)
        Σ_phi3_skel = KC.skeleton_self_energy(G_phi3)
        Σ_phi3_direct = SelfEnergy(L_phi3, Val(2), Val(4); simplify=false)
        Γ2_phi3 = @inferred TwoPIEffectiveAction(L_phi3, Val(2), Val(3))
        Σ_phi3_twopi = @inferred SelfEnergy(Γ2_phi3)

        @test KC.keldysh_component(Σ_phi3_twopi) == KC.keldysh_component(Σ_phi3_skel)
        @test KC.retarded_component(Σ_phi3_twopi) == KC.retarded_component(Σ_phi3_skel)
        @test KC.advanced_component(Σ_phi3_twopi) == KC.advanced_component(Σ_phi3_skel)
        @test !iszero(KC.keldysh_component(Σ_phi3_direct))
        @test !iszero(KC.retarded_component(Σ_phi3_direct))

        # Odd-valence cubic real diagram infers (1, 2) attachments and respects adjoint
        for diag in keys(KC.retarded_component(Σ_phi3_twopi).diagrams)
            @test KC.amputated_leg_indices(diag) == (1, 2)
        end
        @test adjoint(KC.retarded_component(Σ_phi3_twopi)) ==
            KC.advanced_component(Σ_phi3_twopi)
    end

    @testset "Real phonon coupled to complex fermions (Mixed Yukawa)" begin
        φ = KC.real_field(:yuk_phonon)
        @qfields yuk_e::Fermion
        φc, φq = φ[Classical], φ[Quantum]
        ψ1, ψ2 = yuk_e[One], yuk_e[Two]

        # Standard Yukawa vertex (bar(ψ_+) ψ_+ φ_+ - bar(ψ_-) ψ_- φ_-) in LO/Keldysh basis
        L_yuk = InteractionLagrangian(
            (1 // 2) *
            ((bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * φc + (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * φq),
            :g,
        )
        Γ2_yuk = @inferred TwoPIEffectiveAction(L_yuk, Val(2), Val(3))
        @test KC.statistics(Γ2_yuk) === Mixed
        @test !iszero(Γ2_yuk)

        Σ_phonon = SelfEnergy(Γ2_yuk, φ)
        Σ_fermion = SelfEnergy(Γ2_yuk, yuk_e)
        @test !iszero(KC.retarded_component(Σ_phonon))
        @test !iszero(KC.keldysh_component(Σ_phonon))
        @test !iszero(KC.retarded_component(Σ_fermion))
        @test !iszero(KC.keldysh_component(Σ_fermion))
    end

    @testset "Majorana fermions with symmetric Keldysh basis and Grassmann signs" begin
        χa = KC.real_field(:maj_a, Fermion)
        χb = KC.real_field(:maj_b, Fermion)
        a1, a2 = χa[One], χa[Two]
        b1, b2 = χb[One], χb[Two]

        # Symmetric Keldysh basis for Majorana: (1,1)=K, (1,2)=R, (2,1)=A, (2,2)=0
        @test KC.propagator_type(a1, a1) === KC.PropagatorType.Keldysh
        @test KC.propagator_type(a1, a2) === KC.PropagatorType.Retarded
        @test KC.propagator_type(a2, a1) === KC.PropagatorType.Advanced
        @test KC.is_structural_zero(a2, a2)
        @test !KC.is_structural_zero(a2, a1)
        @test_throws ArgumentError KC.propagator_type(a2, a2)

        # Quartic two-species Majorana interaction (a1 a2 b1 b2)
        L_maj = InteractionLagrangian(a1 * a2 * b1 * b2, :u)
        G_maj = DressedPropagator(L_maj, Val(1), Val(3); target=χa, simplify=false)
        Σ_maj = SelfEnergy(G_maj)

        # Exact textbook Grassmann signs: Σ^R = +im G_b^R, Σ^A = -im G_b^R, Σ^K = 0
        @test last(only(KC.retarded_component(Σ_maj))) == im
        @test last(only(KC.advanced_component(Σ_maj))) == -im
        @test iszero(KC.keldysh_component(Σ_maj))

        # Matrix layout matches symmetric Keldysh basis [[0, A], [R, K]]
        M_maj = KC.matrix(Σ_maj)
        @test iszero(M_maj[1, 1])
        @test M_maj[1, 2] == KC.advanced_component(Σ_maj)
        @test M_maj[2, 1] == KC.retarded_component(Σ_maj)
        @test M_maj[2, 2] == KC.keldysh_component(Σ_maj)

        Γ2_maj = @inferred TwoPIEffectiveAction(L_maj, Val(1), Val(2))
        @test KC.statistics(Γ2_maj) === Fermion
        @test length(Γ2_maj) == 1
        @test only(values(KC.twopi_terms(Γ2_maj))) == -1

        # Self-conjugate Majorana 2PI self-energy matches DressedPropagator signs identically
        Σ_maj_phys = @inferred KC.twopi_self_energy(Γ2_maj, χa; physical=true)
        maj_terms = KC.twopi_self_energy_terms(Σ_maj_phys)
        maj_R = [
            v for (d, v) in maj_terms if KC.twopi_self_energy_component(d) == (Two, One)
        ]
        maj_A = [
            v for (d, v) in maj_terms if KC.twopi_self_energy_component(d) == (One, Two)
        ]
        @test only(maj_R) == im
        @test only(maj_A) == -im

        # Majorana equal-time G^R(1,1) is nonzero ({χ,χ}=2), so simplify=true preserves Σ^R, Σ^A
        Σ_maj_simp = SelfEnergy(DressedPropagator(L_maj, Val(1), Val(3); target=χa))
        @test KC.retarded_component(Σ_maj_simp) == KC.retarded_component(Σ_maj)
        @test KC.advanced_component(Σ_maj_simp) == KC.advanced_component(Σ_maj)
        @test iszero(KC.keldysh_component(Σ_maj_simp))

        # Pure-Fermion Majorana physical_self_energy / SelfEnergy(Γ2_maj, χa)
        Σ_maj_2pi = @inferred SelfEnergy(Γ2_maj, χa)
        @test KC.retarded_component(Σ_maj_2pi) == KC.retarded_component(Σ_maj)
        @test KC.advanced_component(Σ_maj_2pi) == KC.advanced_component(Σ_maj)
        @test KC.keldysh_component(Σ_maj_2pi) == KC.keldysh_component(Σ_maj)
        @test_throws ArgumentError SelfEnergy(Γ2_maj)

        # Pure-Fermion Majorana twopi_fourier_self_energy and symmetric Fourier matrix layout
        GF_maj = fourier_transform(G_maj)
        ΣF_maj_ref = SelfEnergy(GF_maj)
        ΣF_maj_2pi = @inferred KC.twopi_fourier_self_energy(Γ2_maj, χa)
        @test KC.retarded_component(ΣF_maj_2pi) == KC.retarded_component(ΣF_maj_ref)
        @test KC.advanced_component(ΣF_maj_2pi) == KC.advanced_component(ΣF_maj_ref)
        @test KC.keldysh_component(ΣF_maj_2pi) == KC.keldysh_component(ΣF_maj_ref)

        MF_G_maj = KC.matrix(GF_maj)
        @test MF_G_maj[1, 1] == GF_maj.keldysh
        @test MF_G_maj[1, 2] == GF_maj.retarded
        @test MF_G_maj[2, 1] == GF_maj.advanced
        @test iszero(MF_G_maj[2, 2])

        MF_Σ_maj = KC.matrix(ΣF_maj_2pi)
        @test iszero(MF_Σ_maj[1, 1])
        @test MF_Σ_maj[1, 2] == ΣF_maj_2pi.advanced
        @test MF_Σ_maj[2, 1] == ΣF_maj_2pi.retarded
        @test MF_Σ_maj[2, 2] == ΣF_maj_2pi.keldysh

        # Mixed real boson + Majorana fermion twopi_fourier_self_energy and symmetric matrix
        φ_m = KC.real_field(:mix_maj_φ)
        χ_m1 = KC.real_field(:mix_maj_a, Fermion)
        χ_m2 = KC.real_field(:mix_maj_b, Fermion)
        φmc, φmq = φ_m[Classical], φ_m[Quantum]
        ma1, ma2 = χ_m1[One], χ_m1[Two]
        mb1, mb2 = χ_m2[One], χ_m2[Two]
        L_bmaj = InteractionLagrangian(
            (1 // 2) * (φmc * (ma1 * mb2 + ma2 * mb1) + φmq * (ma1 * mb1 + ma2 * mb2)), :g
        )
        Γ2_bmaj = @inferred TwoPIEffectiveAction(L_bmaj, Val(2), Val(3))
        function _check_bmaj_fourier(target_m)
            ΣF_bmaj_2pi = @inferred KC.twopi_fourier_self_energy(Γ2_bmaj, target_m)
            G_bmaj = DressedPropagator(
                L_bmaj, Val(2), Val(4); target=target_m, simplify=false
            )
            ΣF_bmaj_ref = SelfEnergy(fourier_transform(G_bmaj))
            @test !iszero(KC.retarded_component(ΣF_bmaj_2pi))
            @test !iszero(KC.advanced_component(ΣF_bmaj_2pi))
            @test !iszero(KC.keldysh_component(ΣF_bmaj_2pi))
            @test KC.retarded_component(ΣF_bmaj_2pi) == KC.retarded_component(ΣF_bmaj_ref)
            @test KC.advanced_component(ΣF_bmaj_2pi) == KC.advanced_component(ΣF_bmaj_ref)
            @test KC.keldysh_component(ΣF_bmaj_2pi) == KC.keldysh_component(ΣF_bmaj_ref)

            MF_bmaj = KC.matrix(ΣF_bmaj_2pi)
            @test iszero(MF_bmaj[1, 1])
            @test MF_bmaj[1, 2] == ΣF_bmaj_2pi.advanced
            @test MF_bmaj[2, 1] == ΣF_bmaj_2pi.retarded
            @test MF_bmaj[2, 2] == ΣF_bmaj_2pi.keldysh
        end
        _check_bmaj_fourier(φ_m)
        _check_bmaj_fourier(χ_m1)
    end

    @testset "Condensate shift_field with native self-conjugate field" begin
        φ = KC.real_field(:cond_real_φ)
        φc, φq = φ[Classical], φ[Quantum]
        L_phi4 = InteractionLagrangian(-(1 // 12) * (φc^3 * φq + φc * φq^3), :λ)

        L_shifted = KC.shift_field(L_phi4, φ => :Φ)
        Φc = KC.BackgroundField(:Φ, Classical; is_real=true)
        Φq = KC.BackgroundField(:Φ, Quantum; is_real=true)
        @test bar(Φc) == Φc

        eom = KC.one_point_eom(L_shifted, Φq)
        # Tree-level EOM: -(1/12) Φ_c^3
        @test KC.tree_level_eom(eom) == -(1 // 12) * Φc^3
        # One-loop normal tadpole: -i/4 Φ_c G^K (i * (-3/12) Φ_c)
        tads = KC.tadpole_terms(eom)
        @test length(tads) == 1
        tad, coeff = only(tads)
        @test tad.kind === KC.TadpoleKind.Normal
        @test tad.edgetype === KC.PropagatorType.Keldysh
        @test coeff == -(1 // 4) * im * Φc

        # Shifted cubic sector feeds cleanly into TwoPIEffectiveAction
        L3 = KC.fluctuation_sector(L_shifted, 3; physical_background=true)
        Γ2_L3 = @inferred TwoPIEffectiveAction(L3, Val(2), Val(3))
        @test !iszero(Γ2_L3)
    end
end

@testset "Part B: Full Nambu-Gor'kov Anomalous Propagators in 2PI" begin
    @testset "Complex bosonic |ψ|^4 2PI Hartree-Fock-Bogoliubov (1 : 1/2 ratio)" begin
        @qfields hfb_ψ::Boson
        c, q = hfb_ψ[Classical], hfb_ψ[Quantum]

        # L = -(g/2)(|ψ_+|^4 - |ψ_-|^4) = -(g/2)[(c^2 + q^2) bar(c) bar(q) + c q (bar(c)^2 + bar(q)^2)]
        L_hfb = InteractionLagrangian(
            -(1 // 2) * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2)), :g
        )

        # Default anomalous=false keeps purely normal diagrams
        Γ2_normal = @inferred TwoPIEffectiveAction(L_hfb, Val(1), Val(2))
        @test all(
            !_has_anomalous_contraction(KC.twopi_contractions(d)) for
            d in keys(KC.twopi_terms(Γ2_normal))
        )

        # anomalous=true generates both normal G^2 and anomalous F F̄ with exact 1 : 1/2 ratio
        Γ2_anom = @inferred TwoPIEffectiveAction(L_hfb, Val(1), Val(2); anomalous=true)
        terms_anom = KC.twopi_terms(Γ2_anom)
        normal_terms = [
            v for
            (d, v) in terms_anom if !_has_anomalous_contraction(KC.twopi_contractions(d))
        ]
        anomalous_terms = [
            v for
            (d, v) in terms_anom if _has_anomalous_contraction(KC.twopi_contractions(d))
        ]
        @test !isempty(normal_terms)
        @test !isempty(anomalous_terms)
        # Every normal figure-8 diagram has coefficient +1, every anomalous F F̄ has +1/2
        @test all(v == 1 for v in normal_terms)
        @test all(v == 1 // 2 for v in anomalous_terms)

        # Full 2x2 Nambu-Gor'kov self-energy (physical projection)
        Σ_nambu = @inferred KC.nambu_twopi_self_energy(Γ2_anom, hfb_ψ; physical=true)
        Σ_nambu_copy = KC.nambu_twopi_self_energy(Γ2_anom, hfb_ψ; physical=true)
        Σ_nambu_formal = KC.nambu_twopi_self_energy(Γ2_anom, hfb_ψ; physical=false)
        @test KC.order(Σ_nambu) == 1
        @test KC.statistics(Σ_nambu) === Boson
        @test KC.parameters(Σ_nambu) == KC.parameters(Γ2_anom)
        @test KC.target_family(Σ_nambu) == hfb_ψ
        @test Σ_nambu == Σ_nambu_copy
        @test isequal(Σ_nambu, Σ_nambu_copy)
        @test hash(Σ_nambu) == hash(Σ_nambu_copy)
        @test Σ_nambu != Σ_nambu_formal
        @test occursin("NambuTwoPISelfEnergy", repr(Σ_nambu))
        @test occursin("Σ₁₁", sprint(show, MIME("text/plain"), Σ_nambu))

        M = @inferred KC.matrix(Σ_nambu)
        @test size(M) == (2, 2)
        @test M[1, 1] === Σ_nambu.normal
        @test M[1, 2] === Σ_nambu.anomalous
        @test M[2, 1] === Σ_nambu.anomalous_bar
        @test M[2, 2] === Σ_nambu.normal_transpose

        # Per-channel twopi_self_energy matches the Nambu blocks
        @test KC.twopi_self_energy_terms(
            KC.twopi_self_energy(Γ2_anom, hfb_ψ; channel=:anomalous, physical=true)
        ) == KC.twopi_self_energy_terms(Σ_nambu.anomalous)
        @test KC.twopi_self_energy_terms(
            KC.twopi_self_energy(Γ2_anom, hfb_ψ; channel=:anomalous_bar, physical=true)
        ) == KC.twopi_self_energy_terms(Σ_nambu.anomalous_bar)
        @test_throws ArgumentError KC.twopi_self_energy(Γ2_anom, hfb_ψ; channel=:invalid)

        # Exact HFB gap equation vs Hartree-Fock shift:
        # Σ^R_11 (row=Quantum, col=Classical) = +i G^K  (-> 2 g n)
        # Σ^R_12 (row=Quantum, col=Classical) = +(i/2) F^K  (-> g ⟨ψ ψ⟩ = Δ)
        # Σ^R_21 (row=Quantum, col=Classical) = +(i/2) F̄^K  (-> g ⟨bar(ψ) bar(ψ)⟩ = Δ̄)
        s11_R = [
            v for (d, v) in KC.twopi_self_energy_terms(Σ_nambu.normal) if
            KC.twopi_self_energy_component(d) == (Quantum, Classical)
        ]
        s12_R = [
            v for (d, v) in KC.twopi_self_energy_terms(Σ_nambu.anomalous) if
            KC.twopi_self_energy_component(d) == (Quantum, Classical)
        ]
        s21_R = [
            v for (d, v) in KC.twopi_self_energy_terms(Σ_nambu.anomalous_bar) if
            KC.twopi_self_energy_component(d) == (Quantum, Classical)
        ]
        s22_R = [
            v for (d, v) in KC.twopi_self_energy_terms(Σ_nambu.normal_transpose) if
            KC.twopi_self_energy_component(d) == (Quantum, Classical)
        ]

        @test only(s11_R) == im
        @test only(s12_R) == (1 // 2) * im
        @test only(s21_R) == (1 // 2) * im
        @test only(s22_R) == im
        # Exact textbook 2 : 1 ratio between Hartree-Fock Σ_HF = 2gG and Bogoliubov Δ = gF
        @test only(s11_R) / only(s12_R) == 2
    end

    @testset "Fermionic 2PI anomalous pairings (1st and 2nd order) and Nambu-Gor'kov self-energy" begin
        @qfields bcs_ψ::Fermion
        ψ1, ψ2 = bcs_ψ[One], bcs_ψ[Two]
        L_f = InteractionLagrangian(ψ1 * ψ2 * bar(ψ1) * bar(ψ2), :u)

        Γ2_f_norm = @inferred TwoPIEffectiveAction(L_f, Val(1), Val(2))
        Γ2_f_anom = @inferred TwoPIEffectiveAction(L_f, Val(1), Val(2); anomalous=true)

        # Normal has 2 diagrams (G^K G_{21} => -1 and G^R G^A => +1); anomalous adds F^R F̄^R => +1
        @test length(Γ2_f_norm) == 2
        @test length(Γ2_f_anom) == 3

        f_terms = KC.twopi_terms(Γ2_f_anom)
        norm_vals = sort([
            real(v) for
            (d, v) in f_terms if !_has_anomalous_contraction(KC.twopi_contractions(d))
        ])
        anom_vals = [
            v for (d, v) in f_terms if _has_anomalous_contraction(KC.twopi_contractions(d))
        ]
        @test norm_vals == [-1, 1]
        @test length(anom_vals) == 1
        # With canonicalized F^R = (One, Two) and F̄^R = (Two, One) (one Grassmann swap -> -1):
        # im^2 * (+1) * (-1) = +1
        @test only(anom_vals) == 1

        # Full 2x2 fermionic Nambu self-energy works with exact antisymmetric cut signs
        Σ_f_nambu = @inferred KC.nambu_twopi_self_energy(Γ2_f_anom, bcs_ψ)
        @test KC.statistics(Σ_f_nambu) === Fermion
        @test !iszero(Σ_f_nambu.normal)
        @test !iszero(Σ_f_nambu.anomalous)
        @test !iszero(Σ_f_nambu.anomalous_bar)
        @test !iszero(Σ_f_nambu.normal_transpose)

        # Check exact anomalous cut signs: cutting F̄^R = (Two, One) gives (One, Two) => -im and (Two, One) => +im
        s12_terms = KC.twopi_self_energy_terms(Σ_f_nambu.anomalous)
        @test length(s12_terms) == 2
        @test sort(imag.(collect(values(s12_terms)))) == [-1, 1]

        # 2nd-order (O = 2, E = 4) fermionic anomalous 2PI sunset with canonical F/F̄ merging
        Γ2_f_2 = @inferred TwoPIEffectiveAction(L_f, Val(2), Val(4); anomalous=true)
        @test !iszero(Γ2_f_2)
        @test any(
            _has_anomalous_contraction(KC.twopi_contractions(d)) for
            d in keys(KC.twopi_terms(Γ2_f_2))
        )
        Σ_f_2 = @inferred KC.nambu_twopi_self_energy(Γ2_f_2, bcs_ψ)
        @test !iszero(Σ_f_2.normal)
        @test !iszero(Σ_f_2.anomalous)
        @test !iszero(Σ_f_2.anomalous_bar)

        # Physical 2nd-order p-wave fermionic interaction with non-nilpotent derivative fields
        @qfields pwave_ψ::Fermion
        p1, p2 = pwave_ψ[One], pwave_ψ[Two]
        dp1, dp2 = partial(p1, :x), partial(p2, :x)
        L_pwave = InteractionLagrangian(
            p1 * dp1 * bar(p1) * bar(dp2) +
            p1 * dp2 * bar(p1) * bar(dp1) +
            p2 * dp2 * bar(p2) * bar(dp1) +
            p2 * dp1 * bar(p2) * bar(dp2),
            :u,
        )
        Γ2_pw = @inferred TwoPIEffectiveAction(L_pwave, Val(2), Val(4); anomalous=true)
        Σ_pw_phys = @inferred KC.nambu_twopi_self_energy(Γ2_pw, pwave_ψ; physical=true)
        @test !iszero(Σ_pw_phys.normal)
        @test !iszero(Σ_pw_phys.anomalous)
        @test !iszero(Σ_pw_phys.anomalous_bar)
        @test Σ_pw_phys.anomalous.channel === :anomalous
        @test Σ_pw_phys.anomalous_bar.channel === :anomalous_bar
        @test KC.physical_project(KC.differentiate(Γ2_pw; channel=:anomalous)) isa
            SelfEnergy
    end

    @testset "Nambu causal cycle DFS detection" begin
        @qfields cyc_ψ::Boson
        c, q = cyc_ψ[Classical], cyc_ψ[Quantum]
        # Directed causal edges: 1->3, 2->3, 1->2, 2->1 (via G^A(src, dst) = Contraction(q(src), c(dst)))
        e13 = KC.Contraction(q(KC.Bulk(1)), bar(c)(KC.Bulk(3)))
        e23 = KC.Contraction(q(KC.Bulk(2)), bar(c)(KC.Bulk(3)))
        e12 = KC.Contraction(q(KC.Bulk(1)), bar(c)(KC.Bulk(2)))
        e21 = KC.Contraction(q(KC.Bulk(2)), bar(c)(KC.Bulk(1)))
        @test KC.has_zero_loop([e13, e23, e12, e21])
        @test !KC.has_zero_loop([e13, e23, e12])
    end

    @testset "Mixed Boson-Fermion Nambu 2PI self-energy" begin
        @qfields mix_φ::Boson mix_ψ::Fermion
        c, q = mix_φ[Classical], mix_φ[Quantum]
        ψ1, ψ2 = mix_ψ[One], mix_ψ[Two]
        L_mix = InteractionLagrangian(
            c * bar(q) * ψ1 * bar(ψ2) + q * bar(c) * ψ2 * bar(ψ1), :g
        )
        Γ2_mix = @inferred TwoPIEffectiveAction(L_mix, Val(2), Val(4); anomalous=true)
        Σ_mix_b = @inferred KC.nambu_twopi_self_energy(Γ2_mix, mix_φ)
        Σ_mix_f = @inferred KC.nambu_twopi_self_energy(Γ2_mix, mix_ψ)
        @test KC.statistics(Σ_mix_b) === Mixed
        @test KC.statistics(Σ_mix_f) === Mixed
        @test !iszero(Σ_mix_b.normal)
        @test !iszero(Σ_mix_f.normal)
    end

    @testset "Shifted BEC (Beliaev-Landau + HFB) with anomalous=true" begin
        @qfields bec_ψ::Boson
        c, q = bec_ψ[Classical], bec_ψ[Quantum]
        L_bec = InteractionLagrangian(
            -(1 // 2) * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2)), :g
        )
        L_shifted = KC.shift_field(L_bec, bec_ψ => :Φ)

        # Cubic Beliaev-Landau sector L_3 at physical background Φ_q = 0
        L3 = KC.fluctuation_sector(L_shifted, 3; physical_background=true)
        Γ2_BL_norm = @inferred TwoPIEffectiveAction(L3, Val(2), Val(3))
        Γ2_BL_anom = @inferred TwoPIEffectiveAction(L3, Val(2), Val(3); anomalous=true)

        @test length(Γ2_BL_anom) > length(Γ2_BL_norm)
        @test any(
            _has_anomalous_contraction(KC.twopi_contractions(d)) for
            d in keys(KC.twopi_terms(Γ2_BL_anom))
        )

        # Full physical 2x2 Beliaev-Landau Nambu self-energy with both G and F, F̄ internal lines
        Σ_BL = @inferred KC.nambu_twopi_self_energy(Γ2_BL_anom, bec_ψ; physical=true)
        @test !iszero(Σ_BL.normal)
        @test !iszero(Σ_BL.anomalous)
        @test !iszero(Σ_BL.anomalous_bar)
        @test !iszero(Σ_BL.normal_transpose)

        # Both normal-only and anomalous-containing internal graphs appear in Σ_11
        s11_diags = collect(keys(KC.twopi_self_energy_terms(Σ_BL.normal)))
        @test any(
            d -> !_has_anomalous_contraction(KC.twopi_self_energy_contractions(d)),
            s11_diags,
        )
        @test any(
            d -> _has_anomalous_contraction(KC.twopi_self_energy_contractions(d)), s11_diags
        )

        # physical_self_energy / SelfEnergy on anomalous=true bosonic Γ₂ retains anomalous lines
        Σ_BL_phys = @inferred SelfEnergy(Γ2_BL_anom)
        Σ_BL_norm_phys = @inferred SelfEnergy(Γ2_BL_norm)
        @test length(KC.retarded_component(Σ_BL_phys)) >
            length(KC.retarded_component(Σ_BL_norm_phys))
        @test length(KC.keldysh_component(Σ_BL_phys)) >
            length(KC.keldysh_component(Σ_BL_norm_phys))
        @test any(
            d -> _has_anomalous_contraction(KC.contractions(d)),
            keys(KC.retarded_component(Σ_BL_phys).diagrams),
        )
        @test any(
            d -> !_has_anomalous_contraction(KC.contractions(d)),
            keys(KC.retarded_component(Σ_BL_phys).diagrams),
        )

        # Quartic sector L_4 gives full HFB normal + anomalous self-energy
        L4 = KC.fluctuation_sector(L_shifted, 4; physical_background=true)
        Γ2_L4_anom = @inferred TwoPIEffectiveAction(L4, Val(1), Val(2); anomalous=true)
        Σ_L4 = @inferred KC.nambu_twopi_self_energy(Γ2_L4_anom, bec_ψ; physical=true)
        @test !iszero(Σ_L4.normal)
        @test !iszero(Σ_L4.anomalous)
        @test !iszero(Σ_L4.anomalous_bar)
    end

    @testset "Larkin-Ovchinnikov normal_transpose R/A and PairingKind.NormalTranspose" begin
        @qfields lo_ψ::Fermion
        ψ1, ψ2 = lo_ψ[One], lo_ψ[Two]
        lo = KC.KeldyshBasis.LarkinOvchinnikov

        # Hole-hole Σ₂₂(t₁, t₂) = -Σ₁₁ᵀ(t₂, t₁): (1,1) is Advanced, (2,2) is Retarded
        @test KC.self_energy_physical_component(lo, One, One, :normal_transpose) ===
            KC.PhysicalComponent.Advanced
        @test KC.self_energy_physical_component(lo, Two, Two, :normal_transpose) ===
            KC.PhysicalComponent.Retarded
        @test KC.self_energy_physical_component(lo, Two, One, :normal_transpose) ===
            KC.PhysicalComponent.Keldysh
        @test KC.self_energy_physical_component(lo, One, Two, :normal_transpose) ===
            KC.PhysicalComponent.Zero
        @test_throws ArgumentError KC.self_energy_physical_component(
            lo, One, One, :unknown_channel
        )

        # (bar(ψ), ψ) is NormalTranspose, never AnomalousBar
        @test KC.pairing_kind(bar(ψ1), ψ1) === KC.PairingKind.NormalTranspose
        @test KC.is_structural_zero(bar(ψ1), ψ2)
        @test !KC.is_structural_zero(bar(ψ1), ψ1)
        @test !KC.is_structural_zero(bar(ψ2), ψ2)
        @test !KC.is_structural_zero(bar(ψ2), ψ1)
        @test KC.propagator_type(bar(ψ1), ψ1) === KC.PropagatorType.Advanced
        @test KC.propagator_type(bar(ψ2), ψ2) === KC.PropagatorType.Retarded
        @test KC.propagator_type(bar(ψ2), ψ1) === KC.PropagatorType.Keldysh
        @test KC.contraction_filter(KC.Contraction(bar(ψ1)(KC.Bulk(1)), ψ1(KC.Bulk(2))))
        @test KC.contraction_filter(KC.Contraction(bar(ψ2)(KC.Bulk(1)), ψ2(KC.Bulk(2))))
        @test KC.contraction_filter(KC.Contraction(bar(ψ2)(KC.Bulk(1)), ψ1(KC.Bulk(2))))
        @test !KC.contraction_filter(KC.Contraction(bar(ψ1)(KC.Bulk(1)), ψ2(KC.Bulk(2))))
    end
end
