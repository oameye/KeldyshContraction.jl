using KeldyshContraction
using SymbolicUtils: expand
using Test
import KeldyshContraction as KC

# Publication-grade literature benchmarks reproducing landmark calculations across
# nonequilibrium quantum field theory, cold atoms, quantum kinetics, and many-body physics
# using strictly KeldyshContraction's public API.

@qfields lb_φ::Boson lb_ψ::Boson lb_f::Fermion lb_χ::Boson lb_b::Boson

# =========================================================================================
# 1. Berges (2004), AIP Conf. Proc. 739 / hep-ph/0409233
#    & Aarts, Ahrensmeier, Baier, Berges, Serreau (2002), Phys. Rev. D 66, 045008
#    2PI O(N) phi^4 theory at LO and NLO in 1/N (symmetric & broken phases)
# =========================================================================================
@testset "Berges (2004) & Aarts et al. (2002): 2PI O(N) phi^4 theory at LO and NLO in 1/N" begin
    c, q = lb_φ[Classical], lb_φ[Quantum]
    # Standard quartic Keldysh bosonic interaction vertex.
    quartic_vertex = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L_sym = InteractionLagrangian(quartic_vertex, :λ)

    @syms N
    N_poly = KC.flavor_dimension(:N)
    model_sym = KC.ONModel(N)
    model_large_n = KC.ONModel(N; coupling_power=-1) # lambda / (4! N) scaling
    model_n1 = KC.ONModel(1)

    @testset "Symmetric phase: 2PI vacuum figure-8 (LO) and basketball (NLO)" begin
        expected_vac = N_poly * (N_poly + 2) / 3

        # 2PI figure-8 (order 1, 2 edges) on the physical odd-in-q Keldysh quartic action:
        # N(N+2)/3 unscaled, O(N^1) under lambda/(4! N).
        Γ2_fig8 = TwoPIEffectiveAction(L_sym, Val(1), Val(2))
        @test !isempty(KC.twopi_terms(Γ2_fig8))
        iΓ2_fig8 = KC.contract_internal_indices(Γ2_fig8, model_sym)
        @test KC.order(iΓ2_fig8) == 1
        @test !isempty(iΓ2_fig8)
        for term in KC.indexed_terms(iΓ2_fig8)
            @test KC.large_n_factor(term.index_tensor) == expected_vac
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
            @test isequal(
                expand(KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), N)),
                expand((1 // 3) * N^2 + (2 // 3) * N),
            )
        end
        iΓ2_fig8_scaled = KC.contract_internal_indices(Γ2_fig8, model_large_n)
        @test KC.large_n_order(iΓ2_fig8_scaled) == 1

        # 2PI basketball (order 2, 4 edges) on the physical odd-in-q Keldysh quartic action:
        # N(N+2)/3 unscaled, O(N^0) under lambda/(4! N).
        Γ2_bball = TwoPIEffectiveAction(L_sym, Val(2), Val(4))
        @test !isempty(KC.twopi_terms(Γ2_bball))
        iΓ2_bball = KC.contract_internal_indices(Γ2_bball, model_sym)
        @test KC.order(iΓ2_bball) == 2
        @test !isempty(iΓ2_bball)
        for term in KC.indexed_terms(iΓ2_bball)
            @test KC.large_n_factor(term.index_tensor) == expected_vac
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
        end
        iΓ2_bball_scaled = KC.contract_internal_indices(Γ2_bball, model_large_n)
        @test KC.large_n_order(iΓ2_bball_scaled) == 0
        @test KC.large_n_order(iΓ2_fig8_scaled) == KC.large_n_order(iΓ2_bball_scaled) + 1
    end

    @testset "Symmetric phase: 1-loop tadpole (LO), 2-loop sunset (NLO), and filter_large_n" begin
        expected_se = (N_poly + 2) / 3
        expected_delta = KC.IndexTensor(KC.KroneckerDelta(:a, :b))

        # 1-loop tadpole self-energy: (N+2)/3, O(N^0) LO under lambda/(4! N).
        G1 = DressedPropagator(L_sym, Val(1), Val(3))
        Σ1 = SelfEnergy(G1)
        iΣ1 = KC.contract_internal_indices(Σ1, model_sym)
        @test KC.order(iΣ1) == 1
        @test KC.statistics(iΣ1) === Boson
        @test !isempty(KC.retarded_component(iΣ1))
        @test !isempty(KC.advanced_component(iΣ1))
        for term in KC.indexed_terms(KC.retarded_component(iΣ1))
            @test term.index_tensor == expected_se * expected_delta
            @test KC.large_n_factor(term.index_tensor) == expected_se
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
        end

        iΣ1_n1 = KC.contract_internal_indices(Σ1, model_n1)
        for term in KC.indexed_terms(KC.retarded_component(iΣ1_n1))
            @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1, :N)
        end

        iΣ1_scaled = KC.contract_internal_indices(Σ1, model_large_n)
        @test KC.large_n_order(iΣ1_scaled) == 0
        lo_Σ1 = KC.filter_large_n(iΣ1_scaled; max_subleading=0)
        for term in KC.indexed_terms(KC.retarded_component(lo_Σ1))
            @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1 // 3, :N)
        end

        # 2-loop skeleton sunset self-energy: (N+2)/3 unscaled, O(N^-1) NLO under lambda/(4! N).
        G2 = DressedPropagator(L_sym, Val(2), Val(5))
        Σ2_sunset = KC.skeleton_self_energy(G2)
        iΣ2_sunset = KC.contract_internal_indices(Σ2_sunset, model_sym)
        @test !isempty(KC.keldysh_component(iΣ2_sunset))
        @test !isempty(KC.retarded_component(iΣ2_sunset))
        for comp in (
            KC.keldysh_component(iΣ2_sunset),
            KC.retarded_component(iΣ2_sunset),
            KC.advanced_component(iΣ2_sunset),
        )
            for term in KC.indexed_terms(comp)
                @test KC.large_n_factor(term.index_tensor) == expected_se
                @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
            end
        end
        iΣ2_sunset_scaled = KC.contract_internal_indices(Σ2_sunset, model_large_n)
        @test KC.large_n_order(iΣ2_sunset_scaled) == -1
        @test KC.large_n_order(iΣ1_scaled) > KC.large_n_order(iΣ2_sunset_scaled)

        # Full 2-loop 1PI SelfEnergy: filter_large_n separates LO double-tadpole (O(N^0))
        # from NLO sunset (O(N^-1)).
        Σ2_full = SelfEnergy(G2)
        iΣ2_full_scaled = KC.contract_internal_indices(Σ2_full, model_large_n)
        @test KC.large_n_order(iΣ2_full_scaled) == 0

        lo_Σ2 = KC.filter_large_n(iΣ2_full_scaled; max_subleading=0)
        nlo_Σ2 = KC.filter_large_n(iΣ2_full_scaled; max_subleading=1)

        # Collisional Keldysh self-energy enters only at NLO (sunset); LO double-tadpole is purely local.
        @test isempty(KC.keldysh_component(lo_Σ2))
        @test !isempty(KC.keldysh_component(nlo_Σ2))
        @test !isempty(KC.retarded_component(lo_Σ2))
        @test length(KC.retarded_component(lo_Σ2)) < length(KC.retarded_component(nlo_Σ2))
        for term in KC.indexed_terms(KC.retarded_component(lo_Σ2))
            @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1 // 9, :N)
        end
    end

    @testset "Symmetric phase: 1-loop 4-point vertex Gamma^(4) and 2PI Bethe-Salpeter kernel" begin
        # Real-scalar Keldysh phi^4 vertex built from neutral combinations (c + bar(c)), (q + bar(q)).
        φc = c + bar(c)
        φq = q + bar(q)
        L_phi4 = ChargedInteractionLagrangian(
            -(1 // 24) * (φc^3 * φq + φc * φq^3), lb_φ => 0; parameter=:λ
        )

        # Tree-level 4-point vertex: 3! * (-1/24) = -1/4.
        Γ4_tree = KC.effective_vertex(L_phi4, (c, c, c, q), Val(1), Val(0))
        @test KC.order(Γ4_tree) == 1
        @test KC.external_legs(Γ4_tree) == 4
        @test length(Γ4_tree) == 1
        @test only(values(KC.vertex_terms(Γ4_tree))) == -1 // 4

        # 1-loop 4-point 1PI vertex Gamma^(4): s, t, u-channel fish diagrams [2] with exact crossing symmetry.
        Γ4_1loop = KC.effective_vertex(L_phi4, (c, c, c, q), Val(2), Val(2))
        @test KC.order(Γ4_1loop) == 2
        @test KC.external_legs(Γ4_1loop) == 4
        @test collect(only(keys(topologies(Γ4_1loop)))) == [2]
        @test KC.vertex_component(Γ4_1loop, (Classical, Classical, Classical, Quantum)) ==
            Γ4_1loop

        ch_sums = Dict{Symbol,Complex{Rational{Int}}}(:s => 0, :t => 0, :u => 0)
        for (diag, coeff) in Γ4_1loop
            pos = [leg.position for leg in diag.legs]
            ch = if pos[1] == pos[2] && pos[3] == pos[4] && pos[1] != pos[3]
                :s
            elseif pos[1] == pos[3] && pos[2] == pos[4] && pos[1] != pos[2]
                :t
            elseif pos[1] == pos[4] && pos[2] == pos[3] && pos[1] != pos[2]
                :u
            else
                :other
            end
            @test ch in (:s, :t, :u)
            ch_sums[ch] += coeff
        end
        @test ch_sums[:s] == -im // 4
        @test ch_sums[:s] == ch_sums[:t]
        @test ch_sums[:s] == ch_sums[:u]

        # Exact 1/2 symmetry factor on the physical odd-in-q Keldysh quartic action L_sym:
        # for (c, c, bar(c), bar(q)), the particle-particle ladder (parallel lines, symmetry factor 1/2)
        # sums to -im, half the magnitude of each particle-hole bubble (antiparallel lines, -2im).
        Γ4_sym_1loop = KC.effective_vertex(L_sym, (c, c, bar(c), bar(q)), Val(2), Val(2))
        pp_sum = sum(
            v for (d, v) in Γ4_sym_1loop if d.legs[1].position == d.legs[2].position
        )
        ph_t_sum = sum(
            v for (d, v) in Γ4_sym_1loop if d.legs[1].position == d.legs[3].position
        )
        ph_u_sum = sum(
            v for (d, v) in Γ4_sym_1loop if d.legs[1].position == d.legs[4].position
        )
        @test pp_sum == -im
        @test ph_t_sum == -2im
        @test ph_u_sum == -2im
        @test 2 * pp_sum == ph_t_sum

        # 2PI Bethe-Salpeter kernel Lambda = delta Sigma / delta G:
        # (a) Local contact kernel from a formal single-monomial 2PI figure-8 probe.
        L_fig8_probe = InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
        Γ2_fig8_probe = TwoPIEffectiveAction(L_fig8_probe, Val(1), Val(2))
        Λ_contact = KC.bethe_salpeter_kernel(Γ2_fig8_probe, lb_φ, lb_φ)
        @test KC.order(Λ_contact) == 1
        @test KC.target_families(Λ_contact) == (lb_φ, lb_φ)
        @test length(Λ_contact) == 4
        @test all(v == -im for v in values(KC.bethe_salpeter_terms(Λ_contact)))
        @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_fig8_probe, lb_φ), lb_φ) ==
            Λ_contact

        Λ_contact_phys = KC.physical_bethe_salpeter_kernel(Λ_contact)
        @test length(Λ_contact_phys) == 3
        @test Λ_contact_phys == KC.bethe_salpeter_kernel(SelfEnergy(Γ2_fig8_probe), lb_φ)
        @test isempty(
            KC.bethe_salpeter_component(
                Λ_contact_phys, (Classical, Classical, Quantum, Quantum)
            ),
        )

        # (b) 1-loop exchange kernel from 2PI basketball.
        Γ2_bball = TwoPIEffectiveAction(L_sym, Val(2), Val(4))
        Λ_exch = KC.bethe_salpeter_kernel(Γ2_bball, lb_φ, lb_φ)
        @test KC.order(Λ_exch) == 2
        @test !isempty(Λ_exch)
        @test collect(only(keys(topologies(Λ_exch)))) == [2]
        @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_bball, lb_φ), lb_φ) == Λ_exch

        Λ_exch_phys = KC.physical_bethe_salpeter_kernel(Λ_exch)
        Λ_exch_from_Σ = KC.bethe_salpeter_kernel(SelfEnergy(Γ2_bball), lb_φ)
        @test !isempty(Λ_exch_from_Σ)
        phys_terms = KC.bethe_salpeter_terms(Λ_exch_phys)
        for (diag, coeff) in Λ_exch_from_Σ
            @test haskey(phys_terms, diag)
            @test phys_terms[diag] == coeff
        end
    end

    @testset "Broken phase (phi -> phi_0 + delta phi): tree, 1-loop Hartree 3:1 ratio, and 2PI EOM" begin
        # -(1/4!)(phi_+^4 - phi_-^4) = -(1/12)(phi_c^3 phi_q + phi_c phi_q^3)
        L_real = -(1 // 12) * (c^3 * q + c * q^3)
        shifted = KC.shift_field(L_real, lb_φ => :φ; is_real=true)

        φc = KC.BackgroundField(:φ, Classical; is_real=true)
        φq = KC.BackgroundField(:φ, Quantum; is_real=true)

        @test KC.classical_lagrangian(shifted) == -(1 // 12) * (φc^3 * φq + φc * φq^3)

        # 1-point EOM: tree -(1/12) phi_c^3 + 1-loop Hartree tadpole -(i/4) phi_c G^K (exact 3:1 ratio).
        eom = KC.one_point_eom(shifted, φq; parameter=:λ)
        @test KC.tree_level_eom(eom) == -(1 // 12) * φc^3

        tads = KC.tadpole_terms(eom)
        @test length(tads) == 1
        tad_key, tad_coeff = only(tads)
        @test tad_key.kind === KC.TadpoleKind.Anomalous
        @test tad_coeff == -(im // 4) * φc
        @test tad_coeff * φc^2 == 3 * im * KC.tree_level_eom(eom)

        # 2PI sunset condensate EOM from the cubic fluctuation sector of shifted quartic theory.
        L_paired_shifted = KC.shift_field(L_sym, lb_φ => :φ; is_real=true)
        L3_full = KC.fluctuation_sector(L_paired_shifted, 3; physical_background=false)
        Γ2_cubic = TwoPIEffectiveAction(L3_full, Val(2), Val(3))
        eom_2pi = KC.one_point_eom(Γ2_cubic, φq)
        @test !iszero(eom_2pi)
        @test KC.order(eom_2pi) == 2
        @test length(eom_2pi) == 6
        eom_coeffs = collect(values(KC.twopi_eom_terms(eom_2pi)))
        @test count(v -> v == (1 // 2) * φc, eom_coeffs) == 4
        @test count(v -> v == 1 * φc, eom_coeffs) == 2
    end
end

# =========================================================================================
# 2. Griffin (1996), Phys. Rev. B 53, 9341
#    & Proukakis & Jackson (2008), J. Phys. B 41, 203002
#    Dilute Bose-Einstein Condensate: GP + Hartree-Fock-Popov + Beliaev-Landau 2PI
# =========================================================================================
@testset "Griffin (1996) & Proukakis & Jackson (2008): Dilute BEC (GP + HFP + Beliaev-Landau)" begin
    c, q = lb_ψ[Classical], lb_ψ[Quantum]
    # -(g/2)(|psi_+|^4 - |psi_-|^4) in Keldysh (cl, q) basis.
    L_bec = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    L_shifted = KC.shift_field(L_bec, lb_ψ => :φ)

    φc = KC.BackgroundField(:φ, Classical)
    φq = KC.BackgroundField(:φ, Quantum)

    @testset "Gross-Pitaevskii tree level and 1-loop Hartree-Fock-Popov 2:1 ratio" begin
        eom = KC.one_point_eom(L_shifted, bar(φq))

        # Exact tree-level GP term: -(1/2) |phi_c|^2 phi_c (= -sqrt(2) |phi_0|^2 phi_0).
        @test KC.tree_level_eom(eom) == -(1 // 2) * φc^2 * bar(φc)

        # Exact 1-loop HFP terms: normal density -i phi_c G^K and anomalous pairing -(i/2) bar(phi_c) F^K.
        tads = KC.tadpole_terms(eom)
        @test length(tads) == 2

        normal_coeff = only([v for (k, v) in tads if k.kind === KC.TadpoleKind.Normal])
        anom_coeff = only([v for (k, v) in tads if k.kind === KC.TadpoleKind.Anomalous])
        @test normal_coeff == -im * φc
        @test anom_coeff == -(im // 2) * bar(φc)

        # Exact 2:1 HFP ratio corresponding to 2 g n_tilde phi_0 + g m_tilde phi_0^*.
        @test normal_coeff * bar(φc) == 2 * anom_coeff * φc
    end

    @testset "2PI Beliaev-Landau self-energy and coupled 2PI condensate EOM" begin
        # Cubic fluctuation sector at physical background (phi_q = 0) gives Beliaev-Landau self-energy.
        L3_phys = KC.fluctuation_sector(L_shifted, 3; physical_background=true)
        Γ2_BL = TwoPIEffectiveAction(L3_phys, Val(2), Val(3))
        @test !iszero(Γ2_BL)
        @test KC.order(Γ2_BL) == 2

        Σ_BL = SelfEnergy(Γ2_BL, lb_ψ)
        abs2_φc = φc * bar(φc)

        # Exact diagram counts: 3 retarded, 3 advanced, 6 keldysh.
        @test length(KC.retarded_component(Σ_BL)) == 3
        @test length(KC.advanced_component(Σ_BL)) == 3
        @test length(KC.keldysh_component(Σ_BL)) == 6

        # Exact background-polynomial coefficients proportional to |phi_c|^2.
        ret_coeffs = [v for (_, v) in KC.retarded_component(Σ_BL)]
        adv_coeffs = [v for (_, v) in KC.advanced_component(Σ_BL)]
        kel_coeffs = [v for (_, v) in KC.keldysh_component(Σ_BL)]

        @test all(v == im * abs2_φc for v in ret_coeffs)
        @test all(v == im * abs2_φc for v in adv_coeffs)
        @test count(v -> v == (im // 2) * abs2_φc, kel_coeffs) == 3
        @test count(v -> v == im * abs2_φc, kel_coeffs) == 3

        # Exact Keldysh Hermiticity of the Beliaev-Landau self-energy.
        @test isequal(adjoint(KC.advanced_component(Σ_BL)), KC.retarded_component(Σ_BL))
        @test isequal(adjoint(KC.keldysh_component(Σ_BL)), -1 * KC.keldysh_component(Σ_BL))

        # Coupled 2PI condensate EOM: delta Gamma_2[phi, G] / delta bar(phi_q) |_{phi_q = 0}.
        L3_full = KC.fluctuation_sector(L_shifted, 3; physical_background=false)
        Γ2_BL_full = TwoPIEffectiveAction(L3_full, Val(2), Val(3))
        eom_2pi = KC.one_point_eom(Γ2_BL_full, bar(φq))

        @test !iszero(eom_2pi)
        @test length(eom_2pi) == 3
        @test KC.order(eom_2pi) == 2
        @test KC.field_families(eom_2pi) == [lb_ψ]

        eom_coeffs = collect(values(KC.twopi_eom_terms(eom_2pi)))
        @test count(v -> v == (1 // 2) * φc, eom_coeffs) == 2
        @test count(v -> v == 1 * φc, eom_coeffs) == 1
    end
end

# =========================================================================================
# 3. Kamenev (2011), Field Theory of Non-Equilibrium Systems (Ch. 5 & Ch. 9)
#    & Botermans & Malfliet (1990), Phys. Rep. 198, 115
#    Non-local Hartree-Fock & Inhomogeneous Kadanoff-Baym Gradient Expansion
# =========================================================================================
@testset "Kamenev (2011) & Botermans & Malfliet (1990): Non-local HF & Inhomogeneous KB" begin
    @testset "Non-local 2-body Hartree-Fock: Boson V(0)+V(k-q), Fermion V(0)-V(k-q), Pauli & SU(N)" begin
        cb, qb = lb_φ[Classical], lb_φ[Quantum]
        ρb_cl = bar(cb) * cb + bar(qb) * qb
        ρb_qu = bar(cb) * qb + bar(qb) * cb

        yukawa(p) = 1.0 / (p^2 + 1.2^2)
        V = KC.transfer_kernel(:V, yukawa; transfer_slots=[1, 2], symmetric=true)

        # Bosonic non-local 2-body interaction.
        L_b_nl =
            (-1 // 4) * KC.nonlocal_vertex(V, ρb_cl, ρb_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρb_qu, ρb_cl)
        ΣF_b = SelfEnergy(KC.fourier_dressed_propagator(L_b_nl, Val(3)))
        _, b_contribs = only(KC.retarded_component(ΣF_b))
        @test length(b_contribs) == 2

        zero_q = KC.LinearMomentum([0, 0])
        exch_q = KC.LinearMomentum([1, -1])
        b_hartree = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [zero_q], b_contribs)
        )
        b_fock = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [exch_q], b_contribs)
        )
        @test b_fock.coefficient == b_hartree.coefficient

        basis_vals = [2.1, -0.4]
        b_hf_val =
            KC.evaluate_nonlocal_contribution(V, b_hartree, basis_vals) +
            KC.evaluate_nonlocal_contribution(V, b_fock, basis_vals)
        @test isapprox(
            b_hf_val,
            b_hartree.coefficient * (yukawa(0.0) + yukawa(2.1 - (-0.4)));
            rtol=1e-12,
        )

        # Fermionic non-local 2-body interaction.
        ψ1, ψ2 = lb_f[One], lb_f[Two]
        ρf_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
        ρf_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2
        L_f_nl =
            (-1 // 4) * KC.nonlocal_vertex(V, ρf_cl, ρf_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρf_qu, ρf_cl)
        ΣF_f = SelfEnergy(KC.fourier_dressed_propagator(L_f_nl, Val(3)))
        _, f_contribs = only(KC.retarded_component(ΣF_f))
        @test length(f_contribs) == 2

        f_hartree = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [zero_q], f_contribs)
        )
        f_fock = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [exch_q], f_contribs)
        )
        @test f_fock.coefficient == -f_hartree.coefficient
        @test !iszero(f_hartree.coefficient)

        f_hf_val =
            KC.evaluate_nonlocal_contribution(V, f_hartree, basis_vals) +
            KC.evaluate_nonlocal_contribution(V, f_fock, basis_vals)
        @test isapprox(
            f_hf_val,
            f_hartree.coefficient * (yukawa(0.0) - yukawa(2.1 - (-0.4)));
            rtol=1e-12,
        )

        # Exact Pauli exclusion in the local contact limit V(q) = const for spinless fermions.
        const_V = KC.transfer_kernel(:V0, _ -> 2.5; transfer_slots=[1, 2], symmetric=true)
        @test iszero(
            KC.evaluate_nonlocal_contribution(const_V, f_hartree, basis_vals) +
            KC.evaluate_nonlocal_contribution(const_V, f_fock, basis_vals),
        )

        # SU(N) multiplicity: N + 1 for Bosons vs N - 1 for Fermions
        # (N = 1 vanishes for Fermions; spin-1/2 N = 2 gives 2 V(0) - V(k-q) -> factor 1 locally).
        N_poly = KC.flavor_dimension(:N)
        sun_model = KC.SUNModel(:N)

        Lb_loc = InteractionLagrangian(
            -(
                (1 // 2) * (cb^2 + qb^2) * bar(cb) * bar(qb) +
                (1 // 2) * cb * qb * (bar(cb)^2 + bar(qb)^2)
            ),
            :u,
        )
        iΣb_sun = KC.contract_internal_indices(
            SelfEnergy(DressedPropagator(Lb_loc, Val(1), Val(3))), sun_model
        )
        for term in KC.indexed_terms(KC.retarded_component(iΣb_sun))
            @test KC.large_n_factor(term.index_tensor) == N_poly + 1
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 2) == 3
        end

        Lf_loc = InteractionLagrangian(ψ1 * ψ2 * bar(ψ1) * bar(ψ2), :u)
        iΣf_sun = KC.contract_internal_indices(
            SelfEnergy(DressedPropagator(Lf_loc, Val(1), Val(3))), sun_model
        )
        for term in KC.indexed_terms(KC.retarded_component(iΣf_sun))
            @test KC.large_n_factor(term.index_tensor) == N_poly - 1
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 0
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 2) == 1
        end
    end

    @testset "Inhomogeneous Kadanoff-Baym first-gradient LHS & Botermans-Malfliet backflow" begin
        # 2D harmonic trap H(r, p) = (r^2 + p^2) / 2.
        r = (0.8, -0.3)
        p = (-0.6, 1.2)
        r2 = r[1]^2 + r[2]^2
        p2 = p[1]^2 + p[2]^2
        rp = r[1] * p[1] + r[2] * p[2]

        H_trap = KC.WignerPhaseSpaceJet(0.5 * (r2 + p2), r, p)
        f0 = exp(-0.5 * (r2 + p2))
        F_eq = KC.WignerPhaseSpaceJet(
            f0, (-r[1] * f0, -r[2] * f0), (-p[1] * f0, -p[2] * f0)
        )

        # Exact stationary equilibrium in 2D harmonic trap: vlasov_drift_term = 0.
        @test KC.vlasov_drift_term(H_trap, F_eq) ≈ 0.0 atol = 1e-15

        # Breathing-mode streaming algebra on {r^2, r.p, p^2}.
        J_r2 = KC.WignerPhaseSpaceJet(r2, (2 * r[1], 2 * r[2]), (0.0, 0.0))
        J_rp = KC.WignerPhaseSpaceJet(rp, p, r)
        J_p2 = KC.WignerPhaseSpaceJet(p2, (0.0, 0.0), (2 * p[1], 2 * p[2]))
        @test KC.vlasov_drift_term(H_trap, J_r2) ≈ 2.0 * rp atol = 1e-14
        @test KC.vlasov_drift_term(H_trap, J_rp) ≈ p2 - r2 atol = 1e-14
        @test KC.vlasov_drift_term(H_trap, J_p2) ≈ -2.0 * rp atol = 1e-14

        # Mean-field Hartree Vlasov shift Sigma_mf = c_mf * r^2 / 2.
        c_mf = 0.4
        Σ_mf = KC.WignerPhaseSpaceJet(
            0.5 * c_mf * r2, (c_mf * r[1], c_mf * r[2]), (0.0, 0.0)
        )
        @test KC.vlasov_drift_term(H_trap, Σ_mf, J_rp) ≈ p2 - (1.0 + c_mf) * r2 atol = 1e-14

        # Off-shell inhomogeneous equilibrium cancellation (Botermans-Malfliet backflow):
        # {G_0^{-1} - Re Sigma^R, G^K}_PB - {Sigma^K, Re G^R}_PB = 0 with both brackets non-zero.
        G0_inv = KC.WignerPhaseSpaceJet(
            1.4 - 0.5 * (r2 + p2), (-r[1], -r[2]), (-p[1], -p[2])
        )
        M_val = 1.4 - 0.5 * (r2 + p2) - 0.5 * c_mf * r2
        M_dX = (-(1.0 + c_mf) * r[1], -(1.0 + c_mf) * r[2])
        M_dp = (-p[1], -p[2])

        Γ_val = 0.55 + 0.3 * r[1] - 0.2 * p[2]
        Γ_dX = (0.3, 0.0)
        Γ_dp = (0.0, -0.2)
        D_val = M_val^2 + 0.25 * Γ_val^2

        c_re_M = (0.25 * Γ_val^2 - M_val^2) / D_val^2
        c_re_Γ = (-0.5 * M_val * Γ_val) / D_val^2
        c_A_M = (-2.0 * M_val * Γ_val) / D_val^2
        c_A_Γ = (M_val^2 - 0.25 * Γ_val^2) / D_val^2

        G_re_eq = KC.WignerPhaseSpaceJet(
            M_val / D_val,
            (c_re_M * M_dX[1] + c_re_Γ * Γ_dX[1], c_re_M * M_dX[2] + c_re_Γ * Γ_dX[2]),
            (c_re_M * M_dp[1] + c_re_Γ * Γ_dp[1], c_re_M * M_dp[2] + c_re_Γ * Γ_dp[2]),
        )
        F_const = 1.9
        G_K_eq = KC.WignerPhaseSpaceJet(
            -im * F_const * (Γ_val / D_val),
            (
                -im * F_const * (c_A_M * M_dX[1] + c_A_Γ * Γ_dX[1]),
                -im * F_const * (c_A_M * M_dX[2] + c_A_Γ * Γ_dX[2]),
            ),
            (
                -im * F_const * (c_A_M * M_dp[1] + c_A_Γ * Γ_dp[1]),
                -im * F_const * (c_A_M * M_dp[2] + c_A_Γ * Γ_dp[2]),
            ),
        )
        Σ_K_eq = KC.WignerPhaseSpaceJet(
            -im * F_const * Γ_val,
            (-im * F_const * Γ_dX[1], -im * F_const * Γ_dX[2]),
            (-im * F_const * Γ_dp[1], -im * F_const * Γ_dp[2]),
        )

        pb_drift =
            KC.moyal_poisson_bracket(G0_inv, G_K_eq) -
            KC.moyal_poisson_bracket(Σ_mf, G_K_eq)
        pb_backflow = KC.moyal_poisson_bracket(Σ_K_eq, G_re_eq)
        @test abs(pb_drift) > 1e-2
        @test abs(pb_backflow) > 1e-2
        @test KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, G_K_eq, Σ_K_eq, G_re_eq) ≈
            0.0 + 0.0im atol = 1e-14
    end
end

# =========================================================================================
# 4. Stefanucci & van Leeuwen (2013), Nonequilibrium Many-Body Theory (Ch. 5, Table 5.1)
#    & Aoki et al. (2014), Rev. Mod. Phys. 86, 779
#    3-branch Schwinger-Keldysh-Matsubara Contour, Langreth Rules & KMS Boundary Conditions
# =========================================================================================
@testset "Stefanucci & van Leeuwen (2013) & Aoki et al. (2014): 3-branch Matsubara-Keldysh" begin
    @testset "Generalized Langreth rules (all 7 components) and symbolic associativity" begin
        @syms aR aA aL aG aM aRM aLM
        @syms bR bA bL bG bM bRM bLM
        @syms cR cA cL cG cM cRM cLM

        A = KC.MatsubaraKeldyshBlock{Boson}(aR, aA, aL, aG, aM, aRM, aLM)
        B = KC.MatsubaraKeldyshBlock{Boson}(bR, bA, bL, bG, bM, bRM, bLM)
        C = KC.MatsubaraKeldyshBlock{Boson}(cR, cA, cL, cG, cM, cRM, cLM)

        AB = KC.langreth_product(A, B)
        @test isequal(expand(KC.retarded_component(AB)), expand(aR * bR))
        @test isequal(expand(KC.advanced_component(AB)), expand(aA * bA))
        @test isequal(expand(KC.matsubara_component(AB)), expand(aM * bM))
        @test isequal(expand(KC.right_mixing_component(AB)), expand(aR * bRM + aRM * bM))
        @test isequal(expand(KC.left_mixing_component(AB)), expand(aM * bLM + aLM * bA))
        @test isequal(
            expand(KC.lesser_component(AB)), expand(aR * bL + aL * bA - im * aRM * bLM)
        )
        @test isequal(
            expand(KC.greater_component(AB)), expand(aR * bG + aG * bA - im * aRM * bLM)
        )

        lhs = KC.langreth_product(AB, C)
        rhs = KC.langreth_product(A, KC.langreth_product(B, C))
        for acc in (
            KC.retarded_component,
            KC.advanced_component,
            KC.lesser_component,
            KC.greater_component,
            KC.matsubara_component,
            KC.right_mixing_component,
            KC.left_mixing_component,
        )
            @test isequal(expand(acc(lhs)), expand(acc(rhs)))
        end
    end

    @testset "Numerical matrix associativity and t_0 -> -Inf 2-branch Keldysh recovery" begin
        A = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[1.1 + 0.2im 0.25; 0.0 0.75 - 0.15im],
            advanced=ComplexF64[1.1 - 0.2im 0.0; 0.25 0.75 + 0.15im],
            lesser=ComplexF64[0.12im 0.18; -0.18 0.28im],
            matsubara=ComplexF64[-0.55 0.08; 0.08 -0.65],
            right_mixing=ComplexF64[0.18 + 0.1im -0.09; 0.06 0.24 - 0.18im],
            left_mixing=ComplexF64[-0.12 + 0.16im 0.14; 0.22 0.09 + 0.07im],
        )
        B = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[0.8 - 0.12im 0.14; 0.0 0.92 + 0.18im],
            advanced=ComplexF64[0.8 + 0.12im 0.0; 0.14 0.92 - 0.18im],
            lesser=ComplexF64[0.22im -0.11; 0.11 0.16im],
            matsubara=ComplexF64[-0.42 0.06; 0.06 -0.72],
            right_mixing=ComplexF64[0.11 - 0.19im 0.17; -0.08 0.14 + 0.11im],
            left_mixing=ComplexF64[0.27 + 0.06im -0.04; 0.12 0.19 - 0.08im],
        )
        C = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[0.6 + 0.09im -0.15; 0.08 0.65 - 0.06im],
            advanced=ComplexF64[0.6 - 0.09im 0.08; -0.15 0.65 + 0.06im],
            lesser=ComplexF64[0.07im 0.13; -0.09 0.21im],
            matsubara=ComplexF64[-0.35 0.05; 0.05 -0.48],
            right_mixing=ComplexF64[0.14 - 0.07im 0.09; -0.05 0.11 + 0.13im],
            left_mixing=ComplexF64[0.08 + 0.11im -0.06; 0.1 0.06 - 0.05im],
        )
        dt, dtau = 0.05, 0.1

        AB = KC.langreth_convolution(A, B; dt=dt, dtau=dtau)
        @test (KC.greater_component(AB) - KC.lesser_component(AB)) ≈
            (KC.retarded_component(AB) - KC.advanced_component(AB))

        # Matrix associativity: (A o B) o C == A o (B o C).
        @test KC.langreth_convolution(AB, C; dt=dt, dtau=dtau) ≈ KC.langreth_convolution(
            A, KC.langreth_convolution(B, C; dt=dt, dtau=dtau); dt=dt, dtau=dtau
        )

        # Asymptotic t_0 -> -Inf limit recovers standard 2-branch Keldysh Langreth rules.
        A_inf = KC.asymptotic_keldysh_block(A)
        B_inf = KC.asymptotic_keldysh_block(B)
        AB_inf = KC.langreth_convolution(A_inf, B_inf; dt=dt, dtau=dtau)
        @test iszero(KC.right_mixing_component(AB_inf))
        @test iszero(KC.left_mixing_component(AB_inf))
        @test KC.lesser_component(AB_inf) ≈
            dt * (
            KC.retarded_component(A) * KC.lesser_component(B) +
            KC.lesser_component(A) * KC.advanced_component(B)
        )
        @test KC.keldysh_component(AB_inf) ≈
            dt * (
            KC.retarded_component(A) * KC.keldysh_component(B) +
            KC.keldysh_component(A) * KC.advanced_component(B)
        )
        @test (KC.lesser_component(AB) - KC.lesser_component(AB_inf)) ≈
            (-im * dtau) * (KC.right_mixing_component(A) * KC.left_mixing_component(B))
    end

    @testset "KMS boundary conditions for Bosons (xi = +1) and Fermions (xi = -1)" begin
        @test KC.kms_statistics_sign(Boson) == 1
        @test KC.kms_statistics_sign(Fermion) == -1

        ω, β, t, t0, τ_neg = 1.6, 2.1, 0.7, 0.0, -0.5
        for S in (Boson, Fermion)
            ξ = KC.kms_statistics_sign(S)
            n = 1.0 / (exp(β * ω) - ξ)
            G_greater(t1, t2) = -im * (1.0 + ξ * n) * exp(-im * ω * (t1 - t2))
            G_lesser(t1, t2) = -im * ξ * n * exp(-im * ω * (t1 - t2))
            G_M(τ) = τ >= 0 ? -(1.0 + ξ * n) * exp(-ω * τ) : -ξ * n * exp(-ω * τ)
            G_rm(t1, τ) = -im * ξ * n * exp(-im * ω * (t1 - t0)) * exp(ω * τ)
            G_lm(τ, t2) = -im * (1.0 + ξ * n) * exp(-ω * τ) * exp(-im * ω * (t0 - t2))

            @test KC.check_kms_boundary(S, G_M(τ_neg), G_M(τ_neg + β))
            OtherS = S === Boson ? Fermion : Boson
            @test !KC.check_kms_boundary(OtherS, G_M(τ_neg), G_M(τ_neg + β))

            @test KC.check_kms_boundary(
                S;
                gm_tau=G_M(τ_neg),
                gm_tau_plus_beta=G_M(τ_neg + β),
                g_rm_0=G_rm(t, 0.0),
                g_lesser_t0=G_lesser(t, t0),
                g_rm_beta=G_rm(t, β),
                g_greater_t0=G_greater(t, t0),
                g_lm_0=G_lm(0.0, t),
                g_greater_t0_left=G_greater(t0, t),
                g_lm_beta=G_lm(β, t),
                g_lesser_t0_left=G_lesser(t0, t),
            )
        end
    end
end

# =========================================================================================
# 5. Fetter & Walecka (1971) / Bruus & Flensberg (2004)
#    Spin-1/2 Pauli Response & Mixed Bose-Fermi Yukawa / Holstein-Frohlich 2PI
# =========================================================================================
@testset "Fetter & Walecka (1971) / Bruus & Flensberg (2004): Pauli Response & Mixed Yukawa 2PI" begin
    ψ1, ψ2 = lb_f[One], lb_f[Two]
    χc, χq = lb_χ[Classical], lb_χ[Quantum]

    # Hermitian mixed Boson-Fermion Yukawa / Holstein-Frohlich interaction: -g (chi + bar(chi)) bar(psi) psi.
    L_yukawa = ChargedInteractionLagrangian(
        -(
            (1 // 2) * (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (χq + bar(χq)) +
            (1 // 2) * (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (χc + bar(χc))
        ),
        lb_f => 1,
        lb_χ => 0;
        parameter=:g,
    )
    Γ2_yuk = TwoPIEffectiveAction(L_yukawa, Val(2), Val(3))

    @testset "Spin-1/2 Pauli response bubble, 3-vertex spin triangle, and Fierz identity" begin
        # Pauli trace identities and Fierz completeness relation.
        @test KC.pauli_trace(:i, :j) ==
            2 * KC.IndexTensor(KC.KroneckerDelta(:i, :j, :pauli))
        @test KC.pauli_trace(:i, :j, :k) ==
            2im * KC.IndexTensor(KC.LeviCivita(:i, :j, :k, :pauli))

        k_ax = KC.InternalIndex(:k, :pauli)
        α = KC.InternalIndex(:α, :spin)
        β = KC.InternalIndex(:β, :spin)
        γ = KC.InternalIndex(:γ, :spin)
        δ = KC.InternalIndex(:δ, :spin)
        fierz_contracted = KC.contract_indices(
            KC.PauliMatrix(k_ax, α, β) * KC.PauliMatrix(k_ax, γ, δ), [k_ax]
        )
        expected_fierz =
            2 * KC.KroneckerDelta(α, δ) * KC.KroneckerDelta(β, γ) -
            KC.KroneckerDelta(α, β) * KC.KroneckerDelta(γ, δ)
        @test fierz_contracted == expected_fierz
        @test fierz_contracted == KC.fierz_pauli(α, β, γ, δ)
        @test KC.contract_indices(
            KC.PauliMatrix(k_ax, α, β) * KC.PauliMatrix(k_ax, β, γ), [k_ax, β]
        ) == 3 * KC.IndexTensor(KC.KroneckerDelta(α, γ))

        # 1-loop spin-density susceptibility bubble: Tr(sigma^i G sigma^j G) = 2 delta^{ij}
        # evaluated directly on the fermionic polarization loop Sigma_chi of the Yukawa 2PI action.
        Σ_χ_pol = SelfEnergy(Γ2_yuk, lb_χ)
        iΣ_χ_pol = KC.contract_internal_indices(Σ_χ_pol, KC.PauliSpinModel(:polarization))
        @test !isempty(KC.retarded_component(iΣ_χ_pol))
        expected_bubble = 2 * KC.IndexTensor(KC.KroneckerDelta(:i, :j, :pauli))
        for term in KC.indexed_terms(KC.retarded_component(iΣ_χ_pol))
            @test term.index_tensor == expected_bubble
        end

        # 3-vertex spin triangle: Tr(sigma^i G sigma^j G sigma^k G) = 2i eps^{ijk}
        # alongside the 1-loop 3-boson triangle vertex topology [1, 1, 1].
        Γ3_χ = KC.effective_vertex(L_yukawa, (χc, χc, χq), Val(3), Val(3))
        @test !isempty(Γ3_χ)
        @test collect(only(keys(topologies(Γ3_χ)))) == [1, 1, 1]

        i_ax = KC.InternalIndex(:i, :pauli)
        j_ax = KC.InternalIndex(:j, :pauli)
        tri_trace = KC.contract_indices(
            KC.PauliMatrix(i_ax, α, β) *
            KC.PauliMatrix(j_ax, β, γ) *
            KC.PauliMatrix(k_ax, γ, α),
            [α, β, γ],
        )
        @test tri_trace == 2im * KC.IndexTensor(KC.LeviCivita(:i, :j, :k, :pauli))
    end

    @testset "Mixed Bose-Fermi Yukawa / Holstein-Frohlich 2PI: Migdal SE, polarization, OBE & export" begin
        @test KC.statistics(L_yukawa) === Mixed
        @test !isempty(KC.twopi_terms(Γ2_yuk))

        # 1-loop Migdal fermion self-energy (fermionic -i functional derivative, upper-triangular LO matrix).
        Σ_ψ = SelfEnergy(Γ2_yuk, lb_f)
        @test !isempty(KC.retarded_component(Σ_ψ))
        @test !isempty(KC.advanced_component(Σ_ψ))
        @test !isempty(KC.keldysh_component(Σ_ψ))
        @test isempty(KC.matrix(Σ_ψ)[2, 1])

        # Boson polarization bubble (bosonic +i functional derivative, bosonic Keldysh matrix [[0,A],[R,K]]).
        Σ_χ = SelfEnergy(Γ2_yuk, lb_χ)
        @test !isempty(KC.retarded_component(Σ_χ))
        @test !isempty(KC.advanced_component(Σ_χ))
        @test !isempty(KC.keldysh_component(Σ_χ))
        @test isempty(KC.matrix(Σ_χ)[1, 1])

        # Closed fermion loop contributes an exact -1 relative to the identical bosonic particle-hole bubble.
        bc, bq = lb_b[Classical], lb_b[Quantum]
        L_yukawa_boson = ChargedInteractionLagrangian(
            -(
                (1 // 2) * (bar(bc) * bq + bar(bq) * bc) * (χc + bar(χc)) +
                (1 // 2) * (bar(bc) * bc + bar(bq) * bq) * (χq + bar(χq))
            ),
            lb_b => 1,
            lb_χ => 0;
            parameter=:g,
        )
        Σ_χ_boson = SelfEnergy(TwoPIEffectiveAction(L_yukawa_boson, Val(2), Val(3)), lb_χ)
        fermion_pol_sum = sum(last, KC.retarded_component(Σ_χ))
        boson_pol_sum = sum(last, KC.retarded_component(Σ_χ_boson))
        @test !iszero(fermion_pol_sum)
        @test fermion_pol_sum == -boson_pol_sum

        # One-boson-exchange Bethe-Salpeter kernel:
        # bethe_salpeter_kernel(Gamma2, psi, psi) == bethe_salpeter_kernel(twopi_self_energy(Gamma2, psi), psi).
        Λ_obe = KC.bethe_salpeter_kernel(Γ2_yuk, lb_f, lb_f)
        @test KC.statistics(Λ_obe) === Mixed
        @test KC.order(Λ_obe) == 2
        @test !isempty(Λ_obe)
        @test collect(only(keys(topologies(Λ_obe)))) == [1]
        @test Λ_obe == KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_yuk, lb_f), lb_f)

        Λ_obe_phys = KC.physical_bethe_salpeter_kernel(Λ_obe)
        Λ_obe_from_Σ = KC.bethe_salpeter_kernel(Σ_ψ, lb_f)
        @test !isempty(Λ_obe_from_Σ)
        obe_phys_terms = KC.bethe_salpeter_terms(Λ_obe_phys)
        for (diag, coeff) in Λ_obe_from_Σ
            @test haskey(obe_phys_terms, diag)
            @test obe_phys_terms[diag] == coeff
        end

        # TikZ and SVG diagram export smoke check on the Migdal fermion self-energy.
        tikz_migdal = KC.to_tikz(Σ_ψ; component=:retarded)
        @test occursin("\\begin{tikzpicture}", tikz_migdal)
        @test occursin("\\begin{feynman}", tikz_migdal)
        @test occursin("fermion", tikz_migdal)
        @test occursin("boson", tikz_migdal)
        @test occursin("\\end{tikzpicture}", tikz_migdal)

        svg_migdal = KC.to_svg(Σ_ψ; component=:retarded)
        @test startswith(svg_migdal, "<svg ")
        @test endswith(svg_migdal, "</svg>")
        @test occursin("<polygon ", svg_migdal)
        @test occursin("stroke-dasharray", svg_migdal)
    end
end
