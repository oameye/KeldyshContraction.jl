using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian, ChargedInteractionLagrangian
using KeldyshContraction: topologies
import KeldyshContraction as KC

@qfields cf_ϕ::Boson cf_ψ::Fermion cf_χ::Boson

function _only_graph_contribs(collection)
    @test length(collection) == 1
    graph, contribs = only(collection)
    return graph, contribs
end

@testset "Part A: Non-local Hartree-Fock with SU(N), O(N), and PauliSpinModel" begin
    N_poly = KC.flavor_dimension(:N)
    delta_ab = KC.IndexTensor(KC.KroneckerDelta(:a, :b, :flavor))
    zero_q = KC.LinearMomentum([0, 0])
    exchange_q = KC.LinearMomentum([1, -1])

    @testset "SU(N) and O(N) Boson non-local Hartree-Fock: N V(0) + V(k - q)" begin
        c, q = cf_ϕ[Classical], cf_ϕ[Quantum]
        ρ_cl = bar(c) * c + bar(q) * q
        ρ_qu = bar(c) * q + bar(q) * c

        yukawa(p) = 1.0 / (p^2 + 1.5^2)
        V = KC.transfer_kernel(:V, yukawa; transfer_slots=[1, 2], symmetric=true)
        L_b =
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_cl, ρ_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_qu, ρ_cl)

        GF_b = KC.fourier_dressed_propagator(L_b, Val(3))
        ΣF_b = SelfEnergy(GF_b)

        model_sun = KC.SUNModel(:N)
        iGF_b = @inferred KC.contract_internal_indices(GF_b, model_sun)
        iΣF_b = @inferred KC.contract_internal_indices(ΣF_b, model_sun)

        @test KC.order(iΣF_b) == 1
        @test KC.statistics(iΣF_b) === Boson
        @test KC.vertex_kernel(iΣF_b) == V
        @test KC.target_family(iΣF_b) == cf_ϕ
        @test KC.retarded_component(iΣF_b) === iΣF_b.retarded
        @test KC.advanced_component(iΣF_b) === iΣF_b.advanced
        @test KC.keldysh_component(iΣF_b) === iΣF_b.keldysh
        @test KC.retarded_component(iGF_b) === iGF_b.retarded
        @test iΣF_b == KC.contract_internal_indices(ΣF_b, model_sun)
        @test hash(iΣF_b) == hash(KC.contract_internal_indices(ΣF_b, model_sun))
        @test iGF_b == KC.contract_internal_indices(GF_b, model_sun)
        @test hash(iGF_b) == hash(KC.contract_internal_indices(GF_b, model_sun))

        _, contribs = _only_graph_contribs(KC.retarded_component(iΣF_b))
        @test length(contribs) == 2

        hartree = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [zero_q], contribs)
        )
        fock = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [exchange_q], contribs)
        )

        @test hartree.index_tensor == N_poly * delta_ab
        @test fock.index_tensor == delta_ab
        @test KC.large_n_factor(hartree) == N_poly
        @test KC.large_n_factor(fock) == KC.FlavorPolynomial(1, :N)
        @test fock.coefficient == hartree.coefficient

        # DressedPropagator produces matching Hartree (N) and Fock (1) flavor factors on every graph.
        @test !isempty(KC.retarded_component(iGF_b))
        for (_, g_contribs) in KC.retarded_component(iGF_b)
            g_hartree = only(
                filter(x -> KC.vertex_arguments(x.vertex_factor) == [zero_q], g_contribs)
            )
            g_fock = only(
                filter(
                    x -> KC.vertex_arguments(x.vertex_factor) == [exchange_q], g_contribs
                ),
            )
            @test g_hartree.index_tensor == N_poly * delta_ab
            @test g_fock.index_tensor == delta_ab
        end

        # Numeric @inferred evaluation: hartree.coefficient * (N * V(0) + V(k - q)).
        basis_vals = [2.3, 0.7]
        for N_val in (1, 2, 4)
            total =
                @inferred(
                    KC.evaluate_nonlocal_contribution(V, hartree, basis_vals, N_val)
                ) + @inferred(KC.evaluate_nonlocal_contribution(V, fock, basis_vals, N_val))
            expected = hartree.coefficient * (N_val * yukawa(0.0) + yukawa(2.3 - 0.7))
            @test isapprox(total, expected; rtol=1e-12)
        end

        # N = 1 matches unindexed evaluate_nonlocal_contribution identically.
        _, raw_contribs = _only_graph_contribs(KC.retarded_component(ΣF_b))
        raw_sum = sum(
            KC.evaluate_nonlocal_contribution(V, x, basis_vals) for x in raw_contribs
        )
        n1_sum = sum(
            KC.evaluate_nonlocal_contribution(V, x, basis_vals, 1) for x in contribs
        )
        @test isapprox(n1_sum, raw_sum; rtol=1e-12)

        # Concrete SUNModel(3) evaluates without explicit flavor_value; symbolic requires it.
        @test_throws ArgumentError KC.evaluate_nonlocal_contribution(V, hartree, basis_vals)
        iΣF_b3 = @inferred KC.contract_internal_indices(ΣF_b, KC.SUNModel(3))
        _, c3 = _only_graph_contribs(KC.retarded_component(iΣF_b3))
        val3 = sum(
            @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for x in c3
        )
        @test isapprox(
            val3, hartree.coefficient * (3 * yukawa(0.0) + yukawa(2.3 - 0.7)); rtol=1e-12
        )

        # O(N) large-N scaling with coupling_power = -1: Hartree is LO O(N^0), Fock is NLO O(N^-1).
        iΣF_on = @inferred KC.contract_internal_indices(
            ΣF_b, KC.ONModel(:N; coupling_power=-1)
        )
        @test KC.large_n_order(iΣF_on) == 0
        lo = KC.filter_large_n(iΣF_on; max_subleading=0)
        nlo = KC.filter_large_n(iΣF_on; max_subleading=1)
        _, lo_c = _only_graph_contribs(KC.retarded_component(lo))
        _, nlo_c = _only_graph_contribs(KC.retarded_component(nlo))
        @test length(lo_c) == 1
        @test KC.vertex_arguments(only(lo_c).vertex_factor) == [zero_q]
        @test KC.large_n_factor(only(lo_c)) == KC.FlavorPolynomial(1, :N)
        @test length(nlo_c) == 2
        @test KC.filter_large_n(
            ΣF_b, KC.ONModel(:N; coupling_power=-1); max_subleading=0
        ) == lo
    end

    @testset "SU(N) Fermion Coulomb Hartree-Fock (N V(0) - V(k - q)) & Pauli exclusion" begin
        ψ1, ψ2 = cf_ψ[One], cf_ψ[Two]
        ρ_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
        ρ_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2

        coulomb(p) = 1.0 / (p^2 + 0.5^2)
        V = KC.transfer_kernel(:V, coulomb; transfer_slots=[1, 2], symmetric=true)
        L_f =
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_cl, ρ_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_qu, ρ_cl)

        GF_f = KC.fourier_dressed_propagator(L_f, Val(3))
        ΣF_f = SelfEnergy(GF_f)

        iΣF_f = @inferred KC.contract_internal_indices(ΣF_f, KC.SUNModel(:N))
        _, contribs = _only_graph_contribs(KC.retarded_component(iΣF_f))
        @test length(contribs) == 2

        hartree = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [zero_q], contribs)
        )
        fock = only(
            filter(x -> KC.vertex_arguments(x.vertex_factor) == [exchange_q], contribs)
        )

        @test hartree.index_tensor == N_poly * delta_ab
        @test fock.index_tensor == delta_ab
        @test fock.coefficient == -hartree.coefficient

        # Spin-1/2 (N = 2) Coulomb Hartree-Fock: 2 V(0) - V(k - q) in one call.
        basis_vals = [1.8, -0.6]
        hf_n2 =
            @inferred(KC.evaluate_nonlocal_contribution(V, hartree, basis_vals, 2)) +
            @inferred(KC.evaluate_nonlocal_contribution(V, fock, basis_vals, 2))
        @test isapprox(
            hf_n2,
            hartree.coefficient * (2 * coulomb(0.0) - coulomb(1.8 - (-0.6)));
            rtol=1e-12,
        )

        # Concrete SUNModel(2) gives the exact same spin-1/2 Coulomb Hartree-Fock result.
        iΣF_spin_half = @inferred KC.contract_internal_indices(ΣF_f, KC.SUNModel(2))
        _, c_half = _only_graph_contribs(KC.retarded_component(iΣF_spin_half))
        hf_n2_concrete = sum(
            @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for x in c_half
        )
        @test isapprox(hf_n2_concrete, hf_n2; rtol=1e-12)

        # N = 1 spinless fermion: V(0) - V(k - q), vanishing identically in the contact limit.
        const_V = KC.transfer_kernel(:V0, _ -> 3.7; transfer_slots=[1, 2], symmetric=true)
        contact_n1 =
            KC.evaluate_nonlocal_contribution(const_V, hartree, basis_vals, 1) +
            KC.evaluate_nonlocal_contribution(const_V, fock, basis_vals, 1)
        @test iszero(contact_n1)

        # Contact limit at N = 2 gives (2 - 1) * V(0) = V(0) (opposite-spin Hubbard interaction).
        contact_n2 =
            KC.evaluate_nonlocal_contribution(const_V, hartree, basis_vals, 2) +
            KC.evaluate_nonlocal_contribution(const_V, fock, basis_vals, 2)
        @test isapprox(contact_n2, hartree.coefficient * 3.7; rtol=1e-12)

        # PauliSpinModel(:exchange): Hartree vanishes (Tr(sigma^k) = 0), only Fock survives with 3 delta_{ab}.
        iΣF_pauli = @inferred KC.contract_internal_indices(
            ΣF_f, KC.PauliSpinModel(:exchange)
        )
        _, p_contribs = _only_graph_contribs(KC.retarded_component(iΣF_pauli))
        @test length(p_contribs) == 1
        p_fock = only(p_contribs)
        @test KC.vertex_arguments(p_fock.vertex_factor) == [exchange_q]
        @test p_fock.index_tensor == 3 * KC.IndexTensor(KC.KroneckerDelta(:a, :b, :spin))
        p_val = @inferred KC.evaluate_nonlocal_contribution(V, p_fock, basis_vals)
        @test isapprox(p_val, -3 * hartree.coefficient * coulomb(1.8 - (-0.6)); rtol=1e-12)

        # PauliSpinModel(:polarization) and ONModel are rejected on fermionic bilocal quartic vertices.
        @test_throws ArgumentError KC.contract_internal_indices(
            ΣF_f, KC.PauliSpinModel(:polarization)
        )
        @test_throws ArgumentError KC.contract_internal_indices(ΣF_f, KC.ONModel(:N))

        # Non-transfer Val(4) kernel is rejected to prevent double-counting Hartree+Fock.
        c, q = cf_ϕ[Classical], cf_ϕ[Quantum]
        V4 = KC.VertexKernel(:V4, (p1, p2, p3, p4) -> p1 + p2 + p3 + p4, Val(4))
        L4 = KC.NonLocalVertex(V4, [bar(c), c, bar(q), c]; coefficient=-1 // 2)
        Σ4 = SelfEnergy(KC.fourier_dressed_propagator(L4, Val(3)))
        @test_throws ArgumentError KC.contract_internal_indices(Σ4, KC.SUNModel(:N))
    end

    @testset "Mixed Bose-Fermi non-local vertex with flavored fermion + flavorless boson" begin
        ψ1, ψ2 = cf_ψ[One], cf_ψ[Two]
        χc, χq = cf_χ[Classical], cf_χ[Quantum]
        ρ_ψ_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
        ρ_ψ_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2
        ρ_χ_cl = bar(χc) * χc + bar(χq) * χq
        ρ_χ_qu = bar(χc) * χq + bar(χq) * χc

        V = KC.transfer_kernel(
            :Vbf, q -> 2.0 / (1.0 + q^2); transfer_slots=[1, 2], symmetric=true
        )
        L_bf =
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_ψ_cl, ρ_χ_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_ψ_qu, ρ_χ_cl)

        Σ_ψ = SelfEnergy(KC.fourier_dressed_propagator(L_bf, Val(3); target=cf_ψ))
        Σ_χ = SelfEnergy(KC.fourier_dressed_propagator(L_bf, Val(3); target=cf_χ))

        model = KC.SUNModel(:N; flavored=[cf_ψ])
        iΣ_ψ = @inferred KC.contract_internal_indices(Σ_ψ, model)
        iΣ_χ = @inferred KC.contract_internal_indices(Σ_χ, model)

        # External flavored fermion with flavorless boson loop -> 1 * delta_{ab}.
        _, ψ_c = _only_graph_contribs(KC.retarded_component(iΣ_ψ))
        @test only(ψ_c).index_tensor == delta_ab

        # External flavorless boson with flavored fermion loop -> N (pure scalar).
        _, χ_c = _only_graph_contribs(KC.retarded_component(iΣ_χ))
        @test only(χ_c).index_tensor == KC.IndexTensor(N_poly)
    end

    @testset "2-loop (O=2) non-local RPA bubble, sunset exchange, and double-tadpole" begin
        c, q = cf_ϕ[Classical], cf_ϕ[Quantum]
        ρb_cl = bar(c) * c + bar(q) * q
        ρb_qu = bar(c) * q + bar(q) * c

        ψ1, ψ2 = cf_ψ[One], cf_ψ[Two]
        ρf_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
        ρf_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2

        yukawa(p) = 1.0 / (p^2 + 0.8^2)
        V = KC.transfer_kernel(:Vyuk2, yukawa; transfer_slots=[1, 2], symmetric=true)
        L_b =
            (-1 // 4) * KC.nonlocal_vertex(V, ρb_cl, ρb_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρb_qu, ρb_cl)
        L_f =
            (-1 // 4) * KC.nonlocal_vertex(V, ρf_cl, ρf_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρf_qu, ρf_cl)

        GF2_b = KC.fourier_dressed_propagator(L_b, Val(2), Val(5))
        ΣF2_b = SelfEnergy(GF2_b)
        GF2_f = KC.fourier_dressed_propagator(L_f, Val(2), Val(5))
        ΣF2_f = SelfEnergy(GF2_f)

        model_sun = KC.SUNModel(:N)
        iΣF2_b = @inferred KC.contract_internal_indices(ΣF2_b, model_sun)
        iΣF2_f = @inferred KC.contract_internal_indices(ΣF2_f, model_sun)
        iGF2_f = @inferred KC.contract_internal_indices(GF2_f, model_sun)
        @test KC.order(iΣF2_b) == 2
        @test KC.order(iΣF2_f) == 2
        @test KC.order(iGF2_f) == 2

        target_types = [
            KC.PropagatorType.Retarded,
            KC.PropagatorType.Retarded,
            KC.PropagatorType.Advanced,
        ]
        is_rra_sunset(g) =
            collect(g.coordinate.topology) == [3] &&
            [KC.propagator_type(e) for e in KC.contractions(g.coordinate)] == target_types
        is_rpa(contrib) = begin
            vfs = KC.vertex_factors(contrib)
            only(KC.vertex_arguments(vfs[1])) == only(KC.vertex_arguments(vfs[2]))
        end

        _, b_sunset_cs = only(
            filter(p -> is_rra_sunset(p[1]), collect(KC.retarded_component(iΣF2_b)))
        )
        _, f_sunset_cs = only(
            filter(p -> is_rra_sunset(p[1]), collect(KC.retarded_component(iΣF2_f)))
        )
        @test length(b_sunset_cs) == 3
        @test length(f_sunset_cs) == 3

        for cs in (b_sunset_cs, f_sunset_cs)
            for contrib in cs
                @test length(KC.vertex_factors(contrib)) == 2
                @test_throws ArgumentError contrib.vertex_factor
            end
            rpa_terms = filter(is_rpa, cs)
            exch_terms = filter(!is_rpa, cs)
            @test length(rpa_terms) == 2
            @test length(exch_terms) == 1
            @test all(x -> x.index_tensor == N_poly * delta_ab, rpa_terms)
            @test only(exch_terms).index_tensor == delta_ab
        end

        # Quantitative numeric @inferred evaluation of 2-loop Boson and Fermion sunsets.
        k_val, q1_val, q2_val = 2.1, -0.7, 1.3
        basis_vals = [k_val, q1_val, q2_val]
        v1 = yukawa(k_val - q1_val)
        v2 = yukawa(k_val - q2_val)
        for N_val in (1, 2, 4)
            b_val = sum(
                @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals, N_val)) for
                x in b_sunset_cs
            )
            f_val = sum(
                @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals, N_val)) for
                x in f_sunset_cs
            )
            @test isapprox(
                b_val, (-1 // 8) * (N_val * (v1^2 + v2^2) + 2 * v1 * v2); rtol=1e-12
            )
            @test isapprox(
                f_val, (1 // 8) * (N_val * (v1^2 + v2^2) - 2 * v1 * v2); rtol=1e-12
            )
        end

        # N = 1 matches unindexed 2-loop evaluate_nonlocal_contribution identically.
        _, raw_f_cs = only(
            filter(p -> is_rra_sunset(p[1]), collect(KC.retarded_component(ΣF2_f)))
        )
        raw_f_val = sum(
            KC.evaluate_nonlocal_contribution(V, x, basis_vals) for x in raw_f_cs
        )
        n1_f_val = sum(
            KC.evaluate_nonlocal_contribution(V, x, basis_vals, 1) for x in f_sunset_cs
        )
        @test isapprox(n1_f_val, raw_f_val; rtol=1e-12)

        # Concrete SUNModel(2) evaluates without explicit flavor_value.
        iΣF2_f2 = @inferred KC.contract_internal_indices(ΣF2_f, KC.SUNModel(2))
        _, f2_sunset_cs = only(
            filter(p -> is_rra_sunset(p[1]), collect(KC.retarded_component(iΣF2_f2)))
        )
        f2_val = sum(
            @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for
            x in f2_sunset_cs
        )
        @test isapprox(f2_val, (1 // 8) * (2 * (v1^2 + v2^2) - 2 * v1 * v2); rtol=1e-12)

        # Fermion 2-loop contact limit: N = 1 vanishes by Pauli exclusion, N = 2 survives.
        const_V = KC.transfer_kernel(:V02, _ -> 2.5; transfer_slots=[1, 2], symmetric=true)
        c_n1 = sum(
            KC.evaluate_nonlocal_contribution(const_V, x, basis_vals, 1) for
            x in f_sunset_cs
        )
        c_n2 = sum(
            KC.evaluate_nonlocal_contribution(const_V, x, basis_vals, 2) for
            x in f_sunset_cs
        )
        @test iszero(c_n1)
        @test isapprox(c_n2, (1 // 4) * 2.5^2; rtol=1e-12)

        # PauliSpinModel(:exchange) on 2-loop Fermion sunset: RPA -> 6 delta_ab, exchange -> -3 delta_ab.
        delta_spin = KC.IndexTensor(KC.KroneckerDelta(:a, :b, :spin))
        iΣF2_pauli = @inferred KC.contract_internal_indices(
            ΣF2_f, KC.PauliSpinModel(:exchange)
        )
        _, p_sunset_cs = only(
            filter(p -> is_rra_sunset(p[1]), collect(KC.retarded_component(iΣF2_pauli)))
        )
        @test length(p_sunset_cs) == 3
        @test all(x -> x.index_tensor == 6 * delta_spin, filter(is_rpa, p_sunset_cs))
        @test only(filter(!is_rpa, p_sunset_cs)).index_tensor == -3 * delta_spin
        p_val = sum(
            @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for
            x in p_sunset_cs
        )
        @test isapprox(p_val, (3 // 4) * (v1^2 + v2^2 + v1 * v2); rtol=1e-12)

        # 2-loop O(N) large-N hierarchy with coupling_power = -1 (N^-2 per 2-vertex diagram):
        # LO O(N^0) = Hartree-Hartree snowman (including unsimplified equal-time Keldysh
        # snowmen, zero sunset topologies); NLO O(N^-1) adds Hartree-Fock & RPA bubble
        # sunsets; NNLO O(N^-2) adds Fock-Fock & exchange sunsets.
        iΣF2_on = @inferred KC.contract_internal_indices(
            ΣF2_b, KC.ONModel(:N; coupling_power=-1)
        )
        @test KC.large_n_order(iΣF2_on) == 0
        lo2 = KC.filter_large_n(iΣF2_on; max_subleading=0)
        nlo2 = KC.filter_large_n(iΣF2_on; max_subleading=1)
        nnlo2 = KC.filter_large_n(iΣF2_on; max_subleading=2)
        is_sunset_graph(g) = collect(g.coordinate.topology) == [3]
        @test !isempty(KC.retarded_component(lo2))
        for comp in (
            KC.retarded_component(lo2),
            KC.advanced_component(lo2),
            KC.keldysh_component(lo2),
        )
            for (g, cs) in comp
                @test !is_sunset_graph(g)
                for contrib in cs
                    @test all(
                        vf -> iszero(only(KC.vertex_arguments(vf))),
                        KC.vertex_factors(contrib),
                    )
                    @test KC.large_n_factor(contrib) == KC.FlavorPolynomial(1, :N)
                end
            end
        end
        nlo_k_sunsets = [
            (g, cs) for (g, cs) in KC.keldysh_component(nlo2) if is_sunset_graph(g)
        ]
        nnlo_k_sunsets = [
            (g, cs) for (g, cs) in KC.keldysh_component(nnlo2) if is_sunset_graph(g)
        ]
        @test !isempty(nlo_k_sunsets)
        for (_, cs) in nlo_k_sunsets
            for contrib in cs
                @test is_rpa(contrib)
                @test KC.large_n_factor(contrib) == N_poly^(-1)
            end
        end
        @test sum(length(cs) for (_, cs) in nlo_k_sunsets) <
            sum(length(cs) for (_, cs) in nnlo_k_sunsets)

        # 1PR double-tadpoles in 2nd-order DressedPropagator: HH -> N^2, HF -> N, FF -> 1
        # (and under PauliSpinModel(:exchange), only FF survives with 9 delta_spin).
        f_1pr = [
            (g, cs) for (g, cs) in KC.retarded_component(iGF2_f) if
            !KC.is_irreducible(KC.contractions(g.coordinate))
        ]
        @test !isempty(f_1pr)
        for (_, cs) in f_1pr
            seen_zeros = Set{Int}()
            for contrib in cs
                n_zero = count(
                    vf -> iszero(only(KC.vertex_arguments(vf))), KC.vertex_factors(contrib)
                )
                push!(seen_zeros, n_zero)
                if n_zero == 2
                    @test contrib.index_tensor == (N_poly^2) * delta_ab
                elseif n_zero == 1
                    @test contrib.index_tensor == N_poly * delta_ab
                else
                    @test contrib.index_tensor == delta_ab
                end
            end
            @test seen_zeros == Set([0, 1, 2])
        end

        iGF2_pauli = @inferred KC.contract_internal_indices(
            GF2_f, KC.PauliSpinModel(:exchange)
        )
        p_1pr = [
            (g, cs) for (g, cs) in KC.retarded_component(iGF2_pauli) if
            !KC.is_irreducible(KC.contractions(g.coordinate))
        ]
        @test !isempty(p_1pr)
        for (_, cs) in p_1pr
            @test length(cs) == 1
            ff = only(cs)
            @test all(vf -> !iszero(only(KC.vertex_arguments(vf))), KC.vertex_factors(ff))
            @test ff.index_tensor == 9 * delta_spin
        end

        @test_throws ArgumentError KC.contract_internal_indices(ΣF2_f, KC.ONModel(:N))
    end
end

@testset "Part B: Flavorless-Boson + O(N)/SU(N)-Fermion Mixed Yukawa Models" begin
    ψ1, ψ2 = cf_ψ[One], cf_ψ[Two]
    χc, χq = cf_χ[Classical], cf_χ[Quantum]
    N_poly = KC.flavor_dimension(:N)
    delta_ab = KC.IndexTensor(KC.KroneckerDelta(:a, :b, :flavor))

    # Hermitian Yukawa / Holstein-Frohlich interaction: -g (chi + bar(chi)) bar(psi_a) psi_a.
    L_yukawa = ChargedInteractionLagrangian(
        -(
            (1 // 2) * (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (χq + bar(χq)) +
            (1 // 2) * (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (χc + bar(χc))
        ),
        cf_ψ => 1,
        cf_χ => 0;
        parameter=:g,
    )

    Γ2_yuk = TwoPIEffectiveAction(L_yukawa, Val(2), Val(3))
    Σ_χ = SelfEnergy(Γ2_yuk, cf_χ)
    Σ_ψ = SelfEnergy(Γ2_yuk, cf_ψ)

    for (model_raw, model_rpa) in (
        (
            KC.SUNModel(:N; flavored=[cf_ψ]),
            KC.SUNModel(:N; flavored=[cf_ψ], coupling_power=-1 // 2),
        ),
        (
            KC.ONModel(:N; flavored=cf_ψ),
            KC.ONModel(:N; flavored=cf_ψ, coupling_power=-1 // 2),
        ),
    )
        # 1. Boson polarization bubble Pi_chi (closed flavored fermion loop): factor N, O(N^0) under g/sqrt(N).
        iΣ_χ_raw = @inferred KC.contract_internal_indices(Σ_χ, model_raw)
        @test !isempty(KC.retarded_component(iΣ_χ_raw))
        for term in KC.indexed_terms(KC.retarded_component(iΣ_χ_raw))
            @test term.index_tensor == KC.IndexTensor(N_poly)
            @test KC.large_n_factor(term.index_tensor) == N_poly
        end

        iΣ_χ_rpa = @inferred KC.contract_internal_indices(Σ_χ, model_rpa)
        @test KC.large_n_order(iΣ_χ_rpa) == 0
        for term in KC.indexed_terms(KC.retarded_component(iΣ_χ_rpa))
            @test term.index_tensor == KC.IndexTensor(1)
            @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1, :N)
        end

        # 2. Migdal fermion self-energy Sigma_psi (open fermion line + flavorless boson):
        # factor 1 * delta_{ab}, O(N^-1) under g/sqrt(N).
        iΣ_ψ_raw = @inferred KC.contract_internal_indices(Σ_ψ, model_raw)
        @test !isempty(KC.retarded_component(iΣ_ψ_raw))
        for term in KC.indexed_terms(KC.retarded_component(iΣ_ψ_raw))
            @test term.index_tensor == delta_ab
            @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1, :N)
        end

        iΣ_ψ_rpa = @inferred KC.contract_internal_indices(Σ_ψ, model_rpa)
        @test KC.large_n_order(iΣ_ψ_rpa) == -1
        for term in KC.indexed_terms(KC.retarded_component(iΣ_ψ_rpa))
            @test term.index_tensor == (N_poly^(-1)) * delta_ab
            @test KC.large_n_factor(term.index_tensor) == N_poly^(-1)
        end

        # Large-N RPA hierarchy: boson polarization O(N^0) dominates Migdal self-energy O(N^-1).
        @test KC.large_n_order(iΣ_χ_rpa) > KC.large_n_order(iΣ_ψ_rpa)
        @test length(KC.filter_large_n(iΣ_χ_rpa; max_subleading=0).retarded) ==
            length(iΣ_χ_rpa.retarded)
        @test length(KC.filter_large_n(iΣ_ψ_rpa; max_subleading=0).retarded) ==
            length(iΣ_ψ_rpa.retarded)

        # 3. 2PI Yukawa sunset vacuum diagram Gamma_2 (2 vertices, 1 boson line, 1 fermion loop):
        # factor N unscaled, O(N^0) under g/sqrt(N).
        iΓ2_raw = @inferred KC.contract_internal_indices(Γ2_yuk, model_raw)
        iΓ2_rpa = @inferred KC.contract_internal_indices(Γ2_yuk, model_rpa)
        @test !isempty(iΓ2_raw)
        for term in KC.indexed_terms(iΓ2_raw)
            @test term.index_tensor == KC.IndexTensor(N_poly)
        end
        @test KC.large_n_order(iΓ2_rpa) == 0
        for term in KC.indexed_terms(iΓ2_rpa)
            @test term.index_tensor == KC.IndexTensor(1)
        end

        # 4. Direct edge-indexed 2PI differentiation from iΓ2_rpa:
        # cutting the flavorless boson line gives O(N^0) RPA polarization, while cutting
        # a flavored fermion line gives O(N^-1) Migdal self-energy with δ(a,b).
        iΣ2pi_χ = @inferred KC.twopi_self_energy(iΓ2_rpa, cf_χ)
        iΣ2pi_ψ = @inferred KC.twopi_self_energy(iΓ2_rpa, cf_ψ)
        @test !isempty(iΣ2pi_χ)
        @test !isempty(iΣ2pi_ψ)
        @test KC.large_n_order(iΣ2pi_χ) == 0
        @test KC.large_n_order(iΣ2pi_ψ) == -1
        for term in KC.indexed_terms(iΣ2pi_χ)
            @test term.index_tensor == KC.IndexTensor(1)
        end
        for term in KC.indexed_terms(iΣ2pi_ψ)
            @test term.index_tensor == (N_poly^(-1)) * delta_ab
        end
    end

    # Concrete N = 2 (spin-1/2 Holstein-Frohlich / electron-phonon): Pi_chi = 2, Sigma_psi = 1 * delta_{ab}, Gamma_2 = 2.
    model_n2 = KC.SUNModel(2; flavored=[cf_ψ])
    for term in
        KC.indexed_terms(KC.retarded_component(KC.contract_internal_indices(Σ_χ, model_n2)))
        @test term.index_tensor == KC.IndexTensor(2)
    end
    for term in
        KC.indexed_terms(KC.retarded_component(KC.contract_internal_indices(Σ_ψ, model_n2)))
        @test term.index_tensor == delta_ab
    end
    for term in KC.indexed_terms(KC.contract_internal_indices(Γ2_yuk, model_n2))
        @test term.index_tensor == KC.IndexTensor(2)
    end

    # PauliSpinModel(:polarization; flavored=[cf_ψ]) works on Σ_χ and Γ2_yuk (skipping flavorless boson).
    pauli_pol = KC.PauliSpinModel(:polarization; flavored=[cf_ψ])
    expected_pol = 2 * KC.IndexTensor(KC.KroneckerDelta(:i, :j, :pauli))
    for res in (
        KC.retarded_component(KC.contract_internal_indices(Σ_χ, pauli_pol)),
        KC.contract_internal_indices(Γ2_yuk, pauli_pol),
    )
        @test !isempty(res)
        for term in KC.indexed_terms(res)
            @test term.index_tensor == expected_pol
        end
    end

    # Local 1-loop mixed Bose-Fermi quartic tadpole with flavored=[cf_ψ] on BOTH DressedPropagator and SelfEnergy:
    # G_psi / Sigma_psi have flavorless boson loop -> 1 * delta_{ab}; G_chi / Sigma_chi have flavored fermion loop -> N.
    L_bf_local = InteractionLagrangian(
        (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(χc) * χq + bar(χq) * χc) +
        (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(χc) * χc + bar(χq) * χq),
        :g,
    )
    G_ψ_loc = DressedPropagator(L_bf_local, Val(1), Val(3); target=cf_ψ)
    G_χ_loc = DressedPropagator(L_bf_local, Val(1), Val(3); target=cf_χ)
    Σ_ψ_loc = SelfEnergy(G_ψ_loc)
    Σ_χ_loc = SelfEnergy(G_χ_loc)
    model_bf = KC.SUNModel(:N; flavored=[cf_ψ])
    for res in (
        KC.retarded_component(KC.contract_internal_indices(G_ψ_loc, model_bf)),
        KC.retarded_component(KC.contract_internal_indices(Σ_ψ_loc, model_bf)),
    )
        @test !isempty(res)
        for term in KC.indexed_terms(res)
            @test term.index_tensor == delta_ab
        end
    end
    for res in (
        KC.retarded_component(@inferred KC.contract_internal_indices(G_χ_loc, model_bf)),
        KC.retarded_component(@inferred KC.contract_internal_indices(Σ_χ_loc, model_bf)),
    )
        @test !isempty(res)
        for term in KC.indexed_terms(res)
            @test term.index_tensor == KC.IndexTensor(N_poly)
        end
    end

    # Half-integer coupling_power = -1//2 on an odd-order (1-vertex) diagram throws ArgumentError.
    @test_throws ArgumentError KC.contract_internal_indices(
        Σ_ψ_loc, KC.SUNModel(:N; flavored=[cf_ψ], coupling_power=-1 // 2)
    )

    # Empty flavored collection is rejected rather than silently treated as flavored=nothing.
    @test_throws ArgumentError KC.ONModel(:N; flavored=FieldFamily[])
    @test_throws ArgumentError KC.SUNModel(:N; flavored=FieldFamily[])
    @test_throws ArgumentError KC.PauliSpinModel(:exchange; flavored=FieldFamily[])

    # Value equality and hashing on ONModel, SUNModel, and PauliSpinModel.
    m_on1 = KC.ONModel(:N; coupling_power=-1 // 2, flavored=[cf_ψ])
    m_on2 = KC.ONModel(:N; coupling_power=-1 // 2, flavored=cf_ψ)
    @test m_on1 == m_on2
    @test hash(m_on1) == hash(m_on2)
    @test m_on1 != KC.ONModel(:N; coupling_power=-1 // 2)

    m_sun1 = KC.SUNModel(:N; coupling_power=-1 // 2, flavored=[cf_ψ])
    m_sun2 = KC.SUNModel(:N; coupling_power=-1 // 2, flavored=(cf_ψ,))
    @test m_sun1 == m_sun2
    @test hash(m_sun1) == hash(m_sun2)
    @test m_sun1 != KC.SUNModel(:N; coupling_power=0, flavored=[cf_ψ])

    m_p1 = KC.PauliSpinModel(:polarization; flavored=[cf_ψ])
    m_p2 = KC.PauliSpinModel(:polarization; flavored=cf_ψ)
    @test m_p1 == m_p2
    @test hash(m_p1) == hash(m_p2)
    @test m_p1 != KC.PauliSpinModel(:polarization)
end
