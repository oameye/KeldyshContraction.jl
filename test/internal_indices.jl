using KeldyshContraction, Test
import KeldyshContraction as KC

@testset "Kronecker delta and flavor polynomial algebra" begin
    a = KC.InternalIndex(:a)
    b = KC.InternalIndex(:b)
    c = KC.InternalIndex(:c)

    # delta_{ab} delta_{bc} = delta_{ac}
    chain = KC.KroneckerDelta(a, b) * KC.KroneckerDelta(b, c)
    contracted_chain = KC.contract_indices(chain, [b])
    @test contracted_chain == KC.IndexTensor(KC.KroneckerDelta(a, c))

    # Automatic Einstein summation contracts repeated dummy index b.
    @test KC.contract_indices(chain) == KC.IndexTensor(KC.KroneckerDelta(a, c))

    # Closed-loop trace delta_{aa} = N (symbolic and concrete).
    loop = KC.IndexTensor(KC.KroneckerDelta(a, a))
    N_poly = KC.flavor_dimension(:N)
    @test KC.contract_indices(loop, [a]) == KC.IndexTensor(N_poly)
    @test KC.contract_indices(KC.FlavorTrace(loop, [a])) == KC.IndexTensor(N_poly)
    @test KC.contract_indices(loop, [a]; dimension_value=3) == KC.IndexTensor(3)

    # SymbolicUtils evaluation of FlavorPolynomial.
    @syms N
    poly = (N_poly + 2) / 3
    @test KC.evaluate_flavor(poly, 1) == 1
    @test KC.evaluate_flavor(poly, 4) == 2
    sym_expr = KC.evaluate_flavor(poly, N)
    @test isequal(sym_expr, (1 // 3) * N + (2 // 3))

    # FlavorPolynomial Laurent powers and large-N order.
    scaled = poly * (N_poly^(-1))
    @test KC.large_n_order(scaled) == 0
    @test KC.flavor_coefficient(scaled, 0) == 1 // 3
    @test KC.flavor_coefficient(scaled, -1) == 2 // 3
    @test KC.leading_large_n(scaled) == KC.FlavorPolynomial(1 // 3, :N)
end

@testset "O(N) phi^4 theory: 1-loop tadpole, 2-loop sunset, 2PI figure-8 and basketball" begin
    @qfields ϕ_on::Boson
    c, q = ϕ_on[Classical], ϕ_on[Quantum]
    # Standard quartic Keldysh bosonic interaction vertex.
    vertex = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L = InteractionLagrangian(vertex, :λ)

    @syms N
    N_poly = KC.flavor_dimension(:N)
    model_sym = KC.ONModel(N)
    model_scaled = KC.ONModel(N; coupling_power=-1)
    model_n1 = KC.ONModel(1)

    # 1. 1-loop tadpole self-energy: exact factor (N + 2) / 3.
    G1 = DressedPropagator(L, Val(1), Val(3))
    Σ1 = SelfEnergy(G1)

    iΣ1 = KC.contract_internal_indices(Σ1, model_sym)
    @test KC.order(iΣ1) == 1
    @test KC.statistics(iΣ1) === Boson
    @test !isempty(KC.retarded_component(iΣ1))
    @test !isempty(KC.advanced_component(iΣ1))

    expected_tadpole = (N_poly + 2) / 3
    expected_delta = KC.IndexTensor(KC.KroneckerDelta(:a, :b))
    for term in KC.indexed_terms(KC.retarded_component(iΣ1))
        @test term.index_tensor == expected_tadpole * expected_delta
        @test KC.large_n_factor(term.index_tensor) == expected_tadpole
        @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
        @test isequal(
            KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), N),
            (1 // 3) * N + (2 // 3),
        )
    end

    # Concrete N = 1 reduces identically to 1.
    iΣ1_n1 = KC.contract_internal_indices(Σ1, model_n1)
    for term in KC.indexed_terms(KC.retarded_component(iΣ1_n1))
        @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1, :N)
    end

    # DressedPropagator contraction matches SelfEnergy factor.
    iG1 = KC.contract_internal_indices(G1, model_sym)
    @test KC.order(iG1) == 1
    for term in KC.indexed_terms(KC.retarded_component(iG1))
        @test KC.large_n_factor(term.index_tensor) == expected_tadpole
    end

    # Large-N scaling with lambda / (4! N): tadpole is O(N^0), NLO is O(N^-1).
    iΣ1_scaled = KC.contract_internal_indices(Σ1, model_scaled)
    @test KC.large_n_order(iΣ1_scaled) == 0
    lo_Σ1 = KC.filter_large_n(iΣ1_scaled; max_subleading=0)
    for term in KC.indexed_terms(KC.retarded_component(lo_Σ1))
        @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1 // 3, :N)
    end
    nlo_Σ1 = KC.filter_large_n(iΣ1_scaled; max_subleading=1)
    for term in KC.indexed_terms(KC.retarded_component(nlo_Σ1))
        @test KC.large_n_factor(term.index_tensor) == expected_tadpole * (N_poly^(-1))
    end

    # 2. 2-loop sunset self-energy (skeleton 2PI-irreducible 2-loop diagrams):
    # exact O(N) factor (N + 2) / 3, reduces to 1 at N = 1, and scales as O(1/N) under lambda/N.
    G2 = DressedPropagator(L, Val(2), Val(5))
    Σ2_skeleton = KC.skeleton_self_energy(G2)
    iΣ2 = KC.contract_internal_indices(Σ2_skeleton, model_sym)
    @test !isempty(KC.keldysh_component(iΣ2))
    @test !isempty(KC.retarded_component(iΣ2))
    for comp in
        (KC.keldysh_component(iΣ2), KC.retarded_component(iΣ2), KC.advanced_component(iΣ2))
        for term in KC.indexed_terms(comp)
            @test KC.large_n_factor(term.index_tensor) == expected_tadpole
            @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
        end
    end
    iΣ2_scaled = KC.contract_internal_indices(Σ2_skeleton, model_scaled)
    @test KC.large_n_order(iΣ2_scaled) == -1
    @test KC.large_n_order(iΣ1_scaled) > KC.large_n_order(iΣ2_scaled)

    # Full 2-loop 1PI SelfEnergy(G2) contains both double-tadpole (O(N^0)) and sunset (O(N^-1)).
    # filter_large_n(; max_subleading=0) keeps only the LO double-tadpole, while
    # max_subleading=1 retains both double-tadpole and sunset.
    Σ2_full = SelfEnergy(G2)
    iΣ2_full_scaled = KC.contract_internal_indices(Σ2_full, model_scaled)
    @test KC.large_n_order(iΣ2_full_scaled) == 0
    lo_Σ2_full = KC.filter_large_n(iΣ2_full_scaled; max_subleading=0)
    nlo_Σ2_full = KC.filter_large_n(iΣ2_full_scaled; max_subleading=1)
    # Keldysh component at 2-loop comes solely from sunset (O(N^-1)), so LO drops it.
    @test isempty(KC.keldysh_component(lo_Σ2_full))
    @test !isempty(KC.keldysh_component(nlo_Σ2_full))
    # Retarded component retains double-tadpole at LO (factor 1/9) and adds sunset at NLO.
    @test !isempty(KC.retarded_component(lo_Σ2_full))
    @test length(KC.retarded_component(lo_Σ2_full)) <
        length(KC.retarded_component(nlo_Σ2_full))
    for term in KC.indexed_terms(KC.retarded_component(lo_Σ2_full))
        @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1 // 9, :N)
    end

    # 3. 2PI figure-8 vacuum diagram (order 1, 2 edges): N(N + 2) / 3 scaling.
    L_2pi = InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
    Γ2_fig8 = TwoPIEffectiveAction(L_2pi, Val(1), Val(2))
    iΓ2_fig8 = KC.contract_internal_indices(Γ2_fig8, model_sym)
    expected_vacuum = N_poly * (N_poly + 2) / 3
    @test !isempty(iΓ2_fig8)
    for term in KC.indexed_terms(iΓ2_fig8)
        @test KC.large_n_factor(term.index_tensor) == expected_vacuum
        @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
    end
    iΓ2_fig8_scaled = KC.contract_internal_indices(Γ2_fig8, model_scaled)
    @test KC.large_n_order(iΓ2_fig8_scaled) == 1

    # 4. 2PI basketball vacuum diagram (order 2, 4 edges): N(N + 2) / 3 scaling.
    Γ2_bball = TwoPIEffectiveAction(L_2pi, Val(2), Val(4))
    iΓ2_bball = KC.contract_internal_indices(Γ2_bball, model_sym)
    @test !isempty(iΓ2_bball)
    for term in KC.indexed_terms(iΓ2_bball)
        @test KC.large_n_factor(term.index_tensor) == expected_vacuum
        @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 1
    end
    iΓ2_bball_scaled = KC.contract_internal_indices(Γ2_bball, model_scaled)
    @test KC.large_n_order(iΓ2_bball_scaled) == 0
    @test KC.large_n_order(iΓ2_fig8_scaled) > KC.large_n_order(iΓ2_bball_scaled)
end

@testset "U(N) / SU(N) Boson and Fermion (psi^dagger_a psi_a)^2 Hartree-Fock factors" begin
    @qfields ϕ_un::Boson ψ_un::Fermion
    N_poly = KC.flavor_dimension(:N)
    model_auto = KC.SUNModel(:N)

    # Bosonic 1-loop self-energy: Hartree (N) + Fock (+1) = N + 1.
    cb, qb = ϕ_un[Classical], ϕ_un[Quantum]
    Lb = InteractionLagrangian(
        -(
            (1 // 2) * (cb^2 + qb^2) * bar(cb) * bar(qb) +
            (1 // 2) * cb * qb * (bar(cb)^2 + bar(qb)^2)
        ),
        :u,
    )
    Σb = SelfEnergy(DressedPropagator(Lb, Val(1), Val(3)))
    iΣb = KC.contract_internal_indices(Σb, model_auto)
    for term in KC.indexed_terms(KC.retarded_component(iΣb))
        @test KC.large_n_factor(term.index_tensor) == N_poly + 1
    end

    # Fermionic 1-loop self-energy: Hartree (N) + Fock (-1) = N - 1.
    ψ1, ψ2 = ψ_un[One], ψ_un[Two]
    Lf = InteractionLagrangian(ψ1 * ψ2 * bar(ψ1) * bar(ψ2), :u)
    Gf = DressedPropagator(Lf, Val(1), Val(3))
    Σf = SelfEnergy(Gf)
    iΣf = KC.contract_internal_indices(Σf, model_auto)
    iGf = KC.contract_internal_indices(Gf, model_auto)
    for term in KC.indexed_terms(KC.retarded_component(iΣf))
        @test KC.large_n_factor(term.index_tensor) == N_poly - 1
        # N = 1 contact interaction vanishes by Pauli exclusion.
        @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 1) == 0
        # N = 2 (spin-1/2 Hubbard) gives factor 1 (opposite spin only).
        @test KC.evaluate_flavor(KC.large_n_factor(term.index_tensor), 2) == 1
    end
    # DressedPropagator must match SelfEnergy sign identically for antisymmetric Fermion SUNModel.
    @test !isempty(KC.retarded_component(iGf))
    for term in KC.indexed_terms(KC.retarded_component(iGf))
        @test KC.large_n_factor(term.index_tensor) == N_poly - 1
    end

    # Non-:N dimension symbol (:M) works cleanly across SUNModel, ONModel, and scalar ops.
    @syms M
    M_poly = KC.flavor_dimension(:M)
    iΣf_M = KC.contract_internal_indices(Σf, KC.SUNModel(:M))
    for term in KC.indexed_terms(KC.retarded_component(iΣf_M))
        @test KC.large_n_factor(term.index_tensor) == M_poly - 1
        @test KC.large_n_factor(term.index_tensor / 2) == (M_poly - 1) / 2
        @test isequal(KC.evaluate_flavor(term.index_tensor, M), M - 1)
    end
    iΣb_M = KC.contract_internal_indices(Σb, KC.ONModel(:M))
    for term in KC.indexed_terms(KC.retarded_component(iΣb_M))
        @test KC.large_n_factor(term.index_tensor / 2) == (M_poly + 2) / 6
        @test KC.large_n_factor(KC.evaluate_flavor(term.index_tensor, 4 // 1)) ==
            KC.FlavorPolynomial(2, :M)
    end
    sf_M = 2 * KC.sun_fierz(:i, :j, :k, :l; dimension=:M)
    @test !iszero(sf_M)
    @test KC.evaluate_flavor(sf_M, 2) ==
        (1 // 2) * KC.fierz_pauli(
        KC.InternalIndex(:i, :flavor),
        KC.InternalIndex(:j, :flavor),
        KC.InternalIndex(:k, :flavor),
        KC.InternalIndex(:l, :flavor),
    )

    # 2PI figure-8 vacuum diagrams: N(N + 1) for Boson vs N(N - 1) for Fermion.
    Γb = TwoPIEffectiveAction(
        InteractionLagrangian(cb * qb * bar(cb) * bar(qb), :u), Val(1), Val(2)
    )
    Γf = TwoPIEffectiveAction(Lf, Val(1), Val(2))
    iΓb = KC.contract_internal_indices(Γb, model_auto)
    iΓf = KC.contract_internal_indices(Γf, model_auto)
    for term in KC.indexed_terms(iΓb)
        @test KC.large_n_factor(term.index_tensor) == N_poly * (N_poly + 1)
    end
    for term in KC.indexed_terms(iΓf)
        @test KC.large_n_factor(term.index_tensor) == N_poly * (N_poly - 1)
    end

    # SU(N) generator Fierz identity reduces to Pauli Fierz / 4 at N = 2.
    sf = KC.sun_fierz(:α, :β, :γ, :δ; dimension=:N)
    sf_n2 = KC.evaluate_flavor(sf, 2)
    pf_scaled =
        (1 // 4) * KC.fierz_pauli(
            KC.InternalIndex(:α, :flavor),
            KC.InternalIndex(:β, :flavor),
            KC.InternalIndex(:γ, :flavor),
            KC.InternalIndex(:δ, :flavor),
        )
    @test sf_n2 == pf_scaled
end

@testset "Spin-1/2 Pauli traces, Fierz identity, and 1-loop polarization bubble" begin
    # Exact Pauli trace algebra.
    @test KC.pauli_trace() == KC.IndexTensor(2)
    @test iszero(KC.pauli_trace(:i))
    @test KC.pauli_trace(:i, :j) == 2 * KC.IndexTensor(KC.KroneckerDelta(:i, :j, :pauli))
    @test KC.pauli_trace(:i, :j, :k) ==
        2im * KC.IndexTensor(KC.LeviCivita(:i, :j, :k, :pauli))

    # 4-Pauli trace: 2 (delta^{ij} delta^{kl} - delta^{ik} delta^{jl} + delta^{il} delta^{jk}).
    d_ij = KC.KroneckerDelta(:i, :j, :pauli)
    d_kl = KC.KroneckerDelta(:k, :l, :pauli)
    d_ik = KC.KroneckerDelta(:i, :k, :pauli)
    d_jl = KC.KroneckerDelta(:j, :l, :pauli)
    d_il = KC.KroneckerDelta(:i, :l, :pauli)
    d_jk = KC.KroneckerDelta(:j, :k, :pauli)
    @test KC.pauli_trace(:i, :j, :k, :l) == 2 * (d_ij * d_kl - d_ik * d_jl + d_il * d_jk)

    # Fierz identity via direct contraction of PauliMatrix product over dummy axis k.
    k = KC.InternalIndex(:k, :pauli)
    α = KC.InternalIndex(:α, :spin)
    β = KC.InternalIndex(:β, :spin)
    γ = KC.InternalIndex(:γ, :spin)
    δ = KC.InternalIndex(:δ, :spin)
    pauli_pair = KC.PauliMatrix(k, α, β) * KC.PauliMatrix(k, γ, δ)
    @test KC.contract_indices(pauli_pair, [k]) == KC.fierz_pauli(α, β, γ, δ)

    # Contraction sigma^k_{ab} sigma^k_{bg} = 3 delta_{ag}.
    casimir = KC.PauliMatrix(k, α, β) * KC.PauliMatrix(k, β, γ)
    @test KC.contract_indices(casimir, [k, β]) ==
        3 * KC.IndexTensor(KC.KroneckerDelta(α, γ))

    # 1-loop spin-density polarization bubble: chi^{ij} proportional to Tr(sigma^i G sigma^j G) = 2 delta^{ij}.
    @qfields ψ_spin::Fermion
    ψ1, ψ2 = ψ_spin[One], ψ_spin[Two]
    bubble_edges = KC.Edge{Fermion}[
        KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
        KC.Edge(ψ1(KC.Bulk(2)), bar(ψ1)(KC.Bulk(1))),
    ]
    bubble_diagram = KC.Diagram(bubble_edges, Val(2), Val(1))
    bubble_diagrams = KC.Diagrams([bubble_diagram], 1)
    i_bubble = KC.contract_internal_indices(
        bubble_diagrams, KC.PauliSpinModel(:polarization)
    )
    @test !isempty(i_bubble)
    expected_pol = 2 * KC.IndexTensor(KC.KroneckerDelta(:i, :j, :pauli))
    for term in KC.indexed_terms(i_bubble)
        @test term.index_tensor == expected_pol
    end

    # 3-vertex spin triangle loop: Tr(sigma^i G sigma^j G sigma^k G) = 2i eps^{ijk}.
    tri_edges = KC.Edge{Fermion}[
        KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
        KC.Edge(ψ1(KC.Bulk(2)), bar(ψ1)(KC.Bulk(3))),
        KC.Edge(ψ1(KC.Bulk(3)), bar(ψ1)(KC.Bulk(1))),
    ]
    tri_diagram = KC.Diagram(tri_edges, Val(3), Val(3))
    @test KC.contract_internal_indices(tri_diagram, KC.PauliSpinModel(:polarization)) ==
        2im * KC.IndexTensor(KC.LeviCivita(:i, :j, :k, :pauli))

    # Spin-exchange quartic vertex on 1-loop tadpole: Hartree vanishes, Fock gives -3 delta_{ab} (Fermion).
    # Both SelfEnergy and DressedPropagator must yield the exact same sign.
    L_quartic = InteractionLagrangian(ψ1 * ψ2 * bar(ψ1) * bar(ψ2), :J)
    G_spin = DressedPropagator(L_quartic, Val(1), Val(3))
    Σ_spin = SelfEnergy(G_spin)
    iΣ_spin = KC.contract_internal_indices(Σ_spin, KC.PauliSpinModel(:exchange))
    iG_spin = KC.contract_internal_indices(G_spin, KC.PauliSpinModel(:exchange))
    expected_fock = -3 * KC.IndexTensor(KC.KroneckerDelta(:a, :b, :spin))
    for term in KC.indexed_terms(KC.retarded_component(iΣ_spin))
        @test term.index_tensor == expected_fock
    end
    @test !isempty(KC.retarded_component(iG_spin))
    for term in KC.indexed_terms(KC.retarded_component(iG_spin))
        @test term.index_tensor == expected_fock
    end
end

@testset "Levi-Civita antisymmetry, contractions, and space safety" begin
    i = KC.InternalIndex(:i, :pauli)
    j = KC.InternalIndex(:j, :pauli)
    k = KC.InternalIndex(:k, :pauli)
    l = KC.InternalIndex(:l, :pauli)

    # Antisymmetry and repeated-index vanishing.
    @test KC.IndexTensor(KC.LeviCivita(j, i, k)) == -KC.IndexTensor(KC.LeviCivita(i, j, k))
    @test KC.IndexTensor(KC.LeviCivita(j, k, i)) == KC.IndexTensor(KC.LeviCivita(i, j, k))
    @test iszero(KC.IndexTensor(KC.LeviCivita(i, i, k)))

    # Double contraction: eps^{ijk} eps^{ijl} = 2 delta^{kl}.
    double_eps = KC.LeviCivita(i, j, k) * KC.LeviCivita(i, j, l)
    @test KC.contract_indices(double_eps, [i, j]) ==
        2 * KC.IndexTensor(KC.KroneckerDelta(k, l))

    # Triple contraction: eps^{ijk} eps^{ijk} = 6.
    triple_eps = KC.LeviCivita(i, j, k) * KC.LeviCivita(i, j, k)
    @test KC.contract_indices(triple_eps, [i, j, k]) == KC.IndexTensor(6)

    # Product with KroneckerDelta contracts cleanly.
    @test KC.contract_indices(KC.LeviCivita(i, j, k) * KC.KroneckerDelta(k, l), [k]) ==
        KC.IndexTensor(KC.LeviCivita(i, j, l))

    # Non-:pauli LeviCivita must NOT apply the 3D-only epsilon contraction identity.
    fa = KC.InternalIndex(:a, :flavor)
    fb = KC.InternalIndex(:b, :flavor)
    fc = KC.InternalIndex(:c, :flavor)
    flavor_eps = KC.LeviCivita(fa, fb, fc) * KC.LeviCivita(fa, fb, fc)
    @test KC.contract_indices(flavor_eps, [fa, fb, fc]) == flavor_eps
end
