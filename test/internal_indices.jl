using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using SymbolicUtils: @syms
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

    # Multi-way Kronecker delta contraction (hypercubic vertex bugfix):
    # δ(a,a) must collapse to 1 (not N) whenever `a` also appears elsewhere in the monomial.
    hyper = KC.KroneckerDelta(a, a) * KC.KroneckerDelta(a, b) * KC.KroneckerDelta(a, c)
    @test KC.contract_indices(hyper, [a]) == KC.IndexTensor(KC.KroneckerDelta(b, c))
    hyper_closed =
        KC.KroneckerDelta(a, a) * KC.KroneckerDelta(a, b) * KC.KroneckerDelta(b, b)
    @test KC.contract_indices(hyper_closed, [a, b]) == KC.IndexTensor(N_poly)
    # Mixed delta + Pauli trace: δ(α,α) * σ^μ_{αβ} σ^μ_{βα} = Tr(σ^μ σ^μ) = 6 (no spurious ×2).
    sα = KC.InternalIndex(:α, :spin)
    sβ = KC.InternalIndex(:β, :spin)
    pμ = KC.InternalIndex(:μ, :pauli)
    mixed_self_delta =
        KC.IndexTensor(KC.KroneckerDelta(sα, sα)) *
        (KC.PauliMatrix(pμ, sα, sβ) * KC.PauliMatrix(pμ, sβ, sα))
    @test KC.contract_indices(mixed_self_delta, [sα, sβ, pμ]) == KC.IndexTensor(6)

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

    # Exact division on FlavorPolynomial (integers, rationals, complex numbers, DivideError).
    @test (N_poly + 2) / 3 == poly
    @test (N_poly + 2) / (3 // 1) == poly
    @test ((2im) * N_poly) / (1im) == 2 * N_poly
    @test_throws DivideError N_poly / 0

    # Deterministic Base.show(::IO, ::IndexTensor) independent of term construction order.
    d = KC.InternalIndex(:d)
    m1 = KC.KroneckerDelta(a, b) * KC.KroneckerDelta(c, d)
    m2 = KC.KroneckerDelta(a, c) * KC.KroneckerDelta(b, d)
    m3 = KC.KroneckerDelta(a, d) * KC.KroneckerDelta(b, c)
    t_fwd = 2 * m1 + 3 * m2 - m3
    t_rev = -m3 + 3 * m2 + 2 * m1
    t_mid = 3 * m2 - m3 + 2 * m1
    @test t_fwd == t_rev == t_mid
    @test sprint(show, t_fwd) == sprint(show, t_rev)
    @test sprint(show, t_fwd) == sprint(show, t_mid)
    @test sprint(show, t_fwd) ==
        "(2)*δ(a,b)*δ(c,d) + (3)*δ(a,c)*δ(b,d) + (-1)*δ(a,d)*δ(b,c)"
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

    # 2nd-order fermionic 1PR double-tadpole and 1PI snowman must both give +(N - 1)^2
    # (never negative -(N - 1)^2), matching Dyson squaring of the 1-loop (N - 1) factor.
    Gf2 = DressedPropagator(Lf, Val(2), Val(5))
    Σf2 = SelfEnergy(Gf2)
    iGf2 = KC.contract_internal_indices(Gf2, model_auto)
    iΣf2 = KC.contract_internal_indices(Σf2, model_auto)
    @test !isempty(KC.retarded_component(iGf2))
    @test any(
        !KC.is_irreducible(KC.contractions(term.diagram)) for
        term in KC.indexed_terms(KC.retarded_component(iGf2))
    )
    for term in KC.indexed_terms(KC.retarded_component(iGf2))
        @test KC.large_n_factor(term.index_tensor) == (N_poly - 1)^2
    end
    @test !isempty(KC.keldysh_component(iΣf2))
    for comp in (
        KC.keldysh_component(iΣf2), KC.retarded_component(iΣf2), KC.advanced_component(iΣf2)
    )
        for term in KC.indexed_terms(comp)
            @test KC.large_n_factor(term.index_tensor) == (N_poly - 1)^2
        end
    end
    # Concrete N = 2 gives +1 (not -1), and N = 1 vanishes identically by Pauli exclusion.
    iGf2_n2 = KC.contract_internal_indices(Gf2, KC.SUNModel(2))
    for term in KC.indexed_terms(KC.retarded_component(iGf2_n2))
        @test KC.large_n_factor(term.index_tensor) == KC.FlavorPolynomial(1, :N)
    end
    @test isempty(KC.retarded_component(KC.contract_internal_indices(Gf2, KC.SUNModel(1))))

    # 2-loop 1PI snowman and sunset diagrams: vertex-relabeling invariant +(N - 1)^2 and
    # +2(N - 1) for Fermion SUNModel (using valid LO propagators (One,One)=R, (One,Two)=K,
    # (Two,Two)=A), and +2(N + 1) for Boson SUNModel.
    delta_flav = KC.IndexTensor(KC.KroneckerDelta(:a, :b, :flavor))
    f_snowman_12 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    f_snowman_21 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    for d_snow in (f_snowman_12, f_snowman_21)
        @test KC.contract_internal_indices(d_snow, model_auto) ==
            ((N_poly - 1)^2) * delta_flav
    end

    f_sunset_12 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    f_sunset_21 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    f_sunset_amp = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
        ],
        Val(3),
        Val(1),
    )
    for d_sun in (f_sunset_12, f_sunset_21, f_sunset_amp)
        @test KC.contract_internal_indices(d_sun, model_auto) ==
            (2 * (N_poly - 1)) * delta_flav
        @test KC.contract_internal_indices(d_sun, KC.SUNModel(2)) == 2 * delta_flav
        @test iszero(KC.contract_internal_indices(d_sun, KC.SUNModel(1)))
    end
    b_sunset = KC.Diagram(
        KC.Edge{Boson}[
            KC.Edge(cb(KC.Out()), bar(qb)(KC.Bulk(1))),
            KC.Edge(cb(KC.Bulk(1)), bar(qb)(KC.Bulk(2))),
            KC.Edge(cb(KC.Bulk(1)), bar(cb)(KC.Bulk(2))),
            KC.Edge(qb(KC.Bulk(2)), bar(cb)(KC.Bulk(1))),
            KC.Edge(qb(KC.Bulk(2)), bar(cb)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    @test KC.contract_internal_indices(b_sunset, model_auto) ==
        (2 * (N_poly + 1)) * delta_flav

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

    # 2nd-order fermionic PauliSpinModel(:exchange): double-tadpoles give (-3)^2 = +9 delta_{ab},
    # and 2-loop sunset gives +18 delta_{ab} regardless of vertex labeling.
    G_spin2 = DressedPropagator(L_quartic, Val(2), Val(5))
    Σ_spin2 = SelfEnergy(G_spin2)
    expected_spin2 = 9 * KC.IndexTensor(KC.KroneckerDelta(:a, :b, :spin))
    for res in (
        KC.retarded_component(
            KC.contract_internal_indices(G_spin2, KC.PauliSpinModel(:exchange))
        ),
        KC.keldysh_component(
            KC.contract_internal_indices(Σ_spin2, KC.PauliSpinModel(:exchange))
        ),
    )
        @test !isempty(res)
        for term in KC.indexed_terms(res)
            @test term.index_tensor == expected_spin2
        end
    end
    spin_sunset_12 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(2)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    spin_sunset_21 = KC.Diagram(
        KC.Edge{Fermion}[
            KC.Edge(ψ1(KC.Out()), bar(ψ1)(KC.Bulk(2))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ1)(KC.Bulk(1))),
            KC.Edge(ψ1(KC.Bulk(2)), bar(ψ2)(KC.Bulk(1))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.Bulk(2))),
            KC.Edge(ψ2(KC.Bulk(1)), bar(ψ2)(KC.In())),
        ],
        Val(5),
        Val(1),
    )
    expected_spin_sunset = 18 * KC.IndexTensor(KC.KroneckerDelta(:a, :b, :spin))
    @test KC.contract_internal_indices(spin_sunset_12, KC.PauliSpinModel(:exchange)) ==
        expected_spin_sunset
    @test KC.contract_internal_indices(spin_sunset_21, KC.PauliSpinModel(:exchange)) ==
        expected_spin_sunset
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
