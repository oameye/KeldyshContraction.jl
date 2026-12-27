using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian, NonLocalVertex
using KeldyshContraction: derivatives
import KeldyshContraction as KC

@qfields nl_ϕ::Boson nl_ψ::Fermion nl_χ::Boson

function _single_graph_contributions(collection)
    @test length(collection) == 1
    graph, contribs = only(collection)
    return graph, contribs
end

@testset "Hartree vs Fock with non-local V(q): Boson" begin
    c, q = nl_ϕ[Classical], nl_ϕ[Quantum]
    ρ_cl = bar(c) * c + bar(q) * q
    ρ_qu = bar(c) * q + bar(q) * c

    yukawa(p) = 1.0 / (p^2 + 1.5^2)
    V = @inferred KC.transfer_kernel(:V, yukawa; transfer_slots=[1, 2], symmetric=true)

    L_nl = @inferred(
        (-1 // 4) * KC.nonlocal_vertex(V, ρ_cl, ρ_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_qu, ρ_cl)
    )
    @test KC.vertex_kernel(L_nl) == V
    @test KC.statistics(L_nl) === Boson
    @test KC.field_families(L_nl) == [nl_ϕ]

    GF = @inferred KC.fourier_dressed_propagator(L_nl, Val(3))
    ΣF = @inferred SelfEnergy(GF)
    @test KC.retarded_component(ΣF) === ΣF.retarded
    @test KC.advanced_component(ΣF) === ΣF.advanced
    @test KC.keldysh_component(ΣF) === ΣF.keldysh
    @test size(KC.matrix(GF)) == (2, 2)
    @test size(KC.matrix(ΣF)) == (2, 2)

    graph, contribs = _single_graph_contributions(ΣF.retarded)
    @test length(contribs) == 2

    zero_q = KC.LinearMomentum([0, 0])
    exchange_q = KC.LinearMomentum([1, -1])

    hartree = only(filter(c -> KC.vertex_arguments(c.vertex_factor) == [zero_q], contribs))
    fock = only(filter(c -> KC.vertex_arguments(c.vertex_factor) == [exchange_q], contribs))
    @test KC.vertex_arguments(hartree) == [zero_q]
    @test KC.vertex_factors(hartree) == [hartree.vertex_factor]

    # Bosons have equal (+1) relative sign between Hartree V(0) and Fock V(k - q).
    @test fock.coefficient == hartree.coefficient

    # Local limit oracle: when V(q) = 1, Hartree + Fock reproduces the local 1-loop self-energy
    # across retarded, advanced, and keldysh components (with simplify=false).
    L_local = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    ΣF_local = SelfEnergy(
        fourier_transform(DressedPropagator(L_local, Val(1), Val(3); simplify=false))
    )
    for accessor in (KC.retarded_component, KC.advanced_component, KC.keldysh_component)
        nl_comp = accessor(ΣF)
        loc_comp = accessor(ΣF_local)
        @test length(nl_comp) == length(loc_comp)
        for (g, loc_cs) in loc_comp
            nl_cs = nl_comp.diagrams[g]
            @test sum(x.coefficient for x in nl_cs) == sum(x.coefficient for x in loc_cs)
        end
    end

    # Unary and binary subtraction, equality, and hashing on NonLocalVertex and Fourier results.
    L_sub =
        (-1 // 4) * KC.nonlocal_vertex(V, ρ_cl, ρ_qu) -
        (1 // 4) * KC.nonlocal_vertex(V, ρ_qu, ρ_cl)
    @test L_sub == L_nl
    @test hash(L_sub) == hash(L_nl)
    @test GF == KC.fourier_dressed_propagator(L_sub, Val(3))
    @test hash(GF) == hash(KC.fourier_dressed_propagator(L_sub, Val(3)))
    @test ΣF == SelfEnergy(KC.fourier_dressed_propagator(L_sub, Val(3)))
    @test hash(ΣF) == hash(SelfEnergy(KC.fourier_dressed_propagator(L_sub, Val(3))))

    # Numeric evaluation with @inferred.
    basis_vals = [2.3, 0.7]
    v_hartree = @inferred KC.evaluate_vertex_factor(V, hartree.vertex_factor, basis_vals)
    v_fock = @inferred KC.evaluate_vertex_factor(V, fock.vertex_factor, basis_vals)
    @test isapprox(v_hartree, yukawa(0.0); rtol=1e-12)
    @test isapprox(v_fock, yukawa(2.3 - 0.7); rtol=1e-12)

    total_val =
        @inferred(KC.evaluate_nonlocal_contribution(V, hartree, basis_vals)) +
        @inferred(KC.evaluate_nonlocal_contribution(V, fock, basis_vals))
    expected_val = hartree.coefficient * (yukawa(0.0) + yukawa(2.3 - 0.7))
    @test isapprox(total_val, expected_val; rtol=1e-12)

    # Asymmetric kernel (symmetric=false) keeps V(k - q) and V(q - k) separate.
    asym(p) = 1.0 / (1.0 + (p - 0.4)^2)
    V_asym = KC.transfer_kernel(:Vasym, asym; transfer_slots=[1, 2], symmetric=false)
    L_asym =
        (-1 // 4) * KC.nonlocal_vertex(V_asym, ρ_cl, ρ_qu) +
        (-1 // 4) * KC.nonlocal_vertex(V_asym, ρ_qu, ρ_cl)
    ΣF_asym = SelfEnergy(KC.fourier_dressed_propagator(L_asym, Val(3)))
    _, asym_contribs = _single_graph_contributions(ΣF_asym.retarded)
    @test length(asym_contribs) == 3
    q_args = Set(only(KC.vertex_arguments(c.vertex_factor)) for c in asym_contribs)
    @test q_args == Set((
        KC.LinearMomentum([0, 0]), KC.LinearMomentum([1, -1]), KC.LinearMomentum([-1, 1])
    ))

    # Directional momentum-transfer sign check for a single non-symmetrized bilocal term:
    # Under G(x_out - x_in) = ∫ e^{+i p (x_out - x_in)} G(p) and V(x - y) = ∫ e^{+i q (x - y)} V(q),
    # q = Σ_{barred at x} p - Σ_{unbarred at x} p.
    # For V(x - y) [bar(q)(x) c(x)] [bar(c)(y) c(y)] in Σ^R, external out (k) must contract
    # with bar(q)(x) (+k) and in the Fock exchange c(x) (-q_loop) contracts with bar(c)(y),
    # giving q = k - q_loop = LinearMomentum([1, -1]); swapping x <-> y flips q to [-1, 1].
    L_dir_xy = KC.nonlocal_vertex(V_asym, bar(q) * c, bar(c) * c)
    ΣF_dir_xy = SelfEnergy(KC.fourier_dressed_propagator(L_dir_xy, Val(3)))
    _, dir_xy_contribs = _single_graph_contributions(ΣF_dir_xy.retarded)
    dir_xy_fock = only(
        filter(c -> !iszero(only(KC.vertex_arguments(c.vertex_factor))), dir_xy_contribs)
    )
    @test only(KC.vertex_arguments(dir_xy_fock.vertex_factor)) == KC.LinearMomentum([1, -1])

    L_dir_yx = KC.nonlocal_vertex(V_asym, bar(c) * c, bar(q) * c)
    ΣF_dir_yx = SelfEnergy(KC.fourier_dressed_propagator(L_dir_yx, Val(3)))
    _, dir_yx_contribs = _single_graph_contributions(ΣF_dir_yx.retarded)
    dir_yx_fock = only(
        filter(c -> !iszero(only(KC.vertex_arguments(c.vertex_factor))), dir_yx_contribs)
    )
    @test only(KC.vertex_arguments(dir_yx_fock.vertex_factor)) == KC.LinearMomentum([-1, 1])
end

@testset "Hartree vs Fock with non-local V(q): Fermion & Pauli exclusion" begin
    ψ1, ψ2 = nl_ψ[One], nl_ψ[Two]
    ρ_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
    ρ_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2

    coulomb(p) = 1.0 / (p^2 + 0.5^2)
    V = KC.transfer_kernel(:V, coulomb; transfer_slots=[1, 2], symmetric=true)

    L_f = @inferred(
        (-1 // 4) * KC.nonlocal_vertex(V, ρ_cl, ρ_qu) +
            (-1 // 4) * KC.nonlocal_vertex(V, ρ_qu, ρ_cl)
    )
    @test KC.statistics(L_f) === Fermion

    GF_f = @inferred KC.fourier_dressed_propagator(L_f, Val(3))
    ΣF_f = @inferred SelfEnergy(GF_f)
    @test size(KC.matrix(ΣF_f)) == (2, 2)

    _, contribs = _single_graph_contributions(ΣF_f.retarded)
    @test length(contribs) == 2

    zero_q = KC.LinearMomentum([0, 0])
    exchange_q = KC.LinearMomentum([1, -1])

    hartree = only(filter(c -> KC.vertex_arguments(c.vertex_factor) == [zero_q], contribs))
    fock = only(filter(c -> KC.vertex_arguments(c.vertex_factor) == [exchange_q], contribs))
    @test KC.vertex_arguments(hartree) == [zero_q]
    @test KC.vertex_factors(hartree) == [hartree.vertex_factor]

    # Fermions have opposite (-1) relative sign between Hartree V(0) and Fock V(k - q).
    @test fock.coefficient == -hartree.coefficient
    @test !iszero(hartree.coefficient)

    # Pauli exclusion oracle: a constant contact potential V(q) = g cancels identically
    # for spinless fermions!
    const_V = KC.transfer_kernel(:V0, _ -> 3.7; transfer_slots=[1, 2], symmetric=true)
    basis_vals = [1.8, -0.6]
    contact_sum =
        KC.evaluate_nonlocal_contribution(const_V, hartree, basis_vals) +
        KC.evaluate_nonlocal_contribution(const_V, fock, basis_vals)
    @test iszero(contact_sum)

    # Non-local Coulomb evaluation: proportional to V(0) - V(k - q).
    hf_val =
        @inferred(KC.evaluate_nonlocal_contribution(V, hartree, basis_vals)) +
        @inferred(KC.evaluate_nonlocal_contribution(V, fock, basis_vals))
    @test isapprox(
        hf_val, hartree.coefficient * (coulomb(0.0) - coulomb(1.8 - (-0.6))); rtol=1e-12
    )
end

@testset "Mixed Bose-Fermi non-local vertex & general 4-leg kernel" begin
    ψ1, ψ2 = nl_ψ[One], nl_ψ[Two]
    χc, χq = nl_χ[Classical], nl_χ[Quantum]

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
    @test KC.statistics(L_bf) === Mixed

    # Distinct species have no exchange diagram: only Hartree V(0) appears.
    Σ_ψ = @inferred SelfEnergy(
        @inferred KC.fourier_dressed_propagator(L_bf, Val(3); target=nl_ψ)
    )
    Σ_χ = @inferred SelfEnergy(
        @inferred KC.fourier_dressed_propagator(L_bf, Val(3); target=nl_χ)
    )
    @test size(KC.matrix(Σ_ψ)) == (2, 2)
    @test size(KC.matrix(Σ_χ)) == (2, 2)

    _, ψ_contribs = _single_graph_contributions(Σ_ψ.retarded)
    @test length(ψ_contribs) == 1
    @test KC.vertex_arguments(only(ψ_contribs).vertex_factor) == [KC.LinearMomentum([0, 0])]

    _, χ_contribs = _single_graph_contributions(Σ_χ.retarded)
    @test length(χ_contribs) == 1
    @test KC.vertex_arguments(only(χ_contribs).vertex_factor) == [KC.LinearMomentum([0, 0])]

    # General 4-leg momentum kernel V(p1, p2, p3, p4) with Val(4) for type-stable evaluation.
    c, q = nl_ϕ[Classical], nl_ϕ[Quantum]
    V4 = @inferred KC.VertexKernel(
        :V4, (p1, p2, p3, p4) -> p1 + 2 * p2 + 3 * p3 + 4 * p4, Val(4)
    )
    L_4 = KC.NonLocalVertex(V4, [bar(c), c, bar(q), c]; coefficient=-1 // 2)
    Σ4 = @inferred SelfEnergy(@inferred KC.fourier_dressed_propagator(L_4, Val(3)))
    _, c4 = _single_graph_contributions(Σ4.retarded)
    @test !isempty(c4)
    for contrib in c4
        @test length(KC.vertex_arguments(contrib.vertex_factor)) == 4
        val = @inferred KC.evaluate_vertex_factor(V4, contrib.vertex_factor, [1.5, 0.25])
        @test val isa Float64
    end

    # Arity mismatch validation at construction time.
    V2 = KC.VertexKernel(:V2, (p1, p2) -> p1 + p2, Val(2))
    @test_throws ArgumentError KC.NonLocalVertex(V2, [bar(c), c, bar(q), c])
    @test_throws ArgumentError KC.nonlocal_vertex(V2, bar(c) * c, bar(q) * c)
end

@testset "Derivative couplings, Fourier sign conventions, and integration by parts" begin
    c, q = nl_ϕ[Classical], nl_ϕ[Quantum]
    ψ1, ψ2 = nl_ψ[One], nl_ψ[Two]

    # Higher-order partial & Leibniz product rule.
    @test derivatives(@inferred partial(c, :x, 0)) == Symbol[]
    @test derivatives(@inferred partial(c, :x, 2)) == [:x, :x]
    @test_throws ArgumentError partial(c, :x, -1)

    leibniz_b = @inferred partial(c * bar(q), :x)
    @test Set(KC.terms(leibniz_b)) ==
        Set(KC.terms(partial(c, :x) * bar(q) + c * partial(bar(q), :x)))

    leibniz_f = @inferred partial(ψ1 * bar(ψ2), :t)
    @test Set(KC.terms(leibniz_f)) ==
        Set(KC.terms(partial(ψ1, :t) * bar(ψ2) + ψ1 * partial(bar(ψ2), :t)))

    # Higher-order partial on QMul and QAdd (n = 0, 2, -1) and fermionic Leibniz nilpotency.
    qmul_expr = c * bar(q)
    qadd_expr = c * bar(q) + q * bar(c)
    @test Set(KC.terms(@inferred partial(qmul_expr, :x, 0))) == Set(KC.terms(qmul_expr))
    @test Set(KC.terms(@inferred partial(qadd_expr, :x, 0))) == Set(KC.terms(qadd_expr))
    @test Set(KC.terms(@inferred partial(qmul_expr, :x, 2))) ==
        Set(KC.terms(partial(partial(qmul_expr, :x), :x)))
    @test Set(KC.terms(@inferred partial(qadd_expr, :x, 2))) ==
        Set(KC.terms(partial(partial(qadd_expr, :x), :x)))
    @test_throws ArgumentError partial(qmul_expr, :x, -1)
    @test_throws ArgumentError partial(qadd_expr, :x, -1)

    # Fermionic Leibniz nilpotency: ∂_x(ψ1 * ∂_x(ψ1)) = (∂_x ψ1)(∂_x ψ1) + ψ1 (∂_x^2 ψ1)
    # and the first term vanishes by Grassmann nilpotency!
    f_leibniz_nil = @inferred partial(ψ1 * partial(ψ1, :x), :x)
    @test Set(KC.terms(f_leibniz_nil)) == Set(KC.terms(ψ1 * partial(ψ1, :x, 2)))

    # Explicit Fourier sign conventions:
    # outgoing/unbarred leg: (-i ω)^n_t (+i k_x)^n_x
    # incoming/barred leg:   (+i ω)^n_t (-i k_x)^n_x
    # Test via gradient coupling (∂_x bar(ψ)) (∂_x ψ) ρ_χ_cl
    # and time-derivative coupling (∂_t bar(ψ)) (∂_t ψ) ρ_χ_cl.
    χc, χq = nl_χ[Classical], nl_χ[Quantum]
    ρ_χ_cl = bar(χc) * χc + bar(χq) * χq
    L_grad = InteractionLagrangian(
        (partial(bar(ψ1), :x) * partial(ψ1, :x) + partial(bar(ψ2), :x) * partial(ψ2, :x)) *
        ρ_χ_cl,
        :g,
    )
    Σ_grad = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_grad, Val(1), Val(3); target=nl_ψ, simplify=false)
        ),
    )
    _, grad_contribs = _single_graph_contributions(Σ_grad.retarded)
    grad_kin = KC.kinematic_factor(only(grad_contribs))

    k4 = (t=1.3, x=2.5, y=0.0, z=0.0)
    q4 = (t=0.7, x=-1.1, y=0.0, z=0.0)
    # External leg enters with (-i k_x) on barred and leaves with (+i k_x) on unbarred:
    # (-i k_x) * (+i k_x) = +k_x^2.
    val_grad = @inferred KC.evaluate_kinematic_factor(grad_kin, [k4, q4])
    @test isapprox(val_grad, (-im * k4.x) * (im * k4.x); rtol=1e-12)

    # Time derivative: (+i ω) on barred * (-i ω) on unbarred = +ω^2.
    L_time = InteractionLagrangian(
        (partial(bar(ψ1), :t) * partial(ψ1, :t) + partial(bar(ψ2), :t) * partial(ψ2, :t)) *
        ρ_χ_cl,
        :g,
    )
    Σ_time = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_time, Val(1), Val(3); target=nl_ψ, simplify=false)
        ),
    )
    _, time_contribs = _single_graph_contributions(Σ_time.retarded)
    time_kin = KC.kinematic_factor(only(time_contribs))
    val_time = @inferred KC.evaluate_kinematic_factor(time_kin, [k4, q4])
    @test isapprox(val_time, (im * k4.t) * (-im * k4.t); rtol=1e-12)

    # Mixed time + space derivative: (∂_t bar(ψ)) (∂_x ψ) -> (+i ω)(+i k_x) = -ω k_x.
    L_tx = InteractionLagrangian(
        (partial(bar(ψ1), :t) * partial(ψ1, :x) + partial(bar(ψ2), :t) * partial(ψ2, :x)) *
        ρ_χ_cl,
        :g,
    )
    Σ_tx = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_tx, Val(1), Val(3); target=nl_ψ, simplify=false)
        ),
    )
    _, tx_contribs = _single_graph_contributions(Σ_tx.retarded)
    tx_kin = KC.kinematic_factor(only(tx_contribs))
    val_tx = @inferred KC.evaluate_kinematic_factor(tx_kin, [k4, q4])
    @test isapprox(val_tx, (im * k4.t) * (im * k4.x); rtol=1e-12)

    # Also verify tuple (t, x, y, z) evaluation matches NamedTuple evaluation.
    val_tx_tuple = @inferred KC.evaluate_kinematic_factor(
        tx_kin, [(k4.t, k4.x, k4.y, k4.z), (q4.t, q4.x, q4.y, q4.z)]
    )
    @test isapprox(val_tx_tuple, val_tx; rtol=1e-12)

    # Integration-by-parts consistency:
    # A total derivative ∂_x(bar(ψ) * ψ) * ρ_χ_cl vanishes in Fourier space because
    # (-i k_x) + (+i k_x) = 0 on the external legs!
    L_ibp_left = InteractionLagrangian(
        (partial(bar(ψ1), :x) * ψ1 + partial(bar(ψ2), :x) * ψ2) * ρ_χ_cl, :g
    )
    L_ibp_right = InteractionLagrangian(
        -(bar(ψ1) * partial(ψ1, :x) + bar(ψ2) * partial(ψ2, :x)) * ρ_χ_cl, :g
    )
    Σ_left = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_ibp_left, Val(1), Val(3); target=nl_ψ, simplify=false)
        ),
    )
    Σ_right = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_ibp_right, Val(1), Val(3); target=nl_ψ, simplify=false)
        ),
    )
    _, c_left = _single_graph_contributions(Σ_left.retarded)
    _, c_right = _single_graph_contributions(Σ_right.retarded)
    eval_left = sum(
        c.coefficient * KC.evaluate_kinematic_factor(c.kinematic, [k4, q4]) for c in c_left
    )
    eval_right = sum(
        c.coefficient * KC.evaluate_kinematic_factor(c.kinematic, [k4, q4]) for c in c_right
    )
    @test isapprox(eval_left, eval_right; rtol=1e-12)

    # Combined non-local + derivative vertex with NamedTuple 4-momenta.
    V_nl = KC.transfer_kernel(
        :Vnl, p -> 1.0 / (1.0 + p.x^2); transfer_slots=[1, 2], symmetric=true
    )
    L_comb = KC.nonlocal_vertex(V_nl, partial(bar(ψ1), :x) * partial(ψ1, :x), ρ_χ_cl)
    Σ_comb = SelfEnergy(KC.fourier_dressed_propagator(L_comb, Val(3); target=nl_ψ))
    _, comb_contribs = _single_graph_contributions(Σ_comb.retarded)
    comb_c = only(comb_contribs)
    comb_val = @inferred KC.evaluate_nonlocal_contribution(V_nl, comb_c, [k4, q4])
    @test isapprox(comb_val, comb_c.coefficient * (k4.x^2) * 1.0; rtol=1e-12)
end

@testset "2-loop (O=2) non-local local-limit oracle: Boson and Fermion" begin
    @qfields nl2_ϕ::Boson nl2_ψu::Fermion nl2_ψd::Fermion

    # --- Boson 2-loop local-limit oracle ---
    c, q = nl2_ϕ[Classical], nl2_ϕ[Quantum]
    ρ_cl = bar(c) * c + bar(q) * q
    ρ_qu = bar(c) * q + bar(q) * c

    V_const = KC.transfer_kernel(:V1, _ -> 1.0; transfer_slots=[1, 2], symmetric=true)
    L_nl_b =
        (-1 // 4) * KC.nonlocal_vertex(V_const, ρ_cl, ρ_qu) +
        (-1 // 4) * KC.nonlocal_vertex(V_const, ρ_qu, ρ_cl)

    GF2_b = @inferred KC.fourier_dressed_propagator(L_nl_b, Val(2), Val(5))
    ΣF2_b = @inferred SelfEnergy(GF2_b)
    @test KC.order(GF2_b) == 2
    @test KC.order(ΣF2_b) == 2
    @test KC.parameters(GF2_b) == KC.parameters(L_nl_b)^2
    @test KC.parameters(ΣF2_b) == KC.parameters(L_nl_b)^2
    @test size(KC.matrix(GF2_b)) == (2, 2)
    @test size(KC.matrix(ΣF2_b)) == (2, 2)

    # 1PR diagrams (such as double-tadpoles) are present in GF2_b but rejected by SelfEnergy.
    @test any(!KC.is_irreducible(KC.contractions(g.coordinate)) for (g, _) in GF2_b.keldysh)

    L_loc_b = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    ΣF2_loc_b = SelfEnergy(
        fourier_transform(DressedPropagator(L_loc_b, Val(2), Val(5); simplify=false))
    )

    basis_vals = [1.7, -0.4, 0.9]
    for accessor in (KC.retarded_component, KC.advanced_component, KC.keldysh_component)
        nl_comp = accessor(ΣF2_b)
        loc_comp = accessor(ΣF2_loc_b)
        @test length(nl_comp) == length(loc_comp)
        @test !isempty(nl_comp)
        for (g, loc_cs) in loc_comp
            @test haskey(nl_comp.diagrams, g)
            nl_cs = nl_comp.diagrams[g]
            @test sum(x.coefficient for x in nl_cs) == sum(x.coefficient for x in loc_cs)
            nl_num = sum(
                @inferred(KC.evaluate_nonlocal_contribution(V_const, x, basis_vals)) for
                x in nl_cs
            )
            loc_num = sum(ComplexF64(x.coefficient) for x in loc_cs)
            @test isapprox(nl_num, loc_num; rtol=1e-12)
        end
    end

    # --- Fermion 2-species (Hubbard-like) 2-loop local-limit oracle ---
    u1, u2 = nl2_ψu[One], nl2_ψu[Two]
    d1, d2 = nl2_ψd[One], nl2_ψd[Two]
    ρu_cl = bar(u2) * u1 + bar(u1) * u2
    ρu_qu = bar(u1) * u1 + bar(u2) * u2
    ρd_cl = bar(d2) * d1 + bar(d1) * d2
    ρd_qu = bar(d1) * d1 + bar(d2) * d2

    L_nl_f =
        (-1 // 2) * KC.nonlocal_vertex(V_const, ρu_cl, ρd_qu) +
        (-1 // 2) * KC.nonlocal_vertex(V_const, ρu_qu, ρd_cl)
    GF2_f = @inferred KC.fourier_dressed_propagator(L_nl_f, Val(2), Val(5); target=nl2_ψu)
    ΣF2_f = @inferred SelfEnergy(GF2_f)
    @test KC.order(ΣF2_f) == 2
    @test KC.statistics(ΣF2_f) === Fermion

    L_loc_f = InteractionLagrangian((-1 // 2) * (ρu_cl * ρd_qu + ρu_qu * ρd_cl), :g)
    ΣF2_loc_f = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_loc_f, Val(2), Val(5); target=nl2_ψu, simplify=false)
        ),
    )

    for accessor in (KC.retarded_component, KC.advanced_component, KC.keldysh_component)
        nl_comp = accessor(ΣF2_f)
        loc_comp = accessor(ΣF2_loc_f)
        @test length(nl_comp) == length(loc_comp)
        @test !isempty(nl_comp)
        for (g, loc_cs) in loc_comp
            @test haskey(nl_comp.diagrams, g)
            nl_cs = nl_comp.diagrams[g]
            @test sum(x.coefficient for x in nl_cs) == sum(x.coefficient for x in loc_cs)
            nl_num = sum(
                @inferred(KC.evaluate_nonlocal_contribution(V_const, x, basis_vals)) for
                x in nl_cs
            )
            loc_num = sum(ComplexF64(x.coefficient) for x in loc_cs)
            @test isapprox(nl_num, loc_num; rtol=1e-12)
        end
    end

    # Input validation for order and edge count.
    @test_throws ArgumentError KC.fourier_dressed_propagator(L_nl_b, Val(0), Val(1))
    @test_throws ArgumentError KC.fourier_dressed_propagator(L_nl_b, Val(2), Val(3))
end

@testset "2-loop (O=2) GW/RPA bubble vs sunset exchange: Boson and Fermion" begin
    c, q = nl_ϕ[Classical], nl_ϕ[Quantum]
    ρb_cl = bar(c) * c + bar(q) * q
    ρb_qu = bar(c) * q + bar(q) * c

    ψ1, ψ2 = nl_ψ[One], nl_ψ[Two]
    ρf_cl = bar(ψ2) * ψ1 + bar(ψ1) * ψ2
    ρf_qu = bar(ψ1) * ψ1 + bar(ψ2) * ψ2

    yukawa(p) = 1.0 / (p^2 + 0.8^2)
    V = KC.transfer_kernel(:Vyuk, yukawa; transfer_slots=[1, 2], symmetric=true)

    L_b =
        (-1 // 4) * KC.nonlocal_vertex(V, ρb_cl, ρb_qu) +
        (-1 // 4) * KC.nonlocal_vertex(V, ρb_qu, ρb_cl)
    L_f =
        (-1 // 4) * KC.nonlocal_vertex(V, ρf_cl, ρf_qu) +
        (-1 // 4) * KC.nonlocal_vertex(V, ρf_qu, ρf_cl)

    Σ2_b = @inferred SelfEnergy(
        @inferred KC.fourier_dressed_propagator(L_b, Val(2), Val(5))
    )
    Σ2_f = @inferred SelfEnergy(
        @inferred KC.fourier_dressed_propagator(L_f, Val(2), Val(5))
    )

    # Spinless Fermion 2-loop Pauli exclusion: constant V(q) = const cancels identically
    # across all retarded, advanced, and Keldysh 1PI diagrams.
    for accessor in (KC.retarded_component, KC.advanced_component, KC.keldysh_component)
        comp = accessor(Σ2_f)
        @test !isempty(comp)
        for (_, cs) in comp
            @test iszero(sum(x.coefficient for x in cs))
        end
    end

    # Extract sunset-topology (topology == [3]) graphs in Σ^R for both Boson and Fermion.
    b_sunsets = [
        (g, cs) for (g, cs) in Σ2_b.retarded if collect(g.coordinate.topology) == [3]
    ]
    f_sunsets = [
        (g, cs) for (g, cs) in Σ2_f.retarded if collect(g.coordinate.topology) == [3]
    ]
    @test !isempty(b_sunsets)
    @test length(b_sunsets) == length(f_sunsets)

    # Pick the RRA sunset graph present in both Boson and Fermion Σ^R.
    target_types = [
        KC.PropagatorType.Retarded, KC.PropagatorType.Retarded, KC.PropagatorType.Advanced
    ]
    _, b_cs = only(
        filter(
            p ->
                [KC.propagator_type(e) for e in KC.contractions(p[1].coordinate)] == target_types,
            b_sunsets,
        ),
    )
    _, f_cs = only(
        filter(
            p ->
                [KC.propagator_type(e) for e in KC.contractions(p[1].coordinate)] == target_types,
            f_sunsets,
        ),
    )

    @test length(b_cs) == 3
    @test length(f_cs) == 3

    # Separate direct RPA/ring bubble (q1 == q2, V(q)^2) from exchange sunset (q1 != q2, V(q1)V(q2)).
    is_rpa(c) = begin
        vf1, vf2 = KC.vertex_factors(c)
        only(KC.vertex_arguments(vf1)) == only(KC.vertex_arguments(vf2))
    end
    b_rpa = filter(is_rpa, b_cs)
    b_exch = filter(!is_rpa, b_cs)
    f_rpa = filter(is_rpa, f_cs)
    f_exch = filter(!is_rpa, f_cs)

    @test length(b_rpa) == 2
    @test length(b_exch) == 1
    @test length(f_rpa) == 2
    @test length(f_exch) == 1

    # Closed fermion loop flips the sign of RPA bubble terms (+1/8 vs -1/8), while the
    # exchange sunset has no closed fermion loop and retains the same sign (-1/4).
    @test all(x.coefficient == -1 // 8 for x in b_rpa)
    @test only(b_exch).coefficient == -1 // 4
    @test all(x.coefficient == 1 // 8 for x in f_rpa)
    @test only(f_exch).coefficient == -1 // 4

    # Quantitative numeric verification of |V(k - q1) ± V(k - q2)|^2 structure.
    k_val, q1_val, q2_val = 2.1, -0.7, 1.3
    basis_vals = [k_val, q1_val, q2_val]
    b_total = sum(
        @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for x in b_cs
    )
    f_total = sum(
        @inferred(KC.evaluate_nonlocal_contribution(V, x, basis_vals)) for x in f_cs
    )

    v1 = yukawa(k_val - q1_val)
    v2 = yukawa(k_val - q2_val)
    @test isapprox(b_total, (-1 // 8) * (v1 + v2)^2; rtol=1e-12)
    @test isapprox(f_total, (1 // 8) * (v1 - v2)^2; rtol=1e-12)
end

@testset "2-loop (O=2) combined derivative + non-local vertex" begin
    ψ1, ψ2 = nl_ψ[One], nl_ψ[Two]
    χc, χq = nl_χ[Classical], nl_χ[Quantum]
    ρ_χ_cl = bar(χc) * χc + bar(χq) * χq
    ρ_χ_qu = bar(χc) * χq + bar(χq) * χc

    V_nl = KC.transfer_kernel(
        :Vderiv2, p -> 1.0 / (1.0 + p.x^2); transfer_slots=[1, 2], symmetric=true
    )
    L_comb =
        (-1 // 2) * KC.nonlocal_vertex(
            V_nl,
            partial(bar(ψ1), :x) * partial(ψ1, :x) + partial(bar(ψ2), :x) * partial(ψ2, :x),
            ρ_χ_cl,
        ) +
        (-1 // 2) * KC.nonlocal_vertex(
            V_nl,
            partial(bar(ψ2), :x) * partial(ψ1, :x) + partial(bar(ψ1), :x) * partial(ψ2, :x),
            ρ_χ_qu,
        )

    GF2_comb = @inferred KC.fourier_dressed_propagator(L_comb, Val(2), Val(5); target=nl_ψ)
    ΣF2_comb = @inferred SelfEnergy(GF2_comb)
    @test KC.order(ΣF2_comb) == 2
    @test !isempty(ΣF2_comb.retarded)

    k4 = (t=1.3, x=2.5, y=0.0, z=0.0)
    q1_4 = (t=0.7, x=-1.1, y=0.0, z=0.0)
    q2_4 = (t=-0.3, x=0.6, y=0.0, z=0.0)
    basis4 = [k4, q1_4, q2_4]

    # Verify every 2-loop contribution evaluates with @inferred and carries 2 vertex factors.
    for (_, cs) in ΣF2_comb.retarded
        for contrib in cs
            vfs = @inferred KC.vertex_factors(contrib)
            @test length(vfs) == 2
            val = @inferred KC.evaluate_nonlocal_contribution(V_nl, contrib, basis4)
            @test val isa ComplexF64
            @test isfinite(val)
        end
    end

    # Local-limit oracle for the 2-loop derivative + non-local vertex when V(q) = 1.
    V_one = KC.transfer_kernel(:Vone, _ -> 1.0; transfer_slots=[1, 2], symmetric=true)
    L_loc_comb = InteractionLagrangian(
        (-1 // 2) * (
            (
                partial(bar(ψ1), :x) * partial(ψ1, :x) +
                partial(bar(ψ2), :x) * partial(ψ2, :x)
            ) * ρ_χ_cl +
            (
                partial(bar(ψ2), :x) * partial(ψ1, :x) +
                partial(bar(ψ1), :x) * partial(ψ2, :x)
            ) * ρ_χ_qu
        ),
        :g,
    )
    ΣF2_loc_comb = SelfEnergy(
        fourier_transform(
            DressedPropagator(L_loc_comb, Val(2), Val(5); target=nl_ψ, simplify=false)
        ),
    )
    for accessor in (KC.retarded_component, KC.advanced_component, KC.keldysh_component)
        nl_comp = accessor(ΣF2_comb)
        loc_comp = accessor(ΣF2_loc_comb)
        @test length(nl_comp) == length(loc_comp)
        for (g, loc_cs) in loc_comp
            nl_cs = nl_comp.diagrams[g]
            nl_eval = sum(
                KC.evaluate_nonlocal_contribution(V_one, x, basis4) for x in nl_cs
            )
            loc_eval = sum(
                x.coefficient * KC.evaluate_kinematic_factor(x.kinematic, basis4) for
                x in loc_cs
            )
            @test isapprox(nl_eval, loc_eval; rtol=1e-12)
        end
    end
end
