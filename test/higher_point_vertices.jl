using KeldyshContraction, Test
using KeldyshContraction: topologies
import KeldyshContraction as KC

@qfields hpv_φ::Boson hpv_ψ::Boson hpv_f::Fermion hpv_χ::Boson

function _restored_parent_has_zero_loop(
    diag::KC.BetheSalpeterDiagram{S}, t2::FieldFamily{S}
) where {S<:KC.Statistics}
    _, _, out2, in2 = diag.attachments
    _, _, row2, col2 = diag.keldysh
    cut2 = if KC.is_self_conjugate(t2)
        KC.Contraction(t2[col2](in2), t2[row2](out2))
    else
        KC.Contraction(t2[col2](out2), bar(t2[row2])(in2))
    end
    restored = KC.Contraction{S}[c for c in KC.contractions(diag)]
    push!(restored, cut2)
    return KC.has_zero_loop(restored)
end

@testset "phi^3 1-loop triangle EffectiveVertex Gamma^(3)" begin
    c, q = hpv_φ[Classical], hpv_φ[Quantum]
    # Neutral cubic Keldysh interaction built from real combinations (c + bar(c)) and (q + bar(q)).
    φc = c + bar(c)
    φq = q + bar(q)
    L_phi3 = ChargedInteractionLagrangian(
        (1 // 6) * (φc^2 * φq + (1 // 3) * φq^3), hpv_φ => 0; parameter=:g
    )

    # Tree-level 3-point vertex (O = 1, N = 3, E = 0).
    Γ3_tree = @inferred KC.effective_vertex(L_phi3, (c, c, q), Val(1), Val(0))
    @test KC.order(Γ3_tree) == 1
    @test KC.statistics(Γ3_tree) === Boson
    @test KC.external_legs(Γ3_tree) == 3
    @test KC.parameters(Γ3_tree) == KC.parameter_monomial(:g)
    @test length(Γ3_tree) == 1
    # (1/6) * (2! ways to match (c,c)) * 1 = 1/3.
    @test only(values(KC.vertex_terms(Γ3_tree))) == 1 // 3

    # 1-loop triangle vertex correction (O = 3, N = 3, E = 3).
    Γ3_1loop = @inferred KC.effective_vertex(L_phi3, (c, c, q), Val(3), Val(3))
    @test KC.order(Γ3_1loop) == 3
    @test KC.external_legs(Γ3_1loop) == 3
    @test KC.parameters(Γ3_1loop) == KC.parameter_monomial(:g)^3
    @test !isempty(Γ3_1loop)

    # Every 1PI 3-vertex, 3-internal-edge diagram with 3 external legs is a triangle [1, 1, 1]
    # with one external leg attached to each of Bulk(1), Bulk(2), Bulk(3).
    topos = topologies(Γ3_1loop)
    @test length(topos) == 1
    @test collect(only(keys(topos))) == [1, 1, 1]
    for (diag, coeff) in Γ3_1loop
        @test !iszero(coeff)
        leg_positions = sort([Int(KC.index(KC.position(f))) for f in KC.vertex_legs(diag)])
        @test leg_positions == [1, 2, 3]
        @test length(KC.contractions(diag)) == 3
    end

    # Component filter matches the requested Keldysh tuple and excludes mismatched tuples.
    comp_ccq = @inferred KC.vertex_component(Γ3_1loop, (Classical, Classical, Quantum))
    @test comp_ccq == Γ3_1loop
    comp_qqq = KC.vertex_component(Γ3_1loop, (Quantum, Quantum, Quantum))
    @test isempty(comp_qqq)

    # Exact symmetry-factor-1 hand-verified triangle check:
    # With L_tri = (1/2) c^2 bar(c) + (1/2) c bar(c)^2 + c q bar(c) and external (q, c, bar(c)),
    # there are 3 distinct directed G^K triangles (2 cyclic + 1 non-cyclic), each with symmetry
    # factor 1 and exact coefficient (-i)(i^3)(i^3) = +im.
    L_tri = ChargedInteractionLagrangian(
        (1 // 2) * c^2 * bar(c) + (1 // 2) * c * bar(c)^2 + c * q * bar(c),
        hpv_φ => 0;
        parameter=:g,
    )
    Γ3_tri = @inferred KC.effective_vertex(L_tri, (q, c, bar(c)), Val(3), Val(3))
    gk_tris = [v for (d, v) in Γ3_tri if all(KC.is_keldysh, KC.contractions(d))]
    @test length(gk_tris) == 3
    @test all(v == im for v in gk_tris)

    # Explicit 1PR rejection: at O = 2, N = 4, E = 1, every connected diagram is a tree-level
    # single-propagator exchange (1P-reducible), so the 1PI EffectiveVertex must be empty.
    Γ4_1pr = @inferred KC.effective_vertex(L_phi3, (c, c, c, q), Val(2), Val(1))
    @test isempty(Γ4_1pr)
end

@testset "phi^4 1-loop s, t, u fish diagrams and exact 1/2 symmetry factor" begin
    c, q = hpv_φ[Classical], hpv_φ[Quantum]
    # Use a single-orientation-paired real-like quartic vertex to check exact 1/2 symmetry
    # factor per channel: L = -(1/4) * (c^2 bar(c) bar(q) + c q bar(c)^2).
    # First test a full real-scalar Keldysh phi^4 vertex with (φc^3 φq + φc φq^3) where
    # φc = c + bar(c), φq = q + bar(q).
    φc = c + bar(c)
    φq = q + bar(q)
    L_phi4 = ChargedInteractionLagrangian(
        -(1 // 24) * (φc^3 * φq + φc * φq^3), hpv_φ => 0; parameter=:λ
    )

    # Tree-level check: for (c, c, c, q), the 3 c's match in 3! = 6 ways -> -6/24 = -1/4.
    Γ4_tree = @inferred KC.effective_vertex(L_phi4, (c, c, c, q), Val(1), Val(0))
    @test length(Γ4_tree) == 1
    @test only(values(KC.vertex_terms(Γ4_tree))) == -1 // 4

    # 1-loop 4-point vertex (O = 2, N = 4, E = 2) for (c, c, c, q).
    Γ4_1loop = @inferred KC.effective_vertex(L_phi4, (c, c, c, q), Val(2), Val(2))
    @test KC.order(Γ4_1loop) == 2
    @test KC.external_legs(Γ4_1loop) == 4
    @test KC.parameters(Γ4_1loop) == KC.parameter_monomial(:λ)^2
    @test !isempty(Γ4_1loop)

    # Every diagram has bulk fish/bubble topology [2].
    topos = topologies(Γ4_1loop)
    @test length(topos) == 1
    @test collect(only(keys(topos))) == [2]

    # Classify diagrams by which pair of external legs shares the same vertex as leg 1:
    # s-channel: {1, 2} | {3, 4}
    # t-channel: {1, 3} | {2, 4}
    # u-channel: {1, 4} | {2, 3}
    channel_sums = Dict{Symbol,KC.ComplexRationals}(:s => 0, :t => 0, :u => 0)
    for (diag, coeff) in Γ4_1loop
        pos = [KC.position(f) for f in KC.vertex_legs(diag)]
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
        channel_sums[ch] += coeff
    end

    # All three channels are present and equal by crossing symmetry of the 3 identical c legs.
    @test !iszero(channel_sums[:s])
    @test channel_sums[:s] == channel_sums[:t]
    @test channel_sums[:s] == channel_sums[:u]

    # Exact symmetry factor 1/2 check on a pure single-term quartic vertex:
    # L_pure = -(1/4) c^2 bar(c) bar(q) -> vertex with bare amplitude -1 for (c, c, bar(c), bar(q)).
    # Using L = -(1/2) c^2 bar(c) bar(q) + -(1/2) c q bar(c)^2 (standard elastic |ψ|^4 subset):
    L_pp = InteractionLagrangian(-(1 // 2) * (c^2 * bar(c) * bar(q) + c * q * bar(c)^2), :λ)
    # Tree level for (c, c, bar(c), bar(q)): 2! ways for (c,c) * (-1/2) = -1.
    Γ4_pp_tree = KC.effective_vertex(L_pp, (c, c, bar(c), bar(q)), Val(1), Val(0))
    @test only(values(KC.vertex_terms(Γ4_pp_tree))) == -1
    # 1-loop particle-particle channel for (c, c, bar(c), bar(q)) has 2 identical parallel internal
    # lines: G^K(2,1) G^R(2,1) (not identical) or G^K(2,1) G^K(2,1) (identical, symmetry factor 1/2).
    Γ4_pp = KC.effective_vertex(L_pp, (c, c, bar(c), bar(q)), Val(2), Val(2))
    pp_diags = [
        (d, v) for (d, v) in Γ4_pp if
        KC.position(KC.vertex_legs(d)[1]) == KC.position(KC.vertex_legs(d)[2])
    ]
    @test !isempty(pp_diags)
    # For the two parallel lines G^R(2,1) and G^K(2,1) with bare vertices (-1/2) and (-1/2):
    # (-i)(i^2/2!)(i^2) * 2 (vertex choice) * (-1/2)^2 * (2! ext c) * (2! ext bar(c)bar(q) -> 1) * ...
    # Check exact value: with two identical G^K(2,1) lines (if present) or distinct (G^R, G^K),
    # the total pp-channel amplitude is purely imaginary with exact rational magnitude.
    pp_sum = sum(last, pp_diags)
    @test pp_sum == -im
    # In L_pp, vertex 1 has c^2 bar(c) bar(q) (provides ext c,c and internal bar(c), bar(q)),
    # vertex 2 has c q bar(c)^2 (provides ext bar(c), bar(q)? No, bar(c)^2 has no bar(q)!).
    # Instead, vertex 1 = c^2 bar(c) bar(q) provides ext (c,c) and internal (bar(c), bar(q)),
    # vertex 2 = c^2 bar(c) bar(q) provides ext (bar(c), bar(q)) and internal (c, c) -> two internal
    # lines (c -> bar(c) = G^K) and (c -> bar(q) = G^R):
    # count = 2 (v1/v2) * 2 (c,c at v1) * 1 (bar(c),bar(q) at v2) * 2 (match c,c to bar(c),bar(q)) = 8
    # coeff = (-i)(i^2/2!)(i^2) * (-1/2)^2 * 8 = (-i/2) * (1/4) * 8 = -im!
    # Wait: the 1/2! from O=2 cancels 2 (v1/v2), and the 2 identical c's at v2 give factor 2 which
    # cancels (1/2) when internal lines are distinct (G^K, G^R).
    # For identical internal lines (G^K, G^K), test external (c, c, bar(q), bar(q)) with c^2 bar(q)^2:
    L_ident = InteractionLagrangian(
        -(1 // 4) * (c^2 * bar(c)^2 + q^2 * bar(q)^2 + 2 * c^2 * bar(q)^2), :λ
    )
    Γ4_ident = KC.effective_vertex(L_ident, (c, c, bar(q), bar(q)), Val(2), Val(2))
    # Vertex 1 = -(1/4) c^2 bar(c)^2 (ext c,c; int bar(c), bar(c)),
    # Vertex 2 = -(1/4) * 2 c^2 bar(q)^2 = -(1/2) c^2 bar(q)^2 (ext bar(q), bar(q); int c, c).
    # Bare vertices: v1 has amplitude (-1/4)*2!*2! = -1, v2 has amplitude (-1/2)*2!*2! = -2.
    # 1-loop pp bubble with TWO identical G^K internal lines has symmetry factor 1/2:
    # (-i) * (1/2) * (-1) * (-2) = -im (vs -2im without the 1/2 symmetry factor)!
    pp_ident = [
        v for (d, v) in Γ4_ident if
        KC.position(KC.vertex_legs(d)[1]) == KC.position(KC.vertex_legs(d)[2]) &&
            all(KC.is_keldysh, KC.contractions(d))
    ]
    @test length(pp_ident) == 1
    @test only(pp_ident) == -im
end

@testset "complex |psi|^4 Keldysh 1-loop EffectiveVertex (pp ladder + ph bubbles)" begin
    c, q = hpv_ψ[Classical], hpv_ψ[Quantum]
    L_psi4 = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )

    # Full component enumeration (all non-vanishing Keldysh tuples at O = 2, N = 4, E = 2).
    Γ4_all = @inferred KC.effective_vertex(L_psi4, Val(2), Val(4), Val(2))
    @test KC.order(Γ4_all) == 2
    @test KC.external_legs(Γ4_all) == 4
    @test !isempty(Γ4_all)
    @test length(topologies(Γ4_all)) == 1
    @test collect(only(keys(topologies(Γ4_all)))) == [2]

    # Focus on the physical response component (c, c, bar(q), bar(c)) (sorted field order:
    # Quantum < Classical) as well as explicit unsorted (c, c, bar(c), bar(q)).
    Γ4_cc_qc = @inferred KC.effective_vertex(L_psi4, (c, c, bar(q), bar(c)), Val(2), Val(2))
    @test !isempty(Γ4_cc_qc)
    @test KC.vertex_component(Γ4_all, (Classical, Classical, Quantum, Classical)) ==
        Γ4_cc_qc

    Γ4_cc_cq = @inferred KC.effective_vertex(L_psi4, (c, c, bar(c), bar(q)), Val(2), Val(2))
    @test length(Γ4_cc_cq) == length(Γ4_cc_qc)

    # Separate particle-particle ladder (legs 1,2 together; parallel internal lines)
    # from particle-hole bubbles (legs 1,3 or 1,4 together; antiparallel internal lines).
    n_pp = 0
    n_ph_t = 0
    n_ph_u = 0
    for (diag, coeff) in Γ4_cc_cq
        @test !iszero(coeff)
        pos = [KC.position(f) for f in KC.vertex_legs(diag)]
        edges = KC.contractions(diag)
        if pos[1] == pos[2] && pos[3] == pos[4]
            n_pp += 1
            # Particle-particle channel: both internal lines have the same direction!
            @test KC.positions(edges[1]) == KC.positions(edges[2])
        elseif pos[1] == pos[3] && pos[2] == pos[4]
            n_ph_t += 1
            # Particle-hole channel: internal lines are antiparallel!
            p1, p2 = KC.positions(edges[1]), KC.positions(edges[2])
            @test p1[1] == p2[2] && p1[2] == p2[1]
        elseif pos[1] == pos[4] && pos[2] == pos[3]
            n_ph_u += 1
            p1, p2 = KC.positions(edges[1]), KC.positions(edges[2])
            @test p1[1] == p2[2] && p1[2] == p2[1]
        else
            @test false
        end
    end
    @test n_pp > 0
    @test n_ph_t > 0
    @test n_ph_u > 0
    @test n_ph_t == n_ph_u
end

@testset "EffectiveVertex from DressedPropagator (N = 2 consistency with -SelfEnergy)" begin
    c, q = hpv_ψ[Classical], hpv_ψ[Quantum]
    L = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    G = DressedPropagator(L, Val(1), Val(3); simplify=false)
    Σ = SelfEnergy(G)
    Γ2_from_G = @inferred KC.effective_vertex(G)
    @test KC.EffectiveVertex(G) == Γ2_from_G
    @test KC.order(Γ2_from_G) == 1
    @test KC.external_legs(Γ2_from_G) == 2
    @test KC.parameters(Γ2_from_G) == KC.parameters(Σ)

    # Check exact diagram-by-diagram equality with effective_vertex(L, ...) and -SelfEnergy.
    ret_Γ = KC.vertex_component(Γ2_from_G, (Classical, Quantum))
    adv_Γ = KC.vertex_component(Γ2_from_G, (Quantum, Classical))
    kel_Γ = KC.vertex_component(Γ2_from_G, (Quantum, Quantum))
    @test ret_Γ == KC.effective_vertex(L, (c, bar(q)), Val(1), Val(1); simplify=false)
    @test adv_Γ == KC.effective_vertex(L, (q, bar(c)), Val(1), Val(1); simplify=false)
    @test sum(values(KC.vertex_terms(ret_Γ))) ==
        -sum(values(KC.retarded_component(Σ).diagrams))
    @test sum(values(KC.vertex_terms(adv_Γ))) ==
        -sum(values(KC.advanced_component(Σ).diagrams))
    @test isempty(kel_Γ) == isempty(KC.keldysh_component(Σ).diagrams)

    # Fermionic N = 2 consistency: effective_vertex(G_f) must match effective_vertex(L_f, ...)
    # with the exact Grassmann sign for leg_fields = [ψ, bar(ψ)].
    f1, f2 = hpv_f[One], hpv_f[Two]
    L_f = InteractionLagrangian((1 // 2) * (f1 * f2 * bar(f1) * bar(f2)), :u)
    G_f = DressedPropagator(L_f, Val(1), Val(3); simplify=false)
    Γ2_f_from_G = @inferred KC.effective_vertex(G_f)
    @test KC.vertex_component(Γ2_f_from_G, (One, One)) ==
        KC.effective_vertex(L_f, (f1, bar(f1)), Val(1), Val(1); simplify=false)
    @test KC.vertex_component(Γ2_f_from_G, (Two, Two)) ==
        KC.effective_vertex(L_f, (f2, bar(f2)), Val(1), Val(1); simplify=false)
end

@testset "Fermionic EffectiveVertex Grassmann antisymmetry" begin
    f1, f2 = hpv_f[One], hpv_f[Two]
    L_f = InteractionLagrangian((1 // 2) * (f1 * f2 * bar(f1) * bar(f2)), :u)
    # Tree-level 4-fermion vertex: swapping the first two fermionic legs negates the amplitude.
    Γ_12 = @inferred KC.effective_vertex(L_f, (f1, f2, bar(f1), bar(f2)), Val(1), Val(0))
    Γ_21 = @inferred KC.effective_vertex(L_f, (f2, f1, bar(f1), bar(f2)), Val(1), Val(0))
    @test length(Γ_12) == 1 && length(Γ_21) == 1
    @test only(values(KC.vertex_terms(Γ_12))) == -only(values(KC.vertex_terms(Γ_21)))

    # 1-loop (O = 2, N = 4, E = 2) fermionic 4-point vertex Grassmann antisymmetry.
    L_f2 = InteractionLagrangian((1 // 2) * (f1 * f2 * bar(f1) * bar(f2)), :u)
    Γ1l_12 = @inferred KC.effective_vertex(L_f2, (f1, f2, bar(f1), bar(f2)), Val(2), Val(2))
    Γ1l_21 = @inferred KC.effective_vertex(L_f2, (f2, f1, bar(f1), bar(f2)), Val(2), Val(2))
    @test !isempty(Γ1l_12)
    @test length(Γ1l_12) == length(Γ1l_21)
    @test sum(values(KC.vertex_terms(Γ1l_12))) == -sum(values(KC.vertex_terms(Γ1l_21)))
end

@testset "Self-conjugate real phi^4 EffectiveVertex: 1-loop Gamma^(4) and N = 2 Gamma^(2) = -Sigma" begin
    φ = KC.real_field(:hpv_real_φ)
    φc, φq = φ[Classical], φ[Quantum]
    # Microscopic real phi^4 Keldysh interaction: -(lambda/4!)(phi_+^4 - phi_-^4)
    # = -(lambda/12)(phi_c^3 phi_q + phi_c phi_q^3).
    L_real = InteractionLagrangian(-(1 // 12) * (φc^3 * φq + φc * φq^3), :λ)

    # Tree-level 4-point vertex for (φc, φc, φc, φq): 3! * (-1/12) = -1/2.
    Γ4_tree = @inferred KC.effective_vertex(L_real, (φc, φc, φc, φq), Val(1), Val(0))
    @test KC.order(Γ4_tree) == 1
    @test KC.external_legs(Γ4_tree) == 4
    @test length(Γ4_tree) == 1
    @test only(values(KC.vertex_terms(Γ4_tree))) == -1 // 2

    # 1-loop 4-point vertex for (φc, φc, φc, φq): s, t, u fish bubbles, each -im / 4.
    Γ4_1loop = @inferred KC.effective_vertex(L_real, (φc, φc, φc, φq), Val(2), Val(2))
    @test KC.order(Γ4_1loop) == 2
    @test KC.external_legs(Γ4_1loop) == 4
    @test KC.parameters(Γ4_1loop) == KC.parameter_monomial(:λ)^2
    @test length(Γ4_1loop) == 3
    @test collect(only(keys(topologies(Γ4_1loop)))) == [2]

    channel_sums = Dict{Symbol,KC.ComplexRationals}(:s => 0, :t => 0, :u => 0)
    for (diag, coeff) in Γ4_1loop
        pos = [KC.position(f) for f in KC.vertex_legs(diag)]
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
        channel_sums[ch] += coeff
    end
    @test channel_sums[:s] == -im // 4
    @test channel_sums[:t] == -im // 4
    @test channel_sums[:u] == -im // 4

    # 1-loop (φc, φc, φq, φq): s-channel vanishes by causality / G_qq = 0; t and u channels
    # each receive 3 parallel-line bubbles ([G^K, G^K] from (φc^3 φq)^2 and [G^R(1,2)^2],
    # [G^R(2,1)^2] from the (φc^3 φq)(φc φq^3) cross-term), all 6 carrying the exact 1/2
    # identical-line symmetry factor (-im) * (1/2) * (-1/2)^2 = -im / 8.
    Γ4_ccqq = @inferred KC.effective_vertex(L_real, (φc, φc, φq, φq), Val(2), Val(2))
    ccqq_terms = KC.vertex_terms(Γ4_ccqq)
    @test length(ccqq_terms) == 6
    @test count(d -> all(KC.is_keldysh, KC.contractions(d)), keys(ccqq_terms)) == 2
    @test count(d -> all(KC.is_retarded, KC.contractions(d)), keys(ccqq_terms)) == 4
    @test all(v == -im // 8 for v in values(ccqq_terms))

    # Full component enumeration (4-arg form) works on self-conjugate fields and matches
    # the explicit canonical sorted tuple (Quantum < Classical).
    Γ4_all = @inferred KC.effective_vertex(L_real, Val(2), Val(4), Val(2))
    @test !isempty(Γ4_all)
    @test KC.vertex_component(Γ4_all, (Quantum, Classical, Classical, Classical)) ==
        KC.effective_vertex(L_real, (φq, φc, φc, φc), Val(2), Val(2))

    # N = 2 parity Γ^(2) = -Σ on real φ^4 at 1-loop (O = 1, E = 1) and 2-loop (O = 2, E = 3).
    G1_real = DressedPropagator(L_real, Val(1), Val(3); simplify=false)
    Σ1_real = SelfEnergy(G1_real)
    Γ2_1_from_G = @inferred KC.effective_vertex(G1_real)
    ret1 = KC.vertex_component(Γ2_1_from_G, (Classical, Quantum))
    adv1 = KC.vertex_component(Γ2_1_from_G, (Quantum, Classical))
    kel1 = KC.vertex_component(Γ2_1_from_G, (Quantum, Quantum))
    @test ret1 == KC.effective_vertex(L_real, (φc, φq), Val(1), Val(1); simplify=false)
    @test adv1 == KC.effective_vertex(L_real, (φq, φc), Val(1), Val(1); simplify=false)
    @test kel1 == KC.effective_vertex(L_real, (φq, φq), Val(1), Val(1); simplify=false)
    @test only(values(KC.vertex_terms(ret1))) == -(1 // 4) * im
    @test only(values(KC.vertex_terms(adv1))) == -(1 // 4) * im
    @test only(values(KC.vertex_terms(kel1))) == -(1 // 2) * im
    @test sum(values(KC.vertex_terms(ret1))) ==
        -sum(values(KC.retarded_component(Σ1_real).diagrams))
    @test sum(values(KC.vertex_terms(adv1))) ==
        -sum(values(KC.advanced_component(Σ1_real).diagrams))
    @test sum(values(KC.vertex_terms(kel1))) ==
        -sum(values(KC.keldysh_component(Σ1_real).diagrams))

    G2_real = DressedPropagator(L_real, Val(2), Val(5); simplify=false)
    Σ2_real = SelfEnergy(G2_real)
    Γ2_2_from_G = @inferred KC.effective_vertex(G2_real)
    ret2 = KC.vertex_component(Γ2_2_from_G, (Classical, Quantum))
    adv2 = KC.vertex_component(Γ2_2_from_G, (Quantum, Classical))
    kel2 = KC.vertex_component(Γ2_2_from_G, (Quantum, Quantum))
    @test ret2 == KC.effective_vertex(L_real, (φc, φq), Val(2), Val(3); simplify=false)
    @test adv2 == KC.effective_vertex(L_real, (φq, φc), Val(2), Val(3); simplify=false)
    @test kel2 == KC.effective_vertex(L_real, (φq, φq), Val(2), Val(3); simplify=false)
    @test sum(values(KC.vertex_terms(ret2))) ==
        -sum(values(KC.retarded_component(Σ2_real).diagrams))
    @test sum(values(KC.vertex_terms(adv2))) ==
        -sum(values(KC.advanced_component(Σ2_real).diagrams))
    @test sum(values(KC.vertex_terms(kel2))) ==
        -sum(values(KC.keldysh_component(Σ2_real).diagrams))
end

@testset "2PI Bethe-Salpeter kernel: phi^4 figure-8 (contact kernel)" begin
    c, q = hpv_φ[Classical], hpv_φ[Quantum]
    L = InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
    Γ2 = TwoPIEffectiveAction(L, Val(1), Val(2))

    Λ_formal = @inferred KC.bethe_salpeter_kernel(Γ2, hpv_φ, hpv_φ)
    @test KC.BetheSalpeterKernel(Γ2; physical=false) == Λ_formal
    @test KC.BetheSalpeterKernel(Γ2).is_physical
    @test KC.order(Λ_formal) == 1
    @test KC.statistics(Λ_formal) === Boson
    @test KC.parameters(Λ_formal) == KC.parameter_monomial(:λ)
    @test KC.target_families(Λ_formal) == (hpv_φ, hpv_φ)
    @test !Λ_formal.is_physical
    # 4 formal local contact components: (cc,qq), (qq,cc), (qc,cq), (cq,qc), all with coeff -im.
    @test length(Λ_formal) == 4
    @test all(v == -im for v in values(KC.bethe_salpeter_terms(Λ_formal)))
    @test all(isempty(KC.contractions(d)) for d in keys(KC.bethe_salpeter_terms(Λ_formal)))

    # Consistency with differentiating the formal 2PI self-energy Σ_formal = twopi_self_energy(Γ2, φ).
    Σ_formal = KC.twopi_self_energy(Γ2, hpv_φ)
    Λ_from_formal_Σ = @inferred KC.bethe_salpeter_kernel(Σ_formal, hpv_φ)
    @test Λ_from_formal_Σ == Λ_formal

    # Physical projection removes the structural-zero (cc, qq) term and matches SelfEnergy cut.
    Λ_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_formal)
    @test Λ_phys == KC.bethe_salpeter_kernel(Γ2; physical=true)
    @test Λ_phys.is_physical
    @test length(Λ_phys) == 3

    Σ_phys = SelfEnergy(Γ2)
    Λ_from_phys_Σ = @inferred KC.bethe_salpeter_kernel(Σ_phys, hpv_φ)
    @test KC.bethe_salpeter_kernel(Σ_phys) == Λ_from_phys_Σ
    @test Λ_from_phys_Σ == Λ_phys
    @test isempty(
        KC.bethe_salpeter_component(Λ_phys, (Classical, Classical, Quantum, Quantum))
    )
    @test length(
        KC.bethe_salpeter_component(Λ_phys, (Quantum, Quantum, Classical, Classical))
    ) == 1
end

@testset "2PI Bethe-Salpeter kernel: phi^4 basketball (1-loop 2PI exchange kernel)" begin
    c, q = hpv_ψ[Classical], hpv_ψ[Quantum]
    L_psi4 = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    Γ2_bball = TwoPIEffectiveAction(L_psi4, Val(2), Val(4))
    @test !isempty(KC.twopi_terms(Γ2_bball))

    Λ_formal = @inferred KC.bethe_salpeter_kernel(Γ2_bball)
    @test KC.order(Λ_formal) == 2
    @test KC.parameters(Λ_formal) == KC.parameter_monomial(:g)^2
    @test !isempty(Λ_formal)

    # Every diagram has 2 remaining internal lines forming the 1-loop fish/bubble topology [2].
    topos = topologies(Λ_formal)
    @test length(topos) == 1
    @test collect(only(keys(topos))) == [2]

    # Both parallel (particle-particle) and antiparallel (particle-hole) exchange channels exist.
    n_parallel = 0
    n_antiparallel = 0
    for (diag, coeff) in Λ_formal
        @test !iszero(coeff)
        cs = KC.contractions(diag)
        @test length(cs) == 2
        p1, p2 = KC.positions(cs[1]), KC.positions(cs[2])
        if p1 == p2
            n_parallel += 1
        else
            @test p1[1] == p2[2] && p1[2] == p2[1]
            n_antiparallel += 1
        end
    end
    @test n_parallel > 0
    @test n_antiparallel > 0

    # Exact diagram-by-diagram consistency with differentiating formal twopi_self_energy.
    Σ_formal = KC.twopi_self_energy(Γ2_bball, hpv_ψ)
    Λ_from_formal_Σ = @inferred KC.bethe_salpeter_kernel(Σ_formal, hpv_ψ)
    @test Λ_from_formal_Σ == Λ_formal

    # Physical SelfEnergy cut matches physical_bethe_salpeter_kernel on every diagram it
    # produces, while strictly omitting diagrams whose parent self-energy had a causal zero
    # loop broken by the second cut.
    Λ_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_formal)
    Σ_phys = SelfEnergy(Γ2_bball)
    Λ_from_phys_Σ = @inferred KC.bethe_salpeter_kernel(Σ_phys, hpv_ψ)
    @test !isempty(Λ_from_phys_Σ)
    @test length(Λ_from_phys_Σ) < length(Λ_phys)
    phys_terms = KC.bethe_salpeter_terms(Λ_phys)
    from_Σ_terms = KC.bethe_salpeter_terms(Λ_from_phys_Σ)
    for (diag, coeff) in from_Σ_terms
        @test haskey(phys_terms, diag)
        @test phys_terms[diag] == coeff
    end
    omitted = setdiff(collect(keys(phys_terms)), collect(keys(from_Σ_terms)))
    @test !isempty(omitted)
    t2_bball = KC.target_families(Λ_phys)[2]
    @test all(d -> _restored_parent_has_zero_loop(d, t2_bball), omitted)
end

@testset "2PI Bethe-Salpeter kernel: Real phi^4 (self-conjugate) & anomalous HFB" begin
    φ = KC.real_field(:hpv_bs_real_φ)
    φc, φq = φ[Classical], φ[Quantum]
    L_real = InteractionLagrangian(-(1 // 12) * (φc^3 * φq + φc * φq^3), :λ)

    # 1. Real phi^4 figure-8 contact kernel (O = 1, E = 2):
    # Cutting both self-conjugate lines in both orientations yields 8 formal contact terms,
    # all equal to +(1/2)*im = -i * Γ^(4)_tree.
    Γ2_fig8 = TwoPIEffectiveAction(L_real, Val(1), Val(2))
    Λ_fig8 = @inferred KC.bethe_salpeter_kernel(Γ2_fig8)
    @test length(Λ_fig8) == 8
    @test all(v == (1 // 2) * im for v in values(KC.bethe_salpeter_terms(Λ_fig8)))
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_fig8, φ), φ) == Λ_fig8

    Λ_fig8_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_fig8)
    @test length(Λ_fig8_phys) == 4
    @test Λ_fig8_phys == KC.bethe_salpeter_kernel(SelfEnergy(Γ2_fig8), φ)

    # 2. Real phi^4 basketball 1-loop exchange kernel (O = 2, E = 4):
    Γ2_bball = TwoPIEffectiveAction(L_real, Val(2), Val(4))
    Λ_bball = @inferred KC.bethe_salpeter_kernel(Γ2_bball)
    @test !isempty(Λ_bball)
    @test collect(only(keys(topologies(Λ_bball)))) == [2]
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_bball, φ), φ) == Λ_bball

    Λ_bball_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_bball)
    Λ_bball_from_Σ = @inferred KC.bethe_salpeter_kernel(SelfEnergy(Γ2_bball), φ)
    @test !isempty(Λ_bball_from_Σ)
    @test length(Λ_bball_from_Σ) < length(Λ_bball_phys)
    bball_phys_terms = KC.bethe_salpeter_terms(Λ_bball_phys)
    bball_from_Σ_terms = KC.bethe_salpeter_terms(Λ_bball_from_Σ)
    for (diag, coeff) in bball_from_Σ_terms
        @test haskey(bball_phys_terms, diag)
        @test bball_phys_terms[diag] == coeff
    end
    bball_omitted = setdiff(
        collect(keys(bball_phys_terms)), collect(keys(bball_from_Σ_terms))
    )
    @test !isempty(bball_omitted)
    @test all(d -> _restored_parent_has_zero_loop(d, φ), bball_omitted)

    # 3. Anomalous bosonic |psi|^4 HFB (anomalous=true): cutting anomalous F, F̄ lines includes
    # both endpoint orientations, strictly enlarging the formal kernel beyond the normal-only one.
    c, q = hpv_ψ[Classical], hpv_ψ[Quantum]
    L_hfb = InteractionLagrangian(
        -(1 // 2) * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2)), :g
    )
    Γ2_norm = TwoPIEffectiveAction(L_hfb, Val(1), Val(2))
    Γ2_anom = TwoPIEffectiveAction(L_hfb, Val(1), Val(2); anomalous=true)
    Λ_norm = @inferred KC.bethe_salpeter_kernel(Γ2_norm)
    Λ_anom = @inferred KC.bethe_salpeter_kernel(Γ2_anom)
    @test length(Λ_anom) >= length(Λ_norm)
    # Normal + anomalous + anomalous_bar Nambu cuts sum to the full anomalous kernel.
    Σ_nambu = KC.nambu_twopi_self_energy(Γ2_anom, hpv_ψ)
    Λ_sum_terms = Dict{KC.BetheSalpeterDiagram{Boson,0,0},KC.ComplexRationals}()
    for Σ_blk in (Σ_nambu.normal, Σ_nambu.anomalous, Σ_nambu.anomalous_bar)
        for (d, v) in KC.bethe_salpeter_kernel(Σ_blk, hpv_ψ)
            Λ_sum_terms[d] = get(Λ_sum_terms, d, zero(KC.ComplexRationals)) + v
        end
    end
    @test Λ_sum_terms == KC.bethe_salpeter_terms(Λ_anom)
end

@testset "2PI Bethe-Salpeter kernel: Pure Fermion (Dirac & Majorana)" begin
    # 1. Pure Dirac fermion contact kernel (O = 1, E = 2) with fermionic derivative factor -im.
    f1, f2 = hpv_f[One], hpv_f[Two]
    L_f = InteractionLagrangian(f1 * f2 * bar(f1) * bar(f2), :u)
    Γ2_f = TwoPIEffectiveAction(L_f, Val(1), Val(2))
    Λ_f = @inferred KC.bethe_salpeter_kernel(Γ2_f, hpv_f, hpv_f)
    @test KC.statistics(Λ_f) === Fermion
    @test KC.order(Λ_f) == 1
    @test length(Λ_f) == 4
    Σ_f_nambu = KC.nambu_twopi_self_energy(Γ2_f, hpv_f)
    @test KC.bethe_salpeter_kernel(Σ_f_nambu.normal, hpv_f) == Λ_f

    # Physical projection matches cutting the 1PI DressedPropagator self-energy exactly.
    Λ_f_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_f)
    Σ_f_phys = SelfEnergy(DressedPropagator(L_f, Val(1), Val(3); simplify=false))
    @test length(Λ_f_phys) == 3
    @test Λ_f_phys == KC.bethe_salpeter_kernel(Σ_f_phys, hpv_f)

    # 2. Pure Majorana fermion (self-conjugate Fermion) with antisymmetric swap sign -1.
    χa = KC.real_field(:hpv_maj_a, Fermion)
    χb = KC.real_field(:hpv_maj_b, Fermion)
    a1, a2 = χa[One], χa[Two]
    b1, b2 = χb[One], χb[Two]
    L_maj = InteractionLagrangian(a1 * a2 * b1 * b2, :u)
    Γ2_maj = TwoPIEffectiveAction(L_maj, Val(1), Val(2))
    Λ_maj = @inferred KC.bethe_salpeter_kernel(Γ2_maj, χa, χb)
    @test KC.statistics(Λ_maj) === Fermion
    @test length(Λ_maj) == 4
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_maj, χa), χb) == Λ_maj
    Λ_maj_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_maj)
    Σ_maj_phys = SelfEnergy(
        DressedPropagator(L_maj, Val(1), Val(3); target=χa, simplify=false)
    )
    @test Λ_maj_phys == KC.bethe_salpeter_kernel(Σ_maj_phys, χb)
end

@testset "Self-energy anchor inference inspects actual vertex degrees" begin
    φ = KC.real_field(:hpv_anchor_φ)
    φc, φq = φ[Classical], φ[Quantum]
    # 2-loop double-tadpole on real phi^4: Bulk(1) has degree 2, Bulk(2) has degree 4 ->
    # both amputated legs sit on Bulk(1) (NOT (Bulk(1), Bulk(2))).
    double_tad = KC.Contraction{Boson}[
        KC.Contraction(φc(KC.Bulk(1)), φc(KC.Bulk(2))),
        KC.Contraction(φc(KC.Bulk(1)), φq(KC.Bulk(2))),
        KC.Contraction(φc(KC.Bulk(2)), φc(KC.Bulk(2))),
    ]
    @test KC._infer_self_energy_anchors(double_tad, φ, Val(2)) == (KC.Bulk(1), KC.Bulk(1))

    # Non-uniform / impossible vertex degrees at O = 2 must throw rather than guessing (1, 2).
    bad_o2 = KC.Contraction{Boson}[
        KC.Contraction(φc(KC.Bulk(1)), φc(KC.Bulk(2))),
        KC.Contraction(φc(KC.Bulk(2)), φc(KC.Bulk(2))),
        KC.Contraction(φc(KC.Bulk(2)), φq(KC.Bulk(2))),
    ]
    @test_throws ArgumentError KC._infer_self_energy_anchors(bad_o2, φ, Val(2))
end

@testset "2PI Bethe-Salpeter kernel: Mixed Bose-Fermi Yukawa (one-boson & one-fermion exchange)" begin
    ψ1, ψ2 = hpv_f[One], hpv_f[Two]
    χc, χq = hpv_χ[Classical], hpv_χ[Quantum]
    L_yukawa = ChargedInteractionLagrangian(
        -im * (
            (1 // 2) * (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (χq + bar(χq)) +
            (1 // 2) * (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (χc + bar(χc))
        ),
        hpv_f => 1,
        hpv_χ => 0;
        parameter=:g,
    )
    Γ2_yuk = TwoPIEffectiveAction(L_yukawa, Val(2), Val(3))
    @test !isempty(KC.twopi_terms(Γ2_yuk))

    # 1. Cutting two fermion lines -> one-boson-exchange (OBE) kernel (1 internal boson line).
    Λ_ff = @inferred KC.bethe_salpeter_kernel(Γ2_yuk, hpv_f, hpv_f)
    @test KC.statistics(Λ_ff) === Mixed
    @test KC.order(Λ_ff) == 2
    @test !isempty(Λ_ff)
    @test collect(only(keys(topologies(Λ_ff)))) == [1]
    for (diag, coeff) in Λ_ff
        @test !iszero(coeff)
        c_int = only(KC.contractions(diag))
        @test KC.is_bosonic(c_int.out)
    end
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_yuk, hpv_f), hpv_f) == Λ_ff

    # For 1-loop Yukawa OBE, the Larkin-Ovchinnikov vertex structure produces no antiparallel
    # causal zero loops in physical Σ_ψ components, so cutting SelfEnergy(Γ2_yuk, hpv_f)
    # reproduces physical_bethe_salpeter_kernel(Λ_ff) identically.
    Λ_ff_phys = @inferred KC.physical_bethe_salpeter_kernel(Λ_ff)
    Λ_ff_from_Σ = @inferred KC.bethe_salpeter_kernel(SelfEnergy(Γ2_yuk, hpv_f), hpv_f)
    @test !isempty(Λ_ff_from_Σ)
    @test Λ_ff_from_Σ == Λ_ff_phys

    # 2. Cutting one fermion + one boson line -> one-fermion-exchange kernel (1 internal fermion line).
    Λ_fχ = @inferred KC.bethe_salpeter_kernel(Γ2_yuk, hpv_f, hpv_χ)
    Λ_χf = @inferred KC.bethe_salpeter_kernel(Γ2_yuk, hpv_χ, hpv_f)
    @test !isempty(Λ_fχ)
    @test length(Λ_fχ) == length(Λ_χf)
    for (diag, coeff) in Λ_fχ
        @test !iszero(coeff)
        c_int = only(KC.contractions(diag))
        @test KC.is_fermionic(c_int.out)
    end
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_yuk, hpv_f), hpv_χ) == Λ_fχ
    @test KC.bethe_salpeter_kernel(KC.twopi_self_energy(Γ2_yuk, hpv_χ), hpv_f) == Λ_χf
    # Cross-derivative diagram-by-diagram transposed symmetry:
    # swapping (out1, in1) <-> (out2, in2) and (row1, col1) <-> (row2, col2) in Λ_fχ
    # maps every diagram to the exact negated diagram in Λ_χf (η_ψ = -i vs η_χ = +i).
    χf_terms = KC.bethe_salpeter_terms(Λ_χf)
    for (diag, coeff) in Λ_fχ
        att = diag.attachments
        swapped_ext = KC.Position[att[3], att[4], att[1], att[2]]
        swapped_keldysh = (
            diag.keldysh[3], diag.keldysh[4], diag.keldysh[1], diag.keldysh[2]
        )
        transposed = KC._canonical_bs_diagram(
            collect(KC.contractions(diag)),
            swapped_ext,
            swapped_keldysh,
            Val(2),
            Val(1),
            Val(1),
        )
        @test haskey(χf_terms, transposed)
        @test χf_terms[transposed] == -coeff
    end

    # 3. Cutting two boson lines -> empty (only 1 boson line in 2-loop Yukawa).
    Λ_χχ = @inferred KC.bethe_salpeter_kernel(Γ2_yuk, hpv_χ, hpv_χ)
    @test isempty(Λ_χχ)

    # Multi-family Γ2 without explicit targets throws ArgumentError.
    @test_throws ArgumentError KC.bethe_salpeter_kernel(Γ2_yuk)
end

@testset "2PI Bethe-Salpeter kernel: ChargedInteractionLagrangian Hubbard-Stratonovich" begin
    ψc, ψq = hpv_ψ[Classical], hpv_ψ[Quantum]
    χc, χq = hpv_χ[Classical], hpv_χ[Quantum]
    fwd = (1 // 2) * (ψc^2 + ψq^2) * bar(χq) + ψc * ψq * bar(χc)
    L_hs = ChargedInteractionLagrangian(
        -im * (fwd + bar(fwd)), hpv_ψ => 1, hpv_χ => 2; parameter=:h
    )
    Γ2_hs = TwoPIEffectiveAction(L_hs, Val(2), Val(3))
    @test !isempty(KC.twopi_terms(Γ2_hs))

    # Exact consistency between second derivative of Γ2 and first derivative of
    # TwoPISelfEnergyFunctional (using stored canonical out_position / in_position).
    Λ_ψψ = @inferred KC.bethe_salpeter_kernel(Γ2_hs, hpv_ψ, hpv_ψ)
    Σ_ψ_formal = KC.twopi_self_energy(Γ2_hs, hpv_ψ)
    @test !isempty(Λ_ψψ)
    @test KC.bethe_salpeter_kernel(Σ_ψ_formal, hpv_ψ) == Λ_ψψ

    Λ_ψχ = @inferred KC.bethe_salpeter_kernel(Γ2_hs, hpv_ψ, hpv_χ)
    @test !isempty(Λ_ψχ)
    @test KC.bethe_salpeter_kernel(Σ_ψ_formal, hpv_χ) == Λ_ψχ
end

@testset "show methods and argument validation" begin
    c, q = hpv_φ[Classical], hpv_φ[Quantum]
    L = InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
    Γ4 = KC.effective_vertex(L, Val(1), Val(4), Val(0))
    @test occursin("EffectiveVertex", sprint(show, Γ4))
    @test occursin("EffectiveVertex", sprint(show, MIME("text/plain"), Γ4))

    Γ2 = TwoPIEffectiveAction(L, Val(1), Val(2))
    Λ = KC.bethe_salpeter_kernel(Γ2)
    @test occursin("BetheSalpeterKernel", sprint(show, Λ))
    @test occursin("BetheSalpeterKernel", sprint(show, MIME("text/plain"), Λ))

    @test_throws ArgumentError KC.effective_vertex(L, Val(0), Val(4), Val(0))
    @test_throws ArgumentError KC.effective_vertex(L, Val(1), Val(1), Val(0))
    @test_throws ArgumentError KC.bethe_salpeter_kernel(Γ2, hpv_φ, hpv_ψ)
end
