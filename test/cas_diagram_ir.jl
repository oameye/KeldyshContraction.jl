using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    LorentzSpace,
    SpinorSpace,
    up,
    down,
    Metric,
    MomVec,
    QuenchedDisorder,
    bubble,
    dyson_expand,
    expand_skeleton,
    ward_reduce,
    component,
    G0,
    at_branch,
    terms,
    topologies,
    edges,
    vertex_order,
    loop_order,
    is_tadpole,
    is_hartree,
    is_fock
using Test

# External user-defined Dirac gamma tensor for QED 1-loop Ward identity stress test
struct _QEDDiracGamma <: KC.AbstractTensor
    mu::KC.SymIndex
    a::KC.SymIndex
    b::KC.SymIndex
end

function KC.to_tensor_atom(g::_QEDDiracGamma)
    return KC.TensorAtom(:dirac_gamma, :γ, KC.SymIndex[g.mu, g.a, g.b])
end

# External 2-fold OTOC contour (4 real-time branches) for 2-loop OTOC stress test
struct _OTOC2Contour <: KC.AbstractContour end
function KC.branches(::_OTOC2Contour)
    return (
        KC.BranchId(KC.BranchKind.Contour, 1, 1),
        KC.BranchId(KC.BranchKind.Contour, 1, -1),
        KC.BranchId(KC.BranchKind.Contour, 2, 1),
        KC.BranchId(KC.BranchKind.Contour, 2, -1),
    )
end
KC.branch_sign(::_OTOC2Contour, b::KC.BranchId) = Int(b.slot)
function KC.contour_order(::_OTOC2Contour, a::KC.BranchId, b::KC.BranchId)
    a.fold == b.fold || return a.fold < b.fold ? -1 : 1
    a.slot == b.slot && return 0
    return a.slot > b.slot ? -1 : 1
end
KC.is_imaginary(::_OTOC2Contour, ::KC.BranchId) = false
KC.default_basis(::_OTOC2Contour) = ContourPM()
KC.block_components(::_OTOC2Contour) = (:G_1p1p, :G_1p2p, :G_2p1p, :G_2m1m)

@testset "Phase 2: Unified Diagram IR, General N-Point Engine, Closed δ & Resummation" begin
    @testset "QED 1-Loop Photon Polarization Π^{μν}(q) & Exact Ward Identity q_μ Π^{μν} == 0" begin
        @dims d
        @indices μ ν::LorentzSpace(d)
        @indices α β γ δ_s::SpinorSpace(4)
        @params e_q
        @qfields ψ::Fermion

        # Composite electromagnetic currents j^μ = e bar(ψ_α) γ^μ_{αβ} ψ_β on Forward branch
        ψ_p = at_branch(ψ, Forward)
        j_mu = e_q * bar(ψ_p[α]) * _QEDDiracGamma(up(μ), α, β) * ψ_p[β]
        j_nu = e_q * bar(ψ_p[γ]) * _QEDDiracGamma(up(ν), γ, δ_s) * ψ_p[δ_s]

        # MatrixPropagatorRule keeps Dirac spinor propagators S_0 as non-diagonal EdgeTensors!
        Π = bubble(j_mu, j_nu; propagators=KC.MatrixPropagatorRule(ψ), basis=ContourPM())
        @test Π isa KC.DiagramExpr{KC.MomentumRep,KC.SelfEnergyRole}
        @test length(Π) == 1
        d1 = Π[1]
        @test loop_order(first(terms(d1))) == 1
        @test length(edges(d1)) == 2
        @test all(e -> !e.spec.is_index_diagonal, edges(d1))

        # Exact Ward-Takahashi identity: q_μ Π^{μν}(q) == 0 via algebraic ward_reduce!
        q_mom = KC.basis_momentum(KC.MomentumBasis(1), 1)
        q_dot_Π = q_mom[down(μ)] * Π
        @test !iszero(q_dot_Π)
        ward = KC.ward_reduce(q_dot_Π, :q)
        @test iszero(ward)

        # Explicit shift on loop variable l1 -> l1 - q
        @params q l1
        Π_shifted = shift(Π, l1 => l1 - q)
        @test length(Π_shifted) == 1
        @test Π_shifted != Π
        @test shift(Π_shifted, l1 => l1 + q) == Π
    end

    @testset "Spin-Singlet BCS 2PI, BEC Nambu & Commuting Raw Functional Calculus δ" begin
        @params g_bcs g_bec
        @qfields ψ_up::Fermion ψ_dn::Fermion
        @qfields b::Boson

        # 1. Spin-singlet BCS attractive interaction with anomalous_pairs=[(ψ_up, ψ_dn)]
        S_bcs = keldysh_action(-g_bcs * bar(ψ_up) * bar(ψ_dn) * ψ_dn * ψ_up)
        rule_bcs = PropagatorRule(; anomalous_pairs=[(ψ_up, ψ_dn)])
        Γ2_bcs = twopi_action(S_bcs, 1, rule_bcs; physical=false)
        @test Γ2_bcs isa KC.DiagramExpr{KC.MomentumRep,KC.EffectiveActionRole}
        @test !isempty(Γ2_bcs)

        # Extract normal Σ_{↑↑} and anomalous pairing gap Δ_{↑↓} from 2PI Γ₂
        nambu_bcs = self_energy(Γ2_bcs, (ψ_up, ψ_dn); physical=true)
        @test !isempty(nambu_bcs.normal)
        @test !isempty(nambu_bcs.anomalous)
        @test !isempty(nambu_bcs.anomalous_bar)

        # 2. BEC 2PI at order 1 & 2 with commuting raw mixed functional derivatives:
        #    δ(δ(Γ₂, G(b)), F(b)) == δ(δ(Γ₂, F(b)), G(b))
        S_bec = keldysh_action(-(g_bec // 2) * bar(b)^2 * b^2)
        rule_bec = PropagatorRule(; anomalous=true)
        Γ2_bec = twopi_action(S_bec, 1:1, rule_bec; physical=false)
        @test !isempty(Γ2_bec)

        # Raw δ defaults to physical=false so formal G^{qq} diagrams survive to 2nd derivative!
        dG = δ(Γ2_bec, G(b))
        dF = δ(Γ2_bec, F(b))
        @test !dG.is_physical
        @test !dF.is_physical
        dGF = δ(dG, F(b))
        dFG = δ(dF, G(b))
        @test dGF isa KC.DiagramExpr{KC.MomentumRep,KC.BetheSalpeterRole}
        @test dGF == dFG
        @test hash(dGF) == hash(dFG)
        @test !isempty(physical_project(dG))
        @test bethe_salpeter(Γ2_bec, G(b), F(b); physical=true) == physical_project(dGF)
    end

    @testset "Multi-Coupling Sectors, Diagram Indexing & Predicates" begin
        @params g γ
        @qfields b::Boson

        S_both = keldysh_action(-(g // 2) * bar(b)^2 * b^2) + lindblad_action(b^2, γ)
        Σ_multi = self_energy(S_both, 1:2)
        @test Σ_multi isa KC.DiagramExpr{KC.MomentumRep,KC.SelfEnergyRole}

        # Indexing by component (:R, :A, :K), by coupling sector (g, γ, g^2, g*γ, γ^2), and by integer
        Σ_R = Σ_multi[:R]
        @test !isempty(Σ_R)
        @test Σ_R == component(Σ_multi, :retarded)
        @test !isempty(Σ_R[g])
        @test !isempty(Σ_R[γ])
        @test !isempty(Σ_R[g ^ 2])
        @test !isempty(Σ_R[g * γ])
        @test !isempty(Σ_R[γ ^ 2])
        @test length(Σ_R[1]) == 1
        @test !isempty(topologies(Σ_R))

        # Pure order-1 g^1 γ^0 terms are 1-loop tadpoles / Hartree diagrams
        for p in terms(sector(Σ_R, g; vars=(g, γ)))
            @test vertex_order(p) == 1
            @test loop_order(p) == 1
            @test is_tadpole(p)
            @test is_hartree(p)
        end
    end

    @testset "Kubo 2-Pt Density Correlator, 3-Pt Vertex & Dyson Chain-Rule δ(Σ, A; mode=:total)" begin
        @params g_k
        @qfields b::Boson
        @cfields A_ext

        # Density-density Kubo correlator at order 0 (1-loop bubble) and order 1 (2-loop)
        ρ_c = bar(b[Classical]) * b[Quantum] + bar(b[Quantum]) * b[Classical]
        ρ_q = bar(b[Classical]) * b[Classical] + bar(b[Quantum]) * b[Quantum]
        S_int = keldysh_action(-(g_k // 2) * bar(b)^2 * b^2)
        χ0 = correlator(S_int, (ρ_c, ρ_q), 0)
        @test !isempty(χ0)
        @test all(p -> loop_order(p) == 1, terms(χ0))

        # 3-point amputated vertex with background condensate A_ext
        S_3pt = keldysh_action(-g_k * (A_ext * bar(b)^2 * b + conj(A_ext) * bar(b) * b^2))
        V3 = effective_vertex(
            S_3pt,
            (bar(b[Quantum]), b[Classical], b[Classical]),
            1;
            check_charge=false,
        )
        @test V3 isa KC.DiagramExpr{KC.MomentumRep,KC.VertexRole}
        @test !isempty(V3)

        # Dyson chain rule δ(Σ, A; mode=:total) vs explicit δ(Σ, A; mode=:partial)
        S_bg = keldysh_action(-g_k * A_ext * bar(b) * b - (g_k // 2) * bar(b)^2 * b^2)
        Σ_bg = self_energy(S_bg, 1; check_charge=false)
        d_partial = δ(Σ_bg, A_ext; mode=:partial)
        d_total = δ(Σ_bg, A_ext; mode=:total)
        @test d_partial isa KC.DiagramExpr{KC.MomentumRep,KC.VertexRole}
        @test d_total isa KC.DiagramExpr{KC.MomentumRep,KC.VertexRole}
        # Total derivative contains both explicit ∂Σ/∂A and implicit chain-rule G Λ_A G insertions
        @test length(d_total) > length(d_partial)
    end

    @testset "Quenched Disorder Static Zero-Frequency Routing" begin
        @params u_imp
        @qfields ψ::Fermion
        @qfields V_imp::QuenchedDisorder

        # Impurity scattering V_imp * bar(ψ) * ψ on Keldysh contour
        S_imp = keldysh_action(-u_imp * V_imp * bar(ψ) * ψ)
        Σ_imp = self_energy(S_imp, 2; target=ψ)
        @test !isempty(Σ_imp[:R])
        # Every QuenchedDisorder edge must carry strictly zero frequency (ω_q == 0),
        # and Fock/Born rainbow diagrams transfer non-zero spatial momentum!
        found_disorder_edge = false
        found_spatial_transfer = false
        for (k, _) in terms(Σ_imp[:R])
            for (ei, e) in enumerate(k.graph.edges)
                if e.spec.role === KC.LineRole.Disorder
                    found_disorder_edge = true
                    @test e.spec.is_static
                    flow = k.momentum.edge_flows[ei]
                    @test flow.is_static
                    @test iszero(flow.freq)
                    !iszero(flow.spatial) && (found_spatial_transfer = true)
                end
            end
        end
        @test found_disorder_edge
        @test found_spatial_transfer
    end

    @testset "Two-Site Bilocal KernelEdge, ResummedPropagator & Static-to-Dynamic Guard" begin
        @coords x y
        @kernels V_stat V_ret(retarded=true)
        @qfields ψ::Fermion

        # 1. Static bilocal Coulomb-like interaction -> Hartree & Fock 1-loop self-energies
        S_stat = keldysh_action(-V_stat(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_hf = self_energy(S_stat, 1; target=ψ)
        @test !isempty(Σ_hf[:R])
        @test any(is_hartree, terms(Σ_hf[:R]))
        @test any(is_fock, terms(Σ_hf[:R]))

        # 2. Dynamic retarded influence_action -> preserves V^R and V^K kernel edges
        S_dyn = influence_action(V_ret(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_gw_bare = self_energy(S_dyn, 1; target=ψ)
        @test !isempty(Σ_gw_bare[:R])
        @test !isempty(Σ_gw_bare[:K])

        # 3. RPA / T-matrix / Dyson ResummedPropagator + dyson_expand
        Π_ph = bubble(ψ, ψ; channel=:ph)
        W = dyson_resum(V_ret, Π_ph; name=:W, channel=:ph)
        @test W isa KC.ResummedPropagator
        W_exp = dyson_expand(W; max_order=2)
        @test W_exp isa KC.DiagramExpr{KC.MomentumRep,KC.PropagatorRole}
        @test length(W_exp) >= 2

        T_pp = dyson_resum(V_ret, bubble(ψ, ψ; channel=:pp); name=:T, channel=:pp)
        @test T_pp.channel === :pp

        D_reg = dyson_resum(G0(ψ), Π_ph; name=:D_reg, subtract_bare=true)
        D_exp = dyson_expand(D_reg; max_order=1)
        @test all(p -> vertex_order(p) >= 1, terms(D_exp))

        # 4. Static-to-dynamic safety guard: substituting static V_stat => W MUST throw!
        @test_throws ArgumentError substitute(Σ_hf, V_stat => W)
        # Dynamic V_ret => W succeeds cleanly and upgrades LineRole.Kernel -> LineRole.Resummed!
        Σ_gw = substitute(Σ_gw_bare, V_ret => W)
        @test !isempty(Σ_gw.resummed)
        @test any(
            p -> any(e -> e.spec.role === KC.LineRole.Resummed, edges(p)), terms(Σ_gw[:R])
        )
    end

    @testset "External OTOCContour{2} 4-Point Correlator" begin
        @params λ_o
        @qfields φ::RealBoson
        C_otoc = _OTOC2Contour()
        b1p, b1m, b2p, b2m = KC.branches(C_otoc)

        # Build 4-branch OTOC interaction action S_otoc = λ ∑_b s_b φ_b^4
        S_otoc = sum(
            KC.branch_sign(C_otoc, b) * λ_o * at_branch(φ, b)^4 for b in KC.branches(C_otoc)
        )
        # 4-point OTOC ⟨φ_{1+} φ_{2+} φ_{1-} φ_{2-}⟩ at 1st and 2nd order
        ops_otoc = (
            at_branch(φ, b1p), at_branch(φ, b2p), at_branch(φ, b1m), at_branch(φ, b2m)
        )
        G4_1 = correlator(S_otoc, ops_otoc, 1; contour=C_otoc, basis=ContourPM())
        @test G4_1 isa KC.DiagramExpr{KC.MomentumRep,KC.CorrelatorRole}
        @test !isempty(G4_1)
        @test all(p -> length(p.first.graph.legs) == 4, terms(G4_1))
    end

    @testset "Self-Contained expand_skeleton == self_energy & Contravariant change_basis" begin
        @params g_s
        @qfields ϕ::RealBoson

        S_sym = keldysh_action(-(g_s // 4) * ϕ^4)
        # 1. Skeleton expansion of order-1..3 skeleton self-energy reproduces bare order 1..3 self-energy!
        Σ_skel = self_energy(S_sym, 1:3; skeleton=true)
        Σ_bare = self_energy(S_sym, 1:3; skeleton=false)
        Σ_exp = expand_skeleton(Σ_skel; max_order=3)
        @test Σ_exp[:R] == Σ_bare[:R]
        @test Σ_exp[:A] == Σ_bare[:A]
        @test Σ_exp[:K] == Σ_bare[:K]

        # 2. Role-aware contravariant change_basis commutes with self_energy!
        S_asym = change_basis(S_sym, AsymmetricRAK())
        Σ_sym_1 = self_energy(S_sym, 1)
        Σ_asym_direct = self_energy(S_asym, 1)
        Σ_asym_rot = change_basis(Σ_sym_1, AsymmetricRAK())
        @test Σ_asym_rot[:R] == Σ_asym_direct[:R]
        @test Σ_asym_rot[:A] == Σ_asym_direct[:A]
        @test Σ_asym_rot[:K] == Σ_asym_direct[:K]
        # Roundtrip back to SymmetricRAK recovers exact original self-energy!
        @test change_basis(Σ_asym_rot, SymmetricRAK()) == Σ_sym_1
    end
end
