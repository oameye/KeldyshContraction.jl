using KeldyshContraction
using KeldyshContraction:
    influence_action, physical_project, correlator, bubble, change_basis, dyson_expand
import KeldyshContraction as KC
using KeldyshContraction:
    MomVec,
    G,
    G0,
    F,
    One,
    Two,
    topologies,
    ContourPM,
    QuenchedDisorder,
    LorentzSpace,
    SpinorSpace,
    up,
    down,
    edges,
    loop_order,
    vertex_order,
    is_tadpole,
    is_hartree,
    is_fock,
    sector,
    expand_skeleton,
    ward_reduce,
    check_causality,
    ChannelKind,
    VariationMode,
    δ,
    Forward,
    SymmetricRAK,
    AsymmetricRAK,
    at_branch,
    shift,
    PropagatorRule,
    component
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
        Π = bubble(j_mu, j_nu; rule=KC.MatrixPropagatorRule(ψ), basis=ContourPM())
        @test Π isa KC.DiagramExpr{KC.MomentumRep,KC.SelfEnergyRole}
        @test length(Π) == 1
        d1 = Π[1]
        @test loop_order(first(collect(d1))) == 1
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
        Γ2_bcs = twopi_action(S_bcs, 1; rule=rule_bcs, physical=false)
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
        Γ2_bec = twopi_action(S_bec, 1:1; rule=rule_bec, physical=false)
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

        S_both = keldysh_action(-(g // 2) * bar(b)^2 * b^2) + lindblad_action(b^2 => γ)
        Σ_multi = self_energy(S_both, 1:2)
        @test Σ_multi isa KC.DiagramExpr{KC.MomentumRep,KC.SelfEnergyRole}

        # Indexing by component (Retarded, Advanced, Keldysh), by coupling sector (g, γ, g^2, g*γ, γ^2), and by integer
        Σ_R = Σ_multi[Retarded]
        @test !isempty(Σ_R)
        @test Σ_R == component(Σ_multi, Retarded)
        @test !isempty(Σ_R[g])
        @test !isempty(Σ_R[γ])
        @test !isempty(Σ_R[g ^ 2])
        @test !isempty(Σ_R[g * γ])
        @test !isempty(Σ_R[γ ^ 2])
        @test length(Σ_R[1]) == 1
        @test !isempty(topologies(Σ_R))

        # Pure order-1 g^1 γ^0 terms are 1-loop tadpoles / Hartree diagrams
        for p in collect(sector(Σ_R, g; vars=(g, γ)))
            @test vertex_order(p) == 1
            @test loop_order(p) == 1
            @test is_tadpole(p)
            @test is_hartree(p)
        end
    end

    @testset "Kubo 2-Pt Density Correlator, 3-Pt Vertex & Dyson Chain-Rule δ(Σ, A; mode=VariationMode.Total)" begin
        @params g_k
        @qfields b::Boson
        @cfields A_ext

        # Density-density Kubo correlator at order 0 (1-loop bubble) and order 1 (2-loop)
        ρ_c = bar(b[Classical]) * b[Quantum] + bar(b[Quantum]) * b[Classical]
        ρ_q = bar(b[Classical]) * b[Classical] + bar(b[Quantum]) * b[Quantum]
        S_int = keldysh_action(-(g_k // 2) * bar(b)^2 * b^2)
        χ0 = correlator(S_int, (ρ_c, ρ_q), 0)
        @test !isempty(χ0)
        @test all(p -> loop_order(p) == 1, collect(χ0))

        # 3-point amputated vertex with background condensate A_ext
        S_3pt = keldysh_action(-g_k * (A_ext * bar(b)^2 * b + conj(A_ext) * bar(b) * b^2))
        V3 = effective_vertex(S_3pt, (bar(b[Quantum]), b[Classical], b[Classical]), 1)
        @test V3 isa KC.DiagramExpr{KC.MomentumRep,KC.VertexRole}
        @test !isempty(V3)

        # Dyson chain rule δ(Σ, A; mode=VariationMode.Total) vs explicit δ(Σ, A; mode=VariationMode.Partial)
        S_bg = keldysh_action(-g_k * A_ext * bar(b) * b - (g_k // 2) * bar(b)^2 * b^2)
        Σ_bg = self_energy(S_bg, 1)
        d_partial = δ(Σ_bg, A_ext; mode=VariationMode.Partial)
        d_total = δ(Σ_bg, A_ext; mode=VariationMode.Total)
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
        @test !isempty(Σ_imp[Retarded])
        # Every QuenchedDisorder edge must carry strictly zero frequency (ω_q == 0),
        # and Fock/Born rainbow diagrams transfer non-zero spatial momentum!
        found_disorder_edge = false
        found_spatial_transfer = false
        for (k, _) in collect(Σ_imp[Retarded])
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

    @testset "Two-Site Bilocal KernelEdge, ResummedLine & Static-to-Dynamic Guard" begin
        @coords x y
        @kernels V_stat V_ret(retarded=true)
        @qfields ψ::Fermion

        # 1. Static bilocal Coulomb-like interaction -> Hartree & Fock 1-loop self-energies
        S_stat = keldysh_action(-V_stat(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_hf = self_energy(S_stat, 1; target=ψ)
        @test !isempty(Σ_hf[Retarded])
        @test any(is_hartree, collect(Σ_hf[Retarded]))
        @test any(is_fock, collect(Σ_hf[Retarded]))

        # 2. Dynamic retarded influence_action -> preserves V^R and V^K kernel edges
        S_dyn = influence_action(V_ret(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_gw_bare = self_energy(S_dyn, 1; target=ψ)
        @test !isempty(Σ_gw_bare[Retarded])
        @test !isempty(Σ_gw_bare[Keldysh])

        # 3. RPA / T-matrix / Dyson ResummedLine + dyson_expand
        Π_ph = bubble(ψ, ψ; channel=ChannelKind.ParticleHole)
        W = dyson_resum(V_ret, Π_ph; name=:W, channel=ChannelKind.ParticleHole)
        @test W isa KC.ResummedLine
        W_exp = dyson_expand(W; max_order=2)
        @test W_exp isa KC.DiagramExpr{KC.MomentumRep,KC.PropagatorRole}
        @test length(W_exp) >= 2

        T_pp = dyson_resum(
            V_ret,
            bubble(ψ, ψ; channel=ChannelKind.ParticleParticle);
            name=:T,
            channel=ChannelKind.ParticleParticle,
        )
        @test T_pp.channel === ChannelKind.ParticleParticle

        D_reg = dyson_resum(G0(ψ), Π_ph; name=:D_reg, subtract_bare=true)
        D_exp = dyson_expand(D_reg; max_order=1)
        @test all(p -> vertex_order(p) >= 1, collect(D_exp))

        # 4. Static-to-dynamic safety guard: substituting static V_stat => W MUST throw!
        @test_throws ArgumentError substitute(Σ_hf, V_stat => W)
        # Dynamic V_ret => W succeeds cleanly and upgrades LineRole.Kernel -> LineRole.Resummed!
        Σ_gw = substitute(Σ_gw_bare, V_ret => W)
        @test !isempty(Σ_gw.resummed)
        @test any(
            p -> any(e -> e.spec.role === KC.LineRole.Resummed, edges(p)),
            collect(Σ_gw[Retarded]),
        )
    end

    @testset "External OTOCContour{2} 4-Point Correlator" begin
        @params λ_o
        @qfields φ::RealBoson
        C_otoc = _OTOC2Contour()
        b1p, b1m, b2p, b2m = KC.branches(C_otoc)

        # Build 4-branch OTOC interaction action S_otoc = λ ∑_b s_b φ_b^4
        S_otoc = keldysh_action(λ_o * φ^4; contour=C_otoc, basis=ContourPM())
        # 4-point OTOC ⟨φ_{1+} φ_{2+} φ_{1-} φ_{2-}⟩ at 1st and 2nd order
        ops_otoc = (
            at_branch(φ, b1p), at_branch(φ, b2p), at_branch(φ, b1m), at_branch(φ, b2m)
        )
        G4_1 = correlator(S_otoc, ops_otoc, 1)
        @test G4_1 isa KC.DiagramExpr{KC.MomentumRep,KC.CorrelatorRole}
        @test !isempty(G4_1)
        @test all(p -> length(p.first.graph.legs) == 4, collect(G4_1))
    end

    @testset "Self-Contained expand_skeleton == self_energy & Contravariant change_basis" begin
        @params g_s
        @qfields ϕ::RealBoson

        S_sym = keldysh_action(-(g_s // 4) * ϕ^4)
        # 1. Skeleton expansion of order-1..3 skeleton self-energy reproduces bare order 1..3 self-energy!
        Σ_skel = self_energy(S_sym, 1:3; skeleton=true)
        Σ_bare = self_energy(S_sym, 1:3; skeleton=false)
        Σ_exp = expand_skeleton(Σ_skel; max_order=3)
        @test Σ_exp[Retarded] == Σ_bare[Retarded]
        @test Σ_exp[Advanced] == Σ_bare[Advanced]
        @test Σ_exp[Keldysh] == Σ_bare[Keldysh]

        # 2. Role-aware contravariant change_basis commutes with self_energy!
        S_asym = change_basis(S_sym, AsymmetricRAK())
        Σ_sym_1 = self_energy(S_sym, 1)
        Σ_asym_direct = self_energy(S_asym, 1)
        Σ_asym_rot = change_basis(Σ_sym_1, AsymmetricRAK())
        @test Σ_asym_rot[Retarded] == Σ_asym_direct[Retarded]
        @test Σ_asym_rot[Advanced] == Σ_asym_direct[Advanced]
        @test Σ_asym_rot[Keldysh] == Σ_asym_direct[Keldysh]
        # Roundtrip back to SymmetricRAK recovers exact original self-energy!
        @test change_basis(Σ_asym_rot, SymmetricRAK()) == Σ_sym_1
    end

    @testset "Majorana 4-Fermion Self-Energy, Basis Roundtrip, FDT & Detailed Balance" begin
        @qfields η1::Majorana η2::Majorana η3::Majorana η4::Majorana
        @params g_m::Real
        S_maj_rak = keldysh_action(-g_m * η1 * η2 * η3 * η4; basis=KC.MajoranaRAK())
        S_maj_pm = keldysh_action(-g_m * η1 * η2 * η3 * η4; basis=ContourPM())

        Σ_rak = self_energy(S_maj_rak, 2; target=η1, skeleton=true)
        Σ_pm = self_energy(S_maj_pm, 2; target=η1, skeleton=true)

        # comp=Retarded is strictly causal (zero closed causal cycles)
        @test !isempty(Σ_rak[Retarded])
        @test all(
            k -> !KC._has_causal_cycle(Int(k.graph.n_sites), k.graph.edges),
            keys(Σ_rak[Retarded].terms),
        )
        # Exact invertible MajoranaRAK <-> ContourPM basis rotation
        @test change_basis(Σ_pm, KC.MajoranaRAK()) == Σ_rak
        @test change_basis(Σ_rak, ContourPM()) == Σ_pm

        # Exact real-time thermal FDT on Majorana 2-loop sunset:
        # Σ^K(ω) = tanh(β ω / 2) * (Σ^R(ω) - Σ^A(ω)) for a 1/ω^3-decaying causal Majorana
        # propagator obeying G^R(-ω) = -G^A(ω) and G^K(-ω) = -G^K(ω).
        β = 1.2
        G_maj_th =
            (comp, _fam, p) -> begin
                ω = p[1]
                gr = 1.0 / (ω + 0.6im) - 2.0 / (ω + 1.2im) + 1.0 / (ω + 1.8im)
                ga = 1.0 / (ω - 0.6im) - 2.0 / (ω - 1.2im) + 1.0 / (ω - 1.8im)
                if comp isa Retarded
                    return gr
                elseif comp isa Advanced
                    return ga
                else
                    return tanh(0.5 * β * ω) * (gr - ga)
                end
            end
        pR = KC.compile_callbacks(Σ_rak; G=G_maj_th, component=Retarded)
        pA = KC.compile_callbacks(Σ_rak; G=G_maj_th, component=Advanced)
        pK = KC.compile_callbacks(Σ_rak; G=G_maj_th, component=Keldysh)
        ws = collect(range(-18.0, 18.0; length=100))
        dw = ws[2] - ws[1]
        ω_ext = 1.3
        sR = 0.0 + 0.0im
        sA = 0.0 + 0.0im
        sK = 0.0 + 0.0im
        pv = [ω_ext, 1.0]
        uv = Vector{Float64}(undef, 2)
        for w1 in ws, w2 in ws
            uv[1] = w1
            uv[2] = w2
            sR += pR(uv, pv)
            sA += pA(uv, pv)
            sK += pK(uv, pv)
        end
        sR *= dw^2
        sA *= dw^2
        sK *= dw^2
        @test abs(sR - sA) > 1e-4
        @test isapprox(sK, tanh(0.5 * β * ω_ext) * (sR - sA); rtol=5e-4)

        # Majorana collision kernel obeys exact detailed balance:
        # every sector vanishes identically at particle-hole symmetric equilibrium n = 1/2,
        # and the compiled 4-species kernel vanishes to machine precision at n = 1/2 while
        # producing non-zero relaxation out of equilibrium!
        C_maj = KC.kinetic_kernel(S_maj_rak, 2; target=η1)
        @test !isempty(C_maj)
        @test all(p -> iszero(KC.evaluate(last(p), 0.5)), C_maj.terms)
        kgrid_m = KC.MomentumGrid(collect(range(-1.5, 1.5; length=5)))
        cc_maj = KC.compile_kernel(
            C_maj;
            grid=kgrid_m,
            dispersion=k -> 0.5 * k^2 + 0.3,
            width=0.1,
            params=(g_m=0.5,),
        )
        n_half = fill(0.5, length(kgrid_m.points))
        du_half = cc_maj((η1=n_half, η2=n_half, η3=n_half, η4=n_half), (g_m=0.5,))
        @test maximum(abs, du_half) < 1e-15
        n_neq = [0.2 + 0.5 * exp(-k[1]^2) for k in kgrid_m.points]
        du_neq = cc_maj((η1=n_neq, η2=n_neq, η3=n_neq, η4=n_neq), (g_m=0.5,))
        @test maximum(abs, du_neq) > 1e-6
    end

    @testset "Bubble 5 Channels Full (Retarded, Advanced, Keldysh), O(N) Bethe-Salpeter Cross-Channel Tensor & Keldysh QED Ward" begin
        # 1. All 5 bubble channels return full physical (Retarded, Advanced, Keldysh) Keldysh components
        @qfields cu::Fermion cd::Fermion ψ_b::Boson
        for (f1, f2, ch) in (
            (cu, cu, ChannelKind.ParticleHole),
            (cu, cu, ChannelKind.ParticleParticle),
            (cu, cd, ChannelKind.ParticleParticle),
            (ψ_b, ψ_b, ChannelKind.ParticleHole),
            (ψ_b, ψ_b, ChannelKind.ParticleParticle),
        )
            Π_ch = bubble(f1, f2; channel=ch)
            @test !isempty(Π_ch)
            @test !isempty(Π_ch[Retarded])
            @test !isempty(Π_ch[Advanced])
            @test !isempty(Π_ch[Keldysh])
            @test Π_ch == Π_ch[Retarded] + Π_ch[Advanced] + Π_ch[Keldysh]
            @test check_causality(Π_ch).passed
        end

        # 2. O(N) bethe_salpeter(twopi_action(S_ON, 1), G(ϕ), G(ϕ)):
        #    exact cross-channel tensor (1//6)*im*g*(δ(e1,e2)δ(e3,e4) + δ(e1,e3)δ(e2,e4) + δ(e1,e4)δ(e2,e3))
        #    with ZERO spurious 1/N factors!
        @qfields ϕ_on::RealBoson
        @params g_on::Real
        @dims N_on
        V_on = KC.Orthogonal(N_on)
        a_on = KC.SymIndex(:a, V_on)
        b_on = KC.SymIndex(:b, V_on)
        S_ON = keldysh_action(-(g_on / 24) * ϕ_on[a_on]^2 * ϕ_on[b_on]^2)
        BS_ON = bethe_salpeter(twopi_action(S_ON, 1), G(ϕ_on), G(ϕ_on))
        @test !isempty(BS_ON)
        # Inspect the symmetric 4-index tensor weight (e1, e2, e3, e4)
        e1 = KC.SymIndex(:e1, V_on, KC.EXTERNAL_COPY_ID)
        e2 = KC.SymIndex(:e2, V_on, KC.EXTERNAL_COPY_ID)
        e3 = KC.SymIndex(:e3, V_on, KC.EXTERNAL_COPY_ID)
        e4 = KC.SymIndex(:e4, V_on, KC.EXTERNAL_COPY_ID)
        expected_tensor = KC.WeightExpr(
            KC.Coeff(Complex{Rational{Int}}(0, 1 // 6)) *
            g_on *
            (
                KC.Delta(e1, e2) * KC.Delta(e3, e4) +
                KC.Delta(e1, e3) * KC.Delta(e2, e4) +
                KC.Delta(e1, e4) * KC.Delta(e2, e3)
            ),
        )
        # No term should carry any N_on or 1/N_on dependence
        for (_, w) in BS_ON.terms
            for (_, c) in w.terms
                @test !any(v -> Symbol(string(v)) === :N_on, KC.ExactScalars.variables(c))
            end
        end
        @test all(w -> iszero(w - expected_tensor), values(BS_ON.terms))

        # 3. Physical Keldysh (Larkin-Ovchinnikov) QED bubble obeys exact Ward identity q_μ Π^{μν} == 0
        @dims d_w
        @indices μ_w ν_w::LorentzSpace(d_w)
        @indices α_w β_w γ_w δ_w::SpinorSpace(4)
        @params e_w
        @qfields ψ_w::Fermion
        γ_mu_w = _QEDDiracGamma(up(μ_w), α_w, β_w)
        γ_nu_w = _QEDDiracGamma(up(ν_w), γ_w, δ_w)
        j_mu_cl = KC.keldysh_op(
            e_w * bar(ψ_w[α_w]) * γ_mu_w * ψ_w[β_w], Classical; basis=KC.LarkinOvchinnikov()
        )
        j_nu_q = KC.keldysh_op(
            e_w * bar(ψ_w[γ_w]) * γ_nu_w * ψ_w[δ_w], Quantum; basis=KC.LarkinOvchinnikov()
        )
        Π_kel_qed = bubble(
            j_mu_cl, j_nu_q; rule=KC.MatrixPropagatorRule(ψ_w), basis=KC.LarkinOvchinnikov()
        )
        @test !iszero(Π_kel_qed)
        q_w = KC.basis_momentum(KC.MomentumBasis(1), 1)
        @test iszero(ward_reduce(q_w[down(μ_w)] * Π_kel_qed, :q))
    end

    @testset "GraphCombinations v0.8 edge_ccp vs Direct Wick Parity" begin
        function gc_vs_direct(
            S,
            ops,
            O;
            connected=true,
            amputated=false,
            onepi=false,
            twopi=false,
            skeleton=false,
            physical=true,
            role=KC.CorrelatorRole,
        )
            c_obj = KC.stored_contour(S.contour)
            b_obj = KC._meta_canonical_basis(S.contour)
            templates, _ = KC._extract_vertex_templates(S.S_int)
            op_list = collect(ops)
            parsed_ops = Vector{Vector{KC._ExternalOpSite}}(undef, length(op_list))
            for (idx, op) in enumerate(op_list)
                parsed_ops[idx] = KC._parse_external_op(op, idx, 1000 + idx)
            end
            ext_combos = KC._cartesian_ext_ops(parsed_ops)
            edge_role = (twopi || skeleton) ? KC.LineRole.Full : KC.LineRole.Bare
            role_flag = if role <: KC.PropagatorRole
                UInt8(1)
            elseif role <: KC.SelfEnergyRole
                UInt8(2)
            elseif role <: KC.VertexRole
                UInt8(3)
            elseif role <: KC.EffectiveActionRole
                UInt8(4)
            else
                UInt8(0)
            end
            acc_gc = Dict{KC.DiagramKey{KC.CoordinateRep},KC.WeightExpr}()
            acc_dir = Dict{KC.DiagramKey{KC.CoordinateRep},KC.WeightExpr}()
            base_pref = KC.Coeff(KC.ComplexRationals(0, 1)^O // factorial(O))
            for exponents in KC.Combinatorics.multiexponents(length(templates), O)
                mult = KC.multinomial_coeff(exponents)
                idxs = Int[]
                for (ti, cnt) in enumerate(exponents), _ in 1:cnt
                    push!(idxs, ti)
                end
                chosen = [templates[i] for i in idxs]
                pref = base_pref * KC.Coeff(mult)
                KC._accumulate_order_correlator!(
                    acc_gc,
                    chosen,
                    idxs,
                    ext_combos,
                    O,
                    pref,
                    connected,
                    amputated,
                    KC.IrreducibleLines(onepi),
                    twopi,
                    skeleton,
                    physical,
                    KC.PropagatorRule(),
                    c_obj,
                    b_obj,
                    edge_role,
                    role_flag,
                    1,
                )
                KC._accumulate_order_correlator!(
                    acc_dir,
                    chosen,
                    idxs,
                    ext_combos,
                    O,
                    pref,
                    connected,
                    amputated,
                    KC.IrreducibleLines(onepi),
                    twopi,
                    skeleton,
                    physical,
                    KC.PropagatorRule(),
                    c_obj,
                    b_obj,
                    edge_role,
                    role_flag,
                    -1,
                )
            end
            return acc_gc == acc_dir
        end

        @qfields ϕ_g::RealBoson a_g::Boson cu_g::Fermion cd_g::Fermion χ1_g::Majorana χ2_g::Majorana
        @params λ_g::Real g_g::Real U_g::Real γ_g::Real y_g::Real

        S_p4 = keldysh_action(-(λ_g / 24) * ϕ_g^4)
        S_bo = keldysh_action(-(g_g / 2) * bar(a_g)^2 * a_g^2)
        S_ls = lindblad_action(sqrt(γ_g) * a_g^2 => 1)
        S_hb = keldysh_action(-U_g * bar(cu_g) * cu_g * bar(cd_g) * cd_g)
        S_yk = keldysh_action(-y_g * ϕ_g * bar(cu_g) * cu_g)
        S_mj = keldysh_action(-y_g * ϕ_g * χ1_g * χ2_g; basis=KC.MajoranaRAK())

        for (S, fam, ord) in
            ((S_p4, ϕ_g, 1:3), (S_bo, a_g, 1:2), (S_ls, a_g, 1:2), (S_hb, cu_g, 1:2))
            mfam = KC.promote_family(KC.Mixed, fam)
            for O in ord
                for (f1, f2) in
                    KC._two_point_ext_pairs_for_action(mfam, false, S.S_int, nothing)
                    @test gc_vs_direct(S, (f1, f2), O; role=KC.PropagatorRole)
                end
                for (f1, f2) in
                    KC._two_point_ext_pairs_for_action(mfam, true, S.S_int, nothing)
                    @test gc_vs_direct(
                        S, (f1, f2), O; amputated=true, onepi=true, role=KC.SelfEnergyRole
                    )
                    @test gc_vs_direct(
                        S,
                        (f1, f2),
                        O;
                        amputated=true,
                        onepi=true,
                        skeleton=true,
                        role=KC.SelfEnergyRole,
                    )
                end
                @test gc_vs_direct(S, (), O; twopi=true, role=KC.EffectiveActionRole)
            end
        end

        # Mixed Boson-Fermion Yukawa and Majorana Pfaffian signs
        for (S, fam) in ((S_yk, ϕ_g), (S_yk, cu_g), (S_mj, ϕ_g), (S_mj, χ1_g))
            mfam = KC.promote_family(KC.Mixed, fam)
            for (f1, f2) in KC._two_point_ext_pairs_for_action(mfam, true, S.S_int, nothing)
                @test gc_vs_direct(
                    S, (f1, f2), 2; amputated=true, onepi=true, role=KC.SelfEnergyRole
                )
            end
        end

        # 4-point amputated vertex (Boson and Fermion)
        @test gc_vs_direct(
            S_p4,
            (ϕ_g[Classical], ϕ_g[Classical], ϕ_g[Classical], ϕ_g[Quantum]),
            2;
            amputated=true,
            onepi=true,
            role=KC.VertexRole,
        )
        @test gc_vs_direct(
            S_hb,
            (bar(cu_g)[One], cu_g[One], bar(cd_g)[Two], cd_g[One]),
            2;
            amputated=true,
            onepi=true,
            role=KC.VertexRole,
        )
    end
end
