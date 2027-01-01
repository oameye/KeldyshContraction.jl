using Test
using KeldyshContraction
using KeldyshContraction: bubble, vary, check_invariants
using KeldyshContraction:
    Orthogonal,
    FundamentalSpace,
    LorentzSpace,
    Delta,
    Metric,
    up,
    down,
    map_coefficients,
    terms,
    sector,
    is_tadpole,
    is_hartree,
    is_sunset,
    loop_order,
    group_by_topology,
    symmetry_factor,
    momenta,
    shift_momentum,
    ChannelKind,
    WignerRep,
    check_causality,
    check_fdt,
    check_conservation,
    check_detailed_balance,
    TikZ,
    SVG,
    δ,
    KeldyshContour,
    KonstantinovPerelContour,
    contract_tensors,
    nambu_self_energy,
    Anomalous,
    component,
    project,
    WignerJet,
    ContourGrid,
    thermal_propagator,
    render

@testset "PR 2: API Coherence, Collection Protocols, Invariants & Display" begin
    @testset "1. Zero-Orphan Exports, @indices O(N)/SU(N)/Lorentz(d), & Propagator/Anomalous" begin
        # User can bind local variable `G` and `F` without colliding with exported handles
        @qfields ψ::Boson ϕ::RealBoson c_up::Fermion c_dn::Fermion
        @params g::Real λ::Real U::Real
        S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        G = propagator(S, 1)
        F = 42
        @test !isempty(G)
        @test F == 42

        # Propagator / Anomalous handles + bare FieldFamily acceptance
        Γ2 = twopi_action(S, 1; rule=KeldyshContraction.PropagatorRule(; anomalous=true))
        @test self_energy(Γ2, Propagator(ψ)) == self_energy(Γ2, ψ)
        @test vary(Γ2, Anomalous(ψ)) == δ(Γ2, Anomalous(ψ))
        @test bar(Anomalous(ψ)) == KeldyshContraction.AnomalousBar(ψ)

        # Native O(N), SU(N), Lorentz(d) in @indices
        @dims N d
        @indices a b::O(N)
        @indices (i, j) in SU(N)
        @indices (μ, ν) in Lorentz(d)
        @test a.space == Orthogonal(N)
        @test i.space == FundamentalSpace(N)
        @test μ.space == LorentzSpace(d)
        @test contract_tensors(Delta(a, b) * Delta(b, a)) ==
            KeldyshContraction.TensorExpr(N)
        @test contract_tensors(Metric(up(μ), up(ν)) * Metric(down(ν), down(μ))) ==
            KeldyshContraction.TensorExpr(d)
    end

    @testset "2. SQA-Style map_coefficients, Collection Protocols, & Uniform Verb Contracts" begin
        @params g::Real γ::Real λ::Real
        @qfields ψ::Boson ϕ::RealBoson
        S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
        A = (keldysh_action(bar(ψ) * ψ) + S)

        # map_coefficients across QExpr, Action, DiagramExpr, NambuSelfEnergy, CollisionKernel
        @test map_coefficients(c -> 2 * c, S) == 2 * S
        @test map_coefficients(c -> 2 * c, A) == (2 * (keldysh_action(bar(ψ) * ψ) + S))

        Σ = self_energy(S, 1:2)
        @test map_coefficients(c -> 3 * c, Σ) == 3 * Σ

        Γ_bec = twopi_action(
            keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2),
            1;
            rule=KeldyshContraction.PropagatorRule(; anomalous=true),
        )
        Σ_nambu = nambu_self_energy(Γ_bec, ψ)
        @test Σ_nambu[KeldyshContraction.NormalBlock] ==
            component(Σ_nambu, KeldyshContraction.NormalBlock)
        @test Σ_nambu[KeldyshContraction.AnomalousBlock] ==
            component(Σ_nambu, KeldyshContraction.AnomalousBlock)
        Σ_nambu2 = map_coefficients(c -> 2 * c, Σ_nambu)
        @test Σ_nambu2[KeldyshContraction.NormalBlock] ==
            2 * Σ_nambu[KeldyshContraction.NormalBlock]
        @test Σ_nambu2[KeldyshContraction.AnomalousBlock] ==
            2 * Σ_nambu[KeldyshContraction.AnomalousBlock]

        C_loss = KeldyshContraction.kinetic_kernel(lindblad_action(ψ^2 => γ), 1)
        @test map_coefficients(v -> 2 * v, C_loss) == 2 * C_loss

        # Collection protocols on QExpr and DiagramExpr
        S_expr = KeldyshContraction.qexpr(S)
        @test !isempty(S_expr)
        @test firstindex(S_expr) == 1
        @test lastindex(S_expr) == length(terms(S_expr))
        @test S_expr[1:1] == S_expr[1]
        @test length(collect(S_expr)) == length(terms(S_expr))
        S_filt = filter(p -> !isempty(sector(p.second, g; vars=(g, γ))), S_expr)
        @test S_filt == sector(S_expr, g; vars=(g, γ))

        Σ_phi4 = self_energy(keldysh_action(-(λ / 24) * ϕ^4), 1:2)
        @test firstindex(Σ_phi4) == 1
        @test lastindex(Σ_phi4) == length(Σ_phi4)
        @test length(Σ_phi4[1:2]) == 2
        @test Σ_phi4[[1, 2]] == Σ_phi4[1:2]
        @test length(collect(Σ_phi4)) == length(Σ_phi4)

        # Topology inspection: is_tadpole, is_sunset, group_by_topology, symmetry_factor
        Σ_tad = filter(is_tadpole, Σ_phi4)
        Σ_hart = filter(is_hartree, Σ_phi4)
        Σ_sun = filter(is_sunset, Σ_phi4)
        @test !isempty(Σ_tad)
        @test !isempty(Σ_hart)
        @test !isempty(Σ_sun)
        @test all(is_tadpole, Σ_tad)
        @test all(p -> loop_order(p) == 1, Σ_hart)
        @test all(p -> loop_order(p) == 2, Σ_sun)
        @test is_tadpole(Σ_tad[1])
        @test is_sunset(Σ_sun[1])
        @test symmetry_factor(Σ_tad[1]) == 1 // 2
        @test symmetry_factor(Σ_sun[1]) > 0

        groups = group_by_topology(Σ_phi4)
        @test length(groups) >= 2
        @test sum(length(g_pair.second) for g_pair in groups) == length(Σ_phi4)

        # momenta & Expr DSL shift_momentum
        @qfields c::Fermion
        Π = bubble(c, c; channel=ChannelKind.ParticleHole)
        @test momenta(Π) == [:q, :l1]
        Π_sh = shift_momentum(Π, :l1 => :(l1 - q))
        @test length(Π_sh) == length(Π)

        # ResummedLine bare FieldFamily & [Retarded] indexing
        W = dyson_resum(c, Π; name=:W_test, channel=ChannelKind.ParticleHole)
        @test !isempty(W[Retarded])
        @test !isempty(W[Keldysh])

        # Uniform Int gradient_order, typed representation, typed moment, Vector ops, grid= compile
        @test wigner_transform(Σ_phi4; gradient_order=1) ==
            wigner_transform(Σ_phi4; gradient_order=Val(1))
        Σ_wig = self_energy(keldysh_action(-(λ / 24) * ϕ^4), 1; representation=WignerRep)
        @test Σ_wig isa KeldyshContraction.DiagramExpr{WignerRep{0}}
        V4 = effective_vertex(
            keldysh_action(-(λ / 24) * ϕ^4),
            [ϕ[Classical], ϕ[Classical], ϕ[Classical], ϕ[Quantum]],
            1,
        )
        @test !isempty(V4)
        @test project(C_loss, KeldyshContraction.NumberMoment) ==
            project(C_loss, KeldyshContraction.NumberMoment())
        @test project(C_loss, KeldyshContraction.EnergyMoment) ==
            project(C_loss, KeldyshContraction.EnergyMoment())

        cg = ContourGrid(KeldyshContour(); nt=4, dt=0.1)
        cse_kw = compile(self_energy(keldysh_action(-(λ / 24) * ϕ^4), 1), cg)
        cse_pos = compile(self_energy(keldysh_action(-(λ / 24) * ϕ^4), 1), cg)
        @test cse_kw.grid == cse_pos.grid
    end

    @testset "3. Automated Physics Invariant Verification Suite" begin
        @params g::Real γ::Real λ::Real g3::Real
        @qfields ψ::Boson ϕ::RealBoson

        # Symbolic causality on DiagramExpr & NambuSelfEnergy
        S_el = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        Σ_phys = self_energy(S_el, 1:2)
        r_caus = check_causality(Σ_phys)
        @test r_caus.passed
        @test Bool(r_caus)

        Γ2_unproj = twopi_action(S_el, 1; physical=false)
        Σ_formal = δ(Γ2_unproj, Propagator(ψ))
        @test !check_causality(Σ_formal).passed

        Γ_bec = twopi_action(
            S_el, 1; rule=KeldyshContraction.PropagatorRule(; anomalous=true)
        )
        @test Bool(check_invariants(nambu_self_energy(Γ_bec, ψ)))

        # CollisionKernel conservation & detailed balance (elastic passes, loss fails)
        C_el = KeldyshContraction.kinetic_kernel(S_el, 2)
        rep_el = check_invariants(C_el)
        @test rep_el.passed
        @test rep_el[KeldyshContraction.InvariantKind.Conservation].passed
        @test rep_el[KeldyshContraction.InvariantKind.DetailedBalance].passed
        @test check_fdt(C_el).passed

        # Cubic Beliaev-Landau (energy conserved, number NOT conserved, μ=0 detailed balance passes!)
        S_bl = keldysh_action(-g3 * (bar(ψ)^2 * ψ + bar(ψ) * ψ^2))
        C_bl = KeldyshContraction.kinetic_kernel(S_bl, 2)
        @test check_conservation(C_bl; moments=(KeldyshContraction.EnergyMoment(),)).passed
        @test !check_conservation(C_bl; moments=(KeldyshContraction.NumberMoment(),)).passed
        @test check_detailed_balance(C_bl).passed

        # Dissipative 2-body loss fails both conservation and detailed balance
        C_loss = KeldyshContraction.kinetic_kernel(lindblad_action(ψ^2 => γ), 1)
        rep_loss = check_invariants(C_loss)
        @test !rep_loss.passed
        @test !rep_loss[KeldyshContraction.InvariantKind.Conservation].passed
        @test !rep_loss[KeldyshContraction.InvariantKind.DetailedBalance].passed

        # Numeric ContourBlock causality, KMS, and FDT (Boson & Fermion, Keldysh & KP)
        cg_kp = ContourGrid(KonstantinovPerelContour(1.5); nt=8, dt=0.1, nτ=10)
        G_kp_b = thermal_propagator(cg_kp, Boson; energy=1.3)
        G_kp_f = thermal_propagator(cg_kp, Fermion; energy=0.7)
        rep_b = check_invariants(G_kp_b; energy=1.3)
        rep_f = check_invariants(G_kp_f; energy=0.7)
        @test rep_b.passed &&
            rep_b[KeldyshContraction.InvariantKind.Causality].passed &&
            rep_b[KeldyshContraction.InvariantKind.KMS].passed &&
            rep_b[KeldyshContraction.InvariantKind.FDT].passed
        @test rep_f.passed &&
            rep_f[KeldyshContraction.InvariantKind.Causality].passed &&
            rep_f[KeldyshContraction.InvariantKind.KMS].passed &&
            rep_f[KeldyshContraction.InvariantKind.FDT].passed

        cg_k = ContourGrid(KeldyshContour(); nt=10, dt=0.1)
        G_k = thermal_propagator(cg_k, Boson; energy=1.1, β=2.0)
        @test check_causality(G_k).passed
        @test check_fdt(G_k; β=2.0, energy=1.1).passed
        @test !check_fdt(G_k; β=0.5, energy=1.1).passed # wrong temperature detected!
    end

    @testset "4. Display Pagination, LaTeX/Typst MIME Parity, Planar 2D TikZ/SVG, & Factorized Boltzmann" begin
        @params g::Real g3::Real λ::Real
        @qfields ψ::Boson ϕ::RealBoson

        # IOContext(:limit => true) REPL pagination on large DiagramExpr
        Σ_big = self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 1:2)
        if length(Σ_big) > 6
            lim_io = IOContext(IOBuffer(), :limit => true, :displaysize => (12, 80))
            show(lim_io, MIME"text/plain"(), Σ_big)
            lim_str = String(take!(lim_io.io))
            @test occursin("more diagram", lim_str)
            full_str = repr(MIME"text/plain"(), Σ_big)
            @test !occursin("more diagram", full_str)
        end

        # Full MIME"text/latex" & MIME"text/typst" parity across all CAS types
        S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        A = (keldysh_action(bar(ψ) * ψ) + S)
        Σ = self_energy(S, 1)
        C = KeldyshContraction.kinetic_kernel(S, 2)
        j = WignerJet(1.0, (0.2,), (-0.1,))
        G_k = thermal_propagator(
            ContourGrid(KeldyshContour(); nt=4, dt=0.1), Boson; energy=1.0, β=1.0
        )
        Π = bubble(ψ, ψ)
        W = dyson_resum(ψ, Π; name=:W_disp)
        for obj in (S, A, Σ, C, j, G_k, W, Propagator(ψ))
            @test showable(MIME"text/latex"(), obj)
            @test showable(MIME"text/typst"(), obj)
            @test !isempty(sprint(show, MIME"text/latex"(), obj))
            @test !isempty(sprint(show, MIME"text/typst"(), obj))
        end

        # Planar 2D TikZ/SVG layout with canonical bend signs & weight node
        Σ2 = self_energy(keldysh_action(-(λ / 24) * ϕ^4), 2)
        tikz2 = String(render(Σ2, TikZ; component=Retarded))
        svg2 = String(render(Σ2, SVG; component=Retarded))
        @test occursin("\\node[anchor=west]", tikz2)
        @test occursin("bend left=", tikz2) && occursin("bend right=", tikz2)
        @test occursin("<svg", svg2)

        # Factorized textbook Boltzmann gain/loss display on 2->2 and Beliaev-Landau 1->2
        c_el_str = repr(MIME"text/plain"(), C)
        @test occursin("(1+", c_el_str)
        C_bl = KeldyshContraction.kinetic_kernel(
            keldysh_action(-g3 * (bar(ψ)^2 * ψ + bar(ψ) * ψ^2)), 2
        )
        c_bl_str = repr(MIME"text/plain"(), C_bl)
        @test occursin("(1+", c_bl_str)
    end
end
