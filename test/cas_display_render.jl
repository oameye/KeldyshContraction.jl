using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    G,
    LaTeX,
    Typst,
    SVG,
    TikZ,
    DOT,
    QuenchedDisorder,
    split_action,
    ChannelKind,
    δ,
    Forward,
    Backward,
    KeldyshContour,
    PropagatorRule,
    Lorentzian,
    WignerJet,
    ContourGrid,
    render

@testset "Phase 4: Unified Display Projection Trait, Shared Math/Graph Exporters & Rendered" begin
    @testset "Unified DisplayDocument & Plain/LaTeX/Typst/SVG/TikZ/DOT/HTML on DiagramExpr" begin
        @params g γ
        @qfields b::Boson
        Sg = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        Σ = self_energy(Sg, 1:2)

        doc = KC.project_display(Σ)
        @test doc isa KC.DisplayDocument
        @test !doc.is_formal
        @test !isempty(doc.terms)

        # Plain text shows grouped sectors and numbered diagrams [1], [2], ...
        plain_str = repr(MIME"text/plain"(), Σ)
        @test occursin("SelfEnergy{Momentum}", plain_str)
        @test occursin("Sector ", plain_str)
        @test occursin("[1]", plain_str)
        @test !occursin("Dict{", plain_str)

        # Formal unprojected derivative shows `[formal; call physical_project(...)]` header tag
        Γ2 = correlator(
            Sg,
            (),
            1;
            connected=true,
            twopi=true,
            physical=false,
            role=KC.EffectiveActionRole,
        )
        Σ_formal = δ(Γ2, G(b))
        formal_plain = repr(MIME"text/plain"(), Σ_formal)
        @test occursin("[formal; call physical_project(...)]", formal_plain)

        # Rendered{Fmt} wrapper behaves as AbstractString + supports rich MIME display
        r_tex = render(Σ, LaTeX)
        r_typ = render(Σ, Typst)
        r_svg = render(Σ, SVG; component=Retarded, caption="Self-Energy")
        r_tikz = render(Σ, TikZ; standalone=true, component=Retarded)
        r_dot = render(Σ, DOT; component=Retarded)

        @test r_tex isa KC.Rendered{LaTeX}
        @test r_typ isa KC.Rendered{Typst}
        @test r_svg isa KC.Rendered{SVG}
        @test r_tikz isa KC.Rendered{TikZ}
        @test r_dot isa KC.Rendered{DOT}
        @test r_svg isa AbstractString
        @test String(r_svg) == r_svg.content

        @test occursin("g", String(r_tex))
        @test occursin("G_0^{", String(r_tex))
        @test occursin("g", String(r_typ))
        @test occursin("G_0^(", String(r_typ))
        @test occursin("<svg", r_svg)
        @test occursin("Self-Energy", r_svg)
        @test occursin("\\begin{tikzpicture}", r_tikz)
        @test occursin("\\documentclass", r_tikz)
        @test occursin("digraph FeynmanDiagram", r_dot)

        # Rich MIME display works directly on Rendered AND DiagramExpr
        @test occursin("<svg", repr(MIME"text/html"(), r_svg))
        @test occursin("<svg", repr(MIME"image/svg+xml"(), r_svg))
        @test occursin("<svg", repr(MIME"text/html"(), Σ))
        @test occursin("<svg", repr(MIME"image/svg+xml"(), Σ))
        @test startswith(sprint(show, MIME"text/latex"(), r_tex), "\$")
        @test startswith(sprint(show, MIME"text/latex"(), Σ), "\$")
        @test !occursin("//", String(r_tex))
        sg_tex = String(render(Sg, LaTeX))
        sg_typ = String(render(Sg, Typst))
        @test occursin("\\bar{b}", sg_tex) && occursin("g", sg_tex)
        @test occursin("macron(b)", sg_typ) && occursin("g", sg_typ)
    end

    @testset "Wavy bilocal kernel, dashed quenched disorder, and double-line bold/resummed rendering" begin
        @params g
        @qfields b::Boson u::QuenchedDisorder
        @coords x y
        @kernels V(retarded=true)

        # Bilocal kernel line (using instantaneous spatial kernel V(x - y))
        @kernels V_inst
        S_bilocal = keldysh_action(-g * V_inst(x - y) * bar(b(x)) * b(x) * bar(b(y)) * b(y))
        Σ_bilocal = self_energy(S_bilocal, 1)
        svg_bi = render(Σ_bilocal, SVG)
        tikz_bi = render(Σ_bilocal, TikZ)
        @test occursin("Q ", svg_bi) # wavy quadratic Bezier segments for LineRole.Kernel
        @test occursin("boson", tikz_bi)

        # Quenched disorder dashed line
        S_dis = keldysh_action(-g * u * bar(b) * b)
        Σ_dis = self_energy(S_dis, 2; target=b)
        svg_dis = render(Σ_dis, SVG)
        dot_dis = render(Σ_dis, DOT)
        @test occursin("stroke-dasharray", svg_dis)
        @test occursin("style=dashed", dot_dis)

        # Bold skeleton double-line rendering
        Σ_skel = self_energy(keldysh_action(-(g // 2) * bar(b)^2 * b^2), 1; skeleton=true)
        svg_skel = render(Σ_skel, SVG)
        tikz_skel = render(Σ_skel, TikZ)
        @test occursin("stroke-width=\"3.0\"", svg_skel)
        @test occursin("double", tikz_skel)

        # ResummedPropagator and CompiledPlan clean show
        @qfields ψ::Fermion
        Π = bubble(ψ, ψ)
        W = dyson_resum(V, Π; name=:W, channel=ChannelKind.ParticleHole)
        @test occursin("ResummedPropagator(W)", repr(W))
        @test occursin("channel=ParticleHole", repr(W))
    end

    @testset "P0/P1 Display & Render Regressions" begin
        # 1. Typst identifier quoting (dn, gp, imp, e1, Ttilde, qq)
        @test KC._emit_symbol(KC.TypstMath(), :dn) == "\"dn\""
        @test KC._emit_symbol(KC.TypstMath(), :gp) == "\"gp\""
        @test KC._emit_symbol(KC.TypstMath(), :imp) == "\"imp\""
        @test KC._emit_symbol(KC.TypstMath(), :e1) == "e_1"
        @test KC._emit_component(KC.TypstMath(), KC.PropagatorComponent.AntiTimeOrdered) ==
            "tilde(T)"
        @test KC._emit_component(KC.TypstMath(), KC.PropagatorComponent.Formal) == "\"qq\""

        # 2. ResummedPropagator LaTeX escaping and Greek rendering
        @qfields ψ_r::Fermion
        @kernels V_eff
        Π_r = bubble(ψ_r, ψ_r)
        W_eff = dyson_resum(V_eff, Π_r; name=:W_eff, channel=ChannelKind.ParticleHole)
        W_greek = dyson_resum(V_eff, Π_r; name=:Γ_ph, channel=ChannelKind.ParticleHole)
        w_eff_tex = String(render(W_eff, LaTeX))
        w_greek_tex = String(render(W_greek, LaTeX))
        @test occursin("W_{\\text{eff}}", w_eff_tex)
        @test occursin("\\Pi", w_eff_tex)
        @test occursin("\\Gamma", w_greek_tex)

        # 3. NambuSelfEnergy 2x2 matrices in LaTeX and Typst
        @qfields cu::Fermion cd::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(cu) * bar(cd) * cd * cu)
        Γ_bcs = twopi_action(S_hub, 1, PropagatorRule(; anomalous_pairs=[(cu, cd)]))
        Σ_nambu = self_energy(Γ_bcs, (cu, cd))
        nambu_tex = String(render(Σ_nambu, LaTeX))
        nambu_typ = String(render(Σ_nambu, Typst))
        @test occursin("\\begin{pmatrix}", nambu_tex) ||
            occursin("\\begin{bmatrix}", nambu_tex)
        @test occursin("mat(", nambu_typ)

        # 4. QExpr & Action with derivatives, indices, coords, Trotter reg, branches in LaTeX/Typst
        @dims N_d
        @indices a_d::KC.Orthogonal(N_d)
        @coords x_d
        @params g_d::Real γ_d::Real
        @qfields b_d::Boson
        expr_rich =
            g_d * partial(bar(b_d[a_d](x_d)), :x) * KC.at_branch(b_d[a_d](x_d), Forward) +
            γ_d *
            KC.at_branch(b_d[a_d](x_d), Backward) *
            KC.at_branch(b_d[a_d](x_d), Matsubara)
        rich_tex = String(render(expr_rich, LaTeX))
        rich_typ = String(render(expr_rich, Typst))
        @test occursin("\\partial", rich_tex) && occursin("x_d", rich_tex) ||
            occursin("x_{d}", rich_tex)
        @test occursin("partial", rich_typ)
        S_trot = lindblad_action(b_d^2 => γ_d)
        A_trot = split_action(
            keldysh_action(bar(b_d) * b_d - (g_d // 2) * bar(b_d)^2 * b_d^2) + S_trot
        )
        @test occursin("\\gamma", String(render(S_trot, LaTeX)))
        @test occursin("gamma", String(render(S_trot, Typst)))
        @test occursin("g", String(render(A_trot, LaTeX)))
        @test occursin("g", String(render(A_trot, Typst)))

        # 5. render(..., LaTeX | Typst) throws ArgumentError (not MethodError) on compiled objects
        Sg_d = keldysh_action(-(g_d // 2) * bar(b_d)^2 * b_d^2)
        Σ_d = self_energy(Sg_d, 1)
        plan_d = compile(Σ_d; G=(c, f, p) -> inv(p[1]^2 + 1.0 + 0.1im), component=Retarded)
        C_d = collision_kernel(lindblad_action(b_d^2 => γ_d), 1)
        cc_d = compile(
            C_d;
            grid=KC.MomentumGrid(collect(range(-1.0, 1.0; length=5))),
            dispersion=k -> k^2,
            params=(γ_d=0.5,),
        )
        cse_d = compile(Σ_d, ContourGrid(KeldyshContour(); nt=4, dt=0.1))
        for obj in (plan_d, cc_d, cse_d)
            @test_throws ArgumentError render(obj, LaTeX)
            @test_throws ArgumentError render(obj, Typst)
        end

        # 6. Compact Base.show byte sizes for FiniteWidthFrequencyCollision and PropagatorHandle
        fw_d = collision_kernel(Sg_d, 2; spectral=Lorentzian)
        @test ncodeunits(repr(fw_d)) < 300
        @test !occursin("Dict{", repr(fw_d))
        @test ncodeunits(repr(G(b_d))) < 40
        @test !occursin("FieldFamily{", repr(G(b_d)))

        # 7. Real phi^4 plain CollisionKernel display
        @qfields ϕ_p::RealBoson
        @params λ_p::Real
        C_phi4 = collision_kernel(keldysh_action(-(λ_p / 24) * ϕ_p^4), 2)
        c_plain = repr(MIME"text/plain"(), C_phi4)
        @test occursin("λ_p", c_plain) || occursin("λ", c_plain)
        @test !occursin("Dict{", c_plain)
        @test !occursin("Complex{Rational", c_plain)

        # 8. _append_math_subscript bar lifting & merging
        @test KC._append_math_subscript(KC.LatexMath(), "\\bar{b_{1}}", "c") ==
            "\\bar{b}_{1,c}"
        @test KC._append_math_subscript(KC.TypstMath(), "macron(b_(1))", "c") ==
            "macron(b)_(1,c)"
        @test KC._append_math_subscript(KC.LatexMath(), "b_{1}", "q") == "b_{1,q}"
        @test KC._append_math_subscript(KC.TypstMath(), "b_(1)", "q") == "b_(1,q)"

        # 9. WignerJet LaTeX and Typst rendering (orders 0, 1, 2)
        j0 = WignerJet(1.5)
        j1 = WignerJet(1.5, (0.2,), (-0.3,))
        j2 = WignerJet(1.5, 0.2, -0.3, 0.4, 0.5, 0.6)
        @test occursin("W =", String(render(j0, LaTeX)))
        @test occursin("\\partial_X W", String(render(j1, LaTeX)))
        @test occursin("partial_X W", String(render(j1, Typst)))
        @test occursin("\\partial_p^2 W", String(render(j2, LaTeX)))
        @test occursin("partial_p^2 W", String(render(j2, Typst)))

        # 10. 4-point BetheSalpeter leg labels
        BS_d = bethe_salpeter(
            twopi_action(keldysh_action(-(λ_p / 24) * ϕ_p^4), 1), G(ϕ_p), G(ϕ_p)
        )
        bs_svg = String(render(BS_d, SVG))
        @test occursin("<svg", bs_svg)
        bs_doc = KC.project_display(BS_d)
        @test all(t -> length(t.legs) == 4, bs_doc.terms)

        # 11. TikZ self-loop `loop` option on 1-loop tadpole
        tikz_tadpole = String(render(Σ_d, TikZ; component=Retarded))
        @test occursin("loop,", tikz_tadpole)
    end
end
