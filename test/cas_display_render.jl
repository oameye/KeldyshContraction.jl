using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: QuenchedDisorder, bubble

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
        r_tex = render(Σ, :latex)
        r_typ = render(Σ, :typst)
        r_svg = render(Σ, :svg; component=:R, caption="Self-Energy")
        r_tikz = render(Σ, :tikz; standalone=true, component=:R)
        r_dot = render(Σ, :dot; component=:R)

        @test r_tex isa KC.Rendered{:latex}
        @test r_typ isa KC.Rendered{:typst}
        @test r_svg isa KC.Rendered{:svg}
        @test r_tikz isa KC.Rendered{:tikz}
        @test r_dot isa KC.Rendered{:dot}
        @test r_svg isa AbstractString
        @test String(r_svg) == r_svg.content

        @test !isempty(r_tex)
        @test !isempty(r_typ)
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
        @test !isempty(String(render(Sg, :latex)))
        @test !isempty(String(render(Sg, :typst)))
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
        svg_bi = render(Σ_bilocal, :svg)
        tikz_bi = render(Σ_bilocal, :tikz)
        @test occursin("Q ", svg_bi) # wavy quadratic Bezier segments for LineRole.Kernel
        @test occursin("boson", tikz_bi)

        # Quenched disorder dashed line
        S_dis = keldysh_action(-g * u * bar(b) * b)
        Σ_dis = self_energy(S_dis, 2; target=b)
        svg_dis = render(Σ_dis, :svg)
        dot_dis = render(Σ_dis, :dot)
        @test occursin("stroke-dasharray", svg_dis)
        @test occursin("style=dashed", dot_dis)

        # Bold skeleton double-line rendering
        Σ_skel = self_energy(
            keldysh_action(-(g // 2) * bar(b)^2 * b^2), 1; skeleton=true
        )
        svg_skel = render(Σ_skel, :svg)
        tikz_skel = render(Σ_skel, :tikz)
        @test occursin("stroke-width=\"3.0\"", svg_skel)
        @test occursin("double", tikz_skel)

        # ResummedPropagator and CompiledPlan clean show
        @qfields ψ::Fermion
        Π = bubble(ψ, ψ)
        W = dyson_resum(V, Π; name=:W, channel=:ph)
        @test occursin("ResummedPropagator(W)", repr(W))
    end
end
