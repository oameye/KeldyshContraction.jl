# Layer 5: Unified Display Projection Trait, Shared Math Emitter (`PlainMath`, `LatexMath`,
# `TypstMath`), Shared Graph Exporter (`:svg`, `:tikz`, `:dot`, `MIME"text/html"`), and
# `Rendered{Fmt}` rich-display string wrapper.

#########################
#  `Rendered{Fmt}` Rich-Display String Wrapper
#########################

"""
    Rendered{Fmt}(content::String)

Concrete `AbstractString` wrapper returned by [`render`](@ref) that behaves as a normal
string (`String(r)`, `occursin(...)`, `isempty(r)`) while providing native rich `MIME`
display in Jupyter, Pluto, and VS Code (`image/svg+xml`, `text/html`, `text/latex`,
`text/plain`).
"""
struct Rendered{Fmt} <: AbstractString
    content::String
end

Base.String(r::Rendered) = r.content
Base.ncodeunits(r::Rendered) = ncodeunits(r.content)
Base.codeunit(r::Rendered) = codeunit(r.content)
Base.codeunit(r::Rendered, i::Integer) = codeunit(r.content, i)
Base.isvalid(r::Rendered, i::Integer) = isvalid(r.content, i)
Base.iterate(r::Rendered) = iterate(r.content)
Base.iterate(r::Rendered, i::Integer) = iterate(r.content, i)
Base.print(io::IO, r::Rendered) = print(io, r.content)

function Base.show(io::IO, ::MIME"text/plain", r::Rendered)
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"image/svg+xml", r::Rendered{:svg})
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"text/html", r::Rendered{:svg})
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"text/latex", r::Rendered{:latex})
    write(io, "\$", r.content, "\$")
    return nothing
end

#########################
#  Unified ~80-LOC Display Projection Trait
#########################

struct DisplayWeight
    coeff::ExactNum
    kernels::Vector{KernelAtom}
    cfields::Vector{CFieldAtom}
    tensors::Vector{TensorAtom}
end

struct DisplayExternalLeg
    leg_id::Int
    site::Int
    label::String
    branch_label::String
    fold::Int
end

struct DisplayEdge
    src_site::Int
    dst_site::Int
    name::Symbol
    component::Symbol
    role::LineRole.T
    momentum_label::String
    is_static::Bool
    fold::Int
end

struct DisplayVertex
    site::Int
    label::String
    tensors::Vector{TensorAtom}
end

struct DisplayChain
    label::String
    atoms::Vector{TensorAtom}
end

struct DisplayTerm
    index::Int
    sector_label::String
    component::Symbol
    weights::Vector{DisplayWeight}
    legs::Vector{DisplayExternalLeg}
    edges::Vector{DisplayEdge}
    vertices::Vector{DisplayVertex}
    trace_chains::Vector{DisplayChain}
    n_sites::Int
end

struct DisplayDocument
    title::String
    role_label::String
    is_formal::Bool
    summary::String
    terms::Vector{DisplayTerm}
end

#########################
#  Shared Math Format & Token Emitter
#########################

abstract type AbstractMathFormat end
struct PlainMath <: AbstractMathFormat end
struct LatexMath <: AbstractMathFormat end
struct TypstMath <: AbstractMathFormat end

const _GREEK_LATEX = Dict{Symbol,String}(
    :α => "\\alpha",
    :β => "\\beta",
    :γ => "\\gamma",
    :δ => "\\delta",
    :ε => "\\varepsilon",
    :ζ => "\\zeta",
    :η => "\\eta",
    :θ => "\\theta",
    :κ => "\\kappa",
    :λ => "\\lambda",
    :μ => "\\mu",
    :ν => "\\nu",
    :ξ => "\\xi",
    :π => "\\pi",
    :ρ => "\\rho",
    :σ => "\\sigma",
    :τ => "\\tau",
    :ϕ => "\\phi",
    :φ => "\\varphi",
    :χ => "\\chi",
    :ψ => "\\psi",
    :ω => "\\omega",
    :Γ => "\\Gamma",
    :Δ => "\\Delta",
    :Λ => "\\Lambda",
    :Π => "\\Pi",
    :Σ => "\\Sigma",
    :Ω => "\\Omega",
)

const _GREEK_TYPST = Dict{Symbol,String}(
    :α => "alpha",
    :β => "beta",
    :γ => "gamma",
    :δ => "delta",
    :ε => "epsilon",
    :ζ => "zeta",
    :η => "eta",
    :θ => "theta",
    :κ => "kappa",
    :λ => "lambda",
    :μ => "mu",
    :ν => "nu",
    :ξ => "xi",
    :π => "pi",
    :ρ => "rho",
    :σ => "sigma",
    :τ => "tau",
    :ϕ => "phi",
    :φ => "phi.alt",
    :χ => "chi",
    :ψ => "psi",
    :ω => "omega",
    :Γ => "Gamma",
    :Δ => "Delta",
    :Λ => "Lambda",
    :Π => "Pi",
    :Σ => "Sigma",
    :Ω => "Omega",
)

_emit_symbol(::PlainMath, s::Symbol)::String = string(s)
_emit_symbol(::LatexMath, s::Symbol)::String = get(_GREEK_LATEX, s, string(s))
_emit_symbol(::TypstMath, s::Symbol)::String = get(_GREEK_TYPST, s, string(s))

function _emit_component(::PlainMath, c::Symbol)::String
    c === :R && return "ᴿ"
    c === :A && return "ᴬ"
    c === :K && return "ᴷ"
    c === :M && return "ᴹ"
    c === :lesser && return "<"
    c === :greater && return ">"
    c === :formal && return "qq"
    return string(c)
end
function _emit_component(::LatexMath, c::Symbol)::String
    c === :R && return "R"
    c === :A && return "A"
    c === :K && return "K"
    c === :M && return "M"
    c === :lesser && return "<"
    c === :greater && return ">"
    c === :formal && return "qq"
    return string(c)
end
function _emit_component(::TypstMath, c::Symbol)::String
    return _emit_component(LatexMath(), c)
end

function _emit_branch_label(b::BranchId, is_fermion::Bool)::String
    if b.kind === BranchKind.Rotated
        lbl = if is_fermion
            b.slot == Int8(1) ? "1" : "2"
        else
            b.slot == Int8(1) ? "q" : "c"
        end
        return b.fold > Int16(1) ? string(lbl, "[f", Int(b.fold), "]") : lbl
    elseif b.kind === BranchKind.Contour
        s = b.slot > 0 ? "+" : "-"
        return b.fold > Int16(1) ? string(s, "[f", Int(b.fold), "]") : s
    elseif b.kind === BranchKind.Imaginary
        return "M"
    else
        return ""
    end
end

function _emit_momentum_label(flow::MomentumFlowData, edge_idx::Int)::String
    isempty(flow.edge_flows) && return ""
    edge_idx > length(flow.edge_flows) && return ""
    mom = flow.edge_flows[edge_idx].spatial
    parts = String[]
    for i in 1:length(mom)
        c = mom[i]
        iszero(c) && continue
        lbl = i <= length(flow.basis_labels) ? string(flow.basis_labels[i]) : "p$i"
        if c == 1
            push!(parts, isempty(parts) ? lbl : "+$lbl")
        elseif c == -1
            push!(parts, "-$lbl")
        else
            s = if isone(denominator(c))
                string(numerator(c))
            else
                "$(numerator(c))/$(denominator(c))"
            end
            push!(parts, (!isempty(parts) && c > 0) ? "+$s*$lbl" : "$s*$lbl")
        end
    end
    return isempty(parts) ? "0" : join(parts)
end

function _sector_label_from_weight(w::WeightExpr)::String
    vars_set = Set{Symbol}()
    for (_fk, c) in w.terms
        for mono in ExactCoefficients.poly_terms(c)
            for v in ExactCoefficients.variables(mono)
                push!(vars_set, Symbol(string(v)))
            end
        end
    end
    isempty(vars_set) && return "1"
    # Build canonical monomial label from first term
    for (_fk, c) in w.terms
        for mono in ExactCoefficients.poly_terms(c)
            vs = ExactCoefficients.variables(mono)
            isempty(vs) && continue
            parts = String[]
            for v in sort!(collect(vs); by=string)
                e = ExactCoefficients.max_exponent(mono, v)
                s = string(v)
                if e == 1
                    push!(parts, s)
                elseif isone(denominator(e))
                    push!(parts, string(s, "^", numerator(e)))
                else
                    push!(parts, string(s, "^(", e, ")"))
                end
            end
            return join(parts, "*")
        end
    end
    return "1"
end

function _emit_tensor_atom(fmt::AbstractMathFormat, t::TensorAtom)::String
    idxs = join(
        [_emit_symbol(fmt, idx.name) for idx in t.indices], fmt isa PlainMath ? "," : " "
    )
    sp = _emit_symbol(fmt, t.species)
    if fmt isa PlainMath
        return isempty(idxs) ? sp : string(sp, "(", idxs, ")")
    elseif fmt isa LatexMath
        return isempty(idxs) ? sp : string(sp, "_{", idxs, "}")
    else
        return isempty(idxs) ? sp : string(sp, "_(", idxs, ")")
    end
end

function _emit_edge(fmt::AbstractMathFormat, e::DisplayEdge)::String
    nm = _emit_symbol(fmt, e.name)
    cp = _emit_component(fmt, e.component)
    arg = if isempty(e.momentum_label)
        "($(e.src_site),$(e.dst_site))"
    else
        "($(e.momentum_label))"
    end
    fold_tag = e.fold > 1 ? "[f$(e.fold)]" : ""
    if fmt isa PlainMath
        return string(nm, cp, arg, fold_tag)
    elseif fmt isa LatexMath
        return string(nm, "^{", cp, "}", arg, fold_tag)
    else
        return string(nm, "^(", cp, ")", arg, fold_tag)
    end
end

function _emit_weight(fmt::AbstractMathFormat, w::DisplayWeight)::String
    c_str = string(w.coeff)
    parts = String[c_str]
    for k in w.kernels
        push!(parts, string(_emit_symbol(fmt, k.name), "(", k.coord, ")"))
    end
    for cf in w.cfields
        base = _emit_symbol(fmt, cf.family.name)
        push!(parts, cf.orientation === Orientation.Barred ? "bar($base)" : base)
    end
    for t in w.tensors
        push!(parts, _emit_tensor_atom(fmt, t))
    end
    return join(parts, fmt isa LatexMath ? " \\, " : " * ")
end

#########################
#  Projectors (`project_display`)
#########################

function _role_display_name(::Type{CorrelatorRole})::String
    return "Correlator"
end
function _role_display_name(::Type{PropagatorRole})::String
    return "Propagator"
end
function _role_display_name(::Type{SelfEnergyRole})::String
    return "SelfEnergy"
end
function _role_display_name(::Type{EffectiveActionRole})::String
    return "EffectiveAction (2PI)"
end
function _role_display_name(::Type{VertexRole})::String
    return "EffectiveVertex"
end
function _role_display_name(::Type{BetheSalpeterRole})::String
    return "BetheSalpeterKernel"
end
_role_display_name(::Type{R}) where {R<:AbstractDiagramRole} = string(nameof(R))

function _rep_display_name(::Type{CoordinateRep})::String
    return "Coordinate"
end
function _rep_display_name(::Type{MomentumRep})::String
    return "Momentum"
end
function _rep_display_name(::Type{WignerRep{O}}) where {O}
    return "Wigner(O=$O)"
end
function _rep_display_name(::Type{KineticRep})::String
    return "Kinetic"
end
_rep_display_name(::Type{R}) where {R<:AbstractDiagramRep} = string(nameof(R))

function project_display(
    d::DiagramExpr{Rep,Role}
)::DisplayDocument where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    terms_out = DisplayTerm[]
    sorted = sort!(collect(pairs(d.terms)); by=first)
    for (idx, (key, w)) in enumerate(sorted)
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = _two_point_component(g, Role)
        sec_lbl = _sector_label_from_weight(w)

        dweights = DisplayWeight[]
        for (fk, c) in w.terms
            iszero(c) && continue
            push!(dweights, DisplayWeight(c, fk.kernels, fk.cfields, fk.tensors))
        end

        dlegs = DisplayExternalLeg[]
        for l in g.legs
            bl = _emit_branch_label(l.field.branch, is_fermionic(l.field.family))
            lbl = string(l.field.family.name)
            push!(
                dlegs,
                DisplayExternalLeg(
                    Int(l.leg_id), Int(l.site), lbl, bl, Int(l.field.branch.fold)
                ),
            )
        end

        dedges = DisplayEdge[]
        for (ei, e) in enumerate(g.edges)
            ml = _emit_momentum_label(flow, ei)
            fl = max(Int(e.src_field.branch.fold), Int(e.dst_field.branch.fold))
            push!(
                dedges,
                DisplayEdge(
                    Int(e.src_site),
                    Int(e.dst_site),
                    e.spec.name,
                    e.spec.component,
                    e.spec.role,
                    ml,
                    e.spec.is_static,
                    fl,
                ),
            )
        end

        dverts = DisplayVertex[]
        for s in 1:Int(g.n_sites)
            ts = s == 1 ? g.skeleton.vertex_tensors : TensorAtom[]
            push!(dverts, DisplayVertex(s, "v$s", ts))
        end

        chains = DisplayChain[]
        if !isempty(g.skeleton.vertex_tensors) || !isempty(g.skeleton.edge_tensors)
            combined = vcat(g.skeleton.vertex_tensors, g.skeleton.edge_tensors)
            push!(chains, DisplayChain("Tr", combined))
        end

        push!(
            terms_out,
            DisplayTerm(
                idx, sec_lbl, comp, dweights, dlegs, dedges, dverts, chains, Int(g.n_sites)
            ),
        )
    end
    rname = _role_display_name(Role)
    repname = _rep_display_name(Rep)
    title = "$rname{$repname}"
    summary = "$(length(terms_out)) diagram$(length(terms_out) == 1 ? "" : "s")"
    return DisplayDocument(title, rname, !d.is_physical, summary, terms_out)
end

function project_display(W::ResummedPropagator)::DisplayDocument
    return DisplayDocument(
        "ResummedPropagator($(W.name))",
        "ResummedPropagator",
        false,
        "channel=:$(W.channel), bare=$(W.bare.name), subtract_bare=$(W.subtract_bare)",
        DisplayTerm[],
    )
end

#########################
#  Unified Math Rendering from `DisplayDocument`
#########################

function emit_math(io::IO, fmt::PlainMath, doc::DisplayDocument)::Nothing
    write(io, doc.title, " (", doc.summary, ")")
    if doc.is_formal
        write(io, " [formal; call physical_project(...)]")
    end
    isempty(doc.terms) && return nothing

    # Group terms by coupling sector
    sectors = Dict{String,Vector{DisplayTerm}}()
    sec_order = String[]
    for t in doc.terms
        if !haskey(sectors, t.sector_label)
            sectors[t.sector_label] = DisplayTerm[]
            push!(sec_order, t.sector_label)
        end
        push!(sectors[t.sector_label], t)
    end
    for s in sec_order
        write(io, "\n  Sector ", s, ":")
        for t in sectors[s]
            write(io, "\n    [", string(t.index), "] (", string(t.component), ") ")
            wstr = join([_emit_weight(fmt, w) for w in t.weights], " + ")
            estr = join([_emit_edge(fmt, e) for e in t.edges], " * ")
            write(io, wstr)
            isempty(estr) || write(io, " * ", estr)
            for ch in t.trace_chains
                tstr = join([_emit_tensor_atom(fmt, a) for a in ch.atoms], " ")
                write(io, " ", ch.label, "[", tstr, "]")
            end
        end
    end
    return nothing
end

function emit_math(io::IO, fmt::Union{LatexMath,TypstMath}, doc::DisplayDocument)::Nothing
    isempty(doc.terms) && (write(io, "0"); return nothing)
    sep = fmt isa LatexMath ? " + " : " + "
    mul = fmt isa LatexMath ? " \\, " : " "
    for (i, t) in enumerate(doc.terms)
        i > 1 && write(io, sep)
        wstr = join([_emit_weight(fmt, w) for w in t.weights], " + ")
        estr = join([_emit_edge(fmt, e) for e in t.edges], mul)
        write(io, "(", wstr, ")")
        isempty(estr) || write(io, mul, estr)
        for ch in t.trace_chains
            tstr = join([_emit_tensor_atom(fmt, a) for a in ch.atoms], mul)
            if fmt isa LatexMath
                write(io, " \\operatorname{", ch.label, "}\\left[", tstr, "\\right]")
            else
                write(io, " ", ch.label, "[", tstr, "]")
            end
        end
    end
    return nothing
end

function emit_math_string(fmt::AbstractMathFormat, doc::DisplayDocument)::String
    io = IOBuffer()
    emit_math(io, fmt, doc)
    return String(take!(io))
end

#########################
#  Shared Graph Exporters (`:svg`, `:tikz`, `:dot`)
#########################

function _filter_doc_terms(doc::DisplayDocument, comp::Symbol)::Vector{DisplayTerm}
    comp === :all && return doc.terms
    norm = _normalize_component_symbol(comp)
    return DisplayTerm[t for t in doc.terms if t.component === norm]
end

function _svg_edge_path(
    x1::Float64, y1::Float64, x2::Float64, y2::Float64, curve::Float64, role::LineRole.T
)::String
    mx = (x1 + x2) / 2
    my = (y1 + y2) / 2 + curve
    if role === LineRole.Kernel
        # Wavy sine-like SVG path for bilocal interaction kernel V(q)
        dx = x2 - x1
        dy = y2 - y1
        len = hypot(dx, dy)
        len < 1e-6 && return "M $x1 $y1 L $x2 $y2"
        nx, ny = -dy / len, dx / len
        nseg = 8
        parts = String["M $(round(x1; digits=1)) $(round(y1; digits=1))"]
        for k in 1:nseg
            t1 = (k - 0.5) / nseg
            t2 = k / nseg
            amp = isodd(k) ? 5.0 : -5.0
            cx = x1 + t1 * dx + amp * nx
            cy = y1 + t1 * dy + amp * ny + curve * 4 * t1 * (1 - t1)
            ex = x1 + t2 * dx
            ey = y1 + t2 * dy + curve * 4 * t2 * (1 - t2)
            push!(
                parts,
                "Q $(round(cx; digits=1)) $(round(cy; digits=1)) $(round(ex; digits=1)) $(round(ey; digits=1))",
            )
        end
        return join(parts, " ")
    end
    return "M $(round(x1; digits=1)) $(round(y1; digits=1)) Q $(round(mx; digits=1)) $(round(my; digits=1)) $(round(x2; digits=1)) $(round(y2; digits=1))"
end

function export_svg(
    doc::DisplayDocument;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::Symbol=:all,
    caption::String="",
)::String
    selected = _filter_doc_terms(doc, component)
    ncols = max(1, min(columns, max(1, length(selected))))
    nrows = max(1, cld(max(1, length(selected)), ncols))
    total_w = ncols * width
    total_h = nrows * height + (isempty(caption) ? 0 : 28)

    io = IOBuffer()
    println(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$total_w\" height=\"$total_h\" viewBox=\"0 0 $total_w $total_h\">",
    )
    println(io, "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>")
    if !isempty(caption)
        println(
            io,
            "  <text x=\"$(total_w ÷ 2)\" y=\"20\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"13\" fill=\"#222\">$caption</text>",
        )
    end
    y_off = isempty(caption) ? 0 : 28

    for (ti, t) in enumerate(selected)
        col = (ti - 1) % ncols
        row = (ti - 1) ÷ ncols
        ox = col * width
        oy = y_off + row * height
        println(io, "  <g transform=\"translate($ox,$oy)\">")
        println(
            io,
            "    <rect x=\"6\" y=\"6\" width=\"$(width - 12)\" height=\"$(height - 12)\" rx=\"6\" fill=\"#fafafa\" stroke=\"#ddd\"/>",
        )
        hdr = "[$(t.index)] $(t.component)  sector $(t.sector_label)"
        println(
            io,
            "    <text x=\"16\" y=\"24\" font-family=\"monospace\" font-size=\"11\" fill=\"#333\">$hdr</text>",
        )

        # Lay out vertex sites horizontally across the panel
        ns = max(1, t.n_sites)
        coords = Tuple{Float64,Float64}[
            (
                ns == 1 ? width / 2.0 : (70.0 + (s - 1) * (width - 140.0) / (ns - 1)),
                height / 2.0 + 10.0,
            ) for s in 1:ns
        ]

        # Open N-point external stubs
        for (li, leg) in enumerate(t.legs)
            vx, vy = coords[clamp(leg.site, 1, ns)]
            ang = pi + (li - 1) * pi / max(1, length(t.legs) - 1)
            ex = vx + 42.0 * cos(ang)
            ey = vy + 28.0 * sin(ang)
            println(
                io,
                "    <line x1=\"$(round(vx; digits=1))\" y1=\"$(round(vy; digits=1))\" x2=\"$(round(ex; digits=1))\" y2=\"$(round(ey; digits=1))\" stroke=\"#444\" stroke-width=\"1.5\"/>",
            )
            lbl = "$(leg.label)_$(leg.branch_label)"
            println(
                io,
                "    <text x=\"$(round(ex; digits=1))\" y=\"$(round(ey - 4; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#222\">$lbl</text>",
            )
        end

        # Propagator / kernel / disorder edges
        edge_counts = Dict{Tuple{Int,Int},Int}()
        for e in t.edges
            pair_key = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
            cnt = get(edge_counts, pair_key, 0)
            edge_counts[pair_key] = cnt + 1
            x1, y1 = coords[clamp(e.src_site, 1, ns)]
            x2, y2 = coords[clamp(e.dst_site, 1, ns)]
            stroke = if e.role === LineRole.Kernel
                "#1d4ed8"
            elseif e.role === LineRole.Disorder
                "#7c3aed"
            elseif e.role === LineRole.Full || e.role === LineRole.Resummed
                "#b91c1c"
            else
                "#111827"
            end
            dash = e.role === LineRole.Disorder ? " stroke-dasharray=\"5,4\"" : ""
            sw = (e.role === LineRole.Full || e.role === LineRole.Resummed) ? "3.0" : "1.8"

            if e.src_site == e.dst_site
                # Tadpole loop above vertex
                r = 22.0 + 8.0 * cnt
                cy = y1 - r
                println(
                    io,
                    "    <circle cx=\"$(round(x1; digits=1))\" cy=\"$(round(cy; digits=1))\" r=\"$r\" fill=\"none\" stroke=\"$stroke\" stroke-width=\"$sw\"$dash/>",
                )
                elbl = _emit_edge(PlainMath(), e)
                println(
                    io,
                    "    <text x=\"$(round(x1; digits=1))\" y=\"$(round(cy - r - 4; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"$stroke\">$elbl</text>",
                )
            else
                curve = if cnt == 0
                    0.0
                else
                    (isodd(cnt) ? 28.0 * ((cnt + 1) ÷ 2) : -28.0 * (cnt ÷ 2))
                end
                dpath = _svg_edge_path(x1, y1, x2, y2, curve, e.role)
                println(
                    io,
                    "    <path d=\"$dpath\" fill=\"none\" stroke=\"$stroke\" stroke-width=\"$sw\"$dash/>",
                )
                if e.role === LineRole.Full || e.role === LineRole.Resummed
                    # Inner white line for double-line dressed/resummed visual
                    println(
                        io,
                        "    <path d=\"$dpath\" fill=\"none\" stroke=\"#fafafa\" stroke-width=\"1.0\"/>",
                    )
                end
                lx = (x1 + x2) / 2
                ly = (y1 + y2) / 2 + curve * 0.65 - 4.0
                elbl = _emit_edge(PlainMath(), e)
                println(
                    io,
                    "    <text x=\"$(round(lx; digits=1))\" y=\"$(round(ly; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"$stroke\">$elbl</text>",
                )
            end
        end

        # Vertices & tensor labels
        for v in t.vertices
            vx, vy = coords[clamp(v.site, 1, ns)]
            println(
                io,
                "    <circle cx=\"$(round(vx; digits=1))\" cy=\"$(round(vy; digits=1))\" r=\"4.5\" fill=\"#111827\"/>",
            )
            if !isempty(v.tensors)
                tlbl = join([_emit_tensor_atom(PlainMath(), a) for a in v.tensors], " ")
                println(
                    io,
                    "    <text x=\"$(round(vx; digits=1))\" y=\"$(round(vy + 18; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#0f766e\">$tlbl</text>",
                )
            end
        end
        println(io, "  </g>")
    end
    println(io, "</svg>")
    return String(take!(io))
end

function export_tikz(
    doc::DisplayDocument;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
)::String
    selected = _filter_doc_terms(doc, component)
    io = IOBuffer()
    if standalone
        println(io, "\\documentclass[tikz,border=4pt]{standalone}")
        println(io, "\\usepackage[compat=1.1.0]{tikz-feynman}")
        println(io, "\\begin{document}")
    end
    println(io, "\\begin{tikzpicture}")
    println(io, "  \\begin{feynman}")
    for t in selected
        println(io, "    % Diagram [$(t.index)] ($(t.component)) sector $(t.sector_label)")
        for leg in t.legs
            println(
                io,
                "    \\vertex (ext$(t.index)_$(leg.leg_id)) {\$$(leg.label)_{$(leg.branch_label)}\$};",
            )
        end
        for s in 1:t.n_sites
            println(io, "    \\vertex (v$(t.index)_$s);")
        end
        println(io, "    \\diagram* {")
        for leg in t.legs
            println(io, "      (ext$(t.index)_$(leg.leg_id)) -- (v$(t.index)_$(leg.site)),")
        end
        for e in t.edges
            style = if e.role === LineRole.Kernel
                boson_style
            elseif e.role === LineRole.Disorder
                "scalar"
            elseif e.role === LineRole.Full || e.role === LineRole.Resummed
                "double"
            else
                "fermion"
            end
            elbl = _emit_edge(LatexMath(), e)
            println(
                io,
                "      (v$(t.index)_$(e.src_site)) -- [$style, edge label={\$$elbl\$}] (v$(t.index)_$(e.dst_site)),",
            )
        end
        println(io, "    };")
    end
    println(io, "  \\end{feynman}")
    isempty(caption) || println(io, "  % $caption")
    println(io, "\\end{tikzpicture}")
    standalone && println(io, "\\end{document}")
    return String(take!(io))
end

function export_dot(
    doc::DisplayDocument;
    graph_name::String="FeynmanDiagram",
    component::Symbol=:all,
    caption::String="",
)::String
    selected = _filter_doc_terms(doc, component)
    io = IOBuffer()
    println(io, "digraph $graph_name {")
    isempty(caption) || println(io, "  label=\"$caption\";")
    for t in selected
        println(io, "  subgraph cluster_$(t.index) {")
        println(io, "    label=\"[$(t.index)] $(t.component) sector $(t.sector_label)\";")
        for leg in t.legs
            println(
                io,
                "    ext_$(t.index)_$(leg.leg_id) [shape=none, label=\"$(leg.label)_$(leg.branch_label)\"];",
            )
            println(
                io,
                "    ext_$(t.index)_$(leg.leg_id) -> v_$(t.index)_$(leg.site) [arrowhead=none];",
            )
        end
        for e in t.edges
            elbl = _emit_edge(PlainMath(), e)
            style = if e.role === LineRole.Disorder
                ", style=dashed"
            else
                (e.role === LineRole.Kernel ? ", style=dotted" : "")
            end
            println(
                io,
                "    v_$(t.index)_$(e.src_site) -> v_$(t.index)_$(e.dst_site) [label=\"$elbl\"$style];",
            )
        end
        println(io, "  }")
    end
    println(io, "}")
    return String(take!(io))
end

#########################
#  Unified `Base.show`, `latex_string`, `typst_string` & `render` on CAS Types
#########################

function Base.show(io::IO, d::DiagramExpr)
    doc = project_display(d)
    write(io, doc.title, "(", doc.summary)
    doc.is_formal && write(io, ", formal")
    write(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", d::DiagramExpr)
    emit_math(io, PlainMath(), project_display(d))
    return nothing
end

function Base.show(io::IO, ::MIME"text/latex", d::DiagramExpr)
    write(io, "\$")
    emit_math(io, LatexMath(), project_display(d))
    write(io, "\$")
    return nothing
end

function Base.show(io::IO, ::MIME"text/html", d::DiagramExpr)
    write(io, export_svg(project_display(d)))
    return nothing
end

function latex_string(d::DiagramExpr)::String
    return emit_math_string(LatexMath(), project_display(d))
end
function typst_string(d::DiagramExpr)::String
    return emit_math_string(TypstMath(), project_display(d))
end
function write_latex(io::IO, d::DiagramExpr)::Nothing
    emit_math(io, LatexMath(), project_display(d))
    return nothing
end
function write_typst(io::IO, d::DiagramExpr)::Nothing
    emit_math(io, TypstMath(), project_display(d))
    return nothing
end

function to_svg(
    d::DiagramExpr;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::Symbol=:all,
    caption::String="",
)::String
    return export_svg(project_display(d); width, height, columns, component, caption)
end

function to_tikz(
    d::DiagramExpr;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
)::String
    return export_tikz(project_display(d); standalone, component, caption, boson_style)
end

function to_dot(
    d::DiagramExpr;
    graph_name::String="FeynmanDiagram",
    component::Symbol=:all,
    caption::String="",
)::String
    return export_dot(project_display(d); graph_name, component, caption)
end

function Base.show(io::IO, W::ResummedPropagator)
    doc = project_display(W)
    write(io, doc.title, "(", doc.summary, ")")
    return nothing
end

function Base.show(io::IO, p::CompiledPlan)
    write(
        io,
        "CompiledPlan(ext=",
        string(p.ext_vars),
        ", loops=",
        string(p.loop_vars),
        ", params=",
        string(p.param_vars),
        ", terms=",
        string(length(p.terms)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, c::CompiledCollision)
    write(
        io,
        "CompiledCollision(grid_points=",
        string(length(c.grid)),
        ", terms=",
        string(length(c.terms)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, c::CompiledContourSelfEnergy)
    write(
        io,
        "CompiledContourSelfEnergy(hf=",
        string(length(c.hf_diagrams)),
        ", corr=",
        string(length(c.corr_diagrams)),
        ", params=",
        string(c.param_vars),
        ")",
    )
    return nothing
end
