############################################################
# Feynman Diagram Visualization (TikZ-Feynman, DOT, SVG)
############################################################

struct _DiagramVertex
    id::Int
    pos_index::Int8
    label::String
    is_external::Bool
    external_kind::Int8 # -1 = out, 0 = bulk, 1 = in
end

struct _DiagramEdge
    source::Int
    target::Int
    stats::FieldStatistics.T
    field_name::String
    component::String
    momentum::String
    multiplicity_index::Int
    multiplicity_total::Int
    self_conjugate::Bool
    anomalous_kind::PairingKind.T
end

struct _DiagramGraph
    vertices::Vector{_DiagramVertex}
    edges::Vector{_DiagramEdge}
    caption::String
end

const _RAW_EDGE_TUPLE = Tuple{
    Position,Position,FieldStatistics.T,String,String,String,Bool,PairingKind.T
}

const _TOPOLOGY_DICT =
    AbstractDict{FixedVector{E2,Int},V} where {E2,V<:AbstractVector{<:Diagram}}

const _EXPORTABLE_DIAGRAM = Union{
    Contraction,
    Edge,
    Diagram,
    Pair{<:Diagram,<:Number},
    TwoPIDiagram,
    Pair{<:TwoPIDiagram,<:Number},
    Diagrams,
    TwoPIEffectiveAction,
    AbstractVector{<:Diagram},
    _TOPOLOGY_DICT,
}

@inline function _edge_anomalous_kind(out::Field, in::Field)::PairingKind.T
    is_self_conjugate(out) && return PairingKind.Normal
    if is_unbarred(out) && is_unbarred(in)
        return PairingKind.Anomalous
    elseif is_barred(out) && is_barred(in)
        return PairingKind.AnomalousBar
    end
    return PairingKind.Normal
end

function _propagator_component_label(pt::PropagatorType.T)::String
    if pt === PropagatorType.Retarded
        return "R"
    elseif pt === PropagatorType.Advanced
        return "A"
    elseif pt === PropagatorType.Keldysh
        return "K"
    else
        return "S"
    end
end

function _contraction_component_label(c::Contraction)::String
    if _nambu_structural_zero(c)
        if is_bosonic(c.out)
            return "qq"
        end
        k_out = keldysh_index(c.out) === One ? "1" : "2"
        k_in = keldysh_index(c.in) === One ? "1" : "2"
        return string(k_out, k_in)
    end
    return _propagator_component_label(_nambu_propagator_type(c))
end

function _position_label(p::Position)::String
    is_in(p) && return "in"
    is_out(p) && return "out"
    return string("v", Int(index(p)))
end

function _position_external_kind(p::Position)::Int8
    is_out(p) && return Int8(-1)
    is_in(p) && return Int8(1)
    return Int8(0)
end

function _position_sort_key(p::Position)::Tuple{Int,Int}
    is_in(p) && return (0, 0)
    is_out(p) && return (2, 0)
    return (1, Int(index(p)))
end

function _format_coefficient(c::Number)::String
    if c isa Complex
        re_part = real(c)
        im_part = imag(c)
        if iszero(im_part)
            return string(re_part)
        elseif iszero(re_part)
            return string(im_part, "i")
        else
            return string(c)
        end
    end
    return string(c)
end

function _raw_edge(e::Edge)::_RAW_EDGE_TUPLE
    src = position(e.in)
    dst = position(e.out)
    stats = field_statistics(field_family(e.out))
    fname = string(name(e.out))
    comp = _propagator_component_label(propagator_type(e))
    self_conj = is_self_conjugate(e.out)
    anom = _edge_anomalous_kind(e.out, e.in)
    return (src, dst, stats, fname, comp, "", self_conj, anom)
end

function _raw_edge(c::Contraction)::_RAW_EDGE_TUPLE
    src = position(c.in)
    dst = position(c.out)
    stats = field_statistics(field_family(c.out))
    fname = string(name(c.out))
    comp = _contraction_component_label(c)
    self_conj = is_self_conjugate(c.out)
    anom = _edge_anomalous_kind(c.out, c.in)
    return (src, dst, stats, fname, comp, "", self_conj, anom)
end

function _build_diagram_graph(
    raw_edges::Vector{_RAW_EDGE_TUPLE}, caption::String
)::_DiagramGraph
    pos_set = Position[]
    for (src, dst, _, _, _, _, _, _) in raw_edges
        src in pos_set || push!(pos_set, src)
        dst in pos_set || push!(pos_set, dst)
    end
    sort!(pos_set; by=_position_sort_key)

    pos_to_id = Dict{Int8,Int}()
    vertices = _DiagramVertex[]
    sizehint!(vertices, length(pos_set))
    for (id, p) in enumerate(pos_set)
        pos_to_id[index(p)] = id
        kind = _position_external_kind(p)
        push!(
            vertices,
            _DiagramVertex(id, index(p), _position_label(p), kind != Int8(0), kind),
        )
    end

    pair_totals = Dict{Tuple{Int,Int},Int}()
    for (src, dst, _, _, _, _, _, _) in raw_edges
        u = pos_to_id[index(src)]
        v = pos_to_id[index(dst)]
        key = u <= v ? (u, v) : (v, u)
        pair_totals[key] = get(pair_totals, key, 0) + 1
    end

    pair_seen = Dict{Tuple{Int,Int},Int}()
    edges = _DiagramEdge[]
    sizehint!(edges, length(raw_edges))
    for (src, dst, stats, fname, comp, mom, self_conj, anom) in raw_edges
        u = pos_to_id[index(src)]
        v = pos_to_id[index(dst)]
        key = u <= v ? (u, v) : (v, u)
        idx = get(pair_seen, key, 0) + 1
        pair_seen[key] = idx
        total = pair_totals[key]
        push!(
            edges, _DiagramEdge(u, v, stats, fname, comp, mom, idx, total, self_conj, anom)
        )
    end

    return _DiagramGraph(vertices, edges, caption)
end

function _extract_graphs(c::Contraction; caption::String="")::Vector{_DiagramGraph}
    return _DiagramGraph[_build_diagram_graph(_RAW_EDGE_TUPLE[_raw_edge(c)], caption)]
end

function _extract_graphs(e::Edge; caption::String="")::Vector{_DiagramGraph}
    return _DiagramGraph[_build_diagram_graph(_RAW_EDGE_TUPLE[_raw_edge(e)], caption)]
end

function _extract_graphs(d::Diagram; caption::String="")::Vector{_DiagramGraph}
    raw = _RAW_EDGE_TUPLE[_raw_edge(e) for e in contractions(d)]
    return _DiagramGraph[_build_diagram_graph(raw, caption)]
end

function _extract_graphs(
    pair::Pair{<:Diagram,<:Number}; caption::String=""
)::Vector{_DiagramGraph}
    d, coeff = pair
    cap = isempty(caption) ? string("coeff = ", _format_coefficient(coeff)) : caption
    return _extract_graphs(d; caption=cap)
end

function _extract_graphs(d::TwoPIDiagram; caption::String="")::Vector{_DiagramGraph}
    raw = _RAW_EDGE_TUPLE[_raw_edge(c) for c in twopi_contractions(d)]
    return _DiagramGraph[_build_diagram_graph(raw, caption)]
end

function _extract_graphs(
    pair::Pair{<:TwoPIDiagram,<:Number}; caption::String=""
)::Vector{_DiagramGraph}
    d, coeff = pair
    cap = isempty(caption) ? string("coeff = ", _format_coefficient(coeff)) : caption
    return _extract_graphs(d; caption=cap)
end

function _extract_graphs(
    ds::Diagrams; caption::String="", prefix::String=""
)::Vector{_DiagramGraph}
    entries = collect(ds.diagrams)
    sort_keys = String[repr(p.first) for p in entries]
    perm = sortperm(sort_keys)
    graphs = _DiagramGraph[]
    sizehint!(graphs, length(entries))
    for (idx, pos) in enumerate(perm)
        d, coeff = entries[pos]
        base_cap = string("coeff = ", _format_coefficient(coeff))
        cap = if !isempty(caption)
            string(caption, " [", idx, "]: ", base_cap)
        elseif !isempty(prefix)
            string(prefix, " [", idx, "]: ", base_cap)
        else
            base_cap
        end
        raw = _RAW_EDGE_TUPLE[_raw_edge(e) for e in contractions(d)]
        push!(graphs, _build_diagram_graph(raw, cap))
    end
    return graphs
end

function _extract_graphs(
    ds::AbstractVector{<:Diagram}; caption::String=""
)::Vector{_DiagramGraph}
    graphs = _DiagramGraph[]
    sizehint!(graphs, length(ds))
    for (idx, d) in enumerate(ds)
        cap = isempty(caption) ? string("diagram ", idx) : string(caption, " [", idx, "]")
        raw = _RAW_EDGE_TUPLE[_raw_edge(e) for e in contractions(d)]
        push!(graphs, _build_diagram_graph(raw, cap))
    end
    return graphs
end

function _extract_graphs(
    topo_map::AbstractDict{FixedVector{E2,Int},<:AbstractVector{<:Diagram}};
    caption::String="",
)::Vector{_DiagramGraph} where {E2}
    keys_sorted = sort!(collect(keys(topo_map)); by=Tuple)
    graphs = _DiagramGraph[]
    for topo in keys_sorted
        diags = topo_map[topo]
        topo_str = string("topology ", Tuple(topo))
        for (idx, d) in enumerate(diags)
            cap = if isempty(caption)
                string(topo_str, " [", idx, "]")
            else
                string(caption, " ", topo_str, " [", idx, "]")
            end
            raw = _RAW_EDGE_TUPLE[_raw_edge(e) for e in contractions(d)]
            push!(graphs, _build_diagram_graph(raw, cap))
        end
    end
    return graphs
end

function _extract_component_graphs(
    obj::Union{DressedPropagator,SelfEnergy}, component::Symbol, caption::String
)::Vector{_DiagramGraph}
    graphs = _DiagramGraph[]
    if component === :all || component === :retarded
        append!(graphs, _extract_graphs(obj.retarded; caption=caption, prefix="R"))
    end
    if component === :all || component === :advanced
        append!(graphs, _extract_graphs(obj.advanced; caption=caption, prefix="A"))
    end
    if component === :all || component === :keldysh
        append!(graphs, _extract_graphs(obj.keldysh; caption=caption, prefix="K"))
    end
    if !(component in (:all, :retarded, :advanced, :keldysh))
        throw(
            ArgumentError(
                "component must be :all, :retarded, :advanced, or :keldysh, got :$component"
            ),
        )
    end
    return graphs
end

function _extract_graphs(Γ::TwoPIEffectiveAction; caption::String="")::Vector{_DiagramGraph}
    entries = collect(Γ.diagrams)
    sort_keys = String[repr(p.first) for p in entries]
    perm = sortperm(sort_keys)
    graphs = _DiagramGraph[]
    sizehint!(graphs, length(entries))
    for (idx, pos) in enumerate(perm)
        d, coeff = entries[pos]
        base_cap = string("Γ2 [", idx, "]: coeff = ", _format_coefficient(coeff))
        cap = isempty(caption) ? base_cap : string(caption, " ", base_cap)
        raw = _RAW_EDGE_TUPLE[_raw_edge(c) for c in twopi_contractions(d)]
        push!(graphs, _build_diagram_graph(raw, cap))
    end
    return graphs
end

############################################################
# Deterministic 2D Vertex Layout in [0, 1] x [0, 1]
############################################################

function _layout_vertices(vertices::Vector{_DiagramVertex})::Vector{Tuple{Float64,Float64}}
    n = length(vertices)
    coords = Vector{Tuple{Float64,Float64}}(undef, n)
    n == 0 && return coords

    bulk_ids = Int[]
    has_ext = false
    for v in vertices
        if v.is_external
            has_ext = true
        else
            push!(bulk_ids, v.id)
        end
    end

    if has_ext
        for v in vertices
            if v.external_kind == Int8(1)
                coords[v.id] = (0.08, 0.50)
            elseif v.external_kind == Int8(-1)
                coords[v.id] = (0.92, 0.50)
            end
        end
        nb = length(bulk_ids)
        if nb == 1
            coords[bulk_ids[1]] = (0.50, 0.50)
        elseif nb == 2
            coords[bulk_ids[1]] = (0.35, 0.50)
            coords[bulk_ids[2]] = (0.65, 0.50)
        elseif nb > 2
            for (k, vid) in enumerate(bulk_ids)
                θ = π - 2π * (k - 1) / nb
                coords[vid] = (0.50 + 0.24 * cos(θ), 0.50 + 0.28 * sin(θ))
            end
        end
    else
        if n == 1
            coords[1] = (0.50, 0.50)
        elseif n == 2
            coords[1] = (0.28, 0.50)
            coords[2] = (0.72, 0.50)
        else
            for (k, v) in enumerate(vertices)
                θ = π - 2π * (k - 1) / n
                coords[v.id] = (0.50 + 0.30 * cos(θ), 0.50 + 0.30 * sin(θ))
            end
        end
    end
    return coords
end

const _LATEX_GREEK_CHARS = Dict{Char,String}(
    'α' => "\\alpha",
    'β' => "\\beta",
    'γ' => "\\gamma",
    'δ' => "\\delta",
    'ϵ' => "\\epsilon",
    'ε' => "\\varepsilon",
    'ζ' => "\\zeta",
    'η' => "\\eta",
    'θ' => "\\theta",
    'ϑ' => "\\vartheta",
    'ι' => "\\iota",
    'κ' => "\\kappa",
    'λ' => "\\lambda",
    'μ' => "\\mu",
    'ν' => "\\nu",
    'ξ' => "\\xi",
    'π' => "\\pi",
    'ϖ' => "\\varpi",
    'ρ' => "\\rho",
    'ϱ' => "\\varrho",
    'σ' => "\\sigma",
    'ς' => "\\varsigma",
    'τ' => "\\tau",
    'υ' => "\\upsilon",
    'ϕ' => "\\phi",
    'φ' => "\\varphi",
    'χ' => "\\chi",
    'ψ' => "\\psi",
    'ω' => "\\omega",
    'Γ' => "\\Gamma",
    'Δ' => "\\Delta",
    'Θ' => "\\Theta",
    'Λ' => "\\Lambda",
    'Ξ' => "\\Xi",
    'Π' => "\\Pi",
    'Σ' => "\\Sigma",
    'Υ' => "\\Upsilon",
    'Φ' => "\\Phi",
    'Ψ' => "\\Psi",
    'Ω' => "\\Omega",
)

const _LATEX_SUBSCRIPT_DIGITS = Dict{Char,Char}(
    '₀' => '0',
    '₁' => '1',
    '₂' => '2',
    '₃' => '3',
    '₄' => '4',
    '₅' => '5',
    '₆' => '6',
    '₇' => '7',
    '₈' => '8',
    '₉' => '9',
)

function _write_escaped_latex_char(io::IO, ch::Char)
    if ch == '\\'
        print(io, "\\textbackslash{}")
    elseif ch == '{'
        print(io, "\\{")
    elseif ch == '}'
        print(io, "\\}")
    elseif ch == '#'
        print(io, "\\#")
    elseif ch == '$'
        print(io, "\\\$")
    elseif ch == '%'
        print(io, "\\%")
    elseif ch == '&'
        print(io, "\\&")
    elseif ch == '_'
        print(io, "\\_")
    elseif ch == '^'
        print(io, "\\textasciicircum{}")
    elseif ch == '~'
        print(io, "\\textasciitilde{}")
    else
        print(io, ch)
    end
    return nothing
end

function _escape_latex_text(s::String)::String
    io = IOBuffer()
    for ch in s
        _write_escaped_latex_char(io, ch)
    end
    return String(take!(io))
end

function _format_latex_field_name(s::String)::String
    io = IOBuffer()
    text_buf = IOBuffer()
    has_text = false
    for ch in s
        greek = get(_LATEX_GREEK_CHARS, ch, "")
        if !isempty(greek)
            if has_text
                print(io, "\\mathrm{", String(take!(text_buf)), "}")
                has_text = false
            end
            print(io, greek)
        else
            _write_escaped_latex_char(text_buf, ch)
            has_text = true
        end
    end
    if has_text
        print(io, "\\mathrm{", String(take!(text_buf)), "}")
    end
    return String(take!(io))
end

function _format_latex_momentum(s::String)::String
    io = IOBuffer()
    in_sub = false
    for ch in s
        digit = get(_LATEX_SUBSCRIPT_DIGITS, ch, '\0')
        if digit != '\0'
            if !in_sub
                print(io, "_{")
                in_sub = true
            end
            print(io, digit)
        else
            if in_sub
                print(io, "}")
                in_sub = false
            end
            greek = get(_LATEX_GREEK_CHARS, ch, "")
            if !isempty(greek)
                print(io, greek)
            else
                _write_escaped_latex_char(io, ch)
            end
        end
    end
    if in_sub
        print(io, "}")
    end
    return String(take!(io))
end

function _edge_plain_label(e::_DiagramEdge)::String
    base = if e.anomalous_kind === PairingKind.Anomalous
        string("F_", e.field_name, "^", e.component)
    elseif e.anomalous_kind === PairingKind.AnomalousBar
        string("F̄_", e.field_name, "^", e.component)
    else
        string(e.field_name, "^", e.component)
    end
    return isempty(e.momentum) ? base : string(base, "(", e.momentum, ")")
end

function _edge_latex_label(e::_DiagramEdge)::String
    sym = if e.anomalous_kind === PairingKind.Anomalous
        "F"
    elseif e.anomalous_kind === PairingKind.AnomalousBar
        "\\bar{F}"
    else
        "G"
    end
    field_tex = _format_latex_field_name(e.field_name)
    base = string(sym, "^{", e.component, "}_{", field_tex, "}")
    isempty(e.momentum) && return base
    return string(base, "(", _format_latex_momentum(e.momentum), ")")
end

function _round2(x::Float64)::String
    return string(round(x; digits=2))
end

############################################################
# TikZ-Feynman Export
############################################################

function _tikz_edge_style(e::_DiagramEdge, boson_style::String)::String
    if e.stats === FieldStatistics.Fermionic
        return e.self_conjugate ? "plain" : "fermion"
    end
    e.self_conjugate && return boson_style
    if boson_style == "boson"
        return "charged boson"
    elseif boson_style == "scalar"
        return "charged scalar"
    elseif startswith(boson_style, "charged ") || occursin("with arrow", boson_style)
        return boson_style
    else
        return string(boson_style, ", with arrow=0.5")
    end
end

function _render_tikz_graph(
    g::_DiagramGraph;
    scale_x::Float64=5.0,
    scale_y::Float64=3.2,
    boson_style::String="boson",
)::String
    coords = _layout_vertices(g.vertices)
    io = IOBuffer()
    println(io, "\\begin{tikzpicture}")
    println(io, "  \\begin{feynman}")
    for v in g.vertices
        x, y = coords[v.id]
        tx = _round2(x * scale_x)
        ty = _round2((1.0 - y) * scale_y)
        node_label = if v.is_external
            string("\$\\mathrm{", v.label, "}\$")
        else
            string("\$", v.label, "\$")
        end
        println(
            io, "    \\vertex (", v.label, ") at (", tx, ", ", ty, ") {", node_label, "};"
        )
    end
    println(io, "    \\diagram* {")
    for e in g.edges
        src_lbl = g.vertices[e.source].label
        dst_lbl = g.vertices[e.target].label
        style = _tikz_edge_style(e, boson_style)
        opts = String[style]
        if e.source == e.target
            base_angle = 90 + (e.multiplicity_index - 1) * 75
            in_ang = mod(base_angle - 35, 360)
            out_ang = mod(base_angle + 35, 360)
            push!(opts, string("loop, min distance=1.2cm, in=", in_ang, ", out=", out_ang))
        elseif e.multiplicity_total > 1
            dir_sign = e.source <= e.target ? 1.0 : -1.0
            offset = dir_sign * (e.multiplicity_index - (e.multiplicity_total + 1) / 2.0)
            if abs(offset) > 1e-9
                angle = round(Int, min(65.0, 28.0 * abs(offset)))
                dir = offset > 0 ? "bend left" : "bend right"
                push!(opts, string(dir, "=", angle))
            end
        end
        push!(opts, string("edge label={\$", _edge_latex_label(e), "\$}"))
        println(io, "      (", src_lbl, ") -- [", join(opts, ", "), "] (", dst_lbl, "),")
    end
    println(io, "    };")
    println(io, "  \\end{feynman}")
    if !isempty(g.caption)
        cx = _round2(0.5 * scale_x)
        println(
            io,
            "  \\node[font=\\footnotesize] at (",
            cx,
            ", -0.60) {",
            _escape_latex_text(g.caption),
            "};",
        )
    end
    print(io, "\\end{tikzpicture}")
    return String(take!(io))
end

function _render_tikz_graphs(
    graphs::Vector{_DiagramGraph}; standalone::Bool=false, boson_style::String="boson"
)::String
    body = if isempty(graphs)
        "% empty diagram collection"
    else
        join([_render_tikz_graph(g; boson_style=boson_style) for g in graphs], "\n\\quad\n")
    end
    if standalone
        io = IOBuffer()
        println(io, "\\documentclass[border=4pt]{standalone}")
        println(io, "\\usepackage[compat=1.1.0]{tikz-feynman}")
        println(io, "\\begin{document}")
        println(io, body)
        print(io, "\\end{document}")
        return String(take!(io))
    end
    return body
end

"""
    to_tikz(obj; standalone=false, component=:all, caption="", boson_style="boson") -> String

Export a Feynman diagram or diagram collection (`Contraction`, `Edge`, `Diagram`,
`Diagrams`, `TwoPIDiagram`, `TwoPIEffectiveAction`, `DressedPropagator`, `SelfEnergy`, or
the output of `topologies`) as a `tikz-feynman` LaTeX string.

Non-self-conjugate fields carry orientation arrows (`"fermion"` for Dirac fermions and
directed `"charged boson"` / `"charged scalar"` for complex bosons), while self-conjugate
real fields omit orientation arrows (`"plain"` for Majorana fermions and `boson_style` for
real bosons). Multi-edges are curved automatically and self-loops are rendered as tadpole
loops. Set `standalone=true` to wrap the output in a compilable `standalone` LaTeX document
(targeting `lualatex`, as required by `tikz-feynman`).
"""
function to_tikz(
    obj::_EXPORTABLE_DIAGRAM;
    standalone::Bool=false,
    caption::String="",
    boson_style::String="boson",
)::String
    graphs = _extract_graphs(obj; caption=caption)
    return _render_tikz_graphs(graphs; standalone=standalone, boson_style=boson_style)
end

function to_tikz(
    obj::Union{DressedPropagator,SelfEnergy};
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
)::String
    graphs = _extract_component_graphs(obj, component, caption)
    return _render_tikz_graphs(graphs; standalone=standalone, boson_style=boson_style)
end

############################################################
# Graphviz DOT Export
############################################################

function _escape_dot(s::String)::String
    return replace(replace(s, "\\" => "\\\\"), "\"" => "\\\"")
end

function _write_dot_body(io::IO, g::_DiagramGraph, id_prefix::String, indent::String)
    for v in g.vertices
        nid = string(id_prefix, v.label)
        if v.is_external
            println(
                io, indent, nid, " [label=\"", _escape_dot(v.label), "\", shape=plaintext];"
            )
        else
            println(
                io,
                indent,
                nid,
                " [label=\"",
                _escape_dot(v.label),
                "\", shape=circle, style=filled, fillcolor=\"#1f2937\", fontcolor=\"white\", width=0.35, fixedsize=true];",
            )
        end
    end
    for e in g.edges
        src = string(id_prefix, g.vertices[e.source].label)
        dst = string(id_prefix, g.vertices[e.target].label)
        lbl = _escape_dot(_edge_plain_label(e))
        arrowhead = e.self_conjugate ? "none" : "normal"
        if e.stats === FieldStatistics.Fermionic
            println(
                io,
                indent,
                src,
                " -> ",
                dst,
                " [label=\"",
                lbl,
                "\", style=solid, color=\"#111827\", arrowhead=",
                arrowhead,
                "];",
            )
        else
            println(
                io,
                indent,
                src,
                " -> ",
                dst,
                " [label=\"",
                lbl,
                "\", style=dashed, color=\"#2563eb\", arrowhead=",
                arrowhead,
                "];",
            )
        end
    end
    return nothing
end

function _render_dot_graphs(
    graphs::Vector{_DiagramGraph}; graph_name::String="FeynmanDiagram"
)::String
    io = IOBuffer()
    println(io, "digraph \"", _escape_dot(graph_name), "\" {")
    println(io, "  rankdir=LR;")
    if length(graphs) == 1
        g = graphs[1]
        if !isempty(g.caption)
            println(io, "  label=\"", _escape_dot(g.caption), "\";")
            println(io, "  labelloc=\"b\";")
        end
        _write_dot_body(io, g, "", "  ")
    else
        for (idx, g) in enumerate(graphs)
            println(io, "  subgraph cluster_", idx, " {")
            if !isempty(g.caption)
                println(io, "    label=\"", _escape_dot(g.caption), "\";")
                println(io, "    labelloc=\"b\";")
            end
            _write_dot_body(io, g, string("d", idx, "_"), "    ")
            println(io, "  }")
        end
    end
    print(io, "}")
    return String(take!(io))
end

"""
    to_dot(obj; graph_name="FeynmanDiagram", component=:all, caption="") -> String

Export a Feynman diagram or diagram collection as a Graphviz DOT `digraph` string with
labeled vertices, distinct bosonic/fermionic edge styles, and symmetry-factor captions.
"""
function to_dot(
    obj::_EXPORTABLE_DIAGRAM; graph_name::String="FeynmanDiagram", caption::String=""
)::String
    graphs = _extract_graphs(obj; caption=caption)
    return _render_dot_graphs(graphs; graph_name=graph_name)
end

function to_dot(
    obj::Union{DressedPropagator,SelfEnergy};
    graph_name::String="FeynmanDiagram",
    component::Symbol=:all,
    caption::String="",
)::String
    graphs = _extract_component_graphs(obj, component, caption)
    return _render_dot_graphs(graphs; graph_name=graph_name)
end

############################################################
# Standalone Zero-Dependency SVG Export
############################################################

function _escape_xml(s::String)::String
    s = replace(s, "&" => "&amp;")
    s = replace(s, "<" => "&lt;")
    s = replace(s, ">" => "&gt;")
    s = replace(s, "\"" => "&quot;")
    s = replace(s, "'" => "&apos;")
    return s
end

function _svg_arrow_polygon(
    mx::Float64, my::Float64, dx::Float64, dy::Float64, color::String
)::String
    len = hypot(dx, dy)
    len < 1e-9 && return ""
    ux = dx / len
    uy = dy / len
    px = -uy
    py = ux
    tip_x = mx + 5.0 * ux
    tip_y = my + 5.0 * uy
    b1_x = mx - 4.0 * ux + 3.5 * px
    b1_y = my - 4.0 * uy + 3.5 * py
    b2_x = mx - 4.0 * ux - 3.5 * px
    b2_y = my - 4.0 * uy - 3.5 * py
    return string(
        "<polygon points=\"",
        _round2(tip_x),
        ",",
        _round2(tip_y),
        " ",
        _round2(b1_x),
        ",",
        _round2(b1_y),
        " ",
        _round2(b2_x),
        ",",
        _round2(b2_y),
        "\" fill=\"",
        color,
        "\"/>",
    )
end

function _write_svg_panel(
    io::IO, g::_DiagramGraph, ox::Float64, oy::Float64, pw::Float64, ph::Float64
)
    coords = _layout_vertices(g.vertices)
    pad_x = 28.0
    pad_top = 24.0
    pad_bot = isempty(g.caption) ? 24.0 : 42.0
    inner_w = max(40.0, pw - 2.0 * pad_x)
    inner_h = max(40.0, ph - pad_top - pad_bot)

    pts = Vector{Tuple{Float64,Float64}}(undef, length(coords))
    for i in eachindex(coords)
        nx, ny = coords[i]
        pts[i] = (ox + pad_x + nx * inner_w, oy + pad_top + ny * inner_h)
    end

    println(
        io,
        "  <rect x=\"",
        _round2(ox + 2.0),
        "\" y=\"",
        _round2(oy + 2.0),
        "\" width=\"",
        _round2(pw - 4.0),
        "\" height=\"",
        _round2(ph - 4.0),
        "\" rx=\"8\" fill=\"#ffffff\" stroke=\"#e5e7eb\" stroke-width=\"1\"/>",
    )

    for e in g.edges
        x1, y1 = pts[e.source]
        x2, y2 = pts[e.target]
        is_ferm = e.stats === FieldStatistics.Fermionic
        has_arrow = !e.self_conjugate
        stroke = is_ferm ? "#111827" : "#2563eb"
        dash = is_ferm ? "" : " stroke-dasharray=\"6,4\""
        lbl = _escape_xml(_edge_plain_label(e))

        if e.source == e.target
            # Self-loop (tadpole) rendered as a cubic Bezier loop
            θ = -π / 2 + (e.multiplicity_index - 1) * 1.15
            r = 38.0
            c1x = x1 + r * cos(θ - 0.65)
            c1y = y1 + r * sin(θ - 0.65)
            c2x = x1 + r * cos(θ + 0.65)
            c2y = y1 + r * sin(θ + 0.65)
            println(
                io,
                "  <path d=\"M ",
                _round2(x1),
                " ",
                _round2(y1),
                " C ",
                _round2(c1x),
                " ",
                _round2(c1y),
                ", ",
                _round2(c2x),
                " ",
                _round2(c2y),
                ", ",
                _round2(x1),
                " ",
                _round2(y1),
                "\" fill=\"none\" stroke=\"",
                stroke,
                "\" stroke-width=\"2\"",
                dash,
                "/>",
            )
            lx = x1 + (r * 0.88) * cos(θ)
            ly = y1 + (r * 0.88) * sin(θ)
            if has_arrow
                arrow = _svg_arrow_polygon(
                    x1 + (r * 0.72) * cos(θ),
                    y1 + (r * 0.72) * sin(θ),
                    -sin(θ),
                    cos(θ),
                    stroke,
                )
                !isempty(arrow) && println(io, "  ", arrow)
            end
            println(
                io,
                "  <text x=\"",
                _round2(lx),
                "\" y=\"",
                _round2(ly),
                "\" font-family=\"monospace\" font-size=\"11\" fill=\"",
                stroke,
                "\" text-anchor=\"middle\">",
                lbl,
                "</text>",
            )
        else
            mx = 0.5 * (x1 + x2)
            my = 0.5 * (y1 + y2)
            dx = x2 - x1
            dy = y2 - y1
            dist = max(1.0, hypot(dx, dy))
            px = -dy / dist
            py = dx / dist
            offset = if e.multiplicity_total > 1
                dir_sign = e.source <= e.target ? 1.0 : -1.0
                dir_sign * (e.multiplicity_index - (e.multiplicity_total + 1) / 2.0) * 38.0
            else
                0.0
            end
            cx = mx + offset * px
            cy = my + offset * py
            if abs(offset) < 1e-6
                println(
                    io,
                    "  <line x1=\"",
                    _round2(x1),
                    "\" y1=\"",
                    _round2(y1),
                    "\" x2=\"",
                    _round2(x2),
                    "\" y2=\"",
                    _round2(y2),
                    "\" stroke=\"",
                    stroke,
                    "\" stroke-width=\"2\"",
                    dash,
                    "/>",
                )
            else
                println(
                    io,
                    "  <path d=\"M ",
                    _round2(x1),
                    " ",
                    _round2(y1),
                    " Q ",
                    _round2(cx),
                    " ",
                    _round2(cy),
                    " ",
                    _round2(x2),
                    " ",
                    _round2(y2),
                    "\" fill=\"none\" stroke=\"",
                    stroke,
                    "\" stroke-width=\"2\"",
                    dash,
                    "/>",
                )
            end
            # Midpoint on quadratic Bezier: B(0.5) = 0.25*P0 + 0.5*C + 0.25*P1
            bmx = 0.25 * x1 + 0.5 * cx + 0.25 * x2
            bmy = 0.25 * y1 + 0.5 * cy + 0.25 * y2
            if has_arrow
                arrow = _svg_arrow_polygon(bmx, bmy, dx, dy, stroke)
                !isempty(arrow) && println(io, "  ", arrow)
            end
            lbl_shift = abs(offset) < 1e-6 ? -10.0 : (offset > 0 ? 12.0 : -12.0)
            lx = bmx + lbl_shift * px
            ly = bmy + lbl_shift * py
            println(
                io,
                "  <text x=\"",
                _round2(lx),
                "\" y=\"",
                _round2(ly),
                "\" font-family=\"monospace\" font-size=\"11\" fill=\"",
                stroke,
                "\" text-anchor=\"middle\">",
                lbl,
                "</text>",
            )
        end
    end

    for v in g.vertices
        vx, vy = pts[v.id]
        vlbl = _escape_xml(v.label)
        if v.is_external
            println(
                io,
                "  <text x=\"",
                _round2(vx),
                "\" y=\"",
                _round2(vy + 4.0),
                "\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#374151\" text-anchor=\"middle\">",
                vlbl,
                "</text>",
            )
        else
            println(
                io,
                "  <circle cx=\"",
                _round2(vx),
                "\" cy=\"",
                _round2(vy),
                "\" r=\"11\" fill=\"#1f2937\"/>",
            )
            println(
                io,
                "  <text x=\"",
                _round2(vx),
                "\" y=\"",
                _round2(vy + 4.0),
                "\" font-family=\"sans-serif\" font-size=\"10\" fill=\"#ffffff\" text-anchor=\"middle\">",
                vlbl,
                "</text>",
            )
        end
    end

    if !isempty(g.caption)
        println(
            io,
            "  <text x=\"",
            _round2(ox + 0.5 * pw),
            "\" y=\"",
            _round2(oy + ph - 12.0),
            "\" font-family=\"monospace\" font-size=\"11\" fill=\"#4b5563\" text-anchor=\"middle\">",
            _escape_xml(g.caption),
            "</text>",
        )
    end
    return nothing
end

function _render_svg_graphs(
    graphs::Vector{_DiagramGraph}; width::Int=360, height::Int=220, columns::Int=2
)::String
    n = length(graphs)
    pw = Float64(width)
    ph = Float64(height)
    if n == 0
        return string(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 ",
            width,
            " ",
            height,
            "\" width=\"",
            width,
            "\" height=\"",
            height,
            "\">\n",
            "  <text x=\"",
            _round2(0.5 * pw),
            "\" y=\"",
            _round2(0.5 * ph),
            "\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#6b7280\" text-anchor=\"middle\">",
            "empty diagram</text>\n</svg>",
        )
    end
    cols = min(max(1, columns), n)
    rows = cld(n, cols)
    total_w = cols * width
    total_h = rows * height
    io = IOBuffer()
    println(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 ",
        total_w,
        " ",
        total_h,
        "\" width=\"",
        total_w,
        "\" height=\"",
        total_h,
        "\">",
    )
    for (idx, g) in enumerate(graphs)
        r = (idx - 1) ÷ cols
        c = (idx - 1) % cols
        _write_svg_panel(io, g, c * pw, r * ph, pw, ph)
    end
    print(io, "</svg>")
    return String(take!(io))
end

"""
    to_svg(obj; width=360, height=220, columns=2, component=:all, caption="") -> String

Export a Feynman diagram or diagram collection as a zero-dependency standalone SVG string,
immediately renderable in browsers, notebooks, and Documenter pages.

Bosonic lines are drawn dashed in blue and fermionic lines are drawn solid in dark gray;
non-self-conjugate fields carry directional midpoint arrows while self-conjugate real fields
omit arrows. Multi-edges use symmetric quadratic Bezier curves; self-loops use cubic Bezier
tadpole loops; and symmetry factors / coefficients appear as panel captions.
"""
function to_svg(
    obj::_EXPORTABLE_DIAGRAM;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    caption::String="",
)::String
    graphs = _extract_graphs(obj; caption=caption)
    return _render_svg_graphs(graphs; width=width, height=height, columns=columns)
end

function to_svg(
    obj::Union{DressedPropagator,SelfEnergy};
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::Symbol=:all,
    caption::String="",
)::String
    graphs = _extract_component_graphs(obj, component, caption)
    return _render_svg_graphs(graphs; width=width, height=height, columns=columns)
end

const _SVG_SHOWABLE = Union{
    Diagram,Diagrams,TwoPIDiagram,TwoPIEffectiveAction,DressedPropagator,SelfEnergy
}

function Base.show(io::IO, ::MIME"image/svg+xml", x::_SVG_SHOWABLE)
    write(io, to_svg(x))
    return nothing
end
