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
    is_barred::Bool
end

function DisplayExternalLeg(
    leg_id::Int, site::Int, label::String, branch_label::String, fold::Int
)
    return DisplayExternalLeg(leg_id, site, label, branch_label, fold, false)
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
    family_label::String
end

function DisplayEdge(
    src_site::Int,
    dst_site::Int,
    name::Symbol,
    component::Symbol,
    role::LineRole.T,
    momentum_label::String,
    is_static::Bool,
    fold::Int,
)
    return DisplayEdge(
        src_site, dst_site, name, component, role, momentum_label, is_static, fold, ""
    )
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
    :ϵ => "\\epsilon",
    :ε => "\\varepsilon",
    :ζ => "\\zeta",
    :η => "\\eta",
    :θ => "\\theta",
    :ϑ => "\\vartheta",
    :ι => "\\iota",
    :κ => "\\kappa",
    :λ => "\\lambda",
    :μ => "\\mu",
    :ν => "\\nu",
    :ξ => "\\xi",
    :π => "\\pi",
    :ϖ => "\\varpi",
    :ρ => "\\rho",
    :ϱ => "\\varrho",
    :σ => "\\sigma",
    :ς => "\\varsigma",
    :τ => "\\tau",
    :υ => "\\upsilon",
    :ϕ => "\\phi",
    :φ => "\\varphi",
    :χ => "\\chi",
    :ψ => "\\psi",
    :ω => "\\omega",
    :Γ => "\\Gamma",
    :Δ => "\\Delta",
    :Θ => "\\Theta",
    :Λ => "\\Lambda",
    :Ξ => "\\Xi",
    :Π => "\\Pi",
    :Σ => "\\Sigma",
    :Υ => "\\Upsilon",
    :Φ => "\\Phi",
    :Ψ => "\\Psi",
    :Ω => "\\Omega",
)

const _GREEK_TYPST = Dict{Symbol,String}(
    :α => "alpha",
    :β => "beta",
    :γ => "gamma",
    :δ => "delta",
    :ϵ => "epsilon.alt",
    :ε => "epsilon",
    :ζ => "zeta",
    :η => "eta",
    :θ => "theta",
    :ϑ => "theta.alt",
    :ι => "iota",
    :κ => "kappa",
    :λ => "lambda",
    :μ => "mu",
    :ν => "nu",
    :ξ => "xi",
    :π => "pi",
    :ϖ => "pi.alt",
    :ρ => "rho",
    :ϱ => "rho.alt",
    :σ => "sigma",
    :ς => "sigma.alt",
    :τ => "tau",
    :υ => "upsilon",
    :ϕ => "phi",
    :φ => "phi.alt",
    :χ => "chi",
    :ψ => "psi",
    :ω => "omega",
    :Γ => "Gamma",
    :Δ => "Delta",
    :Θ => "Theta",
    :Λ => "Lambda",
    :Ξ => "Xi",
    :Π => "Pi",
    :Σ => "Sigma",
    :Υ => "Upsilon",
    :Φ => "Phi",
    :Ψ => "Psi",
    :Ω => "Omega",
)

_emit_symbol(::PlainMath, s::Symbol)::String = string(s)
function _emit_symbol(::LatexMath, s::Symbol)::String
    haskey(_GREEK_LATEX, s) && return _GREEK_LATEX[s]
    str = string(s)
    if occursin("_", str)
        parts = split(str, "_"; limit=2)
        head = _emit_symbol(LatexMath(), Symbol(parts[1]))
        tail = _replace_greek_identifiers(String(parts[2]), LatexMath())
        return string(head, "_{", tail, "}")
    end
    return _replace_greek_identifiers(str, LatexMath())
end
function _emit_symbol(::TypstMath, s::Symbol)::String
    haskey(_GREEK_TYPST, s) && return _GREEK_TYPST[s]
    str = string(s)
    if occursin("_", str)
        parts = split(str, "_"; limit=2)
        head = _emit_symbol(TypstMath(), Symbol(parts[1]))
        tail = _replace_greek_identifiers(String(parts[2]), TypstMath())
        return string(head, "_(", tail, ")")
    end
    return _replace_greek_identifiers(str, TypstMath())
end

function _append_math_subscript(fmt::AbstractMathFormat, base::String, sub::String)::String
    isempty(sub) && return base
    if fmt isa LatexMath
        if endswith(base, "}") && occursin("_{", base)
            return string(base[1:(end - 1)], ",", sub, "}")
        end
        return string(base, "_{", sub, "}")
    elseif fmt isa TypstMath
        if endswith(base, ")") && occursin("_(", base)
            return string(base[1:(end - 1)], ",", sub, ")")
        end
        return string(base, "_(", sub, ")")
    end
    return string(base, "_", sub)
end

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
    sp = if t.species === :Delta || t.species === :delta
        fmt isa PlainMath ? "δ" : (fmt isa LatexMath ? "\\delta" : "delta")
    else
        _emit_symbol(fmt, t.species)
    end
    if fmt isa PlainMath
        return isempty(idxs) ? sp : string(sp, "(", idxs, ")")
    elseif fmt isa LatexMath
        return isempty(idxs) ? sp : string(sp, "_{", idxs, "}")
    else
        return isempty(idxs) ? sp : string(sp, "_(", idxs, ")")
    end
end

function _format_edge_name(fmt::AbstractMathFormat, name::Symbol, fam::String)::String
    s = string(name)
    if fmt isa PlainMath
        return isempty(fam) ? s : string(s, "[", fam, "]")
    elseif fmt isa LatexMath
        fs = isempty(fam) ? "" : _emit_symbol(fmt, Symbol(fam))
        if s == "G0"
            return isempty(fs) ? "G_0" : "G_{0,$fs}"
        elseif s == "F0"
            return isempty(fs) ? "F_0" : "F_{0,$fs}"
        elseif s == "F0bar"
            return isempty(fs) ? "\\bar{F}_0" : "\\bar{F}_{0,$fs}"
        elseif s == "Fbar"
            return isempty(fs) ? "\\bar{F}" : "\\bar{F}_{$fs}"
        end
        base = _emit_symbol(fmt, name)
        return _append_math_subscript(fmt, base, fs)
    else
        fs = isempty(fam) ? "" : _emit_symbol(fmt, Symbol(fam))
        if s == "G0"
            return isempty(fs) ? "G_0" : "G_(0,$fs)"
        elseif s == "F0"
            return isempty(fs) ? "F_0" : "F_(0,$fs)"
        elseif s == "F0bar"
            return isempty(fs) ? "macron(F)_0" : "macron(F)_(0,$fs)"
        elseif s == "Fbar"
            return isempty(fs) ? "macron(F)" : "macron(F)_($fs)"
        end
        base = _emit_symbol(fmt, name)
        return _append_math_subscript(fmt, base, fs)
    end
end

function _format_momentum_math(fmt::AbstractMathFormat, ml::String)::String
    fmt isa PlainMath && return ml
    return replace(ml, r"\b([A-Za-z])(\d+)\b" => s"\1_\2")
end

function _emit_edge(fmt::AbstractMathFormat, e::DisplayEdge)::String
    nm = _format_edge_name(fmt, e.name, e.family_label)
    cp = e.component === :static ? "" : _emit_component(fmt, e.component)
    arg = if isempty(e.momentum_label)
        "($(e.src_site),$(e.dst_site))"
    else
        "($(_format_momentum_math(fmt, e.momentum_label)))"
    end
    fold_tag = e.fold > 1 ? "[f$(e.fold)]" : ""
    if fmt isa PlainMath
        return string(nm, cp, arg, fold_tag)
    elseif fmt isa LatexMath
        return if isempty(cp)
            string(nm, arg, fold_tag)
        else
            string(nm, "^{", cp, "}", arg, fold_tag)
        end
    else
        return if isempty(cp)
            string(nm, arg, fold_tag)
        else
            string(nm, "^(", cp, ")", arg, fold_tag)
        end
    end
end

function _emit_rational(fmt::AbstractMathFormat, r::Rational{Int})::String
    isone(denominator(r)) && return string(numerator(r))
    if fmt isa LatexMath
        return if r < 0
            "-\\frac{$(-numerator(r))}{$(denominator(r))}"
        else
            "\\frac{$(numerator(r))}{$(denominator(r))}"
        end
    else
        return "$(numerator(r))/$(denominator(r))"
    end
end

function _replace_greek_identifiers(s::String, fmt::AbstractMathFormat)::String
    table = fmt isa LatexMath ? _GREEK_LATEX : _GREEK_TYPST
    # Match a single Greek Unicode char followed by optional ASCII identifier suffix
    # (e.g. `γp` -> `\gamma_{p}` in LaTeX, `gamma_(p)` in Typst, NOT `\gammap`!).
    out = IOBuffer()
    i = firstindex(s)
    n = lastindex(s)
    while i <= n
        c = s[i]
        sym = Symbol(c)
        if haskey(table, sym)
            rep = table[sym]
            j = nextind(s, i)
            # Check for trailing alphanumeric/underscore suffix forming one identifier
            suffix_start = j
            while j <= n &&
                  (isletter(s[j]) || isdigit(s[j]) || s[j] == '_') &&
                  isascii(s[j])
                j = nextind(s, j)
            end
            if j > suffix_start
                suf = s[suffix_start:prevind(s, j)]
                if fmt isa LatexMath
                    write(out, rep, "_{", suf, "}")
                else
                    write(out, rep, "_(", suf, ")")
                end
            else
                write(out, rep)
            end
            i = j
        else
            write(out, c)
            i = nextind(s, i)
        end
    end
    return String(take!(out))
end

function _emit_coeff(fmt::AbstractMathFormat, c::Coeff)::String
    fmt isa PlainMath && return string(c)
    s = string(c)
    # Replace Julia rational a//b, im (including digit-prefixed 2im), sqrt(...), and Greek identifiers
    if fmt isa LatexMath
        s = replace(s, r"(\d+)//(\d+)" => s"\\frac{\1}{\2}")
        s = replace(s, "√2" => "\\sqrt{2}")
        s = replace(s, r"\bsqrt\(([^()]+)\)" => s"\\sqrt{\1}")
        s = replace(s, r"(\d)im\b" => s"\1 i")
        s = replace(s, r"(?<![A-Za-z_])im\b" => "i")
        s = replace(s, " * " => " \\, ")
        s = replace(s, "*" => " ")
        s = _replace_greek_identifiers(s, fmt)
    else
        s = replace(s, r"\((\d+)//(\d+)\)" => s"(\1/\2)")
        s = replace(s, r"(\d+)//(\d+)" => s"(\1/\2)")
        s = replace(s, "√2" => "sqrt(2)")
        s = replace(s, r"(\d)im\b" => s"\1 i")
        s = replace(s, r"(?<![A-Za-z_])im\b" => "i")
        s = replace(s, " * " => " ")
        s = replace(s, "*" => " ")
        s = _replace_greek_identifiers(s, fmt)
    end
    return s
end

function _emit_weight(fmt::AbstractMathFormat, w::DisplayWeight)::String
    c_str = _emit_coeff(fmt, w.coeff)
    parts = String[c_str]
    for k in w.kernels
        arg_str = join(string.(k.args), ", ")
        push!(parts, string(_emit_symbol(fmt, k.name), "(", arg_str, ")"))
    end
    for cf in w.cfields
        base = _emit_symbol(fmt, cf.family.name)
        if cf.orientation === Orientation.Barred
            if fmt isa LatexMath
                push!(parts, "\\bar{$base}")
            elseif fmt isa TypstMath
                push!(parts, "macron($base)")
            else
                push!(parts, "bar($base)")
            end
        else
            push!(parts, base)
        end
    end
    for t in w.tensors
        push!(parts, _emit_tensor_atom(fmt, t))
    end
    return join(
        parts,
        if fmt isa LatexMath
            " \\, "
        elseif fmt isa TypstMath
            " "
        else
            " * "
        end,
    )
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
            is_bar = l.field.orientation === Orientation.Barred
            push!(
                dlegs,
                DisplayExternalLeg(
                    Int(l.leg_id), Int(l.site), lbl, bl, Int(l.field.branch.fold), is_bar
                ),
            )
        end

        multi_fam = length(d.families) > 1
        dedges = DisplayEdge[]
        for (ei, e) in enumerate(g.edges)
            ml = _emit_momentum_label(flow, ei)
            fl = max(Int(e.src_field.branch.fold), Int(e.dst_field.branch.fold))
            flbl =
                if multi_fam &&
                    e.spec.role !== LineRole.Kernel &&
                    e.spec.role !== LineRole.Disorder
                    string(e.src_field.family.name)
                else
                    ""
                end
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
                    flbl,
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

function project_display(Σ::NambuSelfEnergy)::DisplayDocument
    n_tot =
        length(Σ.normal) +
        length(Σ.anomalous) +
        length(Σ.anomalous_bar) +
        length(Σ.normal_transpose)
    return DisplayDocument(
        "NambuSelfEnergy",
        "NambuSelfEnergy",
        !(Σ.normal.is_physical && Σ.anomalous.is_physical),
        "normal=$(length(Σ.normal)), anomalous=$(length(Σ.anomalous)), anomalous_bar=$(length(Σ.anomalous_bar)), normal_transpose=$(length(Σ.normal_transpose)) ($n_tot total)",
        DisplayTerm[],
    )
end

function project_display(e::QExpr)::DisplayDocument
    return DisplayDocument(
        "QExpr",
        "QExpr",
        false,
        "$(length(e.terms)) term$(length(e.terms) == 1 ? "" : "s")",
        DisplayTerm[],
    )
end

function project_display(A::Action)::DisplayDocument
    return DisplayDocument(
        "Action",
        "Action",
        false,
        "S0=$(length(A.S0.terms)) terms, S_int=$(length(A.S_int.terms)) terms",
        DisplayTerm[],
    )
end

function project_display(C::CollisionKernel)::DisplayDocument
    return DisplayDocument(
        "CollisionKernel",
        "CollisionKernel",
        false,
        "order=$(C.order), target=$(name(C.target)), $(length(C.terms)) sector$(length(C.terms) == 1 ? "" : "s")",
        DisplayTerm[],
    )
end

function project_display(j::WignerJet{O})::DisplayDocument where {O}
    return DisplayDocument(
        "WignerJet{O=$O}", "WignerJet", false, "value=$(j.value)", DisplayTerm[]
    )
end

function project_display(G::ContourBlock{C,S})::DisplayDocument where {C,S}
    return DisplayDocument(
        "ContourBlock{$(nameof(S))}",
        "ContourBlock",
        false,
        "contour=$(G.contour)",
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

function _emit_doc_terms_math(
    io::IO, fmt::Union{LatexMath,TypstMath}, terms::Vector{DisplayTerm}
)::Nothing
    mul = fmt isa LatexMath ? " \\, " : " "
    for (i, t) in enumerate(terms)
        i > 1 && write(io, " + ")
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

function emit_math(io::IO, fmt::Union{LatexMath,TypstMath}, doc::DisplayDocument)::Nothing
    isempty(doc.terms) && (write(io, "0"); return nothing)
    # Group distinct two-point components (R, A, K, ...) so multi-component expressions
    # never silently add distinct matrix entries together!
    comp_order = Symbol[]
    by_comp = Dict{Symbol,Vector{DisplayTerm}}()
    for t in doc.terms
        if !haskey(by_comp, t.component)
            by_comp[t.component] = DisplayTerm[]
            push!(comp_order, t.component)
        end
        push!(by_comp[t.component], t)
    end
    if length(comp_order) <= 1
        _emit_doc_terms_math(io, fmt, doc.terms)
        return nothing
    end
    sym_lhs = if doc.role_label == "SelfEnergy"
        fmt isa LatexMath ? "\\Sigma" : "Sigma"
    elseif doc.role_label == "Propagator"
        "G"
    else
        fmt isa LatexMath ? "\\mathcal{D}" : "D"
    end
    for (ci, comp) in enumerate(comp_order)
        ci > 1 && write(io, fmt isa LatexMath ? " \\\\ " : " \\ ")
        cp = _emit_component(fmt, comp)
        if fmt isa LatexMath
            write(io, sym_lhs, "^{", cp, "} = ")
        else
            write(io, sym_lhs, "^(", cp, ") = ")
        end
        _emit_doc_terms_math(io, fmt, by_comp[comp])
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

function _xml_escape(s::String)::String
    s = replace(s, "&" => "&amp;")
    s = replace(s, "<" => "&lt;")
    s = replace(s, ">" => "&gt;")
    return s
end

function export_svg(
    doc::DisplayDocument;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::Symbol=:all,
    caption::String="",
    max_panels::Int=0,
)::String
    all_selected = _filter_doc_terms(doc, component)
    truncated = max_panels > 0 && length(all_selected) > max_panels
    selected = truncated ? all_selected[1:max_panels] : all_selected
    ncols = max(1, min(columns, max(1, length(selected))))
    nrows = max(1, cld(max(1, length(selected)), ncols))
    foot_h = truncated ? 24 : 0
    total_w = ncols * width
    total_h = nrows * height + (isempty(caption) ? 0 : 28) + foot_h

    io = IOBuffer()
    println(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$total_w\" height=\"$total_h\" viewBox=\"0 0 $total_w $total_h\">",
    )
    println(
        io,
        "  <defs><marker id=\"kc-arrow\" viewBox=\"0 0 10 10\" refX=\"8\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\"><path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"context-stroke\"/></marker></defs>",
    )
    println(io, "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>")
    if !isempty(caption)
        println(
            io,
            "  <text x=\"$(total_w ÷ 2)\" y=\"20\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"13\" fill=\"#222\">$(_xml_escape(caption))</text>",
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
            "    <text x=\"16\" y=\"24\" font-family=\"monospace\" font-size=\"11\" fill=\"#333\">$(_xml_escape(hdr))</text>",
        )
        # Render exact diagram weight/sign directly on the panel!
        wstr = join([_emit_weight(PlainMath(), w) for w in t.weights], " + ")
        if !isempty(wstr)
            wshort = length(wstr) > 46 ? first(wstr, 43) * "..." : wstr
            println(
                io,
                "    <text x=\"16\" y=\"40\" font-family=\"monospace\" font-size=\"10\" fill=\"#0f766e\">w = $(_xml_escape(wshort))</text>",
            )
        end

        # Lay out vertex sites horizontally across the panel
        ns = max(1, t.n_sites)
        coords = Tuple{Float64,Float64}[
            (
                ns == 1 ? width / 2.0 : (70.0 + (s - 1) * (width - 140.0) / (ns - 1)),
                height / 2.0 + 14.0,
            ) for s in 1:ns
        ]

        # Open N-point external stubs (preserving bar(...) orientation!)
        for (li, leg) in enumerate(t.legs)
            vx, vy = coords[clamp(leg.site, 1, ns)]
            ang = pi + (li - 1) * pi / max(1, length(t.legs) - 1)
            ex = vx + 42.0 * cos(ang)
            ey = vy + 28.0 * sin(ang)
            println(
                io,
                "    <line x1=\"$(round(vx; digits=1))\" y1=\"$(round(vy; digits=1))\" x2=\"$(round(ex; digits=1))\" y2=\"$(round(ey; digits=1))\" stroke=\"#444\" stroke-width=\"1.5\"/>",
            )
            base_lbl = leg.is_barred ? "bar($(leg.label))" : leg.label
            lbl = isempty(leg.branch_label) ? base_lbl : "$(base_lbl)_$(leg.branch_label)"
            println(
                io,
                "    <text x=\"$(round(ex; digits=1))\" y=\"$(round(ey - 4; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#222\">$(_xml_escape(lbl))</text>",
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
            marker =
                if (
                    e.role !== LineRole.Kernel &&
                    e.role !== LineRole.Disorder &&
                    e.src_site != e.dst_site
                )
                    " marker-mid=\"url(#kc-arrow)\" marker-end=\"url(#kc-arrow)\""
                else
                    ""
                end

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
                    "    <text x=\"$(round(x1; digits=1))\" y=\"$(round(cy - r - 4; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"$stroke\">$(_xml_escape(elbl))</text>",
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
                    "    <path d=\"$dpath\" fill=\"none\" stroke=\"$stroke\" stroke-width=\"$sw\"$dash$marker/>",
                )
                if e.role === LineRole.Full || e.role === LineRole.Resummed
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
                    "    <text x=\"$(round(lx; digits=1))\" y=\"$(round(ly; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"$stroke\">$(_xml_escape(elbl))</text>",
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
                    "    <text x=\"$(round(vx; digits=1))\" y=\"$(round(vy + 18; digits=1))\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#0f766e\">$(_xml_escape(tlbl))</text>",
                )
            end
        end
        println(io, "  </g>")
    end
    if truncated
        note = "Showing $max_panels of $(length(all_selected)) diagrams (use render(d, :svg) for all)"
        println(
            io,
            "  <text x=\"$(total_w ÷ 2)\" y=\"$(total_h - 7)\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"11\" fill=\"#666\">$(_xml_escape(note))</text>",
        )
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
            lsym = _emit_symbol(LatexMath(), Symbol(leg.label))
            lbase = leg.is_barred ? "\\bar{$lsym}" : lsym
            lmath = _append_math_subscript(LatexMath(), lbase, leg.branch_label)
            println(io, "    \\vertex (ext$(t.index)_$(leg.leg_id)) {\$$lmath\$};")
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

function _dot_escape(s::AbstractString)::String
    return replace(String(s), "\\" => "\\\\", "\"" => "\\\"")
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
    isempty(caption) || println(io, "  label=\"$(_dot_escape(caption))\";")
    for t in selected
        println(io, "  subgraph cluster_$(t.index) {")
        println(
            io,
            "    label=\"$(_dot_escape("[$(t.index)] $(t.component) sector $(t.sector_label)"))\";",
        )
        for leg in t.legs
            lbase = leg.is_barred ? "bar($(leg.label))" : leg.label
            llbl = isempty(leg.branch_label) ? lbase : "$(lbase)_$(leg.branch_label)"
            println(
                io,
                "    ext_$(t.index)_$(leg.leg_id) [shape=none, label=\"$(_dot_escape(llbl))\"];",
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
    s = emit_math_string(LatexMath(), project_display(d))
    if occursin("\\\\", s)
        write(io, "\$\$\\begin{aligned}\n", s, "\n\\end{aligned}\$\$")
    else
        write(io, "\$", s, "\$")
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/html", d::DiagramExpr)
    write(io, export_svg(project_display(d); max_panels=4))
    return nothing
end

function Base.show(io::IO, ::MIME"image/svg+xml", d::DiagramExpr)
    write(io, export_svg(project_display(d); max_panels=4))
    return nothing
end

function Base.show(io::IO, Σ::NambuSelfEnergy)
    doc = project_display(Σ)
    write(io, doc.title, "(", doc.summary, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Σ::NambuSelfEnergy)
    doc = project_display(Σ)
    write(io, doc.title, " (", doc.summary, ")")
    return nothing
end

function _emit_qexpr_math(fmt::AbstractMathFormat, e::QExpr)::String
    fmt isa PlainMath && return sprint(show, MIME"text/plain"(), e)
    isempty(e.terms) && return "0"
    parts = String[]
    for (mono, w) in e.terms
        iszero(w) && continue
        w_parts = String[]
        for (fk, c) in w.terms
            iszero(c) && continue
            push!(
                w_parts,
                _emit_weight(fmt, DisplayWeight(c, fk.kernels, fk.cfields, fk.tensors)),
            )
        end
        isempty(w_parts) && continue
        w_str = length(w_parts) == 1 ? w_parts[1] : "(" * join(w_parts, " + ") * ")"
        f_parts = String[]
        for fa in mono.fields
            base = _emit_symbol(fmt, fa.name)
            if fa.orientation === Orientation.Barred
                base = fmt isa LatexMath ? "\\bar{$base}" : "macron($base)"
            end
            bl = _emit_branch_label(fa.branch, is_fermionic(fa))
            base = _append_math_subscript(fmt, base, bl)
            push!(f_parts, base)
        end
        mul = fmt isa LatexMath ? " \\, " : " "
        push!(parts, isempty(f_parts) ? w_str : string(w_str, mul, join(f_parts, mul)))
    end
    return isempty(parts) ? "0" : join(parts, " + ")
end

function latex_string(d::DiagramExpr)::String
    return emit_math_string(LatexMath(), project_display(d))
end
function typst_string(d::DiagramExpr)::String
    return emit_math_string(TypstMath(), project_display(d))
end
latex_string(e::QExpr)::String = _emit_qexpr_math(LatexMath(), e)
typst_string(e::QExpr)::String = _emit_qexpr_math(TypstMath(), e)
function _action_math_string(fmt::AbstractMathFormat, A::Action)::String
    parts = String[]
    for piece in (A.S_bg, A.S_lin, A.S0, A.S_int)
        iszero(piece) && continue
        push!(parts, _emit_qexpr_math(fmt, piece))
    end
    return isempty(parts) ? "0" : join(parts, " + ")
end
latex_string(A::Action)::String = _action_math_string(LatexMath(), A)
typst_string(A::Action)::String = _action_math_string(TypstMath(), A)
function latex_string(W::ResummedPropagator)::String
    return string(
        "\\text{",
        W.name,
        "} = ",
        W.bare.name,
        " + ",
        W.bare.name,
        " \\, \\Pi \\, \\text{",
        W.name,
        "}",
    )
end
function typst_string(W::ResummedPropagator)::String
    return string(
        "\"", W.name, "\" = ", W.bare.name, " + ", W.bare.name, " Pi \"", W.name, "\""
    )
end
function latex_string(Σ::NambuSelfEnergy)::String
    return string(
        "\\begin{pmatrix} ",
        latex_string(Σ.normal),
        " & ",
        latex_string(Σ.anomalous),
        " \\\\ ",
        latex_string(Σ.anomalous_bar),
        " & ",
        latex_string(Σ.normal_transpose),
        " \\end{pmatrix}",
    )
end
function typst_string(Σ::NambuSelfEnergy)::String
    return string(
        "mat(",
        typst_string(Σ.normal),
        ", ",
        typst_string(Σ.anomalous),
        "; ",
        typst_string(Σ.anomalous_bar),
        ", ",
        typst_string(Σ.normal_transpose),
        ")",
    )
end
function latex_string(C::CollisionKernel)::String
    s = strip(sprint(show, MIME"text/latex"(), C))
    s = replace(s, r"^\$\$+" => "")
    s = replace(s, r"\$\$+$" => "")
    return strip(s)
end
function _find_matching_brace(s::String, open_idx::Int)::Int
    depth = 0
    i = open_idx
    last_i = lastindex(s)
    while i <= last_i
        ch = s[i]
        if ch == '{'
            depth += 1
        elseif ch == '}'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

function _latex_fracs_to_typst(s::String)::String
    while true
        r = findfirst("\\frac{", s)
        r === nothing && return s
        num_open = last(r)
        num_close = _find_matching_brace(s, num_open)
        num_close == 0 && return s
        den_open = nextind(s, num_close)
        (den_open > lastindex(s) || s[den_open] != '{') && return s
        den_close = _find_matching_brace(s, den_open)
        den_close == 0 && return s
        num = s[nextind(s, num_open):prevind(s, num_close)]
        den = s[nextind(s, den_open):prevind(s, den_close)]
        prefix = first(r) > firstindex(s) ? s[firstindex(s):prevind(s, first(r))] : ""
        suffix = den_close < lastindex(s) ? s[nextind(s, den_close):lastindex(s)] : ""
        s = string(prefix, "(", num, ")/(", den, ")", suffix)
    end
end

function typst_string(C::CollisionKernel)::String
    s = latex_string(C)
    # Strip LaTeX alignment environments and spacing commands cleanly
    s = replace(s, "\\begin{aligned}" => "")
    s = replace(s, "\\end{aligned}" => "")
    s = replace(s, "&{}" => "")
    s = replace(s, "{}&" => "")
    s = replace(s, "&=" => "=")
    s = replace(s, "&" => "")
    s = replace(s, "\\\\" => " \\ ")
    s = replace(s, "\\!" => "")
    s = replace(s, "\\," => " ")
    s = replace(s, "\\;" => " ")
    s = replace(s, "\\quad" => " ")
    # Convert balanced (possibly nested) \frac{num}{den} -> (num)/(den)
    s = _latex_fracs_to_typst(s)
    s = replace(s, "\\int_" => "integral_")
    s = replace(s, "\\operatorname{PV}" => "\"PV\"")
    s = replace(s, "\\mathrm{PV}" => "\"PV\"")
    s = replace(s, "\\left[" => "[")
    s = replace(s, "\\right]" => "]")
    s = replace(s, "\\left(" => "(")
    s = replace(s, "\\right)" => ")")
    # Convert LaTeX Greek commands (\alpha, \gamma, \phi, \psi, \delta, \varepsilon, ...) -> Typst names
    for (g_sym, l_cmd) in _GREEK_LATEX
        t_cmd = get(_GREEK_TYPST, g_sym, string(g_sym))
        s = replace(s, l_cmd => t_cmd)
    end
    s = replace(s, "\\bar{" => "macron(")
    # Convert remaining LaTeX grouping braces { ... } -> ( ... )
    s = replace(s, "{" => "(")
    s = replace(s, "}" => ")")
    s = _replace_greek_identifiers(s, TypstMath())
    return strip(replace(s, r"[ \t]{2,}" => " "))
end
function _contour_math_label(fmt::AbstractMathFormat, c::AbstractContour)::String
    if c isa KeldyshContour
        return fmt isa LatexMath ? "\\mathcal{C}_K" : "C_K"
    elseif c isa KonstantinovPerelContour
        return if fmt isa LatexMath
            "\\mathcal{C}_{\\mathrm{KP}}(\\beta=$(c.β))"
        else
            "C_\"KP\"(beta=$(c.β))"
        end
    end
    return fmt isa LatexMath ? "\\mathcal{C}" : "C"
end
function Base.show(io::IO, j::WignerJet{O}) where {O}
    print(io, "WignerJet{", O, "}(value=", j.value)
    if O >= 1
        print(io, ", dX=", j.dX, ", dp=", j.dp)
    end
    if O >= 2
        print(io, ", d2XX=", j.d2XX, ", d2Xp=", j.d2Xp, ", d2pp=", j.d2pp)
    end
    j.signature === nothing || print(io, ", signature=", j.signature)
    print(io, ")")
    return nothing
end
function latex_string(j::WignerJet{O})::String where {O}
    O == 0 && return string("W = ", j.value)
    O == 1 && return string(
        "W = ", j.value, ", \\; \\partial_X W = ", j.dX, ", \\; \\partial_p W = ", j.dp
    )
    return string(
        "W = ",
        j.value,
        ", \\; \\partial_X W = ",
        j.dX,
        ", \\; \\partial_p W = ",
        j.dp,
        ", \\; \\partial_X^2 W = ",
        j.d2XX,
        ", \\; \\partial_X\\partial_p W = ",
        j.d2Xp,
        ", \\; \\partial_p^2 W = ",
        j.d2pp,
    )
end
function typst_string(j::WignerJet{O})::String where {O}
    O == 0 && return string("W = ", j.value)
    O == 1 &&
        return string("W = ", j.value, ", partial_X W = ", j.dX, ", partial_p W = ", j.dp)
    return string(
        "W = ",
        j.value,
        ", partial_X W = ",
        j.dX,
        ", partial_p W = ",
        j.dp,
        ", partial_X^2 W = ",
        j.d2XX,
        ", partial_X partial_p W = ",
        j.d2Xp,
        ", partial_p^2 W = ",
        j.d2pp,
    )
end
function latex_string(G::ContourBlock)::String
    return string("G_{", _contour_math_label(LatexMath(), G.contour), "}")
end
function typst_string(G::ContourBlock)::String
    return string("G_(", _contour_math_label(TypstMath(), G.contour), ")")
end

function write_latex(
    io::IO,
    d::Union{
        DiagramExpr,
        QExpr,
        Action,
        ResummedPropagator,
        NambuSelfEnergy,
        CollisionKernel,
        WignerJet,
        ContourBlock,
    },
)::Nothing
    write(io, latex_string(d))
    return nothing
end
function write_typst(
    io::IO,
    d::Union{
        DiagramExpr,
        QExpr,
        Action,
        ResummedPropagator,
        NambuSelfEnergy,
        CollisionKernel,
        WignerJet,
        ContourBlock,
    },
)::Nothing
    write(io, typst_string(d))
    return nothing
end

"""
    render(x, format::Symbol=:plain; kwargs...) -> Rendered{format}
    render(io::IO, x, format::Symbol=:plain; kwargs...) -> Nothing

Render any Keldysh CAS object to a supported format (`:plain`, `:latex`, `:typst`, `:svg`,
`:tikz`, `:dot`), returning a `Rendered` `AbstractString` wrapper with native rich
`MIME` display in notebooks.
"""
function render(
    x,
    format::Symbol=:plain;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)
    if format === :plain
        return Rendered{:plain}(sprint(show, MIME"text/plain"(), x))
    elseif format === :latex
        return Rendered{:latex}(latex_string(x))
    elseif format === :typst
        return Rendered{:typst}(typst_string(x))
    elseif format === :tikz
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :tikz is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:tikz}(to_tikz(x; standalone, component, caption, boson_style))
    elseif format === :dot
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :dot is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:dot}(to_dot(x; graph_name, component, caption))
    elseif format === :svg
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :svg is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:svg}(to_svg(x; width, height, columns, component, caption))
    end
    return throw(
        ArgumentError(
            "unknown render format :$format; expected :plain, :latex, :typst, :tikz, :dot, or :svg",
        ),
    )
end

function render(
    io::IO,
    x::Symbol;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)::Nothing
    write(
        io,
        String(
            render(
                x,
                :plain;
                standalone,
                component,
                caption,
                boson_style,
                graph_name,
                width,
                height,
                columns,
            ),
        ),
    )
    return nothing
end

function render(
    io::IO,
    x,
    format::Symbol=:plain;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)::Nothing
    write(
        io,
        render(
            x,
            format;
            standalone,
            component,
            caption,
            boson_style,
            graph_name,
            width,
            height,
            columns,
        ),
    )
    return nothing
end

function to_svg(
    d::DisplayDocument;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::Symbol=:all,
    caption::String="",
)::String
    return export_svg(d; width, height, columns, component, caption)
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
    d::DisplayDocument;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
)::String
    return export_tikz(d; standalone, component, caption, boson_style)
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
    d::DisplayDocument;
    graph_name::String="FeynmanDiagram",
    component::Symbol=:all,
    caption::String="",
)::String
    return export_dot(d; graph_name, component, caption)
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
