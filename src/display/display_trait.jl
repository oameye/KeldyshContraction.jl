# Layer 5: Unified Display Projection Trait, Shared Math Emitter (`PlainMath`, `LatexMath`,
# `TypstMath`), Shared Graph Exporter (`:svg`, `:tikz`, `:dot`, `MIME"text/html"`), and
# `Rendered{Fmt}` rich-display string wrapper.

#########################
#  `Rendered{Fmt}` Rich-Display String Wrapper
#########################

"""
    Rendered{F<:AbstractRenderFormat}(content::String)

Concrete `AbstractString` wrapper returned by [`render`](@ref) that behaves as a normal
string (`String(r)`, `occursin(...)`, `isempty(r)`) while providing native rich `MIME`
display in Jupyter, Pluto, and VS Code (`image/svg+xml`, `text/html`, `text/latex`,
`text/typst`, `text/plain`).
"""
struct Rendered{F<:AbstractRenderFormat} <: AbstractString
    content::String
end

Base.String(r::Rendered) = r.content
Base.ncodeunits(r::Rendered) = ncodeunits(r.content)
Base.codeunit(r::Rendered) = codeunit(r.content)
Base.codeunit(r::Rendered, i::Integer) = codeunit(r.content, i)
Base.isvalid(r::Rendered, i::Integer) = isvalid(r.content, i)
Base.iterate(r::Rendered) = iterate(r.content)
Base.iterate(r::Rendered, i::Integer) = iterate(r.content, i)
Base.write(io::IO, r::Rendered) = write(io, r.content)
Base.write(io::Base.AnnotatedIOBuffer, r::Rendered) = write(io, r.content)

function Base.show(io::IO, ::MIME"text/plain", r::Rendered)
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"image/svg+xml", r::Rendered{SVG})
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"text/html", r::Rendered{SVG})
    write(io, r.content)
    return nothing
end
function Base.show(io::IO, ::MIME"text/latex", r::Rendered{LaTeX})
    s = r.content
    if occursin("\\begin{aligned}", s)
        write(io, "\$\$\n", s, "\n\$\$")
    elseif occursin("\\begin{", s)
        write(io, "\$\$", s, "\$\$")
    elseif occursin("\\\\", s) || occursin('\n', s)
        write(io, "\$\$\\begin{aligned}\n", s, "\n\\end{aligned}\$\$")
    else
        write(io, "\$", s, "\$")
    end
    return nothing
end
function Base.show(io::IO, ::MIME"text/typst", r::Rendered{Typst})
    s = r.content
    if occursin('\n', s) || occursin(" \\ ", s) || occursin('&', s)
        write(io, "\$\n", s, "\n\$")
    else
        write(io, "\$", s, "\$")
    end
    return nothing
end
function Base.show(io::IO, ::MIME"text/typst", r::Rendered{CeTZ})
    write(io, r.content)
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
    mom_monomial::MomentumMonomial
    basis_labels::Vector{Symbol}
end

function DisplayWeight(
    coeff::ExactNum,
    kernels::Vector{KernelAtom},
    cfields::Vector{CFieldAtom},
    tensors::Vector{TensorAtom},
)
    return DisplayWeight(coeff, kernels, cfields, tensors, MomentumMonomial(), Symbol[])
end

struct DisplayExternalLeg
    leg_id::Int
    site::Int
    label::String
    branch_label::String
    fold::Int
    is_barred::Bool
    reg::Regularization.T
end

function DisplayExternalLeg(
    leg_id::Int, site::Int, label::String, branch_label::String, fold::Int
)
    return DisplayExternalLeg(
        leg_id, site, label, branch_label, fold, false, Regularization.Zero
    )
end
function DisplayExternalLeg(
    leg_id::Int, site::Int, label::String, branch_label::String, fold::Int, is_barred::Bool
)
    return DisplayExternalLeg(
        leg_id, site, label, branch_label, fold, is_barred, Regularization.Zero
    )
end

struct DisplayEdge
    src_site::Int
    dst_site::Int
    name::Symbol
    component::PropagatorComponent.T
    role::LineRole.T
    momentum_label::String
    is_static::Bool
    fold::Int
    family_label::String
    src_reg::Regularization.T
    dst_reg::Regularization.T
    fold_pair::Tuple{Int16,Int16}
end

function DisplayEdge(
    src_site::Int,
    dst_site::Int,
    name::Symbol,
    component::PropagatorComponent.T,
    role::LineRole.T,
    momentum_label::String,
    is_static::Bool,
    fold::Int,
)
    return DisplayEdge(
        src_site,
        dst_site,
        name,
        component,
        role,
        momentum_label,
        is_static,
        fold,
        "",
        Regularization.Zero,
        Regularization.Zero,
        ZERO_FOLD_PAIR,
    )
end
function DisplayEdge(
    src_site::Int,
    dst_site::Int,
    name::Symbol,
    component::PropagatorComponent.T,
    role::LineRole.T,
    momentum_label::String,
    is_static::Bool,
    fold::Int,
    family_label::String,
)
    return DisplayEdge(
        src_site,
        dst_site,
        name,
        component,
        role,
        momentum_label,
        is_static,
        fold,
        family_label,
        Regularization.Zero,
        Regularization.Zero,
        ZERO_FOLD_PAIR,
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
    component::PropagatorComponent.T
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
# `AbstractMathFormat`, `Plain`, `LaTeX`, `Typst` are defined in `src/algebra/components.jl`.
const PlainMath = Plain
const LatexMath = LaTeX
const TypstMath = Typst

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

greek_pair_neg_len(p::Pair{Symbol,String}) = -ncodeunits(p.second)
const GREEK_LATEX_SORTED = stable_sort_by!(collect(pairs(_GREEK_LATEX)), greek_pair_neg_len)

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

const _TYPST_MATH_SYMBOLS = Set{String}([
    values(_GREEK_TYPST)...,
    "partial",
    "integral",
    "sqrt",
    "macron",
    "tilde",
    "hat",
    "bar",
    "dot",
    "vec",
    "mat",
    "op",
    "upright",
    "bold",
    "italic",
    "cal",
    "bb",
    "sans",
    "frak",
    "mono",
    "oo",
    "infinity",
    "nabla",
    "hbar",
    "ell",
    "det",
    "sin",
    "cos",
    "tan",
    "exp",
    "log",
    "ln",
    "lim",
    "sum",
    "prod",
    "min",
    "max",
    "sup",
    "inf",
    "arg",
    "deg",
    "dim",
    "gcd",
    "hom",
    "ker",
    "Pr",
    "sec",
    "csc",
    "cot",
    "sinh",
    "cosh",
    "tanh",
    "arcsin",
    "arccos",
    "arctan",
    "diff",
    "times",
    "pm",
    "mp",
    "star",
    "circ",
    "bullet",
    "cdot",
    "equiv",
    "approx",
    "sim",
    "simeq",
    "propto",
    "neq",
    "leq",
    "geq",
    "ll",
    "gg",
    "in",
    "notin",
    "subset",
    "supset",
    "cap",
    "cup",
    "emptyset",
    "forall",
    "exists",
    "not",
    "and",
    "or",
    "to",
    "mapsto",
    "leftarrow",
    "rightarrow",
    "leftrightarrow",
    "Leftarrow",
    "Rightarrow",
    "Leftrightarrow",
    "uparrow",
    "downarrow",
    "quad",
    "wide",
])

function _escape_latex_text(s::AbstractString)::String
    out = replace(String(s), "\\" => "\\textbackslash{}")
    out = replace(out, "_" => "\\_")
    out = replace(out, "#" => "\\#")
    out = replace(out, "%" => "\\%")
    out = replace(out, "&" => "\\&")
    return out
end

function _is_single_letter_digits(s::AbstractString)::Bool
    ncodeunits(s) >= 2 || return false
    c1 = s[firstindex(s)]
    (isascii(c1) && isletter(c1)) || return false
    i = nextind(s, firstindex(s))
    last_i = lastindex(s)
    while i <= last_i
        isdigit(s[i]) || return false
        i = nextind(s, i)
    end
    return true
end

function _format_latex_atom(tok::AbstractString; in_sub::Bool=false)::String
    isempty(tok) && return ""
    str = String(tok)
    str == "Ttilde" && return "\\tilde{T}"
    str == "G0" && return "G_0"
    str == "F0" && return "F_0"
    str == "F0bar" && return "\\bar{F}_0"
    str == "Fbar" && return "\\bar{F}"
    sym = Symbol(str)
    haskey(_GREEK_LATEX, sym) && return _GREEK_LATEX[sym]
    all(isdigit, str) && return str
    if length(str) == 1 && isascii(str[firstindex(str)])
        return str
    end
    if _is_single_letter_digits(str)
        c1 = str[firstindex(str)]
        rest = str[nextind(str, firstindex(str)):lastindex(str)]
        return length(rest) == 1 ? string(c1, "_", rest) : string(c1, "_{", rest, "}")
    end
    if !all(isascii, str)
        return _replace_greek_identifiers(str, LatexMath())
    end
    if in_sub
        return string("\\text{", _escape_latex_text(str), "}")
    end
    return str
end

function _format_latex_sub(sub::AbstractString)::String
    isempty(sub) && return ""
    str = String(sub)
    if occursin('_', str)
        if all(isascii, str)
            return string("\\text{", _escape_latex_text(str), "}")
        end
        parts = split(str, '_')
        return join([_format_latex_atom(p; in_sub=true) for p in parts], "\\_")
    end
    return _format_latex_atom(str; in_sub=true)
end

function _format_typst_atom(tok::AbstractString)::String
    isempty(tok) && return ""
    str = String(tok)
    str == "Ttilde" && return "tilde(T)"
    str == "G0" && return "G_0"
    str == "F0" && return "F_0"
    str == "F0bar" && return "macron(F)_0"
    str == "Fbar" && return "macron(F)"
    sym = Symbol(str)
    haskey(_GREEK_TYPST, sym) && return _GREEK_TYPST[sym]
    all(isdigit, str) && return str
    if length(str) == 1 && isascii(str[firstindex(str)])
        return str
    end
    str in _TYPST_MATH_SYMBOLS && return str
    if _is_single_letter_digits(str)
        c1 = str[firstindex(str)]
        rest = str[nextind(str, firstindex(str)):lastindex(str)]
        return length(rest) == 1 ? string(c1, "_", rest) : string(c1, "_(", rest, ")")
    end
    if !all(isascii, str)
        return _replace_greek_identifiers(str, TypstMath())
    end
    return string("\"", replace(str, "\"" => "\\\""), "\"")
end

function _format_typst_sub(sub::AbstractString)::String
    isempty(sub) && return ""
    str = String(sub)
    if occursin('_', str)
        if all(isascii, str)
            return string("\"", replace(str, "\"" => "\\\""), "\"")
        end
        parts = split(str, '_')
        return join([_format_typst_atom(p) for p in parts], ",")
    end
    return _format_typst_atom(str)
end

_emit_symbol(::PlainMath, s::Symbol)::String = string(s)
function _emit_symbol(::LatexMath, s::Symbol)::String
    haskey(_GREEK_LATEX, s) && return _GREEK_LATEX[s]
    str = string(s)
    if occursin('_', str)
        parts = split(str, "_"; limit=2)
        head = _format_latex_atom(parts[1]; in_sub=false)
        tail = _format_latex_sub(parts[2])
        return string(head, "_{", tail, "}")
    end
    return _format_latex_atom(str; in_sub=false)
end
function _emit_symbol(::TypstMath, s::Symbol)::String
    haskey(_GREEK_TYPST, s) && return _GREEK_TYPST[s]
    str = string(s)
    if occursin('_', str)
        parts = split(str, "_"; limit=2)
        head = _format_typst_atom(parts[1])
        tail = _format_typst_sub(parts[2])
        return string(head, "_(", tail, ")")
    end
    return _format_typst_atom(str)
end

function _find_matching_paren(s::String, open_idx::Int)::Int
    depth = 0
    i = open_idx
    last_i = lastindex(s)
    while i <= last_i
        ch = s[i]
        if ch == '('
            depth += 1
        elseif ch == ')'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

function _trailing_latex_subscript_start(base::String)::Int
    endswith(base, "}") || return 0
    depth = 0
    last_sub = 0
    i = firstindex(base)
    last_i = lastindex(base)
    while i <= last_i
        ch = base[i]
        if ch == '{'
            depth += 1
        elseif ch == '}'
            depth -= 1
        elseif depth == 0 && ch == '_'
            nxt = nextind(base, i)
            if nxt <= last_i && base[nxt] == '{'
                close_i = _find_matching_brace(base, nxt)
                if close_i == last_i
                    last_sub = i
                end
            end
        end
        i = nextind(base, i)
    end
    return last_sub
end

function _trailing_typst_subscript_start(base::String)::Int
    endswith(base, ")") || return 0
    depth = 0
    last_sub = 0
    i = firstindex(base)
    last_i = lastindex(base)
    while i <= last_i
        ch = base[i]
        if ch == '('
            depth += 1
        elseif ch == ')'
            depth -= 1
        elseif depth == 0 && ch == '_'
            nxt = nextind(base, i)
            if nxt <= last_i && base[nxt] == '('
                close_i = _find_matching_paren(base, nxt)
                if close_i == last_i
                    last_sub = i
                end
            end
        end
        i = nextind(base, i)
    end
    return last_sub
end

function _bar_math_symbol(fmt::AbstractMathFormat, base::String)::String
    if fmt isa PlainMath
        return string("bar(", base, ")")
    elseif fmt isa LatexMath
        sub_i = _trailing_latex_subscript_start(base)
        if sub_i > firstindex(base)
            head = base[firstindex(base):prevind(base, sub_i)]
            sub = base[sub_i:lastindex(base)]
            return string("\\bar{", head, "}", sub)
        end
        return string("\\bar{", base, "}")
    else
        sub_i = _trailing_typst_subscript_start(base)
        if sub_i > firstindex(base)
            head = base[firstindex(base):prevind(base, sub_i)]
            sub = base[sub_i:lastindex(base)]
            return string("macron(", head, ")", sub)
        end
        return string("macron(", base, ")")
    end
end

function _append_math_subscript(fmt::AbstractMathFormat, base::String, sub::String)::String
    isempty(sub) && return base
    if fmt isa LatexMath
        # Lift `\bar{head_{inner}}` -> `\bar{head}_{inner,sub}` instead of `\bar{head_{inner},sub}`
        if startswith(base, "\\bar{") && _find_matching_brace(base, 5) == lastindex(base)
            inner = base[6:prevind(base, lastindex(base))]
            inner_sub_i = _trailing_latex_subscript_start(inner)
            if inner_sub_i > firstindex(inner)
                head = inner[firstindex(inner):prevind(inner, inner_sub_i)]
                inner_sub = inner[(inner_sub_i + 2):prevind(inner, lastindex(inner))]
                return string("\\bar{", head, "}_{", inner_sub, ",", sub, "}")
            end
        end
        sub_i = _trailing_latex_subscript_start(base)
        if sub_i > 0
            return string(
                base[firstindex(base):prevind(base, lastindex(base))], ",", sub, "}"
            )
        end
        return string(base, "_{", sub, "}")
    elseif fmt isa TypstMath
        if startswith(base, "macron(") && _find_matching_paren(base, 7) == lastindex(base)
            inner = base[8:prevind(base, lastindex(base))]
            inner_sub_i = _trailing_typst_subscript_start(inner)
            if inner_sub_i > firstindex(inner)
                head = inner[firstindex(inner):prevind(inner, inner_sub_i)]
                inner_sub = inner[(inner_sub_i + 2):prevind(inner, lastindex(inner))]
                return string("macron(", head, ")_(", inner_sub, ",", sub, ")")
            end
        end
        sub_i = _trailing_typst_subscript_start(base)
        if sub_i > 0
            return string(
                base[firstindex(base):prevind(base, lastindex(base))], ",", sub, ")"
            )
        end
        return string(base, "_(", sub, ")")
    end
    return string(base, "_", sub)
end

function _emit_component(
    ::PlainMath, c::PropagatorComponent.T, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)::String
    c === PropagatorComponent.Retarded && return "ᴿ"
    c === PropagatorComponent.Advanced && return "ᴬ"
    c === PropagatorComponent.Keldysh && return "ᴷ"
    c === PropagatorComponent.Matsubara && return "ᴹ"
    c === PropagatorComponent.TimeOrdered && return "ᵀ"
    c === PropagatorComponent.AntiTimeOrdered && return "T̃"
    c === PropagatorComponent.Lesser && return "<"
    c === PropagatorComponent.Greater && return ">"
    c === PropagatorComponent.Formal && return "qq"
    return propagator_component_tag(c, fold_pair)
end
function _emit_component(
    ::LatexMath, c::PropagatorComponent.T, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)::String
    c === PropagatorComponent.Retarded && return "R"
    c === PropagatorComponent.Advanced && return "A"
    c === PropagatorComponent.Keldysh && return "K"
    c === PropagatorComponent.Matsubara && return "M"
    c === PropagatorComponent.TimeOrdered && return "T"
    c === PropagatorComponent.AntiTimeOrdered && return "\\tilde{T}"
    c === PropagatorComponent.Lesser && return "<"
    c === PropagatorComponent.Greater && return ">"
    c === PropagatorComponent.Formal && return "\\text{qq}"
    return _format_latex_sub(propagator_component_tag(c, fold_pair))
end
function _emit_component(
    ::TypstMath, c::PropagatorComponent.T, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)::String
    c === PropagatorComponent.Retarded && return "R"
    c === PropagatorComponent.Advanced && return "A"
    c === PropagatorComponent.Keldysh && return "K"
    c === PropagatorComponent.Matsubara && return "M"
    c === PropagatorComponent.TimeOrdered && return "T"
    c === PropagatorComponent.AntiTimeOrdered && return "tilde(T)"
    c === PropagatorComponent.Lesser && return "<"
    c === PropagatorComponent.Greater && return ">"
    c === PropagatorComponent.Formal && return "\"qq\""
    return _format_typst_atom(propagator_component_tag(c, fold_pair))
end
function _emit_component(fmt::AbstractMathFormat, c::KernelComponent.T)::String
    return _emit_component(fmt, kernel_to_propagator_component(c))
end

function _format_branch_math(fmt::AbstractMathFormat, bl::String)::String
    isempty(bl) && return ""
    fmt isa PlainMath && return bl
    return replace(bl, r"\[f(\d+)\]" => s"[f_\1]")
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

function Base.show(io::IO, l::RoutedLine)
    l.component === PropagatorComponent.EqualTime && return print(io, "1(", l.momentum, ")")
    name = if l.line.a.name === l.line.b.name
        l.line.a.name
    else
        "$(l.line.a.name),$(l.line.b.name)"
    end
    superscript = _emit_component(PlainMath(), l.component)
    return print(io, l.line.name, "[", name, "]", superscript, "(", l.momentum, ")")
end

@inline function is_pi_poly_atom(v)::Bool
    return SymbolicUtils.isconst(v) && v.val isa Irrational{:π}
end

function format_sector_var_exps(var_exps::Vector{Tuple{String,Rational{Int}}})::String
    stable_sort_by!(var_exps, first)
    io = IOBuffer()
    for (i, (s, e)) in enumerate(var_exps)
        i > 1 && write(io, '*')
        if e == 1
            write(io, s)
        elseif isone(denominator(e))
            print(io, s, '^', numerator(e))
        else
            print(io, s, "^(", e, ')')
        end
    end
    return String(take!(io))
end

function poly_sector_label(p::ExactScalars.Poly)::String
    isempty(p.scalars) && return ""
    var_exps = Tuple{String,Rational{Int}}[]
    for ti in 1:length(p.scalars)
        empty!(var_exps)
        lo = Int(p.offsets[ti])
        hi = Int(p.offsets[ti + 1]) - 1
        for k in lo:hi
            v = p.vars[p.var_ids[k]]
            (ExactScalars.is_radical_atom(v) || is_pi_poly_atom(v)) && continue
            s = SymbolicUtils.issym(v) ? string(nameof(v)) : string(v)
            push!(var_exps, (s, p.exps[k]))
        end
        isempty(var_exps) && continue
        return format_sector_var_exps(var_exps)
    end
    return ""
end

function _sector_label_from_weight(w::WeightExpr)::String
    for (_fk, c) in w.terms
        ExactScalars.is_native(c) && continue
        if ExactScalars.is_poly(c)
            lbl = poly_sector_label(c.tail::ExactScalars.Poly)
            isempty(lbl) || return lbl
            continue
        end
        for mono in ExactScalars.terms(c)
            vs = ExactScalars.variables(mono)
            isempty(vs) && continue
            parts = String[]
            for v in stable_sort_by!(collect(vs), string)
                e = last(ExactScalars.order_bounds(mono, v))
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
    if t.species === TensorSpecies.DiracGamma && length(t.indices) == 3
        mu_idx = t.indices[1]
        mu = _emit_symbol(fmt, mu_idx.name)
        a = _emit_symbol(fmt, t.indices[2].name)
        b = _emit_symbol(fmt, t.indices[3].name)
        is_up = mu_idx.variance === IndexVariance.Upper
        if fmt isa PlainMath
            return string("γ", is_up ? "^" : "_", mu, "(", a, ",", b, ")")
        elseif fmt isa LatexMath
            return if is_up
                string("\\gamma^{", mu, "}_{", a, " ", b, "}")
            else
                string("\\gamma_{", mu, ";", a, " ", b, "}")
            end
        else
            return if is_up
                string("gamma^(", mu, ")_(", a, " ", b, ")")
            else
                string("gamma_(", mu, "; ", a, " ", b, ")")
            end
        end
    end
    idxs = join(
        [_emit_symbol(fmt, idx.name) for idx in t.indices], fmt isa PlainMath ? "," : " "
    )
    sp = if t.species === TensorSpecies.Delta
        fmt isa PlainMath ? "δ" : (fmt isa LatexMath ? "\\delta" : "delta")
    elseif t.species === TensorSpecies.Metric
        fmt isa PlainMath ? "η" : (fmt isa LatexMath ? "\\eta" : "eta")
    elseif t.species === TensorSpecies.Custom
        _emit_symbol(fmt, t.custom_species)
    else
        _emit_symbol(fmt, t.name)
    end
    if t.species === TensorSpecies.Metric &&
        length(t.indices) == 2 &&
        t.indices[1].variance === IndexVariance.Upper &&
        t.indices[2].variance === IndexVariance.Upper
        if fmt isa PlainMath
            return string(sp, "^(", idxs, ")")
        elseif fmt isa LatexMath
            return string(sp, "^{", idxs, "}")
        else
            return string(sp, "^(", idxs, ")")
        end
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

function format_reg_tag(fmt::AbstractMathFormat, reg::Regularization.T)::String
    reg === Regularization.Zero && return ""
    if fmt isa PlainMath
        return reg === Regularization.Plus ? "⁺" : "⁻"
    elseif fmt isa LatexMath
        return reg === Regularization.Plus ? "^{+}" : "^{-}"
    else
        return reg === Regularization.Plus ? "^(+)" : "^(-)"
    end
end

function format_edge_reg_tag(
    fmt::AbstractMathFormat, src_reg::Regularization.T, dst_reg::Regularization.T
)::String
    src_reg === Regularization.Zero && dst_reg === Regularization.Zero && return ""
    s1 = if src_reg === Regularization.Plus
        "+"
    else
        (src_reg === Regularization.Minus ? "-" : "0")
    end
    s2 = if dst_reg === Regularization.Plus
        "+"
    else
        (dst_reg === Regularization.Minus ? "-" : "0")
    end
    tag = if src_reg === dst_reg
        s1
    elseif dst_reg === Regularization.Zero
        s1
    elseif src_reg === Regularization.Zero
        s2
    else
        string(s1, ",", s2)
    end
    if fmt isa PlainMath
        return string("[", tag, "]")
    elseif fmt isa LatexMath
        return string("_{[", tag, "]}")
    else
        return string("_([", tag, "])")
    end
end

# The equal-time commutator of a single mode is the number 1.
is_displayed(e::DisplayEdge)::Bool =
    !(e.component === PropagatorComponent.EqualTime && e.name === SINGLE_MODE_LINE)

function _emit_edge(fmt::AbstractMathFormat, e::DisplayEdge)::String
    if e.component === PropagatorComponent.EqualTime && !isempty(e.momentum_label)
        # ∫_l 1, the commutator at one point
        return "1($(_format_momentum_math(fmt, e.momentum_label)))"
    end
    nm = _format_edge_name(fmt, e.name, e.family_label)
    cp = if e.component in (PropagatorComponent.Static, PropagatorComponent.EqualTime)
        ""
    else
        _emit_component(fmt, e.component, e.fold_pair)
    end
    reg_tag = format_edge_reg_tag(fmt, e.src_reg, e.dst_reg)
    arg = if isempty(e.momentum_label)
        "($(e.src_site),$(e.dst_site))"
    else
        "($(_format_momentum_math(fmt, e.momentum_label)))"
    end
    fold_tag = if e.fold > 1
        fmt isa PlainMath ? "[f$(e.fold)]" : "[f_$(e.fold)]"
    else
        ""
    end
    if fmt isa PlainMath
        return string(nm, cp, reg_tag, arg, fold_tag)
    elseif fmt isa LatexMath
        return if isempty(cp)
            string(nm, reg_tag, arg, fold_tag)
        else
            string(nm, "^{", cp, "}", reg_tag, arg, fold_tag)
        end
    else
        return if isempty(cp)
            string(nm, reg_tag, arg, fold_tag)
        else
            string(nm, "^(", cp, ")", reg_tag, arg, fold_tag)
        end
    end
end

function _emit_rational(fmt::AbstractMathFormat, r::Rational{<:Integer})::String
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
                if startswith(suf, "_")
                    suf = suf[2:end]
                end
                if isempty(suf)
                    write(out, rep)
                elseif fmt isa LatexMath
                    write(out, rep, "_{", _format_latex_sub(suf), "}")
                else
                    write(out, rep, "_(", _format_typst_sub(suf), ")")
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

function _sanitize_typst_math_identifiers(s::String)::String
    out = IOBuffer()
    i = firstindex(s)
    n = lastindex(s)
    while i <= n
        ch = s[i]
        if ch == '"'
            # Preserve quoted string literals verbatim
            write(out, ch)
            i = nextind(s, i)
            while i <= n
                c2 = s[i]
                write(out, c2)
                if c2 == '\\' && nextind(s, i) <= n
                    i = nextind(s, i)
                    write(out, s[i])
                elseif c2 == '"'
                    i = nextind(s, i)
                    break
                end
                i = nextind(s, i)
            end
        elseif isascii(ch) && isletter(ch)
            j = nextind(s, i)
            while j <= n
                cj = s[j]
                if isascii(cj) && (isletter(cj) || isdigit(cj))
                    j = nextind(s, j)
                elseif cj == '.'
                    # Keep `.alt` suffixes on Typst math symbols like `epsilon.alt`, `phi.alt`
                    nxt = nextind(s, j)
                    if nxt <= n && isascii(s[nxt]) && isletter(s[nxt])
                        j = nxt
                        while j <= n && isascii(s[j]) && isletter(s[j])
                            j = nextind(s, j)
                        end
                    else
                        break
                    end
                elseif cj == '_'
                    # Only include `_` as part of token if NOT followed by `(`
                    nxt = nextind(s, j)
                    if nxt <= n && isascii(s[nxt]) && (isletter(s[nxt]) || isdigit(s[nxt]))
                        j = nextind(s, j)
                    else
                        break
                    end
                else
                    break
                end
            end
            tok = s[i:prevind(s, j)]
            if occursin('_', tok)
                parts = split(tok, '_'; limit=2)
                h = _format_typst_atom(parts[1])
                tail = parts[2]
                if length(tail) == 1 &&
                    isascii(tail[firstindex(tail)]) &&
                    (isletter(tail[firstindex(tail)]) || isdigit(tail[firstindex(tail)]))
                    write(out, h, "_", tail)
                else
                    write(out, h, "_(", _format_typst_sub(tail), ")")
                end
            else
                write(out, _format_typst_atom(tok))
            end
            i = j
        else
            write(out, ch)
            i = nextind(s, i)
        end
    end
    return String(take!(out))
end

function _sanitize_latex_coeff_underscores(s::String)::String
    return replace(
        s,
        r"\b([A-Za-z][A-Za-z0-9]*)_([A-Za-z][A-Za-z0-9_]*)\b" => function (m)
            parts = split(m, "_"; limit=2)
            return string(parts[1], "_{", _format_latex_sub(parts[2]), "}")
        end,
    )
end

function _strip_outer_parens(s::String)::String
    str = strip(s)
    while length(str) >= 2 && first(str) == '(' && last(str) == ')'
        if _find_matching_paren(String(str), firstindex(str)) == lastindex(str)
            str = strip(str[nextind(str, firstindex(str)):prevind(str, lastindex(str))])
        else
            break
        end
    end
    return String(str)
end

function write_positive_rational(
    io::IO, fmt::AbstractMathFormat, num::Integer, den::Integer; paren_plain::Bool=false
)::Nothing
    if isone(den)
        print(io, num)
    elseif fmt isa LatexMath
        print(io, "\\frac{", num, "}{", den, "}")
    elseif fmt isa TypstMath
        print(io, num, '/', den)
    elseif paren_plain
        print(io, '(', num, "//", den, ')')
    else
        print(io, num, "//", den)
    end
    return nothing
end

function write_positive_imag(
    io::IO, fmt::AbstractMathFormat, num::Integer, den::Integer
)::Nothing
    if isone(num) && isone(den)
        write(io, fmt isa PlainMath ? "im" : "i")
    elseif isone(den)
        if fmt isa PlainMath
            print(io, num, "im")
        else
            print(io, num, " i")
        end
    else
        if fmt isa PlainMath
            print(io, '(', num, "//", den, ")im")
        elseif fmt isa LatexMath
            print(io, "\\frac{", num, "}{", den, "} i")
        else
            print(io, num, '/', den, " i")
        end
    end
    return nothing
end

function write_scalar_standalone(
    io::IO, fmt::AbstractMathFormat, z::ExactScalars.GaussianRational, need_plus::Bool
)::Nothing
    if iszero(z.re) && iszero(z.im)
        need_plus && write(io, " + ")
        write(io, '0')
        return nothing
    end
    if iszero(z.im)
        neg = z.re < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        r = neg ? -z.re : z.re
        g = gcd(r, z.den)
        write_positive_rational(io, fmt, div(r, g), div(z.den, g))
    elseif iszero(z.re)
        neg = z.im < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        r = neg ? -z.im : z.im
        g = gcd(r, z.den)
        write_positive_imag(io, fmt, div(r, g), div(z.den, g))
    else
        neg_re = z.re < 0
        if need_plus
            write(io, neg_re ? " - " : " + ")
        elseif neg_re
            write(io, '-')
        end
        rr = neg_re ? -z.re : z.re
        gr = gcd(rr, z.den)
        write_positive_rational(io, fmt, div(rr, gr), div(z.den, gr))
        neg_im = z.im < 0
        write(io, neg_im ? " - " : " + ")
        ri = neg_im ? -z.im : z.im
        gi = gcd(ri, z.den)
        write_positive_imag(io, fmt, div(ri, gi), div(z.den, gi))
    end
    return nothing
end

function write_scalar_standalone(
    io::IO, fmt::AbstractMathFormat, z::ComplexF64, need_plus::Bool
)::Nothing
    r, imv = real(z), imag(z)
    im_unit = fmt isa PlainMath ? "im" : " i"
    if iszero(imv)
        neg = r < 0
        if need_plus
            write(io, neg ? " - " : " + ")
            print(io, neg ? -r : r)
        else
            print(io, r)
        end
    elseif iszero(r)
        neg = imv < 0
        if need_plus
            write(io, neg ? " - " : " + ")
            print(io, neg ? -imv : imv, im_unit)
        else
            print(io, imv, im_unit)
        end
    else
        neg_r = r < 0
        if need_plus
            write(io, neg_r ? " - " : " + ")
            print(io, neg_r ? -r : r)
        else
            print(io, r)
        end
        write(io, imv < 0 ? " - " : " + ")
        print(io, abs(imv), im_unit)
    end
    return nothing
end

function write_scalar_prefix(
    io::IO,
    fmt::AbstractMathFormat,
    z::ExactScalars.GaussianRational,
    need_plus::Bool,
    has_num::Bool,
)::Bool
    mul_sep = fmt isa PlainMath ? "*" : " "
    if iszero(z.im)
        neg = z.re < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        r = neg ? -z.re : z.re
        g = gcd(r, z.den)
        rn, rd = div(r, g), div(z.den, g)
        if isone(rn) && isone(rd)
            return false
        end
        write_positive_rational(io, fmt, rn, rd; paren_plain=true)
        has_num && write(io, mul_sep)
        return true
    elseif iszero(z.re)
        neg = z.im < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        r = neg ? -z.im : z.im
        g = gcd(r, z.den)
        write_positive_imag(io, fmt, div(r, g), div(z.den, g))
        has_num && write(io, mul_sep)
        return true
    else
        need_plus && write(io, " + ")
        write(io, '(')
        write_scalar_standalone(io, fmt, z, false)
        write(io, ')')
        has_num && write(io, mul_sep)
        return true
    end
end

function write_scalar_prefix(
    io::IO, fmt::AbstractMathFormat, z::ComplexF64, need_plus::Bool, has_num::Bool
)::Bool
    mul_sep = fmt isa PlainMath ? "*" : " "
    r, imv = real(z), imag(z)
    if iszero(imv)
        neg = r < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        ar = neg ? -r : r
        if ar == 1.0
            return false
        end
        print(io, ar)
        has_num && write(io, mul_sep)
        return true
    elseif iszero(r)
        neg = imv < 0
        if need_plus
            write(io, neg ? " - " : " + ")
        elseif neg
            write(io, '-')
        end
        print(io, neg ? -imv : imv, fmt isa PlainMath ? "im" : " i")
        has_num && write(io, mul_sep)
        return true
    else
        need_plus && write(io, " + ")
        write(io, '(')
        write_scalar_standalone(io, fmt, z, false)
        write(io, ')')
        has_num && write(io, mul_sep)
        return true
    end
end

function emit_poly_atom(fmt::AbstractMathFormat, v)::String
    if is_pi_poly_atom(v)
        return fmt isa PlainMath ? "π" : (fmt isa LatexMath ? "\\pi" : "pi")
    end
    return _emit_symbol(fmt, nameof(v))
end

function write_atom_power(
    io::IO,
    fmt::AbstractMathFormat,
    base::String,
    e::Rational{Int};
    wrap_plain_pow::Bool=false,
)::Nothing
    if e == 1
        write(io, base)
    elseif e == 1 // 2
        if fmt isa LatexMath
            write(io, "\\sqrt{", base, "}")
        else
            write(io, "sqrt(", base, ")")
        end
    elseif isone(denominator(e))
        k = numerator(e)
        if fmt isa PlainMath
            wrap_plain_pow && write(io, '(')
            print(io, base, '^', k)
            wrap_plain_pow && write(io, ')')
        elseif fmt isa LatexMath
            if 0 <= k <= 9
                print(io, base, '^', k)
            else
                print(io, base, "^{", k, '}')
            end
        else
            if 0 <= k <= 9
                print(io, base, '^', k)
            else
                print(io, base, "^(", k, ')')
            end
        end
    else
        a, b = numerator(e), denominator(e)
        if fmt isa PlainMath
            wrap_plain_pow && write(io, '(')
            print(io, base, "^(", a, "//", b, ')')
            wrap_plain_pow && write(io, ')')
        elseif fmt isa LatexMath
            print(io, base, "^{", a, '/', b, '}')
        else
            print(io, base, "^(", a, '/', b, ')')
        end
    end
    return nothing
end

@inline function is_direct_poly_atom(v)::Bool
    return SymbolicUtils.issym(v) || ExactScalars.is_radical_atom(v) || is_pi_poly_atom(v)
end

@inline poly_atom_at(vars::Vector, var_ids::Vector{UInt32}, k::Int) = vars[var_ids[k]]
@inline poly_atom_at(syms::Vector, ::Tuple{}, k::Int) = syms[k]

function write_monomial_slice(
    io::IO,
    fmt::AbstractMathFormat,
    s,
    atoms::Vector,
    var_ids,
    exps::Vector{Rational{Int}},
    lo::Int,
    hi::Int,
    need_plus::Bool,
)::Nothing
    if lo > hi
        write_scalar_standalone(io, fmt, s, need_plus)
        return nothing
    end
    mul_sep = fmt isa PlainMath ? "*" : " "
    has_num = false
    n_den = 0
    sqrt_rad_small = 1
    sqrt_rad_big = zero(BigInt)
    use_big_rad = false
    has_sqrt_rad = false
    for k in lo:hi
        v = poly_atom_at(atoms, var_ids, k)
        e = exps[k]
        if ExactScalars.is_radical_atom(v)
            if e == 1 // 2
                has_sqrt_rad = true
                has_num = true
                pv = v.val
                if !use_big_rad && pv isa Int
                    prod_val, ov = Base.mul_with_overflow(sqrt_rad_small, pv)
                    if ov
                        use_big_rad = true
                        sqrt_rad_big = BigInt(sqrt_rad_small) * BigInt(pv)
                    else
                        sqrt_rad_small = prod_val
                    end
                else
                    if !use_big_rad
                        use_big_rad = true
                        sqrt_rad_big = BigInt(sqrt_rad_small)
                    end
                    sqrt_rad_big *= pv
                end
            elseif e > 0
                has_num = true
            else
                n_den += 1
            end
        elseif e > 0
            has_num = true
        else
            n_den += 1
        end
    end

    wrote_scalar = write_scalar_prefix(io, fmt, s, need_plus, has_num)
    if !has_num && !wrote_scalar
        write(io, '1')
    end

    if has_num
        first_num = true
        for k in lo:hi
            v = poly_atom_at(atoms, var_ids, k)
            e = exps[k]
            (ExactScalars.is_radical_atom(v) || e <= 0) && continue
            first_num || write(io, mul_sep)
            first_num = false
            write_atom_power(io, fmt, emit_poly_atom(fmt, v), e)
        end
        if has_sqrt_rad
            first_num || write(io, mul_sep)
            first_num = false
            if fmt isa LatexMath
                print(io, "\\sqrt{", use_big_rad ? sqrt_rad_big : sqrt_rad_small, '}')
            else
                print(io, "sqrt(", use_big_rad ? sqrt_rad_big : sqrt_rad_small, ')')
            end
        end
        for k in lo:hi
            v = poly_atom_at(atoms, var_ids, k)
            e = exps[k]
            (ExactScalars.is_radical_atom(v) && e != 1 // 2 && e > 0) || continue
            first_num || write(io, mul_sep)
            first_num = false
            write_atom_power(io, fmt, string(v.val), e)
        end
    end

    if n_den > 0
        write(io, " / ")
        n_den > 1 && write(io, '(')
        first_den = true
        for k in lo:hi
            v = poly_atom_at(atoms, var_ids, k)
            e = exps[k]
            e >= 0 && continue
            first_den || write(io, mul_sep)
            first_den = false
            base = if ExactScalars.is_radical_atom(v)
                string(v.val)
            else
                emit_poly_atom(fmt, v)
            end
            write_atom_power(io, fmt, base, -e; wrap_plain_pow=(n_den == 1))
        end
        n_den > 1 && write(io, ')')
    end
    return nothing
end

function poly_is_direct_formattable(p::ExactScalars.Poly)::Bool
    for v in p.vars
        is_direct_poly_atom(v) || return false
    end
    return true
end

function write_poly_csr_terms(
    io::IO,
    fmt::AbstractMathFormat,
    p::ExactScalars.Poly,
    scalars::Vector{ExactScalars.GaussianRational{T}},
)::Nothing where {T}
    nterms = length(scalars)
    if nterms == 0
        write(io, '0')
        return nothing
    end
    for ti in 1:nterms
        s = ExactScalars.unpack_scalar(scalars[ti])
        lo = Int(p.offsets[ti])
        hi = Int(p.offsets[ti + 1]) - 1
        write_monomial_slice(io, fmt, s, p.vars, p.var_ids, p.exps, lo, hi, ti > 1)
    end
    return nothing
end

function write_poly_direct(io::IO, fmt::AbstractMathFormat, p::ExactScalars.Poly)::Nothing
    write_poly_csr_terms(io, fmt, p, p.scalars)
    return nothing
end

function emit_coeff_fallback(fmt::AbstractMathFormat, c::Coeff)::String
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
        s = _sanitize_latex_coeff_underscores(s)
        # Remove redundant parentheses around single fractions and simple powers like (-\frac{1}{2}) (g^2)
        s = replace(s, r"\((-?\\frac\{\d+\}\{\d+\})\)" => s"\1")
        s = replace(s, r"\(([A-Za-z\\][A-Za-z0-9_{}\\]*\^[0-9]+)\)" => s"\1")
        s = replace(s, r"^-\(([A-Za-z\\][A-Za-z0-9_{}\\]*\^[0-9]+)\)$" => s"-\1")
    else
        s = replace(s, r"\((-?\d+)//(\d+)\)" => s"\1/\2")
        s = replace(s, r"(\d+)//(\d+)" => s"\1/\2")
        s = replace(s, "√2" => "sqrt(2)")
        s = replace(s, r"\bsqrt\(([^()]+)\)" => s"sqrt(\1)")
        s = replace(s, r"(\d)im\b" => s"\1 i")
        s = replace(s, r"(?<![A-Za-z_])im\b" => "i")
        s = replace(s, " * " => " ")
        s = replace(s, "*" => " ")
        s = _replace_greek_identifiers(s, fmt)
        s = _sanitize_typst_math_identifiers(s)
        s = replace(s, r"\((-?\d+/\d+)\)" => s"\1")
        s = replace(s, r"\(([A-Za-z\"][A-Za-z0-9_.\"]*\^[0-9]+)\)" => s"\1")
        s = replace(s, r"^-\(([A-Za-z\"][A-Za-z0-9_.\"]*\^[0-9]+)\)$" => s"-\1")
    end
    return _strip_outer_parens(s)
end

function _emit_coeff(fmt::AbstractMathFormat, c::Coeff)::String
    if ExactScalars.is_native(c)
        io = IOBuffer()
        write_scalar_standalone(io, fmt, ExactScalars.native_scalar(c), false)
        return String(take!(io))
    elseif ExactScalars.is_poly(c)
        p = c.tail::ExactScalars.Poly
        if poly_is_direct_formattable(p)
            io = IOBuffer()
            write_poly_direct(io, fmt, p)
            return String(take!(io))
        end
    end
    return emit_coeff_fallback(fmt, c)
end

function _emit_sym_index_math(fmt::AbstractMathFormat, idx::SymIndex)::String
    base = _emit_symbol(fmt, idx.name)
    if idx.copy_id != UInt16(0) && idx.copy_id != EXTERNAL_COPY_ID
        base = _append_math_subscript(fmt, base, string(Int(idx.copy_id)))
    end
    return base
end

function _emit_coord_expr_math(fmt::AbstractMathFormat, c::CoordExpr)::String
    isempty(c.terms) && return "0"
    io = IOBuffer()
    for (i, (s, v)) in enumerate(c.terms)
        sym = _emit_symbol(fmt, s)
        mul = fmt isa PlainMath ? "*" : " "
        if i == 1
            if v == -1
                write(io, "-", sym)
            elseif v == 1
                write(io, sym)
            else
                write(io, string(Int(v)), mul, sym)
            end
        else
            if v == 1
                write(io, " + ", sym)
            elseif v == -1
                write(io, " - ", sym)
            elseif v > 0
                write(io, " + ", string(Int(v)), mul, sym)
            else
                write(io, " - ", string(Int(-v)), mul, sym)
            end
        end
    end
    return String(take!(io))
end

function _emit_deriv_prefix_math(
    fmt::Union{LatexMath,TypstMath},
    deriv::DerivativeMultiIndex,
    indexed_derivs::Vector{SymIndex},
)::String
    parts = String[]
    for axis in derivative_axes(deriv)
        if fmt isa LatexMath
            push!(parts, string("\\partial_{", _format_latex_sub(string(axis)), "}"))
        else
            a = _format_typst_sub(string(axis))
            if length(a) == 1 && isascii(a[firstindex(a)]) && isletter(a[firstindex(a)])
                push!(parts, string("partial_", a))
            else
                push!(parts, string("partial_(", a, ")"))
            end
        end
    end
    for idx in indexed_derivs
        isym = _emit_sym_index_math(fmt, idx)
        if idx.variance === IndexVariance.Upper
            if fmt isa LatexMath
                push!(parts, string("\\partial^{", isym, "}"))
            else
                push!(parts, string("partial^(", isym, ")"))
            end
        else
            if fmt isa LatexMath
                push!(parts, string("\\partial_{", isym, "}"))
            else
                push!(parts, string("partial_(", isym, ")"))
            end
        end
    end
    return join(parts, " ")
end

function _emit_cfield_atom_math(fmt::Union{LatexMath,TypstMath}, cf::CFieldAtom)::String
    base = _emit_symbol(fmt, cf.family.name)
    if cf.orientation === Orientation.Barred
        base = _bar_math_symbol(fmt, base)
    end
    bl = _format_branch_math(fmt, _emit_branch_label(cf.branch, false))
    isempty(bl) || (base = _append_math_subscript(fmt, base, bl))
    sups = String[]
    for idx in cf.indices
        isym = _emit_sym_index_math(fmt, idx)
        if idx.variance === IndexVariance.Upper
            push!(sups, isym)
        else
            base = _append_math_subscript(fmt, base, isym)
        end
    end
    if !isempty(sups)
        sup_str = join(sups, ",")
        base = if fmt isa LatexMath
            string(base, "^{", sup_str, "}")
        else
            string(base, "^(", sup_str, ")")
        end
    end
    if !is_local_coord(cf.coord)
        base = string(base, "(", _emit_coord_expr_math(fmt, cf.coord), ")")
    end
    dp = _emit_deriv_prefix_math(fmt, cf.deriv, cf.indexed_derivs)
    return isempty(dp) ? base : string(dp, " ", base)
end

function _emit_field_atom_math(fmt::Union{LatexMath,TypstMath}, fa::FieldAtom)::String
    base = _emit_symbol(fmt, fa.name)
    if fa.orientation === Orientation.Barred
        base = _bar_math_symbol(fmt, base)
    end
    bl = _format_branch_math(fmt, _emit_branch_label(fa.branch, is_fermionic(fa)))
    isempty(bl) || (base = _append_math_subscript(fmt, base, bl))
    sups = String[]
    for idx in fa.indices
        isym = _emit_sym_index_math(fmt, idx)
        if idx.variance === IndexVariance.Upper
            push!(sups, isym)
        else
            base = _append_math_subscript(fmt, base, isym)
        end
    end
    if fa.reg === Regularization.Plus
        push!(sups, "+")
    elseif fa.reg === Regularization.Minus
        push!(sups, "-")
    end
    if !isempty(sups)
        sup_str = join(sups, ",")
        base = if fmt isa LatexMath
            string(base, "^{", sup_str, "}")
        else
            string(base, "^(", sup_str, ")")
        end
    end
    if !is_local_coord(fa.coord)
        base = string(base, "(", _emit_coord_expr_math(fmt, fa.coord), ")")
    end
    dp = _emit_deriv_prefix_math(fmt, fa.deriv, fa.indexed_derivs)
    return isempty(dp) ? base : string(dp, " ", base)
end

function needs_additive_parens(s::String)::Bool
    isempty(s) && return false
    depth = 0
    started = false
    for c in s
        if c == '(' || c == '{' || c == '['
            depth += 1
        elseif c == ')' || c == '}' || c == ']'
            depth = max(0, depth - 1)
        elseif depth == 0 && started && (c == '+' || c == '-')
            return true
        end
        if !isspace(c)
            started = true
        end
    end
    return false
end

function emit_momentum_monomial(
    fmt::AbstractMathFormat, mono::MomentumMonomial, basis_labels::Vector{Symbol}
)::Vector{String}
    isempty(mono) && return String[]
    out = String[]
    i = 1
    n = length(mono.factors)
    while i <= n
        mc = mono.factors[i]
        pow = 1
        while i + pow <= n && isequal(mono.factors[i + pow], mc)
            pow += 1
        end
        i += pow
        p_raw = if isempty(basis_labels)
            string(mc.momentum)
        else
            format_linear_momentum_with_labels(mc.momentum, basis_labels)
        end
        p_str = _format_momentum_math(fmt, p_raw)
        is_sum = needs_additive_parens(p_raw)
        ax = string(mc.axis)
        base = if fmt isa PlainMath
            is_sum ? "($p_str)_$ax" : "$(p_str)_$ax"
        elseif fmt isa LatexMath
            is_sum ? "($p_str)_{$ax}" : "$(p_str)_{$ax}"
        else
            is_sum ? "($p_str)_($ax)" : "$(p_str)_($ax)"
        end
        if pow > 1
            if fmt isa LatexMath
                push!(out, string(base, "^{", pow, "}"))
            elseif fmt isa TypstMath
                push!(out, string(base, "^(", pow, ")"))
            else
                push!(out, string(base, "^", pow))
            end
        else
            push!(out, base)
        end
    end
    return out
end

function format_linear_momentum_with_labels(
    lm::LinearMomentum, labels::Vector{Symbol}
)::String
    parts = String[]
    for (idx, c) in enumerate(lm.coefficients)
        iszero(c) && continue
        lbl = idx <= length(labels) ? string(labels[idx]) : "p$idx"
        if isempty(parts)
            if c == 1
                push!(parts, lbl)
            elseif c == -1
                push!(parts, "-$lbl")
            else
                push!(parts, "$(c)*$lbl")
            end
        else
            if c == 1
                push!(parts, "+ $lbl")
            elseif c == -1
                push!(parts, "- $lbl")
            elseif c > 0
                push!(parts, "+ $(c)*$lbl")
            else
                push!(parts, "- $(-c)*$lbl")
            end
        end
    end
    return isempty(parts) ? "0" : join(parts, " ")
end

function _emit_weight(fmt::AbstractMathFormat, w::DisplayWeight)::String
    c_str = _emit_coeff(fmt, w.coeff)
    parts = String[]
    has_other =
        !isempty(w.kernels) ||
        !isempty(w.cfields) ||
        !isempty(w.tensors) ||
        !isempty(w.mom_monomial)
    if has_other && c_str == "1"
        # Omit unit scalar factor before kernels/cfields/tensors/momenta
    elseif has_other && c_str == "-1"
        # Prefix minus onto the first factor below
    else
        push!(parts, has_other && needs_additive_parens(c_str) ? "($c_str)" : c_str)
    end
    for k in w.kernels
        arg_str = join([_emit_coord_expr_math(fmt, a) for a in k.args], ", ")
        k_sym = _emit_symbol(fmt, k.name)
        if k.component !== KernelComponent.Static
            cp = _emit_component(fmt, k.component)
            if fmt isa PlainMath
                k_sym = string(k_sym, cp)
            elseif fmt isa LatexMath
                k_sym = string(k_sym, "^{", cp, "}")
            else
                k_sym = string(k_sym, "^(", cp, ")")
            end
        end
        push!(parts, string(k_sym, "(", arg_str, ")"))
    end
    for cf in w.cfields
        if fmt isa PlainMath
            push!(parts, string(cf))
        else
            push!(parts, _emit_cfield_atom_math(fmt, cf))
        end
    end
    for t in w.tensors
        push!(parts, _emit_tensor_atom(fmt, t))
    end
    append!(parts, emit_momentum_monomial(fmt, w.mom_monomial, w.basis_labels))
    sep = if fmt isa LatexMath
        " \\, "
    elseif fmt isa TypstMath
        " "
    else
        " * "
    end
    body = join(parts, sep)
    if has_other && c_str == "-1"
        return string("-", body)
    end
    return isempty(body) ? c_str : body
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
_rep_display_name(::Type{R}) where {R<:AbstractDiagramRep} = string(nameof(R))

function project_display(
    d::DiagramExpr{Rep,Role}
)::DisplayDocument where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    terms_out = DisplayTerm[]
    sorted = stable_sort_by!(collect(pairs(d.terms)), first)
    for (idx, (key, w)) in enumerate(sorted)
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = _two_point_component(g, Role)
        sec_lbl = _sector_label_from_weight(w)

        dweights = DisplayWeight[]
        for (fk, c) in w.terms
            iszero(c) && continue
            push!(
                dweights,
                DisplayWeight(
                    c,
                    fk.kernels,
                    fk.cfields,
                    fk.tensors,
                    fk.mom_monomial,
                    flow.basis_labels,
                ),
            )
        end

        dlegs = DisplayExternalLeg[]
        for l in g.legs
            bl = _emit_branch_label(l.field.branch, is_fermionic(l.field.family))
            lbl = string(l.field.family.name)
            is_bar = l.field.orientation === Orientation.Barred
            push!(
                dlegs,
                DisplayExternalLeg(
                    Int(l.leg_id),
                    Int(l.site),
                    lbl,
                    bl,
                    Int(l.field.branch.fold),
                    is_bar,
                    l.field.reg,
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
                    e.src_field.reg,
                    e.dst_field.reg,
                    e.spec.fold_pair,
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
        "channel=$(W.channel), bare=$(W.bare.name), subtract_bare=$(W.subtract_bare)",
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

display_leg_id(l) = l.leg_id

function _term_leg_channel_label(
    fmt::AbstractMathFormat, t::DisplayTerm, include_field_names::Bool
)::String
    isempty(t.legs) && return ""
    legs_sorted = stable_sort_by(t.legs, display_leg_id)
    if !include_field_names && any(l -> !isempty(l.branch_label), legs_sorted)
        return join([_format_branch_math(fmt, l.branch_label) for l in legs_sorted], ",")
    end
    parts = String[]
    for l in legs_sorted
        base = _emit_symbol(fmt, Symbol(l.label))
        l.is_barred && (base = _bar_math_symbol(fmt, base))
        bl = _format_branch_math(fmt, l.branch_label)
        isempty(bl) || (base = _append_math_subscript(fmt, base, bl))
        push!(parts, base)
    end
    return join(parts, ",")
end

function _has_top_level_addsub(s::String)::Bool
    paren_depth = 0
    brace_depth = 0
    bracket_depth = 0
    i = firstindex(s)
    n = lastindex(s)
    while i <= n
        ch = s[i]
        if ch == '('
            paren_depth += 1
        elseif ch == ')'
            paren_depth -= 1
        elseif ch == '{'
            brace_depth += 1
        elseif ch == '}'
            brace_depth -= 1
        elseif ch == '['
            bracket_depth += 1
        elseif ch == ']'
            bracket_depth -= 1
        elseif paren_depth == 0 &&
            brace_depth == 0 &&
            bracket_depth == 0 &&
            (ch == '+' || ch == '-') &&
            i > firstindex(s)
            prev_c = s[prevind(s, i)]
            nxt_i = nextind(s, i)
            if prev_c == ' ' && nxt_i <= n && s[nxt_i] == ' '
                return true
            end
        end
        i = nextind(s, i)
    end
    return false
end

function emit_math(io::IO, fmt::PlainMath, doc::DisplayDocument)::Nothing
    write(io, doc.title, " (", doc.summary, ")")
    if doc.is_formal
        write(io, " [formal; call physical_project(...)]")
    end
    isempty(doc.terms) && return nothing

    # Check if general N-point terms have varying field names/orientations
    first_pat = if !isempty(doc.terms) && !isempty(doc.terms[1].legs)
        Tuple{String,Bool}[
            (l.label, l.is_barred) for
            l in stable_sort_by(doc.terms[1].legs, display_leg_id)
        ]
    else
        Tuple{String,Bool}[]
    end
    vary_fields = any(doc.terms) do t
        isempty(t.legs) && return false
        pat = Tuple{String,Bool}[
            (l.label, l.is_barred) for l in stable_sort_by(t.legs, display_leg_id)
        ]
        return pat != first_pat
    end

    # Group terms by coupling sector with IOContext(:limit => true) REPL pagination
    limit_on = get(io, :limit, false)::Bool
    max_terms = if limit_on
        rows = first(displaysize(io))::Int
        max(6, min(16, rows - 6))
    else
        typemax(Int)
    end
    sectors = Dict{String,Vector{DisplayTerm}}()
    sec_order = String[]
    for t in doc.terms
        if !haskey(sectors, t.sector_label)
            sectors[t.sector_label] = DisplayTerm[]
            push!(sec_order, t.sector_label)
        end
        push!(sectors[t.sector_label], t)
    end
    shown = 0
    total_terms = length(doc.terms)
    for s in sec_order
        shown >= max_terms && break
        write(io, "\n  Sector ", s, ":")
        for t in sectors[s]
            shown >= max_terms && break
            shown += 1
            comp_tag = if t.component === PropagatorComponent.General && length(t.legs) >= 3
                ch_lbl = _term_leg_channel_label(fmt, t, vary_fields)
                isempty(ch_lbl) ? propagator_component_tag(t.component) : ch_lbl
            else
                propagator_component_tag(t.component)
            end
            write(io, "\n    [", string(t.index), "] (", comp_tag, ") ")
            wstr = join([_emit_weight(fmt, w) for w in t.weights], " + ")
            estr = join([_emit_edge(fmt, e) for e in t.edges if is_displayed(e)], " * ")
            write(io, wstr)
            isempty(estr) || write(io, " * ", estr)
            for ch in t.trace_chains
                tstr = join([_emit_tensor_atom(fmt, a) for a in ch.atoms], " ")
                write(io, " ", ch.label, "[", tstr, "]")
            end
        end
    end
    if shown < total_terms
        rem = total_terms - shown
        write(
            io,
            "\n  ... (",
            string(rem),
            " more diagram",
            rem == 1 ? "" : "s",
            "; use render(d, Plain) to show all)",
        )
    end
    return nothing
end

function _emit_doc_terms_math(
    io::IO, fmt::Union{LatexMath,TypstMath}, terms::Vector{DisplayTerm}
)::Nothing
    mul = fmt isa LatexMath ? " \\, " : " "
    for (i, t) in enumerate(terms)
        wstr = join([_emit_weight(fmt, w) for w in t.weights], " + ")
        estr = join([_emit_edge(fmt, e) for e in t.edges if is_displayed(e)], mul)
        needs_parens = length(t.weights) > 1 || _has_top_level_addsub(wstr)
        if i == 1
            if needs_parens
                write(io, "(", wstr, ")")
            elseif wstr == "1" && !isempty(estr)
                # Omit unit prefactor before edges
            elseif wstr == "-1" && !isempty(estr)
                write(io, "-")
            else
                write(io, wstr)
            end
        else
            if needs_parens
                write(io, " + (", wstr, ")")
            elseif wstr == "1" && !isempty(estr)
                write(io, " + ")
            elseif wstr == "-1" && !isempty(estr)
                write(io, " - ")
            elseif startswith(wstr, "-")
                write(io, " - ", wstr[nextind(wstr, firstindex(wstr)):lastindex(wstr)])
            else
                write(io, " + ", wstr)
            end
        end
        if !isempty(estr)
            if !needs_parens && (wstr == "1" || wstr == "-1")
                write(io, estr)
            else
                write(io, mul, estr)
            end
        end
        for ch in t.trace_chains
            tstr = join([_emit_tensor_atom(fmt, a) for a in ch.atoms], mul)
            if fmt isa LatexMath
                write(io, " \\operatorname{", ch.label, "}\\left[", tstr, "\\right]")
            else
                write(io, " op(\"", ch.label, "\")[", tstr, "]")
            end
        end
    end
    return nothing
end

function _doc_lhs_symbol(fmt::Union{LatexMath,TypstMath}, role_label::String)::String
    if role_label == "SelfEnergy"
        return fmt isa LatexMath ? "\\Sigma" : "Sigma"
    elseif role_label == "Propagator" || role_label == "Correlator"
        return "G"
    elseif role_label == "BetheSalpeterKernel"
        return "K"
    elseif role_label == "EffectiveVertex"
        return fmt isa LatexMath ? "\\Gamma" : "Gamma"
    else
        return fmt isa LatexMath ? "\\mathcal{D}" : "D"
    end
end

function emit_math(io::IO, fmt::Union{LatexMath,TypstMath}, doc::DisplayDocument)::Nothing
    isempty(doc.terms) && (write(io, "0"); return nothing)
    # Group distinct two-point components (R, A, K, ...) so multi-component expressions
    # never silently add distinct matrix entries together!
    comp_order = PropagatorComponent.T[]
    by_comp = Dict{PropagatorComponent.T,Vector{DisplayTerm}}()
    for t in doc.terms
        if !haskey(by_comp, t.component)
            by_comp[t.component] = DisplayTerm[]
            push!(comp_order, t.component)
        end
        push!(by_comp[t.component], t)
    end
    if length(comp_order) <= 1
        # For 4-point / general multi-leg diagrams (e.g. Bethe-Salpeter kernels, 4-point
        # vertices), group by external leg channel signature so distinct Keldysh matrix
        # elements never collapse into an unlabeled sum.
        if length(comp_order) == 1 &&
            comp_order[1] === PropagatorComponent.General &&
            any(t -> length(t.legs) >= 3, doc.terms)
            first_pat = Tuple{String,Bool}[
                (l.label, l.is_barred) for
                l in stable_sort_by(doc.terms[1].legs, display_leg_id)
            ]
            vary_fields = any(doc.terms) do t
                pat = Tuple{String,Bool}[
                    (l.label, l.is_barred) for l in stable_sort_by(t.legs, display_leg_id)
                ]
                return pat != first_pat
            end
            ch_order = String[]
            by_ch = Dict{String,Vector{DisplayTerm}}()
            for t in doc.terms
                ch_lbl = _term_leg_channel_label(fmt, t, vary_fields)
                if !haskey(by_ch, ch_lbl)
                    by_ch[ch_lbl] = DisplayTerm[]
                    push!(ch_order, ch_lbl)
                end
                push!(by_ch[ch_lbl], t)
            end
            if length(ch_order) > 1 || (
                length(ch_order) == 1 &&
                !isempty(ch_order[1]) &&
                doc.role_label == "BetheSalpeterKernel"
            )
                sym_lhs = _doc_lhs_symbol(fmt, doc.role_label)
                for (ci, ch_lbl) in enumerate(ch_order)
                    ci > 1 && write(io, fmt isa LatexMath ? " \\\\ " : " \\ ")
                    if fmt isa LatexMath
                        write(io, sym_lhs, "^{(", ch_lbl, ")} = ")
                    else
                        write(io, sym_lhs, "^(", ch_lbl, ") = ")
                    end
                    _emit_doc_terms_math(io, fmt, by_ch[ch_lbl])
                end
                return nothing
            end
        end
        _emit_doc_terms_math(io, fmt, doc.terms)
        return nothing
    end
    sym_lhs = _doc_lhs_symbol(fmt, doc.role_label)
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

function _filter_doc_terms(doc::DisplayDocument, comp::ComponentArg)::Vector{DisplayTerm}
    c = as_component(comp)
    c isa AllComponents && return doc.terms
    norm = to_propagator_component(c)
    return DisplayTerm[t for t in doc.terms if t.component === norm]
end

function _planar_vertex_coords(
    ns::Int, cx::Float64, cy::Float64, rx::Float64, ry::Float64; y_down::Bool=true
)::Vector{Tuple{Float64,Float64}}
    ns <= 1 && return Tuple{Float64,Float64}[(cx, cy)]
    if ns == 2
        return Tuple{Float64,Float64}[(cx - rx, cy), (cx + rx, cy)]
    elseif ns == 3
        s = y_down ? 1.0 : -1.0
        return Tuple{Float64,Float64}[
            (cx - 0.85 * rx, cy + 0.55 * s * ry),
            (cx + 0.85 * rx, cy + 0.55 * s * ry),
            (cx, cy - 0.80 * s * ry),
        ]
    elseif ns == 4
        s = y_down ? 1.0 : -1.0
        return Tuple{Float64,Float64}[
            (cx - 0.75 * rx, cy + 0.65 * s * ry),
            (cx - 0.75 * rx, cy - 0.65 * s * ry),
            (cx + 0.75 * rx, cy - 0.65 * s * ry),
            (cx + 0.75 * rx, cy + 0.65 * s * ry),
        ]
    end
    coords = Vector{Tuple{Float64,Float64}}(undef, ns)
    for k in 1:ns
        θ = pi + 2 * pi * (k - 1) / ns
        y_off = ry * sin(θ)
        coords[k] = (cx + rx * cos(θ), cy + (y_down ? y_off : -y_off))
    end
    return coords
end

function _planar_leg_endpoint(
    vx::Float64,
    vy::Float64,
    cx::Float64,
    cy::Float64,
    slot_idx::Int,
    slot_count::Int,
    ns::Int,
    len_x::Float64,
    len_y::Float64;
    y_down::Bool=true,
)::Tuple{Float64,Float64}
    base_ang = if ns <= 1
        # Point legs downward away from upper tadpole loop
        y_down ? (pi / 2) : (-pi / 2)
    else
        dx = vx - cx
        dy = vy - cy
        (hypot(dx, dy) < 1e-6) ? pi : atan(dy, dx)
    end
    spread = ns <= 1 ? 0.85 : 0.48
    offset = slot_count <= 1 ? 0.0 : spread * ((slot_idx - 1) - (slot_count - 1) / 2.0)
    ang = base_ang + offset
    return (vx + len_x * cos(ang), vy + len_y * sin(ang))
end

function _svg_edge_path(
    x1::Float64,
    y1::Float64,
    x2::Float64,
    y2::Float64,
    nx::Float64,
    ny::Float64,
    curve::Float64,
    role::LineRole.T,
)::String
    mx = (x1 + x2) / 2 + curve * nx
    my = (y1 + y2) / 2 + curve * ny
    pbuf = IOBuffer()
    if role === LineRole.Kernel
        # Wavy sine-like SVG path for bilocal interaction kernel V(q)
        dx = x2 - x1
        dy = y2 - y1
        len = hypot(dx, dy)
        if len < 1e-6
            print(pbuf, "M ", x1, ' ', y1, " L ", x2, ' ', y2)
            return String(take!(pbuf))
        end
        wnx, wny = -dy / len, dx / len
        nseg = 8
        print(pbuf, "M ", round(x1; digits=1), ' ', round(y1; digits=1))
        for k in 1:nseg
            t1 = (k - 0.5) / nseg
            t2 = k / nseg
            amp = isodd(k) ? 5.0 : -5.0
            cx = x1 + t1 * dx + amp * wnx + curve * nx * 2 * t1 * (1 - t1)
            cy = y1 + t1 * dy + amp * wny + curve * ny * 2 * t1 * (1 - t1)
            ex = x1 + t2 * dx + curve * nx * 2 * t2 * (1 - t2)
            ey = y1 + t2 * dy + curve * ny * 2 * t2 * (1 - t2)
            print(
                pbuf,
                " Q ",
                round(cx; digits=1),
                ' ',
                round(cy; digits=1),
                ' ',
                round(ex; digits=1),
                ' ',
                round(ey; digits=1),
            )
        end
        return String(take!(pbuf))
    end
    print(
        pbuf,
        "M ",
        round(x1; digits=1),
        ' ',
        round(y1; digits=1),
        " Q ",
        round(mx; digits=1),
        ' ',
        round(my; digits=1),
        ' ',
        round(x2; digits=1),
        ' ',
        round(y2; digits=1),
    )
    return String(take!(pbuf))
end

function write_xml_escaped(io::IO, s::AbstractString)::Nothing
    if !occursin('&', s) && !occursin('<', s) && !occursin('>', s)
        write(io, s)
        return nothing
    end
    for c in s
        if c == '&'
            write(io, "&amp;")
        elseif c == '<'
            write(io, "&lt;")
        elseif c == '>'
            write(io, "&gt;")
        else
            write(io, c)
        end
    end
    return nothing
end

function export_svg(
    doc::DisplayDocument;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::ComponentArg=AllComponents(),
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
    print(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"",
        total_w,
        "\" height=\"",
        total_h,
        "\" viewBox=\"0 0 ",
        total_w,
        ' ',
        total_h,
        "\">\n",
    )
    write(
        io,
        "  <defs><marker id=\"kc-arrow\" viewBox=\"0 0 10 10\" refX=\"8\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\"><path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"context-stroke\"/></marker></defs>\n",
    )
    write(io, "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n")
    if !isempty(caption)
        print(
            io,
            "  <text x=\"",
            total_w ÷ 2,
            "\" y=\"20\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"13\" fill=\"#222\">",
        )
        write_xml_escaped(io, caption)
        write(io, "</text>\n")
    end
    y_off = isempty(caption) ? 0 : 28

    for (ti, t) in enumerate(selected)
        col = (ti - 1) % ncols
        row = (ti - 1) ÷ ncols
        ox = col * width
        oy = y_off + row * height
        print(io, "  <g transform=\"translate(", ox, ',', oy, ")\">\n")
        print(
            io,
            "    <rect x=\"6\" y=\"6\" width=\"",
            width - 12,
            "\" height=\"",
            height - 12,
            "\" rx=\"6\" fill=\"#fafafa\" stroke=\"#ddd\"/>\n",
        )
        print(
            io,
            "    <text x=\"16\" y=\"24\" font-family=\"monospace\" font-size=\"11\" fill=\"#333\">[",
            t.index,
            "] ",
        )
        write_xml_escaped(io, propagator_component_tag(t.component))
        write(io, "  sector ")
        write_xml_escaped(io, t.sector_label)
        write(io, "</text>\n")
        # Render exact diagram weight/sign directly on the panel!
        wstr = join([_emit_weight(PlainMath(), w) for w in t.weights], " + ")
        if !isempty(wstr)
            wshort = length(wstr) > 46 ? string(first(wstr, 43), "...") : wstr
            write(
                io,
                "    <text x=\"16\" y=\"40\" font-family=\"monospace\" font-size=\"10\" fill=\"#0f766e\">w = ",
            )
            write_xml_escaped(io, wshort)
            write(io, "</text>\n")
        end

        # Planar 2D vertex layout across the panel
        ns = max(1, t.n_sites)
        cx_p = width / 2.0
        cy_p = height / 2.0 + 16.0
        rx_p = max(48.0, (width - 170.0) / 2.0)
        ry_p = max(34.0, (height - 120.0) / 2.0)
        coords = _planar_vertex_coords(ns, cx_p, cy_p, rx_p, ry_p; y_down=true)

        # Open N-point external stubs fanning radially outward from each vertex
        legs_per_site = Dict{Int,Int}()
        for leg in t.legs
            s = clamp(leg.site, 1, ns)
            legs_per_site[s] = get(legs_per_site, s, 0) + 1
        end
        seen_per_site = Dict{Int,Int}()
        for leg in t.legs
            s = clamp(leg.site, 1, ns)
            slot_i = get(seen_per_site, s, 0) + 1
            seen_per_site[s] = slot_i
            vx, vy = coords[s]
            ex, ey = _planar_leg_endpoint(
                vx, vy, cx_p, cy_p, slot_i, legs_per_site[s], ns, 44.0, 32.0; y_down=true
            )
            print(
                io,
                "    <line x1=\"",
                round(vx; digits=1),
                "\" y1=\"",
                round(vy; digits=1),
                "\" x2=\"",
                round(ex; digits=1),
                "\" y2=\"",
                round(ey; digits=1),
                "\" stroke=\"#444\" stroke-width=\"1.5\"/>\n",
            )
            print(
                io,
                "    <text x=\"",
                round(ex; digits=1),
                "\" y=\"",
                round(ey + (ey >= vy ? 12.0 : -5.0); digits=1),
                "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#222\">",
            )
            if leg.is_barred
                write(io, "bar(")
                write_xml_escaped(io, leg.label)
                write(io, ')')
            else
                write_xml_escaped(io, leg.label)
            end
            if !isempty(leg.branch_label)
                write(io, '_')
                write_xml_escaped(io, leg.branch_label)
            end
            write(io, "</text>\n")
        end

        # Propagator / kernel / disorder edges with canonical perpendicular offsets
        pair_totals = Dict{Tuple{Int,Int},Int}()
        for e in t.edges
            e.src_site == e.dst_site && continue
            pk = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
            pair_totals[pk] = get(pair_totals, pk, 0) + 1
        end
        edge_counts = Dict{Tuple{Int,Int},Int}()
        for e in t.edges
            pair_key = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
            cnt = get(edge_counts, pair_key, 0) + 1
            edge_counts[pair_key] = cnt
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
                r = 20.0 + 8.0 * (cnt - 1)
                cy = y1 - r
                print(
                    io,
                    "    <circle cx=\"",
                    round(x1; digits=1),
                    "\" cy=\"",
                    round(cy; digits=1),
                    "\" r=\"",
                    r,
                    "\" fill=\"none\" stroke=\"",
                    stroke,
                    "\" stroke-width=\"",
                    sw,
                    '"',
                    dash,
                    "/>\n",
                )
                elbl = _emit_edge(PlainMath(), e)
                print(
                    io,
                    "    <text x=\"",
                    round(x1; digits=1),
                    "\" y=\"",
                    round(cy - r - 4; digits=1),
                    "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"",
                    stroke,
                    "\">",
                )
                write_xml_escaped(io, elbl)
                write(io, "</text>\n")
            else
                m_tot = pair_totals[pair_key]
                # Symmetric canonical offset in the fixed min(u,v) -> max(u,v) frame so
                # anti-parallel edges (u -> v and v -> u) never overlap!
                offset_step = m_tot <= 1 ? 0.0 : ((m_tot + 1) / 2.0 - cnt)
                curve = 36.0 * offset_step
                xa, ya = coords[clamp(pair_key[1], 1, ns)]
                xb, yb = coords[clamp(pair_key[2], 1, ns)]
                cdx, cdy = xb - xa, yb - ya
                chord_len = max(1e-6, hypot(cdx, cdy))
                nx, ny = -cdy / chord_len, cdx / chord_len
                dpath = _svg_edge_path(x1, y1, x2, y2, nx, ny, curve, e.role)
                write(
                    io,
                    "    <path d=\"",
                    dpath,
                    "\" fill=\"none\" stroke=\"",
                    stroke,
                    "\" stroke-width=\"",
                    sw,
                    "\"",
                    dash,
                    marker,
                    "/>\n",
                )
                if e.role === LineRole.Full || e.role === LineRole.Resummed
                    write(
                        io,
                        "    <path d=\"",
                        dpath,
                        "\" fill=\"none\" stroke=\"#fafafa\" stroke-width=\"1.0\"/>\n",
                    )
                end
                lx = (x1 + x2) / 2 + curve * nx * 0.65
                ly = (y1 + y2) / 2 + curve * ny * 0.65 - 4.0
                elbl = _emit_edge(PlainMath(), e)
                print(
                    io,
                    "    <text x=\"",
                    round(lx; digits=1),
                    "\" y=\"",
                    round(ly; digits=1),
                    "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"",
                    stroke,
                    "\">",
                )
                write_xml_escaped(io, elbl)
                write(io, "</text>\n")
            end
        end

        # Vertices & tensor labels
        for v in t.vertices
            vx, vy = coords[clamp(v.site, 1, ns)]
            print(
                io,
                "    <circle cx=\"",
                round(vx; digits=1),
                "\" cy=\"",
                round(vy; digits=1),
                "\" r=\"4.5\" fill=\"#111827\"/>\n",
            )
            if !isempty(v.tensors)
                tlbl = join([_emit_tensor_atom(PlainMath(), a) for a in v.tensors], " ")
                print(
                    io,
                    "    <text x=\"",
                    round(vx; digits=1),
                    "\" y=\"",
                    round(vy + 18; digits=1),
                    "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#0f766e\">",
                )
                write_xml_escaped(io, tlbl)
                write(io, "</text>\n")
            end
        end
        write(io, "  </g>\n")
    end
    if truncated
        print(
            io,
            "  <text x=\"",
            total_w ÷ 2,
            "\" y=\"",
            total_h - 7,
            "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"11\" fill=\"#666\">Showing ",
            max_panels,
            " of ",
            length(all_selected),
            " diagrams (use render(d, SVG) for all)</text>\n",
        )
    end
    write(io, "</svg>\n")
    return String(take!(io))
end

function _ascii_tikz_comment(s::String)::String
    out = IOBuffer()
    for c in s
        sym = Symbol(c)
        if haskey(_GREEK_TYPST, sym)
            write(out, _GREEK_TYPST[sym])
        elseif isascii(c)
            write(out, c)
        elseif c == '⁺'
            write(out, "+")
        elseif c == '⁻'
            write(out, "-")
        elseif c == '̃'
            write(out, "tilde")
        else
            write(out, "?")
        end
    end
    return String(take!(out))
end

function export_cetz(
    doc::DisplayDocument;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    selected = _filter_doc_terms(doc, component)
    io = IOBuffer()
    if standalone
        println(io, "#import \"@preview/cetz:0.3.4\"")
        println(io)
    end
    if isempty(selected)
        println(io, "#cetz.canvas({")
        println(io, "  import cetz.draw: *")
        isempty(caption) || println(io, "  // $(_ascii_tikz_comment(caption))")
        println(io, "})")
        return String(take!(io))
    end
    for (ti, t) in enumerate(selected)
        ti > 1 && println(io)
        println(io, "#cetz.canvas({")
        println(io, "  import cetz.draw: *")
        println(
            io,
            "  // Diagram [$(t.index)] ($(propagator_component_tag(t.component))) sector $(_ascii_tikz_comment(t.sector_label))",
        )
        ns = max(1, t.n_sites)
        coords = _planar_vertex_coords(ns, 0.0, 0.0, 1.5, 1.3; y_down=false)
        wtyp = join([_emit_weight(TypstMath(), w) for w in t.weights], " + ")
        if !isempty(wtyp)
            println(io, "  content((-2.4, 1.85), anchor: \"west\", [\$$wtyp\$])")
        end
        for s in 1:t.n_sites
            sx = round(coords[s][1]; digits=2)
            sy = round(coords[s][2]; digits=2)
            println(
                io,
                "  circle(($sx, $sy), radius: 0.07, fill: black, name: \"v$(t.index)_$s\")",
            )
        end
        legs_per_site = Dict{Int,Int}()
        for leg in t.legs
            s = clamp(leg.site, 1, ns)
            legs_per_site[s] = get(legs_per_site, s, 0) + 1
        end
        seen_per_site = Dict{Int,Int}()
        for leg in t.legs
            s = clamp(leg.site, 1, ns)
            slot_i = get(seen_per_site, s, 0) + 1
            seen_per_site[s] = slot_i
            lsym = _emit_symbol(TypstMath(), Symbol(leg.label))
            lbase = leg.is_barred ? _bar_math_symbol(TypstMath(), lsym) : lsym
            bl = _format_branch_math(TypstMath(), leg.branch_label)
            lmath = _append_math_subscript(TypstMath(), lbase, bl)
            vx, vy = coords[s]
            ex_raw, ey_raw = _planar_leg_endpoint(
                vx, vy, 0.0, 0.0, slot_i, legs_per_site[s], ns, 1.4, 1.1; y_down=false
            )
            ex = round(ex_raw; digits=2)
            ey = round(ey_raw; digits=2)
            ldx, ldy = ex_raw - vx, ey_raw - vy
            llen = hypot(ldx, ldy)
            lx_ext = round(ex_raw + (llen > 1e-9 ? 0.25 * ldx / llen : 0.0); digits=2)
            ly_ext = round(ey_raw + (llen > 1e-9 ? 0.25 * ldy / llen : 0.0); digits=2)
            println(io, "  line(($ex, $ey), \"v$(t.index)_$s\", stroke: 0.9pt)")
            println(io, "  content(($lx_ext, $ly_ext), [\$$lmath\$])")
        end
        pair_totals = Dict{Tuple{Int,Int},Int}()
        for e in t.edges
            e.src_site == e.dst_site && continue
            pk = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
            pair_totals[pk] = get(pair_totals, pk, 0) + 1
        end
        edge_counts = Dict{Tuple{Int,Int},Int}()
        self_counts = Dict{Int,Int}()
        for e in t.edges
            stroke = if e.role === LineRole.Kernel
                boson_style == "boson" ? "(dash: \"dashed\", thickness: 1pt)" : "1pt"
            elseif e.role === LineRole.Disorder
                "(dash: \"dotted\", thickness: 1pt)"
            elseif e.role === LineRole.Full || e.role === LineRole.Resummed
                "1.8pt"
            else
                "1pt"
            end
            elbl = _emit_edge(TypstMath(), e)
            if e.src_site == e.dst_site
                scnt = get(self_counts, e.src_site, 0)
                self_counts[e.src_site] = scnt + 1
                vx, vy = coords[clamp(e.src_site, 1, ns)]
                rad = round(0.55 + 0.25 * scnt; digits=2)
                cy = round(vy + (iseven(scnt) ? rad : -rad); digits=2)
                ly = round(
                    vy + (iseven(scnt) ? (2 * rad + 0.22) : -(2 * rad + 0.22)); digits=2
                )
                vxr = round(vx; digits=2)
                println(io, "  circle(($vxr, $cy), radius: $rad, stroke: $stroke)")
                println(io, "  content(($vxr, $ly), [\$$elbl\$])")
            else
                pair_key = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
                cnt = get(edge_counts, pair_key, 0) + 1
                edge_counts[pair_key] = cnt
                m_tot = pair_totals[pair_key]
                offset_step = m_tot <= 1 ? 0.0 : ((m_tot + 1) / 2.0 - cnt)
                phys_dir = e.src_site < e.dst_site ? offset_step : -offset_step
                ux, uy = coords[clamp(e.src_site, 1, ns)]
                vx, vy = coords[clamp(e.dst_site, 1, ns)]
                mx, my = 0.5 * (ux + vx), 0.5 * (uy + vy)
                dx, dy = vx - ux, vy - uy
                elen = hypot(dx, dy)
                nx, ny = elen > 1e-9 ? (-dy / elen, dx / elen) : (0.0, 1.0)
                directed = !(e.role === LineRole.Kernel || e.role === LineRole.Disorder)
                mark_opt = directed ? ", mark: (pos: 0.55, end: \">\")" : ""
                if abs(phys_dir) < 1e-6
                    println(
                        io,
                        "  line(\"v$(t.index)_$(e.src_site)\", \"v$(t.index)_$(e.dst_site)\"$(mark_opt), stroke: $stroke)",
                    )
                    lx = round(mx + 0.22 * nx; digits=2)
                    ly = round(my + 0.22 * ny; digits=2)
                    println(io, "  content(($lx, $ly), [\$$elbl\$])")
                else
                    bulge = 0.85 * phys_dir
                    cx = round(mx + bulge * nx; digits=2)
                    cy = round(my + bulge * ny; digits=2)
                    println(
                        io,
                        "  bezier(\"v$(t.index)_$(e.src_site)\", \"v$(t.index)_$(e.dst_site)\", ($cx, $cy)$(mark_opt), stroke: $stroke)",
                    )
                    lx = round(mx + (0.65 * bulge + sign(phys_dir) * 0.24) * nx; digits=2)
                    ly = round(my + (0.65 * bulge + sign(phys_dir) * 0.24) * ny; digits=2)
                    println(io, "  content(($lx, $ly), [\$$elbl\$])")
                end
            end
        end
        (ti == 1 && !isempty(caption)) &&
            println(io, "  // $(_ascii_tikz_comment(caption))")
        println(io, "})")
    end
    return String(take!(io))
end

function export_tikz(
    doc::DisplayDocument;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    selected = _filter_doc_terms(doc, component)
    io = IOBuffer()
    if standalone
        println(io, "\\documentclass[tikz,border=4pt]{standalone}")
        println(io, "\\usepackage{amsmath}")
        println(io, "\\usepackage[compat=1.1.0]{tikz-feynman}")
        println(io, "\\begin{document}")
    end
    if isempty(selected)
        println(io, "\\begin{tikzpicture}")
        isempty(caption) || println(io, "  % $(_ascii_tikz_comment(caption))")
        println(io, "\\end{tikzpicture}")
    else
        for (ti, t) in enumerate(selected)
            ti > 1 && println(io)
            println(io, "\\begin{tikzpicture}")
            println(io, "  \\begin{feynman}")
            println(
                io,
                "    % Diagram [$(t.index)] ($(propagator_component_tag(t.component))) sector $(_ascii_tikz_comment(t.sector_label))",
            )
            ns = max(1, t.n_sites)
            coords = _planar_vertex_coords(ns, 0.0, 0.0, 1.5, 1.3; y_down=false)
            wtex = join([_emit_weight(LatexMath(), w) for w in t.weights], " + ")
            if !isempty(wtex)
                println(io, "    % weight = $(_ascii_tikz_comment(wtex))")
                println(io, "    \\node[anchor=west] at (-2.4, 1.85) {\$$wtex\$};")
            end
            for s in 1:t.n_sites
                sx = round(coords[s][1]; digits=2)
                sy = round(coords[s][2]; digits=2)
                println(io, "    \\vertex (v$(t.index)_$s) at ($sx, $sy);")
            end
            legs_per_site = Dict{Int,Int}()
            for leg in t.legs
                s = clamp(leg.site, 1, ns)
                legs_per_site[s] = get(legs_per_site, s, 0) + 1
            end
            seen_per_site = Dict{Int,Int}()
            for leg in t.legs
                s = clamp(leg.site, 1, ns)
                slot_i = get(seen_per_site, s, 0) + 1
                seen_per_site[s] = slot_i
                lsym = _emit_symbol(LatexMath(), Symbol(leg.label))
                lbase = leg.is_barred ? _bar_math_symbol(LatexMath(), lsym) : lsym
                bl = _format_branch_math(LatexMath(), leg.branch_label)
                lmath = _append_math_subscript(LatexMath(), lbase, bl)
                vx, vy = coords[s]
                ex_raw, ey_raw = _planar_leg_endpoint(
                    vx, vy, 0.0, 0.0, slot_i, legs_per_site[s], ns, 1.4, 1.1; y_down=false
                )
                ex = round(ex_raw; digits=2)
                ey = round(ey_raw; digits=2)
                println(
                    io,
                    "    \\vertex (ext$(t.index)_$(leg.leg_id)) at ($ex, $ey) {\$$lmath\$};",
                )
            end
            println(io, "    \\diagram* {")
            for leg in t.legs
                println(
                    io, "      (ext$(t.index)_$(leg.leg_id)) -- (v$(t.index)_$(leg.site)),"
                )
            end
            pair_totals = Dict{Tuple{Int,Int},Int}()
            for e in t.edges
                e.src_site == e.dst_site && continue
                pk = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
                pair_totals[pk] = get(pair_totals, pk, 0) + 1
            end
            edge_counts = Dict{Tuple{Int,Int},Int}()
            self_counts = Dict{Int,Int}()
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
                if e.src_site == e.dst_site
                    scnt = get(self_counts, e.src_site, 0)
                    self_counts[e.src_site] = scnt + 1
                    dist = round(1.3 + 0.5 * scnt; digits=2)
                    in_ang, out_ang = iseven(scnt) ? (135, 45) : (225, 315)
                    println(
                        io,
                        "      (v$(t.index)_$(e.src_site)) -- [$style, loop, min distance=$(dist)cm, in=$in_ang, out=$out_ang, edge label={\$$elbl\$}] (v$(t.index)_$(e.dst_site)),",
                    )
                else
                    pair_key = (min(e.src_site, e.dst_site), max(e.src_site, e.dst_site))
                    cnt = get(edge_counts, pair_key, 0) + 1
                    edge_counts[pair_key] = cnt
                    m_tot = pair_totals[pair_key]
                    # Canonical physical bend side in min(u,v) -> max(u,v) frame, flipped
                    # when e.src_site > e.dst_site so reversed edges never collide.
                    offset_step = m_tot <= 1 ? 0.0 : ((m_tot + 1) / 2.0 - cnt)
                    phys_dir = e.src_site < e.dst_site ? offset_step : -offset_step
                    bend_opt = if abs(phys_dir) < 1e-6
                        ""
                    elseif m_tot == 2
                        phys_dir > 0 ? ", half left" : ", half right"
                    else
                        ang = round(Int, min(80.0, 32.0 * abs(phys_dir)))
                        phys_dir > 0 ? ", bend left=$ang" : ", bend right=$ang"
                    end
                    println(
                        io,
                        "      (v$(t.index)_$(e.src_site)) -- [$style$bend_opt, edge label={\$$elbl\$}] (v$(t.index)_$(e.dst_site)),",
                    )
                end
            end
            println(io, "    };")
            println(io, "  \\end{feynman}")
            (ti == 1 && !isempty(caption)) &&
                println(io, "  % $(_ascii_tikz_comment(caption))")
            println(io, "\\end{tikzpicture}")
        end
    end
    standalone && println(io, "\\end{document}")
    return String(take!(io))
end

function _dot_escape(s::AbstractString)::String
    return replace(String(s), "\\" => "\\\\", "\"" => "\\\"")
end

function export_dot(
    doc::DisplayDocument;
    graph_name::String="FeynmanDiagram",
    component::ComponentArg=AllComponents(),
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
            "    label=\"$(_dot_escape("[$(t.index)] $(propagator_component_tag(t.component)) sector $(t.sector_label)"))\";",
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

function Base.show(io::IO, ::MIME"text/latex", Σ::NambuSelfEnergy)
    show(io, MIME"text/latex"(), Rendered{LaTeX}(latex_string(Σ)))
    return nothing
end

for T in (QExpr, Action, ResummedPropagator, WignerJet, ContourBlock, Line)
    @eval function Base.show(io::IO, ::MIME"text/latex", x::$T)
        show(io, MIME"text/latex"(), Rendered{LaTeX}(latex_string(x)))
        return nothing
    end
end

for T in (
    QExpr,
    Action,
    DiagramExpr,
    NambuSelfEnergy,
    ResummedPropagator,
    CollisionKernel,
    WignerJet,
    ContourBlock,
    Line,
)
    @eval function Base.show(io::IO, ::MIME"text/typst", x::$T)
        show(io, MIME"text/typst"(), Rendered{Typst}(typst_string(x)))
        return nothing
    end
end

function _join_signed_terms(parts::Vector{String})::String
    isempty(parts) && return "0"
    io = IOBuffer()
    for (i, p) in enumerate(parts)
        if i == 1
            write(io, p)
        elseif startswith(p, "-")
            write(io, " - ", p[nextind(p, firstindex(p)):lastindex(p)])
        else
            write(io, " + ", p)
        end
    end
    return String(take!(io))
end

function _emit_qexpr_math(fmt::AbstractMathFormat, e::QExpr)::String
    fmt isa PlainMath && return sprint(show, MIME"text/plain"(), e)
    isempty(e.terms) && return "0"
    parts = String[]
    mul = fmt isa LatexMath ? " \\, " : " "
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
        w_body = _join_signed_terms(w_parts)
        f_parts = String[_emit_field_atom_math(fmt, fa) for fa in mono.fields]
        if isempty(f_parts)
            push!(parts, w_body)
        else
            needs_p = length(w_parts) > 1 || _has_top_level_addsub(w_body)
            w_str = needs_p ? string("(", w_body, ")") : w_body
            if w_str == "1"
                push!(parts, join(f_parts, mul))
            elseif w_str == "-1"
                push!(parts, string("-", join(f_parts, mul)))
            else
                push!(parts, string(w_str, mul, join(f_parts, mul)))
            end
        end
    end
    return _join_signed_terms(parts)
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
    return _join_signed_terms(parts)
end
latex_string(A::Action)::String = _action_math_string(LatexMath(), A)
typst_string(A::Action)::String = _action_math_string(TypstMath(), A)
function latex_string(W::ResummedPropagator)::String
    w_sym = _emit_symbol(LatexMath(), W.name)
    b_sym = _emit_symbol(LatexMath(), W.bare.name)
    return string(w_sym, " = ", b_sym, " + ", b_sym, " \\, \\Pi \\, ", w_sym)
end
function typst_string(W::ResummedPropagator)::String
    w_sym = _emit_symbol(TypstMath(), W.name)
    b_sym = _emit_symbol(TypstMath(), W.bare.name)
    return string(w_sym, " = ", b_sym, " + ", b_sym, " Pi ", w_sym)
end

function _emit_doc_block_for_comp(
    fmt::Union{LatexMath,TypstMath}, doc::DisplayDocument, comp::PropagatorComponent.T
)::String
    selected = if comp === PropagatorComponent.General
        doc.terms
    else
        DisplayTerm[t for t in doc.terms if t.component === comp]
    end
    isempty(selected) && return "0"
    io = IOBuffer()
    _emit_doc_terms_math(io, fmt, selected)
    return String(take!(io))
end

function _nambu_component_order(
    docs::NTuple{4,DisplayDocument}
)::Vector{PropagatorComponent.T}
    seen = Set{PropagatorComponent.T}()
    raw = PropagatorComponent.T[]
    for doc in docs
        for t in doc.terms
            if !(t.component in seen)
                push!(seen, t.component)
                push!(raw, t.component)
            end
        end
    end
    ordered = PropagatorComponent.T[]
    for canonical in (
        PropagatorComponent.Retarded,
        PropagatorComponent.Advanced,
        PropagatorComponent.Keldysh,
        PropagatorComponent.TimeOrdered,
        PropagatorComponent.AntiTimeOrdered,
        PropagatorComponent.Lesser,
        PropagatorComponent.Greater,
        PropagatorComponent.Matsubara,
    )
        if canonical in seen
            push!(ordered, canonical)
        end
    end
    for c in raw
        c in ordered || push!(ordered, c)
    end
    return ordered
end

function _emit_nambu_math(fmt::Union{LatexMath,TypstMath}, Σ::NambuSelfEnergy)::String
    docs = (
        project_display(Σ.normal),
        project_display(Σ.anomalous),
        project_display(Σ.anomalous_bar),
        project_display(Σ.normal_transpose),
    )
    comps = _nambu_component_order(docs)
    if length(comps) <= 1
        c = isempty(comps) ? PropagatorComponent.General : comps[1]
        e11 = _emit_doc_block_for_comp(fmt, docs[1], c)
        e12 = _emit_doc_block_for_comp(fmt, docs[2], c)
        e21 = _emit_doc_block_for_comp(fmt, docs[3], c)
        e22 = _emit_doc_block_for_comp(fmt, docs[4], c)
        if fmt isa LatexMath
            return string(
                "\\begin{pmatrix} ",
                e11,
                " & ",
                e12,
                " \\\\ ",
                e21,
                " & ",
                e22,
                " \\end{pmatrix}",
            )
        else
            return string("mat(", e11, ", ", e12, "; ", e21, ", ", e22, ")")
        end
    end
    rows = String[]
    for c in comps
        cp = _emit_component(fmt, c)
        e11 = _emit_doc_block_for_comp(fmt, docs[1], c)
        e12 = _emit_doc_block_for_comp(fmt, docs[2], c)
        e21 = _emit_doc_block_for_comp(fmt, docs[3], c)
        e22 = _emit_doc_block_for_comp(fmt, docs[4], c)
        if fmt isa LatexMath
            push!(
                rows,
                string(
                    "\\Sigma^{",
                    cp,
                    "}_{\\text{Nambu}} &= \\begin{pmatrix} ",
                    e11,
                    " & ",
                    e12,
                    " \\\\ ",
                    e21,
                    " & ",
                    e22,
                    " \\end{pmatrix}",
                ),
            )
        else
            push!(
                rows,
                string(
                    "Sigma^(",
                    cp,
                    ")_(\"Nambu\") &= mat(",
                    e11,
                    ", ",
                    e12,
                    "; ",
                    e21,
                    ", ",
                    e22,
                    ")",
                ),
            )
        end
    end
    if fmt isa LatexMath
        return string("\\begin{aligned}\n", join(rows, " \\\\\n"), "\n\\end{aligned}")
    else
        return join(rows, " \\\n")
    end
end

latex_string(Σ::NambuSelfEnergy)::String = _emit_nambu_math(LatexMath(), Σ)
typst_string(Σ::NambuSelfEnergy)::String = _emit_nambu_math(TypstMath(), Σ)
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

function _latex_text_cmd_to_typst(s::String, cmd::String)::String
    needle = string(cmd, "{")
    while true
        r = findfirst(needle, s)
        r === nothing && return s
        open_i = last(r)
        close_i = _find_matching_brace(s, open_i)
        close_i == 0 && return s
        inner = s[nextind(s, open_i):prevind(s, close_i)]
        inner_clean = replace(inner, "\\_" => "_")
        prefix = first(r) > firstindex(s) ? s[firstindex(s):prevind(s, first(r))] : ""
        suffix = close_i < lastindex(s) ? s[nextind(s, close_i):lastindex(s)] : ""
        s = string(prefix, "\"", inner_clean, "\"", suffix)
    end
end

function _latex_to_typst_math(s_in::String)::String
    s = s_in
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
    s = replace(s, "\\qquad" => " ")
    s = replace(s, "\\quad" => " ")
    # Convert balanced (possibly nested) \frac{num}{den} -> (num)/(den)
    s = _latex_fracs_to_typst(s)
    # Convert \text{...}, \mathrm{...}, \operatorname{...} -> "..."
    s = _latex_text_cmd_to_typst(s, "\\operatorname")
    s = _latex_text_cmd_to_typst(s, "\\mathrm")
    s = _latex_text_cmd_to_typst(s, "\\text")
    s = replace(s, "\\int_" => " integral_")
    s = replace(s, "\\left[" => "[")
    s = replace(s, "\\right]" => "]")
    s = replace(s, "\\left(" => "(")
    s = replace(s, "\\right)" => ")")
    # Convert LaTeX Greek commands in descending length order
    for (g_sym, l_cmd) in GREEK_LATEX_SORTED
        t_cmd = get(_GREEK_TYPST, g_sym, string(g_sym))
        s = replace(s, l_cmd => t_cmd)
    end
    s = replace(s, "\\tilde{" => "tilde(")
    s = replace(s, "\\bar{" => "macron(")
    # Convert remaining LaTeX grouping braces { ... } -> ( ... )
    s = replace(s, "{" => "(")
    s = replace(s, "}" => ")")
    s = _replace_greek_identifiers(s, TypstMath())
    s = _sanitize_typst_math_identifiers(s)
    return strip(replace(s, r"[ \t]{2,}" => " "))
end

function typst_string(C::CollisionKernel)::String
    return _latex_to_typst_math(latex_string(C))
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

_emit_jet_val(fmt::AbstractMathFormat, v::Rational)::String = _emit_rational(fmt, v)
_emit_jet_val(::AbstractMathFormat, v::Real)::String = string(v)
function _emit_jet_val(fmt::AbstractMathFormat, v::Complex)::String
    re, imv = real(v), imag(v)
    iszero(imv) && return _emit_jet_val(fmt, re)
    if iszero(re)
        imv == 1 && return "i"
        imv == -1 && return "-i"
        return string(_emit_jet_val(fmt, imv), " i")
    end
    av = abs(imv)
    im_str = av == 1 ? "i" : string(_emit_jet_val(fmt, av), " i")
    return string(_emit_jet_val(fmt, re), imv >= 0 ? " + " : " - ", im_str)
end
function _emit_jet_val(fmt::AbstractMathFormat, v::AbstractMatrix)::String
    nrows, ncols = size(v)
    rows = String[]
    sizehint!(rows, nrows)
    col_sep = fmt isa LatexMath ? " & " : ", "
    for r in 1:nrows
        push!(rows, join([_emit_jet_val(fmt, v[r, c]) for c in 1:ncols], col_sep))
    end
    if fmt isa LatexMath
        return string("\\begin{pmatrix} ", join(rows, " \\\\ "), " \\end{pmatrix}")
    elseif fmt isa TypstMath
        return string("mat(", join(rows, "; "), ")")
    end
    return string(v)
end
function _emit_jet_val(fmt::AbstractMathFormat, v::AbstractVector)::String
    elems = String[_emit_jet_val(fmt, el) for el in v]
    if fmt isa LatexMath
        return string("\\begin{pmatrix} ", join(elems, " \\\\ "), " \\end{pmatrix}")
    elseif fmt isa TypstMath
        return string("mat(", join(elems, "; "), ")")
    end
    return string(v)
end
function _emit_jet_val(fmt::AbstractMathFormat, v::Tuple)::String
    return string("(", join([_emit_jet_val(fmt, el) for el in v], ", "), ")")
end
function _emit_jet_val(fmt::AbstractMathFormat, v)::String
    s = string(v)
    if fmt isa LatexMath || fmt isa TypstMath
        s = replace(s, r"(\d)im\b" => s"\1 i")
        s = replace(s, r"(?<![A-Za-z_])im\b" => "i")
    end
    return s
end

function latex_string(j::WignerJet{O})::String where {O}
    fmt = LatexMath()
    O == 0 && return string("W = ", _emit_jet_val(fmt, j.value))
    O == 1 && return string(
        "W = ",
        _emit_jet_val(fmt, j.value),
        ", \\; \\partial_X W = ",
        _emit_jet_val(fmt, j.dX),
        ", \\; \\partial_p W = ",
        _emit_jet_val(fmt, j.dp),
    )
    return string(
        "W = ",
        _emit_jet_val(fmt, j.value),
        ", \\; \\partial_X W = ",
        _emit_jet_val(fmt, j.dX),
        ", \\; \\partial_p W = ",
        _emit_jet_val(fmt, j.dp),
        ", \\; \\partial_X^2 W = ",
        _emit_jet_val(fmt, j.d2XX),
        ", \\; \\partial_X\\partial_p W = ",
        _emit_jet_val(fmt, j.d2Xp),
        ", \\; \\partial_p^2 W = ",
        _emit_jet_val(fmt, j.d2pp),
    )
end
function typst_string(j::WignerJet{O})::String where {O}
    fmt = TypstMath()
    O == 0 && return string("W = ", _emit_jet_val(fmt, j.value))
    O == 1 && return string(
        "W = ",
        _emit_jet_val(fmt, j.value),
        ", partial_X W = ",
        _emit_jet_val(fmt, j.dX),
        ", partial_p W = ",
        _emit_jet_val(fmt, j.dp),
    )
    return string(
        "W = ",
        _emit_jet_val(fmt, j.value),
        ", partial_X W = ",
        _emit_jet_val(fmt, j.dX),
        ", partial_p W = ",
        _emit_jet_val(fmt, j.dp),
        ", partial_X^2 W = ",
        _emit_jet_val(fmt, j.d2XX),
        ", partial_X partial_p W = ",
        _emit_jet_val(fmt, j.d2Xp),
        ", partial_p^2 W = ",
        _emit_jet_val(fmt, j.d2pp),
    )
end
function latex_string(G::ContourBlock)::String
    return string("G_{", _contour_math_label(LatexMath(), G.contour), "}")
end
function typst_string(G::ContourBlock)::String
    return string("G_(", _contour_math_label(TypstMath(), G.contour), ")")
end

function emit_line_math(fmt::Union{LatexMath,TypstMath}, h::Line)::String
    is_field_line(h.role) || return _emit_symbol(fmt, h.name)
    head = if h.pairing === PropagatorPairing.Normal && h.role === LineRole.Full
        "G"
    elseif h.pairing === PropagatorPairing.Normal
        "G_0"
    elseif h.pairing === PropagatorPairing.Anomalous
        "F"
    else
        fmt isa LatexMath ? "\\bar{F}" : "macron(F)"
    end
    f1 = _emit_symbol(fmt, name(h.a))
    sub = if isequal(h.a, h.b)
        f1
    else
        string(f1, ",", _emit_symbol(fmt, name(h.b)))
    end
    if head == "G_0"
        return fmt isa LatexMath ? string("G_{0,", sub, "}") : string("G_(0,", sub, ")")
    end
    return _append_math_subscript(fmt, head, sub)
end
latex_string(h::Line)::String = emit_line_math(LatexMath(), h)
typst_string(h::Line)::String = emit_line_math(TypstMath(), h)

function latex_string(e::OnePointEOM)::String
    t_str = iszero(e.tree) ? "0" : latex_string(e.tree)
    q_str = isempty(e.quantum) ? "0" : latex_string(e.quantum)
    return string(t_str, " + ", q_str, " = 0")
end
function typst_string(e::OnePointEOM)::String
    t_str = iszero(e.tree) ? "0" : typst_string(e.tree)
    q_str = isempty(e.quantum) ? "0" : typst_string(e.quantum)
    return string(t_str, " + ", q_str, " = 0")
end

latex_string(B::BetheSalpeterResummation)::String = latex_string(B.resummed)
typst_string(B::BetheSalpeterResummation)::String = typst_string(B.resummed)

function latex_string(Gp::NambuPropagator)::String
    return string(
        "\\begin{pmatrix} ",
        latex_string(Gp.normal),
        " & ",
        latex_string(Gp.anomalous),
        " \\\\ ",
        latex_string(Gp.anomalous_bar),
        " & ",
        latex_string(Gp.normal_transpose),
        " \\end{pmatrix}",
    )
end
function typst_string(Gp::NambuPropagator)::String
    return string(
        "mat(",
        typst_string(Gp.normal),
        ", ",
        typst_string(Gp.anomalous),
        "; ",
        typst_string(Gp.anomalous_bar),
        ", ",
        typst_string(Gp.normal_transpose),
        ")",
    )
end

function latex_string(W::NambuResummedPropagator)::String
    n = _emit_symbol(LatexMath(), W.name)
    return string(n, " = \\bigl( G_0^{-1} - \\hat{\\Sigma} \\bigr)^{-1}")
end
function typst_string(W::NambuResummedPropagator)::String
    n = _emit_symbol(TypstMath(), W.name)
    return string(n, " = ( G_0^(-1) - hat(Sigma) )^(-1)")
end

function _emit_nonlocal_collision_math(
    fmt::Union{LatexMath,TypstMath}, C::NonlocalCollisionKernel
)::String
    f = _emit_symbol(fmt, name(C.target))
    if isempty(C.terms)
        return if fmt isa LatexMath
            string("\\mathcal{C}_{", f, "} = 0")
        else
            string("cal(C)_(", f, ") = 0")
        end
    end
    parts = String[]
    dot_op = fmt isa LatexMath ? " \\cdot " : " dot "
    for term in C.terms
        kstr = join(
            [
                string(_emit_symbol(fmt, kf.name), "(", string(kf.momentum), ")") for
                kf in term.kernels
            ],
            " ",
        )
        pstr = sprint(show, MIME"text/plain"(), term.polynomial)
        push!(parts, isempty(kstr) ? pstr : string(kstr, dot_op, pstr))
    end
    sep = fmt isa LatexMath ? " + " : " + "
    lhs = if fmt isa LatexMath
        string("\\mathcal{C}_{", f, "} = ")
    else
        string("cal(C)_(", f, ") = ")
    end
    return string(lhs, join(parts, sep))
end
latex_string(C::Collision)::String = latex_string(C.kernel)
typst_string(C::Collision)::String = typst_string(C.kernel)
project_display(C::Collision{<:CollisionKernel})::DisplayDocument =
    project_display(C.kernel)

function Base.show(io::IO, ::MIME"text/plain", C::Collision)
    field = target_family(C).name
    if isempty(C.kernel)
        print(io, "Collision of ", field, ": 0")
    else
        show(io, MIME"text/plain"(), C.kernel)
    end
    C.is_pinched && print(
        io,
        "\nA pinched sector was left out of this kernel; regular_branch(C) accepts that.",
    )
    return nothing
end
function Base.show(io::IO, C::Collision)
    return print(
        io, "Collision(", target_family(C).name, ", ", length(C.kernel), " sectors)"
    )
end
function Base.show(io::IO, ::MIME"text/latex", C::Collision)
    return show(io, MIME"text/latex"(), Rendered{LaTeX}(latex_string(C)))
end
function Base.show(io::IO, ::MIME"text/typst", C::Collision)
    return show(io, MIME"text/typst"(), Rendered{Typst}(typst_string(C)))
end

latex_string(C::NonlocalCollisionKernel)::String =
    _emit_nonlocal_collision_math(LatexMath(), C)
typst_string(C::NonlocalCollisionKernel)::String =
    _emit_nonlocal_collision_math(TypstMath(), C)

function _emit_plain_text_in_math(fmt::Union{LatexMath,TypstMath}, x)::String
    s = replace(sprint(show, MIME"text/plain"(), x), "\n" => "; ")
    if fmt isa LatexMath
        esc = replace(s, "\\" => "\\textbackslash ", "_" => "\\_", "%" => "\\%")
        return string("\\text{", esc, "}")
    else
        esc = replace(s, "\"" => "\\\"")
        return string("\"", esc, "\"")
    end
end

for T in (
    FiniteWidthFrequencyCollision,
    MultiSectorFiniteWidthCollision,
    ReducedFrequencyCollision,
    InvariantReport,
    InvariantCheckResult,
)
    @eval begin
        latex_string(x::$T)::String = _emit_plain_text_in_math(LatexMath(), x)
        typst_string(x::$T)::String = _emit_plain_text_in_math(TypstMath(), x)
    end
end

function latex_string(x)::String
    return throw(
        ArgumentError("render format LaTeX is not supported for $(typeof(x)); use Plain")
    )
end
function typst_string(x)::String
    return throw(
        ArgumentError("render format Typst is not supported for $(typeof(x)); use Plain")
    )
end

struct CurriedRenderer{F<:AbstractRenderFormat,KW<:NamedTuple}
    format::F
    kwargs::KW
end
(r::CurriedRenderer)(x) = render(x, r.format; r.kwargs...)

@inline function _reject_io_render(x, fmt)
    x isa IO && throw(
        ArgumentError(
            "render(io, $(fmt)) is missing the object to render; call render(io, x, $(fmt)) instead",
        ),
    )
    return nothing
end

"""
    render(x, format=Plain; kwargs...) -> Rendered{F}
    render(io::IO, x, format; kwargs...) -> Nothing
    render(format; kwargs...) -> CurriedRenderer

Render any Keldysh CAS object to a concrete [`AbstractRenderFormat`](@ref): [`Plain`](@ref),
[`LaTeX`](@ref), [`Typst`](@ref), [`CeTZ`](@ref), [`SVG`](@ref), [`TikZ`](@ref), or
[`DOT`](@ref) (accepting both the type and an instance). Calling `render(LaTeX)` returns a
curried `|>` combinator `x -> render(x, LaTeX; kwargs...)`.

External render formats subtype [`AbstractRenderFormat`](@ref) and implement
`KeldyshContraction.render(x, ::MyFormat; kwargs...) -> Rendered{MyFormat}`; the type-arg
form `render(x, MyFormat; kwargs...)`, curried `render(MyFormat; kwargs...)`, and stream
form `render(io, x, MyFormat; kwargs...)` then work automatically.

Returns a [`Rendered`](@ref) `AbstractString` wrapper with native rich `MIME` display in
notebooks.
"""
function render(format::RenderFormatArg; kwargs...)
    return CurriedRenderer(as_render_format(format), NamedTuple(kwargs))
end

function render(x; kwargs...)
    return render(x, Plain(); kwargs...)
end

function render(x, ::Type{F}; kwargs...) where {F<:AbstractRenderFormat}
    _reject_io_render(x, F)
    return render(x, F(); kwargs...)
end

function render(x, ::Plain; kwargs...)
    _reject_io_render(x, Plain)
    return Rendered{Plain}(sprint(show, MIME"text/plain"(), x))
end

function render(x, ::LaTeX; kwargs...)
    _reject_io_render(x, LaTeX)
    return Rendered{LaTeX}(latex_string(x))
end

function render(x, ::Typst; kwargs...)
    _reject_io_render(x, Typst)
    return Rendered{Typst}(typst_string(x))
end

function render(
    x,
    ::CeTZ;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)
    _reject_io_render(x, CeTZ)
    (x isa DiagramExpr || x isa DisplayDocument) || throw(
        ArgumentError(
            "render format CeTZ is only supported for DiagramExpr (got $(typeof(x))); use Plain, LaTeX, or Typst",
        ),
    )
    return Rendered{CeTZ}(to_cetz(x; standalone, component, caption, boson_style))
end

function render(
    x,
    ::TikZ;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)
    _reject_io_render(x, TikZ)
    (x isa DiagramExpr || x isa DisplayDocument) || throw(
        ArgumentError(
            "render format TikZ is only supported for DiagramExpr (got $(typeof(x))); use Plain, LaTeX, or Typst",
        ),
    )
    return Rendered{TikZ}(to_tikz(x; standalone, component, caption, boson_style))
end

function render(
    x,
    ::DOT;
    graph_name::String="FeynmanDiagram",
    component::ComponentArg=AllComponents(),
    caption::String="",
)
    _reject_io_render(x, DOT)
    (x isa DiagramExpr || x isa DisplayDocument) || throw(
        ArgumentError(
            "render format DOT is only supported for DiagramExpr (got $(typeof(x))); use Plain, LaTeX, or Typst",
        ),
    )
    return Rendered{DOT}(to_dot(x; graph_name, component, caption))
end

function render(
    x,
    ::SVG;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::ComponentArg=AllComponents(),
    caption::String="",
)
    _reject_io_render(x, SVG)
    (x isa DiagramExpr || x isa DisplayDocument) || throw(
        ArgumentError(
            "render format SVG is only supported for DiagramExpr (got $(typeof(x))); use Plain, LaTeX, or Typst",
        ),
    )
    return Rendered{SVG}(to_svg(x; width, height, columns, component, caption))
end

function render(x, format::AbstractRenderFormat; kwargs...)
    _reject_io_render(x, typeof(format))
    return throw(
        ArgumentError(
            "no render method defined for format $(typeof(format)); implement `KeldyshContraction.render(x, ::$(typeof(format)); kwargs...)`",
        ),
    )
end

function render(io::IO, x, format::RenderFormatArg; kwargs...)::Nothing
    write(io, render(x, format; kwargs...))
    return nothing
end

function to_svg(
    d::DisplayDocument;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::ComponentArg=AllComponents(),
    caption::String="",
)::String
    return export_svg(d; width, height, columns, component, caption)
end
function to_svg(
    d::DiagramExpr;
    width::Int=360,
    height::Int=220,
    columns::Int=2,
    component::ComponentArg=AllComponents(),
    caption::String="",
)::String
    return export_svg(project_display(d); width, height, columns, component, caption)
end

function to_cetz(
    d::DisplayDocument;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    return export_cetz(d; standalone, component, caption, boson_style)
end
function to_cetz(
    d::DiagramExpr;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    return export_cetz(project_display(d); standalone, component, caption, boson_style)
end

function to_tikz(
    d::DisplayDocument;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    return export_tikz(d; standalone, component, caption, boson_style)
end
function to_tikz(
    d::DiagramExpr;
    standalone::Bool=false,
    component::ComponentArg=AllComponents(),
    caption::String="",
    boson_style::String="boson",
)::String
    return export_tikz(project_display(d); standalone, component, caption, boson_style)
end

function to_dot(
    d::DisplayDocument;
    graph_name::String="FeynmanDiagram",
    component::ComponentArg=AllComponents(),
    caption::String="",
)::String
    return export_dot(d; graph_name, component, caption)
end
function to_dot(
    d::DiagramExpr;
    graph_name::String="FeynmanDiagram",
    component::ComponentArg=AllComponents(),
    caption::String="",
)::String
    return export_dot(project_display(d); graph_name, component, caption)
end

function Base.show(io::IO, h::Line)
    if !is_field_line(h.role)
        write(io, string(h.name))
        return nothing
    end
    head = if h.pairing === PropagatorPairing.Normal && h.role === LineRole.Full
        "G"
    elseif h.pairing === PropagatorPairing.Normal
        "G0"
    elseif h.pairing === PropagatorPairing.Anomalous
        "F"
    else
        "Fbar"
    end
    n1 = string(name(h.a))
    if isequal(h.a, h.b)
        write(io, head, "(", n1, ")")
    else
        write(io, head, "(", n1, ", ", string(name(h.b)), ")")
    end
    return nothing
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
