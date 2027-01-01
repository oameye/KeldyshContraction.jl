# Unified expression-first Keldysh algebra (`QExpr <: AbstractWeightedSum{FieldMonomial}`)
# and structured `Action(contour, S_bg, S_lin, S0, S_int)` backed by `ExactScalars.ExactScalar`.

#########################
#     FieldMonomial
#########################

function _canonicalize_field_atoms!(fs::Vector{FieldAtom})::Int8
    sign = Int8(1)
    n = length(fs)
    @inbounds for i in 2:n
        j = i
        while j > 1 && isless(fs[j], fs[j - 1])
            if is_fermionic(fs[j - 1]) && is_fermionic(fs[j])
                sign = -sign
            end
            fs[j - 1], fs[j] = fs[j], fs[j - 1]
            j -= 1
        end
    end
    @inbounds for i in 2:n
        if is_fermionic(fs[i]) && isequal(fs[i - 1], fs[i])
            return Int8(0)
        end
    end
    return sign
end

"""Canonical Grassmann-ordered product of [`FieldAtom`](@ref)s with cached hash."""
struct FieldMonomial
    fields::Vector{FieldAtom}
    cached_hash::UInt
end

const EMPTY_FIELD_ATOMS = FieldAtom[]
const EMPTY_FIELD_MONOMIAL = FieldMonomial(
    EMPTY_FIELD_ATOMS, hash(FieldMonomial, hash(EMPTY_FIELD_ATOMS))
)

function _make_field_monomial(raw::Vector{FieldAtom})::Tuple{Int8,FieldMonomial}
    isempty(raw) && return (Int8(1), EMPTY_FIELD_MONOMIAL)
    fs = copy(raw)
    s = _canonicalize_field_atoms!(fs)
    iszero(s) && return (Int8(0), EMPTY_FIELD_MONOMIAL)
    return (s, FieldMonomial(fs, hash(FieldMonomial, hash(fs))))
end

Base.isempty(m::FieldMonomial) = isempty(m.fields)
Base.length(m::FieldMonomial) = length(m.fields)
function Base.isequal(a::FieldMonomial, b::FieldMonomial)::Bool
    a.cached_hash == b.cached_hash || return false
    return isequal(a.fields, b.fields)
end
Base.:(==)(a::FieldMonomial, b::FieldMonomial) = isequal(a, b)
Base.hash(m::FieldMonomial, h::UInt) = hash(m.cached_hash, h)
Base.isless(a::FieldMonomial, b::FieldMonomial)::Bool = _vec_isless(a.fields, b.fields)

#########################
#         QExpr
#########################

function _normalize_qexpr_pairs(
    raw::Vector{Pair{FieldMonomial,WeightExpr}}
)::Vector{Pair{FieldMonomial,WeightExpr}}
    nonzeros = Pair{FieldMonomial,WeightExpr}[(k => w) for (k, w) in raw if !iszero(w)]
    isempty(nonzeros) && return Pair{FieldMonomial,WeightExpr}[]
    stable_sort_by!(nonzeros, first)
    out = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(out, length(nonzeros))
    cur_k = nonzeros[1].first
    cur_w = nonzeros[1].second
    @inbounds for i in 2:length(nonzeros)
        k, w = nonzeros[i]
        if isequal(k, cur_k)
            cur_w = cur_w + w
        else
            !iszero(cur_w) && push!(out, cur_k => cur_w)
            cur_k = k
            cur_w = w
        end
    end
    !iszero(cur_w) && push!(out, cur_k => cur_w)
    return out
end

"""
    QExpr <: AbstractWeightedSum{FieldMonomial}

Unified expression-first Keldysh algebra value holding a canonical sum of field monomials
with exact weights and contour provenance.

Carries `FieldMonomial => WeightExpr` pairs alongside `ContourMeta` (contour geometry,
active basis, and auto-derived normalization).
"""
struct QExpr <: AbstractWeightedSum{FieldMonomial}
    terms::Vector{Pair{FieldMonomial,WeightExpr}}
    contour::ContourMeta

    function QExpr(
        terms::Vector{Pair{FieldMonomial,WeightExpr}},
        contour::ContourMeta=DEFAULT_CONTOUR_META,
    )
        return new(_normalize_qexpr_pairs(terms), contour)
    end
end

function QExpr(contour::ContourMeta=DEFAULT_CONTOUR_META)::QExpr
    return QExpr(Pair{FieldMonomial,WeightExpr}[], contour)
end

# AbstractWeightedSum{FieldMonomial} protocol
weighted_pairs(e::QExpr) = e.terms
function rebuild_sum(e::QExpr, pairs::Vector{Pair{FieldMonomial,WeightExpr}})::QExpr
    return QExpr(pairs, e.contour)
end

function _make_qexpr_term(
    w::WeightExpr, fields::Vector{FieldAtom}, contour::ContourMeta=DEFAULT_CONTOUR_META
)::QExpr
    iszero(w) && return QExpr(contour)
    fsign, mono = _make_field_monomial(fields)
    iszero(fsign) && return QExpr(contour)
    fw = fsign == 1 ? w : -w
    return QExpr(Pair{FieldMonomial,WeightExpr}[mono => fw], contour)
end

qexpr(x::QExpr)::QExpr = x
function qexpr(w::WeightExpr)::QExpr
    iszero(w) && return QExpr()
    return QExpr(Pair{FieldMonomial,WeightExpr}[EMPTY_FIELD_MONOMIAL => w])
end
qexpr(c::Coeff)::QExpr = qexpr(WeightExpr(c))
qexpr(c::Number)::QExpr = qexpr(WeightExpr(c))
qexpr(c::SymbolicUtils.BasicSymbolic)::QExpr = qexpr(WeightExpr(c))
function qexpr(a::FieldAtom)::QExpr
    return _make_qexpr_term(one(WeightExpr), FieldAtom[a])
end
qexpr(f::FieldFamily)::QExpr = qexpr(field_atom(f))
qexpr(f::Field)::QExpr = qexpr(field_atom(f))
qexpr(c::CFieldAtom)::QExpr = qexpr(WeightExpr(c))
qexpr(c::CFieldFamily)::QExpr = qexpr(WeightExpr(c))
qexpr(k::KernelAtom)::QExpr = qexpr(WeightExpr(k))
qexpr(t::TensorAtom)::QExpr = qexpr(WeightExpr(t))
qexpr(t::AbstractTensor)::QExpr = qexpr(WeightExpr(t))
qexpr(te::TensorExpr)::QExpr = qexpr(WeightExpr(te))

Base.convert(::Type{QExpr}, x::Union{Coeff,WeightExpr})::QExpr = qexpr(x)

Base.zero(::Type{QExpr})::QExpr =
    QExpr(Pair{FieldMonomial,WeightExpr}[], DEFAULT_CONTOUR_META)
Base.zero(e::QExpr)::QExpr = QExpr(Pair{FieldMonomial,WeightExpr}[], e.contour)
Base.one(::Type{QExpr})::QExpr = qexpr(one(Coeff))
function Base.one(e::QExpr)::QExpr
    return QExpr(
        Pair{FieldMonomial,WeightExpr}[EMPTY_FIELD_MONOMIAL => one(WeightExpr)], e.contour
    )
end
Base.iszero(e::QExpr) = isempty(e.terms)
Base.isempty(e::QExpr) = isempty(e.terms)
Base.lastindex(e::QExpr) = length(e.terms)
function Base.getindex(e::QExpr, i::Int)::QExpr
    checkbounds(e.terms, i)
    return QExpr(Pair{FieldMonomial,WeightExpr}[e.terms[i]], e.contour)
end
function Base.getindex(e::QExpr, r::AbstractUnitRange{<:Integer})::QExpr
    checkbounds(e.terms, r)
    return QExpr(Pair{FieldMonomial,WeightExpr}[e.terms[i] for i in r], e.contour)
end
function Base.getindex(e::QExpr, mask::AbstractVector{Bool})::QExpr
    length(mask) == length(e.terms) || throw(BoundsError(e.terms, mask))
    return QExpr(
        Pair{FieldMonomial,WeightExpr}[e.terms[i] for i in eachindex(e.terms) if mask[i]],
        e.contour,
    )
end
function Base.getindex(e::QExpr, idxs::AbstractVector{<:Integer})::QExpr
    checkbounds(e.terms, idxs)
    return QExpr(Pair{FieldMonomial,WeightExpr}[e.terms[i] for i in idxs], e.contour)
end
function Base.isone(e::QExpr)::Bool
    return length(e.terms) == 1 && isempty(e.terms[1].first) && isone(e.terms[1].second)
end
Base.length(e::QExpr)::Int = length(e.terms)
terms(e::QExpr) = copy(e.terms)

Base.isequal(a::QExpr, b::QExpr) = isequal(a.terms, b.terms)
Base.:(==)(a::QExpr, b::QExpr) = isequal(a, b)
Base.hash(e::QExpr, h::UInt) = hash(QExpr, hash(e.terms, h))

#########################
#      Arithmetic
#########################

function _neg_qexpr(e::QExpr)::QExpr
    return QExpr(Pair{FieldMonomial,WeightExpr}[k => -w for (k, w) in e.terms], e.contour)
end

function _add_qexpr(a::QExpr, b::QExpr)::QExpr
    cm = _merge_contour_meta(a.contour, b.contour)
    isempty(a.terms) && return QExpr(b.terms, cm)
    isempty(b.terms) && return QExpr(a.terms, cm)
    raw = Vector{Pair{FieldMonomial,WeightExpr}}(undef, length(a.terms) + length(b.terms))
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return QExpr(raw, cm)
end

function _mul_qexpr(a::QExpr, b::QExpr)::QExpr
    cm = _merge_contour_meta(a.contour, b.contour)
    (isempty(a.terms) || isempty(b.terms)) && return QExpr(cm)
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(a.terms) * length(b.terms))
    for (ma, wa) in a.terms
        for (mb, wb) in b.terms
            w = wa * wb
            iszero(w) && continue
            fs = if isempty(ma.fields)
                mb.fields
            elseif isempty(mb.fields)
                ma.fields
            else
                vcat(ma.fields, mb.fields)
            end
            s, mono = _make_field_monomial(fs)
            iszero(s) && continue
            push!(raw, mono => (s == 1 ? w : -w))
        end
    end
    return QExpr(raw, cm)
end

function _pow_qexpr(e::QExpr, n::Integer)::QExpr
    k = Int(n)
    k < 0 && throw(DomainError(k, "negative powers of QExpr are not supported"))
    k == 0 && return one(e)
    acc = one(e)
    base = e
    while k > 0
        isodd(k) && (acc = _mul_qexpr(acc, base))
        k >>= 1
        k > 0 && (base = _mul_qexpr(base, base))
    end
    return acc
end

const _QExprPure = Union{
    QExpr,FieldAtom,FieldFamily,CFieldFamily,CFieldAtom,KernelAtom,TensorAtom
}

Base.:-(a::_QExprPure) = _neg_qexpr(qexpr(a))

Base.:+(a::_QExprPure, b::_QExprPure) = _add_qexpr(qexpr(a), qexpr(b))
Base.:-(a::_QExprPure, b::_QExprPure) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
Base.:*(a::_QExprPure, b::_QExprPure) = _mul_qexpr(qexpr(a), qexpr(b))

for Other in (Number, Coeff, SymbolicUtils.BasicSymbolic, AbstractTensor, TensorExpr, Field)
    @eval begin
        Base.:+(a::_QExprPure, b::$Other) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::$Other, b::_QExprPure) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:-(a::_QExprPure, b::$Other) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:-(a::$Other, b::_QExprPure) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:*(a::_QExprPure, b::$Other) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:*(a::$Other, b::_QExprPure) = _mul_qexpr(qexpr(a), qexpr(b))
    end
end

Base.:+(a::Field) = qexpr(a)
Base.:-(a::Field) = _neg_qexpr(qexpr(a))
Base.:+(a::Field, b::Field) = _add_qexpr(qexpr(a), qexpr(b))
Base.:-(a::Field, b::Field) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
Base.:*(a::Field, b::Field) = _mul_qexpr(qexpr(a), qexpr(b))
Base.:^(a::Field, n::Integer) = _pow_qexpr(qexpr(a), n)
Base.:/(a::Field, b::Number) = _mul_qexpr(qexpr(a), qexpr(inv(to_cnum(b))))
Base.://(a::Field, b::Number) = a / b
for Other in (Number, SymbolicUtils.BasicSymbolic)
    @eval begin
        Base.:*(a::Field, b::$Other) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:*(a::$Other, b::Field) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::Field, b::$Other) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::$Other, b::Field) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:-(a::Field, b::$Other) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:-(a::$Other, b::Field) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
    end
end

Base.:+(a::QExpr, b::WeightExpr) = _add_qexpr(a, qexpr(b))
Base.:+(a::WeightExpr, b::QExpr) = _add_qexpr(qexpr(a), b)
Base.:-(a::QExpr, b::WeightExpr) = _add_qexpr(a, _neg_qexpr(qexpr(b)))
Base.:-(a::WeightExpr, b::QExpr) = _add_qexpr(qexpr(a), _neg_qexpr(b))
Base.:*(a::QExpr, b::WeightExpr) = _mul_qexpr(a, qexpr(b))
Base.:*(a::WeightExpr, b::QExpr) = _mul_qexpr(qexpr(a), b)

Base.:/(a::_QExprPure, b::Number) = _mul_qexpr(qexpr(a), qexpr(inv(to_cnum(b))))
Base.://(a::_QExprPure, b::Number) = a / b
Base.:/(a::_QExprPure, b::Coeff) = _mul_qexpr(qexpr(a), qexpr(inv(b)))
Base.:^(a::_QExprPure, n::Integer) = _pow_qexpr(qexpr(a), n)

for Other in (Coeff, AbstractTensor, TensorExpr)
    @eval begin
        Base.:*(a::QField, b::$Other) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:*(a::$Other, b::QField) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::QField, b::$Other) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::$Other, b::QField) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:-(a::QField, b::$Other) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:-(a::$Other, b::QField) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
    end
end
Base.:/(a::QField, b::Coeff) = _mul_qexpr(qexpr(a), qexpr(inv(b)))

Base.getindex(x::AbstractWeightedSum, m::QExpr) = sector(x, m)

#########################
#  bar, adjoint, partial, covariant_partial, integrate_by_parts
#########################

function bar(e::QExpr)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(e.terms))
    for (mono, w) in e.terms
        rev_fs = FieldAtom[bar(mono.fields[i]) for i in length(mono.fields):-1:1]
        s, nmono = _make_field_monomial(rev_fs)
        iszero(s) && continue
        cw = conj(w)
        push!(raw, nmono => (s == 1 ? cw : -cw))
    end
    return QExpr(raw, e.contour)
end

function Base.adjoint(e::QExpr)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(e.terms))
    for (mono, w) in e.terms
        rev_fs = FieldAtom[adjoint(mono.fields[i]) for i in length(mono.fields):-1:1]
        s, nmono = _make_field_monomial(rev_fs)
        iszero(s) && continue
        cw = conj(w)
        push!(raw, nmono => (s == 1 ? cw : -cw))
    end
    return QExpr(raw, e.contour)
end

bar(c::Coeff)::Coeff = conj(c)

function _partial_weight(w::WeightExpr, axis)::WeightExpr
    raw = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        for i in eachindex(fk.cfields)
            cfs = copy(fk.cfields)
            cfs[i] = partial(cfs[i], axis)
            stable_sort!(cfs)
            push!(raw, FactorKey(cfs, fk.kernels, fk.tensors, fk.mom_monomial) => c)
        end
    end
    return WeightExpr(raw)
end

function partial(e::QExpr, axis::Symbol)::QExpr
    derivative_axis_slot(axis)
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        dw = _partial_weight(w, axis)
        iszero(dw) || push!(raw, mono => dw)
        for i in eachindex(mono.fields)
            fs = copy(mono.fields)
            fs[i] = partial(fs[i], axis)
            s, nmono = _make_field_monomial(fs)
            iszero(s) && continue
            push!(raw, nmono => (s == 1 ? w : -w))
        end
    end
    return QExpr(raw, e.contour)
end

function partial(e::QExpr, μ::SymIndex)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        dw = _partial_weight(w, μ)
        iszero(dw) || push!(raw, mono => dw)
        for i in eachindex(mono.fields)
            fs = copy(mono.fields)
            fs[i] = partial(fs[i], μ)
            s, nmono = _make_field_monomial(fs)
            iszero(s) && continue
            push!(raw, nmono => (s == 1 ? w : -w))
        end
    end
    return QExpr(raw, e.contour)
end

function partial(e::QExpr, axis::Symbol, n::Integer)::QExpr
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    derivative_axis_slot(axis)
    out = e
    for _ in 1:n
        out = partial(out, axis)
    end
    return out
end

function partial(e::QExpr, c::CoordExpr)::QExpr
    axis = _coord_axis_symbol(c)
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        dw_raw = Pair{FactorKey,Coeff}[]
        for (fk, cf_val) in w.terms
            for i in eachindex(fk.cfields)
                cf = fk.cfields[i]
                (is_local_coord(cf.coord) || isequal(cf.coord, c)) || continue
                cfs = copy(fk.cfields)
                cfs[i] = partial(cf, axis)
                stable_sort!(cfs)
                push!(
                    dw_raw,
                    FactorKey(cfs, fk.kernels, fk.tensors, fk.mom_monomial) => cf_val,
                )
            end
        end
        dw = WeightExpr(dw_raw)
        iszero(dw) || push!(raw, mono => dw)
        for i in eachindex(mono.fields)
            fa = mono.fields[i]
            (is_local_coord(fa.coord) || isequal(fa.coord, c)) || continue
            fs = copy(mono.fields)
            fs[i] = partial(fa, axis)
            s, nmono = _make_field_monomial(fs)
            iszero(s) && continue
            push!(raw, nmono => (s == 1 ? w : -w))
        end
    end
    return QExpr(raw, e.contour)
end

function partial(e::QExpr, c::CoordExpr, n::Integer)::QExpr
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    _coord_axis_symbol(c)
    out = e
    for _ in 1:n
        out = partial(out, c)
    end
    return out
end

function _fresh_covariant_dummy(
    used::Set{Symbol}, prefix::String, space::IndexSpace, variance::IndexVariance.T
)::SymIndex
    k = 1
    while true
        nm = Symbol(prefix, k)
        if !(nm in used)
            push!(used, nm)
            return SymIndex(nm, space, variance, UInt16(0))
        end
        k += 1
    end
end

function _collect_qexpr_index_names(e::QExpr)::Set{Symbol}
    used = Set{Symbol}()
    for (mono, w) in e.terms
        for fa in mono.fields
            for idx in fa.indices
                push!(used, idx.name)
            end
            for idx in fa.indexed_derivs
                push!(used, idx.name)
            end
        end
        for (fk, _) in w.terms
            for cf in fk.cfields
                for idx in cf.indices
                    push!(used, idx.name)
                end
            end
            for t in fk.tensors
                for idx in t.indices
                    push!(used, idx.name)
                end
            end
        end
    end
    return used
end

function _covariant_partial_atom(
    f_atom::FieldAtom,
    μ::SymIndex,
    gauge,
    coupling,
    generator,
    adjoint_index::Union{Nothing,SymIndex},
    contracted_index::Union{Nothing,SymIndex},
    used::Set{Symbol},
)::QExpr
    d_term = qexpr(partial(f_atom, μ))
    ig = to_cnum(ComplexRationals(0, -1)) * to_cnum(coupling)
    if generator === nothing
        g_term =
            if gauge isa FieldFamily ||
                gauge isa CFieldFamily ||
                gauge isa FieldAtom ||
                gauge isa CFieldAtom
                qexpr(gauge[μ])
            else
                qexpr(gauge)
            end
        return d_term + ig * g_term * qexpr(f_atom)
    elseif generator isa FundamentalGenerator ||
        generator === FundamentalGenerator ||
        generator === SUNGenerator
        isempty(f_atom.indices) && throw(
            ArgumentError("fundamental covariant_partial requires a color-indexed field"),
        )
        i_idx = f_atom.indices[end]
        j_idx = if contracted_index === nothing
            _fresh_covariant_dummy(used, "_j", i_idx.space, i_idx.variance)
        else
            contracted_index
        end
        adj_sp = AdjointSpace(space_dim(i_idx.space))
        a_idx = if adjoint_index === nothing
            _fresh_covariant_dummy(used, "_a", adj_sp, adj_sp.default_var)
        else
            adjoint_index
        end
        f_j = reconstruct_atom(
            f_atom; indices=vcat(f_atom.indices[1:(end - 1)], SymIndex[j_idx])
        )
        g_aμ = qexpr(gauge[a_idx, μ])
        return d_term + ig * g_aμ * SUNGenerator(a_idx, i_idx, j_idx) * qexpr(f_j)
    else
        isempty(f_atom.indices) && throw(
            ArgumentError("custom generator covariant_partial requires an indexed field"),
        )
        i_idx = f_atom.indices[end]
        j_idx = if contracted_index === nothing
            _fresh_covariant_dummy(used, "_j", i_idx.space, i_idx.variance)
        else
            contracted_index
        end
        adj_sp = AdjointSpace(space_dim(i_idx.space))
        a_idx = if adjoint_index === nothing
            _fresh_covariant_dummy(used, "_a", adj_sp, adj_sp.default_var)
        else
            adjoint_index
        end
        f_j = reconstruct_atom(
            f_atom; indices=vcat(f_atom.indices[1:(end - 1)], SymIndex[j_idx])
        )
        g_aμ = qexpr(gauge[a_idx, μ])
        return d_term + ig * g_aμ * qexpr(generator(a_idx, i_idx, j_idx)) * qexpr(f_j)
    end
end

"""
    covariant_partial(field, μ, gauge; coupling=1, generator=nothing, adjoint_index=nothing, contracted_index=nothing)

Gauge-covariant derivative `D_μ φ = ∂_μ φ - i g A_μ φ` (Abelian when `generator === nothing`),
`D_μ ψ_i = ∂_μ ψ_i - i g A^a_μ T^a_{ij} ψ_j` (`generator=SUNGenerator` for fundamental
`SU(N)` generators, or a custom 3-index generator constructor `generator(a, i, j)`).
Supports single fields and composite [`QExpr`](@ref) expressions via the Leibniz rule.
"""
function covariant_partial(
    field,
    μ::SymIndex,
    gauge;
    coupling=1,
    generator=nothing,
    adjoint_index::Union{Nothing,SymIndex}=nothing,
    contracted_index::Union{Nothing,SymIndex}=nothing,
)::QExpr
    f_atom = field isa FieldAtom ? field : field_atom(field)
    used = Set{Symbol}()
    push!(used, μ.name)
    for idx in f_atom.indices
        push!(used, idx.name)
    end
    return _covariant_partial_atom(
        f_atom, μ, gauge, coupling, generator, adjoint_index, contracted_index, used
    )
end

function covariant_partial(
    e::QExpr,
    μ::SymIndex,
    gauge;
    coupling=1,
    generator=nothing,
    adjoint_index::Union{Nothing,SymIndex}=nothing,
    contracted_index::Union{Nothing,SymIndex}=nothing,
)::QExpr
    iszero(e) && return e
    used = _collect_qexpr_index_names(e)
    push!(used, μ.name)
    acc = zero(QExpr)
    for (mono, w) in e.terms
        iszero(w) && continue
        n = length(mono.fields)
        for i in 1:n
            d_i = _covariant_partial_atom(
                mono.fields[i],
                μ,
                gauge,
                coupling,
                generator,
                adjoint_index,
                contracted_index,
                used,
            )
            term = qexpr(w)
            for j in 1:(i - 1)
                term = term * qexpr(mono.fields[j])
            end
            term = term * d_i
            for j in (i + 1):n
                term = term * qexpr(mono.fields[j])
            end
            acc = acc + term
        end
    end
    return QExpr(acc.terms, e.contour)
end

function _has_deriv(a::FieldAtom, axis::Symbol)::Bool
    slot = derivative_axis_slot(axis)
    return derivative_order(a.deriv, slot) > 0
end
function _has_deriv(a::FieldAtom, μ::SymIndex)::Bool
    return any(x -> isequal(x, μ), a.indexed_derivs)
end

function _strip_deriv(a::FieldAtom, axis::Symbol)::FieldAtom
    slot = derivative_axis_slot(axis)
    order = derivative_order(a.deriv, slot)
    order > 0 || throw(ArgumentError("field $(a) has no ∂_$axis derivative"))
    dec = UInt32(1) << derivative_shift(slot)
    return reconstruct_atom(a; deriv=DerivativeMultiIndex(a.deriv.orders - dec))
end

function _strip_deriv(a::FieldAtom, μ::SymIndex)::FieldAtom
    pos = findfirst(x -> isequal(x, μ), a.indexed_derivs)
    pos === nothing && throw(ArgumentError("field $(a) has no ∂_$μ derivative"))
    rem = copy(a.indexed_derivs)
    deleteat!(rem, pos)
    return reconstruct_atom(a; indexed_derivs=rem)
end

"""
    integrate_by_parts(expr::QExpr, axis_or_idx; on=nothing)

Move one derivative `∂_axis` (or `∂_μ`) off a matching field in each term onto all other
factors in the term with an exact minus sign (dropping surface terms).
"""
function integrate_by_parts(e::QExpr, axis::Union{Symbol,SymIndex}; on=nothing)::QExpr
    axis isa Symbol && derivative_axis_slot(axis)
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        target_i = nothing
        for (i, f) in enumerate(mono.fields)
            _has_deriv(f, axis) || continue
            if on === nothing ||
                (on isa FieldFamily && _matches_field_family(f, on)) ||
                (on isa FieldAtom && isequal(f, on))
                target_i = i
                break
            end
        end
        if target_i === nothing
            push!(raw, mono => w)
            continue
        end
        base_fs = copy(mono.fields)
        base_fs[target_i] = _strip_deriv(base_fs[target_i], axis)
        dw = _partial_weight(w, axis)
        if !iszero(dw)
            s, nmono = _make_field_monomial(base_fs)
            iszero(s) || push!(raw, nmono => (s == 1 ? -dw : dw))
        end
        for j in eachindex(base_fs)
            j == target_i && continue
            fs = copy(base_fs)
            fs[j] = partial(fs[j], axis)
            s, nmono = _make_field_monomial(fs)
            iszero(s) || push!(raw, nmono => (s == 1 ? -w : w))
        end
    end
    return QExpr(raw, e.contour)
end

#########################
#  at_branch on QExpr
#########################

function at_branch(e::QExpr, b::BranchId)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(e.terms))
    for (mono, w) in e.terms
        new_fs = FieldAtom[
            reconstruct_atom(fa; branch=(is_unbranched(fa.branch) ? b : fa.branch)) for
            fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, c) in w.terms
            new_cfs = if isempty(fk.cfields)
                EMPTY_CFIELDS
            else
                stable_sort!(
                    CFieldAtom[
                        is_unbranched(cf.branch) ? at_branch(cf, b) : cf for
                        cf in fk.cfields
                    ],
                )
            end
            nfk = FactorKey(new_cfs, fk.kernels, fk.tensors, fk.mom_monomial)
            push!(w_raw, nfk => c)
        end
        nw = WeightExpr(w_raw)
        push!(raw, nmono => (s == 1 ? nw : -nw))
    end
    return QExpr(raw, e.contour)
end

#########################
#  Simultaneous substitute & shift
#########################

function _apply_atom_decorators(
    e::QExpr,
    orientation::Orientation.T,
    branch::BranchId,
    indices::Vector{SymIndex},
    coord::CoordExpr,
    reg::Regularization.T,
    deriv::DerivativeMultiIndex,
    indexed_derivs::Vector{SymIndex}=EMPTY_SYM_INDICES,
)::QExpr
    out = orientation === Orientation.Barred ? bar(e) : e
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in out.terms
        new_fs = FieldAtom[
            reconstruct_atom(
                fa;
                branch=(is_unbranched(branch) ? fa.branch : branch),
                indices=(isempty(indices) ? copy(fa.indices) : vcat(fa.indices, indices)),
                coord=(is_local_coord(coord) ? fa.coord : coord),
                reg=(reg === Regularization.Zero ? fa.reg : reg),
            ) for fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, c) in w.terms
            new_cfs = if isempty(fk.cfields)
                EMPTY_CFIELDS
            else
                stable_sort!(
                    CFieldAtom[
                        CFieldAtom(
                            cf.family,
                            cf.orientation,
                            is_unbranched(branch) ? cf.branch : branch,
                            if isempty(indices)
                                copy(cf.indices)
                            else
                                vcat(cf.indices, indices)
                            end,
                            is_local_coord(coord) ? cf.coord : coord,
                            cf.deriv,
                            copy(cf.indexed_derivs),
                            cf.momentum,
                        ) for cf in fk.cfields
                    ],
                )
            end
            nfk = FactorKey(new_cfs, fk.kernels, fk.tensors, fk.mom_monomial)
            push!(w_raw, nfk => c)
        end
        nw = WeightExpr(w_raw)
        push!(raw, nmono => (s == 1 ? nw : -nw))
    end
    decorated = QExpr(raw, out.contour)
    if !isempty(deriv)
        for axis in derivative_axes(deriv)
            decorated = partial(decorated, axis)
        end
    end
    if !isempty(indexed_derivs)
        for μ in indexed_derivs
            decorated = partial(decorated, μ)
        end
    end
    return decorated
end

@inline function _matches_field_family(a::FieldAtom, f::FieldFamily)::Bool
    return a.name === name(f) &&
           a.stats === field_statistics(f) &&
           a.kind === field_kind_tag(f) &&
           a.real == is_self_conjugate(f) &&
           Int(a.charge) == field_charge(f) &&
           isequal(a.family_indices, field_indices(f))
end

const _SubstitutableQExpr = Union{
    QExpr,FieldAtom,CFieldAtom,FieldFamily,QField,TensorExpr,AbstractTensor,KernelAtom
}

function _is_valid_qexpr_sub_rule(lhs, rhs)::Bool
    if (
        lhs isa Coeff ||
        lhs isa Num ||
        lhs isa SymbolicUtils.BasicSymbolic ||
        lhs isa Symbol
    ) && _is_scalar_sub_rhs(rhs)
        return true
    end
    return lhs isa Kernel ||
           lhs isa CFieldAtom ||
           lhs isa CFieldFamily ||
           lhs isa FieldAtom ||
           lhs isa Field ||
           lhs isa FieldFamily ||
           lhs isa Regularization.T
end

"""
    substitute(expr, rules::Pair...)

Simultaneous algebraic homomorphism replacing fields, field families, c-fields, parameters,
symbolic dimensions (`d => 4 - 2*ε`), phases, kernels, or Trotter regulators across `expr`.
"""
function substitute(expr::_SubstitutableQExpr, rules::Pair...)::QExpr
    e = qexpr(expr)
    isempty(rules) && return e
    scalar_pairs = Pair{Any,Any}[]
    for (lhs, rhs) in rules
        if (
            lhs isa Coeff ||
            lhs isa Num ||
            lhs isa SymbolicUtils.BasicSymbolic ||
            lhs isa Symbol
        ) && _is_scalar_sub_rhs(rhs)
            push!(scalar_pairs, (lhs isa Symbol ? dim_var(lhs) : lhs) => rhs)
        elseif !_is_valid_qexpr_sub_rule(lhs, rhs)
            throw(
                ArgumentError("unsupported substitution rule `$(lhs) => $(rhs)` for QExpr")
            )
        end
    end
    result = QExpr(e.contour)
    for (mono, w) in e.terms
        for (fk, c) in w.terms
            sc = isempty(scalar_pairs) ? c : SymbolicUtils.substitute(c, scalar_pairs...)
            iszero(sc) && continue
            term_acc = qexpr(sc)

            # Kernels, tensors, mom_monomial
            if !isempty(fk.kernels) || !isempty(fk.tensors) || !isempty(fk.mom_monomial)
                new_kernels = KernelAtom[]
                for ka in fk.kernels
                    k_rep = ka
                    for (lhs, rhs) in rules
                        if lhs isa Kernel && lhs.name === ka.name
                            rhs isa Kernel || throw(
                                ArgumentError("kernel substitution requires Kernel on RHS"),
                            )
                            if !lhs.retarded && rhs.retarded
                                throw(
                                    ArgumentError(
                                        "cannot substitute static kernel $(lhs.name) with retarded dynamic kernel $(rhs.name); rebuild with `influence_action`",
                                    ),
                                )
                            end
                            k_rep = KernelAtom(
                                rhs.name,
                                ka.args,
                                rhs.symmetric,
                                rhs.retarded,
                                ka.component,
                                ka.mom_args,
                            )
                            break
                        end
                    end
                    push!(new_kernels, k_rep)
                end
                rem_fk = FactorKey(EMPTY_CFIELDS, new_kernels, fk.tensors, fk.mom_monomial)
                term_acc = _mul_qexpr(term_acc, qexpr(WeightExpr(rem_fk)))
            end

            # CFields
            for cf in fk.cfields
                replaced = false
                for (lhs, rhs) in rules
                    if lhs isa CFieldAtom && isequal(lhs, cf)
                        term_acc = _mul_qexpr(term_acc, qexpr(rhs))
                        replaced = true
                        break
                    end
                end
                if !replaced
                    for (lhs, rhs) in rules
                        if lhs isa CFieldAtom &&
                            isequal(lhs.family, cf.family) &&
                            isequal(lhs.branch, cf.branch) &&
                            isempty(lhs.indices) &&
                            is_local_coord(lhs.coord) &&
                            isempty(lhs.deriv) &&
                            isempty(lhs.indexed_derivs) &&
                            (
                                lhs.orientation === cf.orientation || (
                                    lhs.orientation === Orientation.Unbarred &&
                                    cf.orientation === Orientation.Barred
                                )
                            )
                            decor_orient =
                                if lhs.orientation === Orientation.Unbarred &&
                                    cf.orientation === Orientation.Barred
                                    Orientation.Barred
                                else
                                    Orientation.Unbarred
                                end
                            term_acc = _mul_qexpr(
                                term_acc,
                                _apply_atom_decorators(
                                    qexpr(rhs),
                                    decor_orient,
                                    UNBRANCHED_BRANCH,
                                    cf.indices,
                                    cf.coord,
                                    Regularization.Zero,
                                    cf.deriv,
                                    cf.indexed_derivs,
                                ),
                            )
                            replaced = true
                            break
                        elseif lhs isa CFieldFamily && isequal(lhs, cf.family)
                            term_acc = _mul_qexpr(
                                term_acc,
                                _apply_atom_decorators(
                                    qexpr(rhs),
                                    cf.orientation,
                                    cf.branch,
                                    cf.indices,
                                    cf.coord,
                                    Regularization.Zero,
                                    cf.deriv,
                                    cf.indexed_derivs,
                                ),
                            )
                            replaced = true
                            break
                        end
                    end
                end
                if !replaced
                    term_acc = _mul_qexpr(term_acc, qexpr(cf))
                end
            end

            # Quantum fields
            for fa in mono.fields
                replaced = false
                for (lhs, rhs) in rules
                    if (lhs isa FieldAtom && isequal(lhs, fa)) ||
                        (lhs isa Field && isequal(field_atom(lhs), fa))
                        term_acc = _mul_qexpr(term_acc, qexpr(rhs))
                        replaced = true
                        break
                    end
                end
                if !replaced
                    for (lhs, rhs) in rules
                        if lhs isa FieldFamily && _matches_field_family(fa, lhs)
                            term_acc = _mul_qexpr(
                                term_acc,
                                _apply_atom_decorators(
                                    qexpr(rhs),
                                    fa.orientation,
                                    fa.branch,
                                    fa.indices,
                                    fa.coord,
                                    fa.reg,
                                    fa.deriv,
                                    fa.indexed_derivs,
                                ),
                            )
                            replaced = true
                            break
                        elseif lhs isa Regularization.T && fa.reg === lhs
                            new_reg = rhs::Regularization.T
                            term_acc = _mul_qexpr(
                                term_acc, qexpr(reconstruct_atom(fa; reg=new_reg))
                            )
                            replaced = true
                            break
                        end
                    end
                end
                if !replaced
                    term_acc = _mul_qexpr(term_acc, qexpr(fa))
                end
            end

            result = _add_qexpr(result, term_acc)
        end
    end
    return QExpr(result.terms, e.contour)
end

function _qexpr_contains_family(e::QExpr, fam::FieldFamily)::Bool
    for (mono, _) in e.terms
        for fa in mono.fields
            _matches_field_family(fa, fam) && return true
        end
    end
    return false
end

function _shift_rhs_qexpr(fam::FieldFamily, rhs)::QExpr
    if rhs isa Union{CFieldFamily,CFieldAtom}
        return qexpr(rhs) + qexpr(fam)
    elseif rhs isa QExpr
        # Accept `shift(S, ψ => ψ + Φ)` verbatim (when `rhs` already contains `ψ`), while
        # shifting pure c-field expressions like `shift(S, ψ => -Φ)` or `shift(S, ψ => 2Φ)`
        # as `ψ -> ψ + rhs`.
        return _qexpr_contains_family(rhs, fam) ? rhs : (qexpr(fam) + rhs)
    end
    return throw(
        ArgumentError(
            "shift expects `field => background` (CFieldFamily/CFieldAtom) or `field => expr` (QExpr), got $(typeof(rhs))",
        ),
    )
end

"""
    shift(expr, ψ => φ)
    shift(expr, ψ => ψ + φ)

Shift quantum field family `ψ` by background c-number field expression `φ` (`ψ -> ψ + φ`).
If the right-hand side already contains `ψ` (e.g. `ψ => ψ + Φ`), it is applied directly.

Propagates the shift simultaneously across contour branches, orientation (`bar`), internal
indices, spacetime coordinates, regularization, and derivatives.
"""
function shift(
    expr::Union{QExpr,Field,FieldAtom,FieldFamily,CFieldAtom,CFieldFamily},
    rules::Pair{<:FieldFamily,<:Union{CFieldFamily,CFieldAtom,QExpr}}...,
)::QExpr
    sub_rules = Pair[fam => _shift_rhs_qexpr(fam, bg) for (fam, bg) in rules]
    return substitute(expr, sub_rules...)
end

"""
    fluctuation_sector(expr, degree::Int)

Retain only terms in `expr` with total quantum-field degree equal to `degree`.
"""
function fluctuation_sector(expr, degree::Int)::QExpr
    e = qexpr(expr)
    return QExpr(
        Pair{FieldMonomial,WeightExpr}[
            (m => w) for (m, w) in e.terms if length(m) == degree
        ],
        e.contour,
    )
end

#########################
#  Action
#########################

"""
    Action

The theory: what [`keldysh_action`](@ref), [`lindblad_action`](@ref) and
[`msrj_action`](@ref) return and every diagram verb takes. The terms are sorted by the number
of fluctuating fields.

Fields:
- `S_bg`: no field, the action of the background
- `S_lin`: linear terms, a drive
- `S0`: quadratic terms, the inverse free propagator
- `S_int`: vertices
- `pairing`: pairs of fields that have an anomalous line although `S0` has no pairing term
- `is_shifted`: whether the linear terms are the background equation left by [`shift`](@ref)
"""
struct Action
    contour::ContourMeta
    S_bg::QExpr
    S_lin::QExpr
    S0::QExpr
    S_int::QExpr
    pairing::Vector{Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}}
    is_shifted::Bool
end

function Action(contour::ContourMeta, S_bg::QExpr, S_lin::QExpr, S0::QExpr, S_int::QExpr)
    pairing = Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}[]
    return Action(contour, S_bg, S_lin, S0, S_int, pairing, false)
end

"""
    split_action(S::QExpr) -> Action

Sort the terms of `S` by the number of fluctuating fields.
"""
function split_action(S::QExpr)::Action
    vertices = QExpr(
        Pair{FieldMonomial,WeightExpr}[(m => w) for (m, w) in S.terms if length(m) >= 3],
        S.contour,
    )
    return Action(
        S.contour,
        fluctuation_sector(S, 0),
        fluctuation_sector(S, 1),
        fluctuation_sector(S, 2),
        vertices,
    )
end

"""The action without its vertices: S₀ and the declared pairing."""
function free_part(S::Action)::Action
    empty = QExpr(S.contour)
    return Action(S.contour, empty, empty, S.S0, empty, S.pairing, S.is_shifted)
end

"""The action as one expression."""
qexpr(a::Action)::QExpr = a.S_bg + a.S_lin + a.S0 + a.S_int

"""Apply `f` to every part and sort the terms again. Quadratic vertices stay vertices."""
function map_sectors(f, a::Action; is_shifted::Bool=a.is_shifted)::Action
    bilinear = fluctuation_sector(a.S_int, 2)
    if iszero(bilinear)
        S = split_action(f(qexpr(a)))
        return Action(S.contour, S.S_bg, S.S_lin, S.S0, S.S_int, a.pairing, is_shifted)
    end
    rest = split_action(f(qexpr(a) - bilinear))
    vertices = split_action(f(bilinear))
    return Action(
        rest.contour,
        rest.S_bg + vertices.S_bg,
        rest.S_lin + vertices.S_lin,
        rest.S0,
        rest.S_int + vertices.S0 + vertices.S_int,
        a.pairing,
        is_shifted,
    )
end

function substitute(a::Action, rules::Pair...)::Action
    full_rules = Iterators.flatmap(r -> background_rules(a, r), rules)
    return map_sectors(e -> substitute(e, full_rules...), a)
end

# A number for a background is its physical amplitude: φ_q = 0 and φ_c = √2 φ (φ in AsymmetricRAK).
function background_rules(S::Action, rule::Pair)::Vector{Pair}
    φ, value = rule
    (φ isa CFieldFamily && value isa Union{Number,Coeff}) || return Pair[rule]
    S.contour.basis_kind === BasisKind.ContourPM && return Pair[rule]
    amplitude = Coeff(value)
    S.contour.basis_kind === BasisKind.AsymmetricRAK || (amplitude *= SQRT2)
    rules = Pair[φ[Classical] => amplitude, φ[Quantum] => 0]
    φ.real || push!(rules, bar(φ[Classical]) => conj(amplitude), bar(φ[Quantum]) => 0)
    return rules
end
function substitute(a::Action, rules::AbstractDict)::Action
    return substitute(a, (Pair(k, v) for (k, v) in rules)...)
end
function substitute(a::Action, rules::AbstractVector{<:Pair})::Action
    return substitute(a, rules...)
end
function substitute(expr::_SubstitutableQExpr, rules::AbstractDict)::QExpr
    return substitute(expr, (Pair(k, v) for (k, v) in rules)...)
end
function substitute(expr::_SubstitutableQExpr, rules::AbstractVector{<:Pair})::QExpr
    return substitute(expr, rules...)
end
function substitute(w::WeightExpr, rules::AbstractDict)::WeightExpr
    return substitute(w, (Pair(k, v) for (k, v) in rules)...)
end
function substitute(w::WeightExpr, rules::AbstractVector{<:Pair})::WeightExpr
    return substitute(w, rules...)
end

function shift(
    a::Action, rules::Pair{<:FieldFamily,<:Union{CFieldFamily,CFieldAtom,QExpr}}...
)::Action
    return map_sectors(e -> shift(e, rules...), a; is_shifted=true)
end

map_coefficients(f, a::Action)::Action = map_sectors(e -> map_coefficients(f, e), a)
simplify(a::Action)::Action = map_sectors(simplify, a)
contract_tensors(a::Action; kwargs...)::Action =
    map_sectors(e -> contract_tensors(e; kwargs...), a)
coeff(a::Action, key; vars=nothing)::Action = map_sectors(e -> coeff(e, key; vars), a)
rewrite(a::Action, rule)::Action = map_sectors(e -> rewrite(e, rule), a)
Base.diff(a::Action, target) = diff(qexpr(a), target)
vary(a::Action, target) = diff(a, target)

sector(expr::QExpr, degree::Int)::QExpr = fluctuation_sector(expr, degree)
sector(a::Action, degree::Int)::Action = map_sectors(e -> fluctuation_sector(e, degree), a)
sector(a::Action, m; vars=nothing)::Action = map_sectors(e -> sector(e, m; vars), a)

Base.getindex(a::Action, m) = sector(a, m)
function Base.iszero(a::Action)::Bool
    return iszero(a.S_bg) && iszero(a.S_lin) && iszero(a.S0) && iszero(a.S_int)
end
function Base.:+(a::Action, b::Action)::Action
    return Action(
        a.contour,
        a.S_bg + b.S_bg,
        a.S_lin + b.S_lin,
        a.S0 + b.S0,
        a.S_int + b.S_int,
        union(a.pairing, b.pairing),
        a.is_shifted || b.is_shifted,
    )
end
"""
    S + expr

Add terms written in rotated components, such as `im * T * φ[Quantum]^2`, to an action.
"""
function Base.:+(a::Action, expr::QExpr)::Action
    has_only_rotated_fields(expr) || throw(
        ArgumentError(
            "S + expr adds terms written in rotated components (ψ[Quantum], ψ[Classical]); for a Lagrangian use keldysh_action",
        ),
    )
    return a + split_action(QExpr(expr.terms, a.contour))
end
Base.:-(a::Action)::Action = map_sectors(-, a)
Base.:*(c::Union{Number,Coeff,WeightExpr}, a::Action)::Action = map_sectors(e -> c * e, a)
Base.:*(a::Action, c::Union{Number,Coeff,WeightExpr})::Action = c * a
Base.:-(a::Action, b::Action)::Action = a + (-b)

function has_only_rotated_fields(expr::QExpr)::Bool
    return all(expr.terms) do (mono, _)
        return all(a -> a.branch.kind === BranchKind.Rotated, mono.fields)
    end
end

function Base.isequal(a::Action, b::Action)
    return isequal(a.S_bg, b.S_bg) &&
           isequal(a.S_lin, b.S_lin) &&
           isequal(a.S0, b.S0) &&
           isequal(a.S_int, b.S_int) &&
           a.pairing == b.pairing
end
Base.:(==)(a::Action, b::Action) = isequal(a, b)
function Base.hash(a::Action, h::UInt)
    h = hash(Action, h)
    h = hash(a.S_bg, h)
    h = hash(a.S_lin, h)
    h = hash(a.S0, h)
    return hash(a.S_int, h)
end

function Base.show(io::IO, a::Action)
    write(
        io,
        "Action(",
        string(a.contour.contour_tag),
        "/",
        string(a.contour.basis_tag),
        ", bg=",
        string(length(a.S_bg)),
        ", lin=",
        string(length(a.S_lin)),
        ", S0=",
        string(length(a.S0)),
        ", S_int=",
        string(length(a.S_int)),
        ")",
    )
    return nothing
end

#########################
#  Functional Variation (diff / differentiate / δ)
#########################

function Base.diff(expr::QExpr, target::CFieldAtom)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    ibp_acc = QExpr(expr.contour)
    unindexed_target = isempty(target.indices)
    allow_ibp = isempty(target.deriv) && isempty(target.indexed_derivs)
    for (mono, w) in expr.terms
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, c) in w.terms
            for (ci, cf) in enumerate(fk.cfields)
                same_base =
                    isequal(cf.family, target.family) &&
                    cf.orientation === target.orientation &&
                    isequal(cf.branch, target.branch) &&
                    isequal(cf.coord, target.coord)
                same_base || continue
                idx_exact = isequal(cf.indices, target.indices)
                idx_unindexed = !idx_exact && unindexed_target && !isempty(cf.indices)
                (idx_exact || idx_unindexed) || continue
                same_deriv =
                    isequal(cf.deriv, target.deriv) &&
                    isequal(cf.indexed_derivs, target.indexed_derivs)
                (same_deriv || allow_ibp) || continue

                rem = CFieldAtom[fk.cfields[j] for j in eachindex(fk.cfields) if j != ci]
                nfk = if idx_unindexed
                    n_idx = length(cf.indices)
                    ext_idxs = SymIndex[
                        SymIndex(
                            n_idx == 1 ? :e1 : Symbol(:e1_, r),
                            cf.indices[r].space,
                            EXTERNAL_COPY_ID,
                        ) for r in 1:n_idx
                    ]
                    new_ts = copy(fk.tensors)
                    for r in 1:n_idx
                        push!(new_ts, to_tensor_atom(Delta(cf.indices[r], ext_idxs[r])))
                    end
                    stable_sort!(new_ts)
                    FactorKey(rem, fk.kernels, new_ts, fk.mom_monomial)
                else
                    FactorKey(rem, fk.kernels, fk.tensors, fk.mom_monomial)
                end

                if same_deriv
                    push!(w_raw, nfk => c)
                else
                    # Euler-Lagrange variational integration by parts:
                    # δ/δφ (∂_μ^k φ ⋅ F) = (-1)^k ∂_μ^k F (product rule over all remaining factors).
                    term_expr = QExpr(
                        Pair{FieldMonomial,WeightExpr}[mono => WeightExpr(nfk, c)],
                        expr.contour,
                    )
                    for axis in derivative_axes(cf.deriv)
                        term_expr = -partial(term_expr, axis)
                        iszero(term_expr) && break
                    end
                    if !iszero(term_expr)
                        for μ in cf.indexed_derivs
                            term_expr = -partial(term_expr, μ)
                            iszero(term_expr) && break
                        end
                    end
                    iszero(term_expr) || (ibp_acc = _add_qexpr(ibp_acc, term_expr))
                end
            end
        end
        nw = WeightExpr(w_raw)
        iszero(nw) || push!(raw, mono => nw)
    end
    res = _add_qexpr(QExpr(raw, expr.contour), ibp_acc)
    return unindexed_target ? contract_tensors(res) : res
end

# Every way to remove one atom matched by `matches` from a monomial, with the Grassmann sign.
function remove_matching_atoms(
    matches::F, expr::QExpr, is_fermion::Bool
)::Vector{Tuple{FieldAtom,FieldMonomial,WeightExpr}} where {F}
    removed = Tuple{FieldAtom,FieldMonomial,WeightExpr}[]
    for (mono, w) in expr.terms
        ferm_before = 0
        for (i, f) in enumerate(mono.fields)
            if matches(f)
                sign = (is_fermion && isodd(ferm_before)) ? -1 : 1
                rem = FieldAtom[mono.fields[j] for j in eachindex(mono.fields) if j != i]
                s, nmono = _make_field_monomial(rem)
                iszero(s) || push!(removed, (f, nmono, sign * Int(s) == 1 ? w : -w))
            end
            is_fermionic(f) && (ferm_before += 1)
        end
    end
    return removed
end

# Partial derivative with respect to exactly `target`: derivatives of the field and
# time-shifted copies count as independent variables.
function atom_derivative(expr::QExpr, target::FieldAtom)::QExpr
    removed = remove_matching_atoms(f -> isequal(f, target), expr, is_fermionic(target))
    return QExpr(
        Pair{FieldMonomial,WeightExpr}[mono => w for (_, mono, w) in removed], expr.contour
    )
end

# A common point-splitting shift of all fields has no meaning by itself.
function drop_common_shift(mono::FieldMonomial)::FieldMonomial
    isempty(mono.fields) && return mono
    reg = first(mono.fields).reg
    (reg === Regularization.Zero || any(f -> f.reg !== reg, mono.fields)) && return mono
    unshifted = FieldAtom[reconstruct_atom(f; reg=Regularization.Zero) for f in mono.fields]
    return last(_make_field_monomial(unshifted))
end

function Base.diff(expr::QExpr, target::FieldAtom)::QExpr
    is_bare =
        isempty(target.deriv) &&
        isempty(target.indexed_derivs) &&
        target.reg === Regularization.Zero
    is_bare || return atom_derivative(expr, target)
    matches =
        f -> isequal(
            reconstruct_atom(
                f; reg=target.reg, deriv=target.deriv, indexed_derivs=SymIndex[]
            ),
            target,
        )
    result = QExpr(expr.contour)
    for (atom, mono, w) in remove_matching_atoms(matches, expr, is_fermionic(target))
        # Integration by parts: δ/δφ (∂^k φ F) = (-1)^k ∂^k F.
        term = QExpr(
            Pair{FieldMonomial,WeightExpr}[drop_common_shift(mono) => w], expr.contour
        )
        for axis in derivative_axes(atom.deriv)
            term = -partial(term, axis)
        end
        for μ in atom.indexed_derivs
            term = -partial(term, μ)
        end
        result = _add_qexpr(result, term)
    end
    return result
end

atom_derivative(expr::QExpr, target::Field) = atom_derivative(expr, field_atom(target))

Base.diff(expr::QExpr, target::Field) = diff(expr, field_atom(target))

function Base.diff(expr::QExpr, target::Union{Coeff,Num})::QExpr
    t_raw = target isa Coeff ? to_num(target) : target
    t_num = t_raw isa Complex ? (iszero(imag(t_raw)) ? real(t_raw) : t_raw) : t_raw
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in expr.terms
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, c) in w.terms
            cn = to_num(c)
            dc = if t_num isa Complex
                to_cnum(Symbolics.derivative(cn, t_num))
            else
                dre = Symbolics.derivative(real(cn), t_num)
                dim = Symbolics.derivative(imag(cn), t_num)
                to_cnum(Complex(dre, dim))
            end
            iszero(dc) || push!(w_raw, fk => dc)
        end
        nw = WeightExpr(w_raw)
        iszero(nw) || push!(raw, mono => nw)
    end
    return QExpr(raw, expr.contour)
end

"""
    vary(expr, target; kwargs...)
    δ(expr, target; kwargs...)

Functional derivative across the Keldysh CAS:
- On a [`QExpr`](@ref) or [`Action`](@ref): functional derivative with respect to a field or
  classical background field `target`. Derivatives of `target` are integrated by parts and
  its time-shifted copies count as `target`.
- On a 2PI effective action `DiagramExpr{Rep, EffectiveActionRole}`: cuts a propagator
  matching `target` (`Propagator(f)`, `Anomalous(f)`, `Fbar(f)`, or a field family) to
  produce a `DiagramExpr{Rep, SelfEnergyRole}` (`δΓ₂/δG`).
- On a self-energy `DiagramExpr{Rep, SelfEnergyRole}`: second functional derivative
  `δΣ/δG` producing a 4-point Bethe-Salpeter irreducible kernel
  (`DiagramExpr{Rep, BetheSalpeterRole}`).
- With respect to an external background field `A` (`@cfields`): supports
  `mode=VariationMode.Partial` (`∂/∂A|_G`) and `mode=VariationMode.Total` (full Dyson chain
  rule `∂/∂A|_G + (δ/δG) ∘ (G Λ_A G)`).

`KeldyshContraction.δ` is a Unicode alias for `vary`.
"""
vary(expr::QExpr, target) = diff(expr, target)
"""Unicode alias for [`vary`](@ref)."""
const δ = vary

function _ensure_rotated_tree_for_eom(tree::QExpr)::QExpr
    if tree.contour.basis_kind === BasisKind.ContourPM
        return change_basis(tree, DefaultBasis())
    end
    for (_, w) in tree.terms
        for (fk, _) in w.terms
            for cf in fk.cfields
                is_contour_branch(cf.branch) &&
                    return change_basis(tree, DefaultBasis(); from_basis=ContourPM())
            end
        end
    end
    return tree
end

"""
    one_point_eom(S_shifted::Action, φ::Union{CFieldFamily,CFieldAtom})

Extract the tree-level Gross-Pitaevskii / one-point equation of motion by varying
`S_shifted` with respect to `bar(φ[Quantum])` and setting `φ[Quantum] => 0` and all
fluctuation fields to zero. Actions in the unrotated [`ContourPM`](@ref) basis are rotated
into [`DefaultBasis`](@ref) automatically before varying.
"""
function one_point_eom(S_shifted::QExpr, φ::CFieldFamily)::QExpr
    tree = _ensure_rotated_tree_for_eom(fluctuation_sector(S_shifted, 0))
    varied = diff(tree, bar(φ[Quantum]))
    if iszero(varied)
        varied = diff(tree, φ[Quantum])
    end
    return substitute(varied, φ[Quantum] => 0, bar(φ[Quantum]) => 0)
end

function one_point_eom(S_shifted::QExpr, φ::CFieldAtom)::QExpr
    tree = _ensure_rotated_tree_for_eom(fluctuation_sector(S_shifted, 0))
    q_target = is_unbranched(φ.branch) ? bar(φ.family[Quantum]) : bar(φ)
    varied = diff(tree, q_target)
    if iszero(varied) && is_unbranched(φ.branch)
        varied = diff(tree, φ.family[Quantum])
    end
    return substitute(varied, φ.family[Quantum] => 0, bar(φ.family[Quantum]) => 0)
end

function one_point_eom(A::Action, φ::Union{CFieldFamily,CFieldAtom})::QExpr
    return one_point_eom(A.S_bg, φ)
end

#########################
#  TermInterface v2 & SymbolicUtils Rewriting on QExpr
#########################

function TermInterface.iscall(e::QExpr)::Bool
    isempty(e.terms) && return false
    length(e) > 1 && return true
    mono, w = e.terms[1]
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) +
        length(fk.cfields) +
        length(fk.kernels) +
        length(fk.tensors) +
        length(mono.fields)
    if n_factors > 1
        return true
    elseif n_factors == 1
        if length(mono.fields) == 1
            return TermInterface.iscall(mono.fields[1])
        elseif length(fk.tensors) == 1
            return TermInterface.iscall(fk.tensors[1])
        end
    end
    return false
end

function TermInterface.operation(e::QExpr)
    length(e) > 1 && return (+)
    mono, w = e.terms[1]
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) +
        length(fk.cfields) +
        length(fk.kernels) +
        length(fk.tensors) +
        length(mono.fields)
    if n_factors == 1
        if length(mono.fields) == 1 && TermInterface.iscall(mono.fields[1])
            return TermInterface.operation(mono.fields[1])
        elseif length(fk.tensors) == 1 && TermInterface.iscall(fk.tensors[1])
            return TermInterface.operation(fk.tensors[1])
        end
    end
    return (*)
end

function TermInterface.arguments(e::QExpr)::Vector{Any}
    if length(e) > 1
        out = Any[]
        for (mono, w) in e.terms
            for (fk, c) in w.terms
                push!(
                    out,
                    QExpr(
                        Pair{FieldMonomial,WeightExpr}[mono => WeightExpr(fk, c)], e.contour
                    ),
                )
            end
        end
        return out
    end
    mono, w = e.terms[1]
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) +
        length(fk.cfields) +
        length(fk.kernels) +
        length(fk.tensors) +
        length(mono.fields)
    if n_factors == 1
        if length(mono.fields) == 1 && TermInterface.iscall(mono.fields[1])
            return Any[x for x in TermInterface.arguments(mono.fields[1])]
        elseif length(fk.tensors) == 1 && TermInterface.iscall(fk.tensors[1])
            return Any[x for x in TermInterface.arguments(fk.tensors[1])]
        end
    end
    out = Any[]
    !isone(c) && push!(out, c)
    for cf in fk.cfields
        push!(out, cf)
    end
    for k in fk.kernels
        push!(out, k)
    end
    for t in fk.tensors
        push!(out, t)
    end
    for f in mono.fields
        push!(out, f)
    end
    return out
end

function TermInterface.maketerm(::Type{QExpr}, f, args, metadata=nothing)
    res = if f === :+
        acc = zero(QExpr)
        for a in args
            acc = acc + qexpr(a)
        end
        acc
    elseif f === :*
        acc = one(QExpr)
        for a in args
            acc = acc * qexpr(a)
        end
        acc
    elseif f isa TensorSpecies.T
        qexpr(TermInterface.maketerm(TensorAtom, f, args, metadata))
    elseif f isa Symbol
        throw(ArgumentError("unsupported symbolic QExpr maketerm operation :$f"))
    else
        qexpr(f(args...))
    end
    if metadata isa ContourMeta && isequal(res.contour, DEFAULT_CONTOUR_META)
        return QExpr(res.terms, metadata)
    end
    return res
end

function _postwalk_rewrite_into!(out::Vector{Any}, x, rule)::Nothing
    if TermInterface.iscall(x)
        args = TermInterface.arguments(x)
        changed = false
        new_args = Vector{Any}(undef, length(args))
        child_out = Vector{Any}(undef, 1)
        for i in eachindex(args)
            _postwalk_rewrite_into!(child_out, args[i], rule)
            new_arg = child_out[1]
            new_args[i] = new_arg
            if new_arg !== args[i] && !isequal(new_arg, args[i])
                changed = true
            end
        end
        if changed
            meta = x isa QExpr ? x.contour : nothing
            x = TermInterface.maketerm(
                typeof(x), TermInterface.operation(x), new_args, meta
            )
        end
    end
    y = rule(x)
    out[1] = y === nothing ? x : y
    return nothing
end

"""
    rewrite(expr, rule)

Apply a `SymbolicUtils.@rule` (or any callable returning a replacement or `nothing`) in
bottom-up postorder across a `QExpr`, `WeightExpr`, or legacy `QField` via `TermInterface` v2.
"""
function rewrite(expr::QExpr, rule)::QExpr
    buf = Vector{Any}(undef, 1)
    _postwalk_rewrite_into!(buf, expr, rule)
    res = buf[1]
    return res isa QExpr ? res : qexpr(res)
end
function rewrite(expr::WeightExpr, rule)::WeightExpr
    buf = Vector{Any}(undef, 1)
    _postwalk_rewrite_into!(buf, expr, rule)
    res = buf[1]
    return res isa WeightExpr ? res : WeightExpr(res)
end
rewrite(expr::QField, rule)::QExpr = rewrite(qexpr(expr), rule)

# Virtual `partial` TermInterface v2 on legacy Field so `partial(ϕ[Classical], :x)` works
TermInterface.iscall(f::Field)::Bool = !isempty(derivative_multiindex(f))
function TermInterface.operation(f::Field)
    TermInterface.iscall(f) && return partial
    return throw(ArgumentError("non-call Field has no operation"))
end
function TermInterface.arguments(f::Field)
    d = derivative_multiindex(f)
    isempty(d) && return Any[]
    new_d, last_ax = _strip_one_fixed_deriv(d)
    return Any[reconstruct(f; derivative=new_d), last_ax]
end
function TermInterface.maketerm(::Type{Field{S}}, f, args, metadata=nothing) where {S}
    return f(args...)
end

for _T in (QExpr, WeightExpr, FieldAtom, TensorAtom)
    @eval SymbolicUtils.vartype(::Type{$_T}) = SymbolicUtils.SymReal
    @eval SymbolicUtils.vartype(::$_T) = SymbolicUtils.SymReal
end
SymbolicUtils.vartype(::Type{<:Field}) = SymbolicUtils.SymReal
SymbolicUtils.vartype(::Field) = SymbolicUtils.SymReal

#########################
#     Base.show
#########################

function _show_qexpr_monomial(io::IO, mono::FieldMonomial, fk::FactorKey, c::Coeff)
    has_fk = !is_unit_factor_key(fk)
    has_f = !isempty(mono.fields)
    if !has_fk && !has_f
        show(io, c)
        return nothing
    end
    wrote = false
    if !isone(c)
        if c == -one(Coeff)
            write(io, "-")
        elseif length(ExactScalars.terms(c)) > 1
            write(io, "(")
            show(io, c)
            write(io, ")*")
        else
            show(io, c)
            write(io, "*")
        end
    end
    for k in fk.kernels
        wrote && write(io, "*")
        show(io, k)
        wrote = true
    end
    for t in fk.tensors
        wrote && write(io, "*")
        show(io, t)
        wrote = true
    end
    for cf in fk.cfields
        wrote && write(io, "*")
        show(io, cf)
        wrote = true
    end
    for (i, f) in enumerate(mono.fields)
        (wrote || i > 1) && write(io, "*")
        show(io, f)
    end
    return nothing
end

function Base.show(io::IO, e::QExpr)
    if isempty(e.terms)
        write(io, "0")
        return nothing
    end
    first_item = true
    for (mono, w) in e.terms
        for (fk, c) in w.terms
            first_item || write(io, " + ")
            first_item = false
            _show_qexpr_monomial(io, mono, fk, c)
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::QExpr)
    if isempty(e.terms)
        write(io, "QExpr (0)")
        return nothing
    end
    n = length(e)
    write(
        io,
        "QExpr with ",
        string(n),
        n == 1 ? " term" : " terms",
        " [",
        string(e.contour.contour_tag),
        " / ",
        string(e.contour.basis_tag),
        "]:\n  ",
    )
    show(io, e)
    return nothing
end
