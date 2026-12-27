# Unified expression-first Keldysh algebra (`QExpr`):
# - Concrete `ScalarMonomial` (params, cfields, dimpoly, tensors, kernels)
# - Concrete `QTermExpr` (ExactScalar coeff, ScalarMonomial, canonical FieldAtom vector)
# - Concrete merged-key `QExpr` (sorted terms, exact cancellation, Grassmann nilpotency)
# - Exact `bar`, `adjoint`, `partial`, simultaneous `substitute`, `diff`, `shift`, `one_point_eom`

#########################
#     ScalarMonomial
#########################

"""Single symbolic coupling parameter raised to a positive integer power."""
struct ParamFactor
    param::Param
    conjugated::Bool
    power::Int
end

function Base.isequal(a::ParamFactor, b::ParamFactor)::Bool
    return isequal(a.param, b.param) && a.conjugated == b.conjugated && a.power == b.power
end
Base.:(==)(a::ParamFactor, b::ParamFactor) = isequal(a, b)
function Base.hash(p::ParamFactor, h::UInt)
    return hash(ParamFactor, hash(p.power, hash(p.conjugated, hash(p.param, h))))
end
function Base.isless(a::ParamFactor, b::ParamFactor)::Bool
    isequal(a.param, b.param) || return isless(a.param, b.param)
    a.conjugated == b.conjugated || return a.conjugated < b.conjugated
    return a.power < b.power
end

function _conj_param_factor(p::ParamFactor)::ParamFactor
    p.param.is_complex || return p
    return ParamFactor(p.param, !p.conjugated, p.power)
end

function _normalize_param_factors(raw::Vector{ParamFactor})::Vector{ParamFactor}
    isempty(raw) && return ParamFactor[]
    sorted = sort(raw; by=x -> (x.param, x.conjugated))
    out = ParamFactor[]
    sizehint!(out, length(sorted))
    cur_p = sorted[1].param
    cur_c = sorted[1].conjugated
    cur_e = sorted[1].power
    @inbounds for i in 2:length(sorted)
        f = sorted[i]
        if isequal(f.param, cur_p) && f.conjugated == cur_c
            cur_e += f.power
        else
            cur_e > 0 && push!(out, ParamFactor(cur_p, cur_c, cur_e))
            cur_p = f.param
            cur_c = f.conjugated
            cur_e = f.power
        end
    end
    cur_e > 0 && push!(out, ParamFactor(cur_p, cur_c, cur_e))
    return out
end

"""Concrete commuting scalar part of a `QTermExpr`."""
struct ScalarMonomial
    params::Vector{ParamFactor}
    cfields::Vector{CFieldAtom}
    dimpoly::DimPoly
    tensors::Vector{TensorAtom}
    kernels::Vector{KernelFactor}
end

const EMPTY_SCALARS = ScalarMonomial(
    ParamFactor[], CFieldAtom[], one(DimPoly), TensorAtom[], KernelFactor[]
)

@inline function is_empty_scalars(s::ScalarMonomial)::Bool
    return isempty(s.params) &&
           isempty(s.cfields) &&
           isone(s.dimpoly) &&
           isempty(s.tensors) &&
           isempty(s.kernels)
end

function Base.isequal(a::ScalarMonomial, b::ScalarMonomial)::Bool
    return isequal(a.params, b.params) &&
           isequal(a.cfields, b.cfields) &&
           isequal(a.dimpoly, b.dimpoly) &&
           isequal(a.tensors, b.tensors) &&
           isequal(a.kernels, b.kernels)
end
Base.:(==)(a::ScalarMonomial, b::ScalarMonomial) = isequal(a, b)
function Base.hash(s::ScalarMonomial, h::UInt)
    return hash(
        ScalarMonomial,
        hash(
            s.kernels, hash(s.tensors, hash(s.dimpoly, hash(s.cfields, hash(s.params, h))))
        ),
    )
end

function Base.isless(a::ScalarMonomial, b::ScalarMonomial)::Bool
    isequal(a.params, b.params) || return _vec_isless(a.params, b.params)
    isequal(a.cfields, b.cfields) || return _vec_isless(a.cfields, b.cfields)
    isequal(a.kernels, b.kernels) || return _vec_isless(a.kernels, b.kernels)
    isequal(a.tensors, b.tensors) || return _vec_isless(a.tensors, b.tensors)
    return isless(a.dimpoly, b.dimpoly)
end

function _mul_scalars(a::ScalarMonomial, b::ScalarMonomial)::Tuple{Int8,ScalarMonomial}
    is_empty_scalars(a) && return (Int8(1), b)
    is_empty_scalars(b) && return (Int8(1), a)
    dp = a.dimpoly * b.dimpoly
    iszero(dp) && return (Int8(0), EMPTY_SCALARS)
    params = _normalize_param_factors(vcat(a.params, b.params))
    cfields = sort!(vcat(a.cfields, b.cfields))
    tsign, tensors = _canonicalize_tensor_list(vcat(a.tensors, b.tensors))
    iszero(tsign) && return (Int8(0), EMPTY_SCALARS)
    kernels = sort!(vcat(a.kernels, b.kernels))
    return (tsign, ScalarMonomial(params, cfields, dp, tensors, kernels))
end

function _conj_tensor_atom(t::TensorAtom)::TensorAtom
    if (t.kind === TensorKind.Pauli || t.kind === TensorKind.SUNGenerator) &&
        length(t.indices) == 3
        return TensorAtom(
            t.kind, t.name, SymIndex[t.indices[1], t.indices[3], t.indices[2]]
        )
    end
    return t
end

function _conj_scalars(s::ScalarMonomial)::ScalarMonomial
    is_empty_scalars(s) && return EMPTY_SCALARS
    params = _normalize_param_factors(ParamFactor[_conj_param_factor(p) for p in s.params])
    cfields = sort!(CFieldAtom[bar(c) for c in s.cfields])
    _, tensors = _canonicalize_tensor_list(
        TensorAtom[_conj_tensor_atom(t) for t in s.tensors]
    )
    return ScalarMonomial(params, cfields, conj(s.dimpoly), tensors, copy(s.kernels))
end

#########################
#   QTermExpr & QExpr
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

"""Single canonical monomial term in a [`QExpr`](@ref)."""
struct QTermExpr
    coeff::ExactScalar
    scalars::ScalarMonomial
    fields::Vector{FieldAtom}
end

function _make_qterm(
    coeff::ExactScalar, scalars::ScalarMonomial, fields::Vector{FieldAtom}
)::QTermExpr
    (iszero(coeff) || iszero(scalars.dimpoly)) &&
        return QTermExpr(zero(ExactScalar), EMPTY_SCALARS, FieldAtom[])
    tsign, canon_tensors = _canonicalize_tensor_list(scalars.tensors)
    iszero(tsign) && return QTermExpr(zero(ExactScalar), EMPTY_SCALARS, FieldAtom[])
    fs = copy(fields)
    fsign = _canonicalize_field_atoms!(fs)
    iszero(fsign) && return QTermExpr(zero(ExactScalar), EMPTY_SCALARS, FieldAtom[])
    final_c = (Int(tsign) * Int(fsign)) == 1 ? coeff : -coeff
    # Pull pure constant DimPoly into ExactScalar coeff so `2 * (1 * ψ)` merges with `2 * ψ`!
    final_scalars = if is_constant_dim(scalars.dimpoly)
        c_dim = constant_dim_value(scalars.dimpoly)
        final_c = final_c * exact_scalar(c_dim)
        ScalarMonomial(
            scalars.params,
            scalars.cfields,
            one(DimPoly),
            canon_tensors,
            scalars.kernels,
        )
    else
        ScalarMonomial(
            scalars.params,
            scalars.cfields,
            scalars.dimpoly,
            canon_tensors,
            scalars.kernels,
        )
    end
    iszero(final_c) && return QTermExpr(zero(ExactScalar), EMPTY_SCALARS, FieldAtom[])
    return QTermExpr(final_c, final_scalars, fs)
end

Base.iszero(t::QTermExpr) = iszero(t.coeff)
function Base.isequal(a::QTermExpr, b::QTermExpr)::Bool
    return isequal(a.coeff, b.coeff) &&
           isequal(a.scalars, b.scalars) &&
           isequal(a.fields, b.fields)
end
Base.:(==)(a::QTermExpr, b::QTermExpr) = isequal(a, b)
function Base.hash(t::QTermExpr, h::UInt)
    return hash(QTermExpr, hash(t.fields, hash(t.scalars, hash(t.coeff, h))))
end

@inline function _qterm_key_isless(a::QTermExpr, b::QTermExpr)::Bool
    isequal(a.fields, b.fields) || return _vec_isless(a.fields, b.fields)
    return isless(a.scalars, b.scalars)
end

@inline function _qterm_same_key(a::QTermExpr, b::QTermExpr)::Bool
    return isequal(a.fields, b.fields) && isequal(a.scalars, b.scalars)
end

function _normalize_qexpr_terms(raw::Vector{QTermExpr})::Vector{QTermExpr}
    nonzeros = QTermExpr[t for t in raw if !iszero(t)]
    isempty(nonzeros) && return QTermExpr[]
    sort!(nonzeros; lt=_qterm_key_isless)
    out = QTermExpr[]
    sizehint!(out, length(nonzeros))
    cur = nonzeros[1]
    @inbounds for i in 2:length(nonzeros)
        t = nonzeros[i]
        if _qterm_same_key(cur, t)
            cur = QTermExpr(cur.coeff + t.coeff, cur.scalars, cur.fields)
        else
            !iszero(cur.coeff) && push!(out, cur)
            cur = t
        end
    end
    !iszero(cur.coeff) && push!(out, cur)
    return out
end

"""
    QExpr

Unified expression-first Keldysh algebra value. Holds a canonical merged-key sum of
monomials carrying exact `Sqrt2{ComplexRationals}` coefficients, coupling parameters,
c-number backgrounds, `DimPoly` dimension factors, internal-symmetry tensors, non-local
kernels, and quantum field atoms.
"""
struct QExpr
    terms::Vector{QTermExpr}

    function QExpr(terms::Vector{QTermExpr})
        return new(_normalize_qexpr_terms(terms))
    end
end

QExpr() = QExpr(QTermExpr[])

function qexpr(x::QExpr)::QExpr
    return x
end
function qexpr(c::ExactScalar)::QExpr
    iszero(c) && return QExpr()
    return QExpr(QTermExpr[QTermExpr(c, EMPTY_SCALARS, FieldAtom[])])
end
qexpr(c::Number)::QExpr = qexpr(exact_scalar(c))
function qexpr(a::FieldAtom)::QExpr
    return QExpr(QTermExpr[_make_qterm(one(ExactScalar), EMPTY_SCALARS, FieldAtom[a])])
end
qexpr(f::FieldFamily)::QExpr = qexpr(field_atom(f))
qexpr(f::Field)::QExpr = qexpr(field_atom(f))
function qexpr(q::QMul)::QExpr
    iszero(q) && return QExpr()
    fs = FieldAtom[field_atom(f) for f in q.args_nc]
    return QExpr(QTermExpr[_make_qterm(exact_scalar(q.arg_c), EMPTY_SCALARS, fs)])
end
function qexpr(q::QAdd)::QExpr
    raw = QTermExpr[]
    sizehint!(raw, length(q.arguments))
    for t in q.arguments
        iszero(t) && continue
        fs = FieldAtom[field_atom(f) for f in t.args_nc]
        push!(raw, _make_qterm(exact_scalar(t.arg_c), EMPTY_SCALARS, fs))
    end
    return QExpr(raw)
end
function qexpr(p::Param)::QExpr
    sc = ScalarMonomial(
        ParamFactor[ParamFactor(p, false, 1)],
        CFieldAtom[],
        one(DimPoly),
        TensorAtom[],
        KernelFactor[],
    )
    return QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
end
function qexpr(c::CFieldAtom)::QExpr
    sc = ScalarMonomial(
        ParamFactor[], CFieldAtom[c], one(DimPoly), TensorAtom[], KernelFactor[]
    )
    return QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
end
qexpr(c::CFieldFamily)::QExpr = qexpr(CFieldAtom(c))
function qexpr(p::DimPoly)::QExpr
    iszero(p) && return QExpr()
    raw = QTermExpr[]
    sizehint!(raw, length(p.terms))
    for (m, c) in p.terms
        dp = DimPoly(Pair{DimMonomial,ComplexRationals}[m => one(ComplexRationals)])
        sc = ScalarMonomial(ParamFactor[], CFieldAtom[], dp, TensorAtom[], KernelFactor[])
        push!(raw, _make_qterm(exact_scalar(c), sc, FieldAtom[]))
    end
    return QExpr(raw)
end
function qexpr(k::KernelFactor)::QExpr
    sc = ScalarMonomial(
        ParamFactor[], CFieldAtom[], one(DimPoly), TensorAtom[], KernelFactor[k]
    )
    return QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
end
function qexpr(t::TensorAtom)::QExpr
    sc = ScalarMonomial(
        ParamFactor[], CFieldAtom[], one(DimPoly), TensorAtom[t], KernelFactor[]
    )
    return QExpr(QTermExpr[_make_qterm(one(ExactScalar), sc, FieldAtom[])])
end
qexpr(t::AbstractTensor)::QExpr = qexpr(tensor_atom(t))
function qexpr(te::TensorExpr)::QExpr
    iszero(te) && return QExpr()
    raw = QTermExpr[]
    for (atoms, dp) in te.terms
        for (m, c) in dp.terms
            mono_dp = DimPoly(
                Pair{DimMonomial,ComplexRationals}[m => one(ComplexRationals)]
            )
            sc = ScalarMonomial(
                ParamFactor[], CFieldAtom[], mono_dp, copy(atoms), KernelFactor[]
            )
            push!(raw, _make_qterm(exact_scalar(c), sc, FieldAtom[]))
        end
    end
    return QExpr(raw)
end

Base.zero(::Type{QExpr}) = QExpr()
Base.zero(::QExpr) = QExpr()
Base.one(::Type{QExpr}) = qexpr(one(ExactScalar))
Base.one(::QExpr) = one(QExpr)
Base.iszero(e::QExpr) = isempty(e.terms)
function Base.isone(e::QExpr)
    return length(e.terms) == 1 &&
           isone(e.terms[1].coeff) &&
           is_empty_scalars(e.terms[1].scalars) &&
           isempty(e.terms[1].fields)
end
Base.length(e::QExpr) = length(e.terms)
terms(e::QExpr) = copy(e.terms)

Base.isequal(a::QExpr, b::QExpr) = isequal(a.terms, b.terms)
Base.:(==)(a::QExpr, b::QExpr) = isequal(a, b)
Base.hash(e::QExpr, h::UInt) = hash(QExpr, hash(e.terms, h))

#########################
#      Arithmetic
#########################

function _neg_qexpr(e::QExpr)::QExpr
    return QExpr(QTermExpr[QTermExpr(-t.coeff, t.scalars, t.fields) for t in e.terms])
end

function _add_qexpr(a::QExpr, b::QExpr)::QExpr
    isempty(a.terms) && return b
    isempty(b.terms) && return a
    raw = Vector{QTermExpr}(undef, length(a.terms) + length(b.terms))
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return QExpr(raw)
end

function _mul_qexpr(a::QExpr, b::QExpr)::QExpr
    (isempty(a.terms) || isempty(b.terms)) && return QExpr()
    raw = QTermExpr[]
    sizehint!(raw, length(a.terms) * length(b.terms))
    for ta in a.terms
        for tb in b.terms
            sc_sign, sc = _mul_scalars(ta.scalars, tb.scalars)
            iszero(sc_sign) && continue
            c = ta.coeff * tb.coeff
            sc_sign != 1 && (c = -c)
            fs = vcat(ta.fields, tb.fields)
            # Expand DimPoly sum if sc.dimpoly has > 1 terms
            if length(sc.dimpoly.terms) <= 1
                push!(raw, _make_qterm(c, sc, fs))
            else
                for (m, mc) in sc.dimpoly.terms
                    dp_m = DimPoly(
                        Pair{DimMonomial,ComplexRationals}[m => one(ComplexRationals)]
                    )
                    sc_m = ScalarMonomial(
                        sc.params, sc.cfields, dp_m, sc.tensors, sc.kernels
                    )
                    push!(raw, _make_qterm(c * exact_scalar(mc), sc_m, fs))
                end
            end
        end
    end
    return QExpr(raw)
end

function _pow_qexpr(e::QExpr, n::Integer)::QExpr
    k = Int(n)
    k < 0 && throw(DomainError(k, "negative powers of QExpr are not supported"))
    k == 0 && return one(QExpr)
    acc = one(QExpr)
    base = e
    while k > 0
        isodd(k) && (acc = _mul_qexpr(acc, base))
        k >>= 1
        k > 0 && (base = _mul_qexpr(base, base))
    end
    return acc
end

const _QExprPure = Union{
    QExpr,FieldAtom,FieldFamily,Param,CFieldFamily,CFieldAtom,KernelFactor,TensorAtom
}
const _QExprOperand = Union{
    _QExprPure,TensorExpr,AbstractTensor,DimPoly,ExactScalar,Field,QMul,QAdd,Number
}

Base.:-(a::_QExprPure) = _neg_qexpr(qexpr(a))

# Pure QExpr-family arithmetic
Base.:+(a::_QExprPure, b::_QExprPure) = _add_qexpr(qexpr(a), qexpr(b))
Base.:-(a::_QExprPure, b::_QExprPure) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
Base.:*(a::_QExprPure, b::_QExprPure) = _mul_qexpr(qexpr(a), qexpr(b))

# Pairwise interactions with Number, DimPoly, ExactScalar, AbstractTensor, TensorExpr, and legacy QField
for Other in (Number, DimPoly, ExactScalar, AbstractTensor, TensorExpr, Field, QMul, QAdd)
    @eval begin
        Base.:+(a::_QExprPure, b::$Other) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::$Other, b::_QExprPure) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:-(a::_QExprPure, b::$Other) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:-(a::$Other, b::_QExprPure) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:*(a::_QExprPure, b::$Other) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:*(a::$Other, b::_QExprPure) = _mul_qexpr(qexpr(a), qexpr(b))
    end
end

# Exact division by scalars and single-term DimPoly (e.g. `λ / (24 * N)`, `g / sqrt(N)`).
Base.:/(a::_QExprPure, b::Number) = _mul_qexpr(qexpr(a), qexpr(inv(exact_scalar(b))))
Base.://(a::_QExprPure, b::Number) = a / b
Base.:/(a::_QExprPure, b::ExactScalar) = _mul_qexpr(qexpr(a), qexpr(inv(b)))
Base.:/(a::_QExprPure, b::DimPoly) = _mul_qexpr(qexpr(a), qexpr(inv(b)))

Base.:^(a::_QExprPure, n::Integer) = _pow_qexpr(qexpr(a), n)

# Allow QField (Field, QMul, QAdd) to interact with DimPoly, AbstractTensor, TensorExpr, ExactScalar
for Other in (DimPoly, AbstractTensor, TensorExpr, ExactScalar)
    @eval begin
        Base.:*(a::QField, b::$Other) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:*(a::$Other, b::QField) = _mul_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::QField, b::$Other) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:+(a::$Other, b::QField) = _add_qexpr(qexpr(a), qexpr(b))
        Base.:-(a::QField, b::$Other) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
        Base.:-(a::$Other, b::QField) = _add_qexpr(qexpr(a), _neg_qexpr(qexpr(b)))
    end
end
Base.:/(a::QField, b::DimPoly) = _mul_qexpr(qexpr(a), qexpr(inv(b)))

#########################
#  bar, adjoint, partial
#########################

function bar(e::QExpr)::QExpr
    raw = QTermExpr[]
    sizehint!(raw, length(e.terms))
    for t in e.terms
        # Reverse field order so Grassmann conjugation preserves exact signs: bar(ψ̄ ψ) == ψ̄ ψ!
        rev_fs = FieldAtom[bar(t.fields[i]) for i in length(t.fields):-1:1]
        push!(raw, _make_qterm(conj(t.coeff), _conj_scalars(t.scalars), rev_fs))
    end
    return QExpr(raw)
end

function Base.adjoint(e::QExpr)::QExpr
    raw = QTermExpr[]
    sizehint!(raw, length(e.terms))
    for t in e.terms
        rev_fs = FieldAtom[adjoint(t.fields[i]) for i in length(t.fields):-1:1]
        push!(raw, _make_qterm(conj(t.coeff), _conj_scalars(t.scalars), rev_fs))
    end
    return QExpr(raw)
end
Base.adjoint(p::Param)::QExpr =
    if p.is_complex
        QExpr(
            QTermExpr[QTermExpr(
                one(ExactScalar),
                ScalarMonomial(
                    ParamFactor[ParamFactor(p, true, 1)],
                    CFieldAtom[],
                    one(DimPoly),
                    TensorAtom[],
                    KernelFactor[],
                ),
                FieldAtom[],
            ),],
        )
    else
        qexpr(p)
    end
bar(p::Param)::QExpr = adjoint(p)
Base.conj(p::Param)::QExpr = adjoint(p)

function partial(e::QExpr, axis::Symbol)::QExpr
    derivative_axis_slot(axis)
    raw = QTermExpr[]
    for t in e.terms
        # Differentiate each cfield factor (Leibniz rule)
        for i in eachindex(t.scalars.cfields)
            cfs = copy(t.scalars.cfields)
            cfs[i] = partial(cfs[i], axis)
            sort!(cfs)
            sc = ScalarMonomial(
                t.scalars.params,
                cfs,
                t.scalars.dimpoly,
                t.scalars.tensors,
                t.scalars.kernels,
            )
            push!(raw, _make_qterm(t.coeff, sc, t.fields))
        end
        # Differentiate each quantum field atom preserving Grassmann order
        for i in eachindex(t.fields)
            fs = copy(t.fields)
            fs[i] = partial(fs[i], axis)
            push!(raw, _make_qterm(t.coeff, t.scalars, fs))
        end
    end
    return QExpr(raw)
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
    raw = QTermExpr[]
    for t in e.terms
        for i in eachindex(t.scalars.cfields)
            cf = t.scalars.cfields[i]
            (is_local_coord(cf.coord) || isequal(cf.coord, c)) || continue
            cfs = copy(t.scalars.cfields)
            cfs[i] = partial(cf, axis)
            sort!(cfs)
            sc = ScalarMonomial(
                t.scalars.params,
                cfs,
                t.scalars.dimpoly,
                t.scalars.tensors,
                t.scalars.kernels,
            )
            push!(raw, _make_qterm(t.coeff, sc, t.fields))
        end
        for i in eachindex(t.fields)
            fa = t.fields[i]
            (is_local_coord(fa.coord) || isequal(fa.coord, c)) || continue
            fs = copy(t.fields)
            fs[i] = partial(fa, axis)
            push!(raw, _make_qterm(t.coeff, t.scalars, fs))
        end
    end
    return QExpr(raw)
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

#########################
#  Simultaneous substitute & shift
#########################

function _apply_atom_decorators(
    e::QExpr,
    orientation::Orientation.T,
    branch::FieldBranch.T,
    indices::Vector{SymIndex},
    coord::CoordExpr,
    reg::Regularisation.T,
    deriv::DerivativeMultiIndex,
)::QExpr
    out = e
    if orientation === Orientation.Barred
        out = bar(out)
    end
    raw = QTermExpr[]
    for t in out.terms
        new_cfs = CFieldAtom[
            CFieldAtom(
                cf.family,
                cf.orientation,
                branch === FieldBranch.Unbranched ? cf.branch : branch,
                isempty(indices) ? copy(cf.indices) : vcat(cf.indices, indices),
                is_local_coord(coord) ? cf.coord : coord,
                cf.deriv,
            ) for cf in t.scalars.cfields
        ]
        sort!(new_cfs)
        new_fs = FieldAtom[
            reconstruct_atom(
                fa;
                branch=(branch === FieldBranch.Unbranched ? fa.branch : branch),
                indices=(isempty(indices) ? copy(fa.indices) : vcat(fa.indices, indices)),
                coord=(is_local_coord(coord) ? fa.coord : coord),
                reg=(reg === Regularisation.Zero ? fa.reg : reg),
            ) for fa in t.fields
        ]
        sc = ScalarMonomial(
            t.scalars.params,
            new_cfs,
            t.scalars.dimpoly,
            t.scalars.tensors,
            t.scalars.kernels,
        )
        push!(raw, _make_qterm(t.coeff, sc, new_fs))
    end
    decorated = QExpr(raw)
    if !isempty(deriv)
        for axis in derivative_axes(deriv)
            decorated = partial(decorated, axis)
        end
    end
    return decorated
end

function _merge_derivs(
    a::DerivativeMultiIndex, b::DerivativeMultiIndex
)::DerivativeMultiIndex
    out = a
    for axis in derivative_axes(b)
        out = append_derivative(out, axis)
    end
    return out
end

@inline function _matches_field_family(a::FieldAtom, f::FieldFamily)::Bool
    return a.name === name(f) &&
           a.stats === field_statistics(f) &&
           a.real == is_self_conjugate(f) &&
           Int(a.charge) == field_charge(f) &&
           isequal(a.family_indices, field_indices(f))
end

"""
    substitute(expr, rules::Pair...)

Simultaneous algebraic homomorphism replacing fields, field families, c-fields, coupling
parameters, or Trotter regulators across `expr`.
"""
function substitute(expr, rules::Pair...)::QExpr
    e = qexpr(expr)
    isempty(rules) && return e
    result = zero(QExpr)
    for t in e.terms
        term_acc = qexpr(t.coeff)
        # 1. Parameters
        for pf in t.scalars.params
            replaced = false
            for (lhs, rhs) in rules
                if lhs isa Param && isequal(lhs, pf.param)
                    val = pf.conjugated ? bar(qexpr(rhs)) : qexpr(rhs)
                    term_acc = _mul_qexpr(term_acc, _pow_qexpr(val, pf.power))
                    replaced = true
                    break
                end
            end
            if !replaced
                sc = ScalarMonomial(
                    ParamFactor[pf],
                    CFieldAtom[],
                    one(DimPoly),
                    TensorAtom[],
                    KernelFactor[],
                )
                term_acc = _mul_qexpr(
                    term_acc, QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
                )
            end
        end
        # 2. DimPoly, tensors, kernels
        if !isone(t.scalars.dimpoly) ||
            !isempty(t.scalars.tensors) ||
            !isempty(t.scalars.kernels)
            sc = ScalarMonomial(
                ParamFactor[],
                CFieldAtom[],
                t.scalars.dimpoly,
                t.scalars.tensors,
                t.scalars.kernels,
            )
            term_acc = _mul_qexpr(
                term_acc, QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
            )
        end
        # 3. CFields (exact matches before conjugate / family fallbacks)
        for cf in t.scalars.cfields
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
                        lhs.branch === cf.branch &&
                        isempty(lhs.indices) &&
                        is_local_coord(lhs.coord) &&
                        isempty(lhs.deriv) &&
                        lhs.orientation === Orientation.Unbarred &&
                        cf.orientation === Orientation.Barred
                        term_acc = _mul_qexpr(
                            term_acc,
                            _apply_atom_decorators(
                                qexpr(rhs),
                                Orientation.Barred,
                                FieldBranch.Unbranched,
                                cf.indices,
                                cf.coord,
                                Regularisation.Zero,
                                cf.deriv,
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
                                Regularisation.Zero,
                                cf.deriv,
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
        # 4. Quantum fields (exact matches before family / regulator fallbacks)
        for fa in t.fields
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
                            ),
                        )
                        replaced = true
                        break
                    elseif lhs isa Regularisation.T && fa.reg === lhs
                        new_reg = rhs::Regularisation.T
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
    return result
end

"""
    shift(expr, ψ => φ)

Shift quantum field family `ψ` by background c-number field `φ` (`ψ -> φ + ψ`), propagating
the shift simultaneously across Keldysh branches, orientation (`bar`), internal indices,
spacetime coordinates, regularisation, and derivatives.
"""
function shift(expr, rules::Pair{<:FieldFamily,<:Union{CFieldFamily,CFieldAtom}}...)::QExpr
    sub_rules = Pair[fam => (qexpr(bg) + qexpr(fam)) for (fam, bg) in rules]
    return substitute(expr, sub_rules...)
end

"""
    fluctuation_sector(expr, degree::Int)

Retain only terms in `expr` with total quantum-field degree equal to `degree`.
"""
function fluctuation_sector(expr, degree::Int)::QExpr
    e = qexpr(expr)
    return QExpr(QTermExpr[t for t in e.terms if length(t.fields) == degree])
end

#########################
#  Functional Variation (diff)
#########################

"""
    diff(expr, atom)

Exact algebraic derivative of `expr` with respect to a `CFieldAtom`, `FieldAtom`, `Field`,
or `Param` (using exact Grassmann left-derivative signs for fermionic fields).
"""
function Base.diff(expr::QExpr, target::CFieldAtom)::QExpr
    raw = QTermExpr[]
    for t in expr.terms
        cnt = count(c -> isequal(c, target), t.scalars.cfields)
        cnt == 0 && continue
        rem = CFieldAtom[]
        removed = false
        for c in t.scalars.cfields
            if !removed && isequal(c, target)
                removed = true
            else
                push!(rem, c)
            end
        end
        sc = ScalarMonomial(
            t.scalars.params, rem, t.scalars.dimpoly, t.scalars.tensors, t.scalars.kernels
        )
        push!(raw, _make_qterm(t.coeff * cnt, sc, t.fields))
    end
    return QExpr(raw)
end

function Base.diff(expr::QExpr, target::FieldAtom)::QExpr
    raw = QTermExpr[]
    for t in expr.terms
        ferm_before = 0
        for (i, f) in enumerate(t.fields)
            if isequal(f, target)
                sign = (is_fermionic(target) && isodd(ferm_before)) ? -1 : 1
                rem = FieldAtom[t.fields[j] for j in eachindex(t.fields) if j != i]
                push!(raw, _make_qterm(sign == 1 ? t.coeff : -t.coeff, t.scalars, rem))
            end
            is_fermionic(f) && (ferm_before += 1)
        end
    end
    return QExpr(raw)
end

Base.diff(expr::QExpr, target::Field) = diff(expr, field_atom(target))

function Base.diff(expr::QExpr, target::Param)::QExpr
    raw = QTermExpr[]
    for t in expr.terms
        for (i, pf) in enumerate(t.scalars.params)
            (isequal(pf.param, target) && !pf.conjugated) || continue
            new_params = copy(t.scalars.params)
            if pf.power == 1
                deleteat!(new_params, i)
            else
                new_params[i] = ParamFactor(pf.param, pf.conjugated, pf.power - 1)
            end
            sc = ScalarMonomial(
                new_params,
                t.scalars.cfields,
                t.scalars.dimpoly,
                t.scalars.tensors,
                t.scalars.kernels,
            )
            push!(raw, _make_qterm(t.coeff * pf.power, sc, t.fields))
        end
    end
    return QExpr(raw)
end

"""
    one_point_eom(S_shifted::QExpr, φ::CFieldFamily)

Extract the tree-level Gross-Pitaevskii / one-point equation of motion by varying
`S_shifted` with respect to `bar(φ[Quantum])` and setting `φ[Quantum] => 0` and all
fluctuation fields to zero.
"""
function one_point_eom(S_shifted::QExpr, φ::CFieldFamily)::QExpr
    tree = fluctuation_sector(S_shifted, 0)
    varied = diff(tree, bar(φ[Quantum]))
    return substitute(varied, φ[Quantum] => 0, bar(φ[Quantum]) => 0)
end

#########################
#     Base.show
#########################

function _show_scalar_monomial(io::IO, s::ScalarMonomial)::Bool
    wrote = false
    if !isone(s.dimpoly)
        write(io, "(")
        show(io, s.dimpoly)
        write(io, ")")
        wrote = true
    end
    for pf in s.params
        wrote && write(io, "*")
        write(io, string(pf.param.name))
        pf.conjugated && write(io, "̄")
        pf.power > 1 && write(io, "^", string(pf.power))
        wrote = true
    end
    for k in s.kernels
        wrote && write(io, "*")
        show(io, k)
        wrote = true
    end
    for t in s.tensors
        wrote && write(io, "*")
        show(io, t)
        wrote = true
    end
    for c in s.cfields
        wrote && write(io, "*")
        show(io, c)
        wrote = true
    end
    return wrote
end

function Base.show(io::IO, t::QTermExpr)
    has_sc = !is_empty_scalars(t.scalars)
    has_f = !isempty(t.fields)
    if !has_sc && !has_f
        show(io, t.coeff)
        return nothing
    end
    if t.coeff == -one(ExactScalar)
        write(io, "-")
    elseif !isone(t.coeff)
        show(io, t.coeff)
        write(io, "*")
    end
    wrote_sc = _show_scalar_monomial(io, t.scalars)
    for (i, f) in enumerate(t.fields)
        (wrote_sc || i > 1) && write(io, "*")
        show(io, f)
    end
    return nothing
end

function Base.show(io::IO, e::QExpr)
    if isempty(e.terms)
        write(io, "0")
        return nothing
    end
    for (i, t) in enumerate(e.terms)
        i > 1 && write(io, " + ")
        show(io, t)
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::QExpr)
    if isempty(e.terms)
        write(io, "QExpr (0)")
        return nothing
    end
    write(
        io,
        "QExpr with ",
        string(length(e.terms)),
        length(e.terms) == 1 ? " term:\n  " : " terms:\n  ",
    )
    show(io, e)
    return nothing
end
