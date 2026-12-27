#########################
#   Internal Index Types
#########################

"""
    InternalIndex(name::Symbol, space::Symbol=:flavor)

Symbolic internal index belonging to a symmetry space such as `:flavor`, `:spin`, or
`:pauli`.
"""
struct InternalIndex
    name::Symbol
    space::Symbol
end

InternalIndex(name::Symbol) = InternalIndex(name, :flavor)

function Base.isequal(a::InternalIndex, b::InternalIndex)
    return a.name === b.name && a.space === b.space
end
Base.:(==)(a::InternalIndex, b::InternalIndex) = isequal(a, b)
function Base.hash(idx::InternalIndex, h::UInt)
    return hash(InternalIndex, hash(idx.space, hash(idx.name, h)))
end
function Base.isless(a::InternalIndex, b::InternalIndex)
    a.space === b.space || return isless(a.space, b.space)
    return isless(a.name, b.name)
end

function Base.show(io::IO, idx::InternalIndex)
    write(io, string(idx.name))
    return nothing
end

#########################
#    FlavorPolynomial
#########################

@inline _to_complex_rational(x::ComplexRationals)::ComplexRationals = x
@inline function _to_complex_rational(x::Union{Integer,Rational})::ComplexRationals
    return ComplexRationals(Rational{Int64}(x), Rational{Int64}(0))
end
@inline function _to_complex_rational(
    x::Union{Complex{<:Integer},Complex{<:Rational}}
)::ComplexRationals
    return ComplexRationals(Rational{Int64}(real(x)), Rational{Int64}(imag(x)))
end
@inline function _to_complex_rational(x::Number)::ComplexRationals
    return ComplexRationals(rationalize(Int64, real(x)), rationalize(Int64, imag(x)))
end

function _normalize_flavor_terms(
    raw::Vector{Pair{Int,ComplexRationals}}
)::Vector{Pair{Int,ComplexRationals}}
    isempty(raw) && return Pair{Int,ComplexRationals}[]
    sorted = sort(raw; by=first)
    out = Pair{Int,ComplexRationals}[]
    sizehint!(out, length(sorted))
    cur_exp = sorted[1].first
    cur_coeff = sorted[1].second
    for i in 2:length(sorted)
        e, c = sorted[i]
        if e == cur_exp
            cur_coeff += c
        else
            !iszero(cur_coeff) && push!(out, cur_exp => cur_coeff)
            cur_exp = e
            cur_coeff = c
        end
    end
    !iszero(cur_coeff) && push!(out, cur_exp => cur_coeff)
    return out
end

"""
    FlavorPolynomial

Exact Laurent polynomial ``\\sum_k c_k N^k`` in a symbolic internal dimension ``N``, with
exact `Complex{Rational{Int64}}` coefficients.
"""
struct FlavorPolynomial
    dimension::Symbol
    terms::Vector{Pair{Int,ComplexRationals}}

    function FlavorPolynomial(dimension::Symbol, terms::Vector{Pair{Int,ComplexRationals}})
        return new(dimension, _normalize_flavor_terms(terms))
    end
end

function FlavorPolynomial(coeff::Number, dimension::Symbol=:N)
    c = _to_complex_rational(coeff)
    iszero(c) && return FlavorPolynomial(dimension, Pair{Int,ComplexRationals}[])
    return FlavorPolynomial(dimension, Pair{Int,ComplexRationals}[0 => c])
end

function FlavorPolynomial(dimension::Symbol, exponent::Int, coeff::Number)
    c = _to_complex_rational(coeff)
    iszero(c) && return FlavorPolynomial(dimension, Pair{Int,ComplexRationals}[])
    return FlavorPolynomial(dimension, Pair{Int,ComplexRationals}[exponent => c])
end

"""
    flavor_dimension(dimension::Symbol=:N)

Return the degree-1 `FlavorPolynomial` representing the symbolic internal dimension `N`.
"""
function flavor_dimension(dimension::Symbol=:N)::FlavorPolynomial
    return FlavorPolynomial(
        dimension, Pair{Int,ComplexRationals}[1 => one(ComplexRationals)]
    )
end

@inline function _is_constant_flavor(p::FlavorPolynomial)::Bool
    return isempty(p.terms) || (length(p.terms) == 1 && p.terms[1].first == 0)
end

function _check_compatible_dimension(a::FlavorPolynomial, b::FlavorPolynomial)::Symbol
    if _is_constant_flavor(a)
        return _is_constant_flavor(b) ? a.dimension : b.dimension
    elseif _is_constant_flavor(b)
        return a.dimension
    end
    a.dimension === b.dimension || throw(
        ArgumentError("incompatible flavor dimensions: $(a.dimension) and $(b.dimension)"),
    )
    return a.dimension
end

Base.zero(::Type{FlavorPolynomial}) = FlavorPolynomial(:N, Pair{Int,ComplexRationals}[])
Base.zero(p::FlavorPolynomial) = FlavorPolynomial(p.dimension, Pair{Int,ComplexRationals}[])
Base.one(::Type{FlavorPolynomial}) = FlavorPolynomial(1, :N)
Base.one(p::FlavorPolynomial) = FlavorPolynomial(1, p.dimension)
Base.iszero(p::FlavorPolynomial) = isempty(p.terms)
function Base.isone(p::FlavorPolynomial)
    return length(p.terms) == 1 &&
           p.terms[1].first == 0 &&
           p.terms[1].second == one(ComplexRationals)
end

function Base.isequal(a::FlavorPolynomial, b::FlavorPolynomial)
    if isempty(a.terms) && isempty(b.terms)
        return true
    end
    if _is_constant_flavor(a) && _is_constant_flavor(b)
        return isequal(a.terms, b.terms)
    end
    return a.dimension === b.dimension && isequal(a.terms, b.terms)
end
Base.:(==)(a::FlavorPolynomial, b::FlavorPolynomial) = isequal(a, b)
function Base.hash(p::FlavorPolynomial, h::UInt)
    if isempty(p.terms)
        return hash(FlavorPolynomial, hash(0, h))
    elseif _is_constant_flavor(p)
        return hash(FlavorPolynomial, hash(p.terms, h))
    end
    return hash(FlavorPolynomial, hash(p.dimension, hash(p.terms, h)))
end

function Base.:-(p::FlavorPolynomial)::FlavorPolynomial
    terms = Pair{Int,ComplexRationals}[k => -c for (k, c) in p.terms]
    return FlavorPolynomial(p.dimension, terms)
end

function Base.:+(a::FlavorPolynomial, b::FlavorPolynomial)::FlavorPolynomial
    dim = _check_compatible_dimension(a, b)
    combined = Vector{Pair{Int,ComplexRationals}}(undef, length(a.terms) + length(b.terms))
    copyto!(combined, 1, a.terms, 1, length(a.terms))
    copyto!(combined, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return FlavorPolynomial(dim, combined)
end
Base.:-(a::FlavorPolynomial, b::FlavorPolynomial) = a + (-b)

function Base.:*(a::FlavorPolynomial, b::FlavorPolynomial)::FlavorPolynomial
    (iszero(a) || iszero(b)) &&
        return FlavorPolynomial(a.dimension, Pair{Int,ComplexRationals}[])
    dim = _check_compatible_dimension(a, b)
    raw = Vector{Pair{Int,ComplexRationals}}()
    sizehint!(raw, length(a.terms) * length(b.terms))
    for (ka, ca) in a.terms
        for (kb, cb) in b.terms
            push!(raw, (ka + kb) => (ca * cb))
        end
    end
    return FlavorPolynomial(dim, raw)
end

function _scale_flavor_polynomial(
    p::FlavorPolynomial, c::ComplexRationals
)::FlavorPolynomial
    iszero(c) && return FlavorPolynomial(p.dimension, Pair{Int,ComplexRationals}[])
    terms = Pair{Int,ComplexRationals}[k => (coeff * c) for (k, coeff) in p.terms]
    return FlavorPolynomial(p.dimension, terms)
end

Base.:+(a::FlavorPolynomial, b::Number) = a + FlavorPolynomial(b, a.dimension)
Base.:+(a::Number, b::FlavorPolynomial) = FlavorPolynomial(a, b.dimension) + b
Base.:-(a::FlavorPolynomial, b::Number) = a - FlavorPolynomial(b, a.dimension)
Base.:-(a::Number, b::FlavorPolynomial) = FlavorPolynomial(a, b.dimension) - b
function Base.:*(a::Number, b::FlavorPolynomial)::FlavorPolynomial
    return _scale_flavor_polynomial(b, _to_complex_rational(a))
end
function Base.:*(a::FlavorPolynomial, b::Number)::FlavorPolynomial
    return _scale_flavor_polynomial(a, _to_complex_rational(b))
end
function Base.:/(a::FlavorPolynomial, b::Number)::FlavorPolynomial
    c = _to_complex_rational(b)
    iszero(c) && throw(DivideError())
    return _scale_flavor_polynomial(a, inv(c))
end

function Base.inv(p::FlavorPolynomial)::FlavorPolynomial
    length(p.terms) == 1 ||
        throw(ArgumentError("inv is only supported for single-term FlavorPolynomials"))
    k, c = p.terms[1]
    return FlavorPolynomial(p.dimension, Pair{Int,ComplexRationals}[-k => inv(c)])
end

function Base.:^(p::FlavorPolynomial, exponent::Integer)::FlavorPolynomial
    e = Int(exponent)
    e == 0 && return one(p)
    if e < 0
        length(p.terms) == 1 || throw(
            ArgumentError(
                "negative powers are only supported for single-term FlavorPolynomials"
            ),
        )
        k, c = p.terms[1]
        return FlavorPolynomial(
            p.dimension, Pair{Int,ComplexRationals}[(k * e) => inv(c) ^ (-e)]
        )
    end
    result = one(p)
    base = p
    n = e
    while n > 0
        isodd(n) && (result = result * base)
        n >>= 1
        n > 0 && (base = base * base)
    end
    return result
end

"""
    flavor_coefficient(p::FlavorPolynomial, power::Integer)

Return the exact coefficient of `N^power` in `p`.
"""
function flavor_coefficient(p::FlavorPolynomial, power::Integer)::ComplexRationals
    k = Int(power)
    for (e, c) in p.terms
        e == k && return c
    end
    return zero(ComplexRationals)
end

"""
    large_n_order(p::FlavorPolynomial)

Return the leading (maximum) exponent of `N` in `p`, or `typemin(Int)` if `p` is zero.
"""
function large_n_order(p::FlavorPolynomial)::Int
    isempty(p.terms) && return typemin(Int)
    return last(p.terms).first
end

"""
    leading_large_n(p::FlavorPolynomial)

Return the leading large-`N` monomial of `p`.
"""
function leading_large_n(p::FlavorPolynomial)::FlavorPolynomial
    isempty(p.terms) && return p
    k, c = last(p.terms)
    return FlavorPolynomial(p.dimension, Pair{Int,ComplexRationals}[k => c])
end

function _truncate_large_n(p::FlavorPolynomial, min_power::Int)::FlavorPolynomial
    kept = Pair{Int,ComplexRationals}[(k => c) for (k, c) in p.terms if k >= min_power]
    return FlavorPolynomial(p.dimension, kept)
end

"""
    evaluate_flavor(p::FlavorPolynomial, value)

Evaluate `p` at a numeric value or a `SymbolicUtils` symbol `N`.
"""
function evaluate_flavor(p::FlavorPolynomial, value::Integer)::ComplexRationals
    return evaluate_flavor(p, Rational{Int64}(value))
end

function evaluate_flavor(p::FlavorPolynomial, value::Rational{Int64})::ComplexRationals
    acc = zero(ComplexRationals)
    for (k, c) in p.terms
        if k >= 0
            acc += c * (value^k)
        else
            iszero(value) && throw(DivideError())
            acc += c * (inv(value)^(-k))
        end
    end
    return acc
end

function evaluate_flavor(p::FlavorPolynomial, value::Number)
    T = promote_type(ComplexF64, typeof(value))
    v = convert(T, value)
    acc = zero(T)
    for (k, c) in p.terms
        if k >= 0
            acc += convert(T, c) * (v^k)
        else
            acc += convert(T, c) * (inv(v)^(-k))
        end
    end
    return acc
end

function evaluate_flavor(p::FlavorPolynomial, sym::CSym)::CSym
    acc = 0 * sym
    for (k, c) in p.terms
        iszero(imag(c)) || throw(
            ArgumentError(
                "symbolic evaluation on a real symbol requires real flavor coefficients"
            ),
        )
        rc = real(c)
        term = if k == 0
            (0 * sym) + rc
        elseif k == 1
            rc * sym
        else
            rc * (sym^k)
        end
        acc = acc + term
    end
    return acc
end

function _format_complex_rational(c::ComplexRationals)::String
    re, im_part = real(c), imag(c)
    if iszero(im_part)
        return isone(denominator(re)) ? string(numerator(re)) : string(re)
    elseif iszero(re)
        mag = isone(denominator(im_part)) ? string(numerator(im_part)) : string(im_part)
        return string(mag, "im")
    else
        return string("(", c, ")")
    end
end

function Base.show(io::IO, p::FlavorPolynomial)
    if isempty(p.terms)
        write(io, "0")
        return nothing
    end
    for (idx, (k, c)) in enumerate(Iterators.reverse(p.terms))
        idx > 1 && write(io, " + ")
        if k == 0
            write(io, _format_complex_rational(c))
        else
            if c == -one(ComplexRationals)
                write(io, "-")
            elseif c != one(ComplexRationals)
                write(io, _format_complex_rational(c), "*")
            end
            write(io, string(p.dimension))
            k == 1 || write(io, "^", string(k))
        end
    end
    return nothing
end

#########################
#  Tensor Primitives
#########################

"""
    KroneckerDelta(a::InternalIndex, b::InternalIndex)
    KroneckerDelta(a::Symbol, b::Symbol, space::Symbol=:flavor)

Symmetric Kronecker delta ``\\delta_{ab}`` on a single internal index space.
"""
struct KroneckerDelta
    first::InternalIndex
    second::InternalIndex

    function KroneckerDelta(a::InternalIndex, b::InternalIndex)
        a.space === b.space || throw(
            ArgumentError(
                "KroneckerDelta indices must share a space, got $(a.space) and $(b.space)",
            ),
        )
        return isless(b, a) ? new(b, a) : new(a, b)
    end
end

function KroneckerDelta(a::Symbol, b::Symbol, space::Symbol=:flavor)
    return KroneckerDelta(InternalIndex(a, space), InternalIndex(b, space))
end

function Base.isequal(a::KroneckerDelta, b::KroneckerDelta)
    return isequal(a.first, b.first) && isequal(a.second, b.second)
end
Base.:(==)(a::KroneckerDelta, b::KroneckerDelta) = isequal(a, b)
function Base.hash(d::KroneckerDelta, h::UInt)
    return hash(KroneckerDelta, hash(d.second, hash(d.first, h)))
end
function Base.isless(a::KroneckerDelta, b::KroneckerDelta)
    isequal(a.first, b.first) || return isless(a.first, b.first)
    return isless(a.second, b.second)
end

function Base.show(io::IO, d::KroneckerDelta)
    write(io, "δ(", string(d.first.name), ",", string(d.second.name), ")")
    return nothing
end

"""
    LeviCivita(a::InternalIndex, b::InternalIndex, c::InternalIndex)
    LeviCivita(a::Symbol, b::Symbol, c::Symbol, space::Symbol=:pauli)

Three-index totally antisymmetric tensor ``\\varepsilon^{abc}``.
"""
struct LeviCivita
    first::InternalIndex
    second::InternalIndex
    third::InternalIndex

    function LeviCivita(a::InternalIndex, b::InternalIndex, c::InternalIndex)
        (a.space === b.space && b.space === c.space) ||
            throw(ArgumentError("LeviCivita indices must share a single index space"))
        return new(a, b, c)
    end
end

function LeviCivita(a::Symbol, b::Symbol, c::Symbol, space::Symbol=:pauli)
    return LeviCivita(
        InternalIndex(a, space), InternalIndex(b, space), InternalIndex(c, space)
    )
end

function _canonical_levi_civita(
    a::InternalIndex, b::InternalIndex, c::InternalIndex
)::Tuple{Int8,LeviCivita}
    if isequal(a, b) || isequal(b, c) || isequal(a, c)
        return (Int8(0), LeviCivita(a, b, c))
    end
    sign = Int8(1)
    x, y, z = a, b, c
    if isless(y, x)
        x, y = y, x
        sign = -sign
    end
    if isless(z, y)
        y, z = z, y
        sign = -sign
    end
    if isless(y, x)
        x, y = y, x
        sign = -sign
    end
    return (sign, LeviCivita(x, y, z))
end

function Base.isequal(a::LeviCivita, b::LeviCivita)
    return isequal(a.first, b.first) &&
           isequal(a.second, b.second) &&
           isequal(a.third, b.third)
end
Base.:(==)(a::LeviCivita, b::LeviCivita) = isequal(a, b)
function Base.hash(e::LeviCivita, h::UInt)
    return hash(LeviCivita, hash(e.third, hash(e.second, hash(e.first, h))))
end
function Base.isless(a::LeviCivita, b::LeviCivita)
    isequal(a.first, b.first) || return isless(a.first, b.first)
    isequal(a.second, b.second) || return isless(a.second, b.second)
    return isless(a.third, b.third)
end

function Base.show(io::IO, e::LeviCivita)
    write(
        io,
        "ε(",
        string(e.first.name),
        ",",
        string(e.second.name),
        ",",
        string(e.third.name),
        ")",
    )
    return nothing
end

"""
    PauliMatrix(axis::InternalIndex, row::InternalIndex, col::InternalIndex)
    PauliMatrix(axis::Symbol, row::Symbol, col::Symbol)

Spin-1/2 Pauli matrix element ``\\sigma^{\\text{axis}}_{\\text{row},\\text{col}}``.
"""
struct PauliMatrix
    axis::InternalIndex
    row::InternalIndex
    col::InternalIndex

    function PauliMatrix(axis::InternalIndex, row::InternalIndex, col::InternalIndex)
        axis.space === :pauli ||
            throw(ArgumentError("PauliMatrix axis must belong to :pauli space"))
        (row.space === :spin && col.space === :spin) ||
            throw(ArgumentError("PauliMatrix matrix indices must belong to :spin space"))
        return new(axis, row, col)
    end
end

function PauliMatrix(axis::Symbol, row::Symbol, col::Symbol)
    return PauliMatrix(
        InternalIndex(axis, :pauli), InternalIndex(row, :spin), InternalIndex(col, :spin)
    )
end

function Base.isequal(a::PauliMatrix, b::PauliMatrix)
    return isequal(a.axis, b.axis) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::PauliMatrix, b::PauliMatrix) = isequal(a, b)
function Base.hash(p::PauliMatrix, h::UInt)
    return hash(PauliMatrix, hash(p.col, hash(p.row, hash(p.axis, h))))
end
function Base.isless(a::PauliMatrix, b::PauliMatrix)
    isequal(a.axis, b.axis) || return isless(a.axis, b.axis)
    isequal(a.row, b.row) || return isless(a.row, b.row)
    return isless(a.col, b.col)
end

function Base.show(io::IO, p::PauliMatrix)
    write(io, "σ^", string(p.axis.name), "_", string(p.row.name), string(p.col.name))
    return nothing
end

#########################
#  IndexMonomial & Tensor
#########################

struct IndexMonomial
    deltas::Vector{KroneckerDelta}
    epsilons::Vector{LeviCivita}
    paulis::Vector{PauliMatrix}

    function IndexMonomial(
        deltas::Vector{KroneckerDelta},
        epsilons::Vector{LeviCivita},
        paulis::Vector{PauliMatrix},
    )
        return new(sort(deltas), sort(epsilons), sort(paulis))
    end
end

function IndexMonomial()
    return IndexMonomial(KroneckerDelta[], LeviCivita[], PauliMatrix[])
end

function _is_scalar_monomial(m::IndexMonomial)::Bool
    return isempty(m.deltas) && isempty(m.epsilons) && isempty(m.paulis)
end

function _vec_isless(a::Vector{T}, b::Vector{T})::Bool where {T}
    na, nb = length(a), length(b)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a[i], b[i]) || return isless(a[i], b[i])
    end
    return na < nb
end

function Base.isequal(a::IndexMonomial, b::IndexMonomial)
    return isequal(a.deltas, b.deltas) &&
           isequal(a.epsilons, b.epsilons) &&
           isequal(a.paulis, b.paulis)
end
Base.:(==)(a::IndexMonomial, b::IndexMonomial) = isequal(a, b)
function Base.hash(m::IndexMonomial, h::UInt)
    return hash(IndexMonomial, hash(m.paulis, hash(m.epsilons, hash(m.deltas, h))))
end
function Base.isless(a::IndexMonomial, b::IndexMonomial)::Bool
    isequal(a.deltas, b.deltas) || return _vec_isless(a.deltas, b.deltas)
    isequal(a.epsilons, b.epsilons) || return _vec_isless(a.epsilons, b.epsilons)
    return _vec_isless(a.paulis, b.paulis)
end

"""
    IndexTensor

Linear combination of internal index monomials (products of `KroneckerDelta`, `LeviCivita`,
and `PauliMatrix` factors) with exact `FlavorPolynomial` coefficients.
"""
struct IndexTensor
    terms::Dict{IndexMonomial,FlavorPolynomial}

    function IndexTensor(terms::Dict{IndexMonomial,FlavorPolynomial})
        cleaned = Dict{IndexMonomial,FlavorPolynomial}()
        for (m, c) in terms
            iszero(c) && continue
            cleaned[m] = c
        end
        return new(cleaned)
    end
end

IndexTensor() = IndexTensor(Dict{IndexMonomial,FlavorPolynomial}())

function IndexTensor(p::FlavorPolynomial)
    iszero(p) && return IndexTensor()
    return IndexTensor(Dict{IndexMonomial,FlavorPolynomial}(IndexMonomial() => p))
end

IndexTensor(c::Number, dimension::Symbol=:N) = IndexTensor(FlavorPolynomial(c, dimension))

function IndexTensor(d::KroneckerDelta, dimension::Symbol=:N)
    m = IndexMonomial(KroneckerDelta[d], LeviCivita[], PauliMatrix[])
    return IndexTensor(
        Dict{IndexMonomial,FlavorPolynomial}(m => FlavorPolynomial(1, dimension))
    )
end

function IndexTensor(e::LeviCivita, dimension::Symbol=:N)
    sign, canon = _canonical_levi_civita(e.first, e.second, e.third)
    iszero(sign) && return IndexTensor()
    m = IndexMonomial(KroneckerDelta[], LeviCivita[canon], PauliMatrix[])
    return IndexTensor(
        Dict{IndexMonomial,FlavorPolynomial}(m => FlavorPolynomial(Int(sign), dimension))
    )
end

function IndexTensor(p::PauliMatrix, dimension::Symbol=:N)
    m = IndexMonomial(KroneckerDelta[], LeviCivita[], PauliMatrix[p])
    return IndexTensor(
        Dict{IndexMonomial,FlavorPolynomial}(m => FlavorPolynomial(1, dimension))
    )
end

Base.zero(::Type{IndexTensor}) = IndexTensor()
Base.zero(::IndexTensor) = IndexTensor()
Base.one(::Type{IndexTensor}) = IndexTensor(1)
Base.one(::IndexTensor) = IndexTensor(1)
Base.iszero(t::IndexTensor) = isempty(t.terms)

function Base.isequal(a::IndexTensor, b::IndexTensor)
    return isequal(a.terms, b.terms)
end
Base.:(==)(a::IndexTensor, b::IndexTensor) = isequal(a, b)
Base.hash(t::IndexTensor, h::UInt) = hash(IndexTensor, hash(t.terms, h))

function _add_tensor_term!(
    dict::Dict{IndexMonomial,FlavorPolynomial}, m::IndexMonomial, c::FlavorPolynomial
)::Nothing
    iszero(c) && return nothing
    if haskey(dict, m)
        combined = dict[m] + c
        if iszero(combined)
            delete!(dict, m)
        else
            dict[m] = combined
        end
    else
        dict[m] = c
    end
    return nothing
end

function Base.:-(t::IndexTensor)::IndexTensor
    out = Dict{IndexMonomial,FlavorPolynomial}()
    for (m, c) in t.terms
        out[m] = -c
    end
    return IndexTensor(out)
end

function Base.:+(a::IndexTensor, b::IndexTensor)::IndexTensor
    out = copy(a.terms)
    for (m, c) in b.terms
        _add_tensor_term!(out, m, c)
    end
    return IndexTensor(out)
end
Base.:-(a::IndexTensor, b::IndexTensor) = a + (-b)

function Base.:*(a::IndexTensor, b::IndexTensor)::IndexTensor
    (iszero(a) || iszero(b)) && return IndexTensor()
    out = Dict{IndexMonomial,FlavorPolynomial}()
    for (ma, ca) in a.terms
        for (mb, cb) in b.terms
            m = IndexMonomial(
                vcat(ma.deltas, mb.deltas),
                vcat(ma.epsilons, mb.epsilons),
                vcat(ma.paulis, mb.paulis),
            )
            _add_tensor_term!(out, m, ca * cb)
        end
    end
    return IndexTensor(out)
end

function Base.:*(c::Number, t::IndexTensor)::IndexTensor
    r = _to_complex_rational(c)
    iszero(r) && return IndexTensor()
    out = Dict{IndexMonomial,FlavorPolynomial}()
    for (m, poly) in t.terms
        _add_tensor_term!(out, m, r * poly)
    end
    return IndexTensor(out)
end
Base.:*(t::IndexTensor, c::Number) = c * t
Base.:*(p::FlavorPolynomial, t::IndexTensor) = IndexTensor(p) * t
Base.:*(t::IndexTensor, p::FlavorPolynomial) = t * IndexTensor(p)
function Base.:/(t::IndexTensor, c::Number)::IndexTensor
    r = _to_complex_rational(c)
    iszero(r) && throw(DivideError())
    return inv(r) * t
end

Base.:*(a::KroneckerDelta, b::KroneckerDelta) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::KroneckerDelta, b::PauliMatrix) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::PauliMatrix, b::KroneckerDelta) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::PauliMatrix, b::PauliMatrix) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::LeviCivita, b::LeviCivita) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::LeviCivita, b::KroneckerDelta) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::KroneckerDelta, b::LeviCivita) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::LeviCivita, b::PauliMatrix) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::PauliMatrix, b::LeviCivita) = IndexTensor(a) * IndexTensor(b)
Base.:*(a::KroneckerDelta, b::IndexTensor) = IndexTensor(a) * b
Base.:*(a::IndexTensor, b::KroneckerDelta) = a * IndexTensor(b)
Base.:*(a::PauliMatrix, b::IndexTensor) = IndexTensor(a) * b
Base.:*(a::IndexTensor, b::PauliMatrix) = a * IndexTensor(b)
Base.:*(a::LeviCivita, b::IndexTensor) = IndexTensor(a) * b
Base.:*(a::IndexTensor, b::LeviCivita) = a * IndexTensor(b)
Base.:*(c::Number, d::KroneckerDelta) = c * IndexTensor(d)
Base.:*(d::KroneckerDelta, c::Number) = IndexTensor(d) * c
Base.:*(c::Number, e::LeviCivita) = c * IndexTensor(e)
Base.:*(e::LeviCivita, c::Number) = IndexTensor(e) * c
Base.:*(c::Number, p::PauliMatrix) = c * IndexTensor(p)
Base.:*(p::PauliMatrix, c::Number) = IndexTensor(p) * c

function Base.show(io::IO, t::IndexTensor)
    if iszero(t)
        write(io, "0")
        return nothing
    end
    monomials = sort!(collect(keys(t.terms)))
    for (idx, m) in enumerate(monomials)
        idx > 1 && write(io, " + ")
        c = t.terms[m]
        if _is_scalar_monomial(m)
            show(io, c)
        else
            if !isone(c)
                write(io, "(")
                show(io, c)
                write(io, ")*")
            end
            parts = String[]
            for d in m.deltas
                push!(parts, sprint(show, d))
            end
            for e in m.epsilons
                push!(parts, sprint(show, e))
            end
            for p in m.paulis
                push!(parts, sprint(show, p))
            end
            write(io, join(parts, "*"))
        end
    end
    return nothing
end

function evaluate_flavor(t::IndexTensor, value::Number)::IndexTensor
    out = Dict{IndexMonomial,FlavorPolynomial}()
    for (m, c) in t.terms
        val = evaluate_flavor(c, value)
        _add_tensor_term!(out, m, FlavorPolynomial(val, c.dimension))
    end
    return IndexTensor(out)
end

function large_n_order(t::IndexTensor)::Int
    isempty(t.terms) && return typemin(Int)
    best = typemin(Int)
    for c in values(t.terms)
        o = large_n_order(c)
        o > best && (best = o)
    end
    return best
end

function _truncate_large_n(t::IndexTensor, min_power::Int)::IndexTensor
    out = Dict{IndexMonomial,FlavorPolynomial}()
    for (m, c) in t.terms
        _add_tensor_term!(out, m, _truncate_large_n(c, min_power))
    end
    return IndexTensor(out)
end

#########################
#  Contraction Engine
#########################

@inline function _space_dimension(
    space::Symbol, dimension::Symbol, dimension_value::Int
)::FlavorPolynomial
    if space === :spin
        return FlavorPolynomial(2, dimension)
    elseif space === :pauli
        return FlavorPolynomial(3, dimension)
    elseif dimension_value > 0
        return FlavorPolynomial(dimension_value, dimension)
    else
        return flavor_dimension(dimension)
    end
end

@inline function _subst_index(
    idx::InternalIndex, src::InternalIndex, dst::InternalIndex
)::InternalIndex
    return isequal(idx, src) ? dst : idx
end

function _substitute_monomial(
    deltas::Vector{KroneckerDelta},
    epsilons::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    src::InternalIndex,
    dst::InternalIndex,
    skip_delta::Int=0,
)::Tuple{Int8,IndexMonomial}
    new_deltas = KroneckerDelta[]
    sizehint!(new_deltas, max(0, length(deltas) - (skip_delta > 0 ? 1 : 0)))
    @inbounds for j in eachindex(deltas)
        j == skip_delta && continue
        d = deltas[j]
        push!(
            new_deltas,
            KroneckerDelta(
                _subst_index(d.first, src, dst), _subst_index(d.second, src, dst)
            ),
        )
    end
    sign = Int8(1)
    new_epsilons = LeviCivita[]
    sizehint!(new_epsilons, length(epsilons))
    for e in epsilons
        s, canon = _canonical_levi_civita(
            _subst_index(e.first, src, dst),
            _subst_index(e.second, src, dst),
            _subst_index(e.third, src, dst),
        )
        iszero(s) && return (Int8(0), IndexMonomial())
        sign *= s
        push!(new_epsilons, canon)
    end
    new_paulis = PauliMatrix[
        PauliMatrix(
            _subst_index(p.axis, src, dst),
            _subst_index(p.row, src, dst),
            _subst_index(p.col, src, dst),
        ) for p in paulis
    ]
    return (sign, IndexMonomial(new_deltas, new_epsilons, new_paulis))
end

function _monomial_repeated_indices(m::IndexMonomial)::Set{InternalIndex}
    counts = Dict{InternalIndex,Int}()
    for d in m.deltas
        counts[d.first] = get(counts, d.first, 0) + 1
        counts[d.second] = get(counts, d.second, 0) + 1
    end
    for e in m.epsilons
        counts[e.first] = get(counts, e.first, 0) + 1
        counts[e.second] = get(counts, e.second, 0) + 1
        counts[e.third] = get(counts, e.third, 0) + 1
    end
    for p in m.paulis
        counts[p.axis] = get(counts, p.axis, 0) + 1
        counts[p.row] = get(counts, p.row, 0) + 1
        counts[p.col] = get(counts, p.col, 0) + 1
    end
    repeated = Set{InternalIndex}()
    for (idx, cnt) in counts
        cnt >= 2 && push!(repeated, idx)
    end
    return repeated
end

function _cyclic_levi_to_third(
    e::LeviCivita, target::InternalIndex
)::Tuple{InternalIndex,InternalIndex}
    if isequal(e.third, target)
        return (e.first, e.second)
    elseif isequal(e.first, target)
        return (e.second, e.third)
    else
        return (e.third, e.first)
    end
end

function _levi_contains(e::LeviCivita, target::InternalIndex)::Bool
    return isequal(e.first, target) || isequal(e.second, target) || isequal(e.third, target)
end

function _canonicalize_monomial_epsilons(
    epsilons::Vector{LeviCivita}
)::Tuple{Int8,Vector{LeviCivita}}
    isempty(epsilons) && return (Int8(1), epsilons)
    eps_sign = Int8(1)
    canon_eps = LeviCivita[]
    sizehint!(canon_eps, length(epsilons))
    for e in epsilons
        s, ce = _canonical_levi_civita(e.first, e.second, e.third)
        iszero(s) && return (Int8(0), canon_eps)
        eps_sign *= s
        push!(canon_eps, ce)
    end
    return (eps_sign, canon_eps)
end

function _index_occurs_in_monomial(
    target::InternalIndex,
    deltas::Vector{KroneckerDelta},
    skip_delta::Int,
    epsilons::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
)::Bool
    @inbounds for j in eachindex(deltas)
        j == skip_delta && continue
        d = deltas[j]
        (isequal(d.first, target) || isequal(d.second, target)) && return true
    end
    @inbounds for e in epsilons
        (
            isequal(e.first, target) ||
            isequal(e.second, target) ||
            isequal(e.third, target)
        ) && return true
    end
    @inbounds for p in paulis
        (isequal(p.axis, target) || isequal(p.row, target) || isequal(p.col, target)) &&
            return true
    end
    return false
end

function _try_contract_delta!(
    worklist::Vector{Tuple{IndexMonomial,FlavorPolynomial}},
    deltas::Vector{KroneckerDelta},
    canon_eps::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
    dimension::Symbol,
    dimension_value::Int,
)::Bool
    for i in eachindex(deltas)
        d = deltas[i]
        if isequal(d.first, d.second)
            if !(d.first in contracted_set) ||
                _index_occurs_in_monomial(d.first, deltas, i, canon_eps, paulis)
                rem_deltas = KroneckerDelta[deltas[j] for j in eachindex(deltas) if j != i]
                push!(worklist, (IndexMonomial(rem_deltas, canon_eps, paulis), c))
                return true
            end
            rem_deltas = KroneckerDelta[deltas[j] for j in eachindex(deltas) if j != i]
            dim_factor = _space_dimension(d.first.space, dimension, dimension_value)
            push!(worklist, (IndexMonomial(rem_deltas, canon_eps, paulis), c * dim_factor))
            return true
        end
        in_first = d.first in contracted_set
        in_second = d.second in contracted_set
        (in_first || in_second) || continue
        src, dst = in_second ? (d.second, d.first) : (d.first, d.second)
        s, sub_m = _substitute_monomial(deltas, canon_eps, paulis, src, dst, i)
        if !iszero(s)
            push!(worklist, (sub_m, s == 1 ? c : -c))
        end
        return true
    end
    return false
end

function _try_contract_pauli_fierz!(
    worklist::Vector{Tuple{IndexMonomial,FlavorPolynomial}},
    deltas::Vector{KroneckerDelta},
    canon_eps::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
)::Bool
    for i in 1:(length(paulis) - 1)
        pi = paulis[i]
        pi.axis in contracted_set || continue
        for j in (i + 1):length(paulis)
            pj = paulis[j]
            isequal(pi.axis, pj.axis) || continue
            rem_paulis = PauliMatrix[
                paulis[k] for k in eachindex(paulis) if k != i && k != j
            ]
            d1 = vcat(
                deltas,
                KroneckerDelta[
                    KroneckerDelta(pi.row, pj.col), KroneckerDelta(pi.col, pj.row)
                ],
            )
            d2 = vcat(
                deltas,
                KroneckerDelta[
                    KroneckerDelta(pi.row, pi.col), KroneckerDelta(pj.row, pj.col)
                ],
            )
            push!(worklist, (IndexMonomial(d1, canon_eps, rem_paulis), 2 * c))
            push!(worklist, (IndexMonomial(d2, canon_eps, rem_paulis), -c))
            return true
        end
    end
    return false
end

function _try_contract_pauli_3cycle!(
    worklist::Vector{Tuple{IndexMonomial,FlavorPolynomial}},
    deltas::Vector{KroneckerDelta},
    canon_eps::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    i::Int,
    j::Int,
    c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
)::Bool
    pi, pj = paulis[i], paulis[j]
    (pj.col in contracted_set && pi.row in contracted_set) || return false
    for k in eachindex(paulis)
        (k == i || k == j) && continue
        pk = paulis[k]
        (isequal(pj.col, pk.row) && isequal(pk.col, pi.row)) || continue
        rem_paulis = PauliMatrix[
            paulis[r] for r in eachindex(paulis) if r != i && r != j && r != k
        ]
        s, ce = _canonical_levi_civita(pi.axis, pj.axis, pk.axis)
        if !iszero(s)
            new_eps = vcat(canon_eps, LeviCivita[ce])
            factor = ComplexRationals(0, Int64(2 * s))
            push!(worklist, (IndexMonomial(deltas, new_eps, rem_paulis), factor * c))
        end
        return true
    end
    return false
end

function _try_contract_pauli_spin!(
    worklist::Vector{Tuple{IndexMonomial,FlavorPolynomial}},
    deltas::Vector{KroneckerDelta},
    canon_eps::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
    fresh_id::Base.RefValue{Int},
)::Bool
    # 4a. Single-matrix trace Tr(sigma^a) = 0.
    for p in paulis
        if isequal(p.row, p.col) && (p.row in contracted_set)
            return true
        end
    end
    # 4b. Connected pair sigma^a_{ab} sigma^b_{bc}.
    for i in eachindex(paulis)
        pi = paulis[i]
        pi.col in contracted_set || continue
        for j in eachindex(paulis)
            i == j && continue
            pj = paulis[j]
            isequal(pi.col, pj.row) || continue
            # Closed 2-cycle: Tr(sigma^a sigma^b) = 2 delta^{ab}.
            if isequal(pj.col, pi.row) && (pi.row in contracted_set)
                rem_paulis = PauliMatrix[
                    paulis[k] for k in eachindex(paulis) if k != i && k != j
                ]
                new_deltas = vcat(deltas, KroneckerDelta[KroneckerDelta(pi.axis, pj.axis)])
                push!(worklist, (IndexMonomial(new_deltas, canon_eps, rem_paulis), 2 * c))
                return true
            end
            # Closed 3-cycle: Tr(sigma^a sigma^b sigma^c) = 2i eps^{abc}.
            _try_contract_pauli_3cycle!(
                worklist, deltas, canon_eps, paulis, i, j, c, contracted_set
            ) && return true

            # General product: sigma^a_{ab} sigma^b_{bg} = delta^{ab} delta_{ag} + i eps^{abk} sigma^k_{ag}.
            rem_paulis = PauliMatrix[
                paulis[k] for k in eachindex(paulis) if k != i && k != j
            ]
            d_branch = vcat(
                deltas,
                KroneckerDelta[
                    KroneckerDelta(pi.axis, pj.axis), KroneckerDelta(pi.row, pj.col)
                ],
            )
            push!(worklist, (IndexMonomial(d_branch, canon_eps, rem_paulis), c))

            fresh_id[] += 1
            fresh_axis = InternalIndex(Symbol(:_pauli_dummy_, fresh_id[]), :pauli)
            push!(contracted_set, fresh_axis)
            s, ce = _canonical_levi_civita(pi.axis, pj.axis, fresh_axis)
            if !iszero(s)
                new_eps = vcat(canon_eps, LeviCivita[ce])
                new_paulis = vcat(
                    rem_paulis, PauliMatrix[PauliMatrix(fresh_axis, pi.row, pj.col)]
                )
                factor = ComplexRationals(0, Int64(s))
                push!(worklist, (IndexMonomial(deltas, new_eps, new_paulis), factor * c))
            end
            return true
        end
    end
    return false
end

function _find_shared_levi_index(
    ei::LeviCivita, ej::LeviCivita, contracted_set::Set{InternalIndex}
)::Tuple{Bool,InternalIndex}
    for candidate in (ei.first, ei.second, ei.third)
        if (candidate in contracted_set) && _levi_contains(ej, candidate)
            return (true, candidate)
        end
    end
    return (false, InternalIndex(:_, :_))
end

function _try_contract_levi_civita!(
    worklist::Vector{Tuple{IndexMonomial,FlavorPolynomial}},
    deltas::Vector{KroneckerDelta},
    canon_eps::Vector{LeviCivita},
    paulis::Vector{PauliMatrix},
    c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
)::Bool
    for i in 1:(length(canon_eps) - 1)
        ei = canon_eps[i]
        ei.first.space === :pauli || continue
        for j in (i + 1):length(canon_eps)
            ej = canon_eps[j]
            ej.first.space === :pauli || continue
            found_shared, shared = _find_shared_levi_index(ei, ej, contracted_set)
            found_shared || continue
            a1, a2 = _cyclic_levi_to_third(ei, shared)
            b1, b2 = _cyclic_levi_to_third(ej, shared)
            rem_eps = LeviCivita[
                canon_eps[k] for k in eachindex(canon_eps) if k != i && k != j
            ]
            d1 = vcat(
                deltas, KroneckerDelta[KroneckerDelta(a1, b1), KroneckerDelta(a2, b2)]
            )
            d2 = vcat(
                deltas, KroneckerDelta[KroneckerDelta(a1, b2), KroneckerDelta(a2, b1)]
            )
            push!(worklist, (IndexMonomial(d1, rem_eps, paulis), c))
            push!(worklist, (IndexMonomial(d2, rem_eps, paulis), -c))
            return true
        end
    end
    return false
end

function _contract_monomial!(
    acc::Dict{IndexMonomial,FlavorPolynomial},
    init_m::IndexMonomial,
    init_c::FlavorPolynomial,
    contracted_set::Set{InternalIndex},
    dimension::Symbol,
    dimension_value::Int,
)::Nothing
    worklist = Tuple{IndexMonomial,FlavorPolynomial}[(init_m, init_c)]
    fresh_id = Ref(0)

    while !isempty(worklist)
        m, c = pop!(worklist)
        iszero(c) && continue

        eps_sign, canon_eps = _canonicalize_monomial_epsilons(m.epsilons)
        iszero(eps_sign) && continue
        eps_sign != 1 && (c = -c)
        deltas, paulis = m.deltas, m.paulis

        _try_contract_delta!(
            worklist,
            deltas,
            canon_eps,
            paulis,
            c,
            contracted_set,
            dimension,
            dimension_value,
        ) && continue
        _try_contract_pauli_fierz!(
            worklist, deltas, canon_eps, paulis, c, contracted_set
        ) && continue
        _try_contract_pauli_spin!(
            worklist, deltas, canon_eps, paulis, c, contracted_set, fresh_id
        ) && continue
        _try_contract_levi_civita!(
            worklist, deltas, canon_eps, paulis, c, contracted_set
        ) && continue

        final_m = isempty(m.epsilons) ? m : IndexMonomial(deltas, canon_eps, paulis)
        _add_tensor_term!(acc, final_m, c)
    end
    return nothing
end

"""
    contract_indices(tensor::IndexTensor, contracted; dimension=:N, dimension_value=0)
    contract_indices(tensor::IndexTensor; dimension=:N, dimension_value=0)

Contract internal indices in `tensor` using Kronecker delta identities
``\\delta_{ab}\\delta_{bc} = \\delta_{ac}``, closed-loop traces ``\\delta_{aa} = N``, Pauli
traces, Fierz completeness, and Levi-Civita contractions.

When `contracted` is omitted, repeated indices within each monomial are contracted
automatically (Einstein summation convention).
"""
function contract_indices(
    tensor::IndexTensor,
    contracted::AbstractVector{InternalIndex};
    dimension::Symbol=:N,
    dimension_value::Int=0,
)::IndexTensor
    acc = Dict{IndexMonomial,FlavorPolynomial}()
    base_set = Set{InternalIndex}(contracted)
    for (m, c) in tensor.terms
        _contract_monomial!(acc, m, c, copy(base_set), dimension, dimension_value)
    end
    return IndexTensor(acc)
end

function contract_indices(
    tensor::IndexTensor; dimension::Symbol=:N, dimension_value::Int=0
)::IndexTensor
    acc = Dict{IndexMonomial,FlavorPolynomial}()
    for (m, c) in tensor.terms
        repeated = _monomial_repeated_indices(m)
        _contract_monomial!(acc, m, c, repeated, dimension, dimension_value)
    end
    return IndexTensor(acc)
end

function contract_indices(
    d::KroneckerDelta; dimension::Symbol=:N, dimension_value::Int=0
)::IndexTensor
    return contract_indices(IndexTensor(d, dimension); dimension, dimension_value)
end

#########################
#   FlavorTrace & Pauli
#########################

"""
    FlavorTrace(tensor::IndexTensor, contracted::Vector{InternalIndex})

Symbolic trace over a specified list of internal indices of `tensor`. Call
[`contract_indices`](@ref) to evaluate the trace.
"""
struct FlavorTrace
    tensor::IndexTensor
    contracted::Vector{InternalIndex}
end

function FlavorTrace(tensor::IndexTensor)
    indices = Set{InternalIndex}()
    for m in keys(tensor.terms)
        union!(indices, _monomial_repeated_indices(m))
    end
    return FlavorTrace(tensor, sort!(collect(indices)))
end

function Base.isequal(a::FlavorTrace, b::FlavorTrace)
    return isequal(a.tensor, b.tensor) && isequal(a.contracted, b.contracted)
end
Base.:(==)(a::FlavorTrace, b::FlavorTrace) = isequal(a, b)
function Base.hash(t::FlavorTrace, h::UInt)
    return hash(FlavorTrace, hash(t.contracted, hash(t.tensor, h)))
end

function contract_indices(
    tr::FlavorTrace; dimension::Symbol=:N, dimension_value::Int=0
)::IndexTensor
    return contract_indices(tr.tensor, tr.contracted; dimension, dimension_value)
end

"""
    pauli_trace(axes...)

Compute the exact spin-1/2 Pauli matrix trace ``\\mathrm{Tr}(\\sigma^{a_1} \\cdots \\sigma^{a_n})``
as an [`IndexTensor`](@ref). With zero arguments, returns ``\\mathrm{Tr}(I) = 2``.
"""
function pauli_trace()::IndexTensor
    return IndexTensor(2)
end

function pauli_trace(axes::Vararg{InternalIndex,N})::IndexTensor where {N}
    spin_idxs = InternalIndex[InternalIndex(Symbol(:_s, k), :spin) for k in 1:N]
    paulis = PauliMatrix[
        PauliMatrix(axes[k], spin_idxs[k], spin_idxs[k == N ? 1 : k + 1]) for k in 1:N
    ]
    m = IndexMonomial(KroneckerDelta[], LeviCivita[], paulis)
    t = IndexTensor(Dict{IndexMonomial,FlavorPolynomial}(m => FlavorPolynomial(1)))
    return contract_indices(t, spin_idxs)
end

function pauli_trace(axes::Vararg{Symbol,N})::IndexTensor where {N}
    idxs = ntuple(k -> InternalIndex(axes[k], :pauli), Val(N))
    return pauli_trace(idxs...)
end

"""
    fierz_pauli(α, β, γ, δ)

Return the Pauli Fierz completeness identity
``\\sum_k \\sigma^k_{\\alpha\\beta} \\sigma^k_{\\gamma\\delta} = 2\\delta_{\\alpha\\delta}\\delta_{\\beta\\gamma} - \\delta_{\\alpha\\beta}\\delta_{\\gamma\\delta}``
as an [`IndexTensor`](@ref).
"""
function fierz_pauli(
    α::InternalIndex, β::InternalIndex, γ::InternalIndex, δ::InternalIndex
)::IndexTensor
    return 2 * (KroneckerDelta(α, δ) * KroneckerDelta(β, γ)) -
           (KroneckerDelta(α, β) * KroneckerDelta(γ, δ))
end

function fierz_pauli(α::Symbol, β::Symbol, γ::Symbol, δ::Symbol)::IndexTensor
    return fierz_pauli(
        InternalIndex(α, :spin),
        InternalIndex(β, :spin),
        InternalIndex(γ, :spin),
        InternalIndex(δ, :spin),
    )
end

"""
    sun_fierz(i, j, k, l; dimension=:N)

Return the `SU(N)` generator Fierz identity
``\\sum_a T^a_{ij} T^a_{kl} = \\frac{1}{2}\\left(\\delta_{il}\\delta_{jk} - \\frac{1}{N}\\delta_{ij}\\delta_{kl}\\right)``
as an [`IndexTensor`](@ref).
"""
function sun_fierz(
    i::InternalIndex,
    j::InternalIndex,
    k::InternalIndex,
    l::InternalIndex;
    dimension::Symbol=:N,
)::IndexTensor
    inv_n = FlavorPolynomial(dimension, -1, 1)
    half = FlavorPolynomial(1 // 2, dimension)
    term1 =
        IndexTensor(KroneckerDelta(i, l), dimension) *
        IndexTensor(KroneckerDelta(j, k), dimension)
    term2 =
        IndexTensor(KroneckerDelta(i, j), dimension) *
        IndexTensor(KroneckerDelta(k, l), dimension)
    return half * (term1 - inv_n * term2)
end

function sun_fierz(
    i::Symbol, j::Symbol, k::Symbol, l::Symbol; dimension::Symbol=:N
)::IndexTensor
    return sun_fierz(
        InternalIndex(i, :flavor),
        InternalIndex(j, :flavor),
        InternalIndex(k, :flavor),
        InternalIndex(l, :flavor);
        dimension,
    )
end

LinearAlgebra.tr(p::PauliMatrix) = pauli_trace(p.axis)
function LinearAlgebra.tr(ps::Tuple{Vararg{PauliMatrix}})
    return pauli_trace(map(p -> p.axis, ps)...)
end
