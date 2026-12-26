"""A canonical independent momentum variable used by exact routing."""
struct MomentumVariable
    index::Int16

    function MomentumVariable(index::Integer)
        index > 0 || throw(ArgumentError("momentum-variable index must be positive"))
        index <= typemax(Int16) || throw(ArgumentError("too many momentum variables"))
        return new(convert(Int16, index))
    end
end

Base.isequal(a::MomentumVariable, b::MomentumVariable) = a.index == b.index
Base.:(==)(a::MomentumVariable, b::MomentumVariable) = isequal(a, b)
Base.hash(x::MomentumVariable, h::UInt) = hash(MomentumVariable, hash(x.index, h))
Base.isless(a::MomentumVariable, b::MomentumVariable) = a.index < b.index

"""Ordered canonical basis for exact linear momenta."""
struct MomentumBasis
    variables::Vector{MomentumVariable}
end

function MomentumBasis(n::Integer)
    n >= 0 || throw(ArgumentError("momentum-basis size must be non-negative"))
    n <= typemax(Int16) || throw(ArgumentError("momentum basis is too large"))
    return MomentumBasis(MomentumVariable[MomentumVariable(i) for i in 1:n])
end

Base.length(basis::MomentumBasis) = length(basis.variables)
Base.getindex(basis::MomentumBasis, i::Int) = basis.variables[i]
Base.iterate(basis::MomentumBasis) = iterate(basis.variables)
Base.iterate(basis::MomentumBasis, state) = iterate(basis.variables, state)
Base.eltype(::Type{MomentumBasis}) = MomentumVariable
Base.IteratorSize(::Type{MomentumBasis}) = Base.HasLength()
Base.isequal(a::MomentumBasis, b::MomentumBasis) = isequal(a.variables, b.variables)
Base.:(==)(a::MomentumBasis, b::MomentumBasis) = isequal(a, b)
Base.hash(x::MomentumBasis, h::UInt) = hash(MomentumBasis, hash(x.variables, h))

const MomentumCoefficient = Rational{Int}

"""
    LinearMomentum(coefficients)

Exact rational linear combination of the canonical basis momenta of a routed kinetic sector.

Carried by spectral line descriptors and evaluated on numeric basis momenta with
[`evaluate_linear_momentum`](@ref). Supports `length`, integer indexing `m[i]`, `iszero`,
`zero`, addition/subtraction, and scalar multiplication by integers or rationals.
"""
struct LinearMomentum
    coefficients::Vector{MomentumCoefficient}
end

function LinearMomentum(coefficients::AbstractVector{<:Integer})
    return LinearMomentum(MomentumCoefficient[c // 1 for c in coefficients])
end

Base.length(momentum::LinearMomentum) = length(momentum.coefficients)
Base.firstindex(momentum::LinearMomentum) = firstindex(momentum.coefficients)
Base.lastindex(momentum::LinearMomentum) = lastindex(momentum.coefficients)
Base.getindex(momentum::LinearMomentum, i::Int) = momentum.coefficients[i]
Base.iterate(momentum::LinearMomentum) = iterate(momentum.coefficients)
Base.iterate(momentum::LinearMomentum, state) = iterate(momentum.coefficients, state)
Base.eltype(::Type{LinearMomentum}) = MomentumCoefficient
Base.IteratorSize(::Type{LinearMomentum}) = Base.HasLength()
Base.iszero(momentum::LinearMomentum) = all(iszero, momentum.coefficients)
function Base.zero(momentum::LinearMomentum)
    return LinearMomentum(zeros(MomentumCoefficient, length(momentum)))
end
function Base.isequal(a::LinearMomentum, b::LinearMomentum)
    return isequal(a.coefficients, b.coefficients)
end
Base.:(==)(a::LinearMomentum, b::LinearMomentum) = isequal(a, b)
Base.hash(x::LinearMomentum, h::UInt) = hash(LinearMomentum, hash(x.coefficients, h))

function _check_momentum_dimensions(a::LinearMomentum, b::LinearMomentum)
    length(a) == length(b) || throw(DimensionMismatch("momentum basis sizes differ"))
    return nothing
end

function Base.:+(a::LinearMomentum, b::LinearMomentum)
    _check_momentum_dimensions(a, b)
    out = Vector{MomentumCoefficient}(undef, length(a))
    for i in eachindex(out)
        out[i] = a[i] + b[i]
    end
    return LinearMomentum(out)
end

function Base.:-(a::LinearMomentum)
    out = Vector{MomentumCoefficient}(undef, length(a))
    for i in eachindex(out)
        out[i] = -a[i]
    end
    return LinearMomentum(out)
end

Base.:-(a::LinearMomentum, b::LinearMomentum) = a + (-b)

function Base.:*(coefficient::MomentumCoefficient, momentum::LinearMomentum)
    out = Vector{MomentumCoefficient}(undef, length(momentum))
    for i in eachindex(out)
        out[i] = coefficient * momentum[i]
    end
    return LinearMomentum(out)
end

function Base.:*(coefficient::Integer, momentum::LinearMomentum)
    return (convert(Int, coefficient) // 1) * momentum
end

Base.:*(momentum::LinearMomentum, coefficient::MomentumCoefficient) = coefficient * momentum
Base.:*(momentum::LinearMomentum, coefficient::Integer) = coefficient * momentum

"""Return the `i`th unit momentum in `basis`."""
function basis_momentum(basis::MomentumBasis, i::Int)::LinearMomentum
    checkbounds(basis.variables, i)
    coefficients = zeros(MomentumCoefficient, length(basis))
    coefficients[i] = 1 // 1
    return LinearMomentum(coefficients)
end

@inline _scale_momentum(c::MomentumCoefficient, p) = c * p
@inline _scale_momentum(c::MomentumCoefficient, p::Tuple) = map(x -> c * x, p)
@inline function _scale_momentum(c::MomentumCoefficient, p::NamedTuple{K}) where {K}
    return NamedTuple{K}(map(x -> c * x, values(p)))
end
@inline _add_momentum(a, b) = a + b
@inline _add_momentum(a::Tuple, b::Tuple) = map(+, a, b)
@inline function _add_momentum(a::NamedTuple{K}, b::NamedTuple{K}) where {K}
    return NamedTuple{K}(map(+, values(a), values(b)))
end

"""
    evaluate_linear_momentum(momentum::LinearMomentum, basis_momenta)

Evaluate a routed `LinearMomentum` at numeric `basis_momenta`, returning
`Σ_i momentum[i] * basis_momenta[i]`.

`basis_momenta` must have the same length as `momentum`. Its elements may be scalars,
vectors, or tuples of numbers (such as 2D or 3D momentum tuples).
"""
function evaluate_linear_momentum(momentum::LinearMomentum, basis_momenta)
    n = length(momentum)
    length(basis_momenta) == n || throw(DimensionMismatch("momentum basis sizes differ"))
    n > 0 || throw(ArgumentError("cannot evaluate an empty linear momentum"))
    acc = _scale_momentum(momentum[1], basis_momenta[1])
    for i in 2:n
        acc = _add_momentum(acc, _scale_momentum(momentum[i], basis_momenta[i]))
    end
    return acc
end
