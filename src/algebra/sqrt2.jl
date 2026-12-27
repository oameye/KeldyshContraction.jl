# Exact Q[i](√2) scalar ring for lossless Keldysh contour rotations (1/√2 factors).
#
# Odd-degree vertices (such as cubic Yukawa or Hubbard-Stratonovich terms) carry 1/√2
# factors after symmetric RAK or Larkin-Ovchinnikov rotation. Storing coefficients as
# `rat + irrat * √2` keeps all intermediate expressions exact and collapses back to pure
# `Complex{Rational{Int64}}` automatically whenever even powers appear ((1/√2)^2 == 1//2).

"""
    Sqrt2{C<:Number}

Exact quadratic extension element `rat + irrat * √2` over `C`.
"""
struct Sqrt2{C<:Number}
    rat::C
    irrat::C
end

const ExactScalar = Sqrt2{ComplexRationals}

const INV_SQRT2 = ExactScalar(zero(ComplexRationals), ComplexRationals(1 // 2, 0))
const SQRT2 = ExactScalar(zero(ComplexRationals), one(ComplexRationals))

@inline function exact_scalar(x::ExactScalar)::ExactScalar
    return x
end
@inline function exact_scalar(x::ComplexRationals)::ExactScalar
    return ExactScalar(x, zero(ComplexRationals))
end
@inline function exact_scalar(x::Union{Integer,Rational})::ExactScalar
    return ExactScalar(ComplexRationals(Rational{Int64}(x), 0), zero(ComplexRationals))
end
@inline function exact_scalar(x::Union{Complex{<:Integer},Complex{<:Rational}})::ExactScalar
    return ExactScalar(
        ComplexRationals(Rational{Int64}(real(x)), Rational{Int64}(imag(x))),
        zero(ComplexRationals),
    )
end
@inline function exact_scalar(x::Number)::ExactScalar
    return ExactScalar(_to_complex_rational(x), zero(ComplexRationals))
end

@inline Base.zero(::Type{Sqrt2{C}}) where {C<:Number} = Sqrt2{C}(zero(C), zero(C))
@inline Base.zero(::Sqrt2{C}) where {C<:Number} = zero(Sqrt2{C})
@inline Base.one(::Type{Sqrt2{C}}) where {C<:Number} = Sqrt2{C}(one(C), zero(C))
@inline Base.one(::Sqrt2{C}) where {C<:Number} = one(Sqrt2{C})
@inline Base.iszero(x::Sqrt2) = iszero(x.rat) && iszero(x.irrat)
@inline Base.isone(x::Sqrt2) = isone(x.rat) && iszero(x.irrat)

@inline is_rational_scalar(x::Sqrt2) = iszero(x.irrat)

function to_complex_rational(x::ExactScalar)::ComplexRationals
    iszero(x.irrat) || throw(
        ArgumentError(
            "cannot convert irrational ExactScalar $(x) with nonzero √2 part to ComplexRationals",
        ),
    )
    return x.rat
end

@inline function to_complex_float(x::ExactScalar)::ComplexF64
    return ComplexF64(x.rat) + ComplexF64(x.irrat) * sqrt(2.0)
end

Base.isequal(a::Sqrt2, b::Sqrt2) = isequal(a.rat, b.rat) && isequal(a.irrat, b.irrat)
Base.isequal(::ExactScalar, ::Number) = false
Base.isequal(::Number, ::ExactScalar) = false
Base.:(==)(a::Sqrt2, b::Sqrt2) = isequal(a, b)
function Base.:(==)(a::ExactScalar, b::Number)
    isfinite(b) || return false
    return isequal(a, exact_scalar(b))
end
Base.:(==)(a::Number, b::ExactScalar) = b == a
function Base.hash(x::Sqrt2, h::UInt)
    return hash(Sqrt2, hash(x.irrat, hash(x.rat, h)))
end

@inline Base.:-(x::Sqrt2{C}) where {C} = Sqrt2{C}(-x.rat, -x.irrat)
@inline Base.conj(x::Sqrt2{C}) where {C} = Sqrt2{C}(conj(x.rat), conj(x.irrat))
@inline Base.adjoint(x::Sqrt2) = conj(x)

@inline function Base.:+(a::Sqrt2{C}, b::Sqrt2{C}) where {C}
    return Sqrt2{C}(a.rat + b.rat, a.irrat + b.irrat)
end
@inline function Base.:-(a::Sqrt2{C}, b::Sqrt2{C}) where {C}
    return Sqrt2{C}(a.rat - b.rat, a.irrat - b.irrat)
end
@inline function Base.:*(a::Sqrt2{C}, b::Sqrt2{C}) where {C}
    return Sqrt2{C}(
        a.rat * b.rat + 2 * a.irrat * b.irrat, a.rat * b.irrat + a.irrat * b.rat
    )
end

function Base.inv(x::ExactScalar)::ExactScalar
    iszero(x) && throw(DivideError())
    if iszero(x.irrat)
        return ExactScalar(inv(x.rat), zero(ComplexRationals))
    elseif iszero(x.rat)
        return ExactScalar(zero(ComplexRationals), inv(2 * x.irrat))
    end
    denom = x.rat * x.rat - 2 * x.irrat * x.irrat
    iszero(denom) && throw(DivideError())
    return ExactScalar(x.rat / denom, -x.irrat / denom)
end

@inline Base.:/(a::ExactScalar, b::ExactScalar) = a * inv(b)
@inline Base.:+(a::ExactScalar, b::Number) = a + exact_scalar(b)
@inline Base.:+(a::Number, b::ExactScalar) = exact_scalar(a) + b
@inline Base.:-(a::ExactScalar, b::Number) = a - exact_scalar(b)
@inline Base.:-(a::Number, b::ExactScalar) = exact_scalar(a) - b
@inline Base.:*(a::ExactScalar, b::Number) = a * exact_scalar(b)
@inline Base.:*(a::Number, b::ExactScalar) = exact_scalar(a) * b
@inline Base.:/(a::ExactScalar, b::Number) = a * inv(exact_scalar(b))
@inline Base.:/(a::Number, b::ExactScalar) = exact_scalar(a) * inv(b)
@inline Base.://(a::ExactScalar, b::Number) = a / b
@inline Base.://(a::Number, b::ExactScalar) = a / b
@inline Base.://(a::ExactScalar, b::ExactScalar) = a / b

function Base.:^(x::ExactScalar, n::Integer)::ExactScalar
    e = Int(n)
    e == 0 && return one(ExactScalar)
    if e < 0
        return inv(x)^(-e)
    end
    acc = one(ExactScalar)
    base = x
    k = e
    while k > 0
        isodd(k) && (acc = acc * base)
        k >>= 1
        k > 0 && (base = base * base)
    end
    return acc
end

function Base.show(io::IO, x::ExactScalar)
    if iszero(x)
        write(io, "0")
    elseif iszero(x.irrat)
        write(io, _format_complex_rational(x.rat))
    elseif iszero(x.rat)
        if x.irrat == one(ComplexRationals)
            write(io, "√2")
        elseif x.irrat == -one(ComplexRationals)
            write(io, "-√2")
        else
            write(io, _format_complex_rational(x.irrat), "*√2")
        end
    else
        write(
            io,
            "(",
            _format_complex_rational(x.rat),
            " + ",
            _format_complex_rational(x.irrat),
            "*√2)",
        )
    end
    return nothing
end
