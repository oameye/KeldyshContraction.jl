# Exact scalar, parameter, dimension, radical, and unit-phase ring backed by
# `ExactCoefficients.Coeff` (`SecondQuantizedAlgebra.jl/lib/ExactCoefficients`).
#
# One unified exact ring handles:
# - Two-tier overflow-safe Gaussian rationals (`GaussianRational{Int}` / `BigInt`)
# - Canonical prime-factorized numeric radicals (`√2`, `√3`, `√6`, `1/√2`, ...)
# - Symbolic index-space dimensions (`@dims N Nc d`) with rational exponents (`1/√N`, `d - 2ε`)
# - Symbolic coupling parameters (`@params g γ u::Complex`) and `Symbolics.@variables`
# - Exact Floquet / drive unit phases (`expim(Ω * t)`) and transcendental fallbacks.

const ExactNum = Coeff
const ExactScalar = Coeff
const DimPoly = Coeff

const SQRT2 = sqrt(Coeff(2))
const INV_SQRT2 = inv(SQRT2)

@inline exact_scalar(x::Coeff)::Coeff = x
@inline to_cnum(x)::Coeff = Coeff(x)
@inline exact_scalar(x::Number)::Coeff = Coeff(x)
@inline exact_scalar(x::SymbolicUtils.BasicSymbolic)::Coeff = Coeff(x)

@inline is_constant_dim(c::Coeff)::Bool = isempty(ExactCoefficients.variables(c))

@inline function is_rational_scalar(c::Coeff)::Bool
    return ExactCoefficients.is_native(c) &&
           ExactCoefficients.native_scalar(c) isa ExactCoefficients.GaussianRational
end

function constant_dim_value(c::Coeff)::Coeff
    is_constant_dim(c) || throw(ArgumentError("Coeff $(c) is not a scalar constant"))
    return c
end

function to_complex_rational(c::Coeff)::ComplexRationals
    is_constant_dim(c) ||
        throw(ArgumentError("cannot convert symbolic Coeff $(c) to ComplexRationals"))
    if ExactCoefficients.is_native(c)
        z = ExactCoefficients.native_scalar(c)
        if z isa ExactCoefficients.GaussianRational
            return ComplexRationals(Rational{Int64}(real(z)), Rational{Int64}(imag(z)))
        end
    end
    return throw(
        ArgumentError("cannot convert irrational/symbolic Coeff $(c) to ComplexRationals")
    )
end

@inline function scalar_value(::Type{T}, c::Coeff)::T where {T<:Number}
    return ExactCoefficients.evaluate(T, c)
end
@inline function scalar_value(::Type{T}, c::Coeff, env::AbstractDict)::T where {T<:Number}
    return ExactCoefficients.evaluate(T, c, env)
end

@inline function to_complex_float(c::Coeff)::ComplexF64
    return scalar_value(ComplexF64, c)
end

"""Create a real symbolic dimension variable as an `ExactCoefficients.Coeff`."""
function dim_var(name::Symbol)::Coeff
    return Coeff(Symbolics.variable(name; T=Real))
end

"""Create a real or complex symbolic coupling parameter as an `ExactCoefficients.Coeff`."""
function param_var(name::Symbol; complex::Bool=false)::Coeff
    return Coeff(Symbolics.variable(name; T=(complex ? Complex{Real} : Real)))
end

"""Convenience constructor creating a symbolic parameter as an `ExactCoefficients.Coeff`."""
Param(name::Symbol; complex::Bool=false)::Coeff = param_var(name; complex)

"""
    @dims N Nc ...

Declare symbolic index-space dimension variables as `ExactCoefficients.Coeff` bindings.
"""
macro dims(syms...)
    defs = map(syms) do s
        s isa Symbol || throw(ArgumentError("@dims expects bare variable symbols, got $s"))
        return :($(esc(s)) = dim_var($(QuoteNode(s))))
    end
    names = map(esc, syms)
    return Expr(:block, defs..., :(tuple($(names...))))
end

"""
    @params g γ ...
    @params u::Complex g ...

Declare symbolic coupling parameter bindings (`ExactCoefficients.Coeff`, real by default).
"""
macro params(ps...)
    defs = map(ps) do p
        if p isa Symbol
            return :($(esc(p)) = param_var($(QuoteNode(p)); complex=false))
        elseif p isa Expr && p.head === :(::) && length(p.args) == 2
            pname, ptype = p.args
            pname isa Symbol ||
                throw(ArgumentError("@params name must be a symbol, got $pname"))
            is_c = if ptype === :Complex
                true
            elseif ptype === :Real
                false
            else
                throw(
                    ArgumentError(
                        "@params type annotation must be Real or Complex, got $ptype"
                    ),
                )
            end
            return :($(esc(pname)) = param_var($(QuoteNode(pname)); complex=$is_c))
        else
            throw(ArgumentError("invalid @params declaration: $p"))
        end
    end
    names = map(p -> esc(p isa Symbol ? p : p.args[1]), ps)
    return Expr(:block, defs..., :(tuple($(names...))))
end

function dim_variables(c::Coeff)::Vector{Symbol}
    raw_vars = ExactCoefficients.variables(c)
    out = Symbol[]
    for v in raw_vars
        s = Symbol(string(v))
        s in out || push!(out, s)
    end
    return stable_sort!(out)
end

function _bare_dim_variable(d::Coeff, context::String)::Symbol
    vs = dim_variables(d)
    length(vs) == 1 && isequal(d, dim_var(only(vs))) && return only(vs)
    return throw(ArgumentError("$context must be a single bare dimension variable, got $d"))
end

function _dim_sub_key(k::Symbol)::Symbol
    return k
end
function _dim_sub_key(k::Coeff)::Symbol
    return _bare_dim_variable(k, "substitution key")
end

function _resolve_large_n_dim(c::Coeff, dim::Union{Nothing,Symbol,Coeff})::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa Coeff
        return _bare_dim_variable(dim, "dim argument")
    end
    vars = dim_variables(c)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate Coeff with variables $vars requires an explicit `dim` keyword"
        ),
    )
    return only(vars)
end

function large_n_order(c::Coeff; dim::Union{Nothing,Symbol,Coeff}=nothing)::Rational{Int}
    iszero(c) && return Rational{Int}(typemin(Int32))
    sym = _resolve_large_n_dim(c, dim)
    return last(ExactCoefficients.order_bounds(c, dim_var(sym)))
end

function truncate_large_n(
    c::Coeff, min_power::Union{Integer,Rational}; dim::Union{Nothing,Symbol,Coeff}=nothing
)::Coeff
    iszero(c) && return c
    sym = _resolve_large_n_dim(c, dim)
    return ExactCoefficients.truncate_order(c, dim_var(sym); min=min_power)
end

function evaluate_dim(c::Coeff, subs::AbstractDict{Symbol,T}) where {T<:Real}
    CT = Complex{float(T)}
    return scalar_value(CT, c, subs)
end

function _coeff_sub_pairs(subs::Tuple{Vararg{Pair}})::Vector{Pair{Any,Any}}
    out = Pair{Any,Any}[]
    sizehint!(out, length(subs))
    for (k, v) in subs
        lhs = k isa Symbol ? dim_var(k) : k
        push!(out, lhs => v)
    end
    return out
end

function evaluate(c::Coeff, subs::Pair...)::Coeff
    isempty(subs) && return c
    return SymbolicUtils.substitute(c, _coeff_sub_pairs(subs)...)
end
