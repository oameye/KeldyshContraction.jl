const DEFAULT_PARAMETER = ParameterMonomial(:g)

"""Abstract supertype for all Keldysh interaction Lagrangians and vertices."""
abstract type AbstractInteraction{S<:Statistics} end

"""Abstract supertype for local Keldysh interaction Lagrangians."""
abstract type AbstractLocalInteraction{S<:Statistics} <: AbstractInteraction{S} end

"""Abstract supertype for single-term local interactions with coefficient type `C`."""
abstract type AbstractSingleInteraction{C<:Number,S<:Statistics} <:
              AbstractLocalInteraction{S} end

const Lagrangian = AbstractLocalInteraction

###########################
#  Interaction Lagrangian
###########################

"""
$(DocStringExtensions.TYPEDEF)

Represents an interaction Lagrangian.

# Fields
$(DocStringExtensions.FIELDS)

# Constructor
$(DocStringExtensions.TYPEDSIGNATURES)

Constructs an `InteractionLagrangian` from a symbolic Keldysh field expression.

# Requirements
The expression must:
- be a bulk term (`is_bulk`);
- be conserved (`is_conserved`);
- be physical (`is_physical`);
- contain both Keldysh components.
"""
struct InteractionLagrangian{C<:Number,S<:Statistics} <: AbstractSingleInteraction{C,S}
    "The Lagrangian expression"
    lagrangian::QAdd{C,S}
    "Physical field families appearing in the interaction"
    families::Vector{FieldFamily{S}}
    "The position of the interaction Lagrangian"
    position::Position
    "Canonical perturbation-parameter monomial"
    parameter::ParameterMonomial
end

function Base.isequal(
    a::InteractionLagrangian{C1,S}, b::InteractionLagrangian{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a.lagrangian, b.lagrangian) &&
           isequal(a.families, b.families) &&
           isequal(a.position, b.position) &&
           isequal(a.parameter, b.parameter)
end
function Base.:(==)(
    a::InteractionLagrangian{C1,S}, b::InteractionLagrangian{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(L::InteractionLagrangian, h::UInt)
    return hash(
        InteractionLagrangian,
        hash(L.parameter, hash(L.position, hash(L.families, hash(L.lagrangian, h)))),
    )
end

normalize_interaction(expr::QAdd) = expr
function normalize_interaction(expr::QMul{C,S}) where {C<:Number,S<:Statistics}
    return QAdd(QMul{C,S}[expr])
end

function InteractionLagrangian(
    expr::Union{QMul{C,S},QAdd{C,S}}, parameter=DEFAULT_PARAMETER
) where {C<:Number,S<:Statistics}
    expression = normalize_interaction(expr)
    fields = allfields(expression)
    assert_lagrangian(expression, fields)

    return InteractionLagrangian{C,S}(
        expression,
        interaction_families(expression),
        position(first(fields)),
        parameter_monomial(parameter),
    )
end

function interaction_families(
    expr::Union{QMul{C,S},QAdd{C,S}}
) where {C<:Number,S<:Statistics}
    families = unique(field_family.(allfields(expr)))
    sort!(families)
    return families
end

function assert_lagrangian(expr, fields)
    is_bulk(expr) ||
        throw(ArgumentError("an interaction Lagrangian only accepts bulk terms"))
    is_conserved(expr) ||
        throw(ArgumentError("an interaction Lagrangian only accepts conserved terms"))
    is_physical(expr) ||
        throw(ArgumentError("an interaction Lagrangian only accepts physical terms"))
    contours = contour_integers(fields)
    any(iszero, contours) && any(isone, contours) || throw(
        ArgumentError("an interaction Lagrangian must contain both Keldysh components")
    )
    return nothing
end

position(L::InteractionLagrangian) = L.position
parameters(L::InteractionLagrangian) = L.parameter
field_families(L::InteractionLagrangian) = copy(L.families)

function target_family(L::InteractionLagrangian)
    length(L.families) == 1 || throw(
        ArgumentError(
            "an interaction with multiple field families requires an explicit target"
        ),
    )
    return only(L.families)
end

function target_family(L::InteractionLagrangian{C,S}, target::FieldFamily{S}) where {C,S}
    target in L.families ||
        throw(ArgumentError("target field family is not in the interaction"))
    return target
end

# Keep tuple/vector methods separate so the statistics parameter remains bound.
function balanced_orientation(args::AbstractVector{F})::Bool where {F<:Field}
    n_unbarred = 0
    n_barred = 0
    n_real = 0
    for f in args
        f_field = f::Field
        if is_self_conjugate(f_field)
            n_real += 1
        elseif is_unbarred(f_field)
            n_unbarred += 1
        else
            n_barred += 1
        end
    end
    return n_unbarred == n_barred && (n_unbarred > 0 || n_real > 0)
end

balanced_orientation(::Tuple{}) = false
function balanced_orientation(args::Tuple{Field,Vararg{Field}})::Bool
    n_unbarred = 0
    n_barred = 0
    n_real = 0
    for f in args
        f_field = f::Field
        if is_self_conjugate(f_field)
            n_real += 1
        elseif is_unbarred(f_field)
            n_unbarred += 1
        else
            n_barred += 1
        end
    end
    return n_unbarred == n_barred && (n_unbarred > 0 || n_real > 0)
end

"""
    is_conserved(a)

Checks whether a field expression is conserved. A conserved expression contains equal,
nonzero numbers of barred and unbarred fields.

See also: [`is_physical`](@ref)
"""
is_conserved(args::Vector{Field{S}}) where {S<:Statistics} = balanced_orientation(args)
is_conserved(::Tuple{}) = false
function is_conserved(args::Tuple{Field{S},Vararg{Field{S}}}) where {S<:Statistics}
    return balanced_orientation(args)
end
is_conserved(a::QMul) = is_conserved(a.args_nc)
is_conserved(a::QAdd) = all(is_conserved, a.arguments)
is_conserved(::Field) = false

"""
    is_physical(a)

Checks whether a field expression is physical. If an expression contains an [`In`](@ref)
field, it must also contain an [`Out`](@ref) field and vice versa. An `In` field must be
barred, while an `Out` field must be unbarred.

See also: [`is_conserved`](@ref)
"""
function is_physical(args::Vector{Field{S}}) where {S<:Statistics}
    positions = Position[position(f) for f in args]
    in_out = !has_in(positions) || has_out(positions)
    out_in = !has_out(positions) || has_in(positions)
    return all(is_physical, args) && in_out && out_in
end
is_physical(a::QMul) = is_physical(a.args_nc)
is_physical(a::QAdd) = all(is_physical, a.arguments)
function is_physical(f::Field)
    return is_self_conjugate(f) ? true : (is_unbarred(f) ? !is_in(f) : !is_out(f))
end

function (L::InteractionLagrangian)(i::Int)
    new_lagrangian = set_position(L.lagrangian, Bulk(i))
    return InteractionLagrangian(new_lagrangian, parameters(L))
end

###########################
#      LagrangianSum
###########################

"""
$(DocStringExtensions.TYPEDEF)

Represents a sum of interaction Lagrangians, each describing a different process.
All terms must use the same physical field families.

# Fields
$(DocStringExtensions.FIELDS)

# Constructor
$(DocStringExtensions.TYPEDSIGNATURES)
"""
struct LagrangianSum{C<:Number,S<:Statistics} <: AbstractLocalInteraction{S}
    "Interaction Lagrangians in the sum"
    arguments::Vector{InteractionLagrangian{C,S}}

    function LagrangianSum(
        arguments::Vector{InteractionLagrangian{C,S}}
    ) where {C<:Number,S<:Statistics}
        isempty(arguments) && throw(ArgumentError("a LagrangianSum cannot be empty"))
        check_common_fields(arguments)
        return new{C,S}(arguments)
    end
end

function check_common_fields(
    args::Vector{InteractionLagrangian{C,S}}
) where {C<:Number,S<:Statistics}
    isempty(args) && return nothing
    reference = first(args).families
    for i in 2:length(args)
        isequal(args[i].families, reference) || throw(
            ArgumentError(
                "all InteractionLagrangian must have the same physical field families"
            ),
        )
    end
    return nothing
end

field_families(Ls::LagrangianSum) = field_families(first(arguments(Ls)))
target_family(Ls::LagrangianSum) = target_family(first(arguments(Ls)))
function target_family(Ls::LagrangianSum{C,S}, target::FieldFamily{S}) where {C,S}
    return target_family(first(arguments(Ls)), target)
end

SymbolicUtils.arguments(Ls::LagrangianSum) = Ls.arguments
parameters(Ls::LagrangianSum) = ParameterMonomial[L.parameter for L in arguments(Ls)]
Base.length(a::LagrangianSum) = length(arguments(a))
SymbolicUtils.operation(::LagrangianSum) = (+)

function Base.isequal(
    a::LagrangianSum{C1,S}, b::LagrangianSum{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a.arguments, b.arguments)
end
function Base.:(==)(
    a::LagrangianSum{C1,S}, b::LagrangianSum{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a, b)
end
Base.hash(Ls::LagrangianSum, h::UInt) = hash(LagrangianSum, hash(Ls.arguments, h))

function Base.:+(
    a::InteractionLagrangian{C1,S}, b::InteractionLagrangian{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    C = promote_type(C1, C2)
    return LagrangianSum(
        InteractionLagrangian{C,S}[
            convert(InteractionLagrangian{C,S}, a), convert(InteractionLagrangian{C,S}, b)
        ],
    )
end

function Base.promote_rule(
    ::Type{InteractionLagrangian{C1,S}}, ::Type{InteractionLagrangian{C2,S}}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return InteractionLagrangian{promote_type(C1, C2),S}
end

function Base.convert(
    ::Type{InteractionLagrangian{C,S}}, L::InteractionLagrangian{C,S}
) where {C<:Number,S<:Statistics}
    return L
end
function Base.convert(
    ::Type{InteractionLagrangian{C,S}}, L::InteractionLagrangian{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return InteractionLagrangian{C,S}(
        convert(QAdd{C,S}, L.lagrangian), copy(L.families), L.position, L.parameter
    )
end

#############################
# Explicit coefficient APIs
#############################

"""Convert all numeric coefficients in `q` to type `C`."""
function convert_coefficients(
    ::Type{C}, q::QMul{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return QMul(convert(C, q.arg_c), copy(q.args_nc))
end
function convert_coefficients(
    ::Type{C}, q::QAdd{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return QAdd(QMul{C,S}[convert_coefficients(C, term) for term in q.arguments])
end
function convert_coefficients(
    ::Type{C}, L::InteractionLagrangian{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return InteractionLagrangian{C,S}(
        convert_coefficients(C, L.lagrangian), copy(L.families), L.position, L.parameter
    )
end
function convert_coefficients(
    ::Type{C}, Ls::LagrangianSum{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return LagrangianSum(
        InteractionLagrangian{C,S}[convert_coefficients(C, L) for L in arguments(Ls)]
    )
end

@inline _rationalize_scalar(x::Integer) = x
@inline _rationalize_scalar(x::Rational) = x
@inline _rationalize_scalar(x::Complex{<:Rational}) = x
@inline _rationalize_scalar(x::AbstractFloat) = rationalize(x)
@inline function _rationalize_scalar(x::Complex{C}) where {C<:AbstractFloat}
    R = typeof(rationalize(zero(C)))
    return Complex{R}(rationalize(real(x)), rationalize(imag(x)))
end
@inline _rationalize_scalar(x::Number) = x

"""Rationalize floating-point coefficients in `q`."""
function rationalize_coefficients(q::QMul{C,S}) where {C<:Number,S<:Statistics}
    c = _rationalize_scalar(q.arg_c)
    return QMul{typeof(c),S}(c, copy(q.args_nc))
end

function rationalize_coefficients(q::QAdd{C,S}) where {C<:Number,S<:Statistics}
    converted = map(rationalize_coefficients, q.arguments)
    return QAdd(converted)
end

Base.rationalize(x::Union{QMul,QAdd}) = rationalize_coefficients(x)
function Base.rationalize(L::InteractionLagrangian)
    return InteractionLagrangian(rationalize_coefficients(L.lagrangian), L.parameter)
end
function Base.rationalize(Ls::LagrangianSum)
    return LagrangianSum([rationalize(L) for L in arguments(Ls)])
end
