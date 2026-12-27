########################
#    Multiplication
########################

"""Product of Keldysh fields with coefficient type `C` and statistics `S`."""
struct QMul{C<:Number,S<:Statistics} <: QTerm
    arg_c::C
    args_nc::Vector{Field{S}}

    function QMul{C,S}(
        arg_c::C, args_nc::Vector{Field{S}}, ::Val{:sort}
    ) where {C<:Number,S<:Statistics}
        if iszero(arg_c)
            return new{C,S}(zero(C), Field{S}[])
        end
        sign = canonicalize_fields!(args_nc)
        coeff = _simplify(sign == 1 ? arg_c : -arg_c)
        return new{C,S}(coeff, args_nc)
    end

    function QMul{C,S}(
        arg_c::C, args_nc::Vector{Field{S}}, ::Val{:presorted}
    ) where {C<:Number,S<:Statistics}
        if iszero(arg_c)
            return new{C,S}(zero(C), Field{S}[])
        end
        return new{C,S}(_simplify(arg_c), args_nc)
    end
end

# Store and canonicalize an internally owned field vector.
@inline function canonical_qmul(
    arg_c::C, args_nc::Vector{Field{S}}
) where {C<:Number,S<:Statistics}
    return QMul{C,S}(arg_c, args_nc, Val(:sort))
end

# Store a field vector that is already in canonical order.
@inline function presorted_qmul(
    arg_c::C, args_nc::Vector{Field{S}}
) where {C<:Number,S<:Statistics}
    return QMul{C,S}(arg_c, args_nc, Val(:presorted))
end

function QMul{C,S}(arg_c::C, args_nc::Vector{Field{S}}) where {C<:Number,S<:Statistics}
    return canonical_qmul(arg_c, copy(args_nc))
end
function QMul(arg_c::C, args_nc::Vector{Field{S}}) where {C<:Number,S<:Statistics}
    return QMul{C,S}(arg_c, args_nc)
end

QMul(args_nc::Vector{Field{S}}) where {S<:Statistics} = QMul(1, args_nc)
QMul(s::Field{S}) where {S<:Statistics} = canonical_qmul(1, Field{S}[s])
QMul{C,S}() where {C<:Number,S<:Statistics} = canonical_qmul(zero(C), Field{S}[])

Base.length(a::QMul) = length(a.args_nc)
Base.iszero(q::QMul) = iszero(q.arg_c)
Base.isone(q::QMul) = isone(q.arg_c) && isempty(q.args_nc)
Base.zero(q::QMul{C,S}) where {C,S} = canonical_qmul(zero(C), Field{S}[])
Base.one(q::QMul{C,S}) where {C,S} = canonical_qmul(one(C), Field{S}[])
Base.zero(::Type{QMul{C,S}}) where {C,S} = canonical_qmul(zero(C), Field{S}[])
Base.one(::Type{QMul{C,S}}) where {C,S} = canonical_qmul(one(C), Field{S}[])

function Base.promote_rule(
    ::Type{QMul{C1,S}}, ::Type{QMul{C2,S}}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return QMul{promote_type(C1, C2),S}
end
Base.convert(::Type{QMul{C,S}}, q::QMul{C,S}) where {C<:Number,S<:Statistics} = q
function Base.convert(
    ::Type{QMul{C,S}}, q::QMul{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return presorted_qmul(convert(C, q.arg_c), q.args_nc)
end

"""Return the scalar coefficient of a product."""
coefficient(q::QMul) = q.arg_c

"""Return a copy of the fields in a product, in canonical order."""
fields(q::QMul) = copy(q.args_nc)

"""Return the terms in an expression."""
terms(q::QMul) = (q,)

allfields(q::QMul) = copy(q.args_nc)

SymbolicUtils.operation(::QMul) = (*)
function SymbolicUtils.arguments(a::QMul{C,S}) where {C,S}
    out = Vector{Union{C,Field{S}}}(undef, length(a.args_nc) + 1)
    out[1] = a.arg_c
    for i in eachindex(a.args_nc)
        out[i + 1] = a.args_nc[i]
    end
    return out
end
TermInterface.metadata(::QMul) = nothing

function TermInterface.maketerm(
    ::Type{QMul{C,S}}, ::typeof(*), args::Vector{Field{S}}, metadata
) where {C<:Number,S<:Statistics}
    return QMul{C,S}(one(C), args)
end
function TermInterface.maketerm(
    ::Type{QMul{C,S}}, ::typeof(*), args::Vector{Union{C,Field{S}}}, metadata
) where {C<:Number,S<:Statistics}
    coeff = one(C)
    fs = Field{S}[]
    for arg in args
        if arg isa Field{S}
            push!(fs, arg)
        else
            coeff *= arg
        end
    end
    return canonical_qmul(coeff, fs)
end

function bar(q::QMul{C,S}) where {C,S}
    n = length(q.args_nc)
    rev = Vector{Field{S}}(undef, n)
    @inbounds for i in 1:n
        rev[i] = bar(q.args_nc[n - i + 1])
    end
    return canonical_qmul(conj(q.arg_c), rev)
end

function is_bulk(q::QMul)
    isempty(q.args_nc) && return true
    return all(is_bulk, q.args_nc)
end

########################
#       Addition
########################

"""Sum of `QMul{C,S}` terms."""
struct QAdd{C<:Number,S<:Statistics} <: QTerm
    arguments::Vector{QMul{C,S}}

    function QAdd{C,S}(
        arguments::Vector{QMul{C,S}}, ::Val{:owned}
    ) where {C<:Number,S<:Statistics}
        isempty(arguments) && throw(
            ArgumentError(
                "a QAdd needs at least one term; algebraic zero is zero(QAdd{$C,$S})"
            ),
        )
        return new{C,S}(arguments)
    end
end

# Store an internally owned term vector without copying it.
@inline function owned_qadd(arguments::Vector{QMul{C,S}}) where {C<:Number,S<:Statistics}
    return QAdd{C,S}(arguments, Val(:owned))
end

function QAdd{C,S}(arguments::Vector{QMul{C,S}}) where {C<:Number,S<:Statistics}
    return owned_qadd(copy(arguments))
end
QAdd(arguments::Vector{QMul{C,S}}) where {C<:Number,S<:Statistics} = QAdd{C,S}(arguments)

function QAdd(args::Vector{Field{S}}) where {S<:Statistics}
    return owned_qadd(QMul{Int,S}[canonical_qmul(1, Field{S}[f]) for f in args])
end
function QAdd{C,S}() where {C<:Number,S<:Statistics}
    return owned_qadd(QMul{C,S}[canonical_qmul(zero(C), Field{S}[])])
end

Base.length(a::QAdd) = length(a.arguments)
Base.iszero(a::QAdd) = all(iszero, a.arguments)
Base.isone(a::QAdd) = length(a.arguments) == 1 && isone(first(a.arguments))
Base.zero(a::QAdd{C,S}) where {C,S} = QAdd{C,S}()
function Base.one(a::QAdd{C,S}) where {C,S}
    return owned_qadd(QMul{C,S}[canonical_qmul(one(C), Field{S}[])])
end
Base.zero(::Type{QAdd{C,S}}) where {C,S} = QAdd{C,S}()
function Base.one(::Type{QAdd{C,S}}) where {C,S}
    return owned_qadd(QMul{C,S}[canonical_qmul(one(C), Field{S}[])])
end

SymbolicUtils.operation(::QAdd) = (+)
SymbolicUtils.arguments(a::QAdd) = copy(a.arguments)
TermInterface.metadata(::QAdd) = nothing
function TermInterface.maketerm(
    ::Type{QAdd{C,S}}, ::typeof(+), args::Vector{QMul{C,S}}, metadata
) where {C<:Number,S<:Statistics}
    return QAdd{C,S}(args)
end

"""Return the coefficients of a sum."""
coefficient(q::QAdd) = map(coefficient, q.arguments)

"""Return a copy of the terms in a sum."""
terms(q::QAdd) = copy(q.arguments)

"""Return the fields in a sum."""
fields(q::QAdd) = allfields(q)
function allfields(q::QAdd{C,S}) where {C,S}
    out = Field{S}[]
    for term in q.arguments
        append!(out, term.args_nc)
    end
    return out
end
function bar(q::QAdd{C,S}) where {C,S}
    return owned_qadd(QMul{C,S}[bar(term) for term in q.arguments])
end

function Base.promote_rule(
    ::Type{QAdd{C1,S}}, ::Type{QAdd{C2,S}}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return QAdd{promote_type(C1, C2),S}
end
Base.convert(::Type{QAdd{C,S}}, q::QAdd{C,S}) where {C<:Number,S<:Statistics} = q
function Base.convert(
    ::Type{QAdd{C,S}}, q::QAdd{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return owned_qadd(QMul{C,S}[convert(QMul{C,S}, term) for term in q.arguments])
end

#########################
#       isequal
#########################

function Base.isequal(a::QMul, b::QMul)::Bool
    isequal(a.arg_c, b.arg_c) || return false
    length(a.args_nc) == length(b.args_nc) || return false
    @inbounds for i in eachindex(a.args_nc, b.args_nc)
        isequal(a.args_nc[i], b.args_nc[i]) || return false
    end
    return true
end

function Base.isequal(a::QAdd, b::QAdd)::Bool
    length(a.arguments) == length(b.arguments) || return false
    @inbounds for i in eachindex(a.arguments, b.arguments)
        isequal(a.arguments[i], b.arguments[i]) || return false
    end
    return true
end

function Base.isequal(a::QAdd, b::Field)
    length(a.arguments) == 1 || return false
    return isequal(first(a.arguments), b)
end
Base.isequal(b::Field, a::QAdd) = isequal(a, b)

function Base.isequal(a::QMul, b::Number)
    return isempty(a.args_nc) && isequal(a.arg_c, b)
end
Base.isequal(b::Number, a::QMul) = isequal(a, b)

function Base.isequal(a::QMul, b::Field)
    return length(a.args_nc) == 1 && isone(a.arg_c) && isequal(first(a.args_nc), b)
end
Base.isequal(b::Field, a::QMul) = isequal(a, b)

# `==` mirrors the heterogeneous `isequal` methods above.
Base.:(==)(a::QMul, b::QMul) = isequal(a, b)
Base.:(==)(a::QAdd, b::QAdd) = isequal(a, b)
Base.:(==)(a::QMul, b::Number) = isequal(a, b)
Base.:(==)(a::Number, b::QMul) = isequal(a, b)
Base.:(==)(a::QMul, b::Field) = isequal(a, b)
Base.:(==)(a::Field, b::QMul) = isequal(a, b)
Base.:(==)(a::QAdd, b::Field) = isequal(a, b)
Base.:(==)(a::Field, b::QAdd) = isequal(a, b)

#########################
#       Position
#########################

is_bulk(q::QAdd) = all(is_bulk, q.arguments)

function set_position_mul(a::QMul{C,S}, p::Position) where {C<:Number,S<:Statistics}
    args = Field{S}[f(p) for f in a.args_nc]
    return canonical_qmul(a.arg_c, args)
end
function set_position(a::QAdd{C,S}, p::Position) where {C<:Number,S<:Statistics}
    return owned_qadd(QMul{C,S}[set_position_mul(arg, p) for arg in a.arguments])
end
