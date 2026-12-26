is_one(f::Field{Fermion}) = keldysh_index(f) === One
is_two(f::Field{Fermion}) = keldysh_index(f) === Two

"""Exchange of two fermionic generators contributes a minus sign."""
exchange_sign(::Type{Fermion}) = Int8(-1)

@inline function has_duplicate_fermion(args::Vector{Field{Fermion}})
    @inbounds for i in 2:length(args)
        isequal(args[i - 1], args[i]) && return true
    end
    return false
end

# Fermionic products use the shared QMul storage, but canonicalization must additionally
# enforce Grassmann nilpotency. The result remains QMul{C,Fermion} for all runtime values.
@inline function canonical_qmul(arg_c::C, args_nc::Vector{Field{Fermion}}) where {C<:Number}
    iszero(arg_c) && return QMul{C,Fermion}(zero(C), Field{Fermion}[], Val(:presorted))

    sign = canonicalize_fields!(args_nc)
    has_duplicate_fermion(args_nc) &&
        return QMul{C,Fermion}(zero(C), Field{Fermion}[], Val(:presorted))

    coeff = sign == 1 ? arg_c : -arg_c
    return QMul{C,Fermion}(coeff, args_nc, Val(:presorted))
end

# The generic right-multiplication shorthands are valid for commuting bosons but reverse
# operand order. Fermionic products must preserve the original noncommutative order before
# canonicalization so the accumulated Grassmann sign is correct.
function Base.:*(a::QMul{C,Fermion}, b::Field{Fermion}) where {C<:Number}
    return canonical_qmul(a.arg_c, vcat(a.args_nc, Field{Fermion}[b]))
end
function Base.:*(a::QAdd{C,Fermion}, b::Field{Fermion}) where {C<:Number}
    return normalized_add(QMul{C,Fermion}[term * b for term in a.arguments])
end
function Base.:*(a::QAdd{C1,Fermion}, b::QMul{C2,Fermion}) where {C1<:Number,C2<:Number}
    C = promote_type(C1, C2)
    return normalized_add(QMul{C,Fermion}[term * b for term in a.arguments])
end

"""Permutation parity used by fermionic Wick pairings."""
function pairing_sign(::Type{Fermion}, permutation)::Int8
    sign = Int8(1)
    @inbounds for i in 1:(length(permutation) - 1)
        for j in (i + 1):length(permutation)
            permutation[i] > permutation[j] && (sign = -sign)
        end
    end
    return sign
end

@inline fermionic_dual_index(index::KeldyshIndex.T) = index === One ? Two : One

function fermionic_adjoint_field(field::Field{Fermion}, position::Position)
    toggled = bar(field)(position)
    return reconstruct(toggled; keldysh=fermionic_dual_index(keldysh_index(field)))
end

function Base.adjoint(c::Contraction{Fermion})
    if is_self_conjugate(c.out)
        return Contraction(c.in(position(c.out)), c.out(position(c.in)))
    end
    return Contraction(
        fermionic_adjoint_field(c.in, position(c.out)),
        fermionic_adjoint_field(c.out, position(c.in)),
    )
end
function Base.adjoint(e::Edge{Fermion})
    c = adjoint(Contraction(e.out, e.in))
    return Edge{Fermion}(c.out, c.in, propagator_type(Fermion, c.out, c.in))
end

function propagator_fields(L::InteractionLagrangian{C,Fermion}, ::Nothing) where {C<:Number}
    family = target_family(L)
    return family[One], family[Two]
end
function propagator_fields(
    L::InteractionLagrangian{C,Fermion}, target::FieldFamily{Fermion}
) where {C<:Number}
    family = target_family(L, target)
    return family[One], family[Two]
end

function propagator_external_products(
    ::Type{Fermion}, onefield::Field{Fermion}, twofield::Field{Fermion}
)
    if is_self_conjugate(onefield)
        return (
            onefield(Out()) * onefield(In()),
            onefield(Out()) * twofield(In()),
            twofield(Out()) * onefield(In()),
        )
    end
    return (
        onefield(Out()) * bar(twofield)(In()),
        onefield(Out()) * bar(onefield)(In()),
        twofield(Out()) * bar(twofield)(In()),
    )
end

function self_energy_type(::Type{Fermion}, dict::SmallCollections.SmallDict)
    if is_keldysh(dict[:out]) && is_advanced(dict[:in])
        return PropagatorType.Advanced
    elseif is_retarded(dict[:out]) && is_keldysh(dict[:in])
        return PropagatorType.Retarded
    elseif is_retarded(dict[:out]) && is_advanced(dict[:in])
        return PropagatorType.Keldysh
    else
        error("Fermionic LO self-energy external propagator combination is zero")
    end
end
