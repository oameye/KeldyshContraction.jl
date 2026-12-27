# Mixed bosonic and fermionic Keldysh field algebra, Wick contractions, propagators,
# self-energies, and 2PI support.

########################
# Statistics Promotion
########################

function promote_qmul(
    ::Type{C}, ::Type{S}, q::QMul{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return convert(QMul{C,S}, q)
end
function promote_qmul(
    ::Type{C}, ::Type{Mixed}, q::QMul{D,S}
) where {C<:Number,D<:Number,S<:Union{Boson,Fermion}}
    fs = Field{Mixed}[promote_field(Mixed, f) for f in q.args_nc]
    return canonical_qmul(convert(C, q.arg_c), fs)
end

function promote_qadd(
    ::Type{C}, ::Type{S}, q::QAdd{D,S}
) where {C<:Number,D<:Number,S<:Statistics}
    return owned_qadd(QMul{C,S}[convert_mul(C, t) for t in q.arguments])
end
function promote_qadd(
    ::Type{C}, ::Type{Mixed}, q::QAdd{D,S}
) where {C<:Number,D<:Number,S<:Union{Boson,Fermion}}
    return normalized_add(QMul{C,Mixed}[promote_qmul(C, Mixed, t) for t in q.arguments])
end

# Demote a single Mixed field back to its native Boson or Fermion Field for printing/display.
function _as_boson_field(f::Field{Mixed})::Field{Boson}
    fam = FieldFamily{Boson}(
        name(f),
        field_indices(f),
        FieldStatistics.Bosonic,
        is_self_conjugate(f),
        field_charge(field_family(f)),
    )
    return Field{Boson}(
        fam,
        orientation(f),
        keldysh_index(f),
        position(f),
        regularisation(f),
        derivative_multiindex(f),
    )
end

function _as_fermion_field(f::Field{Mixed})::Field{Fermion}
    fam = FieldFamily{Fermion}(
        name(f),
        field_indices(f),
        FieldStatistics.Fermionic,
        is_self_conjugate(f),
        field_charge(field_family(f)),
    )
    return Field{Fermion}(
        fam,
        orientation(f),
        keldysh_index(f),
        position(f),
        regularisation(f),
        derivative_multiindex(f),
    )
end

########################
# Mixed Field Algebra
########################

is_exchange_sign_free(::Type{Mixed}) = false
function exchange_sign(::Type{Mixed}, a::Field{Mixed}, b::Field{Mixed})::Int8
    return (is_fermionic(a) && is_fermionic(b)) ? Int8(-1) : Int8(1)
end

@inline function has_duplicate_fermion(args::Vector{Field{Mixed}})::Bool
    @inbounds for i in 2:length(args)
        is_fermionic(args[i]) && isequal(args[i - 1], args[i]) && return true
    end
    return false
end

@inline function canonical_qmul(arg_c::C, args_nc::Vector{Field{Mixed}}) where {C<:Number}
    iszero(arg_c) && return QMul{C,Mixed}(zero(C), Field{Mixed}[], Val(:presorted))

    sign = canonicalize_fields!(args_nc)
    has_duplicate_fermion(args_nc) &&
        return QMul{C,Mixed}(zero(C), Field{Mixed}[], Val(:presorted))

    coeff = sign == 1 ? arg_c : -arg_c
    return QMul{C,Mixed}(coeff, args_nc, Val(:presorted))
end

# Noncommutative right-multiplication for Mixed (preserves fermionic ordering).
function Base.:*(a::QMul{C,Mixed}, b::Field{Mixed}) where {C<:Number}
    return canonical_qmul(a.arg_c, vcat(a.args_nc, Field{Mixed}[b]))
end
function Base.:*(a::QAdd{C,Mixed}, b::Field{Mixed}) where {C<:Number}
    return normalized_add(QMul{C,Mixed}[term * b for term in a.arguments])
end
function Base.:*(a::QAdd{C1,Mixed}, b::QMul{C2,Mixed}) where {C1<:Number,C2<:Number}
    C = promote_type(C1, C2)
    return normalized_add(QMul{C,Mixed}[term * b for term in a.arguments])
end

# Cross-statistics multiplication & addition: generate only the 6 distinct (S1 !== S2)
# pairs so same-statistics methods in `field_math.jl` are never shadowed or made ambiguous.
for (S1, S2) in (
    (Boson, Fermion),
    (Fermion, Boson),
    (Boson, Mixed),
    (Mixed, Boson),
    (Fermion, Mixed),
    (Mixed, Fermion),
)
    @eval begin
        function Base.:*(a::Field{$S1}, b::Field{$S2})
            return canonical_qmul(
                1, Field{Mixed}[promote_field(Mixed, a), promote_field(Mixed, b)]
            )
        end
        function Base.:*(a::Field{$S1}, b::QMul{C,$S2}) where {C<:Number}
            return promote_field(Mixed, a) * promote_qmul(C, Mixed, b)
        end
        function Base.:*(a::QMul{C,$S1}, b::Field{$S2}) where {C<:Number}
            return promote_qmul(C, Mixed, a) * promote_field(Mixed, b)
        end
        function Base.:*(a::QMul{C1,$S1}, b::QMul{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qmul(C1, Mixed, a) * promote_qmul(C2, Mixed, b)
        end
        function Base.:*(a::Field{$S1}, b::QAdd{C,$S2}) where {C<:Number}
            return promote_field(Mixed, a) * promote_qadd(C, Mixed, b)
        end
        function Base.:*(a::QAdd{C,$S1}, b::Field{$S2}) where {C<:Number}
            return promote_qadd(C, Mixed, a) * promote_field(Mixed, b)
        end
        function Base.:*(a::QMul{C1,$S1}, b::QAdd{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qmul(C1, Mixed, a) * promote_qadd(C2, Mixed, b)
        end
        function Base.:*(a::QAdd{C1,$S1}, b::QMul{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qadd(C1, Mixed, a) * promote_qmul(C2, Mixed, b)
        end
        function Base.:*(a::QAdd{C1,$S1}, b::QAdd{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qadd(C1, Mixed, a) * promote_qadd(C2, Mixed, b)
        end

        function Base.:+(a::Field{$S1}, b::Field{$S2})
            return promote_field(Mixed, a) + promote_field(Mixed, b)
        end
        function Base.:+(a::QMul{C,$S1}, b::Field{$S2}) where {C<:Number}
            return promote_qmul(C, Mixed, a) + promote_field(Mixed, b)
        end
        function Base.:+(a::Field{$S1}, b::QMul{C,$S2}) where {C<:Number}
            return promote_field(Mixed, a) + promote_qmul(C, Mixed, b)
        end
        function Base.:+(a::QMul{C1,$S1}, b::QMul{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qmul(C1, Mixed, a) + promote_qmul(C2, Mixed, b)
        end
        function Base.:+(a::QAdd{C,$S1}, b::Field{$S2}) where {C<:Number}
            return promote_qadd(C, Mixed, a) + promote_field(Mixed, b)
        end
        function Base.:+(a::Field{$S1}, b::QAdd{C,$S2}) where {C<:Number}
            return promote_field(Mixed, a) + promote_qadd(C, Mixed, b)
        end
        function Base.:+(a::QMul{C1,$S1}, b::QAdd{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qmul(C1, Mixed, a) + promote_qadd(C2, Mixed, b)
        end
        function Base.:+(a::QAdd{C1,$S1}, b::QMul{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qadd(C1, Mixed, a) + promote_qmul(C2, Mixed, b)
        end
        function Base.:+(a::QAdd{C1,$S1}, b::QAdd{C2,$S2}) where {C1<:Number,C2<:Number}
            return promote_qadd(C1, Mixed, a) + promote_qadd(C2, Mixed, b)
        end
    end
end

########################
# Mixed Contractions & Edges
########################

function pairing_sign(::Type{Mixed}, destroys::Vector{Field{Mixed}}, permutation)::Int8
    sign = Int8(1)
    n = length(permutation)
    @inbounds for i in 1:(n - 1)
        is_fermionic(destroys[i]) || continue
        for j in (i + 1):n
            is_fermionic(destroys[j]) || continue
            permutation[i] > permutation[j] && (sign = -sign)
        end
    end
    return sign
end

function Base.adjoint(c::Contraction{Mixed})
    if is_bosonic(c.out) || is_self_conjugate(c.out)
        return Contraction(bar(c.in)(position(c.out)), bar(c.out)(position(c.in)))
    else
        out_adj = reconstruct(
            bar(c.in)(position(c.out)); keldysh=fermionic_dual_index(keldysh_index(c.in))
        )
        in_adj = reconstruct(
            bar(c.out)(position(c.in)); keldysh=fermionic_dual_index(keldysh_index(c.out))
        )
        return Contraction(out_adj, in_adj)
    end
end

statistics(::InteractionLagrangian{C,S}) where {C,S} = S
statistics(::ChargedInteractionLagrangian{C,S}) where {C,S} = S

function _production_wick_pairings(
    args_nc::Vector{Field{Mixed}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
)
    return _wick_contraction_grouped(args_nc, E; regularise, _set_reg_to_zero, simplify)
end

function _direct_onepi_wick_pairings(
    args_nc::Vector{Field{Mixed}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
)
    pairings = _wick_contraction_grouped(args_nc, E; regularise, _set_reg_to_zero, simplify)
    filter!(entry -> is_irreducible(first(entry).contractions), pairings)
    return pairings
end

########################
# Mixed Target & Charge Accessors
########################

function field_charge(
    L::ChargedInteractionLagrangian{C,Mixed,N}, family::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion},N}
    return field_charge(L, promote_family(Mixed, family))
end

function target_family(
    L::InteractionLagrangian{C,Mixed}, target::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion}}
    return target_family(L, promote_family(Mixed, target))
end

function target_family(
    L::ChargedInteractionLagrangian{C,Mixed,N}, target::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion},N}
    return target_family(L, promote_family(Mixed, target))
end

function target_family(Ls::LagrangianSum{C,Mixed}, target::FieldFamily{Mixed}) where {C}
    for term in arguments(Ls)
        target in field_families(term) && return target
    end
    return throw(ArgumentError("target field family is not in the interaction"))
end

function target_family(
    Ls::LagrangianSum{C,Mixed}, target::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion}}
    return target_family(Ls, promote_family(Mixed, target))
end

########################
# Mixed DressedPropagator & SelfEnergy
########################

function propagator_fields(
    L::Union{InteractionLagrangian{C,Mixed},LagrangianSum{C,Mixed}}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics}
    family = target_family(L, target)::FieldFamily{Mixed}
    if is_bosonic(family)
        return family[Quantum], family[Classical]
    else
        return family[One], family[Two]
    end
end

function propagator_external_products(::Type{Mixed}, f1::Field{Mixed}, f2::Field{Mixed})
    if is_bosonic(f1)
        # f1 = Quantum, f2 = Classical
        return (
            f2(Out()) * bar(f2)(In()), f2(Out()) * bar(f1)(In()), f1(Out()) * bar(f2)(In())
        )
    elseif is_self_conjugate(f1)
        # Majorana: f1 = One, f2 = Two (symmetric Keldysh basis)
        return (f1(Out()) * f1(In()), f1(Out()) * f2(In()), f2(Out()) * f1(In()))
    else
        # Dirac: f1 = One, f2 = Two
        return (
            f1(Out()) * bar(f2)(In()), f1(Out()) * bar(f1)(In()), f2(Out()) * bar(f2)(In())
        )
    end
end

function DressedPropagator(
    L::InteractionLagrangian{C,Mixed},
    O::Int,
    E::Int=_infer_propagator_edges(L, O);
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number}
    isnothing(target) && throw(
        ArgumentError(
            "a mixed Boson-Fermion interaction requires an explicit `target` family"
        ),
    )
    fields = propagator_fields(L, target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Mixed, fields...)
    return _dressed_propagator(
        L,
        external_products,
        selected_target,
        O,
        E;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end
function DressedPropagator(
    L::InteractionLagrangian{C,Mixed}, ::Val{O}, ::Val{E}; kwargs...
) where {C<:Number,O,E}
    return DressedPropagator(L, Int(O), Int(E); kwargs...)
end
function DressedPropagator(
    L::InteractionLagrangian{C,Mixed}, ::Val{O}; kwargs...
) where {C<:Number,O}
    return DressedPropagator(L, Int(O); kwargs...)
end

function DressedPropagator(
    Ls::LagrangianSum{C,Mixed},
    O::Int,
    E::Union{Int,Nothing}=nothing;
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number}
    isnothing(target) && throw(
        ArgumentError(
            "a mixed Boson-Fermion interaction requires an explicit `target` family"
        ),
    )
    fields = propagator_fields(Ls, target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Mixed, fields...)
    return _dressed_propagator_sum(
        Ls,
        external_products,
        selected_target,
        O,
        E;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end
function DressedPropagator(
    Ls::LagrangianSum{C,Mixed}, ::Val{O}, ::Val{E}; kwargs...
) where {C<:Number,O,E}
    return DressedPropagator(Ls, Int(O), Int(E); kwargs...)
end
function DressedPropagator(
    Ls::LagrangianSum{C,Mixed}, ::Val{O}; kwargs...
) where {C<:Number,O}
    return DressedPropagator(Ls, Int(O); kwargs...)
end

########################
# Mixed 2PI Self-Energy
########################

function _twopi_derivative_factor(
    ::Type{Mixed}, target::FieldFamily{Mixed}, ::Type{C}
) where {C<:Number}
    return is_bosonic(target) ? convert(C, im) : convert(C, -im)
end

function twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed},
    target::FieldFamily{S};
    channel::Symbol=:normal,
    physical::Bool=false,
) where {C<:Number,S<:Union{Boson,Fermion}}
    return twopi_self_energy(Γ, promote_family(Mixed, target); channel, physical)
end

function nambu_twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed}, target::FieldFamily{S}; physical::Bool=false
) where {C<:Number,S<:Union{Boson,Fermion}}
    return nambu_twopi_self_energy(Γ, promote_family(Mixed, target); physical)
end

function SelfEnergy(
    Γ::TwoPIEffectiveAction{C,Mixed}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics}
    return physical_self_energy(twopi_self_energy(Γ, target))
end
