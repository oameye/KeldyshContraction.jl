# Mixed bosonic and fermionic Keldysh field algebra, Wick contractions, propagators,
# self-energies, and 2PI support.

########################
# Statistics Promotion
########################

function default_field_statistics(::Type{Mixed})
    return throw(
        ArgumentError(
            "individual field families must be declared as Boson or Fermion; Mixed is produced automatically by algebra promotion",
        ),
    )
end

promote_statistics(::Type{S}, ::Type{S}) where {S<:Statistics} = S
promote_statistics(::Type{<:Statistics}, ::Type{<:Statistics}) = Mixed

promote_family(::Type{S}, f::FieldFamily{S}) where {S<:Statistics} = f
function promote_family(::Type{Mixed}, f::FieldFamily{S}) where {S<:Statistics}
    return FieldFamily{Mixed}(f.name, f.indices, f.stats, f.self_conjugate)
end

promote_field(::Type{S}, f::Field{S}) where {S<:Statistics} = f
function promote_field(::Type{Mixed}, f::Field{S}) where {S<:Statistics}
    return Field{Mixed}(
        promote_family(Mixed, field_family(f)),
        orientation(f),
        keldysh_index(f),
        position(f),
        regularisation(f),
        derivative_multiindex(f),
    )
end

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
        name(f), field_indices(f), FieldStatistics.Bosonic, is_self_conjugate(f)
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
        name(f), field_indices(f), FieldStatistics.Fermionic, is_self_conjugate(f)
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

function contraction_compatible(::Type{Mixed}, out::Field{Mixed}, in::Field{Mixed})
    return same_field_family(out, in)
end

@inline function mixed_structural_zero(out::Field{Mixed}, in::Field{Mixed})::Bool
    if is_bosonic(out)
        return keldysh_index(out) === Quantum && keldysh_index(in) === Quantum
    elseif is_self_conjugate(out)
        return keldysh_index(out) === Two && keldysh_index(in) === Two
    else
        return keldysh_index(out) === Two && keldysh_index(in) === One
    end
end

function contraction_filter(v::Contraction{Mixed})
    out, in = v
    contraction_compatible(Mixed, out, in) || return false
    balanced_orientation(v) || return false
    is_physical_propagator(v) || return false
    return !mixed_structural_zero(out, in)
end

function propagator_checks(::Type{Mixed}, out::Field{Mixed}, in::Field{Mixed})::Nothing
    if !is_self_conjugate(out)
        @assert is_barred(in) "The incoming field must be barred"
        @assert is_unbarred(out) "The outgoing field must be unbarred"
    end
    @assert contraction_compatible(Mixed, out, in) "Contracted fields must belong to the same field family"

    v = Contraction(out, in)
    ps = position.(v)
    @assert !is_in(first(ps)) "The outgoing field cannot be at In()"
    @assert !is_out(last(ps)) "The incoming field cannot be at Out()"
    @assert !(has_in(ps) && has_out(ps)) "Cannot contract In() directly with Out()"
    @assert !mixed_structural_zero(out, in) "Structurally zero Keldysh propagator component"
    return nothing
end
propagator_checks(out::Field{Mixed}, in::Field{Mixed}) = propagator_checks(Mixed, out, in)

function propagator_type(
    ::Type{Mixed}, out::Field{Mixed}, in::Field{Mixed}
)::PropagatorType.T
    if is_bosonic(out)
        if keldysh_index(out) === Classical
            return if keldysh_index(in) === Classical
                PropagatorType.Keldysh
            else
                PropagatorType.Retarded
            end
        elseif keldysh_index(in) === Classical
            return PropagatorType.Advanced
        else
            throw(ArgumentError("the bosonic (Quantum, Quantum) propagator is zero"))
        end
    elseif is_self_conjugate(out)
        if keldysh_index(out) === One
            return if keldysh_index(in) === One
                PropagatorType.Keldysh
            else
                PropagatorType.Retarded
            end
        elseif keldysh_index(in) === One
            return PropagatorType.Advanced
        else
            throw(ArgumentError("the Majorana (Two, Two) propagator is zero"))
        end
    else
        if keldysh_index(out) === One
            return if keldysh_index(in) === One
                PropagatorType.Retarded
            else
                PropagatorType.Keldysh
            end
        elseif keldysh_index(in) === Two
            return PropagatorType.Advanced
        else
            throw(ArgumentError("the fermionic (Two, One) propagator is zero"))
        end
    end
end
propagator_type(out::Field{Mixed}, in::Field{Mixed}) = propagator_type(Mixed, out, in)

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
@inline function _propagator_color_type(c::Contraction{Mixed})
    return mixed_structural_zero(c.out, c.in) ? -1 : Int(propagator_type(c...))
end

statistics(::InteractionLagrangian{C,S}) where {C,S} = S
statistics(::ChargedInteractionLagrangian{C,S}) where {C,S} = S

function _production_wick_pairings(
    args_nc::Vector{Field{Mixed}},
    ::Val{E},
    ::Val{E2};
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
) where {E,E2}
    return _wick_contraction(
        args_nc, Val(E), Val(E2); regularise, _set_reg_to_zero, simplify
    )
end

function _direct_onepi_wick_pairings(
    args_nc::Vector{Field{Mixed}},
    ::Val{E},
    ::Val{E2};
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
) where {E,E2}
    pairings = _wick_contraction(
        args_nc, Val(E), Val(E2); regularise, _set_reg_to_zero, simplify
    )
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

function structural_zero(
    ::Type{Mixed}, ::Type{Diagrams{C,Mixed,E1,E2}}
) where {C<:Number,E1,E2}
    return Diagrams{C,Mixed,E1,E2}()
end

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
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=false,
    kwargs...,
) where {C<:Number,O,E}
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
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end

function DressedPropagator(
    Ls::LagrangianSum{C,Mixed},
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=false,
    kwargs...,
) where {C<:Number,O,E}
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
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end

function matrix(G::DressedPropagator{C,Mixed,O,E1,E2}) where {C<:Number,O,E1,E2}
    D = Diagrams{C,Mixed,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    if is_bosonic(G.target) || is_self_conjugate(G.target)
        result[1, 1] = G.keldysh
        result[1, 2] = G.retarded
        result[2, 1] = G.advanced
        result[2, 2] = structural_zero(Mixed, D)
    else
        result[1, 1] = G.retarded
        result[1, 2] = G.keldysh
        result[2, 1] = structural_zero(Mixed, D)
        result[2, 2] = G.advanced
    end
    return result
end

function self_energy_type(::Type{Mixed}, dict::SmallCollections.SmallDict)
    return self_energy_type(Boson, dict)
end

function _self_energy(
    G::DressedPropagator{C,Mixed,O,E1,E2}, keep::F
) where {C<:Number,O,E1,E2,F}
    SE = E1 - 2
    ST = max_edges(O)
    D = Diagrams{C,Mixed,SE,ST}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    construct_self_energy!(self_energy, G.keldysh, keep)

    _simplify_prefactors!(self_energy[PropagatorType.Keldysh])
    _simplify_prefactors!(self_energy[PropagatorType.Retarded])
    _simplify_prefactors!(self_energy[PropagatorType.Advanced])
    return SelfEnergy{C,Mixed,O,SE,ST}(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        G.parameter,
        G.target,
    )
end

function _self_energy(G::DressedPropagator{C,Mixed}) where {C<:Number}
    return _self_energy(G, is_irreducible)
end

function matrix(Σ::SelfEnergy{C,Mixed,O,E1,E2}) where {C<:Number,O,E1,E2}
    D = Diagrams{C,Mixed,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    if is_bosonic(Σ.target) || is_self_conjugate(Σ.target)
        result[1, 1] = structural_zero(Mixed, D)
        result[1, 2] = Σ.advanced
        result[2, 1] = Σ.retarded
        result[2, 2] = Σ.keldysh
    else
        result[1, 1] = Σ.retarded
        result[1, 2] = Σ.keldysh
        result[2, 1] = structural_zero(Mixed, D)
        result[2, 2] = Σ.advanced
    end
    return result
end

########################
# Mixed 2PI Self-Energy
########################

function _twopi_derivative_factor(
    ::Type{Mixed}, target::FieldFamily{Mixed}, ::Type{C}
) where {C<:Number}
    return is_bosonic(target) ? convert(C, im) : convert(C, -im)
end

function _twopi_physical_component_fermion(
    row::KeldyshIndex.T, column::KeldyshIndex.T
)::UInt8
    if row === Two && column === One
        return 0x00
    elseif row === One && column === One
        return 0x01
    elseif row === Two && column === Two
        return 0x02
    elseif row === One && column === Two
        return 0x03
    end
    return error("unknown fermionic Keldysh self-energy component")
end

function _twopi_physical_component_majorana(
    row::KeldyshIndex.T, column::KeldyshIndex.T
)::UInt8
    if row === One && column === One
        return 0x00
    elseif row === Two && column === One
        return 0x01
    elseif row === One && column === Two
        return 0x02
    elseif row === Two && column === Two
        return 0x03
    end
    return error("unknown Majorana Keldysh self-energy component")
end

function twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed,O,E,E2},
    target::FieldFamily{S};
    channel::Symbol=:normal,
    physical::Bool=false,
) where {C<:Number,S<:Union{Boson,Fermion},O,E,E2}
    return twopi_self_energy(Γ, promote_family(Mixed, target); channel, physical)
end

function nambu_twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed,O,E,E2}, target::FieldFamily{S}; physical::Bool=false
) where {C<:Number,S<:Union{Boson,Fermion},O,E,E2}
    return nambu_twopi_self_energy(Γ, promote_family(Mixed, target); physical)
end

function physical_self_energy(
    Σ::TwoPISelfEnergyFunctional{C,Mixed,O,E,E2}
) where {C<:Number,O,E,E2}
    D = Diagrams{C,Mixed,E,E2}
    components = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))

    bosonic_target = is_bosonic(target_family(Σ))
    majorana_target = !bosonic_target && is_self_conjugate(target_family(Σ))
    for (formal_diagram, coefficient) in Σ
        component = if bosonic_target
            _twopi_physical_component(formal_diagram.row, formal_diagram.column)
        elseif majorana_target
            _twopi_physical_component_majorana(formal_diagram.row, formal_diagram.column)
        else
            _twopi_physical_component_fermion(formal_diagram.row, formal_diagram.column)
        end
        iszero(component) && continue
        internal = formal_diagram.contractions
        _twopi_internal_is_physical(internal) || continue
        E > 0 || throw(ArgumentError("cannot project a zero-line 2PI self-energy diagram"))
        diagram = Diagram(collect(internal), Val(E), Val(E2))
        if component == 0x01
            push!(components[PropagatorType.Retarded], diagram, coefficient)
        elseif component == 0x02
            push!(components[PropagatorType.Advanced], diagram, coefficient)
        else
            push!(components[PropagatorType.Keldysh], diagram, coefficient)
        end
    end

    _simplify_prefactors!(components[PropagatorType.Keldysh])
    _simplify_prefactors!(components[PropagatorType.Retarded])
    _simplify_prefactors!(components[PropagatorType.Advanced])
    return SelfEnergy{C,Mixed,O,E,E2}(
        components[PropagatorType.Keldysh],
        components[PropagatorType.Retarded],
        components[PropagatorType.Advanced],
        parameters(Σ),
        target_family(Σ),
    )
end

function SelfEnergy(
    Γ::TwoPIEffectiveAction{C,Mixed,O,E,E2}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics,O,E,E2}
    return physical_self_energy(twopi_self_energy(Γ, target))
end
