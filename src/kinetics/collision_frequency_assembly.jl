"""
Physical regular collision sector after exact canonical frequency reduction.

Topology is deliberately absent from this identity. Terms with the same perturbation parameter,
momentum basis, external momentum, derivative kinematics, and canonical shell/PV support share one
statistical polynomial and can therefore cancel across diagram labels.
"""
const ReducedCollisionSector{S} = PhaseSpaceSector{S,FrequencySupport{S},:reduced}
function ReducedCollisionSector(
    parameter::ParameterMonomial,
    basis::MomentumBasis,
    external_momentum::MomentumVariable,
    kinematic::MomentumPolynomial{ComplexRationals},
    support::FrequencySupport{S},
) where {S<:Statistics}
    return ReducedCollisionSector{S}(
        parameter, basis, external_momentum, kinematic, support
    )
end

"""
Complete collision-level result after canonical Trotter/frequency reduction and boundary lowering.

`regular` contains only finite shell/PV support that can be projected to occupation variables.
`blocked` keeps genuine causal-frequency blockers unchanged, and `unresolved` keeps shifted states
that did not admit a structural local equal-time reduction. No finite-width or pinch prescription
is introduced here.
"""
const ReducedFrequencyCollision{C,S,G,Ctx} = RegularBlockedKernel{
    ReducedCollisionSector{S},
    StatisticalPolynomial{C,S},
    Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}},
    Vector{TrotterFrequencyState{C,S}},
    S,
    G,
    Ctx,
    :reduced_collision,
}

reduced_regular_terms(collision::ReducedFrequencyCollision) = collision.regular
reduced_blocked_terms(collision::ReducedFrequencyCollision) = collision.blocked
reduced_trotter_terms(collision::ReducedFrequencyCollision) = collision.unresolved

"""
    resolved_only(x)

Explicitly opt in to dropping unresolved/blocked branches from a frequency-reduced or
finite-width collision object, retaining only the analytically resolved sectors.
"""
function resolved_only(
    result::ReducedFrequencyCollision{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return ReducedFrequencyCollision{C,S,G,Ctx}(
        copy(result.regular),
        Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}}(),
        TrotterFrequencyState{C,S}[],
        result.order,
        result.target,
        result.parameter,
        result.context,
    )
end

function _empty_frequency_support(::Type{S}) where {S<:Statistics}
    return FrequencySupport(EnergyShell{S}[], PrincipalValueSupport{S}[])
end

function _reduced_collision_sector(
    sector::CanonicalFrequencySector{S}, support::FrequencySupport{S}
) where {S<:Statistics}
    return ReducedCollisionSector{S}(
        sector.parameter, sector.basis, sector.external_momentum, sector.kinematic, support
    )
end

function _push_reduced_polynomial!(
    terms::Dict{K,StatisticalPolynomial{C,S}},
    key::K,
    monomial::StatisticalMonomial{S},
    coefficient::C,
) where {K,C<:Number,S<:Statistics}
    iszero(coefficient) && return terms
    contribution = StatisticalPolynomial{C,S}([monomial => coefficient])
    if haskey(terms, key)
        combined = terms[key] + contribution
        if iszero(combined)
            delete!(terms, key)
        else
            terms[key] = combined
        end
    else
        terms[key] = contribution
    end
    return terms
end

function _push_frequency_support_coefficient!(
    out::Dict{FrequencySupport{S},C}, support::FrequencySupport{S}, coefficient::C
) where {C<:Number,S<:Statistics}
    iszero(coefficient) && return out
    combined = get(out, support, zero(C)) + coefficient
    if iszero(combined)
        delete!(out, support)
    else
        out[support] = combined
    end
    return out
end

function _append_pv_branch!(
    next_states::Vector{Tuple{Vector{EnergyShell{S}},Vector{PrincipalValueSupport{S}},C}},
    shells::Vector{EnergyShell{S}},
    principal_values::Vector{PrincipalValueSupport{S}},
    coefficient::C,
    denominator::CausalFrequencyDenominator{S},
) where {C<:Number,S<:Statistics}
    pv, factor = principal_value_support(denominator.energy)
    values = copy(principal_values)
    push!(values, pv)
    push!(next_states, (copy(shells), values, coefficient * convert(C, factor)))
    return next_states
end

function _append_shell_branch!(
    next_states::Vector{Tuple{Vector{EnergyShell{S}},Vector{PrincipalValueSupport{S}},C}},
    shells::Vector{EnergyShell{S}},
    principal_values::Vector{PrincipalValueSupport{S}},
    coefficient::C,
    denominator::CausalFrequencyDenominator{S},
) where {C<:Number,S<:Statistics}
    shell, factor = energy_shell(denominator.energy)
    values = copy(shells)
    push!(values, shell)
    prescription_sign = denominator.infinitesimal > 0 ? one(C) : -one(C)
    shell_coefficient = -convert(C, im) * prescription_sign / 2
    push!(
        next_states,
        (
            values,
            copy(principal_values),
            coefficient * shell_coefficient * convert(C, factor),
        ),
    )
    return next_states
end

function _lower_causal_frequency_term(
    term::CausalFrequencyTerm{C,S}
) where {C<:Number,S<:Statistics}
    D = promote_type(C, ComplexRationals)
    State = Tuple{Vector{EnergyShell{S}},Vector{PrincipalValueSupport{S}},D}
    states = State[(
        EnergyShell{S}[], PrincipalValueSupport{S}[], convert(D, term.coefficient)
    )]

    for denominator in term.denominators
        all(iszero, denominator.loop_coefficients) ||
            throw(ArgumentError("causal term still depends on loop frequencies"))
        iszero(denominator.energy) && throw(
            ArgumentError(
                "zero causal energy denominator requires singular-support handling"
            ),
        )

        next_states = State[]
        sizehint!(next_states, (iszero(denominator.infinitesimal) ? 1 : 2) * length(states))
        for (shells, principal_values, coefficient) in states
            _append_pv_branch!(
                next_states, shells, principal_values, coefficient, denominator
            )
            if !iszero(denominator.infinitesimal)
                _append_shell_branch!(
                    next_states, shells, principal_values, coefficient, denominator
                )
            end
        end
        states = next_states
    end

    out = Dict{FrequencySupport{S},D}()
    for (shells, principal_values, coefficient) in states
        _push_frequency_support_coefficient!(
            out, FrequencySupport(shells, principal_values), coefficient
        )
    end
    return out
end

function _lower_causal_frequency_expression(
    expression::CausalFrequencyExpression{C,S}
) where {C<:Number,S<:Statistics}
    D = promote_type(C, ComplexRationals)
    out = Dict{FrequencySupport{S},D}()
    for term in causal_frequency_terms(expression)
        lowered = _lower_causal_frequency_term(term)
        for (support, coefficient) in lowered
            _push_frequency_support_coefficient!(out, support, coefficient)
        end
    end
    return out
end

function has_singular_support_pinch(
    support::FrequencySupport{S}
)::Bool where {S<:Statistics}
    # Collinear δ(Δε) * PV(1/Δε) is a singular distribution product (causal pinch),
    # as is any duplicate energy shell δ(Δε)^2.
    shells = support.shells
    pvs = support.principal_values
    for i in eachindex(shells)
        ei = shells[i].energy
        for j in (i + 1):length(shells)
            isequal(ei, shells[j].energy) && return true
        end
        for pv in pvs
            isequal(ei, pv.energy) && return true
        end
    end
    return false
end

"""
    reduce_frequencies(collision)

Compile one complete canonical collision through the certified Trotter/frequency reducer.
Scalar constants become regular contributions with empty frequency support. Terminal finite
causal boundary expressions are lowered to exact shell/PV support only after all
frequency-stage joins and canonical cancellations have occurred. Typed pinch/deferred branches
remain explicit and are never assigned a finite strict-quasiparticle value.
"""
function reduce_frequencies(
    collision::CanonicalFrequencyCollision{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    D = promote_type(C, ComplexRationals)
    regular = Dict{ReducedCollisionSector{S},StatisticalPolynomial{D,S}}()
    reduced = reduce_canonical_trotter_frequencies(collision)
    blocked = copy(blocked_trotter_contributions(reduced))

    empty_support = _empty_frequency_support(S)
    for (sector, coefficient) in canonical_trotter_constants(reduced)
        key = _reduced_collision_sector(sector, empty_support)
        _push_reduced_polynomial!(
            regular, key, statistical_monomial(sector), convert(D, coefficient)
        )
    end

    for (sector, expression) in canonical_trotter_boundary_expressions(reduced)
        lowered = _lower_causal_frequency_expression(expression)
        for (support, coefficient) in lowered
            iszero(coefficient) && continue
            if has_singular_support_pinch(support)
                gkey = TrotterFrequencyGroupKey{S}(sector, Int[])
                if !haskey(blocked, gkey)
                    blocked[gkey] = TrotterFrequencyBlockedContribution{D,S}(
                        gkey,
                        expression,
                        CausalFrequencyPinch,
                        0,
                        AffineSingularSupport{S}[],
                    )
                end
                continue
            end
            key = _reduced_collision_sector(sector, support)
            _push_reduced_polynomial!(
                regular, key, statistical_monomial(sector), convert(D, coefficient)
            )
        end
    end

    return ReducedFrequencyCollision{D,S,G,Ctx}(
        regular,
        blocked,
        copy(unresolved_trotter_states(reduced)),
        collision.order,
        target_family(collision),
        parameters(collision),
        wigner_context(collision),
    )
end

function reduce_frequencies(collision::SpectralDispersiveCollision)
    return reduce_frequencies(canonical_frequency_collision(collision))
end

"""
Regular strict-QP expression after exact `F -> n` substitution.

`collision_normalized` records whether the collision-specific factor `C_n = σ I_package/2`
was applied. Public [`reduce_occupations`](@ref) sets `collision_normalized = true`;
non-collision observables such as `spectral_self_energy_kernel` set
`collision_normalized = false`, and [`collision_kernel`](@ref) rejects unnormalized expressions.
"""
struct OccupationReducedExpression{C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    terms::Dict{ReducedCollisionSector{S},OccupationPolynomial{C,S}}
    order::Int
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
    collision_normalized::Bool
end

function OccupationReducedExpression{C,S,G,Ctx}(
    terms::Dict{ReducedCollisionSector{S},OccupationPolynomial{C,S}},
    order::Int,
    target::FieldFamily{S},
    parameter::ParameterMonomial,
    context::Ctx,
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return OccupationReducedExpression{C,S,G,Ctx}(
        terms, order, target, parameter, context, true
    )
end

order(expression::OccupationReducedExpression) = expression.order
statistics(::OccupationReducedExpression{C,S}) where {C,S} = S
target_family(expression::OccupationReducedExpression) = expression.target
parameters(expression::OccupationReducedExpression) = expression.parameter
gradient_order(::OccupationReducedExpression{C,S,G}) where {C,S,G} = Val(G)
wigner_context(expression::OccupationReducedExpression) = expression.context
occupation_reduced_terms(expression::OccupationReducedExpression) = expression.terms
Base.length(expression::OccupationReducedExpression) = length(expression.terms)
Base.isempty(expression::OccupationReducedExpression) = isempty(expression.terms)
Base.pairs(expression::OccupationReducedExpression) = pairs(expression.terms)
Base.iterate(expression::OccupationReducedExpression) = iterate(expression.terms)
function Base.iterate(expression::OccupationReducedExpression, state)
    return iterate(expression.terms, state)
end

function Base.isequal(
    a::OccupationReducedExpression{C1,S,G1,Ctx1},
    b::OccupationReducedExpression{C2,S,G2,Ctx2},
) where {C1,C2,S,G1,G2,Ctx1,Ctx2}
    return a.order == b.order &&
           G1 == G2 &&
           a.collision_normalized == b.collision_normalized &&
           isequal(a.terms, b.terms) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::OccupationReducedExpression{C1,S}, b::OccupationReducedExpression{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(e::OccupationReducedExpression{C,S,G}, h::UInt) where {C,S,G}
    return hash(
        OccupationReducedExpression,
        hash(
            (e.order, G, e.collision_normalized, e.terms, e.target, e.parameter, e.context),
            h,
        ),
    )
end

function _occupation_reduced_expression(
    collision::ReducedFrequencyCollision{C,S,G,Ctx},
    lower::F;
    collision_normalized::Bool=true,
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,F}
    D = promote_type(C, Rational{Int})
    terms = Dict{ReducedCollisionSector{S},OccupationPolynomial{D,S}}()
    for (sector, statistical) in collision.regular
        occupation = lower(statistical)
        iszero(occupation) || (terms[sector] = occupation)
    end
    return OccupationReducedExpression{D,S,G,Ctx}(
        terms,
        collision.order,
        target_family(collision),
        parameters(collision),
        wigner_context(collision),
        collision_normalized,
    )
end

"""
    reduce_occupations(collision)

Project only the finite regular branch to occupation variables using `F_S = 1 + 2σ_S n_S` and
`C_n = σ_S I_package/2`. Typed causal blockers and unresolved Trotter states remain in the input
`ReducedFrequencyCollision` and are deliberately absent from this regular occupation expression.
"""
function reduce_occupations(collision::ReducedFrequencyCollision)
    target = target_family(collision)
    return _occupation_reduced_expression(
        collision, statistical -> occupation_collision_polynomial(statistical, target)
    )
end
