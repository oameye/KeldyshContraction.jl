"""
Explicit occupation-channel response of a Lorentzian spectral model.

Each entry maps one kinetic variation channel `δn_a` to the line-resolved first variation
`(δE, δΓ, δZ)` of the supplied spectral model. An omitted occupation channel means that the
spectral model has no response in that channel. For every channel that is supplied, the
`LorentzianSpectralModelVariation` must still contain explicit variations, including explicit
zeros, for every spectral line required by a resolved finite-width term.
"""
struct OccupationSpectralResponse{V<:Real,S<:Statistics}
    terms::Vector{Pair{OccupationAtom{S},LorentzianSpectralModelVariation{V,S}}}

    function OccupationSpectralResponse{V,S}(
        terms::Vector{Pair{OccupationAtom{S},LorentzianSpectralModelVariation{V,S}}},
        ::Val{:raw},
    ) where {V<:Real,S<:Statistics}
        return new{V,S}(terms)
    end
end

function OccupationSpectralResponse{V,S}(
    terms::Vector{Pair{OccupationAtom{S},LorentzianSpectralModelVariation{V,S}}}
) where {V<:Real,S<:Statistics}
    ordered = sort(copy(terms); by=first)
    for index in 2:length(ordered)
        isequal(first(ordered[index - 1]), first(ordered[index])) && throw(
            ArgumentError(
                "spectral occupation response contains a duplicate variation channel"
            ),
        )
    end
    return OccupationSpectralResponse{V,S}(ordered, Val(:raw))
end

function OccupationSpectralResponse(
    terms::AbstractDict{OccupationAtom{S},LorentzianSpectralModelVariation{V,S}}
) where {V<:Real,S<:Statistics}
    return OccupationSpectralResponse{V,S}(collect(terms))
end

Base.length(response::OccupationSpectralResponse) = length(response.terms)
Base.isempty(response::OccupationSpectralResponse) = isempty(response.terms)
Base.iterate(response::OccupationSpectralResponse) = iterate(response.terms)
function Base.iterate(response::OccupationSpectralResponse, state)
    return iterate(response.terms, state)
end
function Base.eltype(::Type{OccupationSpectralResponse{V,S}}) where {V,S}
    return Pair{OccupationAtom{S},LorentzianSpectralModelVariation{V,S}}
end
Base.IteratorSize(::Type{<:OccupationSpectralResponse}) = Base.HasLength()

"""Return the explicit occupation-channel to spectral-model-variation mapping."""
spectral_occupation_response_terms(response::OccupationSpectralResponse) = response.terms

function _finite_width_weight(
    term::FiniteWidthFrequencyTerm{S},
    model::LorentzianSpectralModel{M,S},
    ω_external::A,
    ::Type{D},
)::D where {S<:Statistics,M<:Real,A<:Real,D<:Number}
    kind = finite_width_reduction_kind(term)
    if kind === FiniteWidthFactorized
        return convert(
            D, evaluate_spectral_weight(finite_width_spectral_reduction(term), model)
        )
    elseif kind === FiniteWidthConvolution
        return convert(
            D,
            evaluate_spectral_convolution(
                finite_width_convolution_reduction(term), model, ω_external
            ),
        )
    end
    return throw(ArgumentError("unsupported finite-width term has no spectral weight"))
end

function _finite_width_weight_variation(
    term::FiniteWidthFrequencyTerm{S},
    model::LorentzianSpectralModel{M,S},
    variation::LorentzianSpectralModelVariation{V,S},
    ω_external::A,
    ::Type{D},
)::D where {S<:Statistics,M<:Real,V<:Real,A<:Real,D<:Number}
    kind = finite_width_reduction_kind(term)
    if kind === FiniteWidthFactorized
        return convert(
            D,
            evaluate_spectral_weight_variation(
                finite_width_spectral_reduction(term), model, variation
            ),
        )
    elseif kind === FiniteWidthConvolution
        return convert(
            D,
            evaluate_spectral_convolution_variation(
                finite_width_convolution_reduction(term), model, variation, ω_external
            ),
        )
    end
    return throw(
        ArgumentError("unsupported finite-width term has no spectral-weight variation")
    )
end

function _scale_background_linearization(
    linearization::BackgroundOccupationLinearization{C,S}, scale::A, ::Type{D}
) where {C<:Number,A<:Number,D<:Number,S<:Statistics}
    factor = convert(D, scale)
    return BackgroundOccupationLinearization{D,S}([
        atom => factor * convert(D, coefficient) for (atom, coefficient) in linearization
    ])
end

function _combine_background_linearizations(
    first_linearization::BackgroundOccupationLinearization{A,S},
    second_linearization::BackgroundOccupationLinearization{B,S},
    ::Type{D},
) where {A<:Number,B<:Number,D<:Number,S<:Statistics}
    terms = Pair{OccupationAtom{S},D}[]
    sizehint!(terms, length(first_linearization) + length(second_linearization))
    for (atom, coefficient) in first_linearization
        push!(terms, atom => convert(D, coefficient))
    end
    for (atom, coefficient) in second_linearization
        push!(terms, atom => convert(D, coefficient))
    end
    return BackgroundOccupationLinearization{D,S}(terms)
end

function _push_background_linearization!(
    out::Dict{FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}},
    term::FiniteWidthFrequencyTerm{S,E1,E2},
    linearization::BackgroundOccupationLinearization{D,S},
    ::Type{D},
) where {D<:Number,S<:Statistics,E1,E2}
    iszero(linearization) && return out
    if haskey(out, term)
        combined = _combine_background_linearizations(out[term], linearization, D)
        if iszero(combined)
            delete!(out, term)
        else
            out[term] = combined
        end
    else
        out[term] = linearization
    end
    return out
end

"""
Self-consistent finite-width collision response around a supplied occupation background.

Parameterized by `Mode` (`:fixed_frequency` for [`FiniteWidthCollisionLinearization`](@ref)
and `:external_spectral` for [`ExternalSpectralCollisionLinearization`](@ref)). For every
analytically resolved finite-width term, the response is retained in three inspectable forms:
the fixed-model occupation response (`occupation`), the spectral-data response (`spectral`),
and their exact product-rule sum (`terms`). Unsupported affine sectors remain explicit and
are not assigned a response value.
"""
struct FiniteWidthLinearization{
    C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,Mode
}
    terms::Dict{FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{C,S}}
    occupation::Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{C,S}
    }
    spectral::Dict{FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{C,S}}
    unsupported_offset::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    unsupported_distribution::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

"""
Self-consistent finite-width collision response evaluated at a fixed microscopic external
frequency. Distinct concrete alias of `FiniteWidthLinearization` with `Mode = :fixed_frequency`.
"""
const FiniteWidthCollisionLinearization{C,S,O,E1,E2,G,Ctx} = FiniteWidthLinearization{
    C,S,O,E1,E2,G,Ctx,:fixed_frequency
}

"""
Self-consistent collision response after integrating the microscopic external spectral line.
Distinct concrete alias of `FiniteWidthLinearization` with `Mode = :external_spectral`.
"""
const ExternalSpectralCollisionLinearization{C,S,O,E1,E2,G,Ctx} = FiniteWidthLinearization{
    C,S,O,E1,E2,G,Ctx,:external_spectral
}

order(::FiniteWidthLinearization{C,S,O}) where {C,S,O} = O
statistics(::FiniteWidthLinearization{C,S}) where {C,S} = S
parameters(response::FiniteWidthLinearization) = response.parameter
target_family(response::FiniteWidthLinearization) = response.target
function gradient_order(::FiniteWidthLinearization{C,S,O,E1,E2,G}) where {C,S,O,E1,E2,G}
    return Val(G)
end
wigner_context(response::FiniteWidthLinearization) = response.context

"""Return the complete resolved finite-width collision linear-response terms."""
finite_width_linearized_terms(response::FiniteWidthCollisionLinearization) = response.terms

"""Return the fixed-spectral occupation-response contribution terms."""
function finite_width_occupation_response_terms(response::FiniteWidthCollisionLinearization)
    return response.occupation
end

"""Return the spectral-data response contribution terms."""
function finite_width_spectral_response_terms(response::FiniteWidthCollisionLinearization)
    return response.spectral
end
function finite_width_unsupported_offset_terms(response::FiniteWidthLinearization)
    return response.unsupported_offset
end
function finite_width_unsupported_distribution_terms(response::FiniteWidthLinearization)
    return response.unsupported_distribution
end

function Base.isempty(response::FiniteWidthLinearization)
    return isempty(response.terms) &&
           isempty(response.unsupported_offset) &&
           isempty(response.unsupported_distribution)
end
Base.length(response::FiniteWidthLinearization) = length(response.terms)
Base.pairs(response::FiniteWidthLinearization) = pairs(response.terms)
Base.iterate(response::FiniteWidthLinearization) = iterate(response.terms)
Base.iterate(response::FiniteWidthLinearization, state) = iterate(response.terms, state)

function resolved_only(
    response::FiniteWidthLinearization{C,S,O,E1,E2,G,Ctx,Mode}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,Mode}
    return FiniteWidthLinearization{C,S,O,E1,E2,G,Ctx,Mode}(
        copy(response.terms),
        copy(response.occupation),
        copy(response.spectral),
        Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}(),
        Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}(),
        response.target,
        response.parameter,
        response.context,
    )
end

function Base.isequal(
    a::FiniteWidthLinearization{C1,S,O1,E1a,E2a,G1,Ctx1,M1},
    b::FiniteWidthLinearization{C2,S,O2,E1b,E2b,G2,Ctx2,M2},
) where {C1,C2,S,O1,O2,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2,M1,M2}
    return M1 === M2 &&
           O1 == O2 &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.occupation, b.occupation) &&
           isequal(a.spectral, b.spectral) &&
           isequal(a.unsupported_offset, b.unsupported_offset) &&
           isequal(a.unsupported_distribution, b.unsupported_distribution) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::FiniteWidthLinearization{C1,S}, b::FiniteWidthLinearization{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    r::FiniteWidthLinearization{C,S,O,E1,E2,G,Ctx,Mode}, h::UInt
) where {C,S,O,E1,E2,G,Ctx,Mode}
    return hash(
        FiniteWidthLinearization,
        hash(
            (
                Mode,
                O,
                G,
                r.terms,
                r.occupation,
                r.spectral,
                r.unsupported_offset,
                r.unsupported_distribution,
                r.target,
                r.parameter,
                r.context,
            ),
            h,
        ),
    )
end

function _append_finite_width_linearization_component!(
    combined::Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    },
    occupation_response::Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    },
    spectral_response::Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    },
    unsupported::Dict{FiniteWidthFrequencyTerm{S,E1,E2},D},
    expression::FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx},
    target::FieldFamily{S},
    background::PointwiseOccupationBackground{B},
    response::OccupationSpectralResponse{R,S},
    include_external::Bool,
    weight_fn::FW,
    variation_fn::FV,
    ::Type{D},
) where {
    C<:Number,
    S<:Statistics,
    E1,
    E2,
    G,
    Ctx<:AbstractWignerContext,
    B<:Number,
    R<:Real,
    FW,
    FV,
    D<:Number,
}
    for (term, coefficient) in expression
        if finite_width_reduction_kind(term) === FiniteWidthUnsupported
            unsupported[term] = convert(D, coefficient)
            continue
        end

        polynomial = _finite_width_occupation_polynomial(
            term, coefficient, target, include_external
        )
        weight = weight_fn(term)
        linearization = evaluate_occupation_linearization(
            occupation_linearization(polynomial), background
        )
        occupation_part = _scale_background_linearization(linearization, weight, D)

        background_polynomial = convert(
            D, evaluate_occupation_polynomial(polynomial, background)
        )
        spectral_terms = Pair{OccupationAtom{S},D}[]
        sizehint!(spectral_terms, length(response))
        for (atom, variation) in response
            δweight = variation_fn(term, variation)
            push!(spectral_terms, atom => background_polynomial * convert(D, δweight))
        end
        spectral_part = BackgroundOccupationLinearization{D,S}(spectral_terms)
        combined_part = _combine_background_linearizations(
            occupation_part, spectral_part, D
        )

        _push_background_linearization!(occupation_response, term, occupation_part, D)
        _push_background_linearization!(spectral_response, term, spectral_part, D)
        _push_background_linearization!(combined, term, combined_part, D)
    end
    return nothing
end

function _assemble_finite_width_linearization(
    collision::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx},
    background::PointwiseOccupationBackground{B},
    response::OccupationSpectralResponse{R,S},
    weight_fn::FW,
    variation_fn::FV,
    ::Type{D},
) where {
    C<:Number,
    S<:Statistics,
    O,
    E1,
    E2,
    G,
    Ctx<:AbstractWignerContext,
    B<:Number,
    R<:Real,
    FW,
    FV,
    D<:Number,
}
    combined = Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    }()
    occupation_response = Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    }()
    spectral_response = Dict{
        FiniteWidthFrequencyTerm{S,E1,E2},BackgroundOccupationLinearization{D,S}
    }()
    unsupported_offset = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    unsupported_distribution = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    target = target_family(collision)

    _append_finite_width_linearization_component!(
        combined,
        occupation_response,
        spectral_response,
        unsupported_offset,
        collision_offset(collision),
        target,
        background,
        response,
        false,
        weight_fn,
        variation_fn,
        D,
    )
    _append_finite_width_linearization_component!(
        combined,
        occupation_response,
        spectral_response,
        unsupported_distribution,
        collision_distribution_coefficient(collision),
        target,
        background,
        response,
        true,
        weight_fn,
        variation_fn,
        D,
    )
    return (
        combined,
        occupation_response,
        spectral_response,
        unsupported_offset,
        unsupported_distribution,
    )
end

"""
    linearize_finite_width_collision(collision, model, background, spectral_response, ω_external)

Construct the self-consistent finite-width collision Fréchet derivative around `background`.
The fixed-spectral-model occupation derivative and the explicitly supplied spectral-model response
are composed exactly by the product rule.

The spectral response is supplied per occupation variation channel. For a supplied channel, every
spectral line required by a resolved term must have an explicit `(δE, δΓ, δZ)`, including zeros;
missing line data remain an error. The microscopic `ω_external` is held fixed and is not a
collective center-time response frequency. In particular, if `ω_external` is chosen on shell,
`ω_external = E_k[n̄]`, the response of that choice is not included: the external energy shift
`δE_k` is dropped, and only the internal line data `(δE, δΓ, δZ)` respond. This operation performs no loop-momentum integration,
trap closure, moment projection, or Chapman--Enskog approximation.
"""
function linearize_finite_width_collision(
    collision::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground{B},
    response::OccupationSpectralResponse{R,S},
    ω_external::A,
) where {
    C<:Number,
    S<:Statistics,
    O,
    E1,
    E2,
    G,
    Ctx<:AbstractWignerContext,
    M<:Real,
    B<:Number,
    R<:Real,
    A<:Real,
}
    D = promote_type(
        C, typeof(one(M) / one(M)), B, R, typeof(one(A) / one(A)), Rational{Int}
    )
    combined, occupation_response, spectral_response, unsupported_offset, unsupported_distribution = _assemble_finite_width_linearization(
        collision,
        background,
        response,
        term -> _finite_width_weight(term, model, ω_external, D),
        (term, variation) ->
            _finite_width_weight_variation(term, model, variation, ω_external, D),
        D,
    )
    return FiniteWidthCollisionLinearization{D,S,O,E1,E2,G,Ctx}(
        combined,
        occupation_response,
        spectral_response,
        unsupported_offset,
        unsupported_distribution,
        target_family(collision),
        parameters(collision),
        wigner_context(collision),
    )
end

function _finite_width_external_spectral_line(
    term::FiniteWidthFrequencyTerm{S}, target::FieldFamily{S}
) where {S<:Statistics}
    source = finite_width_source_term(term)
    basis = momentum_basis(source)
    external_index = _external_frequency_basis_index(source)
    external_momentum = basis_momentum(basis, external_index)
    return SpectralLineIdentity{S}(target, external_momentum)
end

function _external_projected_finite_width_weight(
    term::FiniteWidthFrequencyTerm{S},
    model::LorentzianSpectralModel{M,S},
    target::FieldFamily{S},
    ::Type{D},
)::D where {S<:Statistics,M<:Real,D<:Number}
    kind = finite_width_reduction_kind(term)
    external_line = _finite_width_external_spectral_line(term, target)
    if kind === FiniteWidthFactorized
        internal = evaluate_spectral_weight(finite_width_spectral_reduction(term), model)
        return convert(D, spectral_residue(model, external_line) * internal)
    elseif kind === FiniteWidthConvolution
        return convert(
            D,
            evaluate_external_spectral_projection(
                finite_width_convolution_reduction(term), model
            ),
        )
    end
    return throw(
        ArgumentError("unsupported finite-width term has no external spectral weight")
    )
end

function _external_projected_finite_width_weight_variation(
    term::FiniteWidthFrequencyTerm{S},
    model::LorentzianSpectralModel{M,S},
    variation::LorentzianSpectralModelVariation{V,S},
    target::FieldFamily{S},
    ::Type{D},
)::D where {S<:Statistics,M<:Real,V<:Real,D<:Number}
    kind = finite_width_reduction_kind(term)
    external_line = _finite_width_external_spectral_line(term, target)
    if kind === FiniteWidthFactorized
        internal = evaluate_spectral_weight(finite_width_spectral_reduction(term), model)
        δinternal = evaluate_spectral_weight_variation(
            finite_width_spectral_reduction(term), model, variation
        )
        external_data = spectral_data(model, external_line)
        external_variation = spectral_data_variation(variation, external_line)
        Z = spectral_residue(external_data)
        δZ = spectral_residue_variation(external_variation)
        return convert(D, δZ * internal + Z * δinternal)
    elseif kind === FiniteWidthConvolution
        return convert(
            D,
            evaluate_external_spectral_projection_variation(
                finite_width_convolution_reduction(term), model, variation
            ),
        )
    end
    return throw(
        ArgumentError(
            "unsupported finite-width term has no external spectral-weight variation"
        ),
    )
end

function _evaluate_external_finite_width_expression(
    expression::FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
    target::FieldFamily{S},
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext,M<:Real}
    D = promote_type(C, typeof(one(M) / one(M)))
    resolved = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    unsupported = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    for (term, coefficient) in expression
        if finite_width_reduction_kind(term) === FiniteWidthUnsupported
            unsupported[term] = convert(D, coefficient)
        else
            weight = _external_projected_finite_width_weight(term, model, target, D)
            resolved[term] = convert(D, coefficient) * weight
        end
    end
    return FiniteWidthEvaluatedExpression{D,S,E1,E2,G,Ctx}(
        resolved, unsupported, wigner_context(expression)
    )
end

function evaluate_external_finite_width_collision(
    collision::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,M<:Real}
    target = target_family(collision)
    offset = _evaluate_external_finite_width_expression(
        collision_offset(collision), model, target
    )
    distribution = _evaluate_external_finite_width_expression(
        collision_distribution_coefficient(collision), model, target
    )
    D = promote_type(C, typeof(one(M) / one(M)))
    return FiniteWidthEvaluatedCollision{D,S,O,E1,E2,G,Ctx}(
        offset, distribution, target, parameters(collision), wigner_context(collision)
    )
end

"""Return the complete response after microscopic external spectral projection."""
function external_spectral_linearized_terms(
    response::ExternalSpectralCollisionLinearization
)
    return response.terms
end

"""Return the fixed-spectral occupation part after external spectral projection."""
function external_spectral_occupation_response_terms(
    response::ExternalSpectralCollisionLinearization
)
    return response.occupation
end

"""Return the full spectral-model response, including the external line."""
function external_spectral_model_response_terms(
    response::ExternalSpectralCollisionLinearization
)
    return response.spectral
end

"""
    linearize_external_spectral_collision(collision, model, background, spectral_response)

Construct the exact occupation-space Fréchet derivative after analytically integrating the
remaining microscopic external spectral line.

For a convolution sector this uses the full Cauchy width
`Γ_int + |β|Γ_ext`; for a factorized sector the normalized external spectral integral supplies
its residue `Z_ext`. The spectral response differentiates the external line together with every
internal line. The result therefore represents the full microscopic spectral measure rather than
a collision evaluated at fixed `ω_external`.

This operation performs no loop-momentum integration, trap closure, moment projection,
Chapman--Enskog approximation, or collective center-time-frequency construction.
"""
function linearize_external_spectral_collision(
    collision::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground{B},
    response::OccupationSpectralResponse{R,S},
) where {
    C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,M<:Real,B<:Number,R<:Real
}
    D = promote_type(C, typeof(one(M) / one(M)), B, R, Rational{Int})
    target = target_family(collision)
    combined, occupation_response, spectral_response, unsupported_offset, unsupported_distribution = _assemble_finite_width_linearization(
        collision,
        background,
        response,
        term -> _external_projected_finite_width_weight(term, model, target, D),
        (term, variation) -> _external_projected_finite_width_weight_variation(
            term, model, variation, target, D
        ),
        D,
    )
    return ExternalSpectralCollisionLinearization{D,S,O,E1,E2,G,Ctx}(
        combined,
        occupation_response,
        spectral_response,
        unsupported_offset,
        unsupported_distribution,
        target,
        parameters(collision),
        wigner_context(collision),
    )
end

function _collect_finite_width_lines!(
    seen::Set{SpectralLineIdentity{S}},
    expr::FiniteWidthFrequencyExpression{C,S},
    target::FieldFamily{S},
) where {C<:Number,S<:Statistics}
    for (term, _) in expr
        kind = finite_width_reduction_kind(term)
        if kind === FiniteWidthFactorized
            for factor in spectral_factors(finite_width_spectral_reduction(term))
                push!(seen, spectral_line(factor))
            end
            push!(seen, _finite_width_external_spectral_line(term, target))
        elseif kind === FiniteWidthConvolution
            conv = finite_width_convolution_reduction(term)
            for line in convolution_pivot_lines(conv)
                push!(seen, line)
            end
            push!(seen, convolution_dependent_line(conv))
            push!(seen, convolution_external_line(conv))
        end
    end
    return seen
end

function _collect_finite_width_atoms!(
    seen::Set{OccupationAtom{S}},
    expr::FiniteWidthFrequencyExpression{C,S},
    target::FieldFamily{S},
    include_external::Bool,
) where {C<:Number,S<:Statistics}
    for (term, _) in expr
        finite_width_reduction_kind(term) === FiniteWidthUnsupported && continue
        stat = _collision_statistical_monomial(
            finite_width_source_term(term), target, include_external
        )
        for atom in stat
            push!(seen, OccupationAtom{S}(atom.family, atom.momentum))
        end
    end
    return seen
end

@inline function _to_spectral_variation(::Type{R}, v::NTuple{3,<:Real}) where {R<:Real}
    return LorentzianSpectralDataVariation{R}(
        convert(R, v[1]), convert(R, v[2]), convert(R, v[3])
    )
end
@inline function _to_spectral_variation(
    ::Type{R}, v::LorentzianSpectralDataVariation
) where {R<:Real}
    return LorentzianSpectralDataVariation{R}(
        convert(R, v.energy), convert(R, v.linewidth), convert(R, v.residue)
    )
end

function _build_occupation_spectral_response(
    collision::FiniteWidthFrequencyCollision{C,S}, response_fn::F, ::Type{R}
)::OccupationSpectralResponse{R,S} where {C<:Number,S<:Statistics,F,R<:Real}
    target = target_family(collision)
    lines = Set{SpectralLineIdentity{S}}()
    _collect_finite_width_lines!(lines, collision_offset(collision), target)
    _collect_finite_width_lines!(
        lines, collision_distribution_coefficient(collision), target
    )
    atoms = Set{OccupationAtom{S}}()
    _collect_finite_width_atoms!(atoms, collision_offset(collision), target, false)
    _collect_finite_width_atoms!(
        atoms, collision_distribution_coefficient(collision), target, true
    )

    entries = Pair{OccupationAtom{S},LorentzianSpectralModelVariation{R,S}}[]
    sizehint!(entries, length(atoms))
    for atom in atoms
        line_map = Dict{SpectralLineIdentity{S},LorentzianSpectralDataVariation{R}}()
        sizehint!(line_map, length(lines))
        for line in lines
            line_map[line] = _to_spectral_variation(R, response_fn(atom, line))
        end
        push!(entries, atom => LorentzianSpectralModelVariation{R,S}(line_map))
    end
    return OccupationSpectralResponse{R,S}(entries)
end

function _validate_lorentzian_callback_value(item)
    item isa LorentzianSpectralData || throw(
        ArgumentError(
            "LorentzianSpectralModel builder callback must return LorentzianSpectralData, got $(typeof(item))",
        ),
    )
    return item
end

function _lorentzian_model_from_values(
    lines::Vector{SpectralLineIdentity{S}}, values::Vector{LorentzianSpectralData{C}}
) where {C<:Real,S<:Statistics}
    data = Dict{SpectralLineIdentity{S},LorentzianSpectralData{C}}()
    sizehint!(data, length(lines))
    for (line, value) in zip(lines, values)
        data[line] = value
    end
    return LorentzianSpectralModel(data)
end

function _lorentzian_model_from_values(
    lines::Vector{SpectralLineIdentity{S}}, values::Vector
) where {S<:Statistics}
    T = reduce(promote_type, (typeof(v) for v in values))
    promoted = Vector{T}(undef, length(values))
    for idx in eachindex(values)
        promoted[idx] = convert(T, values[idx])
    end
    return _lorentzian_model_from_values(lines, promoted)
end

function _finite_width_model_lines(
    collision::FiniteWidthFrequencyCollision{C,S}
) where {C<:Number,S<:Statistics}
    target = target_family(collision)
    seen = Set{SpectralLineIdentity{S}}()
    _collect_finite_width_lines!(seen, collision_offset(collision), target)
    _collect_finite_width_lines!(
        seen, collision_distribution_coefficient(collision), target
    )
    isempty(seen) && throw(
        ArgumentError(
            "cannot build LorentzianSpectralModel from a FiniteWidthFrequencyCollision with no resolved spectral lines",
        ),
    )
    return collect(seen)
end

"""
    LorentzianSpectralModel(f, collision::FiniteWidthFrequencyCollision[, ::Type{M}])
    LorentzianSpectralModel(data::LorentzianSpectralData, collision::FiniteWidthFrequencyCollision)

Construct a [`LorentzianSpectralModel`](@ref) for every resolved spectral line appearing in
`collision` (including the external line), either via a callback
`f(line) -> LorentzianSpectralData` (compatible with Julia `do` blocks) or by assigning a
uniform `LorentzianSpectralData` to every line. Pass an explicit real scalar type `M` when
`f` returns mixed real subtypes and a concrete target type is desired.
"""
function LorentzianSpectralModel(
    f::F, collision::FiniteWidthFrequencyCollision{C,S}
) where {F,C<:Number,S<:Statistics}
    lines = _finite_width_model_lines(collision)
    values = map(line -> _validate_lorentzian_callback_value(f(line)), lines)
    return _lorentzian_model_from_values(lines, values)
end

function LorentzianSpectralModel(
    f::F, collision::FiniteWidthFrequencyCollision{C,S}, ::Type{M}
) where {F,C<:Number,S<:Statistics,M<:Real}
    lines = _finite_width_model_lines(collision)
    data = Dict{SpectralLineIdentity{S},LorentzianSpectralData{M}}()
    sizehint!(data, length(lines))
    for line in lines
        item = _validate_lorentzian_callback_value(f(line))
        data[line] = convert(LorentzianSpectralData{M}, item)
    end
    return LorentzianSpectralModel(data)
end

function LorentzianSpectralModel(
    data::LorentzianSpectralData, collision::FiniteWidthFrequencyCollision{C,S}
) where {C<:Number,S<:Statistics}
    return LorentzianSpectralModel(_ -> data, collision)
end

function _empty_occupation_spectral_response(
    ::Type{M}, ::Type{S}
) where {M<:Real,S<:Statistics}
    return OccupationSpectralResponse{M,S}(
        Pair{OccupationAtom{S},LorentzianSpectralModelVariation{M,S}}[], Val(:raw)
    )
end

function _require_finite_width_projection_resolved(response::FiniteWidthLinearization)
    isempty(finite_width_unsupported_offset_terms(response)) || throw(
        ArgumentError(
            "cannot project finite-width response with unresolved offset sectors"
        ),
    )
    isempty(finite_width_unsupported_distribution_terms(response)) || throw(
        ArgumentError(
            "cannot project finite-width response with unresolved distribution sectors"
        ),
    )
    return response.terms
end

function projected_collision_matrix(
    response::FiniteWidthLinearization,
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
) where {V<:Number}
    terms = _require_finite_width_projection_resolved(response)
    return _assemble_projected_matrix(
        (left, right) -> _projected_channel_entry(terms, left, right, closure, functional),
        basis,
        V,
    )
end
