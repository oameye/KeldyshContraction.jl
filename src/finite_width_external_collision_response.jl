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
    D = promote_type(C, M, B, R, Rational{Int})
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
