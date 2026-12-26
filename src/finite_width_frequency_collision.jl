"""
    FiniteWidthFrequencyReductionKind

Structural finite-width frequency reduction selected for one collision term. The values are
[`FiniteWidthFactorized`](@ref), [`FiniteWidthConvolution`](@ref), and
[`FiniteWidthUnsupported`](@ref).
"""
@enum FiniteWidthFrequencyReductionKind::UInt8 begin
    FiniteWidthFactorized = 0
    FiniteWidthConvolution = 1
    FiniteWidthUnsupported = 2
end

@doc """
    FiniteWidthFactorized

[`FiniteWidthFrequencyReductionKind`](@ref) of a term resolved by the factorized
repeated/independent-line Lorentzian reduction, see [`finite_width_spectral_reduction`](@ref).
""" FiniteWidthFactorized

@doc """
    FiniteWidthConvolution

[`FiniteWidthFrequencyReductionKind`](@ref) of a term resolved by the one-residual-shell Cauchy
convolution, see [`finite_width_convolution_reduction`](@ref).
""" FiniteWidthConvolution

@doc """
    FiniteWidthUnsupported

[`FiniteWidthFrequencyReductionKind`](@ref) of a term outside both analytic Lorentzian backends.
The source term is kept and no finite value is assigned.
""" FiniteWidthUnsupported

"""
One spectral/dispersive collision term together with its exact finite-width frequency reduction.

The original `SpectralDispersiveTerm` is retained verbatim so statistical-weight tags, exact
momentum routing, derivative kinematics, equal-time shifts, and graph provenance remain
inspectable. The external target family is part of the identity because the residual-convolution
mismatch depends on it. `FiniteWidthFactorized` stores the repeated/independent-line Lorentzian
reduction, `FiniteWidthConvolution` stores the one-residual-shell Cauchy reduction, and
`FiniteWidthUnsupported` keeps the source term without assigning a finite value.
"""
struct FiniteWidthFrequencyTerm{S<:Statistics,E1,E2}
    source::SpectralDispersiveTerm{S,E1,E2}
    target::FieldFamily{S}
    kind::FiniteWidthFrequencyReductionKind
    spectral::LorentzianSpectralReduction{S}
    convolution::LorentzianConvolutionReduction{S}
end

statistics(::FiniteWidthFrequencyTerm{S}) where {S<:Statistics} = S
target_family(term::FiniteWidthFrequencyTerm) = term.target
"""
    finite_width_source_term(term)

Return the original `SpectralDispersiveTerm` of a `FiniteWidthFrequencyTerm`, with its
statistical-weight tags, momentum routing, kinematics, and provenance unchanged.
"""
finite_width_source_term(term::FiniteWidthFrequencyTerm) = term.source

"""
    finite_width_reduction_kind(term)

Return the [`FiniteWidthFrequencyReductionKind`](@ref) selected for a `FiniteWidthFrequencyTerm`.
"""
finite_width_reduction_kind(term::FiniteWidthFrequencyTerm) = term.kind

"""
    finite_width_spectral_reduction(term)

Return the resolved factorized `LorentzianSpectralReduction` of a `FiniteWidthFactorized` term.
Any other kind is an `ArgumentError`.
"""
function finite_width_spectral_reduction(term::FiniteWidthFrequencyTerm)
    term.kind === FiniteWidthFactorized ||
        throw(ArgumentError("finite-width term is not a factorized Lorentzian reduction"))
    return term.spectral
end

"""
    finite_width_convolution_reduction(term)

Return the resolved `LorentzianConvolutionReduction` of a `FiniteWidthConvolution` term. Any
other kind is an `ArgumentError`.
"""
function finite_width_convolution_reduction(term::FiniteWidthFrequencyTerm)
    term.kind === FiniteWidthConvolution ||
        throw(ArgumentError("finite-width term is not a residual Lorentzian convolution"))
    return term.convolution
end

function Base.NamedTuple(term::FiniteWidthFrequencyTerm)
    return (
        target=term.target,
        kind=term.kind,
        basis=momentum_basis(term.source),
        external_momentum=external_wigner_momentum(term.source),
        kinematic=kinematic_factor(term.source),
    )
end

function Base.isequal(
    a::FiniteWidthFrequencyTerm{S,E1,E2}, b::FiniteWidthFrequencyTerm{S,E1,E2}
) where {S,E1,E2}
    return a.kind === b.kind && isequal(a.target, b.target) && isequal(a.source, b.source)
end
Base.:(==)(a::FiniteWidthFrequencyTerm, b::FiniteWidthFrequencyTerm) = isequal(a, b)
function Base.hash(term::FiniteWidthFrequencyTerm, h::UInt)
    return hash(
        term.kind, hash(term.target, hash(term.source, hash(FiniteWidthFrequencyTerm, h)))
    )
end

function _finite_width_frequency_term(
    term::SpectralDispersiveTerm{S,E1,E2}, target::FieldFamily{S}
) where {S<:Statistics,E1,E2}
    spectral = lorentzian_spectral_reduction(term)
    convolution = lorentzian_convolution_reduction(term, target)
    kind = if spectral_reduction_resolved(spectral)
        FiniteWidthFactorized
    elseif convolution_reduction_resolved(convolution)
        FiniteWidthConvolution
    else
        FiniteWidthUnsupported
    end
    return FiniteWidthFrequencyTerm{S,E1,E2}(term, target, kind, spectral, convolution)
end

"""Exact finite-width frequency classification of one affine collision component."""
struct FiniteWidthFrequencyExpression{
    C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext
}
    terms::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    context::Ctx
end

statistics(::FiniteWidthFrequencyExpression{C,S}) where {C,S} = S
gradient_order(::FiniteWidthFrequencyExpression{C,S,E1,E2,G}) where {C,S,E1,E2,G} = Val(G)
wigner_context(expression::FiniteWidthFrequencyExpression) = expression.context
Base.length(expression::FiniteWidthFrequencyExpression) = length(expression.terms)
Base.isempty(expression::FiniteWidthFrequencyExpression) = isempty(expression.terms)
Base.iszero(expression::FiniteWidthFrequencyExpression) = isempty(expression.terms)
Base.iterate(expression::FiniteWidthFrequencyExpression) = iterate(expression.terms)
function Base.iterate(expression::FiniteWidthFrequencyExpression, state)
    return iterate(expression.terms, state)
end
function Base.eltype(
    ::Type{FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx}}
) where {C,S,E1,E2,G,Ctx}
    return Pair{FiniteWidthFrequencyTerm{S,E1,E2},C}
end

function Base.isequal(
    a::FiniteWidthFrequencyExpression{C1,S,E1a,E2a,G1,Ctx1},
    b::FiniteWidthFrequencyExpression{C2,S,E1b,E2b,G2,Ctx2},
) where {C1,C2,S,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
    return G1 == G2 && isequal(a.terms, b.terms) && isequal(a.context, b.context)
end
function Base.:(==)(
    a::FiniteWidthFrequencyExpression{C1,S}, b::FiniteWidthFrequencyExpression{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    expr::FiniteWidthFrequencyExpression{C,S,E1,E2,G}, h::UInt
) where {C,S,E1,E2,G}
    return hash(FiniteWidthFrequencyExpression, hash((G, expr.terms, expr.context), h))
end

function _finite_width_frequency_expression(
    expression::SpectralDispersiveExpression{C,S,E1,E2,G,Ctx}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    terms = Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}()
    sizehint!(terms, length(expression))
    for (source, coefficient) in expression
        terms[_finite_width_frequency_term(source, target)] = coefficient
    end
    return FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx}(
        terms, wigner_context(expression)
    )
end

"""
Collision-level finite-width frequency classification before spectral-model evaluation.

The exact affine Kadanoff--Baym structure

    I_coll = I_0 + F_target(k) I_1

is retained as two `FiniteWidthFrequencyExpression`s. This representation performs no spectral
model evaluation, no external-frequency choice, no occupation substitution, and no momentum
integration. Unsupported/dispersive/Trotter structures remain attached to their original source
terms through `FiniteWidthUnsupported`.
"""
struct FiniteWidthFrequencyCollision{
    C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext
}
    offset::FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx}
    distribution_coefficient::FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::FiniteWidthFrequencyCollision{C,S,O}) where {C,S,O} = O
statistics(::FiniteWidthFrequencyCollision{C,S}) where {C,S} = S
parameters(collision::FiniteWidthFrequencyCollision) = collision.parameter
function gradient_order(
    ::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G}
) where {C,S,O,E1,E2,G}
    return Val(G)
end
wigner_context(collision::FiniteWidthFrequencyCollision) = collision.context
target_family(collision::FiniteWidthFrequencyCollision) = collision.target
collision_offset(collision::FiniteWidthFrequencyCollision) = collision.offset
function collision_distribution_coefficient(collision::FiniteWidthFrequencyCollision)
    return collision.distribution_coefficient
end

function Base.isequal(
    a::FiniteWidthFrequencyCollision{C1,S,O1,E1a,E2a,G1,Ctx1},
    b::FiniteWidthFrequencyCollision{C2,S,O2,E1b,E2b,G2,Ctx2},
) where {C1,C2,S,O1,O2,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
    return O1 == O2 &&
           G1 == G2 &&
           isequal(a.offset, b.offset) &&
           isequal(a.distribution_coefficient, b.distribution_coefficient) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::FiniteWidthFrequencyCollision{C1,S}, b::FiniteWidthFrequencyCollision{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    c::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G}, h::UInt
) where {C,S,O,E1,E2,G}
    return hash(
        FiniteWidthFrequencyCollision,
        hash(
            (O, G, c.offset, c.distribution_coefficient, c.target, c.parameter, c.context),
            h,
        ),
    )
end

"""
    finite_width_frequency_collision(collision)

Classify every term of a complete `SpectralDispersiveCollision` with the existing exact
Lorentzian frequency backends. Factorized repeated-line sectors and one-residual-shell
convolutions become explicit resolved terms; all other structures remain explicit unsupported
terms. The original source term and affine collision component are preserved exactly.

This stage only classifies frequency structure. In particular it does not supply linewidth data,
evaluate a microscopic external spectral frequency, lower `F -> n`, or perform loop-momentum
integration.
"""
function finite_width_frequency_collision(
    collision::SpectralDispersiveCollision{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    return FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx}(
        _finite_width_frequency_expression(
            collision_offset(collision), target_family(collision)
        ),
        _finite_width_frequency_expression(
            collision_distribution_coefficient(collision), target_family(collision)
        ),
        target_family(collision),
        parameters(collision),
        wigner_context(collision),
    )
end
