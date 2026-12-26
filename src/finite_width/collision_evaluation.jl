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
    a::FiniteWidthFrequencyTerm{S1,E1a,E2a}, b::FiniteWidthFrequencyTerm{S2,E1b,E2b}
) where {S1<:Statistics,S2<:Statistics,E1a,E2a,E1b,E2b}
    return S1 === S2 &&
           E1a == E1b &&
           E2a == E2b &&
           a.kind === b.kind &&
           isequal(a.target, b.target) &&
           isequal(a.source, b.source)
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
const FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx} = ContextExpression{
    FiniteWidthFrequencyTerm{S,E1,E2},C,S,G,Ctx,:finite_width_frequency
}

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
const FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx} = AffineCollision{
    FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx},C,S,O,G,Ctx,:finite_width_frequency
}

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

"""
One affine finite-width collision component after explicit Lorentzian spectral-model evaluation.

`resolved` stores the original classified finite-width term together with its coefficient after
multiplying by the exact factorized or residual-convolution spectral weight. `unsupported` keeps
terms for which the analytic finite-width backend has no value; their original collision
coefficient is retained without an implicit cutoff or sharp-shell fallback.
"""
struct FiniteWidthEvaluatedExpression{
    C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext
}
    resolved::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    unsupported::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    context::Ctx
end

statistics(::FiniteWidthEvaluatedExpression{C,S}) where {C,S} = S
gradient_order(::FiniteWidthEvaluatedExpression{C,S,E1,E2,G}) where {C,S,E1,E2,G} = Val(G)
wigner_context(expression::FiniteWidthEvaluatedExpression) = expression.context

"""
    finite_width_resolved_terms(expression)

Return the `FiniteWidthFrequencyTerm`-to-coefficient mapping of the analytically resolved terms
of an evaluated finite-width expression. Each coefficient already includes the exact factorized
or residual-convolution Lorentzian weight.
"""
function finite_width_resolved_terms(expression::FiniteWidthEvaluatedExpression)
    return expression.resolved
end
"""
    finite_width_unsupported_terms(expression)

Return the `FiniteWidthFrequencyTerm`-to-coefficient mapping of the terms without an analytic
finite-width value. Their original collision coefficients are kept, without an implicit cutoff
or sharp-shell fallback.
"""
function finite_width_unsupported_terms(expression::FiniteWidthEvaluatedExpression)
    return expression.unsupported
end
function Base.isempty(expression::FiniteWidthEvaluatedExpression)
    return isempty(expression.resolved) && isempty(expression.unsupported)
end
Base.length(expression::FiniteWidthEvaluatedExpression) = length(expression.resolved)
Base.pairs(expression::FiniteWidthEvaluatedExpression) = pairs(expression.resolved)
Base.iterate(expression::FiniteWidthEvaluatedExpression) = iterate(expression.resolved)
function Base.iterate(expression::FiniteWidthEvaluatedExpression, state)
    return iterate(expression.resolved, state)
end

function resolved_only(
    expr::FiniteWidthEvaluatedExpression{C,S,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    return FiniteWidthEvaluatedExpression{C,S,E1,E2,G,Ctx}(
        copy(expr.resolved), Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}(), expr.context
    )
end

function Base.isequal(
    a::FiniteWidthEvaluatedExpression{C1,S,E1a,E2a,G1,Ctx1},
    b::FiniteWidthEvaluatedExpression{C2,S,E1b,E2b,G2,Ctx2},
) where {C1,C2,S,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
    return G1 == G2 &&
           isequal(a.resolved, b.resolved) &&
           isequal(a.unsupported, b.unsupported) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::FiniteWidthEvaluatedExpression{C1,S}, b::FiniteWidthEvaluatedExpression{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    expr::FiniteWidthEvaluatedExpression{C,S,E1,E2,G}, h::UInt
) where {C,S,E1,E2,G}
    return hash(
        FiniteWidthEvaluatedExpression,
        hash((G, expr.resolved, expr.unsupported, expr.context), h),
    )
end

function _evaluate_finite_width_expression(
    expression::FiniteWidthFrequencyExpression{C,S,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
    ω_external::A,
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext,M<:Real,A<:Real}
    D = promote_type(C, typeof(one(M) / one(M)), typeof(one(A) / one(A)))
    resolved = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    unsupported = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}()
    for (term, coefficient) in expression
        kind = finite_width_reduction_kind(term)
        if kind === FiniteWidthFactorized
            weight = evaluate_spectral_weight(finite_width_spectral_reduction(term), model)
            resolved[term] = convert(D, coefficient) * convert(D, weight)
        elseif kind === FiniteWidthConvolution
            weight = evaluate_spectral_convolution(
                finite_width_convolution_reduction(term), model, ω_external
            )
            resolved[term] = convert(D, coefficient) * convert(D, weight)
        else
            unsupported[term] = convert(D, coefficient)
        end
    end
    return FiniteWidthEvaluatedExpression{D,S,E1,E2,G,Ctx}(
        resolved, unsupported, wigner_context(expression)
    )
end

"""
Complete affine collision after evaluating all analytically supported finite-width frequency
weights against an explicit Lorentzian spectral model.

The two Kadanoff--Baym components remain separate. This type still carries the original
statistical-weight tags through its `FiniteWidthFrequencyTerm` keys; it does not perform
`F -> n`, momentum integration, a trap closure, or collective-mode projection.
"""
const FiniteWidthEvaluatedCollision{C,S,O,E1,E2,G,Ctx} = AffineCollision{
    FiniteWidthEvaluatedExpression{C,S,E1,E2,G,Ctx},C,S,O,G,Ctx,:finite_width_evaluated
}

function resolved_only(
    collision::FiniteWidthEvaluatedCollision{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    return FiniteWidthEvaluatedCollision{C,S,O,E1,E2,G,Ctx}(
        resolved_only(collision.offset),
        resolved_only(collision.distribution_coefficient),
        collision.target,
        collision.parameter,
        collision.context,
    )
end

"""
    evaluate_finite_width_collision(collision, model, ω_external)

Evaluate every analytically resolved term of a `FiniteWidthFrequencyCollision` using the supplied
`LorentzianSpectralModel`. Factorized terms use the exact integrated Lorentzian powers, while
one-residual-shell terms use the exact Cauchy convolution at the explicitly supplied microscopic
spectral frequency `ω_external`.

Unsupported terms remain explicit and unevaluated. Missing spectral data are errors from the
underlying spectral model; this operation never inserts a cutoff, zero width, or strict-QP value.
The external spectral frequency here is not the center-time collective response frequency.
"""
function evaluate_finite_width_collision(
    collision::FiniteWidthFrequencyCollision{C,S,O,E1,E2,G,Ctx},
    model::LorentzianSpectralModel{M,S},
    ω_external::A,
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,M<:Real,A<:Real}
    offset = _evaluate_finite_width_expression(
        collision_offset(collision), model, ω_external
    )
    distribution = _evaluate_finite_width_expression(
        collision_distribution_coefficient(collision), model, ω_external
    )
    D = promote_type(C, typeof(one(M) / one(M)), typeof(one(A) / one(A)))
    return FiniteWidthEvaluatedCollision{D,S,O,E1,E2,G,Ctx}(
        offset,
        distribution,
        target_family(collision),
        parameters(collision),
        wigner_context(collision),
    )
end

"""
Resolved finite-width collision after exact statistical-to-occupation lowering.

`terms` contains only analytically evaluated finite-width frequency sectors. The original
`FiniteWidthFrequencyTerm` remains the key so the exact spectral-reduction provenance and routed
kinematics stay inspectable. Unsupported offset and external-distribution sectors remain separate
and are not assigned an occupation-space value.

The supplied spectral model has already been evaluated before this stage and is therefore treated
as fixed. In particular, this representation does not yet include the response of a
state-dependent linewidth `Γ[n]`.
"""
struct FiniteWidthOccupationCollision{
    C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext
}
    terms::Dict{FiniteWidthFrequencyTerm{S,E1,E2},OccupationPolynomial{C,S}}
    unsupported_offset::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    unsupported_distribution::Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::FiniteWidthOccupationCollision{C,S,O}) where {C,S,O} = O
statistics(::FiniteWidthOccupationCollision{C,S}) where {C,S} = S
parameters(collision::FiniteWidthOccupationCollision) = collision.parameter
function gradient_order(
    ::FiniteWidthOccupationCollision{C,S,O,E1,E2,G}
) where {C,S,O,E1,E2,G}
    return Val(G)
end
wigner_context(collision::FiniteWidthOccupationCollision) = collision.context
target_family(collision::FiniteWidthOccupationCollision) = collision.target

"""
    finite_width_occupation_terms(collision)

Return the mapping from each analytically resolved `FiniteWidthFrequencyTerm` to its exact
occupation polynomial, after the Lorentzian weight and the `F -> n` lowering.
"""
finite_width_occupation_terms(collision::FiniteWidthOccupationCollision) = collision.terms

"""
    finite_width_unsupported_offset_terms(collision)

Return the unsupported finite-width terms of the distribution-independent offset `I₀`, with
their original coefficients. They are not assigned an occupation-space value.
"""
function finite_width_unsupported_offset_terms(collision::FiniteWidthOccupationCollision)
    return collision.unsupported_offset
end

"""
    finite_width_unsupported_distribution_terms(collision)

Return the unsupported finite-width terms of the external-distribution coefficient `I₁`, with
their original coefficients. They are not assigned an occupation-space value.
"""
function finite_width_unsupported_distribution_terms(
    collision::FiniteWidthOccupationCollision
)
    return collision.unsupported_distribution
end

function Base.isempty(collision::FiniteWidthOccupationCollision)
    return isempty(collision.terms) &&
           isempty(collision.unsupported_offset) &&
           isempty(collision.unsupported_distribution)
end
Base.length(collision::FiniteWidthOccupationCollision) = length(collision.terms)
Base.pairs(collision::FiniteWidthOccupationCollision) = pairs(collision.terms)
Base.iterate(collision::FiniteWidthOccupationCollision) = iterate(collision.terms)
function Base.iterate(collision::FiniteWidthOccupationCollision, state)
    return iterate(collision.terms, state)
end

function resolved_only(
    collision::FiniteWidthOccupationCollision{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    return FiniteWidthOccupationCollision{C,S,O,E1,E2,G,Ctx}(
        copy(collision.terms),
        Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}(),
        Dict{FiniteWidthFrequencyTerm{S,E1,E2},C}(),
        collision.target,
        collision.parameter,
        collision.context,
    )
end

function Base.isequal(
    a::FiniteWidthOccupationCollision{C1,S,O1,E1a,E2a,G1,Ctx1},
    b::FiniteWidthOccupationCollision{C2,S,O2,E1b,E2b,G2,Ctx2},
) where {C1,C2,S,O1,O2,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
    return O1 == O2 &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.unsupported_offset, b.unsupported_offset) &&
           isequal(a.unsupported_distribution, b.unsupported_distribution) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::FiniteWidthOccupationCollision{C1,S}, b::FiniteWidthOccupationCollision{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    c::FiniteWidthOccupationCollision{C,S,O,E1,E2,G}, h::UInt
) where {C,S,O,E1,E2,G}
    return hash(
        FiniteWidthOccupationCollision,
        hash(
            (
                O,
                G,
                c.terms,
                c.unsupported_offset,
                c.unsupported_distribution,
                c.target,
                c.parameter,
                c.context,
            ),
            h,
        ),
    )
end

function _push_finite_width_occupation!(
    out::Dict{FiniteWidthFrequencyTerm{S,E1,E2},OccupationPolynomial{D,S}},
    term::FiniteWidthFrequencyTerm{S,E1,E2},
    occupation::OccupationPolynomial{D,S},
) where {D<:Number,S<:Statistics,E1,E2}
    iszero(occupation) && return out
    if haskey(out, term)
        combined = out[term] + occupation
        if iszero(combined)
            delete!(out, term)
        else
            out[term] = combined
        end
    else
        out[term] = occupation
    end
    return out
end

function _finite_width_occupation_polynomial(
    term::FiniteWidthFrequencyTerm{S},
    coefficient::C,
    target::FieldFamily{S},
    include_external::Bool,
) where {C<:Number,S<:Statistics}
    statistical = _collision_statistical_monomial(
        finite_width_source_term(term), target, include_external
    )
    polynomial = StatisticalPolynomial{C,S}([statistical => coefficient])
    return occupation_collision_polynomial(polynomial)
end

function _append_finite_width_occupation_component!(
    out::Dict{FiniteWidthFrequencyTerm{S,E1,E2},OccupationPolynomial{D,S}},
    expression::FiniteWidthEvaluatedExpression{C,S,E1,E2,G,Ctx},
    target::FieldFamily{S},
    include_external::Bool,
) where {C<:Number,D<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    for (term, coefficient) in finite_width_resolved_terms(expression)
        occupation = _finite_width_occupation_polynomial(
            term, coefficient, target, include_external
        )
        converted = OccupationPolynomial{D,S}([
            monomial => convert(D, value) for (monomial, value) in occupation
        ])
        _push_finite_width_occupation!(out, term, converted)
    end
    return out
end

"""
    finite_width_occupation_collision(collision)

Lower the analytically resolved branch of a `FiniteWidthEvaluatedCollision` with the same exact
statistics-generic rules as the strict-quasiparticle collision compiler,

```math
F_S = 1 + 2σ_S n_S,
C_n = (σ_S / 2) I_package.
```

The affine Kadanoff--Baym pieces are recombined at this stage: the external target distribution
factor is included only for the original distribution-coefficient branch. Unsupported finite-width
frequency structures remain explicit as separate offset/distribution maps and are not projected to
occupations.

The Lorentzian spectral model used to obtain `collision` is treated as fixed. A self-consistent
linear response must additionally differentiate any state-dependent linewidth `Γ[n]`; that chain
rule is deliberately outside this operation.
"""
function finite_width_occupation_collision(
    collision::FiniteWidthEvaluatedCollision{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    D = promote_type(C, Rational{Int})
    terms = Dict{FiniteWidthFrequencyTerm{S,E1,E2},OccupationPolynomial{D,S}}()
    target = target_family(collision)

    _append_finite_width_occupation_component!(
        terms, collision_offset(collision), target, false
    )
    _append_finite_width_occupation_component!(
        terms, collision_distribution_coefficient(collision), target, true
    )

    unsupported_offset = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}(
        term => convert(D, coefficient) for
        (term, coefficient) in finite_width_unsupported_terms(collision_offset(collision))
    )
    unsupported_distribution = Dict{FiniteWidthFrequencyTerm{S,E1,E2},D}(
        term => convert(D, coefficient) for (term, coefficient) in
        finite_width_unsupported_terms(collision_distribution_coefficient(collision))
    )

    return FiniteWidthOccupationCollision{D,S,O,E1,E2,G,Ctx}(
        terms,
        unsupported_offset,
        unsupported_distribution,
        target,
        parameters(collision),
        wigner_context(collision),
    )
end

"""
    FixedFrequency(ω)

Concrete frequency policy tag selecting evaluation or linearization of a finite-width
collision expression at a fixed microscopic external frequency `ω`.
"""
struct FixedFrequency{T<:Real}
    ω::T
end

Base.isequal(a::FixedFrequency, b::FixedFrequency) = isequal(a.ω, b.ω)
Base.:(==)(a::FixedFrequency, b::FixedFrequency) = isequal(a, b)
Base.hash(f::FixedFrequency, h::UInt) = hash(FixedFrequency, hash(f.ω, h))

"""
    IntegrateExternal()

Concrete frequency policy tag selecting evaluation or linearization of a finite-width
collision expression with the microscopic external spectral line integrated over frequency.
"""
struct IntegrateExternal end

"""
    reduce_frequencies(collision::SpectralDispersiveCollision, ::Type{LorentzianSpectralModel})

Classify every term of `collision` for analytic finite-width Lorentzian frequency reduction.

Separates factorized repeated/independent lines, one-residual-shell Cauchy convolutions, and
unsupported structures, returning a finite-width frequency collision ready for
[`evaluate`](@ref) or [`linearize`](@ref).
"""
function reduce_frequencies(
    collision::SpectralDispersiveCollision, ::Type{LorentzianSpectralModel}
)
    return finite_width_frequency_collision(collision)
end

"""
    reduce_occupations(collision::FiniteWidthEvaluatedCollision)

Lower the analytically resolved branch of an evaluated finite-width collision to occupation
variables using `F_S = 1 + 2σ_S n_S` and `C_n = σ_S I_package/2`.
"""
function reduce_occupations(collision::FiniteWidthEvaluatedCollision)
    return finite_width_occupation_collision(collision)
end
