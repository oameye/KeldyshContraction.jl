@inline _response_scale_coord(c::MomentumCoefficient, x) = c * x
@inline _response_scale_coord(c::MomentumCoefficient, x::Tuple) = map(v -> c * v, x)
@inline _response_add_coord(a, b) = a + b
@inline _response_add_coord(a::Tuple, b::Tuple) = map(+, a, b)

function _evaluate_response_linear_coord(momentum::LinearMomentum, basis_values)
    n = length(momentum)
    length(basis_values) == n || throw(DimensionMismatch("momentum basis sizes differ"))
    n > 0 || throw(ArgumentError("cannot evaluate an empty linear momentum"))
    acc = _response_scale_coord(momentum[1], basis_values[1])
    for i in 2:n
        acc = _response_add_coord(acc, _response_scale_coord(momentum[i], basis_values[i]))
    end
    return acc
end

"""
Exact Keldysh components `(keldysh, retarded, advanced)` of a pair polarization or resummed
regular pair response at one routed pair four-momentum `(P, Ω_pair)`.
"""
struct ResummedPairResponseValue{C<:Complex}
    keldysh::C
    retarded::C
    advanced::C
end

function ResummedPairResponseValue(keldysh::A, retarded::B, advanced::D) where {A,B,D}
    C = complex(promote_type(A, B, D))
    return ResummedPairResponseValue{C}(
        convert(C, keldysh), convert(C, retarded), convert(C, advanced)
    )
end

function Base.convert(
    ::Type{ResummedPairResponseValue{C}}, value::ResummedPairResponseValue
) where {C<:Complex}
    return ResummedPairResponseValue{C}(
        convert(C, value.keldysh), convert(C, value.retarded), convert(C, value.advanced)
    )
end

keldysh_component(value::ResummedPairResponseValue) = value.keldysh
retarded_component(value::ResummedPairResponseValue) = value.retarded
advanced_component(value::ResummedPairResponseValue) = value.advanced

"""
    evaluate_resummed_pair_response(g, γ, ΩK, ΩR, ΩA)
    evaluate_resummed_pair_response(g, γ, Ω::ResummedPairResponseValue)

Evaluate the exact non-perturbative KC-native regular Hubbard--Stratonovich pair response
`D_reg = D - D_0` from `D = D_0 + D_0 Ω D` without expanding `1/Q_R` or `1/Q_A`.

With `λ = g - iγ`, `Q_R = 1 + iλ Ω_R`, and `Q_A = 1 + iλ̄ Ω_A`:
- `D_reg^R = -λ² Ω_R / Q_R`
- `D_reg^A = -λ̄² Ω_A / Q_A`
- `D_reg^K = (-|λ|² Ω_K + 2iγ(λ Ω_R + λ̄ Ω_A) - 2γ |λ|² Ω_R Ω_A) / (Q_R Q_A)`
"""
function evaluate_resummed_pair_response(
    g::Real, γ::Real, ΩK::Number, ΩR::Number, ΩA::Number
)
    r = _two_body_loss_regular_response(g, γ, ΩK, ΩR, ΩA)
    return ResummedPairResponseValue(r.keldysh, r.retarded, r.advanced)
end

function evaluate_resummed_pair_response(g::Real, γ::Real, Ω::ResummedPairResponseValue)
    return evaluate_resummed_pair_response(
        g, γ, keldysh_component(Ω), retarded_component(Ω), advanced_component(Ω)
    )
end

"""
    evaluate_full_pair_response(g, γ, ΩK, ΩR, ΩA)
    evaluate_full_pair_response(g, γ, Ω::ResummedPairResponseValue)

Evaluate the exact combined non-perturbative Hubbard--Stratonovich pair propagator
`D = D_0 + D_reg` solving `D = D_0 + D_0 Ω D`, with analytical tadpole cancellation built in.

With `λ = g - iγ`, `Q_R = 1 + iλ Ω_R`, and `Q_A = 1 + iλ̄ Ω_A`:
- `D^R = -iλ / Q_R`
- `D^A = -iλ̄ / Q_A`
- `D^K = (-2γ - |λ|² Ω_K) / (Q_R Q_A)`

Evaluating `D` directly avoids catastrophic cancellation between `D_0` and `D_reg` in the
strong-dissipation (quantum Zeno) regime where `|D^K| ~ 1/γ`.
"""
function evaluate_full_pair_response(
    g::Real, γ::Real, ΩK::Number, ΩR::Number, ΩA::Number
)
    C = complex(promote_type(typeof(g), typeof(γ), typeof(ΩK), typeof(ΩR), typeof(ΩA)))
    λ = convert(C, complex(g, -γ))
    λbar = convert(C, complex(g, γ))
    ΩK_c = convert(C, ΩK)
    ΩR_c = convert(C, ΩR)
    ΩA_c = convert(C, ΩA)
    Q_R = one(C) + im * λ * ΩR_c
    Q_A = one(C) + im * λbar * ΩA_c
    retarded = -im * λ / Q_R
    advanced = -im * λbar / Q_A
    keldysh = (convert(C, -2 * γ) - convert(C, abs2(λ)) * ΩK_c) / (Q_R * Q_A)
    return ResummedPairResponseValue{C}(keldysh, retarded, advanced)
end

function evaluate_full_pair_response(g::Real, γ::Real, Ω::ResummedPairResponseValue)
    return evaluate_full_pair_response(
        g, γ, keldysh_component(Ω), retarded_component(Ω), advanced_component(Ω)
    )
end

"""
Pointwise physical single-particle propagator data `(G^R, G^A, A, F)` at one momentum and
frequency `(p, ω)`.

In KC's convention, `G^K(p, ω) = -i A(p, ω) F(p, ω)` and `A(p, ω) = i(G^R - G^A)`.
"""
struct PhysicalPropagatorData{C<:Complex,R<:Real}
    retarded::C
    advanced::C
    spectral::R
    distribution::R
end

function PhysicalPropagatorData(
    retarded::A, advanced::B, spectral::R1, distribution::R2
) where {A<:Number,B<:Number,R1<:Real,R2<:Real}
    C = complex(promote_type(A, B))
    R = promote_type(R1, R2)
    return PhysicalPropagatorData{C,R}(
        convert(C, retarded),
        convert(C, advanced),
        convert(R, spectral),
        convert(R, distribution),
    )
end

function Base.convert(
    ::Type{PhysicalPropagatorData{C,R}}, data::PhysicalPropagatorData
) where {C<:Complex,R<:Real}
    return PhysicalPropagatorData{C,R}(
        convert(C, data.retarded),
        convert(C, data.advanced),
        convert(R, data.spectral),
        convert(R, data.distribution),
    )
end

retarded_component(data::PhysicalPropagatorData) = data.retarded
advanced_component(data::PhysicalPropagatorData) = data.advanced

"""
    PhysicalPropagatorModel(evaluator, C, R)

Typed evaluator for physical single-particle propagators at `(family::FieldFamily, p, ω)`,
returning a [`PhysicalPropagatorData{C,R}`](@ref).
"""
struct PhysicalPropagatorModel{C<:Complex,R<:Real,F}
    evaluator::F
end

function PhysicalPropagatorModel(
    evaluator::F, ::Type{C}, ::Type{R}
) where {C<:Complex,R<:Real,F}
    return PhysicalPropagatorModel{C,R,F}(evaluator)
end

function _evaluate_physical_propagator(
    model::PhysicalPropagatorModel{C,R}, family::FieldFamily, p, ω
)::PhysicalPropagatorData{C,R} where {C<:Complex,R<:Real}
    raw = model.evaluator(family, p, ω)
    return if raw isa PhysicalPropagatorData{C,R}
        raw
    else
        convert(PhysicalPropagatorData{C,R}, raw)
    end
end

function _evaluate_kinetic_line_value(
    line::KineticLine, model::PhysicalPropagatorModel{C,R}, basis_momenta, basis_frequencies
)::C where {C<:Complex,R<:Real}
    m = momentum(line)
    p = _evaluate_response_linear_coord(m, basis_momenta)
    ω = _evaluate_response_linear_coord(m, basis_frequencies)
    data = _evaluate_physical_propagator(model, line.family, p, ω)
    kind = kinetic_line_kind(line)
    if kind === KineticRetarded
        return data.retarded
    elseif kind === KineticAdvanced
        return data.advanced
    elseif statistical_weight(line) === DistributionWeight
        return convert(C, data.spectral * data.distribution)
    else
        return convert(C, data.spectral)
    end
end

function _evaluate_kinetic_expression_pointwise(
    expression::KineticExpression{Coeff},
    model::PhysicalPropagatorModel{C,R},
    basis_momenta,
    basis_frequencies,
) where {Coeff<:Number,C<:Complex,R<:Real}
    D = promote_type(Coeff, C)
    total = zero(D)
    for (term, coefficient) in expression
        val = convert(D, coefficient)
        for line in kinetic_lines(term)
            val *= convert(
                D,
                _evaluate_kinetic_line_value(line, model, basis_momenta, basis_frequencies),
            )
        end
        total += val
    end
    return total
end

"""
Callable integrand evaluating the nested pure-ψ pair polarization `(Ω_K, Ω_R, Ω_A)` of a
`ResponseAwareKineticPolarization` at numeric `(basis_momenta, basis_frequencies)`.
"""
struct PairPolarizationIntegrand{P,C<:Complex,R<:Real,F}
    polarization::P
    propagator_model::PhysicalPropagatorModel{C,R,F}
end

function _evaluate_pair_polarization_integrand(
    integrand::PairPolarizationIntegrand, basis_momenta, basis_frequencies
)
    pol = integrand.polarization
    model = integrand.propagator_model
    ΩK = _evaluate_kinetic_expression_pointwise(
        keldysh_component(pol), model, basis_momenta, basis_frequencies
    )
    ΩR = _evaluate_kinetic_expression_pointwise(
        retarded_component(pol), model, basis_momenta, basis_frequencies
    )
    ΩA = _evaluate_kinetic_expression_pointwise(
        advanced_component(pol), model, basis_momenta, basis_frequencies
    )
    return ResummedPairResponseValue(ΩK, ΩR, ΩA)
end

function (integrand::PairPolarizationIntegrand)(basis_momenta, basis_frequencies)
    return _evaluate_pair_polarization_integrand(
        integrand, basis_momenta, basis_frequencies
    )
end

function _is_unit_kinematic_factor(kf::MomentumPolynomial)
    length(kf) == 1 || return false
    monomial, coeff = kf.terms[1]
    return isempty(monomial.factors) && isone(coeff)
end

function _assert_unit_kinematic_factors(expression)
    for (term, _) in expression
        _is_unit_kinematic_factor(kinematic_factor(term)) || throw(
            ArgumentError(
                "resummed pair-response evaluation requires unit kinematic factors"
            ),
        )
    end
    return nothing
end

"""
    pair_polarization_integrand(polarization, propagator_model)

Construct a callable integrand over numeric `(basis_momenta, basis_frequencies)` for the
nested pure-ψ pair polarization `(Ω_K, Ω_R, Ω_A)`.
"""
function pair_polarization_integrand(
    polarization::ResponseAwareKineticPolarization,
    propagator_model::PhysicalPropagatorModel,
)
    _assert_unit_kinematic_factors(keldysh_component(polarization))
    _assert_unit_kinematic_factors(retarded_component(polarization))
    _assert_unit_kinematic_factors(advanced_component(polarization))
    return PairPolarizationIntegrand(polarization, propagator_model)
end

"""
    PairPolarizationModel(evaluator, C)

Typed evaluator for the integrated pair polarization `Ω(P, Ω_pair)` at routed pair momentum `P`
and pair frequency `Ω_pair`, returning a [`ResummedPairResponseValue{C}`](@ref).
"""
struct PairPolarizationModel{C<:Complex,F}
    evaluator::F
end

function PairPolarizationModel(evaluator::F, ::Type{C}) where {C<:Complex,F}
    return PairPolarizationModel{C,F}(evaluator)
end

function _evaluate_pair_polarization(
    model::PairPolarizationModel{C}, P, Ω_pair
)::ResummedPairResponseValue{C} where {C<:Complex}
    raw = model.evaluator(P, Ω_pair)
    return if raw isa ResummedPairResponseValue{C}
        raw
    else
        convert(ResummedPairResponseValue{C}, raw)
    end
end

@inline function _select_response_component(
    response::ResummedPairResponseValue, kind::PropagatorType.T
)
    kind === PropagatorType.Keldysh && return keldysh_component(response)
    kind === PropagatorType.Retarded && return retarded_component(response)
    kind === PropagatorType.Advanced && return advanced_component(response)
    return throw(ArgumentError("unexpected pair-response component $kind"))
end

"""
Callable integrand evaluating a `ResponseAwareKineticExpression` with the exact non-perturbative
resummed pair response `D_reg[Ω(P, Ω_pair)]` at numeric `(basis_momenta, basis_frequencies)`.
"""
struct ResummedResponseExpressionIntegrand{E,G<:Real,C<:Complex,R<:Real,FP,CP<:Complex,FQ}
    expression::E
    g::G
    γ::G
    propagator_model::PhysicalPropagatorModel{C,R,FP}
    polarization_model::PairPolarizationModel{CP,FQ}
end

@inline _response_expression_coeff_type(
    ::Type{<:ResponseAwareKineticExpression{Coeff}}
) where {Coeff} = Coeff

function _evaluate_resummed_expression(
    integrand::ResummedResponseExpressionIntegrand{E,G,C,R,FP,CP,FQ},
    basis_momenta,
    basis_frequencies,
) where {E,G<:Real,C<:Complex,R<:Real,FP,CP<:Complex,FQ}
    D = complex(promote_type(_response_expression_coeff_type(E), G, C, CP))
    total = zero(D)
    for (term, coefficient) in integrand.expression
        phys_val = one(D)
        for line in kinetic_lines(term)
            phys_val *= convert(
                D,
                _evaluate_kinetic_line_value(
                    line, integrand.propagator_model, basis_momenta, basis_frequencies
                ),
            )
        end
        rm = response_momentum(term)
        P = _evaluate_response_linear_coord(rm, basis_momenta)
        Ω_pair = _evaluate_response_linear_coord(rm, basis_frequencies)
        Ω = _evaluate_pair_polarization(integrand.polarization_model, P, Ω_pair)
        Dreg = evaluate_resummed_pair_response(integrand.g, integrand.γ, Ω)
        resp_val = convert(D, _select_response_component(Dreg, response_component(term)))
        total += -convert(D, coefficient) * phys_val * resp_val
    end
    return total
end

function (integrand::ResummedResponseExpressionIntegrand)(basis_momenta, basis_frequencies)
    return _evaluate_resummed_expression(integrand, basis_momenta, basis_frequencies)
end

"""
Affine off-shell collision integrands `(offset, distribution_coefficient)` evaluated with the
exact non-perturbative resummed pair response `D_reg[Ω]`.
"""
struct ResummedResponseCollisionIntegrand{E,G<:Real,C<:Complex,R<:Real,FP,CP<:Complex,FQ}
    offset::ResummedResponseExpressionIntegrand{E,G,C,R,FP,CP,FQ}
    distribution_coefficient::ResummedResponseExpressionIntegrand{E,G,C,R,FP,CP,FQ}
    target::FieldFamily{Boson}
end

collision_offset(collision::ResummedResponseCollisionIntegrand) = collision.offset
function collision_distribution_coefficient(collision::ResummedResponseCollisionIntegrand)
    return collision.distribution_coefficient
end
target_family(collision::ResummedResponseCollisionIntegrand) = collision.target

"""
    resummed_response_collision_integrand(collision, g, γ, propagator_model, polarization_model)

Construct exact non-perturbative off-shell collision integrands from a
`ResponseAwareOffShellCollisionExpression` without expanding `1/Q_R` or `1/Q_A`.

Both `collision_offset` (`i Σ^K`) and `collision_distribution_coefficient` (`-A_Σ`) are
returned as callable integrands over numeric `(basis_momenta, basis_frequencies)`.
"""
function resummed_response_collision_integrand(
    collision::ResponseAwareOffShellCollisionExpression,
    g::Real,
    γ::Real,
    propagator_model::PhysicalPropagatorModel{C,R,FP},
    polarization_model::PairPolarizationModel{CP,FQ},
) where {C<:Complex,R<:Real,FP,CP<:Complex,FQ}
    _assert_unit_kinematic_factors(collision_offset(collision))
    _assert_unit_kinematic_factors(collision_distribution_coefficient(collision))
    G = promote_type(typeof(g), typeof(γ))
    gG = convert(G, g)
    γG = convert(G, γ)
    off = ResummedResponseExpressionIntegrand(
        collision_offset(collision), gG, γG, propagator_model, polarization_model
    )
    dist = ResummedResponseExpressionIntegrand(
        collision_distribution_coefficient(collision),
        gG,
        γG,
        propagator_model,
        polarization_model,
    )
    return ResummedResponseCollisionIntegrand(off, dist, target_family(collision))
end
