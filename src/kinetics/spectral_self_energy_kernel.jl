"""Physical finite sector of a quasiparticle spectral self-energy reduction."""
const SpectralSelfEnergySector{S} = PhaseSpaceSector{
    S,FrequencySupport{S},:spectral_self_energy
}
function SpectralSelfEnergySector(
    parameter::ParameterMonomial,
    basis::MomentumBasis,
    external_momentum::MomentumVariable,
    kinematic::MomentumPolynomial{ComplexRationals},
    support::FrequencySupport{S},
) where {S<:Statistics}
    return SpectralSelfEnergySector{S}(
        parameter, basis, external_momentum, kinematic, support
    )
end

"""
Quasiparticle spectral self-energy after exact frequency reduction, `F -> n` substitution, and
canonical dummy-loop quotient.

The regular terms represent `A_Σ = im * (Σᴿ - Σᴬ) = -2 Im Σᴿ` without applying the collision
normalization `C_n = σ I/2`. Causal-frequency blockers and unresolved finite-Trotter states are
retained explicitly, so no linewidth is manufactured when the strict quasiparticle reduction is
not defined.
"""
const SpectralSelfEnergyKernel{C,S,O,E1,E2,G,Ctx} = RegularBlockedKernel{
    SpectralSelfEnergySector{S},
    OccupationPolynomial{C,S},
    Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}},
    Vector{TrotterFrequencyState{C,S,E1,E2}},
    S,
    O,
    G,
    Ctx,
    :spectral_self_energy,
}

"""Return the finite quasiparticle occupation terms of a spectral self-energy kernel."""
spectral_self_energy_terms(kernel::SpectralSelfEnergyKernel) = kernel.regular

"""Return causal-frequency blockers retained by a spectral self-energy kernel."""
spectral_self_energy_blocked_terms(kernel::SpectralSelfEnergyKernel) = kernel.blocked

"""Return unresolved finite-Trotter states retained by a spectral self-energy kernel."""
spectral_self_energy_trotter_terms(kernel::SpectralSelfEnergyKernel) = kernel.unresolved

function _spectral_self_energy_sector(sector)
    S = statistics(sector)
    return SpectralSelfEnergySector{S}(
        parameters(sector),
        momentum_basis(sector),
        external_wigner_momentum(sector),
        kinematic_factor(sector),
        frequency_support(sector),
    )
end

function _spectral_self_energy_frequency_problem(
    Σ::KineticSelfEnergy{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    spectral = _spectral_dispersive_expression(spectral_self_energy(Σ))
    empty = SpectralDispersiveExpression{C,S,E1,E2,G,Ctx}(wigner_context(Σ))
    return SpectralDispersiveCollision{C,S,O,E1,E2,G,Ctx}(
        spectral, empty, target_family(Σ), parameters(Σ), wigner_context(Σ)
    )
end

function _convert_blocked_terms(
    ::Type{D},
    blocked::Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}},
) where {D<:Number,C<:Number,S<:Statistics}
    D === C && return copy(blocked)
    out = Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{D,S}}()
    sizehint!(out, length(blocked))
    for (key, contrib) in blocked
        terms = CausalFrequencyTerm{D,S}[
            CausalFrequencyTerm{D,S}(
                convert(D, term.coefficient), copy(term.denominators), Val(:canonical)
            ) for term in contrib.expression.terms
        ]
        expr = CausalFrequencyExpression{D,S}(terms, Val(:canonical))
        out[key] = TrotterFrequencyBlockedContribution{D,S}(
            contrib.key,
            expr,
            contrib.kind,
            contrib.blocked_frequency,
            copy(contrib.supports),
        )
    end
    return out
end

function _convert_trotter_terms(
    ::Type{D}, unresolved::Vector{TrotterFrequencyState{C,S,E1,E2}}
) where {D<:Number,C<:Number,S<:Statistics,E1,E2}
    D === C && return copy(unresolved)
    return TrotterFrequencyState{D,S,E1,E2}[
        TrotterFrequencyState{D,S,E1,E2}(
            state.source,
            convert(D, state.coefficient),
            state.statistical,
            state.parameter,
            copy(state.active_line_indices),
            copy(state.active_frequency_indices),
        ) for state in unresolved
    ]
end

"""
    spectral_self_energy_kernel(Σ)

Reduce the generated spectral self-energy `A_Σ = im * (Σᴿ - Σᴬ)` to the strict-quasiparticle
occupation representation while preserving exact canonical loop routing, shell/PV support,
parameter provenance, and unresolved causal/Trotter states.

This reuses the collision frequency reducer and physical dummy-loop quotient only as exact algebra
engines. The statistical lowering is `occupation_substitute`, not
`occupation_collision_polynomial`, so a self-energy linewidth never acquires the collision
normalization `σ/2`.
"""
function spectral_self_energy_kernel(
    Σ::KineticSelfEnergy{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    reduced = reduce_frequencies(_spectral_self_energy_frequency_problem(Σ))
    occupation = _occupation_reduced_expression(
        reduced, occupation_substitute; collision_normalized=false
    )
    quotient = quotient_momenta(occupation)

    D = promote_type(C, ComplexRationals, Rational{Int})
    regular = Dict{SpectralSelfEnergySector{S},OccupationPolynomial{D,S}}()
    for (sector, polynomial) in loop_quotient_terms(quotient)
        regular[_spectral_self_energy_sector(sector)] = polynomial
    end

    return SpectralSelfEnergyKernel{D,S,O,E1,E2,G,Ctx}(
        regular,
        _convert_blocked_terms(D, reduced_blocked_terms(reduced)),
        _convert_trotter_terms(D, reduced_trotter_terms(reduced)),
        target_family(Σ),
        parameters(Σ),
        wigner_context(Σ),
    )
end

"""
Spectral self-energy kernel after evaluating only its occupation factors on a supplied background.

The routed momentum basis, kinematic factor, shell/PV support, perturbative parameter, and any
causal/Trotter provenance remain unchanged. This type does not perform momentum integration or
turn a linewidth integrand into a scalar `Γ`.

!!! warning "Scope"
    The occupation background replaces each occupation atom by one scalar before the routed
    momentum integral. The stored scalar is the coefficient of that integral only for a
    momentum-independent background; otherwise it is the integrand evaluated at one fixed
    phase-space point. For a momentum-dependent distribution integrated over loop momenta,
    use [`MomentumOccupationBackground`](@ref).
"""
const BackgroundSpectralSelfEnergyKernel{V,C,S,O,E1,E2,G,Ctx} = RegularBlockedKernel{
    SpectralSelfEnergySector{S},
    V,
    Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}},
    Vector{TrotterFrequencyState{C,S,E1,E2}},
    S,
    O,
    G,
    Ctx,
    :background_spectral_self_energy,
}

"""Return background-evaluated regular spectral-self-energy integrand coefficients."""
function background_spectral_self_energy_terms(kernel::BackgroundSpectralSelfEnergyKernel)
    return kernel.regular
end
function spectral_self_energy_blocked_terms(kernel::BackgroundSpectralSelfEnergyKernel)
    return kernel.blocked
end
function spectral_self_energy_trotter_terms(kernel::BackgroundSpectralSelfEnergyKernel)
    return kernel.unresolved
end

"""
    evaluate_spectral_self_energy_background(kernel, background)

Evaluate the exact occupation polynomial of every regular spectral-self-energy sector on a typed
`OccupationBackground`. Zero regular sectors are removed canonically. Momentum routing,
derivative kinematics, shell/PV support, and unresolved causal/Trotter branches are preserved.

This operation deliberately stops before loop-momentum integration. For example, evaluating the
first-order two-body-loss kernel `4 n_q` on a constant background `n_q = m` yields the routed
integrand coefficient `4m`; obtaining `Γ = 4γ∫_q n_q` still requires an explicit user-supplied
momentum integration/closure. For a momentum-dependent background the result is only the
integrand at one fixed phase-space point, not the coefficient of the integral (see
[`BackgroundSpectralSelfEnergyKernel`](@ref)).
"""
function evaluate_spectral_self_energy_background(
    kernel::SpectralSelfEnergyKernel{C,S,O,E1,E2,G,Ctx},
    background::PointwiseOccupationBackground{V},
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,V<:Number}
    D = promote_type(C, V)
    regular = Dict{SpectralSelfEnergySector{S},D}()
    for (sector, polynomial) in spectral_self_energy_terms(kernel)
        value = convert(D, evaluate_occupation_polynomial(polynomial, background))
        iszero(value) || (regular[sector] = value)
    end
    return BackgroundSpectralSelfEnergyKernel{D,C,S,O,E1,E2,G,Ctx}(
        regular,
        copy(spectral_self_energy_blocked_terms(kernel)),
        copy(spectral_self_energy_trotter_terms(kernel)),
        target_family(kernel),
        parameters(kernel),
        wigner_context(kernel),
    )
end
