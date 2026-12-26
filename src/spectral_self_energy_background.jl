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
struct BackgroundSpectralSelfEnergyKernel{
    V<:Number,C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext
}
    regular::Dict{SpectralSelfEnergySector{S},V}
    blocked::Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}}
    unresolved::Vector{TrotterFrequencyState{C,S,E1,E2}}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::BackgroundSpectralSelfEnergyKernel{V,C,S,O}) where {V,C,S,O} = O
statistics(::BackgroundSpectralSelfEnergyKernel{V,C,S}) where {V,C,S} = S
target_family(kernel::BackgroundSpectralSelfEnergyKernel) = kernel.target
parameters(kernel::BackgroundSpectralSelfEnergyKernel) = kernel.parameter
function gradient_order(
    ::BackgroundSpectralSelfEnergyKernel{V,C,S,O,E1,E2,G}
) where {V,C,S,O,E1,E2,G}
    return Val(G)
end
wigner_context(kernel::BackgroundSpectralSelfEnergyKernel) = kernel.context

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

function Base.isempty(kernel::BackgroundSpectralSelfEnergyKernel)
    return isempty(kernel.regular) && isempty(kernel.blocked) && isempty(kernel.unresolved)
end
Base.length(kernel::BackgroundSpectralSelfEnergyKernel) = length(kernel.regular)
Base.pairs(kernel::BackgroundSpectralSelfEnergyKernel) = pairs(kernel.regular)
Base.iterate(kernel::BackgroundSpectralSelfEnergyKernel) = iterate(kernel.regular)
function Base.iterate(kernel::BackgroundSpectralSelfEnergyKernel, state)
    return iterate(kernel.regular, state)
end

function Base.isequal(
    a::BackgroundSpectralSelfEnergyKernel{V1,C1,S,O1,E1a,E2a,G1,Ctx1},
    b::BackgroundSpectralSelfEnergyKernel{V2,C2,S,O2,E1b,E2b,G2,Ctx2},
) where {V1,V2,C1,C2,S,O1,O2,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
    return O1 == O2 &&
           G1 == G2 &&
           isequal(a.regular, b.regular) &&
           isequal(a.blocked, b.blocked) &&
           isequal(a.unresolved, b.unresolved) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::BackgroundSpectralSelfEnergyKernel{V1,C1,S},
    b::BackgroundSpectralSelfEnergyKernel{V2,C2,S},
) where {V1,V2,C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    k::BackgroundSpectralSelfEnergyKernel{V,C,S,O,E1,E2,G}, h::UInt
) where {V,C,S,O,E1,E2,G}
    return hash(
        BackgroundSpectralSelfEnergyKernel,
        hash(
            (O, G, k.regular, k.blocked, k.unresolved, k.target, k.parameter, k.context), h
        ),
    )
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
