function occupation_background_value(
    background::MomentumOccupationBackground{V}, atom::OccupationAtom, basis_momenta
)::V where {V<:Number}
    p = evaluate_linear_momentum(momentum(atom), basis_momenta)
    return convert(V, background.evaluator(occupation_family(atom), p))
end

function evaluate_occupation_polynomial(
    polynomial::OccupationPolynomial{C,S},
    background::MomentumOccupationBackground{V},
    basis_momenta,
) where {C<:Number,S<:Statistics,V<:Number}
    D = promote_type(C, V)
    value = zero(D)
    for (monomial, coefficient) in polynomial
        term = convert(D, coefficient)
        for atom in monomial
            term *= convert(D, occupation_background_value(background, atom, basis_momenta))
        end
        value += term
    end
    return value
end

function evaluate_occupation_linearization(
    linearization::OccupationLinearization{C,S},
    background::MomentumOccupationBackground{V},
    basis_momenta,
) where {C<:Number,S<:Statistics,V<:Number}
    D = promote_type(C, V)
    terms = Pair{OccupationAtom{S},D}[]
    sizehint!(terms, length(linearization))
    for (atom, polynomial) in linearization
        coefficient = convert(
            D, evaluate_occupation_polynomial(polynomial, background, basis_momenta)
        )
        push!(terms, atom => coefficient)
    end
    return BackgroundOccupationLinearization{D,S}(terms)
end

"""
Callable integrand evaluating an `OccupationPolynomial` on a `MomentumOccupationBackground`
at numeric `basis_momenta`.
"""
struct OccupationPolynomialIntegrand{C<:Number,S<:Statistics,V<:Number,F}
    polynomial::OccupationPolynomial{C,S}
    background::MomentumOccupationBackground{V,F}
end

function Base.isequal(
    a::OccupationPolynomialIntegrand{C1,S,V1,F1},
    b::OccupationPolynomialIntegrand{C2,S,V2,F2},
) where {C1,C2,S,V1,V2,F1,F2}
    return isequal(a.polynomial, b.polynomial) && isequal(a.background, b.background)
end
function Base.:(==)(
    a::OccupationPolynomialIntegrand{C1,S,V1,F1},
    b::OccupationPolynomialIntegrand{C2,S,V2,F2},
) where {C1,C2,S,V1,V2,F1,F2}
    return isequal(a, b)
end
function Base.hash(x::OccupationPolynomialIntegrand, h::UInt)
    return hash(OccupationPolynomialIntegrand, hash((x.polynomial, x.background), h))
end

function (integrand::OccupationPolynomialIntegrand)(basis_momenta)
    return evaluate_occupation_polynomial(
        integrand.polynomial, integrand.background, basis_momenta
    )
end

"""
Callable integrand evaluating an `OccupationLinearization` on a `MomentumOccupationBackground`
at numeric `basis_momenta`.
"""
struct OccupationLinearizationIntegrand{C<:Number,S<:Statistics,V<:Number,F}
    linearization::OccupationLinearization{C,S}
    background::MomentumOccupationBackground{V,F}
end

function Base.isequal(
    a::OccupationLinearizationIntegrand{C1,S,V1,F1},
    b::OccupationLinearizationIntegrand{C2,S,V2,F2},
) where {C1,C2,S,V1,V2,F1,F2}
    return isequal(a.linearization, b.linearization) && isequal(a.background, b.background)
end
function Base.:(==)(
    a::OccupationLinearizationIntegrand{C1,S,V1,F1},
    b::OccupationLinearizationIntegrand{C2,S,V2,F2},
) where {C1,C2,S,V1,V2,F1,F2}
    return isequal(a, b)
end
function Base.hash(x::OccupationLinearizationIntegrand, h::UInt)
    return hash(OccupationLinearizationIntegrand, hash((x.linearization, x.background), h))
end

function (integrand::OccupationLinearizationIntegrand)(basis_momenta)
    return evaluate_occupation_linearization(
        integrand.linearization, integrand.background, basis_momenta
    )
end

"""
Spectral self-energy kernel whose regular sectors are callable integrands over numeric
basis momenta.

All momentum routing, kinematic factors, frequency supports, perturbative parameters, and
unresolved causal/Trotter branches are preserved unchanged.
"""
struct SpectralSelfEnergyIntegrandKernel{
    V<:Number,C<:Number,S<:Statistics,F,O,E1,E2,G,Ctx<:AbstractWignerContext
}
    regular::Dict{SpectralSelfEnergySector{S},OccupationPolynomialIntegrand{C,S,V,F}}
    blocked::Dict{TrotterFrequencyGroupKey{S},TrotterFrequencyBlockedContribution{C,S}}
    unresolved::Vector{TrotterFrequencyState{C,S,E1,E2}}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::SpectralSelfEnergyIntegrandKernel{V,C,S,F,O}) where {V,C,S,F,O} = O
statistics(::SpectralSelfEnergyIntegrandKernel{V,C,S}) where {V,C,S} = S
target_family(kernel::SpectralSelfEnergyIntegrandKernel) = kernel.target
parameters(kernel::SpectralSelfEnergyIntegrandKernel) = kernel.parameter
function gradient_order(
    ::SpectralSelfEnergyIntegrandKernel{V,C,S,F,O,E1,E2,G}
) where {V,C,S,F,O,E1,E2,G}
    return Val(G)
end
wigner_context(kernel::SpectralSelfEnergyIntegrandKernel) = kernel.context

function background_spectral_self_energy_terms(kernel::SpectralSelfEnergyIntegrandKernel)
    return kernel.regular
end
function spectral_self_energy_blocked_terms(kernel::SpectralSelfEnergyIntegrandKernel)
    return kernel.blocked
end
function spectral_self_energy_trotter_terms(kernel::SpectralSelfEnergyIntegrandKernel)
    return kernel.unresolved
end
function Base.isempty(kernel::SpectralSelfEnergyIntegrandKernel)
    return isempty(kernel.regular) && isempty(kernel.blocked) && isempty(kernel.unresolved)
end

function Base.isequal(
    a::SpectralSelfEnergyIntegrandKernel{V1,C1,S,F1,O1,E1a,E2a,G1,Ctx1},
    b::SpectralSelfEnergyIntegrandKernel{V2,C2,S,F2,O2,E1b,E2b,G2,Ctx2},
) where {V1,V2,C1,C2,S,F1,F2,O1,O2,E1a,E1b,E2a,E2b,G1,G2,Ctx1,Ctx2}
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
    a::SpectralSelfEnergyIntegrandKernel{V1,C1,S},
    b::SpectralSelfEnergyIntegrandKernel{V2,C2,S},
) where {V1,V2,C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    k::SpectralSelfEnergyIntegrandKernel{V,C,S,F,O,E1,E2,G}, h::UInt
) where {V,C,S,F,O,E1,E2,G}
    return hash(
        SpectralSelfEnergyIntegrandKernel,
        hash(
            (O, G, k.regular, k.blocked, k.unresolved, k.target, k.parameter, k.context), h
        ),
    )
end

function evaluate_spectral_self_energy_background(
    kernel::SpectralSelfEnergyKernel{C,S,O,E1,E2,G,Ctx},
    background::MomentumOccupationBackground{V,F},
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext,V<:Number,F}
    regular = Dict{SpectralSelfEnergySector{S},OccupationPolynomialIntegrand{C,S,V,F}}()
    for (sector, polynomial) in spectral_self_energy_terms(kernel)
        regular[sector] = OccupationPolynomialIntegrand(polynomial, background)
    end
    return SpectralSelfEnergyIntegrandKernel{V,C,S,F,O,E1,E2,G,Ctx}(
        regular,
        copy(spectral_self_energy_blocked_terms(kernel)),
        copy(spectral_self_energy_trotter_terms(kernel)),
        target_family(kernel),
        parameters(kernel),
        wigner_context(kernel),
    )
end

"""
Linearized collision kernel whose sectors carry callable integrands over numeric basis
momenta for a momentum-dependent occupation background.
"""
struct LinearizedCollisionIntegrandKernel{
    V<:Number,C<:Number,S<:Statistics,F,O,G,Ctx<:AbstractWignerContext
}
    terms::Dict{CollisionKernelSector{S},OccupationLinearizationIntegrand{C,S,V,F}}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::LinearizedCollisionIntegrandKernel{V,C,S,F,O}) where {V,C,S,F,O} = O
statistics(::LinearizedCollisionIntegrandKernel{V,C,S}) where {V,C,S} = S
target_family(kernel::LinearizedCollisionIntegrandKernel) = kernel.target
parameters(kernel::LinearizedCollisionIntegrandKernel) = kernel.parameter
function gradient_order(
    ::LinearizedCollisionIntegrandKernel{V,C,S,F,O,G}
) where {V,C,S,F,O,G}
    return Val(G)
end
wigner_context(kernel::LinearizedCollisionIntegrandKernel) = kernel.context

function background_linearized_collision_terms(kernel::LinearizedCollisionIntegrandKernel)
    return kernel.terms
end

Base.length(kernel::LinearizedCollisionIntegrandKernel) = length(kernel.terms)
Base.isempty(kernel::LinearizedCollisionIntegrandKernel) = isempty(kernel.terms)

function Base.isequal(
    a::LinearizedCollisionIntegrandKernel{V1,C1,S,F1,O1,G1,Ctx1},
    b::LinearizedCollisionIntegrandKernel{V2,C2,S,F2,O2,G2,Ctx2},
) where {V1,V2,C1,C2,S,F1,F2,O1,O2,G1,G2,Ctx1,Ctx2}
    return O1 == O2 &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::LinearizedCollisionIntegrandKernel{V1,C1,S},
    b::LinearizedCollisionIntegrandKernel{V2,C2,S},
) where {V1,V2,C1,C2,S}
    return isequal(a, b)
end
function Base.hash(
    k::LinearizedCollisionIntegrandKernel{V,C,S,F,O,G}, h::UInt
) where {V,C,S,F,O,G}
    return hash(
        LinearizedCollisionIntegrandKernel,
        hash((O, G, k.terms, k.target, k.parameter, k.context), h),
    )
end

function evaluate_collision_background(
    kernel::LinearizedCollisionKernel{C,S,O,G,Ctx},
    background::MomentumOccupationBackground{V,F},
) where {C<:Number,S<:Statistics,O,G,Ctx<:AbstractWignerContext,V<:Number,F}
    out = Dict{CollisionKernelSector{S},OccupationLinearizationIntegrand{C,S,V,F}}()
    for (sector, linearization) in linearized_collision_terms(kernel)
        out[sector] = OccupationLinearizationIntegrand(linearization, background)
    end
    return LinearizedCollisionIntegrandKernel{V,C,S,F,O,G,Ctx}(
        out, target_family(kernel), parameters(kernel), wigner_context(kernel)
    )
end

function linearize_collision_kernel(
    kernel::CollisionKernel, background::MomentumOccupationBackground
)
    return evaluate_collision_background(linearize_collision_kernel(kernel), background)
end

function linearize_collision_moment(
    projection::CollisionMomentProjection{M,K}, background::MomentumOccupationBackground
) where {M,K<:CollisionKernel}
    linearized = linearize_collision_kernel(projected_collision(projection), background)
    return CollisionMomentProjection{M,typeof(linearized)}(
        moment_test_function(projection), linearized
    )
end

function linearize_collision_moment(
    projection::CollisionMomentProjection{M,K}, background::MomentumOccupationBackground
) where {M,K<:LinearizedCollisionKernel}
    linearized = evaluate_collision_background(projected_collision(projection), background)
    return CollisionMomentProjection{M,typeof(linearized)}(
        moment_test_function(projection), linearized
    )
end

function project_collision_moment(
    kernel::K, moment::M
) where {K<:LinearizedCollisionIntegrandKernel,M}
    return CollisionMomentProjection{M,K}(moment, kernel)
end

function number_moment_projection(kernel::LinearizedCollisionIntegrandKernel)
    return project_collision_moment(kernel, NumberMoment())
end

function energy_moment_projection(kernel::LinearizedCollisionIntegrandKernel)
    return project_collision_moment(kernel, EnergyMoment())
end

"""
    MomentumPerturbationClosure(evaluator, V)

Typed right-basis perturbation closure evaluated at numeric momentum.

The evaluator receives `(right, family::FieldFamily, p)` where `p` is the evaluated numeric
momentum of the variation channel `δn_a`, and returns a value convertible to `V`.
"""
struct MomentumPerturbationClosure{V<:Number,F}
    evaluator::F
end

function MomentumPerturbationClosure(evaluator::F, ::Type{V}) where {V<:Number,F}
    return MomentumPerturbationClosure{V,F}(evaluator)
end

function perturbation_amplitude(
    closure::MomentumPerturbationClosure{V}, right, atom::OccupationAtom, basis_momenta
)::V where {V<:Number}
    p = evaluate_linear_momentum(momentum(atom), basis_momenta)
    return convert(V, closure.evaluator(right, occupation_family(atom), p))
end

"""
Callable integrand evaluating the closed linearized collision response
`Σ_a (∂C_s/∂n_a)[n̄](p) * ψ_right(a, p)` at numeric `basis_momenta`.
"""
struct ClosedCollisionResponseIntegrand{C<:Number,S<:Statistics,V<:Number,F,R,A<:Number,G}
    linearization::OccupationLinearization{C,S}
    background::MomentumOccupationBackground{V,F}
    right::R
    closure::MomentumPerturbationClosure{A,G}
end

function _evaluate_closed_collision_response(
    integrand::ClosedCollisionResponseIntegrand{C,S,V,F,R,A,G}, basis_momenta
) where {C<:Number,S<:Statistics,V<:Number,F,R,A<:Number,G}
    D = promote_type(C, V, A)
    total = zero(D)
    for (atom, polynomial) in integrand.linearization
        amplitude = perturbation_amplitude(
            integrand.closure, integrand.right, atom, basis_momenta
        )
        iszero(amplitude) && continue
        coefficient = evaluate_occupation_polynomial(
            polynomial, integrand.background, basis_momenta
        )
        total += convert(D, coefficient) * convert(D, amplitude)
    end
    return total
end

function (integrand::ClosedCollisionResponseIntegrand)(basis_momenta)
    return _evaluate_closed_collision_response(integrand, basis_momenta)
end

"""
    MomentumProjectionFunctional(evaluator, V)

Typed left projection functional operating on a callable collision-response integrand.

Its evaluator receives `(left, sector, integrand)`, where `integrand(basis_momenta)`
evaluates the closed collision response `Σ_a c_{s,a}(basis_momenta) ψ_j(a, basis_momenta)`
pointwise. The functional performs the explicit phase-space integration over `basis_momenta`
and returns a scalar convertible to `V`.
"""
struct MomentumProjectionFunctional{V<:Number,F}
    evaluator::F
end

function MomentumProjectionFunctional(evaluator::F, ::Type{V}) where {V<:Number,F}
    return MomentumProjectionFunctional{V,F}(evaluator)
end

"""Apply the explicit left projection functional to one closed collision-response integrand."""
function project_collision_integrand(
    functional::MomentumProjectionFunctional{V}, left, sector, integrand
)::V where {V<:Number}
    return convert(V, functional.evaluator(left, sector, integrand))
end

function _projected_integrand_entry(
    kernel::LinearizedCollisionIntegrandKernel,
    left,
    right,
    closure::MomentumPerturbationClosure,
    functional::MomentumProjectionFunctional{V},
)::V where {V<:Number}
    entry = zero(V)
    for (sector, integrand) in background_linearized_collision_terms(kernel)
        closed = ClosedCollisionResponseIntegrand(
            integrand.linearization, integrand.background, right, closure
        )
        entry += project_collision_integrand(functional, left, sector, closed)
    end
    return entry
end

function projected_collision_matrix(
    kernel::LinearizedCollisionIntegrandKernel,
    basis::CollisionProjectionBasis,
    closure::MomentumPerturbationClosure,
    functional::MomentumProjectionFunctional{V},
) where {V<:Number}
    return _assemble_projected_matrix(
        (left, right) ->
            _projected_integrand_entry(kernel, left, right, closure, functional),
        basis,
        V,
    )
end
