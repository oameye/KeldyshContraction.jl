"""
    OccupationBackground(f, V)
    OccupationBackground(value::V)
    OccupationBackground(f, V, Val(:momentum))

Typed occupation background parameterized by value type `V`, evaluator `F`, and evaluation
mode `Mode` (`:pointwise` or `:momentum`).

- Pointwise (`OccupationBackground(f, V)` or `OccupationBackground(value)`): `f(atom)` maps
  each `OccupationAtom` to a scalar of type `V`. Exact for momentum-independent backgrounds
  or pointwise evaluation at one phase-space point.
- Momentum-dependent (`OccupationBackground(f, V, Val(:momentum))`): `f(family, p)` maps a
  `FieldFamily` and evaluated numeric momentum `p` to a scalar of type `V`. Evaluating a
  kernel returns callable integrands over `basis_momenta`.
"""
struct OccupationBackground{V<:Number,F,Mode}
    evaluator::F
end

const PointwiseOccupationBackground{V,F} = OccupationBackground{V,F,:pointwise}
"""Momentum-dependent alias `OccupationBackground{V,F,:momentum}`."""
const MomentumOccupationBackground{V,F} = OccupationBackground{V,F,:momentum}

function OccupationBackground(evaluator::F, ::Type{V}) where {V<:Number,F}
    return OccupationBackground{V,F,:pointwise}(evaluator)
end
function OccupationBackground(evaluator::F, ::Type{V}, ::Val{:momentum}) where {V<:Number,F}
    return OccupationBackground{V,F,:momentum}(evaluator)
end
function OccupationBackground(value::V) where {V<:Number}
    return OccupationBackground(Returns(value), V)
end
function MomentumOccupationBackground(evaluator::F, ::Type{V}) where {V<:Number,F}
    return OccupationBackground{V,F,:momentum}(evaluator)
end

function Base.isequal(
    a::OccupationBackground{V1,F1,M1}, b::OccupationBackground{V2,F2,M2}
) where {V1,V2,F1,F2,M1,M2}
    return M1 === M2 && V1 === V2 && isequal(a.evaluator, b.evaluator)
end
function Base.:(==)(
    a::OccupationBackground{V1,F1,M1}, b::OccupationBackground{V2,F2,M2}
) where {V1,V2,F1,F2,M1,M2}
    return isequal(a, b)
end
function Base.hash(bg::OccupationBackground{V,F,Mode}, h::UInt) where {V,F,Mode}
    return hash(OccupationBackground, hash((V, Mode, bg.evaluator), h))
end

"""Evaluate one occupation atom in a typed background state."""
function occupation_background_value(
    background::PointwiseOccupationBackground{V}, atom::OccupationAtom
)::V where {V<:Number}
    return convert(V, background.evaluator(atom))
end

"""Evaluate an exact occupation polynomial in a supplied typed background state."""
function evaluate_occupation_polynomial(
    polynomial::OccupationPolynomial{C,S}, background::PointwiseOccupationBackground{V}
) where {C<:Number,S<:Statistics,V<:Number}
    D = promote_type(C, V)
    value = zero(D)
    for (monomial, coefficient) in polynomial
        term = convert(D, coefficient)
        for atom in monomial
            term *= convert(D, occupation_background_value(background, atom))
        end
        value += term
    end
    return value
end

"""
Occupation-space response coefficients evaluated at a supplied background state.

Each entry retains the exact variation channel `δn_a` while replacing its background occupation
polynomial by the corresponding value at `n̄`.
"""
struct BackgroundOccupationLinearization{C<:Number,S<:Statistics}
    terms::Vector{Pair{OccupationAtom{S},C}}

    function BackgroundOccupationLinearization{C,S}(
        terms::Vector{Pair{OccupationAtom{S},C}}, ::Val{:raw}
    ) where {C<:Number,S<:Statistics}
        return new{C,S}(terms)
    end
end

function _canonical_background_occupation_linearization(
    terms::Vector{Pair{OccupationAtom{S},C}}
) where {C<:Number,S<:Statistics}
    isempty(terms) && return BackgroundOccupationLinearization{C,S}(terms, Val(:raw))
    sort!(terms; by=first)
    out = Pair{OccupationAtom{S},C}[]
    sizehint!(out, length(terms))
    for (atom, coefficient) in terms
        iszero(coefficient) && continue
        if !isempty(out) && isequal(first(out[end]), atom)
            combined = last(out[end]) + coefficient
            pop!(out)
            iszero(combined) || push!(out, atom => combined)
        else
            push!(out, atom => coefficient)
        end
    end
    return BackgroundOccupationLinearization{C,S}(out, Val(:raw))
end

function BackgroundOccupationLinearization{C,S}(
    terms::Vector{Pair{OccupationAtom{S},C}}
) where {C<:Number,S<:Statistics}
    return _canonical_background_occupation_linearization(copy(terms))
end

Base.length(linearization::BackgroundOccupationLinearization) = length(linearization.terms)
function Base.isempty(linearization::BackgroundOccupationLinearization)
    return isempty(linearization.terms)
end
Base.iszero(linearization::BackgroundOccupationLinearization) = isempty(linearization.terms)
function Base.iterate(linearization::BackgroundOccupationLinearization)
    return iterate(linearization.terms)
end
function Base.iterate(linearization::BackgroundOccupationLinearization, state)
    return iterate(linearization.terms, state)
end
function Base.eltype(::Type{BackgroundOccupationLinearization{C,S}}) where {C,S}
    return Pair{OccupationAtom{S},C}
end
Base.IteratorSize(::Type{<:BackgroundOccupationLinearization}) = Base.HasLength()

function Base.isequal(
    a::BackgroundOccupationLinearization{C1,S}, b::BackgroundOccupationLinearization{C2,S}
) where {C1,C2,S}
    return isequal(a.terms, b.terms)
end
function Base.:(==)(
    a::BackgroundOccupationLinearization{C1,S}, b::BackgroundOccupationLinearization{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(l::BackgroundOccupationLinearization, h::UInt)
    return hash(BackgroundOccupationLinearization, hash(l.terms, h))
end

"""Return the exact variation-channel coefficients evaluated at the background state."""
function background_occupation_linearization_terms(
    linearization::BackgroundOccupationLinearization
)
    return linearization.terms
end

"""Evaluate an exact occupation-space Fréchet derivative at a supplied background state."""
function evaluate_occupation_linearization(
    linearization::OccupationLinearization{C,S},
    background::PointwiseOccupationBackground{V},
) where {C<:Number,S<:Statistics,V<:Number}
    D = promote_type(C, V)
    terms = Pair{OccupationAtom{S},D}[]
    sizehint!(terms, length(linearization))
    for (atom, polynomial) in linearization
        coefficient = convert(D, evaluate_occupation_polynomial(polynomial, background))
        push!(terms, atom => coefficient)
    end
    return BackgroundOccupationLinearization{D,S}(terms)
end

"""
Regular strict-QP collision response evaluated around a supplied occupation background.

Collision-sector provenance is unchanged. Each sector now carries numerical or symbolic
coefficients multiplying the explicit variation channels `δn_a`.
"""
struct BackgroundLinearizedCollisionKernel{
    C<:Number,S<:Statistics,O,G,Ctx<:AbstractWignerContext
}
    terms::Dict{CollisionKernelSector{S},BackgroundOccupationLinearization{C,S}}
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(::BackgroundLinearizedCollisionKernel{C,S,O}) where {C,S,O} = O
statistics(::BackgroundLinearizedCollisionKernel{C,S}) where {C,S} = S
target_family(kernel::BackgroundLinearizedCollisionKernel) = kernel.target
parameters(kernel::BackgroundLinearizedCollisionKernel) = kernel.parameter
gradient_order(::BackgroundLinearizedCollisionKernel{C,S,O,G}) where {C,S,O,G} = Val(G)
wigner_context(kernel::BackgroundLinearizedCollisionKernel) = kernel.context

"""Return the canonical sector-to-background-response mapping."""
function background_linearized_collision_terms(kernel::BackgroundLinearizedCollisionKernel)
    return kernel.terms
end

Base.length(kernel::BackgroundLinearizedCollisionKernel) = length(kernel.terms)
Base.isempty(kernel::BackgroundLinearizedCollisionKernel) = isempty(kernel.terms)
Base.pairs(kernel::BackgroundLinearizedCollisionKernel) = pairs(kernel.terms)
Base.iterate(kernel::BackgroundLinearizedCollisionKernel) = iterate(kernel.terms)
function Base.iterate(kernel::BackgroundLinearizedCollisionKernel, state)
    return iterate(kernel.terms, state)
end

function Base.isequal(
    a::BackgroundLinearizedCollisionKernel{C1,S,O1,G1,Ctx1},
    b::BackgroundLinearizedCollisionKernel{C2,S,O2,G2,Ctx2},
) where {C1,C2,S,O1,O2,G1,G2,Ctx1,Ctx2}
    return O1 == O2 &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::BackgroundLinearizedCollisionKernel{C1,S},
    b::BackgroundLinearizedCollisionKernel{C2,S},
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(k::BackgroundLinearizedCollisionKernel{C,S,O,G}, h::UInt) where {C,S,O,G}
    return hash(
        BackgroundLinearizedCollisionKernel,
        hash((O, G, k.terms, k.target, k.parameter, k.context), h),
    )
end

"""
Evaluate a symbolic linearized collision kernel at a supplied occupation background.

The same scope as [`OccupationBackground`](@ref) applies: the result is exact for a
momentum-independent background or as a pointwise evaluation at one fixed phase-space point.
"""
function evaluate_collision_background(
    kernel::LinearizedCollisionKernel{C,S,O,G,Ctx},
    background::PointwiseOccupationBackground{V},
) where {C<:Number,S<:Statistics,O,G,Ctx<:AbstractWignerContext,V<:Number}
    D = promote_type(C, V)
    out = Dict{CollisionKernelSector{S},BackgroundOccupationLinearization{D,S}}()
    for (sector, linearization) in linearized_collision_terms(kernel)
        evaluated = evaluate_occupation_linearization(linearization, background)
        iszero(evaluated) || (out[sector] = evaluated)
    end
    return BackgroundLinearizedCollisionKernel{D,S,O,G,Ctx}(
        out, target_family(kernel), parameters(kernel), wigner_context(kernel)
    )
end

"""Linearize a collision kernel and evaluate its coefficients at a supplied background state."""
function linearize_collision_kernel(
    kernel::CollisionKernel, background::PointwiseOccupationBackground
)
    return evaluate_collision_background(linearize_collision_kernel(kernel), background)
end

const _MomentProjectableCollision = Union{
    CollisionKernel,LinearizedCollisionKernel,BackgroundLinearizedCollisionKernel
}

"""
Attach an explicit moment/test-function descriptor to a nonlinear, symbolic-linearized, or
background-evaluated collision kernel.
"""
function project_collision_moment(
    kernel::K, moment::M
) where {K<:_MomentProjectableCollision,M}
    return CollisionMomentProjection{M,K}(moment, kernel)
end

"""Construct the formal particle-number collision moment `Ṅ = ∫ C`."""
function number_moment_projection(kernel::_MomentProjectableCollision)
    return project_collision_moment(kernel, NumberMoment())
end

"""Construct the formal energy collision moment `Ė = ∫ ε_k C`."""
function energy_moment_projection(kernel::_MomentProjectableCollision)
    return project_collision_moment(kernel, EnergyMoment())
end

"""Linearize and background-evaluate the collision carried by a formal moment projection."""
function linearize_collision_moment(
    projection::CollisionMomentProjection{M,K}, background::PointwiseOccupationBackground
) where {M,K<:CollisionKernel}
    linearized = linearize_collision_kernel(projected_collision(projection), background)
    return CollisionMomentProjection{M,typeof(linearized)}(
        moment_test_function(projection), linearized
    )
end

"""Background-evaluate an already symbolic-linearized collision moment projection."""
function linearize_collision_moment(
    projection::CollisionMomentProjection{M,K}, background::PointwiseOccupationBackground
) where {M,K<:LinearizedCollisionKernel}
    linearized = evaluate_collision_background(projected_collision(projection), background)
    return CollisionMomentProjection{M,typeof(linearized)}(
        moment_test_function(projection), linearized
    )
end
