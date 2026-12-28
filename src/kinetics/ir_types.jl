"""
Unified parametric IR containers shared across the kinetic, strict-quasiparticle, and
finite-width collision stages.

Each domain stage exposes concrete `const` aliases parameterized by a semantic `Tag` symbol so
distinct stages remain type-disjoint while sharing exact algebraic, equality, hashing, and
iteration implementations.
"""

"""Abstract center-coordinate context for Wigner/kinetic expressions."""
abstract type AbstractWignerContext end

"""Center-coordinate context for homogeneous (translation-invariant) Wigner representations."""
struct HomogeneousWignerContext <: AbstractWignerContext
    center_coordinate::Nothing
end
HomogeneousWignerContext() = HomogeneousWignerContext(nothing)
function Base.isequal(a::HomogeneousWignerContext, b::HomogeneousWignerContext)
    return isequal(a.center_coordinate, b.center_coordinate)
end
Base.:(==)(a::HomogeneousWignerContext, b::HomogeneousWignerContext) = isequal(a, b)
function Base.hash(context::HomogeneousWignerContext, h::UInt)
    return hash(HomogeneousWignerContext, hash(context.center_coordinate, h))
end

"""Center-coordinate context for inhomogeneous Wigner representations."""
struct InhomogeneousWignerContext <: AbstractWignerContext
    center_coordinate::Symbol
end
InhomogeneousWignerContext() = InhomogeneousWignerContext(:X)
function Base.isequal(a::InhomogeneousWignerContext, b::InhomogeneousWignerContext)
    return isequal(a.center_coordinate, b.center_coordinate)
end
Base.:(==)(a::InhomogeneousWignerContext, b::InhomogeneousWignerContext) = isequal(a, b)
function Base.hash(context::InhomogeneousWignerContext, h::UInt)
    return hash(InhomogeneousWignerContext, hash(context.center_coordinate, h))
end

"""
One field-family and routed-momentum atom tagged by kinetic stage (`:dispersion`,
`:statistical`, `:occupation`, or `:spectral_line`).
"""
struct ModeAtom{S<:Statistics,Tag}
    family::FieldFamily{S}
    momentum::LinearMomentum
end

statistics(::ModeAtom{S}) where {S<:Statistics} = S
field_family(atom::ModeAtom) = atom.family
momentum(atom::ModeAtom) = atom.momentum

function Base.isequal(
    a::ModeAtom{S1,Tag1}, b::ModeAtom{S2,Tag2}
) where {S1<:Statistics,S2<:Statistics,Tag1,Tag2}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           isequal(a.family, b.family) &&
           isequal(a.momentum, b.momentum)
end
Base.:(==)(a::ModeAtom, b::ModeAtom) = isequal(a, b)
function Base.hash(atom::ModeAtom{S,Tag}, h::UInt) where {S<:Statistics,Tag}
    return hash(atom.momentum, hash(atom.family, hash(Tag, hash(ModeAtom, h))))
end
function Base.isless(a::ModeAtom{S,Tag}, b::ModeAtom{S,Tag}) where {S<:Statistics,Tag}
    isequal(a.family, b.family) || return isless(a.family, b.family)
    isequal(a.momentum, b.momentum) && return false
    return _linear_momentum_isless(a.momentum, b.momentum)
end

"""Canonical commutative monomial in tagged `ModeAtom{S,Tag}` factors."""
struct ModeMonomial{S<:Statistics,Tag}
    factors::Vector{ModeAtom{S,Tag}}

    function ModeMonomial{S,Tag}(
        factors::Vector{ModeAtom{S,Tag}}, ::Val{:raw}
    ) where {S<:Statistics,Tag}
        return new{S,Tag}(factors)
    end
end

function ModeMonomial{S,Tag}() where {S<:Statistics,Tag}
    return ModeMonomial{S,Tag}(ModeAtom{S,Tag}[], Val(:raw))
end

function _canonical_mode_monomial(
    factors::AbstractVector{ModeAtom{S,Tag}}
) where {S<:Statistics,Tag}
    canonical = collect(factors)
    stable_sort!(canonical)
    return ModeMonomial{S,Tag}(canonical, Val(:raw))
end

Base.length(monomial::ModeMonomial) = length(monomial.factors)
Base.isempty(monomial::ModeMonomial) = isempty(monomial.factors)
Base.iterate(monomial::ModeMonomial) = iterate(monomial.factors)
Base.iterate(monomial::ModeMonomial, state) = iterate(monomial.factors, state)
Base.eltype(::Type{ModeMonomial{S,Tag}}) where {S,Tag} = ModeAtom{S,Tag}
Base.IteratorSize(::Type{<:ModeMonomial}) = Base.HasLength()

function Base.isequal(
    a::ModeMonomial{S1,Tag1}, b::ModeMonomial{S2,Tag2}
) where {S1<:Statistics,S2<:Statistics,Tag1,Tag2}
    return S1 === S2 && Tag1 === Tag2 && isequal(a.factors, b.factors)
end
Base.:(==)(a::ModeMonomial, b::ModeMonomial) = isequal(a, b)
function Base.hash(monomial::ModeMonomial{S,Tag}, h::UInt) where {S<:Statistics,Tag}
    return hash(monomial.factors, hash(Tag, hash(ModeMonomial, h)))
end
function Base.isless(
    a::ModeMonomial{S,Tag}, b::ModeMonomial{S,Tag}
) where {S<:Statistics,Tag}
    n = min(length(a), length(b))
    @inbounds for i in 1:n
        ai = a.factors[i]
        bi = b.factors[i]
        isequal(ai, bi) || return isless(ai, bi)
    end
    return length(a) < length(b)
end
function Base.:*(a::ModeMonomial{S,Tag}, b::ModeMonomial{S,Tag}) where {S<:Statistics,Tag}
    return _canonical_mode_monomial(vcat(a.factors, b.factors))
end

"""Canonical finite polynomial in tagged `ModeMonomial{S,Tag}` terms."""
struct ModePolynomial{C<:Number,S<:Statistics,Tag}
    terms::Vector{Pair{ModeMonomial{S,Tag},C}}

    function ModePolynomial{C,S,Tag}(
        terms::Vector{Pair{ModeMonomial{S,Tag},C}}, ::Val{:raw}
    ) where {C<:Number,S<:Statistics,Tag}
        return new{C,S,Tag}(terms)
    end
end

function ModePolynomial{C,S,Tag}() where {C<:Number,S<:Statistics,Tag}
    return ModePolynomial{C,S,Tag}(Pair{ModeMonomial{S,Tag},C}[], Val(:raw))
end

function _canonical_mode_polynomial(
    terms::Vector{Pair{ModeMonomial{S,Tag},C}}
) where {C<:Number,S<:Statistics,Tag}
    isempty(terms) && return ModePolynomial{C,S,Tag}()
    stable_sort_by!(terms, first)
    out = Pair{ModeMonomial{S,Tag},C}[]
    sizehint!(out, length(terms))
    for (monomial, coefficient) in terms
        iszero(coefficient) && continue
        if !isempty(out) && isequal(first(out[end]), monomial)
            combined = _simplify(last(out[end]) + coefficient)
            pop!(out)
            iszero(combined) || push!(out, monomial => combined)
        else
            push!(out, monomial => coefficient)
        end
    end
    return ModePolynomial{C,S,Tag}(out, Val(:raw))
end

function ModePolynomial{C,S,Tag}(
    terms::Vector{Pair{ModeMonomial{S,Tag},C}}
) where {C<:Number,S<:Statistics,Tag}
    return _canonical_mode_polynomial(copy(terms))
end

function _singleton_mode_polynomial(
    atom::ModeAtom{S,Tag}, coefficient::C
) where {C<:Number,S<:Statistics,Tag}
    monomial = _canonical_mode_monomial(ModeAtom{S,Tag}[atom])
    return ModePolynomial{C,S,Tag}([monomial => coefficient])
end

Base.length(polynomial::ModePolynomial) = length(polynomial.terms)
Base.isempty(polynomial::ModePolynomial) = isempty(polynomial.terms)
Base.iszero(polynomial::ModePolynomial) = isempty(polynomial.terms)
Base.iterate(polynomial::ModePolynomial) = iterate(polynomial.terms)
Base.iterate(polynomial::ModePolynomial, state) = iterate(polynomial.terms, state)
function Base.eltype(::Type{ModePolynomial{C,S,Tag}}) where {C,S,Tag}
    return Pair{ModeMonomial{S,Tag},C}
end
Base.IteratorSize(::Type{<:ModePolynomial}) = Base.HasLength()

function Base.isequal(
    a::ModePolynomial{C1,S1,Tag1}, b::ModePolynomial{C2,S2,Tag2}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics,Tag1,Tag2}
    return S1 === S2 && Tag1 === Tag2 && isequal(a.terms, b.terms)
end
Base.:(==)(a::ModePolynomial, b::ModePolynomial) = isequal(a, b)
function Base.hash(
    polynomial::ModePolynomial{C,S,Tag}, h::UInt
) where {C<:Number,S<:Statistics,Tag}
    return hash(polynomial.terms, hash(Tag, hash(ModePolynomial, h)))
end

function Base.zero(::Type{ModePolynomial{C,S,Tag}}) where {C<:Number,S<:Statistics,Tag}
    return ModePolynomial{C,S,Tag}()
end
Base.zero(polynomial::ModePolynomial) = zero(typeof(polynomial))
function Base.one(::Type{ModePolynomial{C,S,Tag}}) where {C<:Number,S<:Statistics,Tag}
    monomial = ModeMonomial{S,Tag}()
    return ModePolynomial{C,S,Tag}([monomial => one(C)])
end
Base.one(polynomial::ModePolynomial) = one(typeof(polynomial))

function Base.:+(
    a::ModePolynomial{C1,S,Tag}, b::ModePolynomial{C2,S,Tag}
) where {C1<:Number,C2<:Number,S<:Statistics,Tag}
    D = promote_type(C1, C2)
    terms = Pair{ModeMonomial{S,Tag},D}[]
    sizehint!(terms, length(a) + length(b))
    for (monomial, coefficient) in a
        push!(terms, monomial => convert(D, coefficient))
    end
    for (monomial, coefficient) in b
        push!(terms, monomial => convert(D, coefficient))
    end
    return _canonical_mode_polynomial(terms)
end

function Base.:-(polynomial::ModePolynomial{C,S,Tag}) where {C<:Number,S<:Statistics,Tag}
    return (-one(C)) * polynomial
end
function Base.:-(
    a::ModePolynomial{C1,S,Tag}, b::ModePolynomial{C2,S,Tag}
) where {C1<:Number,C2<:Number,S<:Statistics,Tag}
    return a + (-b)
end

function Base.:*(
    a::ModePolynomial{C1,S,Tag}, b::ModePolynomial{C2,S,Tag}
) where {C1<:Number,C2<:Number,S<:Statistics,Tag}
    D = promote_type(C1, C2)
    terms = Pair{ModeMonomial{S,Tag},D}[]
    sizehint!(terms, length(a) * length(b))
    for (ma, ca) in a, (mb, cb) in b
        push!(terms, ma * mb => convert(D, ca) * convert(D, cb))
    end
    return _canonical_mode_polynomial(terms)
end

function Base.:*(
    coefficient::D, polynomial::ModePolynomial{C,S,Tag}
) where {D<:Number,C<:Number,S<:Statistics,Tag}
    P = promote_type(C, D)
    terms = Pair{ModeMonomial{S,Tag},P}[
        monomial => convert(P, coefficient) * convert(P, value) for
        (monomial, value) in polynomial
    ]
    return _canonical_mode_polynomial(terms)
end
Base.:*(polynomial::ModePolynomial, coefficient::Number) = coefficient * polynomial

"""
Physical phase-space sector tagged by stage (`:reduced`, `:kernel`, or
`:spectral_self_energy`), carrying exact parameter, momentum-basis, kinematic, and
frequency-support identity.
"""
struct PhaseSpaceSector{S<:Statistics,Sup,Tag}
    parameter::ParameterMonomial
    basis::MomentumBasis
    external_momentum::MomentumVariable
    kinematic::MomentumPolynomial{ComplexRationals}
    support::Sup
end

statistics(::PhaseSpaceSector{S}) where {S<:Statistics} = S
parameters(sector::PhaseSpaceSector) = sector.parameter
momentum_basis(sector::PhaseSpaceSector) = sector.basis
external_wigner_momentum(sector::PhaseSpaceSector) = sector.external_momentum
kinematic_factor(sector::PhaseSpaceSector) = sector.kinematic
frequency_support(sector::PhaseSpaceSector) = sector.support

function Base.NamedTuple(sector::PhaseSpaceSector)
    return (
        parameter=sector.parameter,
        basis=sector.basis,
        external_momentum=sector.external_momentum,
        kinematic=sector.kinematic,
        support=sector.support,
    )
end

function Base.isequal(
    a::PhaseSpaceSector{S1,Sup1,Tag1}, b::PhaseSpaceSector{S2,Sup2,Tag2}
) where {S1<:Statistics,S2<:Statistics,Sup1,Sup2,Tag1,Tag2}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.basis, b.basis) &&
           isequal(a.external_momentum, b.external_momentum) &&
           isequal(a.kinematic, b.kinematic) &&
           isequal(a.support, b.support)
end
Base.:(==)(a::PhaseSpaceSector, b::PhaseSpaceSector) = isequal(a, b)
function Base.hash(
    sector::PhaseSpaceSector{S,Sup,Tag}, h::UInt
) where {S<:Statistics,Sup,Tag}
    h = hash(Tag, hash(PhaseSpaceSector, h))
    h = hash(sector.parameter, h)
    h = hash(sector.basis, h)
    h = hash(sector.external_momentum, h)
    h = hash(sector.kinematic, h)
    return hash(sector.support, h)
end

"""
Concrete dictionary of tagged kinetic/frequency terms paired with a `WignerContext`.
"""
struct ContextExpression{K,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    terms::Dict{K,C}
    context::Ctx
end

function ContextExpression{K,C,S,G,Ctx,Tag}(
    context::Ctx
) where {K,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    return ContextExpression{K,C,S,G,Ctx,Tag}(Dict{K,C}(), context)
end

statistics(::ContextExpression{K,C,S}) where {K,C,S} = S
gradient_order(::ContextExpression{K,C,S,G}) where {K,C,S,G} = Val(G)
wigner_context(expression::ContextExpression) = expression.context
Base.length(expression::ContextExpression) = length(expression.terms)
Base.isempty(expression::ContextExpression) = isempty(expression.terms)
Base.iszero(expression::ContextExpression) = isempty(expression.terms)
Base.iterate(expression::ContextExpression) = iterate(expression.terms)
Base.iterate(expression::ContextExpression, state) = iterate(expression.terms, state)
Base.pairs(expression::ContextExpression) = pairs(expression.terms)
function Base.eltype(::Type{ContextExpression{K,C,S,G,Ctx,Tag}}) where {K,C,S,G,Ctx,Tag}
    return Pair{K,C}
end

function Base.isequal(
    a::ContextExpression{Ka,C1,S1,G1,Ctx1,Tag1}, b::ContextExpression{Kb,C2,S2,G2,Ctx2,Tag2}
) where {
    Ka,
    Kb,
    C1<:Number,
    C2<:Number,
    S1<:Statistics,
    S2<:Statistics,
    G1,
    G2,
    Ctx1<:AbstractWignerContext,
    Ctx2<:AbstractWignerContext,
    Tag1,
    Tag2,
}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::ContextExpression, b::ContextExpression) = isequal(a, b)
function Base.hash(
    expr::ContextExpression{K,C,S,G,Ctx,Tag}, h::UInt
) where {K,C,S,G,Ctx,Tag}
    return hash(Tag, hash(ContextExpression, hash((G, expr.terms, expr.context), h)))
end

function Base.push!(
    expression::ContextExpression{K,C,S,G,Ctx,Tag}, term::K, coefficient::Number
) where {K,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    value = _simplify(convert(C, coefficient))
    iszero(value) && return expression
    if haskey(expression.terms, term)
        combined = _simplify(expression.terms[term] + value)
        if iszero(combined)
            delete!(expression.terms, term)
        else
            expression.terms[term] = combined
        end
    else
        expression.terms[term] = value
    end
    return expression
end

function Base.:+(
    a::ContextExpression{K,C1,S,G,Ctx,Tag}, b::ContextExpression{K,C2,S,G,Ctx,Tag}
) where {K,C1<:Number,C2<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    isequal(a.context, b.context) ||
        throw(ArgumentError("cannot add expressions with different Wigner contexts"))
    D = promote_type(C1, C2)
    out = ContextExpression{K,D,S,G,Ctx,Tag}(a.context)
    for (term, coefficient) in a
        push!(out, term, convert(D, coefficient))
    end
    for (term, coefficient) in b
        push!(out, term, convert(D, coefficient))
    end
    return out
end

function Base.:*(
    prefactor::P, expression::ContextExpression{K,C,S,G,Ctx,Tag}
) where {P<:Number,K,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    D = promote_type(P, C)
    out = ContextExpression{K,D,S,G,Ctx,Tag}(expression.context)
    p = convert(D, prefactor)
    for (term, coefficient) in expression
        push!(out, term, p * convert(D, coefficient))
    end
    return out
end
Base.:*(expression::ContextExpression, prefactor::Number) = prefactor * expression
function Base.:-(expression::ContextExpression{K,C}) where {K,C<:Number}
    return -one(C) * expression
end
function Base.:-(
    a::ContextExpression{K,C1,S,G,Ctx,Tag}, b::ContextExpression{K,C2,S,G,Ctx,Tag}
) where {K,C1<:Number,C2<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    return a + (-b)
end

"""
Exact affine Kadanoff--Baym collision `I_coll = I_0 + F_target(k) I_1` tagged by stage.
"""
struct AffineCollision{Expr,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    offset::Expr
    distribution_coefficient::Expr
    order::Int
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(collision::AffineCollision) = collision.order
statistics(::AffineCollision{Expr,C,S}) where {Expr,C,S} = S
parameters(collision::AffineCollision) = collision.parameter
gradient_order(::AffineCollision{Expr,C,S,G}) where {Expr,C,S,G} = Val(G)
wigner_context(collision::AffineCollision) = collision.context
target_family(collision::AffineCollision) = collision.target
collision_offset(collision::AffineCollision) = collision.offset
function collision_distribution_coefficient(collision::AffineCollision)
    return collision.distribution_coefficient
end

function Base.isequal(
    a::AffineCollision{Ea,C1,S1,G1,Ctx1,Tag1}, b::AffineCollision{Eb,C2,S2,G2,Ctx2,Tag2}
) where {
    Ea,
    Eb,
    C1<:Number,
    C2<:Number,
    S1<:Statistics,
    S2<:Statistics,
    G1,
    G2,
    Ctx1<:AbstractWignerContext,
    Ctx2<:AbstractWignerContext,
    Tag1,
    Tag2,
}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           a.order == b.order &&
           G1 == G2 &&
           isequal(a.offset, b.offset) &&
           isequal(a.distribution_coefficient, b.distribution_coefficient) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::AffineCollision, b::AffineCollision) = isequal(a, b)
function Base.hash(
    c::AffineCollision{Expr,C,S,G,Ctx,Tag}, h::UInt
) where {Expr,C,S,G,Ctx,Tag}
    return hash(
        Tag,
        hash(
            AffineCollision,
            hash(
                (
                    c.order,
                    G,
                    c.offset,
                    c.distribution_coefficient,
                    c.target,
                    c.parameter,
                    c.context,
                ),
                h,
            ),
        ),
    )
end

"""
Regular-plus-blocked kernel container tagged by stage (`:reduced_collision`,
`:spectral_self_energy`, `:background_spectral_self_energy`, or
`:integrand_spectral_self_energy`).
"""
struct RegularBlockedKernel{K,V,B,U,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    regular::Dict{K,V}
    blocked::B
    unresolved::U
    order::Int
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(kernel::RegularBlockedKernel) = kernel.order
statistics(::RegularBlockedKernel{K,V,B,U,S}) where {K,V,B,U,S} = S
target_family(kernel::RegularBlockedKernel) = kernel.target
parameters(kernel::RegularBlockedKernel) = kernel.parameter
gradient_order(::RegularBlockedKernel{K,V,B,U,S,G}) where {K,V,B,U,S,G} = Val(G)
wigner_context(kernel::RegularBlockedKernel) = kernel.context

function Base.isempty(kernel::RegularBlockedKernel)
    return isempty(kernel.regular) && isempty(kernel.blocked) && isempty(kernel.unresolved)
end
Base.length(kernel::RegularBlockedKernel) = length(kernel.regular)
Base.pairs(kernel::RegularBlockedKernel) = pairs(kernel.regular)
Base.iterate(kernel::RegularBlockedKernel) = iterate(kernel.regular)
Base.iterate(kernel::RegularBlockedKernel, state) = iterate(kernel.regular, state)

function Base.isequal(
    a::RegularBlockedKernel{Ka,Va,Ba,Ua,S1,G1,Ctx1,Tag1},
    b::RegularBlockedKernel{Kb,Vb,Bb,Ub,S2,G2,Ctx2,Tag2},
) where {
    Ka,
    Kb,
    Va,
    Vb,
    Ba,
    Bb,
    Ua,
    Ub,
    S1<:Statistics,
    S2<:Statistics,
    G1,
    G2,
    Ctx1<:AbstractWignerContext,
    Ctx2<:AbstractWignerContext,
    Tag1,
    Tag2,
}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           a.order == b.order &&
           G1 == G2 &&
           isequal(a.regular, b.regular) &&
           isequal(a.blocked, b.blocked) &&
           isequal(a.unresolved, b.unresolved) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::RegularBlockedKernel, b::RegularBlockedKernel) = isequal(a, b)
function Base.hash(
    k::RegularBlockedKernel{K,V,B,U,S,G,Ctx,Tag}, h::UInt
) where {K,V,B,U,S,G,Ctx,Tag}
    return hash(
        Tag,
        hash(
            RegularBlockedKernel,
            hash(
                (
                    k.order,
                    G,
                    k.regular,
                    k.blocked,
                    k.unresolved,
                    k.target,
                    k.parameter,
                    k.context,
                ),
                h,
            ),
        ),
    )
end

"""
Phase-space collision kernel container tagged by stage (`:collision`, `:linearized`,
`:background_linearized`, or `:integrand_linearized`).
"""
struct CollisionKernelData{K,V,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    terms::Dict{K,V}
    order::Int
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
end

order(kernel::CollisionKernelData) = kernel.order
statistics(::CollisionKernelData{K,V,S}) where {K,V,S} = S
target_family(kernel::CollisionKernelData) = kernel.target
parameters(kernel::CollisionKernelData) = kernel.parameter
gradient_order(::CollisionKernelData{K,V,S,G}) where {K,V,S,G} = Val(G)
wigner_context(kernel::CollisionKernelData) = kernel.context
Base.length(kernel::CollisionKernelData) = length(kernel.terms)
Base.isempty(kernel::CollisionKernelData) = isempty(kernel.terms)
Base.pairs(kernel::CollisionKernelData) = pairs(kernel.terms)
Base.iterate(kernel::CollisionKernelData) = iterate(kernel.terms)
Base.iterate(kernel::CollisionKernelData, state) = iterate(kernel.terms, state)

function Base.isequal(
    a::CollisionKernelData{Ka,Va,S1,G1,Ctx1,Tag1},
    b::CollisionKernelData{Kb,Vb,S2,G2,Ctx2,Tag2},
) where {
    Ka,
    Kb,
    Va,
    Vb,
    S1<:Statistics,
    S2<:Statistics,
    G1,
    G2,
    Ctx1<:AbstractWignerContext,
    Ctx2<:AbstractWignerContext,
    Tag1,
    Tag2,
}
    return S1 === S2 &&
           Tag1 === Tag2 &&
           a.order == b.order &&
           G1 == G2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::CollisionKernelData, b::CollisionKernelData) = isequal(a, b)
function Base.hash(k::CollisionKernelData{K,V,S,G,Ctx,Tag}, h::UInt) where {K,V,S,G,Ctx,Tag}
    return hash(
        Tag,
        hash(
            CollisionKernelData,
            hash((k.order, G, k.terms, k.target, k.parameter, k.context), h),
        ),
    )
end
