abstract type AbstractWignerContext end

"""
Center-coordinate context for the initial homogeneous Wigner representation.

`center_coordinate === nothing` records that no explicit center-coordinate dependence is
represented in the supported gradient-order-zero regime. Future inhomogeneous contexts can
carry center-coordinate metadata without changing the Wigner object families.
"""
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

"""
Center-coordinate context for inhomogeneous Wigner representations (`gradient_order = Val(1)`).

Records the symbolic center-coordinate label `center_coordinate::Symbol` (default `:X`).
"""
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
One Wigner-space diagram.

At gradient order zero the exact Fourier graph is preserved byte-for-byte. The Wigner layer
adds an explicit external relative-coordinate momentum, a center-coordinate context, and the
statically visible gradient order without re-routing or re-deriving derivative kinematics.
"""
struct WignerDiagram{S<:Statistics,E1,E2,G,K,Ctx<:AbstractWignerContext}
    fourier::FourierDiagram{S,E1,E2,K}
    external_momentum::MomentumVariable
    context::Ctx
end

statistics(::WignerDiagram{S}) where {S} = S
gradient_order(::WignerDiagram{S,E1,E2,G}) where {S,E1,E2,G} = Val(G)
fourier_diagram(diagram::WignerDiagram) = diagram.fourier
external_wigner_momentum(diagram::WignerDiagram) = diagram.external_momentum
wigner_context(diagram::WignerDiagram) = diagram.context
coordinate_diagram(diagram::WignerDiagram) = coordinate_diagram(diagram.fourier)
momentum_basis(diagram::WignerDiagram) = momentum_basis(diagram.fourier)
edge_momenta(diagram::WignerDiagram) = edge_momenta(diagram.fourier)
external_momentum_count(diagram::WignerDiagram) = external_momentum_count(diagram.fourier)
loop_momentum_count(diagram::WignerDiagram) = loop_momentum_count(diagram.fourier)
kinematic_factor(diagram::WignerDiagram) = kinematic_factor(diagram.fourier)

function Base.isequal(
    a::WignerDiagram{S,E1,E2,G,K,Ctx}, b::WignerDiagram{S,E1,E2,G,K,Ctx}
) where {S,E1,E2,G,K,Ctx}
    return isequal(a.fourier, b.fourier) &&
           isequal(a.external_momentum, b.external_momentum) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::WignerDiagram, b::WignerDiagram) = isequal(a, b)
function Base.hash(diagram::WignerDiagram, h::UInt)
    h = hash(WignerDiagram, h)
    h = hash(diagram.fourier, h)
    h = hash(diagram.external_momentum, h)
    return hash(diagram.context, h)
end

"""Numeric coefficient and exact kinematic factor attached to one Wigner graph."""
struct WignerContribution{C<:Number}
    coefficient::C
    kinematic::MomentumPolynomial{ComplexRationals}
end

function Base.isequal(a::WignerContribution{C}, b::WignerContribution{C}) where {C<:Number}
    return isequal(a.coefficient, b.coefficient) && isequal(a.kinematic, b.kinematic)
end
Base.:(==)(a::WignerContribution, b::WignerContribution) = isequal(a, b)
function Base.hash(contribution::WignerContribution, h::UInt)
    return hash(
        WignerContribution, hash(contribution.kinematic, hash(contribution.coefficient, h))
    )
end

"""Concrete collection of Wigner-space diagrams at a fixed gradient order/context."""
struct WignerDiagrams{C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    diagrams::Dict{WignerDiagram{S,E1,E2,G,Nothing,Ctx},Vector{WignerContribution{C}}}
    context::Ctx
end

function WignerDiagrams{C,S,E1,E2,G,Ctx}(
    context::Ctx
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    K = WignerDiagram{S,E1,E2,G,Nothing,Ctx}
    return WignerDiagrams{C,S,E1,E2,G,Ctx}(Dict{K,Vector{WignerContribution{C}}}(), context)
end

function SmallCollections.default(
    ::Type{WignerDiagrams{C,S,E1,E2,0,HomogeneousWignerContext}}
) where {C<:Number,S<:Statistics,E1,E2}
    return WignerDiagrams{C,S,E1,E2,0,HomogeneousWignerContext}(HomogeneousWignerContext())
end

Base.length(collection::WignerDiagrams) = length(collection.diagrams)
Base.isempty(collection::WignerDiagrams) = isempty(collection.diagrams)
Base.iszero(collection::WignerDiagrams) = isempty(collection.diagrams)
Base.iterate(collection::WignerDiagrams) = iterate(collection.diagrams)
Base.iterate(collection::WignerDiagrams, state) = iterate(collection.diagrams, state)
wigner_context(collection::WignerDiagrams) = collection.context
function Base.eltype(::Type{WignerDiagrams{C,S,E1,E2,G,Ctx}}) where {C,S,E1,E2,G,Ctx}
    return Pair{WignerDiagram{S,E1,E2,G,Nothing,Ctx},Vector{WignerContribution{C}}}
end
function Base.isequal(
    a::WignerDiagrams{C,S,E1,E2,G,Ctx}, b::WignerDiagrams{C,S,E1,E2,G,Ctx}
) where {C,S,E1,E2,G,Ctx}
    return isequal(a.diagrams, b.diagrams) && isequal(a.context, b.context)
end
Base.:(==)(a::WignerDiagrams, b::WignerDiagrams) = isequal(a, b)
function Base.hash(collection::WignerDiagrams, h::UInt)
    return hash(collection.context, hash(collection.diagrams, h))
end

gradient_order(::WignerDiagrams{C,S,E1,E2,G}) where {C,S,E1,E2,G} = Val(G)

@inline function _wigner_diagram_with_context(
    diagram::FourierDiagram{S,E1,E2,K}, ::Val{G}, context::Ctx
)::WignerDiagram{S,E1,E2,G,K,Ctx} where {S<:Statistics,E1,E2,G,K,Ctx<:AbstractWignerContext}
    external_momentum_count(diagram) == 1 ||
        throw(ArgumentError("Wigner representation requires exactly one external momentum"))
    basis = momentum_basis(diagram)
    isempty(basis.variables) && error("Wigner input has no external momentum basis")
    return WignerDiagram{S,E1,E2,G,K,Ctx}(diagram, basis[1], context)
end

@inline function _homogeneous_wigner_diagram(
    diagram::FourierDiagram{S,E1,E2,K}
)::WignerDiagram{S,E1,E2,0,K,HomogeneousWignerContext} where {S<:Statistics,E1,E2,K}
    return _wigner_diagram_with_context(diagram, Val(0), HomogeneousWignerContext())
end

function _wigner_diagrams_with_context(
    diagrams::FourierDiagrams{C,S,E1,E2}, ::Val{G}, context::Ctx
)::WignerDiagrams{
    C,S,E1,E2,G,Ctx
} where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    out = WignerDiagrams{C,S,E1,E2,G,Ctx}(context)
    for (graph, contributions) in diagrams
        wigner_graph = _wigner_diagram_with_context(graph, Val(G), context)
        values = Vector{WignerContribution{C}}(undef, length(contributions))
        @inbounds for i in eachindex(contributions)
            contribution = contributions[i]
            values[i] = WignerContribution{C}(
                contribution.coefficient, contribution.kinematic
            )
        end
        out.diagrams[wigner_graph] = values
    end
    return out
end

function _homogeneous_wigner_diagrams(
    diagrams::FourierDiagrams{C,S,E1,E2}
)::WignerDiagrams{
    C,S,E1,E2,0,HomogeneousWignerContext
} where {C<:Number,S<:Statistics,E1,E2}
    return _wigner_diagrams_with_context(diagrams, Val(0), HomogeneousWignerContext())
end

@noinline function _unsupported_wigner_gradient(::Val{G}) where {G}
    return throw(
        ArgumentError(
            "unsupported Wigner gradient order $G; supported orders are Val(0) and Val(1)"
        ),
    )
end

_wigner_transform(diagram::FourierDiagram, ::Val{0}) = _homogeneous_wigner_diagram(diagram)
function _wigner_transform(diagram::FourierDiagram, ::Val{1})
    return _wigner_diagram_with_context(diagram, Val(1), InhomogeneousWignerContext())
end
function _wigner_transform(::FourierDiagram, gradient_order::Val{G}) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

function _wigner_transform(diagrams::FourierDiagrams, ::Val{0})
    return _homogeneous_wigner_diagrams(diagrams)
end
function _wigner_transform(diagrams::FourierDiagrams, ::Val{1})
    return _wigner_diagrams_with_context(diagrams, Val(1), InhomogeneousWignerContext())
end
function _wigner_transform(::FourierDiagrams, gradient_order::Val{G}) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

@noinline function _unsupported_inhomogeneous_gradient(::Val{G}) where {G}
    return throw(
        ArgumentError(
            "InhomogeneousWignerContext requires gradient_order=Val(1), got Val($G)"
        ),
    )
end

function wigner_transform(diagram::FourierDiagram; gradient_order::Val=Val(0))
    return _wigner_transform(diagram, gradient_order)
end

function wigner_transform(
    diagram::FourierDiagram, context::InhomogeneousWignerContext; gradient_order::Val=Val(1)
)
    gradient_order === Val(1) || _unsupported_inhomogeneous_gradient(gradient_order)
    return _wigner_diagram_with_context(diagram, Val(1), context)
end

function wigner_transform(diagrams::FourierDiagrams; gradient_order::Val=Val(0))
    return _wigner_transform(diagrams, gradient_order)
end

function wigner_transform(
    diagrams::FourierDiagrams,
    context::InhomogeneousWignerContext;
    gradient_order::Val=Val(1),
)
    gradient_order === Val(1) || _unsupported_inhomogeneous_gradient(gradient_order)
    return _wigner_diagrams_with_context(diagrams, Val(1), context)
end

"""Wigner-space dressed propagator at statically visible gradient order `G`."""
struct WignerDressedPropagator{C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    keldysh::WignerDiagrams{C,S,E1,E2,G,Ctx}
    retarded::WignerDiagrams{C,S,E1,E2,G,Ctx}
    advanced::WignerDiagrams{C,S,E1,E2,G,Ctx}
    parameter::ParameterMonomial
    target::FieldFamily{S}
    context::Ctx
end

order(::WignerDressedPropagator{C,S,O}) where {C,S,O} = O
statistics(::WignerDressedPropagator{C,S}) where {C,S} = S
parameters(G::WignerDressedPropagator) = G.parameter
target_family(G::WignerDressedPropagator) = G.target
gradient_order(::WignerDressedPropagator{C,S,O,E1,E2,G}) where {C,S,O,E1,E2,G} = Val(G)
wigner_context(G::WignerDressedPropagator) = G.context
function Base.isequal(
    a::WignerDressedPropagator{C,S,O,E1,E2,G,Ctx},
    b::WignerDressedPropagator{C,S,O,E1,E2,G,Ctx},
) where {C,S,O,E1,E2,G,Ctx}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::WignerDressedPropagator, b::WignerDressedPropagator) = isequal(a, b)
function Base.hash(G::WignerDressedPropagator, h::UInt)
    return hash((G.keldysh, G.retarded, G.advanced, G.parameter, G.target, G.context), h)
end

function _wigner_dressed_propagator_with_context(
    G::FourierDressedPropagator{C,S,O,E1,E2}, ::Val{Ord}, context::Ctx
)::WignerDressedPropagator{
    C,S,O,E1,E2,Ord,Ctx
} where {C<:Number,S<:Statistics,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    return WignerDressedPropagator{C,S,O,E1,E2,Ord,Ctx}(
        _wigner_diagrams_with_context(G.keldysh, Val(Ord), context),
        _wigner_diagrams_with_context(G.retarded, Val(Ord), context),
        _wigner_diagrams_with_context(G.advanced, Val(Ord), context),
        G.parameter,
        G.target,
        context,
    )
end

function _wigner_transform(G::FourierDressedPropagator, ::Val{0})
    return _wigner_dressed_propagator_with_context(G, Val(0), HomogeneousWignerContext())
end
function _wigner_transform(G::FourierDressedPropagator, ::Val{1})
    return _wigner_dressed_propagator_with_context(G, Val(1), InhomogeneousWignerContext())
end
function _wigner_transform(::FourierDressedPropagator, gradient_order::Val{G}) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

function wigner_transform(G::FourierDressedPropagator; gradient_order::Val=Val(0))
    return _wigner_transform(G, gradient_order)
end

function wigner_transform(
    G::FourierDressedPropagator,
    context::InhomogeneousWignerContext;
    gradient_order::Val=Val(1),
)
    gradient_order === Val(1) || _unsupported_inhomogeneous_gradient(gradient_order)
    return _wigner_dressed_propagator_with_context(G, Val(1), context)
end

function wigner_transform(G::DressedPropagator; gradient_order::Val=Val(0))
    return wigner_transform(fourier_transform(G); gradient_order=gradient_order)
end

function wigner_transform(
    G::DressedPropagator, context::InhomogeneousWignerContext; gradient_order::Val=Val(1)
)
    return wigner_transform(fourier_transform(G), context; gradient_order=gradient_order)
end

"""Wigner-space self-energy at statically visible gradient order `G`."""
struct WignerSelfEnergy{C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    keldysh::WignerDiagrams{C,S,E1,E2,G,Ctx}
    retarded::WignerDiagrams{C,S,E1,E2,G,Ctx}
    advanced::WignerDiagrams{C,S,E1,E2,G,Ctx}
    parameter::ParameterMonomial
    target::FieldFamily{S}
    context::Ctx
end

order(::WignerSelfEnergy{C,S,O}) where {C,S,O} = O
statistics(::WignerSelfEnergy{C,S}) where {C,S} = S
parameters(Σ::WignerSelfEnergy) = Σ.parameter
target_family(Σ::WignerSelfEnergy) = Σ.target
gradient_order(::WignerSelfEnergy{C,S,O,E1,E2,G}) where {C,S,O,E1,E2,G} = Val(G)
wigner_context(Σ::WignerSelfEnergy) = Σ.context
function Base.isequal(
    a::WignerSelfEnergy{C,S,O,E1,E2,G,Ctx}, b::WignerSelfEnergy{C,S,O,E1,E2,G,Ctx}
) where {C,S,O,E1,E2,G,Ctx}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::WignerSelfEnergy, b::WignerSelfEnergy) = isequal(a, b)
function Base.hash(Σ::WignerSelfEnergy, h::UInt)
    return hash((Σ.keldysh, Σ.retarded, Σ.advanced, Σ.parameter, Σ.target, Σ.context), h)
end

function _wigner_self_energy_with_context(
    Σ::FourierSelfEnergy{C,S,O,E1,E2}, ::Val{Ord}, context::Ctx
)::WignerSelfEnergy{
    C,S,O,E1,E2,Ord,Ctx
} where {C<:Number,S<:Statistics,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    return WignerSelfEnergy{C,S,O,E1,E2,Ord,Ctx}(
        _wigner_diagrams_with_context(Σ.keldysh, Val(Ord), context),
        _wigner_diagrams_with_context(Σ.retarded, Val(Ord), context),
        _wigner_diagrams_with_context(Σ.advanced, Val(Ord), context),
        Σ.parameter,
        Σ.target,
        context,
    )
end

function _wigner_transform(Σ::FourierSelfEnergy, ::Val{0})
    return _wigner_self_energy_with_context(Σ, Val(0), HomogeneousWignerContext())
end
function _wigner_transform(Σ::FourierSelfEnergy, ::Val{1})
    return _wigner_self_energy_with_context(Σ, Val(1), InhomogeneousWignerContext())
end
function _wigner_transform(::FourierSelfEnergy, gradient_order::Val{G}) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

function wigner_transform(Σ::FourierSelfEnergy; gradient_order::Val=Val(0))
    return _wigner_transform(Σ, gradient_order)
end

function wigner_transform(
    Σ::FourierSelfEnergy, context::InhomogeneousWignerContext; gradient_order::Val=Val(1)
)
    gradient_order === Val(1) || _unsupported_inhomogeneous_gradient(gradient_order)
    return _wigner_self_energy_with_context(Σ, Val(1), context)
end

function wigner_transform(::SelfEnergy; gradient_order::Val=Val(0))
    return throw(
        ArgumentError(
            "cannot safely Wigner-transform an amputated coordinate SelfEnergy; transform the DressedPropagator first, construct SelfEnergy(fourier_transform(G)), then call wigner_transform",
        ),
    )
end

function wigner_transform(
    Σ::SelfEnergy, ::InhomogeneousWignerContext; gradient_order::Val=Val(1)
)
    return wigner_transform(Σ; gradient_order=gradient_order)
end

function _empty_wigner_diagrams(
    ::Type{WignerDiagrams{C,S,E1,E2,G,Ctx}}, context::Ctx
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    return WignerDiagrams{C,S,E1,E2,G,Ctx}(context)
end

function matrix(
    G::WignerDressedPropagator{C,Boson,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Boson,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = G.keldysh
    result[1, 2] = G.retarded
    result[2, 1] = G.advanced
    result[2, 2] = _empty_wigner_diagrams(D, G.context)
    return result
end

function matrix(
    G::WignerDressedPropagator{C,Fermion,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Fermion,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    if is_self_conjugate(target_family(G))
        result[1, 1] = G.keldysh
        result[1, 2] = G.retarded
        result[2, 1] = G.advanced
        result[2, 2] = _empty_wigner_diagrams(D, G.context)
    else
        result[1, 1] = G.retarded
        result[1, 2] = G.keldysh
        result[2, 1] = _empty_wigner_diagrams(D, G.context)
        result[2, 2] = G.advanced
    end
    return result
end

function matrix(
    G::WignerDressedPropagator{C,Mixed,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Mixed,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    target = target_family(G)
    if is_bosonic(target) || is_self_conjugate(target)
        result[1, 1] = G.keldysh
        result[1, 2] = G.retarded
        result[2, 1] = G.advanced
        result[2, 2] = _empty_wigner_diagrams(D, G.context)
    else
        result[1, 1] = G.retarded
        result[1, 2] = G.keldysh
        result[2, 1] = _empty_wigner_diagrams(D, G.context)
        result[2, 2] = G.advanced
    end
    return result
end

function matrix(
    Σ::WignerSelfEnergy{C,Boson,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Boson,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = _empty_wigner_diagrams(D, Σ.context)
    result[1, 2] = Σ.advanced
    result[2, 1] = Σ.retarded
    result[2, 2] = Σ.keldysh
    return result
end

function matrix(
    Σ::WignerSelfEnergy{C,Fermion,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Fermion,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    if is_self_conjugate(target_family(Σ))
        result[1, 1] = _empty_wigner_diagrams(D, Σ.context)
        result[1, 2] = Σ.advanced
        result[2, 1] = Σ.retarded
        result[2, 2] = Σ.keldysh
    else
        result[1, 1] = Σ.retarded
        result[1, 2] = Σ.keldysh
        result[2, 1] = _empty_wigner_diagrams(D, Σ.context)
        result[2, 2] = Σ.advanced
    end
    return result
end

function matrix(
    Σ::WignerSelfEnergy{C,Mixed,O,E1,E2,Ord,Ctx}
) where {C<:Number,O,E1,E2,Ord,Ctx<:AbstractWignerContext}
    D = WignerDiagrams{C,Mixed,E1,E2,Ord,Ctx}
    result = Matrix{D}(undef, 2, 2)
    target = target_family(Σ)
    if is_bosonic(target) || is_self_conjugate(target)
        result[1, 1] = _empty_wigner_diagrams(D, Σ.context)
        result[1, 2] = Σ.advanced
        result[2, 1] = Σ.retarded
        result[2, 2] = Σ.keldysh
    else
        result[1, 1] = Σ.retarded
        result[1, 2] = Σ.keldysh
        result[2, 1] = _empty_wigner_diagrams(D, Σ.context)
        result[2, 2] = Σ.advanced
    end
    return result
end

"""
First-order Wigner phase-space jet `(value, dX, dp)` of a function `A(X, p)` at one center
coordinate `X` and relative momentum `p`.

`dX` and `dp` may be scalars (1D) or tuples/vectors of matching phase-space dimension.
"""
struct WignerPhaseSpaceJet{V<:Number,G}
    value::V
    dX::G
    dp::G
end

function WignerPhaseSpaceJet(
    value::V, dX::G1, dp::G2
) where {V<:Number,G1<:Number,G2<:Number}
    G = promote_type(G1, G2)
    return WignerPhaseSpaceJet{V,G}(value, convert(G, dX), convert(G, dp))
end

function WignerPhaseSpaceJet(
    value::V, dX::Tuple{Vararg{Number}}, dp::Tuple{Vararg{Number}}
) where {V<:Number}
    length(dX) == length(dp) || throw(
        DimensionMismatch(
            "phase-space gradient tuple lengths must match: $(length(dX)) != $(length(dp))",
        ),
    )
    isempty(dX) && throw(ArgumentError("phase-space gradient tuple must be non-empty"))
    T = promote_type(map(typeof, dX)..., map(typeof, dp)...)
    return WignerPhaseSpaceJet{V,NTuple{length(dX),T}}(
        value, map(x -> convert(T, x), dX), map(x -> convert(T, x), dp)
    )
end

function WignerPhaseSpaceJet(
    value::V, dX::AbstractVector{T1}, dp::AbstractVector{T2}
) where {V<:Number,T1<:Number,T2<:Number}
    length(dX) == length(dp) || throw(
        DimensionMismatch(
            "phase-space gradient lengths must match: $(length(dX)) != $(length(dp))"
        ),
    )
    isempty(dX) && throw(ArgumentError("phase-space gradient vector must be non-empty"))
    T = promote_type(T1, T2)
    return WignerPhaseSpaceJet{V,Vector{T}}(value, Vector{T}(dX), Vector{T}(dp))
end

@inline _wigner_dot(a::Number, b::Number) = a * b
@inline function _wigner_dot(a::NTuple{N,Number}, b::NTuple{N,Number}) where {N}
    N > 0 || throw(ArgumentError("phase-space gradient tuple must be non-empty"))
    acc = +(a[1] * b[1])
    for i in 2:N
        acc = acc + a[i] * b[i]
    end
    return acc
end
@inline function _wigner_dot(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "phase-space gradient tuple lengths must match: $(length(a)) != $(length(b))"
        ),
    )
end
@inline function _wigner_dot(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) ||
        throw(DimensionMismatch("phase-space gradient lengths must match"))
    isempty(a) && throw(ArgumentError("phase-space gradient vector must be non-empty"))
    acc = +(a[firstindex(a)] * b[firstindex(b)])
    for k in 1:(length(a) - 1)
        acc = acc + a[firstindex(a) + k] * b[firstindex(b) + k]
    end
    return acc
end

"""
    moyal_poisson_bracket(A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet)

Evaluate the canonical Wigner Poisson bracket
`{A, B}_PB = ∂_X A ⋅ ∂_p B - ∂_p A ⋅ ∂_X B`.
"""
function moyal_poisson_bracket(A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet)
    return _wigner_dot(A.dX, B.dp) - _wigner_dot(A.dp, B.dX)
end

function _moyal_star_product(A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet, ::Val{0})
    return A.value * B.value
end
function _moyal_star_product(A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet, ::Val{1})
    return A.value * B.value + (im // 2) * moyal_poisson_bracket(A, B)
end
function _moyal_star_product(
    ::WignerPhaseSpaceJet, ::WignerPhaseSpaceJet, gradient_order::Val{G}
) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

"""
    moyal_star_product(A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet; gradient_order=Val(1))

Evaluate the Wigner Moyal star product `A ⋆ B` through the requested gradient order:
- `Val(0)`: `A * B`
- `Val(1)`: `A * B + (i / 2) * (∂_X A ⋅ ∂_p B - ∂_p A ⋅ ∂_X B)`
"""
function moyal_star_product(
    A::WignerPhaseSpaceJet, B::WignerPhaseSpaceJet; gradient_order::Val=Val(1)
)
    return _moyal_star_product(A, B, gradient_order)
end

"""
    vlasov_drift_term(H_eff::WignerPhaseSpaceJet, F::WignerPhaseSpaceJet)
    vlasov_drift_term(H0::WignerPhaseSpaceJet, Σ_re::WignerPhaseSpaceJet, F::WignerPhaseSpaceJet)

Evaluate the inhomogeneous quasiparticle Vlasov / streaming drift term on the left-hand side of
the kinetic equation from evaluated [`WignerPhaseSpaceJet`](@ref) objects at a phase-space
point `(X, p)`:

```math
v_{\\mathrm{eff}} \\cdot \\nabla_X F + F_{\\mathrm{eff}} \\cdot \\nabla_p F
= \\partial_p H_{\\mathrm{eff}} \\cdot \\partial_X F - \\partial_X H_{\\mathrm{eff}} \\cdot \\partial_p F
= \\{F, H_{\\mathrm{eff}}\\}_{PB},
```

where `H_eff = H0 + Σ_re` combines the bare dispersion/trap Hamiltonian `H0` with the real
mean-field self-energy `Re Σ^R`. This operates directly on evaluated `WignerPhaseSpaceJet`
inputs and does not perform a symbolic Moyal expansion on [`WignerSelfEnergy`](@ref).
"""
function vlasov_drift_term(H_eff::WignerPhaseSpaceJet, F::WignerPhaseSpaceJet)
    return moyal_poisson_bracket(F, H_eff)
end

function vlasov_drift_term(
    H0::WignerPhaseSpaceJet, Σ_re::WignerPhaseSpaceJet, F::WignerPhaseSpaceJet
)
    return moyal_poisson_bracket(F, H0) + moyal_poisson_bracket(F, Σ_re)
end

"""
    kadanoff_baym_gradient_lhs(
        G0_inv::WignerPhaseSpaceJet,
        Σ_re::WignerPhaseSpaceJet,
        G_K::WignerPhaseSpaceJet,
        Σ_K::WignerPhaseSpaceJet,
        G_re::WignerPhaseSpaceJet,
    )

Evaluate the first-order Wigner gradient left-hand side of the Kadanoff-Baym kinetic equation
from evaluated [`WignerPhaseSpaceJet`](@ref) objects `(G0_inv, Re Σ^R, G^K, Σ^K, Re G^R)` at
a phase-space point `(X, p)`:

```math
\\{G_0^{-1} - \\mathrm{Re}\\,\\Sigma^R, G^K\\}_{PB} - \\{\\Sigma^K, \\mathrm{Re}\\,G^R\\}_{PB}.
```

This operates directly on evaluated `WignerPhaseSpaceJet` inputs rather than performing a
symbolic Moyal expansion on [`WignerSelfEnergy`](@ref). The first bracket is the
inhomogeneous Vlasov/streaming drift with self-energy renormalization; the second bracket is
the off-shell Botermans-Malfliet backflow term (equivalently `+ {Re G^R, Σ^K}_{PB}`), which
cancels against the first bracket in an inhomogeneous off-shell equilibrium state with
constant distribution `F`. In the quasiparticle limit (`G_re = 0`, `G0_inv = ω - H0`), this
reduces identically to `vlasov_drift_term(H0, Σ_re, G_K)`.

Phase-space derivatives in each `WignerPhaseSpaceJet` are assumed to be canonically paired
(`(r, p)` for spatial coordinates, and `(t, -ω)` if time-frequency is included so that
`{ω - H0, F}_{PB} = ∂_t F + {F, H0}_{PB}`).
"""
function kadanoff_baym_gradient_lhs(
    G0_inv::WignerPhaseSpaceJet,
    Σ_re::WignerPhaseSpaceJet,
    G_K::WignerPhaseSpaceJet,
    Σ_K::WignerPhaseSpaceJet,
    G_re::WignerPhaseSpaceJet,
)
    return moyal_poisson_bracket(G0_inv, G_K) - moyal_poisson_bracket(Σ_re, G_K) -
           moyal_poisson_bracket(Σ_K, G_re)
end
