# Layer 3: Unified Diagram IR (`FeynmanGraph`, `DiagramKey{Rep}`, `DiagramExpr{Rep, Role}`).
#
# Collapses all coordinate, momentum, Wigner, kinetic, propagator, self-energy, 2PI,
# vertex, and Bethe-Salpeter containers into ONE concrete parametric type:
#   `DiagramExpr{Rep<:AbstractDiagramRep, Role<:AbstractDiagramRole} <: AbstractWeightedSum{DiagramKey{Rep}}`
# with zero statistics/regularization type parameters and exact `WeightExpr` weights backed
# by `ExactScalars.ExactScalar`.

#########################
#  LineRole & CausalDirection
#########################

function _symindex_vec_isless(a::Vector{SymIndex}, b::Vector{SymIndex})::Bool
    return _vec_isless(a, b)
end

# Kind of propagator/kernel line carried by a PropagatorLineSpec.
@enumx LineRole::UInt8 begin
    Bare = 0
    Full = 1
    Resummed = 2
    Kernel = 3
    Disorder = 4
    Custom = 5
end

# Causal orientation of a propagator edge for site-level causal-cycle pruning.
@enumx CausalDirection::UInt8 begin
    NonCausal = 0
    Forward = 1
    Backward = 2
end

#########################
#  FieldSpec & PropagatorLineSpec
#########################

"""
    FieldSpec(family, orientation, branch, reg, deriv, indexed_derivs)

Contour-agnostic field endpoint specification carried by external legs and propagator edges.
"""
struct FieldSpec
    family::FieldFamily{Mixed}
    orientation::Orientation.T
    branch::BranchId
    reg::Regularization.T
    deriv::DerivativeMultiIndex
    indexed_derivs::Vector{SymIndex}
end

function FieldSpec(
    family::FieldFamily,
    orientation::Orientation.T,
    branch::BranchId,
    reg::Regularization.T=Regularization.Zero,
    deriv::DerivativeMultiIndex=DerivativeMultiIndex(),
    indexed_derivs::Vector{SymIndex}=SymIndex[],
)
    return FieldSpec(
        promote_family(Mixed, family), orientation, branch, reg, deriv, indexed_derivs
    )
end

function field_spec(a::FieldAtom)::FieldSpec
    fam = FieldFamily{Mixed}(
        a.name, a.family_indices, a.stats, a.real, Int(a.charge), a.kind, a.traits
    )
    return FieldSpec(fam, a.orientation, a.branch, a.reg, a.deriv, copy(a.indexed_derivs))
end

function field_spec(f::Field)::FieldSpec
    fam = promote_family(Mixed, field_family(f))
    br = branch_id(keldysh_index(f))
    return FieldSpec(
        fam, orientation(f), br, regularization(f), derivative_multiindex(f), SymIndex[]
    )
end

function Base.isequal(a::FieldSpec, b::FieldSpec)::Bool
    return isequal(a.family, b.family) &&
           a.orientation === b.orientation &&
           isequal(a.branch, b.branch) &&
           a.reg === b.reg &&
           isequal(a.deriv, b.deriv) &&
           isequal(a.indexed_derivs, b.indexed_derivs)
end
Base.:(==)(a::FieldSpec, b::FieldSpec) = isequal(a, b)

function Base.hash(x::FieldSpec, h::UInt)
    h = hash(FieldSpec, h)
    h = hash(x.family, h)
    h = hash(x.orientation, h)
    h = hash(x.branch, h)
    h = hash(x.reg, h)
    h = hash(x.deriv, h)
    return hash(x.indexed_derivs, h)
end

function Base.isless(a::FieldSpec, b::FieldSpec)::Bool
    isequal(a.family, b.family) || return isless(a.family, b.family)
    a.orientation === b.orientation || return Int(a.orientation) < Int(b.orientation)
    isequal(a.branch, b.branch) || return isless(a.branch, b.branch)
    a.reg === b.reg || return Int(a.reg) < Int(b.reg)
    isequal(a.deriv, b.deriv) || return isless(a.deriv, b.deriv)
    return _symindex_vec_isless(a.indexed_derivs, b.indexed_derivs)
end

@enumx PropagatorComponent::UInt8 begin
    Retarded = 1
    Advanced = 2
    Keldysh = 3
    Lesser = 4
    Greater = 5
    TimeOrdered = 6
    AntiTimeOrdered = 7
    Matsubara = 8
    RightMixing = 9
    LeftMixing = 10
    Wightman = 11
    InterfoldContour = 12
    Formal = 13
    Static = 14
    General = 15
    Generic = 16
    # The equal-time commutator of a field with its conjugate. Its value is 1.
    EqualTime = 17
end

@enumx PropagatorPairing::UInt8 begin
    Normal = 1
    Anomalous = 2
    AnomalousBar = 3
end

const ZERO_FOLD_PAIR = (Int16(0), Int16(0))

function kernel_to_propagator_component(c::KernelComponent.T)::PropagatorComponent.T
    c === KernelComponent.Static && return PropagatorComponent.Static
    c === KernelComponent.Retarded && return PropagatorComponent.Retarded
    c === KernelComponent.Advanced && return PropagatorComponent.Advanced
    c === KernelComponent.Keldysh && return PropagatorComponent.Keldysh
    c === KernelComponent.PlusPlus && return PropagatorComponent.TimeOrdered
    c === KernelComponent.PlusMinus && return PropagatorComponent.Lesser
    c === KernelComponent.MinusPlus && return PropagatorComponent.Greater
    c === KernelComponent.MinusMinus && return PropagatorComponent.AntiTimeOrdered
    return PropagatorComponent.Generic
end

function propagator_component_tag(
    c::PropagatorComponent.T, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)::String
    c === PropagatorComponent.Retarded && return "R"
    c === PropagatorComponent.Advanced && return "A"
    c === PropagatorComponent.Keldysh && return "K"
    c === PropagatorComponent.Lesser && return "lesser"
    c === PropagatorComponent.Greater && return "greater"
    c === PropagatorComponent.TimeOrdered && return "T"
    c === PropagatorComponent.AntiTimeOrdered && return "Ttilde"
    c === PropagatorComponent.Matsubara && return "M"
    c === PropagatorComponent.RightMixing && return "rm"
    c === PropagatorComponent.LeftMixing && return "lm"
    c === PropagatorComponent.Formal && return "formal"
    c === PropagatorComponent.Static && return "static"
    c === PropagatorComponent.General && return "general"
    c === PropagatorComponent.Generic && return "G"
    c === PropagatorComponent.EqualTime && return "eq"
    if c === PropagatorComponent.Wightman
        return string("W_f", Int(fold_pair[1]), "_f", Int(fold_pair[2]))
    elseif c === PropagatorComponent.InterfoldContour
        f1, f2 = fold_pair
        s1 = f1 >= 0 ? "p" : "m"
        s2 = f2 >= 0 ? "p" : "m"
        return string("G_f", abs(Int(f1)), s1, "_f", abs(Int(f2)), s2)
    end
    return string(c)
end

"""
    PropagatorLineSpec(name, role, component, causal, is_symmetric, is_index_diagonal, is_static[, fold_pair, pairing])

100% `isbits` descriptor of a propagator, kernel, or quenched-disorder line.
"""
struct PropagatorLineSpec
    name::Symbol
    role::LineRole.T
    component::PropagatorComponent.T
    causal::CausalDirection.T
    is_symmetric::Bool
    is_index_diagonal::Bool
    is_static::Bool
    fold_pair::Tuple{Int16,Int16}
    pairing::PropagatorPairing.T
end

function PropagatorLineSpec(
    name::Symbol,
    role::LineRole.T,
    component::PropagatorComponent.T,
    causal::CausalDirection.T,
    is_symmetric::Bool,
    is_index_diagonal::Bool,
    is_static::Bool,
)
    return PropagatorLineSpec(
        name,
        role,
        component,
        causal,
        is_symmetric,
        is_index_diagonal,
        is_static,
        ZERO_FOLD_PAIR,
        PropagatorPairing.Normal,
    )
end

function PropagatorLineSpec(
    name::Symbol,
    role::LineRole.T,
    component::ComponentArg,
    causal::CausalDirection.T,
    is_symmetric::Bool,
    is_index_diagonal::Bool,
    is_static::Bool,
)
    c_inst = as_component(component)
    fp = c_inst isa Wightman ? (c_inst.fold1, c_inst.fold2) : ZERO_FOLD_PAIR
    return PropagatorLineSpec(
        name,
        role,
        to_propagator_component(c_inst),
        causal,
        is_symmetric,
        is_index_diagonal,
        is_static,
        fp,
        PropagatorPairing.Normal,
    )
end

function Base.isequal(a::PropagatorLineSpec, b::PropagatorLineSpec)::Bool
    return a.name === b.name &&
           a.role === b.role &&
           a.component === b.component &&
           a.causal === b.causal &&
           a.is_symmetric == b.is_symmetric &&
           a.is_index_diagonal == b.is_index_diagonal &&
           a.is_static == b.is_static &&
           a.fold_pair == b.fold_pair &&
           a.pairing === b.pairing
end
Base.:(==)(a::PropagatorLineSpec, b::PropagatorLineSpec) = isequal(a, b)

function Base.hash(x::PropagatorLineSpec, h::UInt)
    h = hash(PropagatorLineSpec, h)
    h = hash(x.name, h)
    h = hash(x.role, h)
    h = hash(x.component, h)
    h = hash(x.causal, h)
    h = hash(x.is_symmetric, h)
    h = hash(x.is_index_diagonal, h)
    h = hash(x.is_static, h)
    h = hash(x.fold_pair, h)
    return hash(x.pairing, h)
end

function Base.isless(a::PropagatorLineSpec, b::PropagatorLineSpec)::Bool
    a.name === b.name || return isless(String(a.name), String(b.name))
    a.role === b.role || return Int(a.role) < Int(b.role)
    a.component === b.component || return Int(a.component) < Int(b.component)
    a.causal === b.causal || return Int(a.causal) < Int(b.causal)
    a.is_symmetric == b.is_symmetric || return a.is_symmetric < b.is_symmetric
    a.is_index_diagonal == b.is_index_diagonal ||
        return a.is_index_diagonal < b.is_index_diagonal
    a.is_static == b.is_static || return a.is_static < b.is_static
    a.fold_pair == b.fold_pair || return a.fold_pair < b.fold_pair
    return Int(a.pairing) < Int(b.pairing)
end

#########################
#  ExternalLeg, PropagatorEdge, IndexSkeleton, FeynmanGraph
#########################

"""An ordered external leg (`1..N`) attached to a site of a `FeynmanGraph`."""
struct ExternalLeg
    leg_id::UInt16
    site::UInt16
    field::FieldSpec
    indices::Vector{SymIndex}
end

function Base.isequal(a::ExternalLeg, b::ExternalLeg)::Bool
    return a.leg_id == b.leg_id &&
           a.site == b.site &&
           isequal(a.field, b.field) &&
           isequal(a.indices, b.indices)
end
Base.:(==)(a::ExternalLeg, b::ExternalLeg) = isequal(a, b)

function Base.hash(x::ExternalLeg, h::UInt)
    return hash(
        ExternalLeg, hash(x.indices, hash(x.field, hash(x.site, hash(x.leg_id, h))))
    )
end

function Base.isless(a::ExternalLeg, b::ExternalLeg)::Bool
    a.leg_id == b.leg_id || return a.leg_id < b.leg_id
    a.site == b.site || return a.site < b.site
    isequal(a.field, b.field) || return isless(a.field, b.field)
    return _symindex_vec_isless(a.indices, b.indices)
end

function _canonical_edge_index_spaces(idxs::Vector{SymIndex})::Vector{SymIndex}
    isempty(idxs) && return EMPTY_SYM_INDICES
    out = Vector{SymIndex}(undef, length(idxs))
    for i in eachindex(idxs)
        out[i] = SymIndex(:_, idxs[i].space, 0)
    end
    return out
end

"""A directed (or symmetric) propagator/kernel/disorder edge in a `FeynmanGraph`."""
struct PropagatorEdge
    src_site::UInt16
    dst_site::UInt16
    src_field::FieldSpec
    dst_field::FieldSpec
    spec::PropagatorLineSpec
    edge_id::UInt16
    index_spaces::Vector{SymIndex}
    function PropagatorEdge(
        src_site::UInt16,
        dst_site::UInt16,
        src_field::FieldSpec,
        dst_field::FieldSpec,
        spec::PropagatorLineSpec,
        edge_id::UInt16,
        index_spaces::Vector{SymIndex}=EMPTY_SYM_INDICES,
    )
        return new(
            src_site,
            dst_site,
            src_field,
            dst_field,
            spec,
            edge_id,
            _canonical_edge_index_spaces(index_spaces),
        )
    end
end

function Base.isequal(a::PropagatorEdge, b::PropagatorEdge)::Bool
    return a.src_site == b.src_site &&
           a.dst_site == b.dst_site &&
           isequal(a.src_field, b.src_field) &&
           isequal(a.dst_field, b.dst_field) &&
           isequal(a.spec, b.spec) &&
           a.edge_id == b.edge_id &&
           isequal(a.index_spaces, b.index_spaces)
end
Base.:(==)(a::PropagatorEdge, b::PropagatorEdge) = isequal(a, b)

function Base.hash(x::PropagatorEdge, h::UInt)
    h = hash(PropagatorEdge, h)
    h = hash(x.src_site, h)
    h = hash(x.dst_site, h)
    h = hash(x.src_field, h)
    h = hash(x.dst_field, h)
    h = hash(x.spec, h)
    h = hash(x.edge_id, h)
    return hash(x.index_spaces, h)
end

function Base.isless(a::PropagatorEdge, b::PropagatorEdge)::Bool
    a.src_site == b.src_site || return a.src_site < b.src_site
    a.dst_site == b.dst_site || return a.dst_site < b.dst_site
    isequal(a.spec, b.spec) || return isless(a.spec, b.spec)
    isequal(a.src_field, b.src_field) || return isless(a.src_field, b.src_field)
    isequal(a.dst_field, b.dst_field) || return isless(a.dst_field, b.dst_field)
    a.edge_id == b.edge_id || return a.edge_id < b.edge_id
    return _symindex_vec_isless(a.index_spaces, b.index_spaces)
end

"""Tensor skeleton carried by non-diagonal / indexed graphs (`EMPTY_INDEX_SKELETON` on scalar fast path)."""
struct IndexSkeleton
    vertex_tensors::Vector{TensorAtom}
    edge_tensors::Vector{TensorAtom}
    free_indices::Vector{SymIndex}
end

const EMPTY_INDEX_SKELETON = IndexSkeleton(TensorAtom[], TensorAtom[], SymIndex[])

function Base.isequal(a::IndexSkeleton, b::IndexSkeleton)::Bool
    return isequal(a.vertex_tensors, b.vertex_tensors) &&
           isequal(a.edge_tensors, b.edge_tensors) &&
           isequal(a.free_indices, b.free_indices)
end
Base.:(==)(a::IndexSkeleton, b::IndexSkeleton) = isequal(a, b)

function Base.hash(x::IndexSkeleton, h::UInt)
    return hash(
        IndexSkeleton, hash(x.free_indices, hash(x.edge_tensors, hash(x.vertex_tensors, h)))
    )
end

function Base.isless(a::IndexSkeleton, b::IndexSkeleton)::Bool
    isequal(a.vertex_tensors, b.vertex_tensors) ||
        return _vec_isless(a.vertex_tensors, b.vertex_tensors)
    isequal(a.edge_tensors, b.edge_tensors) ||
        return _vec_isless(a.edge_tensors, b.edge_tensors)
    return _symindex_vec_isless(a.free_indices, b.free_indices)
end

"""
    FeynmanGraph(n_vertices, n_sites, legs, edges, skeleton, topology)

Canonical contour-agnostic Feynman graph supporting arbitrary `N >= 0` external legs,
two-site bilocal kernels (`n_sites >= n_vertices`), matrix/spinor `IndexSkeleton`, and
exact `UInt` hash caching.
"""
struct FeynmanGraph
    n_vertices::UInt16
    n_sites::UInt16
    legs::Vector{ExternalLeg}
    edges::Vector{PropagatorEdge}
    skeleton::IndexSkeleton
    topology::Vector{Int}
    cached_hash::UInt
end

function _compute_graph_hash(
    n_vertices::UInt16,
    n_sites::UInt16,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton,
    topology::Vector{Int},
)::UInt
    h = hash(FeynmanGraph)
    h = hash(n_vertices, h)
    h = hash(n_sites, h)
    h = hash(legs, h)
    h = hash(edges, h)
    h = hash(skeleton, h)
    return hash(topology, h)
end

function FeynmanGraph(
    n_vertices::Integer,
    n_sites::Integer,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
    topology::Vector{Int}=Int[],
)
    nv = UInt16(n_vertices)
    ns = UInt16(n_sites)
    h = _compute_graph_hash(nv, ns, legs, edges, skeleton, topology)
    return FeynmanGraph(nv, ns, legs, edges, skeleton, topology, h)
end

function Base.isequal(a::FeynmanGraph, b::FeynmanGraph)::Bool
    a.cached_hash == b.cached_hash || return false
    return a.n_vertices == b.n_vertices &&
           a.n_sites == b.n_sites &&
           isequal(a.legs, b.legs) &&
           isequal(a.edges, b.edges) &&
           isequal(a.skeleton, b.skeleton) &&
           isequal(a.topology, b.topology)
end
Base.:(==)(a::FeynmanGraph, b::FeynmanGraph) = isequal(a, b)
Base.hash(g::FeynmanGraph, h::UInt) = hash(g.cached_hash, h)

function Base.isless(a::FeynmanGraph, b::FeynmanGraph)::Bool
    a.n_vertices == b.n_vertices || return a.n_vertices < b.n_vertices
    a.n_sites == b.n_sites || return a.n_sites < b.n_sites
    isequal(a.legs, b.legs) || return _vec_isless(a.legs, b.legs)
    isequal(a.edges, b.edges) || return _vec_isless(a.edges, b.edges)
    isequal(a.topology, b.topology) || return a.topology < b.topology
    return isless(a.skeleton, b.skeleton)
end

#########################
#  Representations & Roles
#########################

"""Abstract supertype of diagram representation tags (`CoordinateRep`, `MomentumRep`, `WignerRep{O}`)."""
abstract type AbstractDiagramRep end

"""Representation tag for coordinate-space [`DiagramExpr`](@ref) objects."""
struct CoordinateRep <: AbstractDiagramRep end

"""Representation tag for momentum-space [`DiagramExpr`](@ref) objects."""
struct MomentumRep <: AbstractDiagramRep end
"""
    WignerRep{O}

Representation tag for Wigner-space [`DiagramExpr`](@ref) objects truncated at gradient
order `O` (`0`, `1`, or `2`).
"""
struct WignerRep{O} <: AbstractDiagramRep end

"""Abstract supertype of diagram role tags (`CorrelatorRole`, `PropagatorRole`, `SelfEnergyRole`, `EffectiveActionRole`, `VertexRole`, `BetheSalpeterRole`)."""
abstract type AbstractDiagramRole end

struct CorrelatorRole <: AbstractDiagramRole end
struct PropagatorRole <: AbstractDiagramRole end
struct SelfEnergyRole <: AbstractDiagramRole end
struct EffectiveActionRole <: AbstractDiagramRole end
struct VertexRole <: AbstractDiagramRole end
struct BetheSalpeterRole <: AbstractDiagramRole end

"""
    MomentumEdgeFlow(spatial, freq, is_static)

Routed linear momentum and frequency carried by one edge. For `QuenchedDisorder` lines
(`is_static == true`), `freq` is identically zero while `spatial` carries the transferred
spatial momentum.
"""
struct MomentumEdgeFlow
    spatial::LinearMomentum
    freq::LinearMomentum
    is_static::Bool
end

function MomentumEdgeFlow(mom::LinearMomentum; is_static::Bool=false)
    freq = is_static ? zero(mom) : mom
    return MomentumEdgeFlow(mom, freq, is_static)
end

function Base.isequal(a::MomentumEdgeFlow, b::MomentumEdgeFlow)::Bool
    return a.is_static == b.is_static &&
           isequal(a.spatial, b.spatial) &&
           isequal(a.freq, b.freq)
end
Base.:(==)(a::MomentumEdgeFlow, b::MomentumEdgeFlow) = isequal(a, b)

function Base.hash(x::MomentumEdgeFlow, h::UInt)
    return hash(MomentumEdgeFlow, hash(x.is_static, hash(x.freq, hash(x.spatial, h))))
end

function _linmom_isless(a::LinearMomentum, b::LinearMomentum)::Bool
    la, lb = length(a), length(b)
    la == lb || return la < lb
    for i in 1:la
        a[i] == b[i] || return a[i] < b[i]
    end
    return false
end

function Base.isless(a::MomentumEdgeFlow, b::MomentumEdgeFlow)::Bool
    a.is_static == b.is_static || return a.is_static < b.is_static
    isequal(a.spatial, b.spatial) || return _linmom_isless(a.spatial, b.spatial)
    return _linmom_isless(a.freq, b.freq)
end

"""Exact momentum-space routing payload stored inside `DiagramKey{MomentumRep}`."""
struct MomentumFlowData
    basis::MomentumBasis
    basis_labels::Vector{Symbol}
    edge_flows::Vector{MomentumEdgeFlow}
    ext_momenta::Vector{LinearMomentum}
    n_external::UInt16
    n_loops::UInt16
end

function Base.isequal(a::MomentumFlowData, b::MomentumFlowData)::Bool
    return a.n_external == b.n_external &&
           a.n_loops == b.n_loops &&
           isequal(a.basis, b.basis) &&
           isequal(a.basis_labels, b.basis_labels) &&
           isequal(a.edge_flows, b.edge_flows) &&
           isequal(a.ext_momenta, b.ext_momenta)
end
Base.:(==)(a::MomentumFlowData, b::MomentumFlowData) = isequal(a, b)

function Base.hash(x::MomentumFlowData, h::UInt)
    h = hash(MomentumFlowData, h)
    h = hash(x.n_external, h)
    h = hash(x.n_loops, h)
    h = hash(x.basis, h)
    h = hash(x.basis_labels, h)
    h = hash(x.edge_flows, h)
    return hash(x.ext_momenta, h)
end

function Base.isless(a::MomentumFlowData, b::MomentumFlowData)::Bool
    a.n_external == b.n_external || return a.n_external < b.n_external
    a.n_loops == b.n_loops || return a.n_loops < b.n_loops
    isequal(a.basis_labels, b.basis_labels) || return a.basis_labels < b.basis_labels
    isequal(a.edge_flows, b.edge_flows) || return _vec_isless(a.edge_flows, b.edge_flows)
    return _vec_isless_fn(a.ext_momenta, b.ext_momenta, _linmom_isless)
end

function _vec_isless_fn(a::Vector{T}, b::Vector{T}, lt) where {T}
    na, nb = length(a), length(b)
    for i in 1:min(na, nb)
        isequal(a[i], b[i]) || return lt(a[i], b[i])
    end
    return na < nb
end

const EMPTY_MOMENTUM_FLOW = MomentumFlowData(
    MomentumBasis(0), Symbol[], MomentumEdgeFlow[], LinearMomentum[], UInt16(0), UInt16(0)
)

"""Concrete representation-specific key pairing a `FeynmanGraph` with its routing metadata."""
struct DiagramKey{Rep<:AbstractDiagramRep}
    graph::FeynmanGraph
    momentum::MomentumFlowData
end

function DiagramKey{CoordinateRep}(g::FeynmanGraph)
    return DiagramKey{CoordinateRep}(g, EMPTY_MOMENTUM_FLOW)
end

function Base.isequal(a::DiagramKey{R}, b::DiagramKey{R}) where {R<:AbstractDiagramRep}
    return isequal(a.graph, b.graph) && isequal(a.momentum, b.momentum)
end
Base.:(==)(a::DiagramKey{R}, b::DiagramKey{R}) where {R<:AbstractDiagramRep} = isequal(a, b)
function Base.hash(x::DiagramKey{R}, h::UInt) where {R<:AbstractDiagramRep}
    return hash(R, hash(x.momentum, hash(x.graph, h)))
end

function Base.isless(a::DiagramKey{R}, b::DiagramKey{R}) where {R<:AbstractDiagramRep}
    isequal(a.graph, b.graph) || return isless(a.graph, b.graph)
    return isless(a.momentum, b.momentum)
end

#########################
#  ResummedLineDef & DiagramExpr{Rep, Role}
#########################

"""Definition of a resummed line that a `DiagramExpr` refers to by name; see [`dyson_resum`](@ref)."""
struct ResummedLineDef{W}
    propagator::W
end

const EMPTY_RESUMMED = ResummedLineDef[]

function Base.isequal(a::ResummedLineDef, b::ResummedLineDef)::Bool
    return isequal(a.propagator, b.propagator)
end
Base.:(==)(a::ResummedLineDef, b::ResummedLineDef) = isequal(a, b)
Base.hash(x::ResummedLineDef, h::UInt) = hash(ResummedLineDef, hash(x.propagator, h))

"""
    DiagramExpr{Rep<:AbstractDiagramRep, Role<:AbstractDiagramRole} <: AbstractWeightedSum{DiagramKey{Rep}}

Unified diagram expression container across coordinate, momentum, and Wigner
representations.

Covers correlators, propagators, self-energies, 2PI effective actions, effective vertices,
and Bethe-Salpeter kernels.

`free_action` is the action the diagrams were built from, without its vertices. It gives the
lines their values and is no part of the identity of the expression.
"""
struct DiagramExpr{Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole} <:
       AbstractWeightedSum{DiagramKey{Rep}}
    terms::Dict{DiagramKey{Rep},WeightExpr}
    is_physical::Bool
    families::Vector{FieldFamily{Mixed}}
    contour::ContourMeta
    resummed::Vector{ResummedLineDef}
    free_action::Action
end

const NO_FREE_ACTION = Action(DEFAULT_CONTOUR_META, QExpr(), QExpr(), QExpr(), QExpr())

function DiagramExpr{Rep,Role}(
    terms::Dict{DiagramKey{Rep},WeightExpr};
    is_physical::Bool=true,
    families::Vector{FieldFamily{Mixed}}=FieldFamily{Mixed}[],
    contour::ContourMeta=DEFAULT_CONTOUR_META,
    resummed::Vector{ResummedLineDef}=EMPTY_RESUMMED,
    free_action::Action=NO_FREE_ACTION,
) where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    cleaned = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in terms
        iszero(w) && continue
        cleaned[k] = w
    end
    return DiagramExpr{Rep,Role}(
        cleaned, is_physical, families, contour, resummed, free_action
    )
end

function Base.zero(::Type{DiagramExpr{Rep,Role}}) where {Rep,Role}
    return DiagramExpr{Rep,Role}(
        Dict{DiagramKey{Rep},WeightExpr}(),
        true,
        FieldFamily{Mixed}[],
        DEFAULT_CONTOUR_META,
        EMPTY_RESUMMED,
        NO_FREE_ACTION,
    )
end

function Base.zero(d::DiagramExpr{Rep,Role}) where {Rep,Role}
    return DiagramExpr{Rep,Role}(
        Dict{DiagramKey{Rep},WeightExpr}(),
        d.is_physical,
        copy(d.families),
        d.contour,
        copy(d.resummed),
        d.free_action,
    )
end

Base.iszero(d::DiagramExpr) = isempty(d.terms)
Base.isempty(d::DiagramExpr) = isempty(d.terms)
Base.length(d::DiagramExpr) = length(d.terms)

function Base.isequal(a::DiagramExpr{Rep,Role}, b::DiagramExpr{Rep,Role}) where {Rep,Role}
    return a.is_physical == b.is_physical &&
           isequal(a.contour, b.contour) &&
           isequal(a.terms, b.terms) &&
           isequal(a.resummed, b.resummed)
end
function Base.:(==)(a::DiagramExpr{Rep,Role}, b::DiagramExpr{Rep,Role}) where {Rep,Role}
    return isequal(a, b)
end

function Base.hash(d::DiagramExpr{Rep,Role}, h::UInt) where {Rep,Role}
    h = hash(DiagramExpr, h)
    h = hash(Rep, h)
    h = hash(Role, h)
    h = hash(d.is_physical, h)
    h = hash(d.contour, h)
    h = hash(d.resummed, h)
    return hash(d.terms, h)
end

#########################
#  AbstractWeightedSum Protocol on DiagramExpr
#########################

function weighted_pairs(d::DiagramExpr{Rep,Role}) where {Rep,Role}
    ps = Pair{DiagramKey{Rep},WeightExpr}[k => w for (k, w) in d.terms]
    stable_sort_by!(ps, first)
    return ps
end

function rebuild_sum(
    d::DiagramExpr{Rep,Role}, pairs::Vector{Pair{DiagramKey{Rep},WeightExpr}}
) where {Rep,Role}
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in pairs
        iszero(w) && continue
        if haskey(out, k)
            merged = out[k] + w
            if iszero(merged)
                delete!(out, k)
            else
                out[k] = merged
            end
        else
            out[k] = w
        end
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function _merge_families(
    a::Vector{FieldFamily{Mixed}}, b::Vector{FieldFamily{Mixed}}
)::Vector{FieldFamily{Mixed}}
    out = copy(a)
    for f in b
        f in out || push!(out, f)
    end
    return out
end

function _merge_resummed(
    a::Vector{ResummedLineDef}, b::Vector{ResummedLineDef}
)::Vector{ResummedLineDef}
    isempty(a) && return copy(b)
    isempty(b) && return copy(a)
    out = copy(a)
    for r in b
        r in out || push!(out, r)
    end
    return out
end

function Base.:-(d::DiagramExpr{Rep,Role}) where {Rep,Role}
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        out[k] = -w
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function with_free_action(
    d::DiagramExpr{Rep,Role}, S::Action
)::DiagramExpr{Rep,Role} where {Rep,Role}
    return DiagramExpr{Rep,Role}(
        d.terms, d.is_physical, d.families, d.contour, d.resummed, free_part(S)
    )
end

# Diagrams of two different free actions have no common G₀; their lines then need explicit values.
function merge_free_actions(a::Action, b::Action)::Action
    isempty(a.S0.terms) && return b
    (isempty(b.S0.terms) || isequal(a.S0, b.S0)) && return a
    return NO_FREE_ACTION
end

function Base.:+(a::DiagramExpr{Rep,Role}, b::DiagramExpr{Rep,Role}) where {Rep,Role}
    isempty(a.terms) && return b
    isempty(b.terms) && return a
    isequal(a.contour, b.contour) ||
        throw(ArgumentError("cannot add DiagramExpr with incompatible contours/bases"))
    out = copy(a.terms)
    for (k, w) in b.terms
        if haskey(out, k)
            merged = out[k] + w
            if iszero(merged)
                delete!(out, k)
            else
                out[k] = merged
            end
        else
            out[k] = w
        end
    end
    return DiagramExpr{Rep,Role}(
        out,
        a.is_physical && b.is_physical,
        _merge_families(a.families, b.families),
        a.contour,
        _merge_resummed(a.resummed, b.resummed),
        merge_free_actions(a.free_action, b.free_action),
    )
end

Base.:-(a::DiagramExpr{Rep,Role}, b::DiagramExpr{Rep,Role}) where {Rep,Role} = a + (-b)

function Base.:*(
    s::Union{Number,Coeff,WeightExpr,AbstractTensor,TensorAtom,TensorExpr},
    d::DiagramExpr{Rep,Role},
) where {Rep,Role}
    sw = s isa WeightExpr ? s : WeightExpr(s)
    iszero(sw) && return zero(d)
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        prod = sw * w
        iszero(prod) || (out[k] = prod)
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end
function Base.:*(
    d::DiagramExpr, s::Union{Number,Coeff,WeightExpr,AbstractTensor,TensorAtom,TensorExpr}
)
    return s * d
end

#########################
#  Inspection, Indexing, Components & Diagram Predicates
#########################

"""Return the `PropagatorEdge` vector of a `FeynmanGraph`, `DiagramKey`, `Pair`, or single-term `DiagramExpr`."""
edges(g::FeynmanGraph) = g.edges
edges(k::DiagramKey) = k.graph.edges
edges(p::Pair{<:DiagramKey,WeightExpr}) = p.first.graph.edges
function edges(d::DiagramExpr)
    length(d) == 1 || throw(
        ArgumentError(
            "edges(::DiagramExpr) requires a single-term DiagramExpr (got $(length(d)) terms); index with d[i] first",
        ),
    )
    return first(keys(d.terms)).graph.edges
end

"""Return the `WeightExpr` of a diagram `Pair` or single-term `DiagramExpr`."""
weight(p::Pair{<:DiagramKey,WeightExpr}) = p.second
function weight(d::DiagramExpr)
    isempty(d) && return zero(WeightExpr)
    length(d) == 1 || throw(
        ArgumentError(
            "weight(::DiagramExpr) requires a single-term DiagramExpr (got $(length(d)) terms); index with d[i] first",
        ),
    )
    return first(values(d.terms))
end

"""Return unique graph topologies present in `d::DiagramExpr`."""
function topologies(d::DiagramExpr)::Vector{Vector{Int}}
    seen = Set{Vector{Int}}()
    out = Vector{Int}[]
    for (k, _) in weighted_pairs(d)
        t = k.graph.topology
        if !(t in seen)
            push!(seen, t)
            push!(out, t)
        end
    end
    return out
end

field_families(d::DiagramExpr) = copy(d.families)
contour(d::DiagramExpr) = d.contour

"""Number of independent loops `L = E - V + C` of a connected diagram."""
function loop_order(g::FeynmanGraph)::Int
    n_edges = length(g.edges)
    n_sites = Int(g.n_sites)
    n_sites == 0 && return 0
    # Count connected components over sites
    parent = collect(1:n_sites)
    function _find(x::Int)
        while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end
    for e in g.edges
        ra = _find(Int(e.src_site))
        rb = _find(Int(e.dst_site))
        ra != rb && (parent[ra] = rb)
    end
    n_comp = length(unique(_find(i) for i in 1:n_sites))
    return n_edges - n_sites + n_comp
end
function _single_diagram_graph(d::DiagramExpr, fn_name::AbstractString)::FeynmanGraph
    length(d) == 1 || throw(
        ArgumentError(
            "$fn_name(::DiagramExpr) requires a single-term DiagramExpr (got $(length(d)) terms); index with d[i] or pass a term pair",
        ),
    )
    return first(keys(d.terms)).graph
end

loop_order(k::DiagramKey{CoordinateRep}) = loop_order(k.graph)
loop_order(k::DiagramKey) = Int(k.momentum.n_loops)
loop_order(p::Pair{<:DiagramKey,WeightExpr}) = loop_order(p.first)
loop_order(d::DiagramExpr) = loop_order(_single_diagram_graph(d, "loop_order"))

"""Number of interaction vertices in a diagram."""
vertex_order(g::FeynmanGraph)::Int = Int(g.n_vertices)
vertex_order(k::DiagramKey)::Int = Int(k.graph.n_vertices)
vertex_order(p::Pair{<:DiagramKey,WeightExpr})::Int = Int(p.first.graph.n_vertices)
vertex_order(d::DiagramExpr)::Int = vertex_order(_single_diagram_graph(d, "vertex_order"))

"""Return `true` if `g` contains a self-loop (`src_site == dst_site`) propagator edge."""
function is_tadpole(g::FeynmanGraph)::Bool
    return any(e -> e.src_site == e.dst_site && e.spec.role !== LineRole.Kernel, g.edges)
end
is_tadpole(k::DiagramKey)::Bool = is_tadpole(k.graph)
is_tadpole(p::Pair{<:DiagramKey,WeightExpr})::Bool = is_tadpole(p.first.graph)
is_tadpole(d::DiagramExpr)::Bool = is_tadpole(_single_diagram_graph(d, "is_tadpole"))

"""Return `true` if `g` is a 1-loop Hartree (direct tadpole / bubble-attached) self-energy diagram."""
function is_hartree(g::FeynmanGraph)::Bool
    loop_order(g) == 1 || return false
    length(g.legs) == 2 || return false
    # Local tadpole (1 site) or bilocal Hartree (2 sites where both legs attach to the same site)
    if g.n_sites == UInt16(1)
        return is_tadpole(g)
    elseif g.n_sites == UInt16(2)
        return g.legs[1].site == g.legs[2].site &&
               any(e -> e.spec.role === LineRole.Kernel, g.edges)
    end
    return false
end
is_hartree(k::DiagramKey)::Bool = is_hartree(k.graph)
is_hartree(p::Pair{<:DiagramKey,WeightExpr})::Bool = is_hartree(p.first.graph)
is_hartree(d::DiagramExpr)::Bool = is_hartree(_single_diagram_graph(d, "is_hartree"))

"""Return `true` if `g` is a 1-loop Fock (exchange) self-energy diagram."""
function is_fock(g::FeynmanGraph)::Bool
    loop_order(g) == 1 || return false
    length(g.legs) == 2 || return false
    if g.n_sites == UInt16(2)
        return g.legs[1].site != g.legs[2].site &&
               any(e -> e.spec.role === LineRole.Kernel, g.edges) &&
               any(
                   e -> e.spec.role !== LineRole.Kernel && e.src_site != e.dst_site, g.edges
               )
    end
    return false
end
is_fock(k::DiagramKey)::Bool = is_fock(k.graph)
is_fock(p::Pair{<:DiagramKey,WeightExpr})::Bool = is_fock(p.first.graph)
is_fock(d::DiagramExpr)::Bool = is_fock(_single_diagram_graph(d, "is_fock"))

"""Return `true` if `g` is a 2-loop sunset (3-propagator bridge between 2 external sites) self-energy diagram."""
function is_sunset(g::FeynmanGraph)::Bool
    loop_order(g) == 2 || return false
    length(g.legs) == 2 || return false
    g.n_sites == UInt16(2) || return false
    g.legs[1].site != g.legs[2].site || return false
    is_tadpole(g) && return false
    bridge_count = count(
        e -> e.src_site != e.dst_site && e.spec.role !== LineRole.Kernel, g.edges
    )
    return bridge_count == 3
end
is_sunset(k::DiagramKey)::Bool = is_sunset(k.graph)
is_sunset(p::Pair{<:DiagramKey,WeightExpr})::Bool = is_sunset(p.first.graph)
is_sunset(d::DiagramExpr)::Bool = is_sunset(_single_diagram_graph(d, "is_sunset"))

"""Shape of a diagram, see [`topology`](@ref)."""
@enumx Topology Tadpole Hartree Fock Sunset Other

"""
    topology(d)::Topology.T

Shape of one diagram: `Topology.Hartree` and `Topology.Fock` at one loop, `Topology.Sunset` with
three lines between the two legs, `Topology.Tadpole` for any other diagram with a line that
returns to its vertex, else `Topology.Other`. `d` is a term of a [`DiagramExpr`](@ref) or an
expression with one diagram.
"""
function topology(g::FeynmanGraph)::Topology.T
    is_hartree(g) && return Topology.Hartree
    is_fock(g) && return Topology.Fock
    is_sunset(g) && return Topology.Sunset
    is_tadpole(g) && return Topology.Tadpole
    return Topology.Other
end
topology(k::DiagramKey)::Topology.T = topology(k.graph)
topology(p::Pair{<:DiagramKey,WeightExpr})::Topology.T = topology(p.first.graph)
topology(d::DiagramExpr)::Topology.T = topology(_single_diagram_graph(d, "topology"))

"""Return `true` if `g` is a 2PI / skeleton diagram (no non-trivial 2-edge self-energy cut)."""
function is_skeleton(g::FeynmanGraph)::Bool
    # A 2-point graph is skeleton iff removing any pair of distinct propagator edges
    # does not disconnect a component with zero external legs (a self-energy insertion).
    n_sites = Int(g.n_sites)
    n_edges = length(g.edges)
    n_sites <= 1 && return true
    ext_sites = Set{Int}(Int(l.site) for l in g.legs)
    for i in 1:n_edges
        g.edges[i].spec.role === LineRole.Kernel && continue
        for j in (i + 1):n_edges
            g.edges[j].spec.role === LineRole.Kernel && continue
            # Check connectivity without edges i and j
            parent = collect(1:n_sites)
            function _find(x::Int)
                while parent[x] != x
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                end
                return x
            end
            for k in 1:n_edges
                (k == i || k == j) && continue
                ra = _find(Int(g.edges[k].src_site))
                rb = _find(Int(g.edges[k].dst_site))
                ra != rb && (parent[ra] = rb)
            end
            # Group sites by component
            comps = Dict{Int,Vector{Int}}()
            for s in 1:n_sites
                r = _find(s)
                push!(get!(comps, r, Int[]), s)
            end
            length(comps) <= 1 && continue
            for sites in values(comps)
                if !any(s -> s in ext_sites, sites)
                    return false
                end
            end
        end
    end
    return true
end
is_skeleton(k::DiagramKey)::Bool = is_skeleton(k.graph)
is_skeleton(p::Pair{<:DiagramKey,WeightExpr})::Bool = is_skeleton(p.first.graph)
is_skeleton(d::DiagramExpr)::Bool = is_skeleton(_single_diagram_graph(d, "is_skeleton"))

"""
    group_by_topology(d::DiagramExpr{Rep, Role}) -> Vector{Pair{Vector{Int}, DiagramExpr{Rep, Role}}}

Partition the terms of `d` by canonical graph topology signature (`key.graph.topology`),
returning a deterministic vector of `topology => sub_diagram` pairs.
"""
function group_by_topology(
    d::DiagramExpr{Rep,Role}
)::Vector{Pair{Vector{Int},DiagramExpr{Rep,Role}}} where {Rep,Role}
    buckets = Dict{Vector{Int},Dict{DiagramKey{Rep},WeightExpr}}()
    order = Vector{Int}[]
    for (k, w) in weighted_pairs(d)
        top = k.graph.topology
        if !haskey(buckets, top)
            buckets[top] = Dict{DiagramKey{Rep},WeightExpr}()
            push!(order, top)
        end
        buckets[top][k] = w
    end
    return Pair{Vector{Int},DiagramExpr{Rep,Role}}[
        top => DiagramExpr{Rep,Role}(
            buckets[top],
            d.is_physical,
            copy(d.families),
            d.contour,
            copy(d.resummed),
            d.free_action,
        ) for top in order
    ]
end

"""
    symmetry_factor(x) -> Rational{Int}

Compute the exact combinatorial symmetry factor `1 // |Aut(G)|` of a Feynman diagram
(`FeynmanGraph`, `DiagramKey`, `Pair{<:DiagramKey,WeightExpr}`, or single-term
`DiagramExpr`), accounting for parallel indistinguishable propagator edges, self-loops on
symmetric lines, and internal vertex permutations fixing external legs.
"""
function symmetry_factor(g::FeynmanGraph)::Rational{Int}
    n_sites = Int(g.n_sites)
    n_sites == 0 && return 1 // 1
    # Multiplicity of parallel indistinguishable edges & self-loop flips
    edge_mult = Dict{Tuple{UInt16,UInt16,FieldSpec,FieldSpec,PropagatorLineSpec},Int}()
    for e in g.edges
        ek = (e.src_site, e.dst_site, e.src_field, e.dst_field, e.spec)
        edge_mult[ek] = get(edge_mult, ek, 0) + 1
    end
    aut = 1
    for (ek, m) in edge_mult
        aut *= factorial(m)
        src_s, dst_s, _, _, spec = ek
        if src_s == dst_s && spec.is_symmetric
            aut *= (1 << m)
        end
    end
    # Internal site permutations fixing all external leg attachments and edge multisets
    ext_sites = Set{UInt16}(l.site for l in g.legs)
    free_sites = UInt16[UInt16(s) for s in 1:n_sites if !(UInt16(s) in ext_sites)]
    if length(free_sites) >= 2 && length(free_sites) <= 7
        # Count permutations of free internal sites preserving the edge multiset
        perm_count = 0
        for perm in Combinatorics.permutations(free_sites)
            site_map = Dict{UInt16,UInt16}(
                free_sites[i] => perm[i] for i in eachindex(free_sites)
            )
            mapped = Dict{Tuple{UInt16,UInt16,FieldSpec,FieldSpec,PropagatorLineSpec},Int}()
            for (ek, m) in edge_mult
                s1 = get(site_map, ek[1], ek[1])
                s2 = get(site_map, ek[2], ek[2])
                f1, f2 = ek[3], ek[4]
                if ek[5].is_symmetric && s1 > s2
                    s1, s2 = s2, s1
                    f1, f2 = f2, f1
                end
                nk = (s1, s2, f1, f2, ek[5])
                mapped[nk] = get(mapped, nk, 0) + m
            end
            if mapped == edge_mult
                perm_count += 1
            end
        end
        aut *= max(1, perm_count)
    end
    return 1 // aut
end
symmetry_factor(k::DiagramKey)::Rational{Int} = symmetry_factor(k.graph)
symmetry_factor(p::Pair{<:DiagramKey,WeightExpr})::Rational{Int} =
    symmetry_factor(p.first.graph)
function symmetry_factor(d::DiagramExpr)::Rational{Int}
    return symmetry_factor(_single_diagram_graph(d, "symmetry_factor"))
end

# Component classification for 2-point DiagramExpr (PropagatorRole / SelfEnergyRole / CorrelatorRole)
to_propagator_component(::Retarded)::PropagatorComponent.T = PropagatorComponent.Retarded
to_propagator_component(::Advanced)::PropagatorComponent.T = PropagatorComponent.Advanced
to_propagator_component(::Keldysh)::PropagatorComponent.T = PropagatorComponent.Keldysh
to_propagator_component(::Formal)::PropagatorComponent.T = PropagatorComponent.Formal
to_propagator_component(::MatsubaraComponent)::PropagatorComponent.T =
    PropagatorComponent.Matsubara
to_propagator_component(::RightMixing)::PropagatorComponent.T =
    PropagatorComponent.RightMixing
to_propagator_component(::LeftMixing)::PropagatorComponent.T =
    PropagatorComponent.LeftMixing
to_propagator_component(::Lesser)::PropagatorComponent.T = PropagatorComponent.Lesser
to_propagator_component(::Greater)::PropagatorComponent.T = PropagatorComponent.Greater
to_propagator_component(::TimeOrdered)::PropagatorComponent.T =
    PropagatorComponent.TimeOrdered
to_propagator_component(::AntiTimeOrdered)::PropagatorComponent.T =
    PropagatorComponent.AntiTimeOrdered
to_propagator_component(::AllComponents)::PropagatorComponent.T =
    PropagatorComponent.General
to_propagator_component(::Wightman)::PropagatorComponent.T = PropagatorComponent.Wightman
function to_propagator_component(c::AbstractComponent)::PropagatorComponent.T
    return throw(
        ArgumentError(
            "unsupported diagram component $(typeof(c)); expected Retarded, Advanced, Keldysh, Lesser, Greater, TimeOrdered, AntiTimeOrdered, Matsubara, RightMixing, LeftMixing, Wightman, or Formal",
        ),
    )
end

function _two_point_component(
    g::FeynmanGraph, role::Type{<:AbstractDiagramRole}
)::PropagatorComponent.T
    length(g.legs) == 2 || return PropagatorComponent.General
    f1 = g.legs[1].field
    f2 = g.legs[2].field
    b1 = f1.branch
    b2 = f2.branch
    is_fermion = f1.family.stats === FieldStatistics.Fermionic
    is_real = f1.family.self_conjugate && f2.family.self_conjugate
    if b1.kind === BranchKind.Rotated && b2.kind === BranchKind.Rotated
        s1, s2 = b1.slot, b2.slot
        if !is_fermion
            # Bosonic RAK (1=q, 2=c):
            #   PropagatorRole/CorrelatorRole: (2,1)=R, (1,2)=A, (2,2)=K, (1,1)=formal
            #   SelfEnergyRole:                (1,2)=R, (2,1)=A, (1,1)=K, (2,2)=formal
            if role <: SelfEnergyRole
                if s1 == Int8(1) && s2 == Int8(2)
                    return PropagatorComponent.Retarded
                elseif s1 == Int8(2) && s2 == Int8(1)
                    return PropagatorComponent.Advanced
                elseif s1 == Int8(1) && s2 == Int8(1)
                    return PropagatorComponent.Keldysh
                else
                    return PropagatorComponent.Formal
                end
            else
                if s1 == Int8(2) && s2 == Int8(1)
                    return PropagatorComponent.Retarded
                elseif s1 == Int8(1) && s2 == Int8(2)
                    return PropagatorComponent.Advanced
                elseif s1 == Int8(2) && s2 == Int8(2)
                    return PropagatorComponent.Keldysh
                else
                    return PropagatorComponent.Formal
                end
            end
        elseif is_real
            # Majorana RAK:
            #   PropagatorRole: (1,2)=R, (2,1)=A, (1,1)=K, (2,2)=formal
            #   SelfEnergyRole: (2,1)=R, (1,2)=A, (2,2)=K, (1,1)=formal
            if role <: SelfEnergyRole
                if s1 == Int8(2) && s2 == Int8(1)
                    return PropagatorComponent.Retarded
                elseif s1 == Int8(1) && s2 == Int8(2)
                    return PropagatorComponent.Advanced
                elseif s1 == Int8(2) && s2 == Int8(2)
                    return PropagatorComponent.Keldysh
                else
                    return PropagatorComponent.Formal
                end
            else
                if s1 == Int8(1) && s2 == Int8(2)
                    return PropagatorComponent.Retarded
                elseif s1 == Int8(2) && s2 == Int8(1)
                    return PropagatorComponent.Advanced
                elseif s1 == Int8(1) && s2 == Int8(1)
                    return PropagatorComponent.Keldysh
                else
                    return PropagatorComponent.Formal
                end
            end
        else
            # Larkin-Ovchinnikov complex fermions:
            # Normal 2-pt (opposite orientations): upper-triangular [R K; 0 A] for BOTH G and Σ!
            if f1.orientation !== f2.orientation
                if s1 == Int8(1) && s2 == Int8(1)
                    return PropagatorComponent.Retarded
                elseif s1 == Int8(1) && s2 == Int8(2)
                    return PropagatorComponent.Keldysh
                elseif s1 == Int8(2) && s2 == Int8(2)
                    return PropagatorComponent.Advanced
                else
                    return PropagatorComponent.Formal
                end
            elseif f1.orientation === Orientation.Unbarred
                # Anomalous F / Δbar (Unbarred, Unbarred)
                if role <: SelfEnergyRole
                    if s1 == Int8(2) && s2 == Int8(1)
                        return PropagatorComponent.Retarded
                    elseif s1 == Int8(1) && s2 == Int8(2)
                        return PropagatorComponent.Advanced
                    elseif s1 == Int8(2) && s2 == Int8(2)
                        return PropagatorComponent.Keldysh
                    else
                        return PropagatorComponent.Formal
                    end
                else
                    if s1 == Int8(1) && s2 == Int8(2)
                        return PropagatorComponent.Retarded
                    elseif s1 == Int8(2) && s2 == Int8(1)
                        return PropagatorComponent.Advanced
                    elseif s1 == Int8(1) && s2 == Int8(1)
                        return PropagatorComponent.Keldysh
                    else
                        return PropagatorComponent.Formal
                    end
                end
            else
                # Anomalous Fbar / Δ (Barred, Barred)
                if role <: SelfEnergyRole
                    if s1 == Int8(1) && s2 == Int8(2)
                        return PropagatorComponent.Retarded
                    elseif s1 == Int8(2) && s2 == Int8(1)
                        return PropagatorComponent.Advanced
                    elseif s1 == Int8(1) && s2 == Int8(1)
                        return PropagatorComponent.Keldysh
                    else
                        return PropagatorComponent.Formal
                    end
                else
                    if s1 == Int8(2) && s2 == Int8(1)
                        return PropagatorComponent.Retarded
                    elseif s1 == Int8(1) && s2 == Int8(2)
                        return PropagatorComponent.Advanced
                    elseif s1 == Int8(2) && s2 == Int8(2)
                        return PropagatorComponent.Keldysh
                    else
                        return PropagatorComponent.Formal
                    end
                end
            end
        end
    elseif b1.kind === BranchKind.Imaginary && b2.kind === BranchKind.Imaginary
        return PropagatorComponent.Matsubara
    elseif b1.kind === BranchKind.Imaginary || b2.kind === BranchKind.Imaginary
        return if b1.kind === BranchKind.Imaginary
            PropagatorComponent.LeftMixing
        else
            PropagatorComponent.RightMixing
        end
    elseif b1.kind === BranchKind.Contour && b2.kind === BranchKind.Contour
        if b1.fold == b2.fold
            if b1.slot == Int8(1) && b2.slot == Int8(1)
                return PropagatorComponent.TimeOrdered
            elseif b1.slot == Int8(-1) && b2.slot == Int8(-1)
                return PropagatorComponent.AntiTimeOrdered
            elseif b1.slot == Int8(1) && b2.slot == Int8(-1)
                return PropagatorComponent.Lesser
            else
                return PropagatorComponent.Greater
            end
        end
    end
    return PropagatorComponent.General
end

function component(d::DiagramExpr{Rep,Role}, comp::AbstractComponent) where {Rep,Role}
    target = to_propagator_component(comp)
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        if _two_point_component(k.graph, Role) === target
            out[k] = w
        end
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

Base.getindex(d::DiagramExpr, comp::ComponentArg) = component(d, comp)
Base.lastindex(d::DiagramExpr) = length(d)

function Base.getindex(d::DiagramExpr{Rep,Role}, i::Int) where {Rep,Role}
    ps = weighted_pairs(d)
    checkbounds(ps, i)
    k, w = ps[i]
    return DiagramExpr{Rep,Role}(
        Dict{DiagramKey{Rep},WeightExpr}(k => w),
        d.is_physical,
        copy(d.families),
        d.contour,
        copy(d.resummed),
        d.free_action,
    )
end

function Base.getindex(
    d::DiagramExpr{Rep,Role}, r::AbstractUnitRange{<:Integer}
) where {Rep,Role}
    ps = weighted_pairs(d)
    checkbounds(ps, r)
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for i in r
        k, w = ps[i]
        out[k] = w
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function Base.getindex(
    d::DiagramExpr{Rep,Role}, mask::AbstractVector{Bool}
) where {Rep,Role}
    ps = weighted_pairs(d)
    length(mask) == length(ps) || throw(BoundsError(ps, mask))
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for i in eachindex(ps)
        mask[i] || continue
        k, w = ps[i]
        out[k] = w
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function Base.getindex(
    d::DiagramExpr{Rep,Role}, idxs::AbstractVector{<:Integer}
) where {Rep,Role}
    ps = weighted_pairs(d)
    checkbounds(ps, idxs)
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for i in idxs
        k, w = ps[i]
        out[k] = haskey(out, k) ? (out[k] + w) : w
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function _diagram_is_lo_fermion(d::DiagramExpr)::Bool
    for (k, _) in d.terms
        length(k.graph.legs) == 2 || continue
        f1 = k.graph.legs[1].field
        return f1.family.stats === FieldStatistics.Fermionic && !f1.family.self_conjugate
    end
    return d.contour.basis_kind === BasisKind.LarkinOvchinnikov
end

function matrix(d::DiagramExpr{Rep,SelfEnergyRole}) where {Rep}
    if _diagram_is_lo_fermion(d)
        return [
            component(d, Retarded()) component(d, Keldysh())
            component(d, Formal()) component(d, Advanced())
        ]
    end
    return [
        component(d, Formal()) component(d, Advanced())
        component(d, Retarded()) component(d, Keldysh())
    ]
end

function matrix(d::DiagramExpr{Rep,PropagatorRole}) where {Rep}
    if _diagram_is_lo_fermion(d)
        return [
            component(d, Retarded()) component(d, Keldysh())
            component(d, Formal()) component(d, Advanced())
        ]
    end
    return [
        component(d, Keldysh()) component(d, Retarded())
        component(d, Advanced()) component(d, Formal())
    ]
end
# Note: `Base.show` methods for `DiagramExpr` are provided by `src/display/display_trait.jl`.
