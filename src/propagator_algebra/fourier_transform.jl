"""
    VertexFactor(kernel_name::Symbol, arguments::Vector{LinearMomentum})

Exact routed momentum arguments entering one non-local vertex kernel in a Fourier diagram.
For a momentum-transfer kernel `V(q)`, `arguments` has length 1 (`[q]`). For a general
`n`-leg kernel `V(p_1, ..., p_n)`, `arguments` has length `n` in vertex slot order.
"""
struct VertexFactor
    kernel_name::Symbol
    arguments::Vector{LinearMomentum}
end

"""
    vertex_arguments(vf::VertexFactor)
    vertex_arguments(c::FourierContribution)

Return the exact routed `LinearMomentum` arguments of a `VertexFactor` (or of the sole
vertex factor in a first-order `FourierContribution`).
"""
vertex_arguments(vf::VertexFactor) = vf.arguments

Base.length(vf::VertexFactor) = length(vf.arguments)
Base.getindex(vf::VertexFactor, i::Int) = vf.arguments[i]
Base.iterate(vf::VertexFactor) = iterate(vf.arguments)
Base.iterate(vf::VertexFactor, state) = iterate(vf.arguments, state)
Base.eltype(::Type{VertexFactor}) = LinearMomentum
Base.IteratorSize(::Type{VertexFactor}) = Base.HasLength()

function Base.isequal(a::VertexFactor, b::VertexFactor)
    return a.kernel_name === b.kernel_name && isequal(a.arguments, b.arguments)
end
Base.:(==)(a::VertexFactor, b::VertexFactor) = isequal(a, b)
function Base.hash(vf::VertexFactor, h::UInt)
    return hash(VertexFactor, hash(vf.arguments, hash(vf.kernel_name, h)))
end

"""
    FourierContribution{W}

Unified momentum-space diagram contribution carrying a weight `weight::W` (scalar
coefficient or indexed weight), an exact derivative `MomentumPolynomial`, and a
canonically sorted `Vector{VertexFactor}` (empty for pure local vertices).
"""
struct FourierContribution{W}
    weight::W
    kinematic::MomentumPolynomial{ComplexRationals}
    vertex_factors::Vector{VertexFactor}
end

function FourierContribution{W}(
    weight, kinematic::MomentumPolynomial{ComplexRationals}
) where {W}
    return FourierContribution{W}(convert(W, weight), kinematic, VertexFactor[])
end

function FourierContribution{W}(
    weight, kinematic::MomentumPolynomial{ComplexRationals}, vf::VertexFactor
) where {W}
    return FourierContribution{W}(convert(W, weight), kinematic, VertexFactor[vf])
end

function FourierContribution(
    weight::W, kinematic::MomentumPolynomial{ComplexRationals}
) where {W}
    return FourierContribution{W}(weight, kinematic, VertexFactor[])
end

function FourierContribution(
    weight::W, kinematic::MomentumPolynomial{ComplexRationals}, vf::VertexFactor
) where {W}
    return FourierContribution{W}(weight, kinematic, VertexFactor[vf])
end

function Base.getproperty(c::FourierContribution, s::Symbol)
    if s === :coefficient
        return getfield(c, :weight)
    elseif s === :vertex_factor
        vfs = getfield(c, :vertex_factors)
        length(vfs) == 1 || throw(
            ArgumentError(
                "vertex_factor is only defined for a single-vertex contribution; use vertex_factors(c)",
            ),
        )
        return vfs[1]
    end
    return getfield(c, s)
end

kinematic_factor(c::FourierContribution) = c.kinematic

"""
    vertex_factors(c::FourierContribution)

Return the canonically ordered `Vector{VertexFactor}` carried by a
[`FourierContribution`](@ref).
"""
vertex_factors(c::FourierContribution) = c.vertex_factors

function vertex_arguments(c::FourierContribution)
    length(c.vertex_factors) == 1 || throw(
        ArgumentError(
            "vertex_arguments is only defined for a single-vertex contribution; use vertex_factors(c)",
        ),
    )
    return c.vertex_factors[1].arguments
end

function Base.isequal(a::FourierContribution{W1}, b::FourierContribution{W2}) where {W1,W2}
    return isequal(a.weight, b.weight) &&
           isequal(a.kinematic, b.kinematic) &&
           isequal(a.vertex_factors, b.vertex_factors)
end
Base.:(==)(a::FourierContribution, b::FourierContribution) = isequal(a, b)
function Base.hash(contribution::FourierContribution, h::UInt)
    return hash(
        FourierContribution,
        hash(
            contribution.vertex_factors,
            hash(contribution.kinematic, hash(contribution.weight, h)),
        ),
    )
end

"""
Collection of exact momentum-space diagrams.

The dictionary key is a derivative-consumed `FourierDiagram{...,Nothing}` containing
only the canonical coordinate graph and exact routing. The value keeps ordinary numeric
diagram coefficients separate from exact momentum-polynomial kinematics. Different
coordinate derivative placements that lower to the same physical graph therefore meet
under one key without widening the numeric coefficient type.
"""
struct FourierDiagrams{C<:Number,S<:Statistics}
    diagrams::Dict{FourierDiagram{S,Nothing},Vector{FourierContribution{C}}}
end

function FourierDiagrams{C,S}() where {C<:Number,S<:Statistics}
    K = FourierDiagram{S,Nothing}
    return FourierDiagrams{C,S}(Dict{K,Vector{FourierContribution{C}}}())
end

function SmallCollections.default(::Type{FourierDiagrams{C,S}}) where {C,S}
    return FourierDiagrams{C,S}()
end

Base.length(collection::FourierDiagrams) = length(collection.diagrams)
Base.isempty(collection::FourierDiagrams) = isempty(collection.diagrams)
Base.iszero(collection::FourierDiagrams) = isempty(collection.diagrams)
Base.iterate(collection::FourierDiagrams) = iterate(collection.diagrams)
Base.iterate(collection::FourierDiagrams, state) = iterate(collection.diagrams, state)
Base.pairs(collection::FourierDiagrams) = pairs(collection.diagrams)
function Base.eltype(::Type{FourierDiagrams{C,S}}) where {C,S}
    return Pair{FourierDiagram{S,Nothing},Vector{FourierContribution{C}}}
end
function Base.isequal(
    a::FourierDiagrams{C1,S1}, b::FourierDiagrams{C2,S2}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics}
    return S1 === S2 && isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::FourierDiagrams, b::FourierDiagrams) = isequal(a, b)
Base.hash(collection::FourierDiagrams, h::UInt) = hash(collection.diagrams, h)

function _push_fourier_contribution!(
    diagrams::Dict{K,Vector{FourierContribution{C}}},
    graph::K,
    coefficient::D,
    kinematic::MomentumPolynomial{ComplexRationals},
) where {K,C<:Number,D<:Number}
    value = _simplify(convert(C, coefficient))
    iszero(value) && return diagrams

    contributions = get!(diagrams, graph) do
        return FourierContribution{C}[]
    end
    for i in eachindex(contributions)
        existing = contributions[i]
        isequal(existing.kinematic, kinematic) || continue
        combined = _simplify(existing.coefficient + value)
        if iszero(combined)
            deleteat!(contributions, i)
            isempty(contributions) && delete!(diagrams, graph)
        else
            contributions[i] = FourierContribution{C}(combined, kinematic)
        end
        return diagrams
    end
    push!(contributions, FourierContribution{C}(value, kinematic))
    return diagrams
end

function _push_fourier!(
    collection::FourierDiagrams{C,S},
    graph::FourierDiagram{S,Nothing},
    coefficient::D,
    kinematic::MomentumPolynomial{ComplexRationals},
) where {C<:Number,D<:Number,S<:Statistics}
    _push_fourier_contribution!(collection.diagrams, graph, coefficient, kinematic)
    return collection
end

@inline function _without_derivatives(field::Field{S})::Field{S} where {S<:Statistics}
    return Field{S}(
        field.family,
        field.orientation,
        field.keldysh,
        field.position,
        field.regularisation,
        DerivativeMultiIndex(),
    )
end

function _without_derivatives(edge::Edge{S})::Edge{S} where {S<:Statistics}
    return Edge{S}(
        _without_derivatives(edge.out), _without_derivatives(edge.in), edge.edgetype
    )
end

@inline function _field_fourier_key(field::Field{S}) where {S<:Statistics}
    return (
        field.family.name,
        slots(field.family.indices),
        Int(field_statistics(field)),
        is_self_conjugate(field),
        Int(field.orientation),
        Int(field.keldysh),
        Int(field.regularisation),
    )
end

@inline function _edge_fourier_key(edge::Edge{S}) where {S<:Statistics}
    return (
        sort_by_position_and_type(edge),
        _field_fourier_key(edge.out),
        _field_fourier_key(edge.in),
        Int(edge.edgetype),
    )
end

@inline function _derivative_tiebreak(edge::Edge{S}) where {S<:Statistics}
    return (edge.out.derivative.orders, edge.in.derivative.orders)
end

@inline function _fourier_source_isless(
    stripped_a::Edge{S}, decorated_a::Edge{S}, stripped_b::Edge{S}, decorated_b::Edge{S}
) where {S<:Statistics}
    key_a = _edge_fourier_key(stripped_a)
    key_b = _edge_fourier_key(stripped_b)
    key_a == key_b || return isless(key_a, key_b)
    derivative_a = _derivative_tiebreak(decorated_a)
    derivative_b = _derivative_tiebreak(decorated_b)
    derivative_a == derivative_b && return false
    return isless(derivative_a, derivative_b)
end

@inline function _relabel_fourier_field(
    field::Field{S}, mapping::Dict{Position,Position}
)::Field{S} where {S<:Statistics}
    p = field.position
    if is_bulk(p) && haskey(mapping, p)
        return Field{S}(
            field.family,
            field.orientation,
            field.keldysh,
            mapping[p],
            field.regularisation,
            field.derivative,
        )
    end
    return field
end

@inline function _relabel_fourier_edge(
    edge::Edge{S}, mapping::Dict{Position,Position}
)::Edge{S} where {S<:Statistics}
    return Edge{S}(
        _relabel_fourier_field(edge.out, mapping),
        _relabel_fourier_field(edge.in, mapping),
        edge.edgetype,
    )
end

function _sort_fourier_source!(
    stripped::Vector{Edge{S}}, decorated::Vector{Edge{S}}
)::Nothing where {S<:Statistics}
    @inbounds for i in 2:length(stripped)
        j = i
        while j > 1 && _fourier_source_isless(
            stripped[j], decorated[j], stripped[j - 1], decorated[j - 1]
        )
            stripped[j - 1], stripped[j] = stripped[j], stripped[j - 1]
            decorated[j - 1], decorated[j] = decorated[j], decorated[j - 1]
            j -= 1
        end
    end
    return nothing
end

@inline function _routing_only_fourier_diagram(
    diagram::Diagram{S}
)::FourierDiagram{S,Nothing} where {S<:Statistics}
    basis, momenta, external_count, loop_count = _diagram_affine_routing(diagram)
    return FourierDiagram{S,Nothing}(
        diagram, basis, momenta, external_count, loop_count, nothing
    )
end

function _canonical_fourier_source(
    diagram::Diagram{S}
)::Tuple{
    FourierDiagram{S,Nothing},
    MomentumPolynomial{ComplexRationals},
    FourierDiagram{S,MomentumPolynomial{ComplexRationals}},
} where {S<:Statistics}
    source_edges = contractions(diagram)
    E1 = length(source_edges)
    decorated = Vector{Edge{S}}(undef, E1)
    stripped = Vector{Edge{S}}(undef, E1)
    @inbounds for i in 1:E1
        edge = source_edges[i]
        decorated[i] = edge
        stripped[i] = _without_derivatives(edge)
    end

    graph_positions = canonicalization_positions(stripped)
    physical_permutation, _, _, _ = canonicalization_permutations(stripped, graph_positions)
    mapping = make_permutation_dict(physical_permutation, graph_positions, stripped)

    @inbounds for i in 1:E1
        decorated[i] = _relabel_fourier_edge(decorated[i], mapping)
        stripped[i] = _relabel_fourier_edge(stripped[i], mapping)
    end
    _sort_fourier_source!(stripped, decorated)

    stripped_diagram = Diagram(stripped, canonical_topology(stripped))
    decorated_diagram = Diagram(decorated, topology(stripped_diagram))

    routed = _routing_only_fourier_diagram(stripped_diagram)
    decorated_routed = FourierDiagram{S,Nothing}(
        decorated_diagram,
        routed.basis,
        routed.edge_momenta,
        routed.external_count,
        routed.loop_count,
        nothing,
    )
    lowered = lower_fourier_derivatives(decorated_routed)
    return routed, kinematic_factor(lowered), lowered
end

"""
    fourier_transform(x)

Transform a coordinate-space diagram, diagram collection, [`DressedPropagator`](@ref), or
[`TwoPIEffectiveAction`](@ref) into its exact momentum-routed Fourier representation.
"""
function fourier_transform(diagram::Diagram{S}) where {S<:Statistics}
    _, _, lowered = _canonical_fourier_source(diagram)
    return lowered
end

"""Transform and derivative-consume a collection of coordinate-space diagrams."""
function fourier_transform(diagrams::Diagrams{C,S}) where {C<:Number,S<:Statistics}
    out = FourierDiagrams{C,S}()
    for (diagram, coefficient) in diagrams
        graph, kinematic, _ = _canonical_fourier_source(diagram)
        _push_fourier!(out, graph, coefficient, kinematic)
    end
    return out
end

"""Exact Fourier-space dressed propagator."""
const FourierDressedPropagator{C,S} = DressedPropagator{FourierDiagrams{C,S},S,Nothing}

function fourier_transform(
    G::CoordinateDressedPropagator{C,S}
) where {C<:Number,S<:Statistics}
    return DressedPropagator(
        fourier_transform(G.keldysh),
        fourier_transform(G.retarded),
        fourier_transform(G.advanced),
        G.order,
        G.parameter,
        G.target,
    )
end

"""Exact Fourier-space self-energy."""
const FourierSelfEnergy{C,S} = SelfEnergy{FourierDiagrams{C,S},S,Nothing}

function _amputate_fourier_graph(graph::FourierDiagram{S,Nothing}) where {S<:Statistics}
    edges = Edge{S}[]
    momenta = LinearMomentum[]
    for (edge, momentum) in zip(contractions(graph.coordinate), graph.edge_momenta)
        is_bulk(edge) || continue
        push!(edges, edge)
        push!(momenta, momentum)
    end
    coordinate = Diagram(edges, canonical_topology(edges))
    return FourierDiagram{S,Nothing}(
        coordinate, graph.basis, momenta, graph.external_count, graph.loop_count, nothing
    )
end

function construct_fourier_self_energy!(
    self_energy::SmallCollections.SmallDict, diagrams::FourierDiagrams{C,S}
) where {C<:Number,S<:Statistics}
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_irreducible(coordinate_edges) || continue

        out_t, in_t = _external_propagator_types(coordinate_edges)
        if is_keldysh(out_t) && is_keldysh(in_t)
            continue
        end

        component = self_energy_type(S, out_t, in_t)
        amputated = _amputate_fourier_graph(graph)
        for contribution in contributions
            _push_fourier!(
                self_energy[component],
                amputated,
                contribution.coefficient,
                contribution.kinematic,
            )
        end
    end
    return self_energy
end

function _fourier_self_energy(
    G::FourierDressedPropagator{C,S}
) where {C<:Number,S<:Statistics}
    D = FourierDiagrams{C,S}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    construct_fourier_self_energy!(self_energy, G.keldysh)
    return SelfEnergy(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        G.order,
        G.parameter,
        G.target,
    )
end

SelfEnergy(G::FourierDressedPropagator) = _fourier_self_energy(G)

"""
Reject direct transformation of an amputated coordinate-space self-energy.

`SelfEnergy` does not retain provenance proving that external derivative metadata was absent
before amputation. Transform the `DressedPropagator` first, then construct
`SelfEnergy(fourier_transform(G))` so all external momentum factors are preserved exactly.
"""
function fourier_transform(::CoordinateSelfEnergy)
    return throw(
        ArgumentError(
            "cannot safely Fourier-transform an amputated coordinate SelfEnergy; transform the DressedPropagator first and construct SelfEnergy(fourier_transform(G))",
        ),
    )
end

function _skeleton_fourier_diagrams(
    diagrams::FourierDiagrams{C,S}
) where {C<:Number,S<:Statistics}
    out = FourierDiagrams{C,S}()
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_two_particle_irreducible(coordinate_edges) || continue
        out.diagrams[graph] = copy(contributions)
    end
    return out
end

function skeleton_self_energy(G::FourierDressedPropagator{C,S}) where {C,S}
    Σ = SelfEnergy(G)
    return SelfEnergy(
        _skeleton_fourier_diagrams(Σ.keldysh),
        _skeleton_fourier_diagrams(Σ.retarded),
        _skeleton_fourier_diagrams(Σ.advanced),
        Σ.order,
        Σ.parameter,
        Σ.target,
    )
end
