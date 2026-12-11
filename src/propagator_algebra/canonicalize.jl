"""
    advanced_to_retarded(x, prefactor)

Apply the transformation ``G^A(y,y)=-G^R(y,y)`` to equal-position contractions.
"""
function advanced_to_retarded(
    x::Vector{Contraction{S}}, prefactor::Number
) where {S<:Statistics}
    ff(c::Contraction{S}) = is_advanced(c) && same_position(c)
    adv_idx = findall(ff, x)
    if isempty(adv_idx)
        return x, prefactor
    end
    x′ = copy(x)
    for i in adv_idx
        prefactor *= -1
        x′[i] = adjoint(x[i])
    end
    return x′, prefactor
end

function sort_by_position_and_type(p::Contraction)::Float64
    if is_out(p)
        return -Inf
    elseif is_in(p)
        return Inf
    else
        i, j = integer_positions(p)
        type = Int(propagator_type(p...))
        return float(pairing(i, j) * 4 + type)
    end
end
function sort_by_position_and_type(
    p::Tuple{Field{S},Field{S}}
)::Float64 where {S<:Statistics}
    return sort_by_position_and_type(Contraction(p))
end
sort_by_position_and_type(p::Edge)::Float64 =
    sort_by_position_and_type(Contraction(fields(p)))

@inline function field_state_color(f::Field)::UInt64
    derivative = UInt64(derivative_multiindex(f).orders)
    orientation_bits = UInt64(Int(orientation(f))) << 63
    keldysh_bits = UInt64(Int(keldysh_index(f))) << 62
    regularisation_bits = UInt64(Int(regularisation(f)) + 1) << 60
    return orientation_bits | keldysh_bits | regularisation_bits | derivative
end

@inline function field_color(f::Field)
    return (name(f), slots(field_indices(f)), field_state_color(f))
end

@inline function propagator_color(c::Contraction)
    return (field_color(c.out), field_color(c.in), Int(propagator_type(c...)))
end
@inline function propagator_color(e::Edge)
    return (field_color(e.out), field_color(e.in), Int(propagator_type(e)))
end

function canonicalization_positions(vs)
    result = Position[]
    sizehint!(result, 2 * length(vs))
    for item in vs
        for p in positions(item)
            p in result || push!(result, p)
        end
    end
    sort!(result)
    return result
end

# Uniform-color detection is on the canonicalization hot path. Cache the reference field
# families, packed state colors, and propagator type once, then compare each remaining edge
# against those concrete values. Derivative decoration remains part of the packed state while
# the derivative-free path avoids rebuilding nested color tuples or decoding the reference
# fields on every comparison.
function uniform_coloring(vs)
    isempty(vs) && return true
    reference = first(vs)
    reference_out_family = field_family(reference.out)
    reference_in_family = field_family(reference.in)
    reference_out_state = field_state_color(reference.out)
    reference_in_state = field_state_color(reference.in)
    reference_type = propagator_type(reference)

    @inbounds for i in (firstindex(vs) + 1):lastindex(vs)
        item = vs[i]
        isequal(field_family(item.out), reference_out_family) || return false
        isequal(field_family(item.in), reference_in_family) || return false
        field_state_color(item.out) == reference_out_state || return false
        field_state_color(item.in) == reference_in_state || return false
        propagator_type(item) === reference_type || return false
    end
    return true
end

function simple_position_pairs(vs)
    for i in eachindex(vs)
        item_positions = positions(vs[i])
        for j in firstindex(vs):(i - 1)
            isequal(positions(vs[j]), item_positions) && return false
        end
    end
    return true
end

function position_labels(graph_positions::Vector{Position})
    labels = Vector{Int}(undef, length(graph_positions))
    for (i, p) in enumerate(graph_positions)
        labels[i] = if is_out(p)
            1
        elseif is_in(p)
            2
        else
            3
        end
    end
    return labels
end

@inline position_vertex(graph_positions::Vector{Position}, p::Position) =
    searchsortedfirst(graph_positions, p)

# GraphCombinations storage for graphs with at most `capacity` vertices. Building it costs far
# more than one canonicalization of a small graph, so each task keeps one and reuses it.
struct CanonicalOrderScratch
    capacity::Int
    workspace::DirectedSimpleCanonicalizationWorkspace
    buffer::DirectedCanonicalizationBuffer
end

function canonical_order_scratch(n::Int)::CanonicalOrderScratch
    storage = task_local_storage()
    scratch = get(storage, :keldysh_canonical_order, nothing)
    if scratch isa CanonicalOrderScratch && scratch.capacity >= n
        return scratch
    end
    fresh = CanonicalOrderScratch(
        n,
        DirectedSimpleCanonicalizationWorkspace(n),
        DirectedCanonicalizationBuffer(n; materialize_canonical=false),
    )
    storage[:keldysh_canonical_order] = fresh
    return fresh
end

"""
Return the canonical vertex order of a vertex-colored directed graph and the order of its
automorphism group.

A directed pair listed more than once counts once, and loops are allowed; `edges` is sorted and
deduplicated in place. The order lists the original vertices by canonical rank; vertices of
different colors are never exchanged.
"""
function canonical_order!(colors::Vector{Int}, edges::Vector{Pair{Int,Int}})
    n = length(colors)
    scratch = canonical_order_scratch(n)
    graph = DirectedGCGraph(unique!(sort!(edges)), n)
    canonicalize_directed_simple!(scratch.buffer, scratch.workspace, graph, colors)
    order = Vector{Int}(undef, n)
    for vertex in 1:n
        order[canonical_rank(scratch.buffer, vertex)] = vertex
    end
    return order, canonical_automorphism_order(scratch.buffer)
end

# Build the direct position graph and report whether every directed position pair is unique.
function direct_position_graph(vs, graph_positions::Vector{Position})
    edges = Pair{Int,Int}[
        position_vertex(graph_positions, first(positions(item))) =>
            position_vertex(graph_positions, last(positions(item))) for item in vs
    ]
    count = length(edges)
    unique!(sort!(edges))
    return edges, length(edges) == count
end

function propagator_colors(vs)
    C = typeof(propagator_color(first(vs)))
    colors = C[]
    sizehint!(colors, length(vs))
    for item in vs
        color = propagator_color(item)
        color in colors || push!(colors, color)
    end
    sort!(colors)
    return colors
end

function colored_subdivision_graph(vs, graph_positions::Vector{Position})
    colors = propagator_colors(vs)
    npositions = length(graph_positions)
    labels = Vector{Int}(undef, npositions + length(vs))
    copyto!(labels, 1, position_labels(graph_positions), 1, npositions)

    for (i, item) in enumerate(vs)
        color_index = searchsortedfirst(colors, propagator_color(item))
        labels[npositions + i] = 3 + color_index
    end

    edges = Pair{Int,Int}[]
    sizehint!(edges, 2 * length(vs))
    for (i, item) in enumerate(vs)
        out, in = positions(item)
        edge_vertex = npositions + i
        push!(edges, position_vertex(graph_positions, out) => edge_vertex)
        push!(edges, edge_vertex => position_vertex(graph_positions, in))
    end
    return labels, edges
end

"""
Construct the vertex-colored directed graph used for canonicalization.

A uniform simple propagator set uses the original position graph directly: when every edge
has the same physical color and no directed position-pair is repeated, edge colors carry no
additional isomorphism information. Mixed-color and multiedge graphs use labeled subdivision
vertices so field family/index, propagator type, orientation, regularisation, and derivative
endpoint decoration remain part of the canonical form. `Out()` and `In()` always have fixed,
distinct vertex colors.
"""
function canonicalization_graph(vs::Vector{T}) where {T<:Union{Contraction,Edge}}
    isempty(vs) && return Int[], Pair{Int,Int}[], Position[]

    graph_positions = canonicalization_positions(vs)
    edges, simple = direct_position_graph(vs, graph_positions)
    labels, edges = if simple && uniform_coloring(vs)
        position_labels(graph_positions), edges
    else
        colored_subdivision_graph(vs, graph_positions)
    end
    return labels, edges, graph_positions
end
function canonicalization_graph(vs::Vector{Tuple{Field{S},Field{S}}}) where {S<:Statistics}
    contractions = Contraction{S}[Contraction(v) for v in vs]
    return canonicalization_graph(contractions)
end

"""
Return physical and uncolored canonicalization metadata from one canonicalization of the direct
graph.

The direct position graph defines topology. Its canonical permutation is retained independently
of physical edge colors. The same permutation is sufficient for physical canonicalization
when the direct graph has no nontrivial automorphism, or when a simple graph has uniform
physical coloring. Only genuinely ambiguous colored graphs require the subdivision fallback.
"""
function canonicalization_permutations(vs, graph_positions::Vector{Position})
    edges, simple = direct_position_graph(vs, graph_positions)
    topology_permutation, automorphism_order = canonical_order!(
        position_labels(graph_positions), edges
    )

    physical_permutation = if isone(automorphism_order) || (simple && uniform_coloring(vs))
        topology_permutation
    else
        first(canonical_order!(colored_subdivision_graph(vs, graph_positions)...))
    end
    return physical_permutation, topology_permutation, simple, automorphism_order
end

function canonicalization_permutation(vs, graph_positions::Vector{Position})
    physical_permutation, _, _, _ = canonicalization_permutations(vs, graph_positions)
    return physical_permutation
end

function out_bulk_positions(vs)
    result = Position[]
    for item in vs
        p1, p2 = positions(item)
        if is_out(p1) && is_bulk(p2)
            p2 in result || push!(result, p2)
        elseif is_out(p2) && is_bulk(p1)
            p1 in result || push!(result, p1)
        end
    end
    return result
end

function make_permutation_dict(
    perm::AbstractVector{<:Integer}, graph_positions::Vector{Position}, vs
)
    npositions = length(graph_positions)
    canonical_bulk = Position[]
    for original_vertex in perm
        original_vertex <= npositions || continue
        old_position = graph_positions[original_vertex]
        is_bulk(old_position) && push!(canonical_bulk, old_position)
    end

    # Preserve the package's external-anchor convention: bulk vertices attached to Out()
    # receive the first canonical labels, ordered by their canonical rank.
    anchors = out_bulk_positions(vs)
    mapping = Dict{Position,Position}()
    bulk_index = 0
    for old_position in canonical_bulk
        old_position in anchors || continue
        bulk_index += 1
        mapping[old_position] = Bulk(bulk_index)
    end
    for old_position in canonical_bulk
        old_position in anchors && continue
        bulk_index += 1
        mapping[old_position] = Bulk(bulk_index)
    end
    return mapping
end

function relabel_bulk_position(f::Field, mapping::Dict{Position,Position})
    p = position(f)
    return is_bulk(p) && haskey(mapping, p) ? f(mapping[p]) : f
end
function relabel_bulk_positions(
    c::Contraction{S}, mapping::Dict{Position,Position}
) where {S}
    return Contraction(
        relabel_bulk_position(c.out, mapping), relabel_bulk_position(c.in, mapping)
    )
end
function relabel_bulk_positions(e::Edge{S}, mapping::Dict{Position,Position}) where {S}
    return Edge(
        relabel_bulk_position(e.out, mapping),
        relabel_bulk_position(e.in, mapping),
        e.edgetype,
        e.momenta,
    )
end

"""
Build the uncolored direct position graph exactly as the pre-static implementation did.

This helper is intentionally separate from physical canonicalization. Its sole purpose is to
preserve the historical topology-label construction: external vertices are encoded by their
legacy graph positions, bulk vertices are interchangeable, edge colors are ignored, and duplicate
directed edges do not affect the vertex canonical permutation. Topology keys are labeled, so their
number depends on the canonical labeling.
"""
function legacy_topology_graph(vs)
    position_pairs = Tuple{Int8,Int8}[integer_positions(item) for item in vs]
    flattened = collect(Iterators.flatten(position_pairs))
    max_label = length(unique(flattened))
    has_out = typemin(Int8) in flattened

    graph_edges = map(position_pairs) do pair
        vertices = if typemin(Int8) in pair
            (1, last(pair) + Int(has_out))
        elseif typemax(Int8) in pair
            (first(pair) + Int(has_out), max_label)
        else
            pair .+ Int(has_out)
        end
        return Pair{Int,Int}(vertices...)
    end
    return graph_edges, max_label, has_out
end

function legacy_topology_permutation_dict(
    permutation::AbstractVector{<:Integer}, max_label::Int, has_out::Bool
)
    if has_out
        tracker = 0
        in_index = findfirst(==(max_label), permutation)
        out_index = findfirst(==(1), permutation)
        mapping = Dict{Position,Position}()
        for i in eachindex(permutation)
            if i == out_index || i == in_index
                tracker += 1
            else
                mapping[Bulk(permutation[i] - 1)] = Bulk(i - tracker)
            end
        end
        return mapping
    end

    return Dict{Position,Position}(
        Bulk(permutation[i]) => Bulk(i) for i in eachindex(permutation)
    )
end

function legacy_topology(vs, ::Val{E2}) where {E2}
    isempty(vs) && return bulk_multiplicity(Tuple{Int8,Int8}[], Val(E2))
    graph_edges, max_label, has_out = legacy_topology_graph(vs)
    num_vertices = maximum(edge -> max(first(edge), last(edge)), graph_edges)
    permutation, _ = canonical_order!(ones(Int, num_vertices), graph_edges)
    mapping = legacy_topology_permutation_dict(permutation, max_label, has_out)
    topology_edges = Tuple{Int8,Int8}[
        integer_positions(relabel_bulk_positions(item, mapping)) for item in vs
    ]
    return bulk_multiplicity(topology_edges, Val(E2))
end

function _canonicalize_typed(vs::Vector{T}) where {T}
    isempty(vs) && return copy(vs)
    graph_positions = canonicalization_positions(vs)
    physical_permutation, _, _, _ = canonicalization_permutations(vs, graph_positions)
    permutation_map = make_permutation_dict(physical_permutation, graph_positions, vs)
    return T[relabel_bulk_positions(item, permutation_map) for item in vs]
end

canonicalize(vs::Vector{Contraction{S}}) where {S<:Statistics} = _canonicalize_typed(vs)
canonicalize(vs::Vector{Edge{S}}) where {S<:Statistics} = _canonicalize_typed(vs)

"""
Canonicalize physical contractions and compute the established uncolored topology signature.

The physical canonical form uses the new color-aware graph representation. Topology metadata is
computed independently with the pre-static uncolored graph and relabeling convention, so physical
field colors cannot fragment topology classes.
"""
function _canonicalize_with_topology_typed(vs::Vector{T}, ::Val{E2}) where {T,E2}
    isempty(vs) && return copy(vs), bulk_multiplicity(Tuple{Int8,Int8}[], Val(E2))

    graph_positions = canonicalization_positions(vs)
    physical_permutation, _, _, _ = canonicalization_permutations(vs, graph_positions)
    physical_map = make_permutation_dict(physical_permutation, graph_positions, vs)
    canonical_vs = T[relabel_bulk_positions(item, physical_map) for item in vs]
    topology = legacy_topology(vs, Val(E2))
    return canonical_vs, topology
end

function canonicalize_with_topology(
    vs::Vector{Contraction{S}}, ::Val{E2}
) where {S<:Statistics,E2}
    return _canonicalize_with_topology_typed(vs, Val(E2))
end
function canonicalize_with_topology(vs::Vector{Edge{S}}, ::Val{E2}) where {S<:Statistics,E2}
    return _canonicalize_with_topology_typed(vs, Val(E2))
end

function canonicalize(vs::Vector{Tuple{Field{S},Field{S}}}) where {S<:Statistics}
    contractions = Contraction{S}[Contraction(v) for v in vs]
    return Tuple{Field{S},Field{S}}[Tuple(c) for c in canonicalize(contractions)]
end
