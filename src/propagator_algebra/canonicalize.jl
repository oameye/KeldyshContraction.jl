"""
    advanced_to_retarded(x, prefactor)

Apply the transformation ``G^A(y,y)=-G^R(y,y)`` to equal-position contractions.
For a self-conjugate bosonic field with identical endpoint derivatives, Bose symmetry
``G^A(y,y)=+G^R(y,y)`` together with ``G^A(y,y)=-G^R(y,y)`` implies ``G^R(y,y)=G^A(y,y)=0``,
so the diagram prefactor is set to zero.
"""
function advanced_to_retarded(
    x::Vector{Contraction{S}}, prefactor::Number
) where {S<:Statistics}
    for c in x
        if same_position(c) &&
            is_bosonic(c.out) &&
            is_self_conjugate(c.out) &&
            (is_retarded(c) || is_advanced(c)) &&
            isequal(derivative_multiindex(c.out), derivative_multiindex(c.in))
            return x, zero(prefactor)
        end
    end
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
        type = _propagator_color_type(p)
        return float(pairing(i, j) * 5 + (type + 1))
    end
end
function sort_by_position_and_type(
    p::Tuple{Field{S},Field{S}}
)::Float64 where {S<:Statistics}
    return sort_by_position_and_type(Contraction(p))
end
function sort_by_position_and_type(p::Edge)::Float64
    if is_out(p.out) || is_out(p.in)
        return -Inf
    elseif is_in(p.out) || is_in(p.in)
        return Inf
    else
        i, j = integer_positions(p)
        return float(pairing(i, j) * 5 + (Int(propagator_type(p)) + 1))
    end
end

@inline function field_state_color(f::Field)::UInt64
    derivative = UInt64(derivative_multiindex(f).orders)
    orientation_bits = UInt64(Int(orientation(f))) << 63
    keldysh_bits = UInt64(Int(keldysh_index(f))) << 62
    regularisation_bits = UInt64(Int(regularisation(f)) + 1) << 60
    stats_bits = UInt64(Int(field_statistics(f))) << 59
    self_conjugate_bits = UInt64(is_self_conjugate(f)) << 58
    return orientation_bits | keldysh_bits | regularisation_bits | stats_bits |
           self_conjugate_bits | derivative
end

@inline function field_color(f::Field)
    return (name(f), slots(field_indices(f)), field_state_color(f))
end

@inline function _propagator_color_type(c::Contraction)::Int
    return is_structural_zero(c) ? -1 : Int(propagator_type(c))
end
@inline _propagator_color_type(e::Edge)::Int = Int(propagator_type(e))

@inline function propagator_color(c::Contraction)
    return (field_color(c.out), field_color(c.in), _propagator_color_type(c))
end
@inline function propagator_color(e::Edge)
    return (field_color(e.out), field_color(e.in), _propagator_color_type(e))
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
    reference_type = _propagator_color_type(reference)

    @inbounds for i in (firstindex(vs) + 1):lastindex(vs)
        item = vs[i]
        isequal(field_family(item.out), reference_out_family) || return false
        isequal(field_family(item.in), reference_in_family) || return false
        field_state_color(item.out) == reference_out_state || return false
        field_state_color(item.in) == reference_in_state || return false
        _propagator_color_type(item) == reference_type || return false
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

# GraphCombinations search storage and a graph builder. The workspace grows with the largest graph
# seen; each task keeps one pair and reuses it.
struct CanonicalOrderScratch
    workspace::CanonicalizationWorkspace
    builder::GraphBuilder{ColoredDiGraph}
end

function canonical_order_scratch()::CanonicalOrderScratch
    storage = task_local_storage()
    scratch = get(storage, :keldysh_canonical_order, nothing)
    scratch isa CanonicalOrderScratch && return scratch
    fresh = CanonicalOrderScratch(
        CanonicalizationWorkspace(), GraphBuilder{ColoredDiGraph}()
    )
    storage[:keldysh_canonical_order] = fresh
    return fresh
end

"""
Return the canonical vertex order of a vertex-colored directed graph and the order of its
automorphism group.

A directed pair listed `k` times is an edge of multiplicity `k`, and loops are allowed. The order
lists the original vertices by canonical rank; vertices of different colors are never exchanged.
"""
function canonical_order(colors::Vector{Int}, edges::Vector{Pair{Int,Int}})
    scratch = canonical_order_scratch()
    builder = scratch.builder
    empty!(builder)
    for color in colors
        push_vertex!(builder, color)
    end
    for edge in edges
        push!(builder, edge)
    end
    result = canonicalize!(scratch.workspace, builder)
    return collect(canonical_permutation(result)), group_order(Int, result)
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
        u = position_vertex(graph_positions, out)
        v = position_vertex(graph_positions, in)
        if is_bulk(item) && field_color(item.out) == field_color(item.in)
            push!(
                edges,
                u => edge_vertex,
                edge_vertex => u,
                v => edge_vertex,
                edge_vertex => v,
            )
        else
            push!(edges, u => edge_vertex)
            push!(edges, edge_vertex => v)
        end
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
    topology_permutation, automorphism_order = canonical_order(
        position_labels(graph_positions), edges
    )

    physical_permutation = if isone(automorphism_order) || (simple && uniform_coloring(vs))
        topology_permutation
    else
        first(canonical_order(colored_subdivision_graph(vs, graph_positions)...))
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
    )
end

max_edges(n::Integer)::Integer = n * (n - 1) ÷ 2

function is_not_equal_time_bulk_edge(edge)
    return !(typemin(Int8) ∈ edge) && !(typemax(Int8) ∈ edge) && !isequal(edge[1], edge[2])
end

"""
Compute multiplicity of the edges between two different vertices in the bulk.
The resulting vector is a signature for the topology of the diagram.
"""
function bulk_multiplicity(edges::AbstractArray{Tuple{Int8,Int8}})
    edges = filter(is_not_equal_time_bulk_edge, edges)

    vert = vertices(edges)
    m = max_edges(length(vert))

    mult = zeros(Int, m)
    for edge in edges
        idx = edge_to_index(edge[1], edge[2], length(vert))
        mult[idx] += 1
    end
    return mult
end
function bulk_multiplicity(vs::AbstractArray{<:Edge})
    return bulk_multiplicity(map(integer_positions, vs))
end

function bulk_multiplicity(edges::AbstractArray{Tuple{Int8,Int8}}, ::Val{E2}) where {E2}
    edges = filter(is_not_equal_time_bulk_edge, edges)

    vert = vertices(edges)
    m = max_edges(length(vert))
    @assert m == E2 "The supplied Val{topology} must match the topology size"

    if iszero(E2)
        mult = SmallCollections.MutableFixedVector{0,Int}(undef)
    else
        mult = SmallCollections.MutableFixedVector{E2,Int}(0 for _ in 1:E2)
    end
    for edge in edges
        idx = edge_to_index(edge[1], edge[2], length(vert))
        mult[idx] += 1
    end
    return SmallCollections.FixedVector(mult)
end

function bulk_multiplicity(vs::AbstractArray{<:Edge}, ::Val{E2}) where {E2}
    return bulk_multiplicity(map(integer_positions, vs), Val(E2))
end

"""
Return the topology signature of a diagram: the multiplicities of the edges between distinct bulk
vertices, with the bulk vertices labeled canonically.

External legs, equal-time bulk edges, edge directions and edge colors are ignored. Two diagrams
therefore have the same signature exactly when these undirected bulk multigraphs are isomorphic.
"""
function topology_signature(vs)::Vector{Int}
    edges = filter(
        is_not_equal_time_bulk_edge,
        Tuple{Int8,Int8}[integer_positions(item) for item in vs],
    )
    isempty(edges) && return Int[]
    bulk = sort!(collect(vertices(edges)))
    vertex(position) = searchsortedfirst(bulk, position)
    graph_edges = Pair{Int,Int}[]
    sizehint!(graph_edges, 2 * length(edges))
    for (a, b) in edges
        push!(graph_edges, vertex(a) => vertex(b), vertex(b) => vertex(a))
    end
    order, _ = canonical_order(ones(Int, length(bulk)), graph_edges)
    rank = invperm(order)
    canonical_edges = Tuple{Int8,Int8}[
        (Int8(rank[vertex(a)]), Int8(rank[vertex(b)])) for (a, b) in edges
    ]
    return bulk_multiplicity(canonical_edges)
end
topology_signature(vs, ::Val{E2}) where {E2} = topology_signature(vs)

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
computed independently of physical edge colors, so they cannot fragment topology classes.
"""
function _canonicalize_with_topology_typed(vs::Vector{T}) where {T}
    isempty(vs) && return copy(vs), Int[]

    graph_positions = canonicalization_positions(vs)
    physical_permutation, _, _, _ = canonicalization_permutations(vs, graph_positions)
    physical_map = make_permutation_dict(physical_permutation, graph_positions, vs)
    canonical_vs = T[relabel_bulk_positions(item, physical_map) for item in vs]
    topology = topology_signature(vs)
    return canonical_vs, topology
end

function canonicalize_with_topology(vs::Vector{Contraction{S}}) where {S<:Statistics}
    return _canonicalize_with_topology_typed(vs)
end
function canonicalize_with_topology(vs::Vector{Edge{S}}) where {S<:Statistics}
    return _canonicalize_with_topology_typed(vs)
end
function canonicalize_with_topology(
    vs::Vector{Contraction{S}}, ::Val{E2}
) where {S<:Statistics,E2}
    return _canonicalize_with_topology_typed(vs)
end
function canonicalize_with_topology(vs::Vector{Edge{S}}, ::Val{E2}) where {S<:Statistics,E2}
    return _canonicalize_with_topology_typed(vs)
end

function canonicalize(vs::Vector{Tuple{Field{S},Field{S}}}) where {S<:Statistics}
    contractions = Contraction{S}[Contraction(v) for v in vs]
    return Tuple{Field{S},Field{S}}[Tuple(c) for c in canonicalize(contractions)]
end

"""
Normalize endpoint order of bulk symmetric/antisymmetric contractions (self-conjugate or
same-orientation anomalous pairs) after bulk vertex relabeling, returning the accumulated
statistics exchange sign (`+1` for bosons, `(-1)^swaps` for fermions).
"""
function _canonicalize_symmetric_endpoints!(
    contractions::Vector{Contraction{S}}
)::Int8 where {S<:Statistics}
    sign = Int8(1)
    @inbounds for i in eachindex(contractions)
        c = contractions[i]
        is_bulk(c) || continue
        u, v = c.out, c.in
        (is_self_conjugate(u) || orientation(u) === orientation(v)) || continue
        if is_bosonic(u)
            ku, kv = keldysh_index(u), keldysh_index(v)
            if ku === Quantum && kv === Classical
                contractions[i] = Contraction(v, u)
            elseif ku === kv && isless(v, u)
                contractions[i] = Contraction(v, u)
            end
        elseif is_self_conjugate(u) || is_unbarred(u)
            # Majorana and complex fermionic anomalous F = ⟨ψ ψ⟩ canonicalize to (One, Two)=R.
            ku, kv = keldysh_index(u), keldysh_index(v)
            if ku === Two && kv === One
                contractions[i] = Contraction(v, u)
                sign = -sign
            elseif ku === kv && isless(v, u)
                contractions[i] = Contraction(v, u)
                sign = -sign
            end
        else
            # Complex fermionic conjugate anomalous F̄ = ⟨bar(ψ) bar(ψ)⟩ canonicalizes to (Two, One)=R.
            ku, kv = keldysh_index(u), keldysh_index(v)
            if ku === One && kv === Two
                contractions[i] = Contraction(v, u)
                sign = -sign
            elseif ku === kv && isless(v, u)
                contractions[i] = Contraction(v, u)
                sign = -sign
            end
        end
    end
    return sign
end
