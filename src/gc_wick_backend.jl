# GraphCombinations backend for symmetry-aware Wick generation.
#
# GraphCombinations owns generic colored-port generation, automorphism quotienting, canonical
# relabeling, and exact accumulation of transported weights. KC retains field semantics, pair-local
# admissibility, fermionic sign transport, causal pruning, physical filters, final propagator
# canonicalization, and topology.

@inline _gc_normalized_field(field::Field{S}) where {S<:Statistics} =
    reconstruct(field; position=Bulk(1))

function _gc_intern_field_color!(
    colors::Vector{Field{S}}, field::Field{S}
) where {S<:Statistics}
    normalized = _gc_normalized_field(field)
    index = findfirst(x -> isequal(x, normalized), colors)
    if isnothing(index)
        push!(colors, normalized)
        return length(colors)
    end
    return index
end

function _gc_matching_positions(args_nc::Vector{Field{S}}) where {S<:Statistics}
    result = Position[]
    for field in args_nc
        p = position(field)
        any(existing -> isequal(existing, p), result) || push!(result, p)
    end
    sort!(result; by=p -> if is_out(p)
        (0, 0)
    elseif is_in(p)
        (1, 0)
    else
        (2, Int(p))
    end)
    return result
end

function _gc_vertex_index(
    positions::Vector{Position}, field::Field{S}
) where {S<:Statistics}
    index = findfirst(p -> isequal(p, position(field)), positions)
    isnothing(index) &&
        error("Internal error: Wick field position is missing from port vertices.")
    return index
end

function _gc_vertex_signature(args_nc::Vector{Field{S}}, p::Position) where {S<:Statistics}
    signature = Field{S}[
        _gc_normalized_field(field) for field in args_nc if isequal(position(field), p)
    ]
    sort!(signature)
    return signature
end

# External vertices get a color of their own, which GraphCombinations keeps fixed. Bulk vertices
# are colored by their field content.
function _gc_vertex_colors(
    args_nc::Vector{Field{S}}, positions::Vector{Position}
) where {S<:Statistics}
    num_fixed = count(p -> is_out(p) || is_in(p), positions)
    colors = zeros(Int, length(positions))
    signatures = Vector{Vector{Field{S}}}()
    for vertex in eachindex(positions)
        if vertex <= num_fixed
            colors[vertex] = vertex
            continue
        end
        signature = _gc_vertex_signature(args_nc, positions[vertex])
        index = findfirst(existing -> isequal(existing, signature), signatures)
        if isnothing(index)
            push!(signatures, signature)
            index = length(signatures)
        end
        colors[vertex] = num_fixed + index
    end
    return colors
end

######################
# Transport
######################

const _GC_NONCAUSAL = Int8(0)
const _GC_ADVANCED = Int8(1)
const _GC_RETARDED = Int8(2)

"""
KC transport through the GraphCombinations port traversal.

`admissible` is the pair-local Wick admissibility per port cell
`[source_vertex, source_color, target_vertex, target_color]`. It can depend on whether source and
target are the same vertex (equal-time regularisation), which the vertex-color admissibility of a
`PortMatching` cannot express, so `keep` enforces it. `causal` classifies each admissible cell as
retarded, advanced, or noncausal; with `prune` set, `keep` rejects a child as soon as its added edge
closes a causal cycle, which is extension-monotone. Fermions carry the ordered source and target
port cells for the determinant sign transport.
"""
struct _GCWickTransport{S<:Statistics} <: AbstractTransport{BigInt}
    admissible::BitArray{4}
    causal::Array{Int8,4}
    prune::Bool
    source_vertices::Vector{Int}
    source_colors::Vector{Int}
    target_vertices::Vector{Int}
    target_colors::Vector{Int}
end

@inline _gc_cell(edge::ColoredPortEdge) =
    (edge.source, edge.source_port_color, edge.target, edge.target_port_color)

@inline function _gc_causal_vertices(edge::ColoredPortEdge, kind::Int8)
    if kind == _GC_ADVANCED
        return edge.source, edge.target
    elseif kind == _GC_RETARDED
        return edge.target, edge.source
    end
    return 0, 0
end

@inline _gc_port_vertex_bit(vertex::Int) = one(UInt128) << (vertex - 1)

function _gc_has_causal_path(
    t::_GCWickTransport, edges, source::Int, target::Int, edge_count::Int
)::Bool
    reachable = _gc_port_vertex_bit(source)
    target_bit = _gc_port_vertex_bit(target)
    !iszero(reachable & target_bit) && return true

    previous = zero(UInt128)
    while reachable != previous
        previous = reachable
        @inbounds for i in 1:edge_count
            edge = edges[i]
            kind = t.causal[_gc_cell(edge)...]
            kind == _GC_NONCAUSAL && continue
            causal_source, causal_target = _gc_causal_vertices(edge, kind)
            causal_source == causal_target && continue
            if !iszero(reachable & _gc_port_vertex_bit(causal_source))
                reachable |= _gc_port_vertex_bit(causal_target)
            end
        end
        !iszero(reachable & target_bit) && return true
    end
    return false
end

function GraphCombinations.keep(
    t::_GCWickTransport, state::ColoredPortState, added::ColoredPortEdge
)::Bool
    t.admissible[_gc_cell(added)...] || return false
    t.prune || return true

    kind = t.causal[_gc_cell(added)...]
    kind == _GC_NONCAUSAL && return true

    edges = port_edges(state)
    source, target = _gc_causal_vertices(added, kind)
    parent_edge_count = length(edges) - 1
    if source == target
        @inbounds for i in 1:parent_edge_count
            edge = edges[i]
            previous_kind = t.causal[_gc_cell(edge)...]
            previous_kind == _GC_NONCAUSAL && continue
            previous_source, previous_target = _gc_causal_vertices(edge, previous_kind)
            previous_source == source == previous_target && return false
        end
        return true
    end
    return !_gc_has_causal_path(t, edges, target, source, parent_edge_count)
end

function GraphCombinations.transport_weight(
    ::_GCWickTransport{Boson},
    parent_weight::BigInt,
    target_multiplicity::Int,
    ::ColoredPortEdge,
    ::ColoredPortState,
    ::ColoredPortState,
    ::PortRelabeling,
)::BigInt
    return parent_weight * target_multiplicity
end

@inline function _gc_cell_isless(a::NTuple{2,Int}, b::NTuple{2,Int})
    a[1] == b[1] || return a[1] < b[1]
    return a[2] < b[2]
end

function _gc_order_sign(cells::Vector{NTuple{2,Int}})::Int
    sign = 1
    @inbounds for i in 1:(length(cells) - 1)
        for j in (i + 1):length(cells)
            _gc_cell_isless(cells[j], cells[i]) && (sign = -sign)
        end
    end
    return sign
end

function _gc_mapped_order_sign(cells::Vector{NTuple{2,Int}}, witness::PortRelabeling)::Int
    mapped = Vector{NTuple{2,Int}}(undef, length(cells))
    @inbounds for i in eachindex(cells)
        vertex, color = cells[i]
        mapped[i] = (canonical_rank(witness, vertex), color)
    end
    return _gc_order_sign(mapped)
end

function _gc_expanded_cells(
    counts::AbstractMatrix{<:Integer}, added_vertex::Int=0, added_color::Int=0
)
    cells = Vector{NTuple{2,Int}}()
    sizehint!(cells, sum(counts) + Int(!iszero(added_vertex)))
    @inbounds for vertex in axes(counts, 1)
        for color in axes(counts, 2)
            multiplicity = Int(counts[vertex, color])
            if vertex == added_vertex && color == added_color
                multiplicity += 1
            end
            for _ in 1:multiplicity
                push!(cells, (vertex, color))
            end
        end
    end
    return cells
end

function GraphCombinations.initial_weight(
    t::_GCWickTransport{Fermion},
    ::ColoredPortState,
    ::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    source_cells = Vector{NTuple{2,Int}}(undef, length(t.source_vertices))
    target_cells = Vector{NTuple{2,Int}}(undef, length(t.target_vertices))
    @inbounds for i in eachindex(source_cells)
        source_cells[i] = (
            canonical_rank(witness, t.source_vertices[i]), t.source_colors[i]
        )
        target_cells[i] = (
            canonical_rank(witness, t.target_vertices[i]), t.target_colors[i]
        )
    end
    return big(_gc_order_sign(source_cells) * _gc_order_sign(target_cells))
end

# Selecting residual source and target ranks `r_s, r_t` contributes the cofactor sign
# `(-1)^(r_s + r_t)`; the canonical relabeling contributes the parity of the remaining ordered
# source and target slots. Equivalent target slots are summed with their own signs, so
# cancellations happen before orbit accumulation.
function GraphCombinations.transport_weight(
    ::_GCWickTransport{Fermion},
    parent_weight::BigInt,
    target_multiplicity::Int,
    added_edge::ColoredPortEdge,
    raw_child::ColoredPortState,
    ::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    source_cell = (added_edge.source, added_edge.source_port_color)
    target_cell = (added_edge.target, added_edge.target_port_color)

    parent_sources = _gc_expanded_cells(
        source_port_counts(raw_child), added_edge.source, added_edge.source_port_color
    )
    parent_targets = _gc_expanded_cells(
        target_port_counts(raw_child), added_edge.target, added_edge.target_port_color
    )

    source_rank = findfirst(==(source_cell), parent_sources)
    isnothing(source_rank) && error("Internal error: selected Wick source slot is missing.")
    target_ranks = findall(==(target_cell), parent_targets)
    length(target_ranks) == target_multiplicity || error(
        "Internal error: GraphCombinations target multiplicity disagrees with the fermionic slot count.",
    )

    residual_sources = copy(parent_sources)
    deleteat!(residual_sources, source_rank)
    source_relabel_sign = _gc_mapped_order_sign(residual_sources, witness)

    signed_minor = 0
    for target_rank in target_ranks
        residual_targets = copy(parent_targets)
        deleteat!(residual_targets, target_rank)
        target_relabel_sign = _gc_mapped_order_sign(residual_targets, witness)
        cofactor_sign = isodd(source_rank + target_rank) ? -1 : 1
        signed_minor += cofactor_sign * source_relabel_sign * target_relabel_sign
    end
    return parent_weight * signed_minor
end

@inline function _gc_causal_kind(contraction::Contraction)::Int8
    propagator = propagator_type(contraction...)
    is_advanced(propagator) && return _GC_ADVANCED
    is_retarded(propagator) && return _GC_RETARDED
    return _GC_NONCAUSAL
end

######################
# Problem construction and generation
######################

function _gc_build_wick_problem(
    args_nc::Vector{Field{S}},
    ::Val{E};
    regularise=true,
    _set_reg_to_zero=false,
    causal_pruning=true,
) where {S<:Statistics,E}
    destroys, creates = prepare_args(args_nc, Val(E))
    positions = _gc_matching_positions(args_nc)
    colors = _gc_vertex_colors(args_nc, positions)

    source_fields = Field{S}[]
    target_fields = Field{S}[]
    source_color = Vector{Int}(undef, E)
    target_color = Vector{Int}(undef, E)
    source_vertex = Vector{Int}(undef, E)
    target_vertex = Vector{Int}(undef, E)

    @inbounds for k in 1:E
        source_color[k] = _gc_intern_field_color!(source_fields, destroys[k])
        target_color[k] = _gc_intern_field_color!(target_fields, creates[k])
        source_vertex[k] = _gc_vertex_index(positions, destroys[k])
        target_vertex[k] = _gc_vertex_index(positions, creates[k])
    end

    nv, ns, nt = length(positions), length(source_fields), length(target_fields)
    source_ports = zeros(Int, nv, ns)
    target_ports = zeros(Int, nv, nt)
    @inbounds for k in 1:E
        source_ports[source_vertex[k], source_color[k]] += 1
        target_ports[target_vertex[k], target_color[k]] += 1
    end

    ps = map(position, args_nc)
    candidates = wick_candidates(
        destroys,
        creates,
        Val(E);
        regularise,
        _set_reg_to_zero,
        skip_external_pair=has_in(ps) && has_out(ps),
    )

    admissible = falses(nv, ns, nv, nt)
    causal = zeros(Int8, nv, ns, nv, nt)
    lookup = Dict{NTuple{4,Int},Contraction{S}}()
    @inbounds for k in 1:E
        for (l, contraction) in candidates[k]
            cell = (source_vertex[k], source_color[k], target_vertex[l], target_color[l])
            admissible[cell...] = true
            causal[cell...] = _gc_causal_kind(contraction)
            if haskey(lookup, cell)
                isequal(lookup[cell], contraction) || error(
                    "Internal error: colored-port encoding merged distinct Wick contractions.",
                )
            else
                lookup[cell] = contraction
            end
        end
    end

    num_colors = maximum(colors; init=0)
    allowed = falses(num_colors, ns, num_colors, nt)
    for u in 1:nv, s in 1:ns, v in 1:nv, t in 1:nt
        admissible[u, s, v, t] && (allowed[colors[u], s, colors[v], t] = true)
    end

    problem = PortMatching(source_ports, target_ports, colors, allowed)
    transport = _GCWickTransport{S}(
        admissible,
        causal,
        causal_pruning,
        source_vertex,
        source_color,
        target_vertex,
        target_color,
    )
    return problem, lookup, transport
end

function _gc_completion_contractions(
    edges::Vector{ColoredPortEdge}, lookup::Dict{NTuple{4,Int},Contraction{S}}, ::Val{E}
)::Vector{Contraction{S}} where {S<:Statistics,E}
    length(edges) == E ||
        error("Internal error: GraphCombinations returned an incomplete Wick matching.")
    contractions = Vector{Contraction{S}}(undef, E)
    @inbounds for i in eachindex(edges)
        key = _gc_cell(edges[i])
        haskey(lookup, key) || error(
            "Internal error: canonical Wick edge has no physical contraction representative.",
        )
        contractions[i] = lookup[key]
    end
    return contractions
end

function _gc_wick_contraction_with_stats(
    args_nc::Vector{Field{S}},
    ::Val{E},
    ::Val{E2};
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
    causal_pruning=true,
) where {S<:Statistics,E,E2}
    problem, lookup, transport = _gc_build_wick_problem(
        args_nc, Val(E); regularise, _set_reg_to_zero, causal_pruning
    )
    completions, stats = generation_statistics(problem, AnyConnectivity, transport)

    canonical_weights = Dict{FixedVector{E,Contraction{S}},BigInt}()
    for completion in completions
        contractions = _gc_completion_contractions(
            completion.port_edges, lookup, Val(E)
        )::Vector{Contraction{S}}
        if causal_pruning
            is_connected(contractions) || continue
        else
            passes_wick_filters(contractions) || continue
        end

        final_contractions, simplification_sign = if simplify
            advanced_to_retarded(contractions, 1)
        else
            contractions, 1
        end
        canonical = canonicalize(final_contractions)
        canonical_key = sorted_wick_key(canonical, Val(E))
        final_weight = completion.weight * Int(simplification_sign)
        canonical_weights[canonical_key] =
            get(canonical_weights, canonical_key, big(0)) + final_weight
    end

    wick_pairings = Tuple{WickPairing{S,E},FixedVector{E2,Int},Int}[]
    sizehint!(wick_pairings, length(canonical_weights))
    for (canonical, weight) in canonical_weights
        iszero(weight) && continue
        contractions = Contraction{S}[contraction for contraction in canonical]
        topology = topology_signature(contractions, Val(E2))
        pairing = WickPairing(contractions, Int8(sign(weight)), Val(E))
        push!(wick_pairings, (pairing, topology, Int(abs(weight))))
    end
    return wick_pairings, stats
end

######################
# Production routing
######################

# The direct matcher remains the low-order path. At five edges the GraphCombinations path wins for
# coherent bosons but not robustly for lossy or fermionic workloads; from seven edges on it wins in
# time and allocations across all measured workloads.
@inline _use_gc_wick(::Val{E}) where {E} = E >= 7

function _production_wick_pairings(
    args_nc::Vector{Field{S}}, ::Val{E}, ::Val{E2}; kwargs...
) where {S<:Statistics,E,E2}
    if _use_gc_wick(Val(E))
        pairings, _ = _gc_wick_contraction_with_stats(args_nc, Val(E), Val(E2); kwargs...)
        return pairings
    end
    return _wick_contraction(args_nc, Val(E), Val(E2); kwargs...)
end
