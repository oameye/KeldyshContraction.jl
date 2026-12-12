# KC-owned continuation-safe structural pruning for direct self-energy generation.
#
# The rule sees only bulk contractions. It rejects a state only when a realized edge has an
# unavoidable cut separating at least two persistent edge-containing bulk components under every
# continuation. Such a cut also separates In from Out, so the completion fails `is_irreducible`.
# The rule is conservative: a cut that leaves a vertex with only an external leg, as in a chain of
# quadratic insertions, is not detected here and is removed by the final `is_irreducible` filter.

struct _GCOnePIPruningPolicy
    bulk_allowed::Array{Bool,4}
    total_edges::Int
end

# The causal rule of a Wick transport followed by the 1PI rule.
struct _GCOnePIRule
    causal::_GCCausalRule
    policy::_GCOnePIPruningPolicy
end

function _GCOnePIRule(
    causal::_GCCausalRule, lookup::Dict{NTuple{4,Int},Contraction{S}}, edges::Val{E}
) where {S<:Statistics,E}
    return _GCOnePIRule(causal, _gc_onepi_policy(lookup, edges))
end

function GraphCombinations.keep(
    rule::_GCOnePIRule, state::ColoredPortState, added::ColoredPortEdge
)::Bool
    return GraphCombinations.keep(rule.causal, state, added) && rule.policy(state)
end

function _gc_onepi_policy(
    lookup::Dict{NTuple{4,Int},Contraction{S}}, ::Val{E}
) where {S<:Statistics,E}
    isempty(lookup) && return _GCOnePIPruningPolicy(falses(0, 0, 0, 0), E)

    max_source_vertex = maximum(cell[1] for cell in keys(lookup))
    max_source_color = maximum(cell[2] for cell in keys(lookup))
    max_target_vertex = maximum(cell[3] for cell in keys(lookup))
    max_target_color = maximum(cell[4] for cell in keys(lookup))
    bulk_allowed = falses(
        max_source_vertex, max_source_color, max_target_vertex, max_target_color
    )
    for (cell, contraction) in lookup
        bulk_allowed[cell...] = is_bulk(contraction)
    end
    return _GCOnePIPruningPolicy(bulk_allowed, E)
end

@inline function _gc_bulk_allowed(
    policy::_GCOnePIPruningPolicy,
    source_vertex::Int,
    source_color::Int,
    target_vertex::Int,
    target_color::Int,
)::Bool
    allowed = policy.bulk_allowed
    source_vertex in axes(allowed, 1) || return false
    source_color in axes(allowed, 2) || return false
    target_vertex in axes(allowed, 3) || return false
    target_color in axes(allowed, 4) || return false
    return allowed[source_vertex, source_color, target_vertex, target_color]
end

@inline function _gc_bulk_cell(policy::_GCOnePIPruningPolicy, edge::ColoredPortEdge)::Bool
    return _gc_bulk_allowed(
        policy, edge.source, edge.source_port_color, edge.target, edge.target_port_color
    )
end

@inline function _gc_connect_onepi_vertices(
    reachable::UInt128, source::Int, target::Int
)::UInt128
    source_bit = _gc_port_vertex_bit(source)
    target_bit = _gc_port_vertex_bit(target)
    if !iszero(reachable & (source_bit | target_bit))
        return reachable | source_bit | target_bit
    end
    return reachable
end

@inline function _gc_single_residual_bulk_edge(
    policy::_GCOnePIPruningPolicy, state::ColoredPortState
)::Tuple{Int,Int}
    sources = source_port_counts(state)
    targets = target_port_counts(state)
    source_vertex = 0
    source_color = 0
    target_vertex = 0
    target_color = 0

    for vertex in axes(sources, 1), color in axes(sources, 2)
        iszero(sources[vertex, color]) && continue
        source_vertex = vertex
        source_color = color
        break
    end
    iszero(source_vertex) && return 0, 0

    for vertex in axes(targets, 1), color in axes(targets, 2)
        iszero(targets[vertex, color]) && continue
        target_vertex = vertex
        target_color = color
        break
    end
    iszero(target_vertex) && return 0, 0

    _gc_bulk_allowed(policy, source_vertex, source_color, target_vertex, target_color) ||
        return 0, 0
    return source_vertex, target_vertex
end

function _gc_onepi_reachable_single_residual(
    policy::_GCOnePIPruningPolicy,
    state::ColoredPortState,
    skipped_bulk_edge::Int,
    source::Int,
    possible_source::Int,
    possible_target::Int,
)::UInt128
    edges = port_edges(state)
    reachable = _gc_port_vertex_bit(source)

    previous = zero(UInt128)
    while reachable != previous
        previous = reachable

        bulk_index = 0
        for edge in edges
            _gc_bulk_cell(policy, edge) || continue
            bulk_index += 1
            bulk_index == skipped_bulk_edge && continue
            reachable = _gc_connect_onepi_vertices(reachable, edge.source, edge.target)
        end

        iszero(possible_source) || (
            reachable = _gc_connect_onepi_vertices(
                reachable, possible_source, possible_target
            )
        )
    end
    return reachable
end

function (policy::_GCOnePIPruningPolicy)(state::ColoredPortState)::Bool
    edges = port_edges(state)
    # With more than one pairing left the remaining pairings can still heal almost every cut,
    # so the proof is only attempted at the last step.
    policy.total_edges - length(edges) > 1 && return true

    bulk_count = 0
    for edge in edges
        _gc_bulk_cell(policy, edge) && (bulk_count += 1)
    end
    bulk_count < 3 && return true

    possible_source, possible_target = _gc_single_residual_bulk_edge(policy, state)

    for skipped in 1:bulk_count
        bulk_index = 0
        source = 0
        first_remaining = 0
        for edge in edges
            _gc_bulk_cell(policy, edge) || continue
            bulk_index += 1
            bulk_index == skipped && continue
            source = edge.source
            first_remaining = bulk_index
            break
        end

        iszero(source) && continue
        reachable = _gc_onepi_reachable_single_residual(
            policy, state, skipped, source, possible_source, possible_target
        )
        bulk_index = 0
        for edge in edges
            _gc_bulk_cell(policy, edge) || continue
            bulk_index += 1
            (bulk_index == skipped || bulk_index == first_remaining) && continue
            iszero(reachable & _gc_port_vertex_bit(edge.source)) && return false
        end
    end
    return true
end
