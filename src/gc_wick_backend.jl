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
Causal pruning rule of the GraphCombinations Wick backend.

`causal` classifies each port cell `[source_vertex, source_color, target_vertex, target_color]` as
retarded, advanced, or noncausal. With `prune` set, the rule rejects a child as soon as its added
edge closes a causal cycle, which is extension-monotone.
"""
struct _GCCausalRule
    causal::Array{Int8,4}
    prune::Bool
end

"""
Fermionic Wick transport: the matching signs of the ordered field string.
"""
struct _GCFermionTransport{R} <: AbstractTransport{BigInt}
    signs::MatchingSigns
    rule::R
end

"""
Mixed Bose-Fermi Wick transport: bosonic port matchings accumulate permanent multiplicities
while fermionic port matchings track exact Grassmann determinant signs.
"""
struct _GCMixedTransport{R} <: AbstractTransport{BigInt}
    fermion_sources::Vector{NTuple{2,Int}}
    fermion_targets::Vector{NTuple{2,Int}}
    is_fermion_source::Vector{Bool}
    is_fermion_target::Vector{Bool}
    rule::R
end

_gc_with_rule(::PrunedMultiplicities, rule) = PrunedMultiplicities(rule)
_gc_with_rule(t::_GCFermionTransport, rule) = _GCFermionTransport(t.signs, rule)
function _gc_with_rule(t::_GCMixedTransport, rule)
    return _GCMixedTransport(
        t.fermion_sources,
        t.fermion_targets,
        t.is_fermion_source,
        t.is_fermion_target,
        rule,
    )
end

function GraphCombinations.keep(
    t::_GCFermionTransport, state::ColoredPortState, added::ColoredPortEdge
)::Bool
    return GraphCombinations.keep(t.rule, state, added)
end

function GraphCombinations.keep(
    t::_GCMixedTransport, state::ColoredPortState, added::ColoredPortEdge
)::Bool
    return GraphCombinations.keep(t.rule, state, added)
end

function _gc_port_order_sign(cells::Vector{NTuple{2,Int}}, witness::PortRelabeling)::Int
    sign = 1
    @inbounds for i in eachindex(cells), j in (i + 1):lastindex(cells)
        a = (canonical_rank(witness, cells[i][1]), cells[i][2])
        b = (canonical_rank(witness, cells[j][1]), cells[j][2])
        b < a && (sign = -sign)
    end
    return sign
end

function _gc_fermion_relabeling_sign(
    counts::AbstractMatrix{<:Integer}, witness::PortRelabeling, is_fermion::Vector{Bool}
)::Int
    odd = false
    @inbounds for u in axes(counts, 1)
        su = 0
        for c in axes(counts, 2)
            is_fermion[c] && (su += counts[u, c])
        end
        isodd(su) || continue
        for v in (u + 1):lastindex(counts, 1)
            canonical_rank(witness, u) > canonical_rank(witness, v) || continue
            sv = 0
            for c in axes(counts, 2)
                is_fermion[c] && (sv += counts[v, c])
            end
            odd ⊻= isodd(sv)
        end
    end
    return odd ? -1 : 1
end

function _gc_fermion_ports_before(
    counts::AbstractMatrix{<:Integer},
    vertex::Int,
    color::Int,
    is_fermion::Vector{Bool},
)::Int
    before = 0
    @inbounds for v in 1:(vertex - 1)
        for c in axes(counts, 2)
            is_fermion[c] && (before += counts[v, c])
        end
    end
    @inbounds for c in 1:(color - 1)
        is_fermion[c] && (before += counts[vertex, c])
    end
    return before
end

function GraphCombinations.initial_weight(
    t::_GCMixedTransport,
    ::ColoredPortState,
    ::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    return big(
        _gc_port_order_sign(t.fermion_sources, witness) *
        _gc_port_order_sign(t.fermion_targets, witness),
    )
end

function GraphCombinations.transport_weight(
    t::_GCMixedTransport,
    parent_weight::BigInt,
    target_multiplicity::Int,
    edge::ColoredPortEdge,
    raw_child::ColoredPortState,
    ::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    sources = source_port_counts(raw_child)
    targets = target_port_counts(raw_child)
    relabel =
        _gc_fermion_relabeling_sign(sources, witness, t.is_fermion_source) *
        _gc_fermion_relabeling_sign(targets, witness, t.is_fermion_target)
    if !t.is_fermion_source[edge.source_port_color]
        return BigInt(target_multiplicity * relabel) * parent_weight
    end
    iseven(target_multiplicity) && return zero(BigInt)
    slots =
        _gc_fermion_ports_before(
            sources, edge.source, edge.source_port_color, t.is_fermion_source
        ) + _gc_fermion_ports_before(
            targets, edge.target, edge.target_port_color, t.is_fermion_target
        )
    sign = (isodd(slots) ? -1 : 1) * relabel
    return sign * parent_weight
end

function GraphCombinations.initial_weight(
    t::_GCFermionTransport,
    raw::ColoredPortState,
    canonical::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    return GraphCombinations.initial_weight(t.signs, raw, canonical, witness)
end

function GraphCombinations.transport_weight(
    t::_GCFermionTransport,
    parent_weight::BigInt,
    target_multiplicity::Int,
    added_edge::ColoredPortEdge,
    raw_child::ColoredPortState,
    canonical_child::ColoredPortState,
    witness::PortRelabeling,
)::BigInt
    return GraphCombinations.transport_weight(
        t.signs,
        parent_weight,
        target_multiplicity,
        added_edge,
        raw_child,
        canonical_child,
        witness,
    )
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
    t::_GCCausalRule, edges, source::Int, target::Int, edge_count::Int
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
    t::_GCCausalRule, state::ColoredPortState, added::ColoredPortEdge
)::Bool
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
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    causal_pruning=true,
) where {S<:Statistics}
    destroys, creates = prepare_args(args_nc, E)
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
        E;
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

    # Admissibility depends on the fields and on whether the two ports share a vertex
    # (equal-time regularisation), so it is a vertex-color table for two vertices and one for a
    # single vertex.
    num_colors = maximum(colors; init=0)
    allowed = falses(num_colors, ns, num_colors, nt)
    loops = falses(num_colors, ns, nt)
    for u in 1:nv, s in 1:ns, v in 1:nv, t in 1:nt
        admissible[u, s, v, t] || continue
        if u == v
            loops[colors[u], s, t] = true
        else
            allowed[colors[u], s, colors[v], t] = true
        end
    end
    for u in 1:nv, s in 1:ns, v in 1:nv, t in 1:nt
        expected = u == v ? loops[colors[u], s, t] : allowed[colors[u], s, colors[v], t]
        admissible[u, s, v, t] == expected ||
            error("Internal error: Wick admissibility is not a function of vertex colors.")
    end

    problem = PortMatching(source_ports, target_ports, colors, allowed, loops)
    rule = _GCCausalRule(causal, causal_pruning)
    source_is_fermion = Bool[is_fermionic(f) for f in source_fields]
    target_is_fermion = Bool[is_fermionic(f) for f in target_fields]
    transport = _gc_wick_transport(
        S,
        rule,
        source_vertex,
        source_color,
        target_vertex,
        target_color,
        source_is_fermion,
        target_is_fermion,
    )
    return problem, lookup, transport
end

# Bosons keep the compact traversal of GraphCombinations: multiplicity weights with a rule.
function _gc_wick_transport(::Type{Boson}, rule::_GCCausalRule, _, _, _, _, _, _)
    return PrunedMultiplicities(rule)
end
function _gc_wick_transport(
    ::Type{Fermion},
    rule::_GCCausalRule,
    source_vertex::Vector{Int},
    source_color::Vector{Int},
    target_vertex::Vector{Int},
    target_color::Vector{Int},
    _,
    _,
)
    signs = MatchingSigns(
        collect(zip(source_vertex, source_color)), collect(zip(target_vertex, target_color))
    )
    return _GCFermionTransport(signs, rule)
end
function _gc_wick_transport(
    ::Type{Mixed},
    rule::_GCCausalRule,
    source_vertex::Vector{Int},
    source_color::Vector{Int},
    target_vertex::Vector{Int},
    target_color::Vector{Int},
    source_is_fermion::Vector{Bool},
    target_is_fermion::Vector{Bool},
)
    fermion_sources = NTuple{2,Int}[
        (source_vertex[k], source_color[k]) for
        k in eachindex(source_vertex) if source_is_fermion[source_color[k]]
    ]
    fermion_targets = NTuple{2,Int}[
        (target_vertex[k], target_color[k]) for
        k in eachindex(target_vertex) if target_is_fermion[target_color[k]]
    ]
    return _GCMixedTransport(
        fermion_sources, fermion_targets, source_is_fermion, target_is_fermion, rule
    )
end

######################
# Slot-tagged port coloring (vertex-local slots)
######################

function _gc_intern_slot_field_color!(
    colors::Vector{Tuple{Field{S},UInt8}}, field::Field{S}, local_slot::UInt8
) where {S<:Statistics}
    key = (_gc_normalized_field(field), local_slot)
    index = findfirst(x -> isequal(x, key), colors)
    if isnothing(index)
        push!(colors, key)
        return length(colors)
    end
    return index
end

function _gc_slot_vertex_signature(
    destroys::Vector{Field{S}},
    creates::Vector{Field{S}},
    destroy_slots::Vector{UInt8},
    create_slots::Vector{UInt8},
    p::Position,
) where {S<:Statistics}
    signature = Tuple{Field{S},UInt8}[]
    @inbounds for k in eachindex(destroys)
        if isequal(position(destroys[k]), p)
            push!(signature, (_gc_normalized_field(destroys[k]), destroy_slots[k]))
        end
    end
    @inbounds for k in eachindex(creates)
        if isequal(position(creates[k]), p)
            push!(signature, (_gc_normalized_field(creates[k]), create_slots[k]))
        end
    end
    sort!(signature; by=t -> (t[2], t[1]))
    return signature
end

function _gc_slot_vertex_colors(
    destroys::Vector{Field{S}},
    creates::Vector{Field{S}},
    destroy_slots::Vector{UInt8},
    create_slots::Vector{UInt8},
    positions::Vector{Position},
) where {S<:Statistics}
    num_fixed = count(p -> is_out(p) || is_in(p), positions)
    colors = zeros(Int, length(positions))
    signatures = Vector{Vector{Tuple{Field{S},UInt8}}}()
    for vertex in eachindex(positions)
        if vertex <= num_fixed
            colors[vertex] = vertex
            continue
        end
        signature = _gc_slot_vertex_signature(
            destroys, creates, destroy_slots, create_slots, positions[vertex]
        )
        index = findfirst(existing -> isequal(existing, signature), signatures)
        if isnothing(index)
            push!(signatures, signature)
            index = length(signatures)
        end
        colors[vertex] = num_fixed + index
    end
    return colors
end

"""
Build a GraphCombinations port-matching problem whose port colors carry a vertex-local
`local_slot::UInt8` tag alongside the normalized `Field`. Because `local_slot` is
vertex-local, identical bulk vertices share the same vertex color and retain the full `O!`
automorphism quotient while keeping distinct slots within a vertex (e.g. bilocal sites or
internal-index roles) separate.
"""
function _gc_build_slot_wick_problem(
    destroys::Vector{Field{S}},
    creates::Vector{Field{S}},
    destroy_slots::Vector{UInt8},
    create_slots::Vector{UInt8},
    E::Int;
    regularise::Bool=true,
    _set_reg_to_zero::Bool=false,
    causal_pruning::Bool=true,
    skip_external_pair::Bool=true,
) where {S<:Statistics}
    all_fields = Vector{Field{S}}(undef, 2E)
    copyto!(all_fields, 1, destroys, 1, E)
    copyto!(all_fields, E + 1, creates, 1, E)
    positions = _gc_matching_positions(all_fields)
    colors = _gc_slot_vertex_colors(
        destroys, creates, destroy_slots, create_slots, positions
    )

    source_fields = Tuple{Field{S},UInt8}[]
    target_fields = Tuple{Field{S},UInt8}[]
    source_color = Vector{Int}(undef, E)
    target_color = Vector{Int}(undef, E)
    source_vertex = Vector{Int}(undef, E)
    target_vertex = Vector{Int}(undef, E)

    @inbounds for k in 1:E
        source_color[k] = _gc_intern_slot_field_color!(
            source_fields, destroys[k], destroy_slots[k]
        )
        target_color[k] = _gc_intern_slot_field_color!(
            target_fields, creates[k], create_slots[k]
        )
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

    admissible = falses(nv, ns, nv, nt)
    causal = zeros(Int8, nv, ns, nv, nt)
    lookup = Dict{NTuple{4,Int},Tuple{Contraction{S},UInt8,UInt8}}()
    @inbounds for k in 1:E
        fu = destroys[k]
        su = destroy_slots[k]
        for l in 1:E
            fb = creates[l]
            sb = create_slots[l]
            if skip_external_pair && is_out(position(fu)) && is_in(position(fb))
                continue
            end
            potential = Contraction(fu, fb)
            contraction_filter(potential) || continue
            regularise && !regular(potential) && continue
            if regularise && _set_reg_to_zero
                different_position = !allequal(position.(potential))
                if different_position || is_keldysh(potential)
                    potential = map(set_reg_to_zero, potential)
                end
            end
            cell = (source_vertex[k], source_color[k], target_vertex[l], target_color[l])
            admissible[cell...] = true
            causal[cell...] = _gc_causal_kind(potential)
            entry = (potential, su, sb)
            if haskey(lookup, cell)
                isequal(lookup[cell], entry) || error(
                    "Internal error: slot-colored port encoding merged distinct Wick contractions.",
                )
            else
                lookup[cell] = entry
            end
        end
    end

    num_colors = maximum(colors; init=0)
    allowed = falses(num_colors, ns, num_colors, nt)
    loops = falses(num_colors, ns, nt)
    for u in 1:nv, s in 1:ns, v in 1:nv, t in 1:nt
        admissible[u, s, v, t] || continue
        if u == v
            loops[colors[u], s, t] = true
        else
            allowed[colors[u], s, colors[v], t] = true
        end
    end
    for u in 1:nv, s in 1:ns, v in 1:nv, t in 1:nt
        expected = u == v ? loops[colors[u], s, t] : allowed[colors[u], s, colors[v], t]
        admissible[u, s, v, t] == expected || error(
            "Internal error: slot-tagged Wick admissibility is not a function of vertex colors.",
        )
    end

    problem = PortMatching(source_ports, target_ports, colors, allowed, loops)
    rule = _GCCausalRule(causal, causal_pruning)
    source_is_fermion = Bool[is_fermionic(f) for (f, _) in source_fields]
    target_is_fermion = Bool[is_fermionic(f) for (f, _) in target_fields]
    transport = _gc_wick_transport(
        S,
        rule,
        source_vertex,
        source_color,
        target_vertex,
        target_color,
        source_is_fermion,
        target_is_fermion,
    )
    return problem, lookup, transport
end

function _gc_completion_slot_contractions(
    edges::Vector{ColoredPortEdge},
    lookup::Dict{NTuple{4,Int},Tuple{Contraction{S},UInt8,UInt8}},
    E::Int,
)::Tuple{Vector{Contraction{S}},Vector{Tuple{UInt8,UInt8}}} where {S<:Statistics}
    length(edges) == E ||
        error("Internal error: GraphCombinations returned an incomplete Wick matching.")
    contractions = Vector{Contraction{S}}(undef, E)
    slots = Vector{Tuple{UInt8,UInt8}}(undef, E)
    @inbounds for i in eachindex(edges)
        key = _gc_cell(edges[i])
        haskey(lookup, key) || error(
            "Internal error: canonical slot Wick edge has no physical contraction representative.",
        )
        c, su, sb = lookup[key]
        contractions[i] = c
        slots[i] = (su, sb)
    end
    return contractions, slots
end

function _gc_completion_contractions(
    edges::Vector{ColoredPortEdge}, lookup::Dict{NTuple{4,Int},Contraction{S}}, E::Int
)::Vector{Contraction{S}} where {S<:Statistics}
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
