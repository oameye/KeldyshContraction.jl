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

function _gc_wick_contraction_with_stats(
    args_nc::Vector{Field{S}},
    ::Val{E},
    ::Val{E2};
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
    causal_pruning=true,
    onepi_pruning=false,
) where {S<:Statistics,E,E2}
    problem, lookup, wick_transport = _gc_build_wick_problem(
        args_nc, Val(E); regularise, _set_reg_to_zero, causal_pruning
    )
    transport = if onepi_pruning
        _gc_with_rule(wick_transport, _GCOnePIRule(wick_transport.rule, lookup, Val(E)))
    else
        wick_transport
    end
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
        onepi_pruning && !is_irreducible(contractions) && continue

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
    if _use_gc_wick(Val(E)) && !any(is_self_conjugate, args_nc)
        pairings, _ = _gc_wick_contraction_with_stats(args_nc, Val(E), Val(E2); kwargs...)
        return pairings
    end
    return _wick_contraction(args_nc, Val(E), Val(E2); kwargs...)
end

function make_diagram_pair(
    pairing::WickPairing{S,E},
    topology::FixedVector{E2,Int},
    multiplicity::Int,
    arg_c,
    imag_factor,
    ::Val{E},
    ::Val{E2},
) where {S<:Statistics,E,E2}
    contractions = Contraction{S}[contraction for contraction in pairing.contractions]
    sort!(contractions; by=sort_by_position_and_type)
    edges = FixedVector{E,Edge{S}}(Edge(contraction) for contraction in contractions)
    prefactor = arg_c * pairing.sign * multiplicity
    return Diagram{S,E,E2}(edges, topology) => imag_factor * prefactor
end

function make_diagram!(
    diagrams::Diagrams{C,S,E1,E2},
    pairings::Vector{Tuple{WickPairing{S,E1},FixedVector{E2,Int},Int}},
    arg_c,
) where {C<:Number,S<:Statistics,E1,E2}
    isempty(pairings) && return nothing
    imag_factor = convert(C, im^E1)
    for (pairing, topology, multiplicity) in pairings
        diagram, prefactor = make_diagram_pair(
            pairing, topology, multiplicity, arg_c, imag_factor, Val(E1), Val(E2)
        )
        push!(diagrams, diagram, prefactor)
    end
    return nothing
end

function wick_contraction!(
    diagrams::Diagrams{C,S,E1,E2},
    a::QMul{A,S};
    regularise=true,
    simplify=false,
    _set_reg_to_zero=false,
) where {C<:Number,A<:Number,S<:Statistics,E1,E2}
    @assert is_conserved(a)
    @assert is_physical(a)

    pairings = _production_wick_pairings(
        a.args_nc, Val(E1), Val(E2); regularise, _set_reg_to_zero, simplify
    )
    make_diagram!(diagrams, pairings, a.arg_c)
    return nothing
end

function _wick_contraction(
    a::QAdd{C,S}, ::Val{E}, ::Val{E2}; kwargs...
) where {C<:Number,S<:Statistics,E,E2}
    args = terms(a)
    @assert all(number_of_propagators(arg) == E for arg in args)

    D = diagram_coefficient_type(C)
    diagrams = Diagrams{D,S,E,E2}()
    regularise = should_regularise(a)
    for arg in args
        wick_contraction!(diagrams, arg; regularise, kwargs...)
    end
    return diagrams
end

function _wick_contraction(
    a::QMul{C,S}, ::Val{E}, ::Val{E2}; kwargs...
) where {C<:Number,S<:Statistics,E,E2}
    @assert is_conserved(a)
    @assert is_physical(a)
    @assert number_of_propagators(a) == E

    D = diagram_coefficient_type(C)
    diagrams = Diagrams{D,S,E,E2}()
    regularise = should_regularise(a)
    wick_contraction!(diagrams, a; regularise, kwargs...)
    return diagrams
end

function _wick_contraction(
    a::QAdd{C,S}, ::Val{E}; kwargs...
) where {C<:Number,S<:Statistics,E}
    @assert is_bulk(a) "The private two-argument _wick_contraction entry point is for vacuum terms"
    return _wick_contraction(a, Val(E), Val(topology_length(E + 1)); kwargs...)
end

function _wick_contraction(
    a::QMul{C,S}, ::Val{E}; kwargs...
) where {C<:Number,S<:Statistics,E}
    @assert is_bulk(a) "The private two-argument _wick_contraction entry point is for vacuum terms"
    return _wick_contraction(a, Val(E), Val(topology_length(E + 1)); kwargs...)
end

@inline function _wick_contraction(
    in_out::QMul{CI,S}, a::QAdd{CA,S}, ::Val{E}, ::Val{O}; kwargs...
) where {CI<:Number,CA<:Number,S<:Statistics,E,O}
    C = diagram_coefficient_type(CI, CA)
    diagrams = Diagrams{C,S,E,max_edges(O)}()
    prefactor = wick_prefactor(C, Val(O))

    regularise = should_regularise(a)
    for arg in terms(a)
        wick_contraction!(diagrams, prefactor * in_out * arg; regularise, kwargs...)
    end
    return diagrams
end

@inline function _wick_contraction(
    in_out::QMul{CI,S}, L::InteractionLagrangian{CL,S}, ::Val{E}, ::Val{O}; kwargs...
) where {CI<:Number,CL<:Number,S<:Statistics,E,O}
    l = length(L.lagrangian)
    C = diagram_coefficient_type(CI, CL)
    diagrams = Diagrams{C,S,E,max_edges(O)}()
    prefactor = wick_prefactor(C, Val(O))

    regularise = should_regularise(L.lagrangian)
    for coefficients in Combinatorics.multiexponents(l, O)
        idxs = indices_from_counts(coefficients)
        mult = Combinatorics.multinomial(coefficients...)
        qmul = mult * prod(L(i).lagrangian.arguments[j] for (i, j) in pairs(idxs))
        term = prefactor * in_out * qmul
        wick_contraction!(diagrams, term; regularise, kwargs...)
    end
    return diagrams
end

"""
    wick_contraction(in_out, L, ::Val{order}, ::Val{edges}; kwargs...)

Compute Wick-contracted diagrams of an interaction with the supplied external fields.
"""
function wick_contraction(
    in_out::QMul{CI,S}, L::InteractionLagrangian{CL,S}, ::Val{O}, ::Val{E}; kwargs...
) where {CI<:Number,CL<:Number,S<:Statistics,O,E}
    _valid_propagator_edges(L, Val(O), Val(E)) || throw(
        ArgumentError(
            "The supplied Val{edges} must satisfy 2*edges == order*fields_per_vertex + 2",
        ),
    )
    return _wick_contraction(in_out, L, Val(E), Val(O); kwargs...)
end

function wick_contraction(
    in_out::QMul{CI,S},
    Ls::LagrangianSum{CL,S},
    ::Val{O},
    ::Val{E};
    simplify::Vector{Bool},
    kwargs...,
) where {CI<:Number,CL<:Number,S<:Statistics,O,E}
    all(L -> _valid_propagator_edges(L, Val(O), Val(E)), arguments(Ls)) || throw(
        ArgumentError(
            "All LagrangianSum terms must produce the supplied number of propagator edges",
        ),
    )
    ps = parameters(Ls)
    exponents = Combinatorics.multiexponents(length(Ls), O)
    L_args = arguments(Ls)

    pairs = map(exponents) do coefficients
        idxs = indices_from_counts(coefficients)
        diagrams = if allequal(idxs)
            idx = first(idxs)
            wick_contraction(
                in_out, L_args[idx], Val(O), Val(E); simplify=simplify[idx], kwargs...
            )
        else
            mult = Combinatorics.multinomial(coefficients...)
            qadd = mult * prod(L_args[j](i).lagrangian for (i, j) in enumerate(idxs))
            _simplify = prod(simplify[i] for i in idxs)

            _wick_contraction(in_out, qadd, Val(E), Val(O); simplify=_simplify, kwargs...)
        end
        return (prod(ps[idx] for idx in idxs), diagrams)
    end
    return pairs
end
