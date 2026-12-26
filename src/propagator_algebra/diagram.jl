struct Diagram{S<:Statistics,E1,E2}
    contractions::FixedVector{E1,Edge{S}}
    topology::FixedVector{E2,Int}
end

function Diagram(
    contractions::Vector{Contraction{S}}, ::Val{E}, ::Val{E2}
) where {S<:Statistics,E,E2}
    @assert length(contractions) == E "The supplied Val{edges} must match the contraction count"
    @assert E > 0 "Contraction vector must not be empty"
    sort!(contractions; by=sort_by_position_and_type)

    edges = SmallCollections.FixedVector{E,Edge{S}}(Edge(c) for c in contractions)
    return Diagram(edges, Val(E2))
end

function Diagram(
    contractions::Vector{Tuple{Field{S},Field{S}}}, ::Val{E}, ::Val{E2}
) where {S<:Statistics,E,E2}
    converted = Contraction{S}[Contraction(c) for c in contractions]
    return Diagram(converted, Val(E), Val(E2))
end

function Diagram(edges::Vector{Edge{S}}, ::Val{E}, ::Val{E2}) where {S<:Statistics,E,E2}
    @assert length(edges) == E "The supplied Val{edges} must match the contraction count"
    @assert E > 0 "Edge vector must not be empty"
    sort!(edges; by=sort_by_position_and_type)
    return Diagram(FixedVector{E,Edge{S}}(edges), Val(E2))
end

function Diagram(edges::FixedVector{E,Edge{S}}, ::Val{E2}) where {S<:Statistics,E,E2}
    topology = canonical_topology(edges, Val(E2))
    @assert length(topology) == E2 "The supplied Val{topology} must match the topology size"
    return Diagram{S,E,E2}(edges, topology)
end

function Diagram(
    d::Diagram{S,E1,E2}, momenta::FixedVector{E1,Momenta}
) where {S<:Statistics,E1,E2}
    contractions = FixedVector{E1,Edge{S}}(
        Edge(c, m) for (c, m) in zip(d.contractions, momenta)
    )
    return Diagram{S,E1,E2}(contractions, d.topology)
end

function Base.isequal(d1::Diagram{S,E1,E2}, d2::Diagram{S,E1,E2}) where {S,E1,E2}
    return isequal(contractions(d1), contractions(d2))
end
Base.:(==)(d1::Diagram{S,E1,E2}, d2::Diagram{S,E1,E2}) where {S,E1,E2} = isequal(d1, d2)
Base.hash(d::Diagram, h::UInt) = hash(contractions(d), h)
contractions(d::Diagram) = d.contractions
topology(d::Diagram) = d.topology
momenta(d::Diagram) = map(momenta, d.contractions)
topology_length(x::Int) = max(0, x - 4) # TODO review this

Base.isempty(d::Diagram) = isempty(d.contractions)

function set_reg_to_zero(d::Diagram{S,E1,E2}) where {S<:Statistics,E1,E2}
    new_contractions = map(set_reg_to_zero, d.contractions)
    return Diagram{S,E1,E2}(new_contractions, d.topology)
end

################
#   Diagrams
###############

"""Coefficient representation used after Wick factors are applied."""
diagram_coefficient_type(::Type{C}) where {C<:Number} = promote_type(C, ComplexRationals)
function diagram_coefficient_type(::Type{C}, ::Type{D}) where {C<:Number,D<:Number}
    return diagram_coefficient_type(promote_type(C, D))
end

struct Diagrams{C<:Number,S<:Statistics,E1,E2}
    diagrams::Dict{Diagram{S,E1,E2},C}

    function Diagrams{C,S,E1,E2}(
        diagrams::Dict{Diagram{S,E1,E2},C}
    ) where {C<:Number,S<:Statistics,E1,E2}
        for diagram in keys(diagrams)
            diagrams[diagram] = _simplify(diagrams[diagram])
        end
        return new{C,S,E1,E2}(diagrams)
    end
end

function Diagrams(diagrams::Dict{Diagram{S,E1,E2},C}) where {C<:Number,S<:Statistics,E1,E2}
    return Diagrams{C,S,E1,E2}(diagrams)
end

function Diagrams{C,S,E1,E2}() where {C<:Number,S<:Statistics,E1,E2}
    return Diagrams{C,S,E1,E2}(Dict{Diagram{S,E1,E2},C}())
end

function Diagrams(
    diagrams::Vector{Diagram{S,E1,E2}}, prefactor::C
) where {C<:Number,S<:Statistics,E1,E2}
    value = _simplify(prefactor)
    dict = Dict{Diagram{S,E1,E2},C}(d => value for d in diagrams)
    return Diagrams{C,S,E1,E2}(dict)
end

function Diagrams(
    contractions::Vector{Vector{Contraction{S}}}, prefactor::C, ::Val{E}, ::Val{E2}
) where {C<:Number,S<:Statistics,E,E2}
    @assert !isempty(contractions) "Contraction vector must not be empty"
    c = first(contractions)
    @assert length(c) == E "The supplied Val{edges} must match the contraction count"

    D = diagram_coefficient_type(C)
    imag_factor = convert(D, im^E)
    value = convert(D, prefactor)
    dict = Dict{Diagram{S,E,E2},D}(
        Diagram(cn, Val(E), Val(E2)) => _simplify(imag_factor * value) for
        cn in contractions
    )
    return Diagrams{D,S,E,E2}(dict)
end

function Base.isequal(d1::Diagrams{C,S,E1,E2}, d2::Diagrams{C,S,E1,E2}) where {C,S,E1,E2}
    return isequal(d1.diagrams, d2.diagrams)
end
function Base.:(==)(d1::Diagrams{C,S,E1,E2}, d2::Diagrams{C,S,E1,E2}) where {C,S,E1,E2}
    return isequal(d1, d2)
end
Base.hash(d::Diagrams, h::UInt) = hash(d.diagrams, h)
Base.iszero(d::Diagrams) = isempty(d.diagrams)
function SmallCollections.default(::Type{Diagrams{C,S,E1,E2}}) where {C,S,E1,E2}
    return Diagrams{C,S,E1,E2}()
end

number_of_propagators(a::QMul) = length(a) ÷ 2
number_of_propagators(a::QAdd) = length(first(a.arguments)) ÷ 2
number_of_propagators(L::InteractionLagrangian) = length(first(L.lagrangian.arguments)) ÷ 2

function Base.push!(
    collection::Diagrams{C,S,E1,E2}, diagram::Diagram{S,E1,E2}, prefactor::Number
) where {C<:Number,S<:Statistics,E1,E2}
    value = _simplify(convert(C, prefactor))
    if haskey(collection.diagrams, diagram)
        combined = _simplify(collection.diagrams[diagram] + value)
        if iszero(combined)
            delete!(collection.diagrams, diagram)
        else
            collection.diagrams[diagram] = combined
        end
    else
        collection.diagrams[diagram] = value
    end
    return collection
end

function filter_nonzero!(collection::Diagrams)
    filter!((kv) -> !iszero(kv[2]), collection.diagrams)
    return collection
end

Base.collect(collection::Diagrams) = collect(keys(collection.diagrams))

function Base.:*(
    prefactor::P, collection::Diagrams{C,S,E1,E2}
) where {P<:Number,C<:Number,S<:Statistics,E1,E2}
    D = promote_type(P, C)
    p = convert(D, prefactor)
    dict = Dict{Diagram{S,E1,E2},D}(
        diagram => _simplify(p * convert(D, value)) for (diagram, value) in collection
    )
    return Diagrams{D,S,E1,E2}(dict)
end
Base.:*(diagrams::Diagrams, prefactor::Number) = prefactor * diagrams

Base.iterate(collection::Diagrams) = iterate(collection.diagrams)
Base.iterate(collection::Diagrams, state) = iterate(collection.diagrams, state)
Base.length(collection::Diagrams) = length(collection.diagrams)
Base.eltype(::Type{Diagrams{C,S,E1,E2}}) where {C,S,E1,E2} = Pair{Diagram{S,E1,E2},C}

function Base.adjoint(d::Diagrams{C,S,E1,E2}) where {C<:Number,S<:Statistics,E1,E2}
    dict = Dict{Diagram{S,E1,E2},C}(adjoint_diagram(pair) for pair in d)
    return Diagrams{C,S,E1,E2}(dict)
end

balanced_orientation(c::Contraction)::Bool = balanced_orientation(fields(c))

"""Return whether a diagram carries external `In` and `Out` legs."""
has_external_legs(d::Diagram) = any(e -> is_in(Contraction(fields(e))), contractions(d))

function _amputated_leg_indices_undirected(
    _contractions::AbstractVector{<:Edge}, verts::Vector{Int}
)::Tuple{Int,Int}
    degree_per_vertex, remainder = divrem(2 * length(_contractions) + 2, length(verts))
    iszero(remainder) || return (0, 0)
    degrees = zeros(Int, length(verts))
    for e in _contractions
        _out, _in = fields(e)
        degrees[searchsortedfirst(verts, Int(index(_out)))] += 1
        degrees[searchsortedfirst(verts, Int(index(_in)))] += 1
    end
    out_leg = 0
    in_leg = 0
    for i in eachindex(verts)
        deficit = degree_per_vertex - degrees[i]
        deficit < 0 && return (0, 0)
        if deficit == 2
            (iszero(out_leg) && iszero(in_leg)) || return (0, 0)
            out_leg = verts[i]
            in_leg = verts[i]
        elseif deficit == 1
            if iszero(out_leg)
                out_leg = verts[i]
            elseif iszero(in_leg)
                in_leg = verts[i]
            else
                return (0, 0)
            end
        elseif deficit != 0
            return (0, 0)
        end
    end
    return (iszero(out_leg) || iszero(in_leg)) ? (0, 0) : (out_leg, in_leg)
end

"""Infer the bulk attachment vertices of an amputated diagram."""
function amputated_leg_indices(d::Diagram)
    _contractions = contractions(d)
    verts = sort!(unique(Int(index(f)) for e in _contractions for f in fields(e)))
    isempty(verts) && return (0, 0)
    if any(e -> is_self_conjugate(e.out), _contractions)
        # In Mixed theories with an internal real boson and an oriented complex target,
        # oriented degree imbalance uniquely determines (out_leg, in_leg).
        n_verts = length(verts)
        dir_out = zeros(Int, n_verts)
        dir_in = zeros(Int, n_verts)
        has_oriented = false
        for e in _contractions
            _out, _in = fields(e)
            is_self_conjugate(_out) && continue
            has_oriented = true
            dir_out[searchsortedfirst(verts, Int(index(_out)))] += 1
            dir_in[searchsortedfirst(verts, Int(index(_in)))] += 1
        end
        if has_oriented
            out_leg = 0
            in_leg = 0
            valid = true
            for i in 1:n_verts
                delta = dir_out[i] - dir_in[i]
                if delta == 1
                    iszero(out_leg) ? (out_leg = verts[i]) : (valid=false; break)
                elseif delta == -1
                    iszero(in_leg) ? (in_leg = verts[i]) : (valid=false; break)
                elseif delta != 0
                    valid = false
                    break
                end
            end
            if valid && !iszero(out_leg) && !iszero(in_leg)
                return (out_leg, in_leg)
            end
        end
        return _amputated_leg_indices_undirected(_contractions, verts)
    end
    valence, remainder = divrem(length(_contractions) + 1, length(verts))
    iszero(remainder) || return (0, 0)
    outgoing = zeros(Int, length(verts))
    incoming = zeros(Int, length(verts))
    for e in _contractions
        _out, _in = fields(e)
        outgoing[searchsortedfirst(verts, Int(index(_out)))] += 1
        incoming[searchsortedfirst(verts, Int(index(_in)))] += 1
    end
    out_leg = count(<(valence), incoming) == 1 ? verts[findfirst(<(valence), incoming)] : 0
    in_leg = count(<(valence), outgoing) == 1 ? verts[findfirst(<(valence), outgoing)] : 0
    return (out_leg, in_leg)
end

"""Restore inferable external contractions of an amputated diagram."""
function with_external_legs(d::Diagram{S}) where {S<:Statistics}
    _contractions = Contraction{S}[Contraction(fields(e)) for e in contractions(d)]
    has_external_legs(d) && return (_contractions, 0)
    out_leg, in_leg = amputated_leg_indices(d)
    (iszero(out_leg) || iszero(in_leg)) && return (_contractions, -1)
    _out, _in = first(_contractions)
    push!(_contractions, Contraction(_out(Out()), _in(Bulk(out_leg))))
    push!(_contractions, Contraction(_out(Bulk(in_leg)), _in(In())))
    return (_contractions, 2)
end

function adjoint_diagram(
    pair::Pair{Diagram{S,E1,E2},C}
)::Pair{Diagram{S,E1,E2},C} where {C<:Number,S<:Statistics,E1,E2}
    d, prefactor = pair
    _contractions = contractions(d)
    minus_signs = count(is_keldysh, _contractions)
    prefactor′ = prefactor * (-1)^minus_signs

    legged, added = with_external_legs(d)
    adjoint_edges = if added < 0
        Edge{S}[adjoint(e) for e in _contractions]
    else
        reversed = Contraction{S}[reverse_contraction(c) for c in legged]
        canonical = canonicalize(reversed)
        kept = Contraction{S}[canonical[i] for i in 1:(length(canonical) - added)]
        endpoint_sign = _canonicalize_symmetric_endpoints!(kept)
        prefactor′ *= endpoint_sign
        Edge{S}[Edge(c.out, c.in, _nambu_propagator_type(c)) for c in kept]
    end

    sorted_adjoint_edges = sort(collect(adjoint_edges); by=sort_by_position_and_type)
    edges = SmallCollections.FixedVector{E1,Edge{S}}(e for e in sorted_adjoint_edges)
    diagram = Diagram(edges, Val(E2))
    return diagram => convert(C, _simplify(adjoint(prefactor′)))
end

function set_reg_to_zero(d::Diagrams{C,S,E1,E2}) where {C<:Number,S<:Statistics,E1,E2}
    diagrams = Diagrams{C,S,E1,E2}()
    for (diagram, value) in d
        push!(diagrams, set_reg_to_zero(diagram), value)
    end
    return diagrams
end

"""
Compute the uncolored canonical topology signature of a diagram.

Physical diagram canonicalization deliberately includes field family, internal indices,
Keldysh component, orientation, regularisation, and propagator type. `Diagram.topology` has a
different contract: it identifies the undirected bulk multigraph up to isomorphism, independently
of physical edge colors (see `topology_signature`).
"""
function canonical_topology(
    edges::FixedVector{E,Edge{S}}, ::Val{E2}
) where {S<:Statistics,E,E2}
    return topology_signature(edges, Val(E2))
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

max_edges(n::Integer)::Integer = n * (n - 1) ÷ 2

function is_not_equal_time_bulk_edge(edge)
    return !(typemin(Int8) ∈ edge) && !(typemax(Int8) ∈ edge) && !isequal(edge[1], edge[2])
end

function topologies(ds::Diagrams{C,S,E1,E2}) where {C<:Number,S<:Statistics,E1,E2}
    terms = collect(keys(ds.diagrams))
    diagram_topologies = getfield.(terms, :topology)
    _topologies = unique(diagram_topologies)
    result = Dict{FixedVector{E2,Int},Vector{Diagram{S,E1,E2}}}()
    for topology in _topologies
        idxs = findall(
            i ->
                length(i) == length(topology) &&
                all(j -> i[j] == topology[j], eachindex(i)),
            diagram_topologies,
        )
        result[topology] = terms[idxs]
    end
    return result
end

function _simplify_prefactors!(g::Diagrams)
    for k in keys(g.diagrams)
        g.diagrams[k] = _simplify(g.diagrams[k])
    end
    return nothing
end
