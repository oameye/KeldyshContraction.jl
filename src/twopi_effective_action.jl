const _UNINDEXED_EDGE_SLOT = InternalIndex(:_, :none)
const _EMPTY_EDGE_INDICES = Tuple{InternalIndex,InternalIndex}[]
const _EMPTY_INDEX_TENSOR = IndexTensor()

"""Formal full-propagator vacuum diagram used inside the 2PI effective action."""
struct TwoPIDiagram{S<:Statistics}
    contractions::Vector{Contraction{S}}
    topology::Vector{Int}
    edge_indices::Vector{Tuple{InternalIndex,InternalIndex}}
    vertex_tensor::IndexTensor
    cached_hash::UInt
end

function TwoPIDiagram(
    contractions::Vector{Contraction{S}}, topology::Vector{Int}
) where {S<:Statistics}
    return TwoPIDiagram{S}(
        contractions, topology, _EMPTY_EDGE_INDICES, _EMPTY_INDEX_TENSOR, hash(contractions)
    )
end

function TwoPIDiagram(
    contractions::Vector{Contraction{S}},
    topology::Vector{Int},
    edge_indices::Vector{Tuple{InternalIndex,InternalIndex}},
    vertex_tensor::IndexTensor,
) where {S<:Statistics}
    h = if isempty(edge_indices)
        hash(contractions)
    else
        hash(vertex_tensor, hash(edge_indices, hash(contractions)))
    end
    return TwoPIDiagram{S}(contractions, topology, edge_indices, vertex_tensor, h)
end

function Base.isequal(a::TwoPIDiagram{S}, b::TwoPIDiagram{S}) where {S}
    return a.cached_hash == b.cached_hash &&
           isequal(a.contractions, b.contractions) &&
           isequal(a.edge_indices, b.edge_indices) &&
           isequal(a.vertex_tensor, b.vertex_tensor)
end
Base.:(==)(a::TwoPIDiagram{S}, b::TwoPIDiagram{S}) where {S} = isequal(a, b)
Base.hash(d::TwoPIDiagram, h::UInt) = hash(TwoPIDiagram, hash(d.cached_hash, h))

twopi_contractions(d::TwoPIDiagram) = d.contractions
twopi_topology(d::TwoPIDiagram) = d.topology
twopi_edge_indices(d::TwoPIDiagram) = d.edge_indices
twopi_vertex_tensor(d::TwoPIDiagram) = d.vertex_tensor
is_edge_indexed(d::TwoPIDiagram) = !isempty(d.edge_indices)

function _twopi_contract_vacuum_tensor(
    d::TwoPIDiagram; dimension::Symbol=:N, dimension_value::Int=0
)::IndexTensor
    isempty(d.edge_indices) && return IndexTensor(FlavorPolynomial(1, dimension))
    tensor = d.vertex_tensor
    contracted = InternalIndex[]
    for (o_idx, i_idx) in d.edge_indices
        o_idx.space === :none && continue
        tensor = tensor * IndexTensor(KroneckerDelta(o_idx, i_idx), dimension)
        push!(contracted, o_idx)
        push!(contracted, i_idx)
    end
    return contract_indices(tensor, contracted; dimension, dimension_value)
end

function _twopi_cut_edge_tensor(
    d::TwoPIDiagram,
    cut_index::Int,
    ext_out::InternalIndex,
    ext_in::InternalIndex;
    reversed::Bool=false,
    dimension::Symbol=:N,
    dimension_value::Int=0,
)::IndexTensor
    if isempty(d.edge_indices)
        isempty(d.contractions) || throw(
            ArgumentError(
                "cannot differentiate unindexed TwoPIDiagram with $(length(d.contractions)) contractions",
            ),
        )
        return IndexTensor(FlavorPolynomial(1, dimension))
    end
    tensor = d.vertex_tensor
    contracted = InternalIndex[]
    for (k, (o_idx, i_idx)) in enumerate(d.edge_indices)
        o_idx.space === :none && continue
        push!(contracted, o_idx)
        push!(contracted, i_idx)
        if k == cut_index
            # In Σ_{row, col} ∝ δΓ₂ / δG_{col, row}, cut.in carries row (ext_out)
            # and cut.out carries column (ext_in); for a reversed cut (rev_cut),
            # endpoints swap so cut.out carries row (ext_out) and cut.in carries column (ext_in).
            row_idx, col_idx = reversed ? (o_idx, i_idx) : (i_idx, o_idx)
            tensor =
                tensor *
                IndexTensor(KroneckerDelta(row_idx, ext_out), dimension) *
                IndexTensor(KroneckerDelta(col_idx, ext_in), dimension)
        else
            tensor = tensor * IndexTensor(KroneckerDelta(o_idx, i_idx), dimension)
        end
    end
    return contract_indices(tensor, contracted; dimension, dimension_value)
end

"""
$(DocStringExtensions.TYPEDEF)

Fixed-order two-particle-irreducible vacuum contribution ``Γ₂`` generated from a Keldysh
interaction action.

Unlike ordinary perturbative propagator diagrams, this representation is a functional of formal
full propagators. It therefore retains Keldysh components that vanish only after restricting to the
physical propagator manifold, including the quantum--quantum component. Physical causal pruning is
not applied before functional differentiation.

`TwoPIEffectiveAction` is diagrammatic compiler IR. It does not solve a Dyson or Kadanoff--Baym
equation.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct TwoPIEffectiveAction{C<:Number,S<:Statistics}
    "Canonical connected 2PI vacuum diagrams with exact coefficients."
    diagrams::Dict{TwoPIDiagram{S},C}
    "Perturbation order."
    order::Int
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "Physical field families appearing in the interaction."
    families::Vector{FieldFamily{S}}
end

order(Γ::TwoPIEffectiveAction) = Γ.order
statistics(::TwoPIEffectiveAction{C,S}) where {C,S} = S
parameters(Γ::TwoPIEffectiveAction) = Γ.parameter
field_families(Γ::TwoPIEffectiveAction) = copy(Γ.families)
Base.length(Γ::TwoPIEffectiveAction) = length(Γ.diagrams)
Base.iszero(Γ::TwoPIEffectiveAction) = isempty(Γ.diagrams)
Base.iterate(Γ::TwoPIEffectiveAction) = iterate(Γ.diagrams)
Base.iterate(Γ::TwoPIEffectiveAction, state) = iterate(Γ.diagrams, state)
Base.pairs(Γ::TwoPIEffectiveAction) = pairs(Γ.diagrams)

function Base.isequal(
    a::TwoPIEffectiveAction{C1,S}, b::TwoPIEffectiveAction{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return a.order == b.order &&
           isequal(a.diagrams, b.diagrams) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.families, b.families)
end
function Base.:(==)(
    a::TwoPIEffectiveAction{C1,S}, b::TwoPIEffectiveAction{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(Γ::TwoPIEffectiveAction, h::UInt)
    return hash(
        TwoPIEffectiveAction,
        hash(Γ.order, hash(Γ.families, hash(Γ.parameter, hash(Γ.diagrams, h)))),
    )
end

"""Return a copy of the exact canonical ``Γ₂`` diagram map."""
twopi_terms(Γ::TwoPIEffectiveAction) = copy(Γ.diagrams)

function _twopi_formal_candidates(
    destroys::Vector{Field{S}}, creates::Vector{Field{S}}, E::Int
)::Vector{Vector{Tuple{Int,Contraction{S}}}} where {S<:Statistics}
    rows = Vector{Vector{Tuple{Int,Contraction{S}}}}(undef, E)
    for k in 1:E
        candidates = Tuple{Int,Contraction{S}}[]
        for l in 1:E
            potential = Contraction(destroys[k], creates[l])
            contraction_compatible(S, potential.out, potential.in) || continue
            balanced_orientation(potential) || continue
            is_physical_propagator(potential) || continue
            push!(candidates, (l, potential))
        end
        rows[k] = candidates
    end
    return rows
end

function _twopi_general_pairings(
    args_nc::Vector{Field{S}}, E::Int; anomalous::Bool=false
) where {S<:Statistics}
    length(args_nc) == 2E || return Tuple{TwoPIDiagram{S},Int}[]
    partners = _general_wick_partners(args_nc; physical=false, anomalous)

    canonical_weights = Dict{Vector{Contraction{S}},Int}()
    foreach_general_matching(partners, args_nc, E) do contractions, sign
        is_two_particle_irreducible(contractions) || return nothing
        canonical = canonicalize(contractions)
        endpoint_sign = _canonicalize_symmetric_endpoints!(canonical)
        canonical_key = sorted_wick_key(canonical)
        weight = Int(sign) * Int(endpoint_sign)
        canonical_weights[canonical_key] = get(canonical_weights, canonical_key, 0) + weight
        return nothing
    end

    result = Tuple{TwoPIDiagram{S},Int}[]
    sizehint!(result, length(canonical_weights))
    for (canonical, weight) in canonical_weights
        iszero(weight) && continue
        topology = topology_signature(canonical)
        diagram = TwoPIDiagram(canonical, topology)
        push!(result, (diagram, weight))
    end
    return result
end

function _twopi_formal_pairings(
    args_nc::Vector{Field{S}}, E::Int; anomalous::Bool=false
) where {S<:Statistics}
    if anomalous || any(is_self_conjugate, args_nc)
        return _twopi_general_pairings(args_nc, E; anomalous)
    end
    destroys = Field{S}[field for field in args_nc if is_unbarred(field)]
    creates = Field{S}[field for field in args_nc if is_barred(field)]
    length(destroys) == E && length(creates) == E || return Tuple{TwoPIDiagram{S},Int}[]
    reverse!(creates)

    candidates = _twopi_formal_candidates(destroys, creates, E)

    canonical_weights = Dict{Vector{Contraction{S}},Int}()
    _foreach_wick_matching_weights(candidates, destroys, E) do contractions, weight
        is_two_particle_irreducible(contractions) || return nothing
        canonical = canonicalize(contractions)
        canonical_key = sorted_wick_key(canonical)
        canonical_weights[canonical_key] = get(canonical_weights, canonical_key, 0) + weight
        return nothing
    end

    result = Tuple{TwoPIDiagram{S},Int}[]
    sizehint!(result, length(canonical_weights))
    for (canonical, weight) in canonical_weights
        iszero(weight) && continue
        topology = topology_signature(canonical)
        diagram = TwoPIDiagram(canonical, topology)
        push!(result, (diagram, weight))
    end
    return result
end

function _twopi_uniform_field_count(L::AbstractLocalInteraction)
    counts = unique(length(term.args_nc) for term in terms(L.lagrangian))
    length(counts) == 1 || throw(
        ArgumentError(
            "TwoPIEffectiveAction currently requires interaction monomials with a common field count",
        ),
    )
    return only(counts)
end

function _build_twopi_effective_action(
    L::AbstractLocalInteraction, ::Type{C}, ::Type{S}, O::Int, E::Int; anomalous::Bool=false
) where {C<:Number,S<:Statistics}
    O > 0 || throw(ArgumentError("2PI interaction order must be positive"))
    field_count = _twopi_uniform_field_count(L)
    field_count * O == 2E || throw(
        ArgumentError(
            "2PI vacuum edge count must satisfy 2*edges == order*fields_per_vertex"
        ),
    )

    D = diagram_coefficient_type(C)
    diagrams = Dict{TwoPIDiagram{S},D}()
    prefactor = wick_prefactor(D, O)
    nterms = length(L.lagrangian)

    for coefficients in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(coefficients)
        multiplicity = Combinatorics.multinomial(coefficients...)
        vertex_product =
            multiplicity * prod(L(i).lagrangian.arguments[j] for (i, j) in pairs(idxs))
        term = prefactor * vertex_product

        for (diagram, wick_weight) in _twopi_formal_pairings(term.args_nc, E; anomalous)
            value = _simplify(convert(D, im^E) * convert(D, term.arg_c) * wick_weight)
            combined = _simplify(get(diagrams, diagram, zero(D)) + value)
            if iszero(combined)
                delete!(diagrams, diagram)
            else
                diagrams[diagram] = combined
            end
        end
    end

    return TwoPIEffectiveAction{D,S}(diagrams, O, parameters(L)^O, field_families(L))
end

"""
    TwoPIEffectiveAction(L, order[, edges]; anomalous=false)

Generate the connected 2PI vacuum contribution ``Γ₂`` at fixed interaction order directly from
an ordinary, charged, or shifted interaction `L`. `edges` is the number of full propagator lines
in each vacuum diagram; when omitted it is inferred automatically from `order` and vertex valence.

The generator uses formal full-propagator Wick matching. In particular, it does not impose
`G_qq = 0`, causal vacuum-loop cancellation, equal-time retarded/advanced simplification, or any
other physical-propagator reduction before the effective action is differentiated.

For charged and shifted interactions, barred and unbarred fields are collected from each selected
product of vertices by their actual orientation. Vertex combinations that cannot form a complete
vacuum Wick matching therefore contribute no diagram rather than being reinterpreted by field order.

Set `anomalous=true` to include Nambu--Gor'kov anomalous pairings `⟨ψ ψ⟩` (`F`) and
`⟨bar(ψ) bar(ψ)⟩` (`F̄`) alongside normal `⟨ψ bar(ψ)⟩` (`G`) lines. Self-conjugate fields
(`is_self_conjugate(f) == true`) always contract with any other field of the same family.
"""
function TwoPIEffectiveAction(
    L::AbstractSingleInteraction{C,S},
    O::Int,
    E::Int=_infer_twopi_edges(L, O);
    anomalous::Bool=false,
) where {C<:Number,S<:Statistics}
    return _build_twopi_effective_action(L, C, S, O, E; anomalous)
end
function TwoPIEffectiveAction(
    L::AbstractSingleInteraction{C,S}, ::Val{O}, ::Val{E}; anomalous::Bool=false
) where {C<:Number,S<:Statistics,O,E}
    return _build_twopi_effective_action(L, C, S, Int(O), Int(E); anomalous)
end
function TwoPIEffectiveAction(
    L::AbstractSingleInteraction{C,S}, ::Val{O}; anomalous::Bool=false
) where {C<:Number,S<:Statistics,O}
    return TwoPIEffectiveAction(L, Int(O); anomalous)
end
