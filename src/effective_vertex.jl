##########################################
#    Higher-point 1PI effective vertices
##########################################

"""
$(DocStringExtensions.TYPEDEF)

Single canonical amputated one-particle-irreducible `N`-point vertex diagram with `E` internal
bulk propagators and bulk topology signature of length `E2`.

Each entry of `legs` stores the amputated interaction-vertex field (carrying its field family,
orientation, Keldysh index, and canonical attachment bulk vertex) in external leg order `1..N`.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct VertexDiagram{S<:Statistics}
    "Amputated external leg fields in canonical leg order 1..N, positioned at their bulk vertices."
    legs::Vector{Field{S}}
    "Canonical internal bulk propagator edges."
    contractions::Vector{Edge{S}}
    "Uncolored undirected bulk multigraph topology signature."
    topology::Vector{Int}
    "Cached hash of legs and contractions."
    cached_hash::UInt
end

function VertexDiagram(
    legs::Vector{Field{S}}, contractions::Vector{Edge{S}}, topology::Vector{Int}
) where {S<:Statistics}
    h = hash(VertexDiagram, hash(contractions, hash(legs)))
    return VertexDiagram{S}(legs, contractions, topology, h)
end

function Base.isequal(a::VertexDiagram{S}, b::VertexDiagram{S}) where {S}
    return a.cached_hash == b.cached_hash &&
           isequal(a.legs, b.legs) &&
           isequal(a.contractions, b.contractions)
end
function Base.:(==)(a::VertexDiagram{S}, b::VertexDiagram{S}) where {S}
    return isequal(a, b)
end
Base.hash(d::VertexDiagram, h::UInt) = hash(d.cached_hash, h)

"""Return the number of amputated external legs of a vertex diagram or effective vertex."""
external_legs(d::VertexDiagram) = length(d.legs)
vertex_legs(d::VertexDiagram) = d.legs
contractions(d::VertexDiagram) = d.contractions
topology(d::VertexDiagram) = d.topology

"""
$(DocStringExtensions.TYPEDEF)

Fixed-order one-particle-irreducible `N`-point effective vertex ``\\Gamma^{(N)}`` with exact
diagrammatic symmetry factors, Keldysh indices, and bosonic/fermionic/mixed exchange signs.

For an interaction at perturbation order `O` with `E` internal bulk propagators, each diagram
carries the standard effective-action weight ``(-i)(i^O / O!) i^E`` times the product of
interaction coefficients and signed Wick multiplicity. At tree level (`O = 1, E = 0`) this
reduces directly to the bare interaction vertex; at `N = 2` it satisfies
``\\Gamma^{(2)} = -\\Sigma`` relative to [`SelfEnergy`](@ref).

# Fields
$(DocStringExtensions.FIELDS)
"""
struct EffectiveVertex{C<:Number,S<:Statistics}
    "Canonical amputated 1PI diagrams mapped to their exact coefficients."
    diagrams::Dict{VertexDiagram{S},C}
    "Perturbation order."
    order::Int
    "Number of amputated external legs."
    n_legs::Int
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "Physical field families appearing in the interaction."
    families::Vector{FieldFamily{S}}
end

order(Γ::EffectiveVertex) = Γ.order
statistics(::EffectiveVertex{C,S}) where {C,S} = S
external_legs(Γ::EffectiveVertex) = Γ.n_legs
parameters(Γ::EffectiveVertex) = Γ.parameter
field_families(Γ::EffectiveVertex) = copy(Γ.families)

Base.length(Γ::EffectiveVertex) = length(Γ.diagrams)
Base.isempty(Γ::EffectiveVertex) = isempty(Γ.diagrams)
Base.iszero(Γ::EffectiveVertex) = isempty(Γ.diagrams)
Base.iterate(Γ::EffectiveVertex) = iterate(Γ.diagrams)
Base.iterate(Γ::EffectiveVertex, state) = iterate(Γ.diagrams, state)
Base.pairs(Γ::EffectiveVertex) = pairs(Γ.diagrams)

function Base.isequal(a::EffectiveVertex{C,S}, b::EffectiveVertex{C,S}) where {C,S}
    return a.order == b.order &&
           a.n_legs == b.n_legs &&
           isequal(a.diagrams, b.diagrams) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.families, b.families)
end
function Base.:(==)(a::EffectiveVertex{C,S}, b::EffectiveVertex{C,S}) where {C,S}
    return isequal(a, b)
end
function Base.hash(Γ::EffectiveVertex, h::UInt)
    return hash(
        EffectiveVertex,
        hash(
            Γ.n_legs,
            hash(Γ.order, hash(Γ.families, hash(Γ.parameter, hash(Γ.diagrams, h)))),
        ),
    )
end

"""Return a copy of the exact canonical diagram dictionary of an [`EffectiveVertex`](@ref)."""
vertex_terms(Γ::EffectiveVertex) = copy(Γ.diagrams)

"""
    vertex_component(Γ::EffectiveVertex, keldysh::NTuple{N,KeldyshIndex.T})

Return the sub-[`EffectiveVertex`](@ref) containing only diagrams whose `N` external legs
carry the Keldysh index tuple `keldysh` in leg order `1..N`.
"""
function vertex_component(
    Γ::EffectiveVertex{C,S}, keldysh::NTuple{N,KeldyshIndex.T}
) where {C<:Number,S<:Statistics,N}
    N == Γ.n_legs || throw(
        ArgumentError(
            "expected $(Γ.n_legs) Keldysh indices for EffectiveVertex, got $N"
        ),
    )
    filtered = Dict{VertexDiagram{S},C}()
    for (diagram, coeff) in Γ.diagrams
        matched = true
        @inbounds for k in 1:N
            if keldysh_index(diagram.legs[k]) !== keldysh[k]
                matched = false
                break
            end
        end
        if matched
            filtered[diagram] = coeff
        end
    end
    return EffectiveVertex{C,S}(filtered, Γ.order, Γ.n_legs, Γ.parameter, copy(Γ.families))
end

function topologies(Γ::EffectiveVertex{C,S}) where {C<:Number,S<:Statistics}
    terms_list = collect(keys(Γ.diagrams))
    result = Dict{Vector{Int},Vector{VertexDiagram{S}}}()
    isempty(terms_list) && return result
    diagram_topologies = Vector{Int}[d.topology for d in terms_list]
    unique_topos = unique(diagram_topologies)
    for topo in unique_topos
        matched = VertexDiagram{S}[]
        for (d, t) in zip(terms_list, diagram_topologies)
            if t == topo
                push!(matched, d)
            end
        end
        result[topo] = matched
    end
    return result
end

function Base.show(io::IO, Γ::EffectiveVertex{C,S}) where {C,S}
    return print(
        io,
        "EffectiveVertex{",
        S,
        ", order=",
        Γ.order,
        ", legs=",
        Γ.n_legs,
        "}(",
        length(Γ),
        " diagrams, parameter=",
        Γ.parameter,
        ")",
    )
end

function Base.show(io::IO, ::MIME"text/plain", Γ::EffectiveVertex{C,S}) where {C,S}
    println(
        io,
        "EffectiveVertex{",
        S,
        "} (order=",
        Γ.order,
        ", external_legs=",
        Γ.n_legs,
        ", parameter=",
        Γ.parameter,
        "):",
    )
    if isempty(Γ)
        print(io, "  0 diagrams")
        return nothing
    end
    n = length(Γ)
    print(io, "  ", n, n == 1 ? " diagram" : " diagrams")
    print(io, " across ", length(topologies(Γ)), " bulk topologies")
    return nothing
end

##########################################
#  Shared open-graph helpers (1PI & 2PI)
##########################################

"""
Compute the canonical undirected bulk multigraph topology signature of `contractions` on `O`
bulk vertices, returning a `Vector{Int}` of length `max_edges(O)`.
"""
function _safe_topology_signature(contractions, O::Int)::Vector{Int}
    E2 = max_edges(O)
    E2 == 0 && return Int[]
    edges = filter(
        is_not_equal_time_bulk_edge,
        Tuple{Int8,Int8}[integer_positions(item) for item in contractions],
    )
    isempty(edges) && return zeros(Int, E2)
    bulk = sort!(collect(vertices(edges)))
    if length(bulk) == O
        return topology_signature(contractions)
    end
    vertex(pos) = searchsortedfirst(bulk, pos)
    graph_edges = Pair{Int,Int}[]
    sizehint!(graph_edges, 2 * length(edges))
    for (a, b) in edges
        push!(graph_edges, vertex(a) => vertex(b), vertex(b) => vertex(a))
    end
    ord, _ = canonical_order(ones(Int, length(bulk)), graph_edges)
    rank = invperm(ord)
    mult = zeros(Int, E2)
    for (a, b) in edges
        idx = edge_to_index(rank[vertex(a)], rank[vertex(b)], O)
        mult[idx] += 1
    end
    return mult
end

@inline function _formal_contraction_color(c::Contraction)
    return (field_color(c.out), field_color(c.in))
end

"""
Canonicalize the bulk vertex labels `Bulk(1)..Bulk(O)` of an open graph with `N` distinguished
external leg attachments `ext_positions` and `E` internal contractions `contractions`.

Each external leg `k in 1:N` receives a unique fixed anchor color `k`, so distinct external legs
are never exchanged during bulk-vertex canonicalization.
"""
function _canonicalize_open_graph(
    ext_positions::Vector{Position}, contractions::Vector{Contraction{S}}, O::Int
) where {S<:Statistics}
    n_ext = length(ext_positions)
    n_edges = length(contractions)
    bulk_positions = Position[Bulk(i) for i in 1:O]

    # Collect sorted unique internal edge colors (family, indices, orientation, Keldysh, reg, deriv).
    ColorT = Tuple{
        Tuple{Symbol,NTuple{4,Int16},UInt64},Tuple{Symbol,NTuple{4,Int16},UInt64}
    }
    colors = ColorT[]
    sizehint!(colors, n_edges)
    for c in contractions
        col = _formal_contraction_color(c)
        col in colors || push!(colors, col)
    end
    sort!(colors)

    labels = Vector{Int}(undef, n_ext + O + n_edges)
    @inbounds for k in 1:n_ext
        labels[k] = k
    end
    bulk_color = n_ext + 1
    @inbounds for i in 1:O
        labels[n_ext + i] = bulk_color
    end
    @inbounds for (j, c) in enumerate(contractions)
        col_idx = searchsortedfirst(colors, _formal_contraction_color(c))
        labels[n_ext + O + j] = bulk_color + col_idx
    end

    graph_edges = Pair{Int,Int}[]
    sizehint!(graph_edges, n_ext + 4 * n_edges)
    for k in 1:n_ext
        b_idx = Int(index(ext_positions[k]))
        push!(graph_edges, k => (n_ext + b_idx))
    end
    for (j, c) in enumerate(contractions)
        out_idx = Int(index(position(c.out)))
        in_idx = Int(index(position(c.in)))
        edge_vertex = n_ext + O + j
        if is_bulk(c) && field_color(c.out) == field_color(c.in)
            push!(
                graph_edges,
                (n_ext + out_idx) => edge_vertex,
                edge_vertex => (n_ext + out_idx),
                (n_ext + in_idx) => edge_vertex,
                edge_vertex => (n_ext + in_idx),
            )
        else
            push!(graph_edges, (n_ext + out_idx) => edge_vertex)
            push!(graph_edges, edge_vertex => (n_ext + in_idx))
        end
    end

    perm, _ = canonical_order(labels, graph_edges)
    mapping = Dict{Position,Position}()
    sizehint!(mapping, O)
    rank = 0
    for v in perm
        if n_ext < v <= n_ext + O
            rank += 1
            mapping[bulk_positions[v - n_ext]] = Bulk(rank)
        end
    end

    canonical_ext = Position[mapping[p] for p in ext_positions]
    canonical_contractions = Contraction{S}[
        relabel_bulk_positions(c, mapping) for c in contractions
    ]
    return canonical_ext, canonical_contractions, mapping
end

"""
Check whether the bulk graph on vertices `1..O` with internal contractions `contractions` is
connected and one-particle irreducible (no bridge edge whose removal disconnects `1..O`).
"""
function _is_one_particle_irreducible_bulk(
    contractions::AbstractVector{<:Contraction}, O::Int
)::Bool
    O == 1 && return true
    all_verts = Set{Int}(1:O)
    ps = Tuple{Int,Int}[
        (Int(index(position(c.out))), Int(index(position(c.in)))) for c in contractions
    ]
    _is_connected_edges(all_verts, ps) || return false

    kept = Vector{Tuple{Int,Int}}()
    sizehint!(kept, max(0, length(ps) - 1))
    for skip in eachindex(ps)
        ps[skip][1] == ps[skip][2] && continue
        empty!(kept)
        for j in eachindex(ps)
            j == skip && continue
            push!(kept, ps[j])
        end
        _is_connected_edges(all_verts, kept) || return false
    end
    return true
end

##########################################
#  Higher-point 1PI vertex generation
##########################################

@inline function _vertex_field_matches(
    candidate::Field{S}, target::Field{S}
)::Bool where {S}
    return isequal(field_family(candidate), field_family(target)) &&
           orientation(candidate) === orientation(target) &&
           keldysh_index(candidate) === keldysh_index(target) &&
           derivative_multiindex(candidate) == derivative_multiindex(target)
end

@inline function _strip_field_position(f::Field{S})::Field{S} where {S}
    return set_reg_to_zero(f(Bulk(1)))
end

@inline function _external_extraction_sign(
    ::Type{Boson}, args_nc::Vector{Field{Boson}}, chosen::Vector{Int}
)::Int8
    return Int8(1)
end

function _external_extraction_sign(
    ::Type{S}, args_nc::Vector{Field{S}}, chosen::Vector{Int}
)::Int8 where {S<:Union{Fermion,Mixed}}
    n_total = length(args_nc)
    n_ext = length(chosen)
    in_chosen = fill(false, n_total)
    @inbounds for idx in chosen
        in_chosen[idx] = true
    end
    perm = Vector{Int}(undef, n_total)
    @inbounds for k in 1:n_ext
        perm[k] = chosen[k]
    end
    pos = n_ext
    @inbounds for i in 1:n_total
        if !in_chosen[i]
            pos += 1
            perm[pos] = i
        end
    end

    sign = Int8(1)
    @inbounds for a in 1:(n_total - 1)
        fa = args_nc[perm[a]]
        (S === Fermion || is_fermionic(fa)) || continue
        for b in (a + 1):n_total
            perm[a] > perm[b] || continue
            fb = args_nc[perm[b]]
            (S === Fermion || is_fermionic(fb)) && (sign = -sign)
        end
    end
    return sign
end

function _foreach_ordered_leg_selection!(
    f::F,
    args_nc::Vector{Field{S}},
    external_fields::AbstractVector{Field{S}},
    chosen::Vector{Int},
    used::Vector{Bool},
    slot::Int,
) where {F,S<:Statistics}
    if slot > length(external_fields)
        f(chosen)
        return nothing
    end
    target = external_fields[slot]
    for i in eachindex(args_nc)
        used[i] && continue
        _vertex_field_matches(args_nc[i], target) || continue
        used[i] = true
        chosen[slot] = i
        _foreach_ordered_leg_selection!(f, args_nc, external_fields, chosen, used, slot + 1)
        used[i] = false
    end
    return nothing
end

function _accumulate_vertex_diagram!(
    diagrams::Dict{VertexDiagram{S},D},
    leg_fields::Vector{Field{S}},
    leg_positions::Vector{Position},
    contractions_vec::Vector{Contraction{S}},
    weight::Int,
    imag_factor::D,
    arg_c::D,
    O::Int;
    simplify::Bool,
) where {D<:Number,S<:Statistics}
    iszero(weight) && return nothing
    _is_one_particle_irreducible_bulk(contractions_vec, O) || return nothing
    has_zero_loop(contractions_vec) && return nothing

    final_contractions, simp_sign = if simplify
        advanced_to_retarded(contractions_vec, 1)
    else
        contractions_vec, 1
    end
    iszero(simp_sign) && return nothing
    _, canon_contractions, mapping = _canonicalize_open_graph(
        leg_positions, final_contractions, O
    )
    endpoint_sign = _canonicalize_symmetric_endpoints!(canon_contractions)
    canon_legs = Field{S}[relabel_bulk_position(f, mapping) for f in leg_fields]
    sort!(canon_contractions; by=sort_by_position_and_type)

    edges = Edge{S}[Edge(c) for c in canon_contractions]
    topo = _safe_topology_signature(canon_contractions, O)
    vdiag = VertexDiagram(canon_legs, edges, topo)

    total_weight = weight * Int(simp_sign) * Int(endpoint_sign)
    contribution = _simplify(imag_factor * arg_c * total_weight)
    combined = _simplify(get(diagrams, vdiag, zero(D)) + contribution)
    if iszero(combined)
        delete!(diagrams, vdiag)
    else
        diagrams[vdiag] = combined
    end
    return nothing
end

function _vertex_onepi_pairings_for_term!(
    diagrams::Dict{VertexDiagram{S},D},
    term::QMul{D,S},
    external_fields::Vector{Field{S}},
    O::Int,
    N::Int,
    E::Int;
    regularise::Bool,
    _set_reg_to_zero::Bool,
    simplify::Bool,
) where {D<:Number,S<:Statistics}
    args_nc = term.args_nc
    n_total = length(args_nc)
    n_total == 2 * E + N || return nothing

    chosen = Vector{Int}(undef, N)
    used = fill(false, n_total)
    imag_factor = convert(D, im^E)

    _foreach_ordered_leg_selection!(
        args_nc, external_fields, chosen, used, 1
    ) do leg_indices
        ext_sign = _external_extraction_sign(S, args_nc, leg_indices)
        leg_fields = Field{S}[
            _set_reg_to_zero ? set_reg_to_zero(args_nc[idx]) : args_nc[idx] for
            idx in leg_indices
        ]
        leg_positions = Position[position(f) for f in leg_fields]

        if E == 0
            _is_one_particle_irreducible_bulk(Contraction{S}[], O) || return nothing
            _, _, mapping = _canonicalize_open_graph(leg_positions, Contraction{S}[], O)
            canon_legs = Field{S}[relabel_bulk_position(f, mapping) for f in leg_fields]
            topo = _safe_topology_signature(Contraction{S}[], O)
            vdiag = VertexDiagram(canon_legs, Edge{S}[], topo)
            contribution = _simplify(imag_factor * term.arg_c * Int(ext_sign))
            combined = _simplify(get(diagrams, vdiag, zero(D)) + contribution)
            if iszero(combined)
                delete!(diagrams, vdiag)
            else
                diagrams[vdiag] = combined
            end
            return nothing
        end

        in_chosen = fill(false, n_total)
        @inbounds for idx in leg_indices
            in_chosen[idx] = true
        end
        rem = Field{S}[]
        sizehint!(rem, 2 * E)
        @inbounds for i in 1:n_total
            in_chosen[i] || push!(rem, args_nc[i])
        end

        if any(is_self_conjugate, rem)
            partners = _general_wick_partners(
                rem;
                physical=true,
                anomalous=false,
                regularise,
                _set_reg_to_zero,
                skip_external_pair=false,
            )
            foreach_general_matching(partners, rem, E) do contractions_vec, match_sign
                _accumulate_vertex_diagram!(
                    diagrams,
                    leg_fields,
                    leg_positions,
                    contractions_vec,
                    Int(ext_sign) * Int(match_sign),
                    imag_factor,
                    term.arg_c,
                    O;
                    simplify,
                )
                return nothing
            end
            return nothing
        end

        # Verify remaining internal fields are orientation-balanced before canonicalizing.
        n_unbarred = count(is_unbarred, rem)
        n_unbarred == E || return nothing

        rem_sign = canonicalize_fields!(rem)
        destroys, creates = prepare_args(rem, E)
        candidates = wick_candidates(
            destroys, creates, E; regularise, _set_reg_to_zero, skip_external_pair=false
        )
        any(isempty, candidates) && return nothing

        matching_weights = Dict{Vector{UInt8},Int}()
        foreach_wick_matching(candidates, E) do contractions_vec, permutation
            key = wick_matching_key(contractions_vec, candidates, E)
            weight = Int(pairing_sign(S, destroys, permutation))
            matching_weights[key] = get(matching_weights, key, 0) + weight
            return nothing
        end

        for (key, weight) in matching_weights
            iszero(weight) && continue
            contractions_vec = contractions_from_matching_key(
                key, candidates, Contraction{S}
            )
            _accumulate_vertex_diagram!(
                diagrams,
                leg_fields,
                leg_positions,
                contractions_vec,
                Int(ext_sign) * Int(rem_sign) * weight,
                imag_factor,
                term.arg_c,
                O;
                simplify,
            )
        end
        return nothing
    end
    return nothing
end

function _admissible_external_tuples(
    L::AbstractSingleInteraction{C,S}, O::Int, N::Int, E::Int
) where {C<:Number,S<:Statistics}
    result = Set{Vector{Field{S}}}()
    nterms = length(L.lagrangian)
    for coefficients in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(coefficients)
        # Collect stripped fields in this vertex product.
        stripped = Field{S}[]
        for (i, j) in pairs(idxs)
            for f in L(i).lagrangian.arguments[j].args_nc
                push!(stripped, _strip_field_position(f))
            end
        end
        length(stripped) == 2 * E + N || continue
        sort!(stripped)
        n_total = length(stripped)
        n_sc_total = 0
        n_nonsc_unbarred_total = 0
        @inbounds for f in stripped
            if is_self_conjugate(f)
                n_sc_total += 1
            elseif is_unbarred(f)
                n_nonsc_unbarred_total += 1
            end
        end
        n_nonsc_barred_total = n_total - n_sc_total - n_nonsc_unbarred_total
        for combo in Combinatorics.combinations(1:n_total, N)
            ext_sc = 0
            ext_nonsc_unbarred = 0
            @inbounds for idx in combo
                f = stripped[idx]
                if is_self_conjugate(f)
                    ext_sc += 1
                elseif is_unbarred(f)
                    ext_nonsc_unbarred += 1
                end
            end
            ext_nonsc_barred = N - ext_sc - ext_nonsc_unbarred
            rem_sc = n_sc_total - ext_sc
            rem_nonsc_unbarred = n_nonsc_unbarred_total - ext_nonsc_unbarred
            rem_nonsc_barred = n_nonsc_barred_total - ext_nonsc_barred
            (iseven(rem_sc) && rem_nonsc_unbarred == rem_nonsc_barred) || continue
            push!(result, Field{S}[stripped[idx] for idx in combo])
        end
    end
    return sort!(collect(result))
end

function _promote_external_fields(
    ::Type{Boson}, fields::NTuple{N,Field{Boson}}
)::Vector{Field{Boson}} where {N}
    return Field{Boson}[f for f in fields]
end
function _promote_external_fields(
    ::Type{Fermion}, fields::NTuple{N,Field{Fermion}}
)::Vector{Field{Fermion}} where {N}
    return Field{Fermion}[f for f in fields]
end
function _promote_external_fields(
    ::Type{Mixed}, fields::NTuple{N,Field}
)::Vector{Field{Mixed}} where {N}
    return Field{Mixed}[promote_field(Mixed, f) for f in fields]
end

function _infer_vertex_edges(L::AbstractSingleInteraction, O::Int, N::Int)::Int
    O > 0 || throw(ArgumentError("effective vertex interaction order must be positive"))
    valences = unique(length(term) for term in L.lagrangian.arguments)
    length(valences) == 1 || throw(
        ArgumentError(
            "mixed-arity interaction requires explicit internal edge count; found vertex arities $valences",
        ),
    )
    rem = only(valences) * O - N
    (rem >= 0 && iseven(rem)) || throw(
        ArgumentError(
            "order $O with vertex arity $(only(valences)) cannot form a $N-point vertex",
        ),
    )
    return rem ÷ 2
end

"""
    effective_vertex(L, external_fields::NTuple{N,Field}, order[, edges];
        simplify=true, preserve_regularisation=true)

Compute the fixed-order one-particle-irreducible `N`-point effective vertex ``\\Gamma^{(N)}``
for the explicit ordered external leg tuple `external_fields` at interaction order `order` with
`edges` internal bulk propagators (inferred automatically when omitted).
"""
function effective_vertex(
    L::AbstractSingleInteraction{C,S},
    external_fields::NTuple{N,Field},
    O::Int,
    E::Int=_infer_vertex_edges(L, O, N);
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {C<:Number,S<:Statistics,N}
    O > 0 || throw(ArgumentError("effective vertex interaction order must be positive"))
    N >= 2 || throw(ArgumentError("effective vertex requires at least 2 external legs"))
    E >= 0 || throw(ArgumentError("internal edge count must be non-negative"))

    promoted_fields = _promote_external_fields(S, external_fields)
    D = diagram_coefficient_type(C)
    diagrams = Dict{VertexDiagram{S},D}()
    prefactor = wick_prefactor(D, O)
    nterms = length(L.lagrangian)
    regularise = should_regularise(L.lagrangian)
    _set_reg_to_zero = !preserve_regularisation

    for coefficients in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(coefficients)
        multiplicity = Combinatorics.multinomial(coefficients...)
        vertex_product =
            multiplicity * prod(L(i).lagrangian.arguments[j] for (i, j) in pairs(idxs))
        term = convert(QMul{D,S}, prefactor * vertex_product)
        _vertex_onepi_pairings_for_term!(
            diagrams, term, promoted_fields, O, N, E; regularise, _set_reg_to_zero, simplify
        )
    end

    return EffectiveVertex{D,S}(diagrams, O, N, parameters(L)^O, field_families(L))
end
function effective_vertex(
    L::AbstractSingleInteraction{C,S},
    external_fields::NTuple{N,Field},
    ::Val{O},
    ::Val{E};
    kwargs...,
) where {C<:Number,S<:Statistics,N,O,E}
    return effective_vertex(L, external_fields, Int(O), Int(E); kwargs...)
end

"""
    effective_vertex(L, order, n_legs[, edges];
        simplify=true, preserve_regularisation=true)

Compute all non-vanishing Keldysh and field-species components of the fixed-order
one-particle-irreducible `n_legs`-point effective vertex ``\\Gamma^{(n_{\\mathrm{legs}})}`` at
interaction order `order` with `edges` internal bulk propagators (inferred automatically
when omitted).
"""
function effective_vertex(
    L::AbstractSingleInteraction{C,S},
    O::Int,
    N::Int,
    E::Int=_infer_vertex_edges(L, O, N);
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {C<:Number,S<:Statistics}
    O > 0 || throw(ArgumentError("effective vertex interaction order must be positive"))
    N >= 2 || throw(ArgumentError("effective vertex requires at least 2 external legs"))
    E >= 0 || throw(ArgumentError("internal edge count must be non-negative"))

    D = diagram_coefficient_type(C)
    diagrams = Dict{VertexDiagram{S},D}()
    prefactor = wick_prefactor(D, O)
    nterms = length(L.lagrangian)
    regularise = should_regularise(L.lagrangian)
    _set_reg_to_zero = !preserve_regularisation

    ext_tuples = _admissible_external_tuples(L, O, N, E)
    for coefficients in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(coefficients)
        multiplicity = Combinatorics.multinomial(coefficients...)
        vertex_product =
            multiplicity * prod(L(i).lagrangian.arguments[j] for (i, j) in pairs(idxs))
        term = convert(QMul{D,S}, prefactor * vertex_product)
        for ext_tuple in ext_tuples
            _vertex_onepi_pairings_for_term!(
                diagrams, term, ext_tuple, O, N, E; regularise, _set_reg_to_zero, simplify
            )
        end
    end

    return EffectiveVertex{D,S}(diagrams, O, N, parameters(L)^O, field_families(L))
end
function effective_vertex(
    L::AbstractSingleInteraction{C,S}, ::Val{O}, ::Val{N}, ::Val{E}; kwargs...
) where {C<:Number,S<:Statistics,O,N,E}
    return effective_vertex(L, Int(O), Int(N), Int(E); kwargs...)
end

"""
    effective_vertex(G::DressedPropagator)

Extract the two-point 1PI effective vertex ``\\Gamma^{(2)} = -\\Sigma`` by amputating the two
external propagator legs of `G` and filtering to 1PI diagrams.
"""
function effective_vertex(G::CoordinateDressedPropagator{C,S}) where {C<:Number,S<:Statistics}
    O = G.order
    diagrams = Dict{VertexDiagram{S},C}()

    for (diagram, prefactor) in G.keldysh
        _contractions = contractions(diagram)
        is_irreducible(_contractions) || continue

        out_edge_idx = 0
        in_edge_idx = 0
        for idx in eachindex(_contractions)
            cat = position_category(_contractions[idx])
            if cat === :out
                out_edge_idx = idx
            elseif cat === :in
                in_edge_idx = idx
            end
        end
        (out_edge_idx > 0 && in_edge_idx > 0) || continue

        out_edge = _contractions[out_edge_idx]
        in_edge = _contractions[in_edge_idx]
        if is_keldysh(out_edge) && is_keldysh(in_edge)
            continue
        end

        # The amputated vertex fields are the bulk endpoints of the external edges:
        # `in_edge.out` is the unbarred field at the In-attached bulk vertex,
        # `out_edge.in` is the barred field at the Out-attached bulk vertex.
        leg_fields = Field{S}[in_edge.out, out_edge.in]
        leg_positions = Position[position(f) for f in leg_fields]
        bulk_contractions = Contraction{S}[
            Contraction(fields(e)) for e in _contractions if is_bulk(e)
        ]

        _, canon_contractions, mapping = _canonicalize_open_graph(
            leg_positions, bulk_contractions, O
        )
        endpoint_sign = _canonicalize_symmetric_endpoints!(canon_contractions)
        canon_legs = Field{S}[relabel_bulk_position(f, mapping) for f in leg_fields]
        sort!(canon_contractions; by=sort_by_position_and_type)

        edges = Edge{S}[Edge(c) for c in canon_contractions]
        topo = _safe_topology_signature(canon_contractions, O)
        vdiag = VertexDiagram(canon_legs, edges, topo)

        # Γ^(2) = -Σ for bosons; for fermions, leg_fields = [ψ, bar(ψ)] carries an extra
        # Grassmann sign relative to bar(ψ) ψ so effective_vertex(G) matches effective_vertex(L, ...).
        signed_prefactor =
            (is_fermionic(in_edge.out) ? prefactor : -prefactor) * Int(endpoint_sign)
        contribution = _simplify(signed_prefactor)
        combined = _simplify(get(diagrams, vdiag, zero(C)) + contribution)
        if iszero(combined)
            delete!(diagrams, vdiag)
        else
            diagrams[vdiag] = combined
        end
    end

    return EffectiveVertex{C,S}(diagrams, O, 2, G.parameter, FieldFamily{S}[G.target])
end

function EffectiveVertex(
    L::AbstractSingleInteraction,
    external_fields::NTuple{N,Field},
    order_val::Int,
    edges_val::Int;
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {N}
    return effective_vertex(
        L, external_fields, order_val, edges_val; simplify, preserve_regularisation
    )
end
function EffectiveVertex(
    L::AbstractSingleInteraction,
    external_fields::NTuple{N,Field},
    ::Val{O},
    ::Val{E};
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {N,O,E}
    return effective_vertex(
        L, external_fields, Int(O), Int(E); simplify, preserve_regularisation
    )
end
function EffectiveVertex(
    L::AbstractSingleInteraction,
    external_fields::NTuple{N,Field},
    order_val::Int;
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {N}
    return effective_vertex(
        L, external_fields, order_val; simplify, preserve_regularisation
    )
end

function EffectiveVertex(
    L::AbstractSingleInteraction,
    order_val::Int,
    n_legs::Int,
    edges_val::Int;
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)
    return effective_vertex(
        L, order_val, n_legs, edges_val; simplify, preserve_regularisation
    )
end
function EffectiveVertex(
    L::AbstractSingleInteraction,
    ::Val{O},
    ::Val{N},
    ::Val{E};
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
) where {O,N,E}
    return effective_vertex(
        L, Int(O), Int(N), Int(E); simplify, preserve_regularisation
    )
end
function EffectiveVertex(
    L::AbstractSingleInteraction,
    order_val::Int,
    n_legs::Int;
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)
    return effective_vertex(L, order_val, n_legs; simplify, preserve_regularisation)
end

EffectiveVertex(G::CoordinateDressedPropagator) = effective_vertex(G)
