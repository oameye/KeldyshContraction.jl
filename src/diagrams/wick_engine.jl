# General N-point Wick contraction engine (`correlator`, `bubble`), graph canonicalization,
# two-site bilocal kernel vertices, quenched disorder, custom contours (e.g. OTOCContour),
# multi-coupling preservation, and role-aware covariant/contravariant `change_basis`.

#########################
#  Graph Connectivity, 1PI, 2PI & Causal Cycle Filters
#########################

function _is_graph_connected(n_sites::Int, edges::Vector{PropagatorEdge})::Bool
    n_sites <= 1 && return true
    parent = collect(1:n_sites)
    function _find(x::Int)
        while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end
    for e in edges
        ra = _find(Int(e.src_site))
        rb = _find(Int(e.dst_site))
        ra != rb && (parent[ra] = rb)
    end
    r0 = _find(1)
    for s in 2:n_sites
        _find(s) == r0 || return false
    end
    return true
end

function _is_graph_onepi(
    n_sites::Int, _legs::Vector{ExternalLeg}, edges::Vector{PropagatorEdge}
)::Bool
    _is_graph_connected(n_sites, edges) || return false
    n_sites <= 1 && return true
    # 1PI (2-edge-connected on propagator edges): removing any single non-kernel
    # propagator edge must leave ALL sites connected (this also rejects 1PR tadpole trees).
    n_edges = length(edges)
    for cut in 1:n_edges
        edges[cut].spec.role === LineRole.Kernel && continue
        parent = collect(1:n_sites)
        function _find(x::Int)
            while parent[x] != x
                parent[x] = parent[parent[x]]
                x = parent[x]
            end
            return x
        end
        for k in 1:n_edges
            k == cut && continue
            ra = _find(Int(edges[k].src_site))
            rb = _find(Int(edges[k].dst_site))
            ra != rb && (parent[ra] = rb)
        end
        r0 = _find(1)
        all(s -> _find(s) == r0, 2:n_sites) || return false
    end
    return true
end

function _is_graph_twopi(
    n_sites::Int, legs::Vector{ExternalLeg}, edges::Vector{PropagatorEdge}
)::Bool
    _is_graph_onepi(n_sites, legs, edges) || return false
    n_sites <= 1 && return true
    n_edges = length(edges)
    # Vacuum (N=0) 2PI: removing any 2 distinct non-kernel propagator edges must leave graph connected
    if isempty(legs)
        for i in 1:n_edges
            edges[i].spec.role === LineRole.Kernel && continue
            for j in (i + 1):n_edges
                edges[j].spec.role === LineRole.Kernel && continue
                parent = collect(1:n_sites)
                function _find(x::Int)
                    while parent[x] != x
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    end
                    return x
                end
                for k in 1:n_edges
                    (k == i || k == j) && continue
                    ra = _find(Int(edges[k].src_site))
                    rb = _find(Int(edges[k].dst_site))
                    ra != rb && (parent[ra] = rb)
                end
                r0 = _find(1)
                all(s -> _find(s) == r0, 2:n_sites) || return false
            end
        end
        return true
    end
    # N > 0: skeleton check (no disconnected 0-leg component upon 2-edge cut)
    return is_skeleton(FeynmanGraph(n_sites, n_sites, legs, edges))
end

# Bitmask causal-cycle check on directed causal edges (Forward: src -> dst, Backward: dst -> src),
# merging sites linked by instantaneous static kernels (t_x == t_y) into equal-time classes!
function _has_causal_cycle(n_sites::Int, edges::Vector{PropagatorEdge})::Bool
    n_sites == 0 && return false
    n_sites <= 128 || return false
    # Union-find equal-time sites connected by instantaneous static kernels
    tparent = collect(1:n_sites)
    function _tfind(x::Int)
        while tparent[x] != x
            tparent[x] = tparent[tparent[x]]
            x = tparent[x]
        end
        return x
    end
    for e in edges
        if e.spec.role === LineRole.Kernel && e.spec.is_static
            ra = _tfind(Int(e.src_site))
            rb = _tfind(Int(e.dst_site))
            ra != rb && (tparent[ra] = rb)
        end
    end
    # Build directed adjacency bitmasks on equal-time equivalence classes
    adj = zeros(UInt128, n_sites)
    for e in edges
        c = e.spec.causal
        c === CausalDirection.NonCausal && continue
        u = _tfind(Int(e.src_site))
        v = _tfind(Int(e.dst_site))
        if c === CausalDirection.Forward
            if u == v
                # Equal-time G^R(t + ε_src, t + ε_dst) vanishes iff ε_src <= ε_dst;
                # strictly positive Lindblad/Trotter shift (ε_src > ε_dst) is non-zero!
                subtraction((e.src_field.reg, e.dst_field.reg)) <= 0 && return true
                continue
            end
            adj[u] |= (UInt128(1) << (v - 1))
        else # Backward: v -> u
            if u == v
                # Equal-time G^A(t + ε_src, t + ε_dst) vanishes iff ε_src >= ε_dst;
                # strictly negative Lindblad/Trotter shift (ε_src < ε_dst) is non-zero!
                subtraction((e.src_field.reg, e.dst_field.reg)) >= 0 && return true
                continue
            end
            adj[v] |= (UInt128(1) << (u - 1))
        end
    end
    # Transitive closure (Floyd-Warshall on bitmasks)
    reach = copy(adj)
    for k in 1:n_sites
        bit_k = UInt128(1) << (k - 1)
        rk = reach[k]
        iszero(rk) && continue
        for i in 1:n_sites
            if !iszero(reach[i] & bit_k)
                reach[i] |= rk
            end
        end
    end
    for i in 1:n_sites
        !iszero(reach[i] & (UInt128(1) << (i - 1))) && return true
    end
    return false
end

#########################
#  Exact Graph Canonicalization (Site Relabeling)
#########################

function _canonicalize_edge_direction(e::PropagatorEdge)::PropagatorEdge
    if e.spec.is_symmetric
        if !isequal(e.src_field, e.dst_field)
            if isless(e.dst_field, e.src_field)
                return PropagatorEdge(
                    e.dst_site,
                    e.src_site,
                    e.dst_field,
                    e.src_field,
                    e.spec,
                    e.edge_id,
                    e.index_spaces,
                )
            end
        elseif e.dst_site < e.src_site
            return PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                e.spec,
                e.edge_id,
                e.index_spaces,
            )
        end
    elseif e.src_field.family.self_conjugate &&
        e.dst_field.family.self_conjugate &&
        e.src_field.family.stats === FieldStatistics.Bosonic &&
        e.spec.component === :A &&
        e.spec.causal === CausalDirection.Backward
        # Exact self-conjugate bosonic symmetry: G^A(u, v) === G^R(v, u)
        # (preserves identical causal arrow v -> u and merges duplicate representations).
        rspec = PropagatorLineSpec(
            e.spec.name,
            e.spec.role,
            :R,
            CausalDirection.Forward,
            e.spec.is_symmetric,
            e.spec.is_index_diagonal,
            e.spec.is_static,
        )
        return PropagatorEdge(
            e.dst_site,
            e.src_site,
            e.dst_field,
            e.src_field,
            rspec,
            e.edge_id,
            e.index_spaces,
        )
    end
    return e
end

function _apply_site_perm(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    perm::Vector{Int},
)::Tuple{Vector{ExternalLeg},Vector{PropagatorEdge},Vector{Int}}
    new_legs = ExternalLeg[
        ExternalLeg(l.leg_id, UInt16(perm[Int(l.site)]), l.field, l.indices) for l in legs
    ]
    sort!(new_legs)
    new_edges = Vector{PropagatorEdge}(undef, length(edges))
    for i in eachindex(edges)
        e = edges[i]
        ne = PropagatorEdge(
            UInt16(perm[Int(e.src_site)]),
            UInt16(perm[Int(e.dst_site)]),
            e.src_field,
            e.dst_field,
            e.spec,
            UInt16(0),
            e.index_spaces,
        )
        new_edges[i] = _canonicalize_edge_direction(ne)
    end
    sort!(new_edges)
    # Assign canonical edge_ids 1..E
    for i in eachindex(new_edges)
        e = new_edges[i]
        new_edges[i] = PropagatorEdge(
            e.src_site,
            e.dst_site,
            e.src_field,
            e.dst_field,
            e.spec,
            UInt16(i),
            e.index_spaces,
        )
    end
    topo = Int[]
    sizehint!(topo, 2 * length(new_edges))
    for e in new_edges
        push!(topo, Int(e.src_site), Int(e.dst_site))
    end
    return (new_legs, new_edges, topo)
end

function _site_leg_signature(legs::Vector{ExternalLeg}, s::Int)
    sig = Tuple{UInt16,FieldSpec,Vector{SymIndex}}[]
    for l in legs
        Int(l.site) == s && push!(sig, (l.leg_id, l.field, l.indices))
    end
    sort!(sig)
    return sig
end

@inline function _is_edge_graph_undirected(e::PropagatorEdge)::Bool
    return e.spec.is_symmetric && isequal(e.src_field, e.dst_field)
end

function _edge_subdivision_color_key(e::PropagatorEdge)
    if _is_edge_graph_undirected(e) && isless(e.dst_field, e.src_field)
        return (e.dst_field, e.src_field, e.spec)
    end
    return (e.src_field, e.dst_field, e.spec)
end

struct _CanonicalOrderScratch
    workspace::CanonicalizationWorkspace
    builder::GraphBuilder{ColoredDiGraph}
end

function _canonical_order_scratch()::_CanonicalOrderScratch
    storage = task_local_storage()
    scratch = get(storage, :keldysh_canonical_order, nothing)
    scratch isa _CanonicalOrderScratch && return scratch
    fresh = _CanonicalOrderScratch(
        CanonicalizationWorkspace(), GraphBuilder{ColoredDiGraph}()
    )
    storage[:keldysh_canonical_order] = fresh
    return fresh
end

function canonical_order(colors::Vector{Int}, edges::Vector{Pair{Int,Int}})
    scratch = _canonical_order_scratch()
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

function _canonicalize_graph_with_perm(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
)::Tuple{FeynmanGraph,Vector{Int}}
    if n_sites <= 1
        site_perm = collect(1:n_sites)
        nl, ne, topo = _apply_site_perm(n_vertices, n_sites, legs, edges, site_perm)
        return (FeynmanGraph(n_vertices, n_sites, nl, ne, skeleton, topo), site_perm)
    end
    # Exact McKay-style canonical labeling via GraphCombinations.canonicalize! on the
    # vertex-colored directed subdivision graph (exact and fast for arbitrary n_sites!).
    site_sigs = [_site_leg_signature(legs, s) for s in 1:n_sites]
    uniq_site_sigs = unique(site_sigs)
    sort!(uniq_site_sigs)
    n_site_colors = length(uniq_site_sigs)

    # Pre-canonicalize self-conjugate G^A(u,v) -> G^R(v,u) before subdivision coloring
    canon_in_edges = PropagatorEdge[_canonicalize_edge_direction(e) for e in edges]
    edge_keys = [_edge_subdivision_color_key(e) for e in canon_in_edges]
    uniq_edge_keys = unique(edge_keys)
    sort!(uniq_edge_keys)

    n_edges = length(canon_in_edges)
    vcolors = Vector{Int}(undef, n_sites + n_edges)
    @inbounds for s in 1:n_sites
        vcolors[s] = searchsortedfirst(uniq_site_sigs, site_sigs[s])
    end
    @inbounds for i in 1:n_edges
        vcolors[n_sites + i] =
            n_site_colors + searchsortedfirst(uniq_edge_keys, edge_keys[i])
    end

    g_edges = Pair{Int,Int}[]
    sizehint!(g_edges, 2 * n_edges)
    @inbounds for i in 1:n_edges
        e = canon_in_edges[i]
        u = Int(e.src_site)
        v = Int(e.dst_site)
        ev = n_sites + i
        if _is_edge_graph_undirected(e)
            push!(g_edges, u => ev, ev => u, v => ev, ev => v)
        else
            push!(g_edges, u => ev, ev => v)
        end
    end

    perm, _ = canonical_order(vcolors, g_edges)
    site_perm = zeros(Int, n_sites)
    rank = 0
    @inbounds for orig in perm
        orig <= n_sites || continue
        rank += 1
        site_perm[orig] = rank
    end
    best_legs, best_edges, best_topo = _apply_site_perm(
        n_vertices, n_sites, legs, canon_in_edges, site_perm
    )
    return (
        FeynmanGraph(n_vertices, n_sites, best_legs, best_edges, skeleton, best_topo),
        site_perm,
    )
end

function canonicalize_graph(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
)::FeynmanGraph
    return first(_canonicalize_graph_with_perm(n_vertices, n_sites, legs, edges, skeleton))
end

#########################
#  Vertex Template Extraction (Multi-Coupling & Two-Site Bilocal Kernels)
#########################

struct _SiteFieldSlot
    field::FieldSpec
    indices::Vector{SymIndex}
    local_site::UInt8  # 1 for local vertex; 1 or 2 for bilocal two-site kernel vertex
end

const _DUMMY_KERNEL_LINE_SPEC = PropagatorLineSpec(
    :_, LineRole.Kernel, :instant, CausalDirection.NonCausal, true, true, true
)

struct _VertexTemplate
    coeff::Coeff
    cfields::Vector{CFieldAtom}
    mom_monomial::MomentumMonomial
    tensors::Vector{TensorAtom}
    slots::Vector{_SiteFieldSlot}
    n_sites::UInt8
    has_kernel_edge::Bool
    kernel_edge::PropagatorLineSpec
    extra_kernels::Vector{KernelAtom}
end

function _scope_symindex(idx::SymIndex, copy_id::Int)::SymIndex
    idx.copy_id == EXTERNAL_COPY_ID && return idx
    return SymIndex(idx.name, idx.space, idx.variance, UInt16(copy_id))
end

function _scope_tensor_for_copy(ta::TensorAtom, copy_id::Int)::TensorAtom
    new_idxs = SymIndex[_scope_symindex(i, copy_id) for i in ta.indices]
    return TensorAtom(
        ta.species,
        ta.name,
        new_idxs;
        edge_id=ta.edge_id,
        mom1=ta.mom1,
        mom2=ta.mom2,
        symmetry=ta.symmetry,
    )
end

@inline function _signed_cfield_charge(cf::CFieldAtom)::Int
    cf.family.real && return 0
    return if cf.orientation === Orientation.Unbarred
        Int(cf.family.charge)
    else
        -Int(cf.family.charge)
    end
end

function _extract_vertex_templates(
    S::QExpr; check_charge::Bool=true
)::Tuple{Vector{_VertexTemplate},Vector{FieldFamily{Mixed}}}
    isempty(S.terms) && return (_VertexTemplate[], FieldFamily{Mixed}[])
    templates = _VertexTemplate[]
    fams = FieldFamily{Mixed}[]
    for (mono, w) in S.terms
        isempty(mono.fields) && continue
        for (fk, c) in w.terms
            iszero(c) && continue
            if check_charge
                net_q = 0
                for cf in fk.cfields
                    net_q += _signed_cfield_charge(cf)
                end
                for fa in mono.fields
                    net_q += signed_charge(fa)
                end
                net_q == 0 || throw(
                    ArgumentError(
                        "interaction term violates U(1) charge conservation (net charge $net_q); pass check_charge=false or anomalous PropagatorRule",
                    ),
                )
            end
            # Detect two-site bilocal kernel V(x - y)
            bilocal_k = nothing
            site1_coord = :_
            site2_coord = :_
            extra_ks = KernelAtom[]
            for ka in fk.kernels
                if bilocal_k === nothing &&
                    length(ka.args) == 1 &&
                    length(ka.args[1].terms) == 2 &&
                    abs(ka.args[1].terms[1].second) == Int8(1) &&
                    abs(ka.args[1].terms[2].second) == Int8(1) &&
                    ka.args[1].terms[1].second == -ka.args[1].terms[2].second
                    t1, t2 = ka.args[1].terms[1], ka.args[1].terms[2]
                    site1_coord = t1.second > 0 ? t1.first : t2.first
                    site2_coord = t1.second > 0 ? t2.first : t1.first
                    causal = if ka.component === :R
                        CausalDirection.Forward
                    elseif ka.component === :A
                        CausalDirection.Backward
                    else
                        CausalDirection.NonCausal
                    end
                    bilocal_k = PropagatorLineSpec(
                        ka.name,
                        LineRole.Kernel,
                        ka.component,
                        causal,
                        ka.symmetric && ka.component === :K || !ka.retarded,
                        true,
                        !ka.retarded,
                    )
                else
                    push!(extra_ks, ka)
                end
            end

            slots = _SiteFieldSlot[]
            sizehint!(slots, length(mono.fields))
            for fa in mono.fields
                fs = field_spec(fa)
                fs.family in fams || push!(fams, fs.family)
                ls = UInt8(1)
                if bilocal_k !== nothing && is_single_coord(fa.coord)
                    cs = coord_symbol(fa.coord)
                    ls = cs === site2_coord ? UInt8(2) : UInt8(1)
                end
                push!(slots, _SiteFieldSlot(fs, copy(fa.indices), ls))
            end
            ns = bilocal_k === nothing ? UInt8(1) : UInt8(2)
            push!(
                templates,
                _VertexTemplate(
                    c,
                    copy(fk.cfields),
                    fk.mom_monomial,
                    copy(fk.tensors),
                    slots,
                    ns,
                    bilocal_k !== nothing,
                    bilocal_k === nothing ? _DUMMY_KERNEL_LINE_SPEC : bilocal_k,
                    extra_ks,
                ),
            )
        end
    end
    return (templates, fams)
end

#########################
#  External Operator Parsing (Elementary & Composite QExpr)
#########################

struct _ExternalOpSite
    leg_id::UInt16
    is_composite::Bool
    slots::Vector{_SiteFieldSlot}
    tensors::Vector{TensorAtom}
    coeff::Coeff
    cfields::Vector{CFieldAtom}
    mom_monomial::MomentumMonomial
end

function _parse_external_op(op, leg_id::Int, copy_id::Int)::Vector{_ExternalOpSite}
    if op isa FieldAtom
        fs = field_spec(op)
        slot = _SiteFieldSlot(fs, copy(op.indices), UInt8(1))
        return _ExternalOpSite[_ExternalOpSite(
            UInt16(leg_id),
            false,
            _SiteFieldSlot[slot],
            TensorAtom[],
            one(Coeff),
            CFieldAtom[],
            MomentumMonomial(),
        ),]
    elseif op isa Field
        return _parse_external_op(field_atom(op), leg_id, copy_id)
    elseif op isa QExpr
        out = _ExternalOpSite[]
        # Find dummy vs free indices inside this composite operator (dummy = repeated label)
        for (mono, w) in op.terms
            for (fk, c) in w.terms
                iszero(c) && continue
                # Count index label occurrences within this operator term
                counts = Dict{Tuple{Symbol,IndexSpace},Int}()
                for fa in mono.fields
                    for idx in fa.indices
                        k = (idx.name, idx.space)
                        counts[k] = get(counts, k, 0) + 1
                    end
                end
                for t in fk.tensors
                    for idx in t.indices
                        k = (idx.name, idx.space)
                        counts[k] = get(counts, k, 0) + 1
                    end
                end
                # Freshen dummy (count >= 2) indices with copy_id; preserve free (count == 1) indices as EXTERNAL_COPY_ID
                function _freshen_op_idx(idx::SymIndex)::SymIndex
                    k = (idx.name, idx.space)
                    if get(counts, k, 0) >= 2
                        return SymIndex(idx.name, idx.space, idx.variance, UInt16(copy_id))
                    else
                        return SymIndex(idx.name, idx.space, idx.variance, EXTERNAL_COPY_ID)
                    end
                end
                slots = _SiteFieldSlot[
                    _SiteFieldSlot(
                        field_spec(fa),
                        SymIndex[_freshen_op_idx(i) for i in fa.indices],
                        UInt8(1),
                    ) for fa in mono.fields
                ]
                ts = TensorAtom[
                    TensorAtom(
                        t.species,
                        t.name,
                        SymIndex[_freshen_op_idx(i) for i in t.indices];
                        edge_id=t.edge_id,
                        mom1=t.mom1,
                        mom2=t.mom2,
                        symmetry=t.symmetry,
                    ) for t in fk.tensors
                ]
                push!(
                    out,
                    _ExternalOpSite(
                        UInt16(leg_id),
                        length(slots) > 1 || !isempty(ts),
                        slots,
                        ts,
                        c,
                        copy(fk.cfields),
                        fk.mom_monomial,
                    ),
                )
            end
        end
        return out
    elseif op isa Union{QField,FieldFamily}
        return _parse_external_op(qexpr(op), leg_id, copy_id)
    else
        throw(
            ArgumentError("unsupported external operator type in correlator: $(typeof(op))")
        )
    end
end

#########################
#  Exact Grassmann-Signed Wick Matching Engine
#########################

struct _WickLeg
    site::UInt16
    field::FieldSpec
    indices::Vector{SymIndex}
    is_external::Bool
    ext_leg_id::UInt16  # 0 for bulk vertex slots
end

function _matching_grassmann_sign(
    legs::Vector{_WickLeg}, pairs::Vector{Tuple{Int,Int}}
)::Int
    # Compute permutation parity moving contracted fermionic legs adjacent in pair order.
    # For bosonic legs, sign is always +1.
    ferm_pos = Int[]
    for (a, b) in pairs
        if legs[a].field.family.stats === FieldStatistics.Fermionic
            push!(ferm_pos, a, b)
        end
    end
    length(ferm_pos) <= 2 && return 1
    inversions = 0
    n = length(ferm_pos)
    @inbounds for i in 1:n
        fi = ferm_pos[i]
        for j in (i + 1):n
            if fi > ferm_pos[j]
                inversions += 1
            end
        end
    end
    return isodd(inversions) ? -1 : 1
end

function _equal_time_classes(n_sites::Int, fixed_edges::Vector{PropagatorEdge})::Vector{Int}
    tparent = collect(1:n_sites)
    function _tfind(x::Int)
        while tparent[x] != x
            tparent[x] = tparent[tparent[x]]
            x = tparent[x]
        end
        return x
    end
    for e in fixed_edges
        if e.spec.role === LineRole.Kernel && e.spec.is_static
            ra = _tfind(Int(e.src_site))
            rb = _tfind(Int(e.dst_site))
            ra != rb && (tparent[ra] = rb)
        end
    end
    return Int[_tfind(s) for s in 1:n_sites]
end

function _build_bosonic_slot_groups(legs::Vector{_WickLeg})::Vector{Int}
    n = length(legs)
    groups = Vector{Int}(undef, n)
    key_map = Dict{Tuple{UInt16,FieldSpec,Vector{SymIndex},Bool,UInt16},Int}()
    next_id = 0
    for i in 1:n
        l = legs[i]
        if l.field.family.stats === FieldStatistics.Fermionic
            # Never collapse fermionic slots (exact Grassmann position required)
            next_id += 1
            groups[i] = next_id
        else
            k = (l.site, l.field, l.indices, l.is_external, l.ext_leg_id)
            gid = get(key_map, k, 0)
            if gid == 0
                next_id += 1
                key_map[k] = next_id
                gid = next_id
            end
            groups[i] = gid
        end
    end
    return groups
end

@inline function _bitmask_reaches(adj::Vector{UInt128}, start::Int, target::Int)::Bool
    start == target && return true
    target_bit = UInt128(1) << (target - 1)
    visited = UInt128(1) << (start - 1)
    frontier = adj[start]
    while !iszero(frontier)
        !iszero(frontier & target_bit) && return true
        visited |= frontier
        next_f = zero(UInt128)
        rem = frontier
        while !iszero(rem)
            tz = trailing_zeros(rem)
            next_f |= adj[tz + 1]
            rem &= rem - one(UInt128)
        end
        frontier = next_f & ~visited
    end
    return false
end

function _pair_causal_arc(
    la::_WickLeg, lb::_WickLeg, spec::PropagatorLineSpec, eq_class::Vector{Int}
)::Tuple{Int,Int,Bool}
    # Returns (cu, cv, is_ok):
    # - is_ok == false means equal-time causal violation (prune immediately)
    # - cu == 0 means NonCausal (no arc added)
    c = spec.causal
    c === CausalDirection.NonCausal && return (0, 0, true)
    # Account for _normalize_edge_endpoints orientation swap
    swap =
        !la.field.family.self_conjugate &&
        la.field.orientation === Orientation.Barred &&
        lb.field.orientation === Orientation.Unbarred
    sf = swap ? lb.field : la.field
    df = swap ? la.field : lb.field
    u = eq_class[Int(swap ? lb.site : la.site)]
    v = eq_class[Int(swap ? la.site : lb.site)]
    if c === CausalDirection.Forward
        if u == v
            return (0, 0, subtraction((sf.reg, df.reg)) > 0)
        end
        return (u, v, true)
    else
        if u == v
            return (0, 0, subtraction((sf.reg, df.reg)) < 0)
        end
        return (v, u, true)
    end
end

function _seed_fixed_causal_adj!(
    adj::Vector{UInt128}, fixed_edges::Vector{PropagatorEdge}
)::Bool
    @inbounds for e in fixed_edges
        if e.spec.causal === CausalDirection.Forward
            u, v = Int(e.src_site), Int(e.dst_site)
        elseif e.spec.causal === CausalDirection.Backward
            u, v = Int(e.dst_site), Int(e.src_site)
        else
            continue
        end
        u == v && return false
        if _bitmask_reaches(adj, v, u)
            return false
        end
        adj[u] |= UInt128(1) << (v - 1)
    end
    return true
end

function _foreach_wick_matching_pruned!(
    f::F,
    partners::Vector{Vector{Tuple{Int,Int,Int}}},
    slot_groups::Vector{Int},
    used::Vector{Bool},
    pairs::Vector{Tuple{Int,Int}},
    adj::Vector{UInt128},
    prune_causal::Bool,
    pair_idx::Int,
    n_pairs::Int,
    start_i::Int,
    mult::Int,
) where {F}
    if pair_idx > n_pairs
        f(pairs, mult)
        return nothing
    end
    i = start_i
    n = length(used)
    @inbounds while i <= n && used[i]
        i += 1
    end
    i > n && return nothing
    used[i] = true
    plist = partners[i]
    np = length(plist)
    @inbounds for idx in 1:np
        j, cu, cv = plist[idx]
        (j <= i || used[j]) && continue
        gj = slot_groups[j]
        seen_earlier = false
        for prev in 1:(idx - 1)
            jp = plist[prev][1]
            if jp > i && !used[jp] && slot_groups[jp] == gj
                seen_earlier = true
                break
            end
        end
        seen_earlier && continue
        cnt = 1
        for nxt in (idx + 1):np
            jn = plist[nxt][1]
            if jn > i && !used[jn] && slot_groups[jn] == gj
                cnt += 1
            end
        end
        has_arc = prune_causal && cu != 0
        if has_arc && _bitmask_reaches(adj, cv, cu)
            continue
        end
        old_adj = has_arc ? adj[cu] : zero(UInt128)
        if has_arc
            adj[cu] = old_adj | (UInt128(1) << (cv - 1))
        end
        used[j] = true
        pairs[pair_idx] = (i, j)
        _foreach_wick_matching_pruned!(
            f,
            partners,
            slot_groups,
            used,
            pairs,
            adj,
            prune_causal,
            pair_idx + 1,
            n_pairs,
            i + 1,
            mult * cnt,
        )
        used[j] = false
        if has_arc
            adj[cu] = old_adj
        end
    end
    used[i] = false
    return nothing
end

function _normalize_edge_endpoints(
    la::_WickLeg,
    lb::_WickLeg,
    rule::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
)::Tuple{
    UInt16,
    UInt16,
    FieldSpec,
    FieldSpec,
    Vector{SymIndex},
    Vector{SymIndex},
    PropagatorLineSpec,
    Int,
}
    # Canonical orientation for normal propagators: Unbarred -> Barred (src = unbarred, dst = barred)
    # Grassmann swap sign if fermions were reversed from (a, b) -> (b, a)
    swap = false
    if !la.field.family.self_conjugate &&
        la.field.orientation === Orientation.Barred &&
        lb.field.orientation === Orientation.Unbarred
        swap = true
    end
    if swap
        spec = propagator_spec(rule, lb.field, la.field, contour, basis; role=edge_role)
        sgn = la.field.family.stats === FieldStatistics.Fermionic ? -1 : 1
        return (lb.site, la.site, lb.field, la.field, lb.indices, la.indices, spec, sgn)
    else
        spec = propagator_spec(rule, la.field, lb.field, contour, basis; role=edge_role)
        return (la.site, lb.site, la.field, lb.field, la.indices, lb.indices, spec, 1)
    end
end

function _is_edge_physical(spec::PropagatorLineSpec)::Bool
    spec.component === :formal && return false
    return true
end

function _contract_site_tensors(
    vertex_tensors::Vector{TensorAtom}, edge_tensors::Vector{TensorAtom}
)::Tuple{WeightExpr,IndexSkeleton}
    all_ts = TensorAtom[]
    sizehint!(all_ts, length(vertex_tensors) + length(edge_tensors))
    append!(all_ts, vertex_tensors)
    append!(all_ts, edge_tensors)
    isempty(all_ts) && return (one(WeightExpr), EMPTY_INDEX_SKELETON)

    # Separate matrix propagator edge tensors (:edge_prop) from Delta/vertex tensors
    has_edge_prop = any(t -> t.species === :edge_prop, all_ts)
    if !has_edge_prop
        # Fast path: contract all Kronecker Deltas / Pauli / SU(N) / custom tensors via Phase 1 engine!
        te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)])
        contracted = contract_tensors(te)
        return (WeightExpr(contracted), EMPTY_INDEX_SKELETON)
    end

    # Matrix/spinor path: contract all Delta tensors first (eliminating redundant internal indices
    # via substitution while keeping :edge_prop and vertex matrix tensors intact for traces/Ward)
    te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)])
    contracted = contract_tensors(te)
    # Build IndexSkeleton recording the non-trivial matrix chain
    vts = TensorAtom[
        t for t in vertex_tensors if t.species !== :Delta && t.species !== :delta
    ]
    ets = TensorAtom[t for t in edge_tensors if t.species === :edge_prop]
    # Free indices are those with copy_id == EXTERNAL_COPY_ID
    free_idxs = SymIndex[]
    for t in vts
        for idx in t.indices
            if idx.copy_id == EXTERNAL_COPY_ID && !(idx in free_idxs)
                push!(free_idxs, idx)
            end
        end
    end
    skel = IndexSkeleton(vts, ets, free_idxs)
    return (WeightExpr(contracted), skel)
end

#########################
#  Public `correlator` & `bubble` Entry Points
#########################

function _resolve_contour_and_basis(S::QExpr, contour_kw, basis_kw)
    c = if contour_kw !== nothing
        contour_kw
    elseif S.contour.contour_tag === :KonstantinovPerelContour
        KonstantinovPerelContour(S.contour.contour_β > 0 ? S.contour.contour_β : 1.0)
    else
        KeldyshContour()
    end
    b = if basis_kw !== nothing
        basis_kw
    elseif S.contour.basis_tag === :AsymmetricRAK
        AsymmetricRAK()
    elseif S.contour.basis_tag === :LarkinOvchinnikov
        LarkinOvchinnikov()
    elseif S.contour.basis_tag === :MajoranaRAK
        MajoranaRAK()
    elseif S.contour.basis_tag === :ContourPM
        ContourPM()
    else
        SymmetricRAK()
    end
    is_f, is_r = _infer_action_fermion_flags(S)
    return (c, b, contour_meta(c, b; is_fermion=is_f, is_real=is_r))
end

"""
    correlator(S::QExpr, ops, order;
               connected=true, amputated=false, onepi=false, twopi=false,
               skeleton=false, physical=true, propagators=DefaultPropagatorRule(),
               contour=nothing, basis=nothing, representation=:momentum,
               check_charge=true, role=nothing)

Unified general `N`-point Wick contraction engine producing a [`DiagramExpr`](@ref).

Supports:
- Arbitrary `N >= 0` external operators `ops` (empty `()` for vacuum 2PI, elementary
  `FieldAtom`/`Field`, branch-pinned `at_branch(φ, b)`, or composite `QExpr` currents `j_μ`)
- `order::Int` or `order::AbstractUnitRange{Int}` (e.g. `1:2`)
- Multi-coupling actions `S = S_g + S_γ` preserving every coupling sector (`g^2`, `gγ`, `γ^2`)
- Two-site bilocal `BilocalKernel` vertices `V^{R,A,K}(x - y)`
- `QuenchedDisorder` static impurity lines (`ω_q = 0`, spatial `q ≠ 0`)
- Composable `PropagatorRule` (anomalous BEC/BCS, non-diagonal matrix `EdgeTensor`, mixing)
- Any external `AbstractContour` (e.g. `OTOCContour{2}`, `KonstantinovPerelContour`, `FloquetContour`).
"""
function correlator(
    S::QExpr,
    ops,
    order::Union{Int,AbstractUnitRange{Int}};
    connected::Bool=true,
    amputated::Bool=false,
    onepi::Bool=false,
    twopi::Bool=false,
    skeleton::Bool=false,
    physical::Bool=true,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    representation::Symbol=:momentum,
    check_charge::Bool=true,
    role::Union{Nothing,Type{<:AbstractDiagramRole}}=nothing,
)
    representation in (:coordinate, :momentum) || throw(
        ArgumentError(
            "representation must be :coordinate or :momentum, got :$representation"
        ),
    )
    c_obj, b_obj, cmeta = _resolve_contour_and_basis(S, contour, basis)

    # Determine output Role
    RoleT = if role !== nothing
        role
    elseif twopi && isempty(ops)
        EffectiveActionRole
    elseif amputated && onepi && length(ops) == 2
        SelfEnergyRole
    elseif amputated && length(ops) >= 3
        VertexRole
    elseif length(ops) == 2 && !amputated
        PropagatorRole
    else
        CorrelatorRole
    end

    # Parse vertex templates from S
    use_charge_check =
        check_charge && !(
            propagators isa PropagatorRule &&
            (propagators.anomalous || !isempty(propagators.anomalous_pairs))
        )
    templates, fams = _extract_vertex_templates(S; check_charge=use_charge_check)

    # Parse external operators (each op can expand into a sum of terms if composite QExpr)
    op_list = collect(ops)
    n_ext_ops = length(op_list)
    parsed_ops = Vector{Vector{_ExternalOpSite}}(undef, n_ext_ops)
    for (idx, op) in enumerate(op_list)
        parsed_ops[idx] = _parse_external_op(op, idx, 1000 + idx)
        for os in parsed_ops[idx]
            for sl in os.slots
                sl.field.family in fams || push!(fams, sl.field.family)
            end
        end
    end

    # Cartesian product over composite external operator terms
    ext_combos = if n_ext_ops == 0
        Vector{_ExternalOpSite}[_ExternalOpSite[]]
    else
        collect(Iterators.product(parsed_ops...))
    end

    edge_role = (twopi || skeleton) ? LineRole.Full : LineRole.Bare
    orders = order isa Int ? (order:order) : order

    coord_acc = Dict{DiagramKey{CoordinateRep},WeightExpr}()

    role_flag = if RoleT <: PropagatorRole
        UInt8(1)
    elseif RoleT <: SelfEnergyRole
        UInt8(2)
    elseif RoleT <: VertexRole
        UInt8(3)
    else
        UInt8(0)
    end

    for O in orders
        O >= 0 || throw(ArgumentError("perturbation order must be non-negative, got $O"))
        if O == 0
            # Tree-level / bare contraction of external operators only (e.g. bubble(j_μ, j_ν)!)
            _accumulate_order_correlator!(
                coord_acc,
                _VertexTemplate[],
                Int[],
                ext_combos,
                0,
                one(Coeff),
                connected,
                amputated,
                onepi,
                twopi,
                skeleton,
                physical,
                propagators,
                c_obj,
                b_obj,
                edge_role,
                role_flag,
            )
            continue
        end
        isempty(templates) && continue
        nterms = length(templates)
        base_pref = Coeff(ComplexRationals(0, 1)^O // factorial(O))
        for exponents in Combinatorics.multiexponents(nterms, O)
            mult = Combinatorics.multinomial(exponents...)
            idxs = Int[]
            sizehint!(idxs, O)
            for (ti, cnt) in enumerate(exponents)
                for _ in 1:cnt
                    push!(idxs, ti)
                end
            end
            chosen = _VertexTemplate[templates[i] for i in idxs]
            order_pref = base_pref * Coeff(mult)
            _accumulate_order_correlator!(
                coord_acc,
                chosen,
                idxs,
                ext_combos,
                O,
                order_pref,
                connected,
                amputated,
                onepi,
                twopi,
                skeleton,
                physical,
                propagators,
                c_obj,
                b_obj,
                edge_role,
                role_flag,
            )
        end
    end

    coord_expr = DiagramExpr{CoordinateRep,RoleT}(
        coord_acc, physical, fams, cmeta, EMPTY_RESUMMED
    )
    return representation === :momentum ? fourier_transform(coord_expr) : coord_expr
end

function _accumulate_order_correlator!(
    acc::Dict{DiagramKey{CoordinateRep},WeightExpr},
    chosen::Vector{_VertexTemplate},
    _idxs::Vector{Int},
    ext_combos,
    O::Int,
    order_pref::Coeff,
    connected::Bool,
    amputated::Bool,
    onepi::Bool,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
    role_flag::UInt8=UInt8(0),
)
    # Build bulk site offsets and kernel edges
    bulk_coeff = order_pref
    bulk_cfields = CFieldAtom[]
    bulk_kernels = KernelAtom[]
    bulk_mom = MomentumMonomial()
    bulk_tensors = TensorAtom[]
    bulk_legs = _WickLeg[]
    fixed_edges = PropagatorEdge[]
    site_cursor = 0

    for (v, vt) in enumerate(chosen)
        bulk_coeff = bulk_coeff * vt.coeff
        append!(bulk_cfields, vt.cfields)
        append!(bulk_kernels, vt.extra_kernels)
        bulk_mom = bulk_mom * vt.mom_monomial
        for ta in vt.tensors
            push!(bulk_tensors, _scope_tensor_for_copy(ta, v))
        end
        s1 = site_cursor + 1
        s2 = vt.n_sites == UInt8(2) ? (site_cursor + 2) : s1
        site_cursor += Int(vt.n_sites)
        if vt.has_kernel_edge
            dummy_f = vt.slots[1].field
            push!(
                fixed_edges,
                PropagatorEdge(
                    UInt16(s1), UInt16(s2), dummy_f, dummy_f, vt.kernel_edge, UInt16(0)
                ),
            )
        end
        for sl in vt.slots
            s = sl.local_site == UInt8(2) ? s2 : s1
            scoped_idxs = SymIndex[_scope_symindex(i, v) for i in sl.indices]
            push!(bulk_legs, _WickLeg(UInt16(s), sl.field, scoped_idxs, false, UInt16(0)))
        end
    end
    iszero(bulk_coeff) && return nothing

    for combo in ext_combos
        ext_ops = combo isa Vector{_ExternalOpSite} ? combo : collect(combo)
        ext_coeff = bulk_coeff
        all_cfields = copy(bulk_cfields)
        all_kernels = copy(bulk_kernels)
        all_mom = bulk_mom
        all_tensors = copy(bulk_tensors)

        # If amputated: elementary external ops become open ExternalLegs on bulk sites directly
        # (matching against bulk fields without creating external propagator edges).
        # Otherwise (unamputated / composite ops): each external op occupies its own external site!
        if amputated && !isempty(ext_ops) && all(eo -> !eo.is_composite, ext_ops)
            _accumulate_amputated!(
                acc,
                ext_ops,
                bulk_legs,
                fixed_edges,
                O,
                site_cursor,
                ext_coeff,
                all_cfields,
                all_kernels,
                all_mom,
                all_tensors,
                connected,
                onepi,
                twopi,
                skeleton,
                physical,
                propagators,
                contour,
                basis,
                edge_role,
                role_flag,
            )
            continue
        end

        n_sites = site_cursor
        all_legs = _WickLeg[]
        ext_graph_legs = ExternalLeg[]
        for eo in ext_ops
            ext_coeff = ext_coeff * eo.coeff
            append!(all_cfields, eo.cfields)
            all_mom = all_mom * eo.mom_monomial
            append!(all_tensors, eo.tensors)
            n_sites += 1
            es = UInt16(n_sites)
            for sl in eo.slots
                push!(all_legs, _WickLeg(es, sl.field, sl.indices, true, eo.leg_id))
            end
            # Record one ExternalLeg per external operator site (for momentum routing & component)
            rep_slot = eo.slots[1]
            push!(
                ext_graph_legs, ExternalLeg(eo.leg_id, es, rep_slot.field, rep_slot.indices)
            )
        end
        append!(all_legs, bulk_legs)

        total = length(all_legs)
        (iszero(ext_coeff) || isodd(total) || total == 0) && continue
        n_pairs = total ÷ 2

        # Build admissible partner lists with precomputed causal arcs (pruning dead equal-time pairs upfront!)
        eq_class = _equal_time_classes(n_sites, fixed_edges)
        slot_groups = _build_bosonic_slot_groups(all_legs)
        partners = Vector{Vector{Tuple{Int,Int,Int}}}(undef, total)
        for i in 1:total
            pi = Tuple{Int,Int,Int}[]
            li = all_legs[i]
            for j in 1:total
                i == j && continue
                lj = all_legs[j]
                # Disallow contracting two elementary external legs directly at O > 0 if connected
                if connected &&
                    O > 0 &&
                    li.is_external &&
                    lj.is_external &&
                    li.ext_leg_id == lj.ext_leg_id
                    continue
                end
                if can_contract(propagators, li.field, lj.field)
                    f_a, f_b =
                        if !li.field.family.self_conjugate &&
                            li.field.orientation === Orientation.Barred &&
                            lj.field.orientation === Orientation.Unbarred
                            (lj.field, li.field)
                        else
                            (li.field, lj.field)
                        end
                    spec = propagator_spec(
                        propagators, f_a, f_b, contour, basis; role=edge_role
                    )
                    if !physical || _is_edge_physical(spec)
                        cu, cv, ok = _pair_causal_arc(li, lj, spec, eq_class)
                        if !physical || ok
                            push!(pi, (j, cu, cv))
                        end
                    end
                end
            end
            isempty(pi) && @goto next_combo
            partners[i] = pi
        end

        used = fill(false, total)
        pairs = Vector{Tuple{Int,Int}}(undef, n_pairs)
        adj = zeros(UInt128, n_sites)
        prune_causal = physical && n_sites <= 128
        if prune_causal && !_seed_fixed_causal_adj!(adj, fixed_edges)
            @goto next_combo
        end
        role_phase = role_flag == UInt8(1) ? Coeff(ComplexRationals(0, -1)) : one(Coeff)
        prop_phase = role_phase * Coeff(ComplexRationals(0, 1)^n_pairs)
        n_verts = O + (O == 0 ? length(ext_ops) : 0)

        let fixed_edges = fixed_edges,
            n_sites = n_sites,
            all_mom = all_mom,
            ext_coeff = ext_coeff,
            all_legs = all_legs,
            ext_graph_legs = ext_graph_legs,
            all_tensors = all_tensors,
            all_cfields = all_cfields,
            all_kernels = all_kernels,
            n_verts = n_verts,
            prop_phase = prop_phase,
            prune_causal = prune_causal

            _foreach_wick_matching_pruned!(
                partners, slot_groups, used, pairs, adj, prune_causal, 1, n_pairs, 1, 1
            ) do matched, mult
                edges_vec = copy(fixed_edges)
                sizehint!(edges_vec, length(fixed_edges) + n_pairs)
                edge_tensors = TensorAtom[]
                orient_sign = 1
                for (k, (a, b)) in enumerate(matched)
                    la, lb = all_legs[a], all_legs[b]
                    src, dst, sf, df, si, di, spec, sgn = _normalize_edge_endpoints(
                        la, lb, propagators, contour, basis, edge_role
                    )
                    if physical && !_is_edge_physical(spec)
                        return nothing
                    end
                    orient_sign *= sgn
                    eid = UInt16(length(fixed_edges) + k)
                    espaces = if isempty(si)
                        EMPTY_SYM_INDICES
                    else
                        SymIndex[
                            SymIndex(Symbol(:_s, r), si[r].space, UInt16(0)) for
                            r in eachindex(si)
                        ]
                    end
                    push!(edges_vec, PropagatorEdge(src, dst, sf, df, spec, eid, espaces))
                    et = edge_index_tensor(propagators, sf, df, si, di, eid)
                    append!(edge_tensors, et)
                end

                if physical && !prune_causal && _has_causal_cycle(n_sites, edges_vec)
                    return nothing
                end
                if connected && !_is_graph_connected(n_sites, edges_vec)
                    return nothing
                end
                if onepi && !_is_graph_onepi(n_sites, ext_graph_legs, edges_vec)
                    return nothing
                end
                if twopi && !_is_graph_twopi(n_sites, ext_graph_legs, edges_vec)
                    return nothing
                end
                if skeleton &&
                    !is_skeleton(FeynmanGraph(n_verts, n_sites, ext_graph_legs, edges_vec))
                    return nothing
                end

                gsign = _matching_grassmann_sign(all_legs, matched) * orient_sign
                t_weight, skel = _contract_site_tensors(all_tensors, edge_tensors)
                iszero(t_weight) && return nothing

                base_fk = FactorKey(all_cfields, all_kernels, TensorAtom[], all_mom)
                base_w = WeightExpr(base_fk, ext_coeff * prop_phase * Coeff(gsign * mult))
                full_w = base_w * t_weight
                iszero(full_w) && return nothing

                g = canonicalize_graph(n_verts, n_sites, ext_graph_legs, edges_vec, skel)
                dk = DiagramKey{CoordinateRep}(g)
                if haskey(acc, dk)
                    merged = acc[dk] + full_w
                    if iszero(merged)
                        delete!(acc, dk)
                    else
                        acc[dk] = merged
                    end
                else
                    acc[dk] = full_w
                end
            end
        end
        @label next_combo
    end
    return nothing
end

# Amputated N-point helper: external legs attach directly to bulk vertex slots (no external propagator lines)
function _accumulate_amputated!(
    acc::Dict{DiagramKey{CoordinateRep},WeightExpr},
    ext_ops::Vector{_ExternalOpSite},
    bulk_legs::Vector{_WickLeg},
    fixed_edges::Vector{PropagatorEdge},
    O::Int,
    n_sites::Int,
    base_coeff::Coeff,
    all_cfields::Vector{CFieldAtom},
    all_kernels::Vector{KernelAtom},
    all_mom::MomentumMonomial,
    all_tensors::Vector{TensorAtom},
    connected::Bool,
    onepi::Bool,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
    role_flag::UInt8=UInt8(2),
)
    n_ext = length(ext_ops)
    n_bulk = length(bulk_legs)
    (n_bulk < n_ext || isodd(n_bulk - n_ext)) && return nothing
    n_int_pairs = (n_bulk - n_ext) ÷ 2

    # Choose which distinct bulk legs serve as the N amputated external legs
    # Match external op k (field f_ext) to a bulk leg with identical family, orientation, and branch
    cand_lists = Vector{Vector{Int}}(undef, n_ext)
    for k in 1:n_ext
        ef = ext_ops[k].slots[1].field
        cands = Int[]
        for b in 1:n_bulk
            bf = bulk_legs[b].field
            if isequal(bf.family, ef.family) &&
                bf.orientation === ef.orientation &&
                isequal(bf.branch, ef.branch)
                push!(cands, b)
            end
        end
        isempty(cands) && return nothing
        cand_lists[k] = cands
    end

    # Enumerate ordered injective assignments of external legs to bulk slots,
    # collapsing identical bosonic slots on the same site into exact multiplicity `ext_mult`.
    chosen_ext = Vector{Int}(undef, n_ext)
    used_bulk = fill(false, n_bulk)
    bulk_slot_groups = _build_bosonic_slot_groups(bulk_legs)
    eq_class = _equal_time_classes(n_sites, fixed_edges)
    prune_causal = physical && n_sites <= 128

    _accumulate_amputated_rec!(
        1,
        1,
        acc,
        ext_ops,
        bulk_legs,
        fixed_edges,
        O,
        n_sites,
        base_coeff,
        all_cfields,
        all_kernels,
        all_mom,
        all_tensors,
        connected,
        onepi,
        twopi,
        skeleton,
        physical,
        propagators,
        contour,
        basis,
        edge_role,
        role_flag,
        n_ext,
        n_bulk,
        n_int_pairs,
        cand_lists,
        chosen_ext,
        used_bulk,
        bulk_slot_groups,
        eq_class,
        prune_causal,
    )
    return nothing
end

function _accumulate_amputated_rec!(
    k::Int,
    ext_mult::Int,
    acc::Dict{DiagramKey{CoordinateRep},WeightExpr},
    ext_ops::Vector{_ExternalOpSite},
    bulk_legs::Vector{_WickLeg},
    fixed_edges::Vector{PropagatorEdge},
    O::Int,
    n_sites::Int,
    base_coeff::Coeff,
    all_cfields::Vector{CFieldAtom},
    all_kernels::Vector{KernelAtom},
    all_mom::MomentumMonomial,
    all_tensors::Vector{TensorAtom},
    connected::Bool,
    onepi::Bool,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
    role_flag::UInt8,
    n_ext::Int,
    n_bulk::Int,
    n_int_pairs::Int,
    cand_lists::Vector{Vector{Int}},
    chosen_ext::Vector{Int},
    used_bulk::Vector{Bool},
    bulk_slot_groups::Vector{Int},
    eq_class::Vector{Int},
    prune_causal::Bool,
)
    if k > n_ext
        # Collect remaining bulk legs to contract internally
        rem_legs = _WickLeg[]
        sizehint!(rem_legs, n_bulk - n_ext)
        for b in 1:n_bulk
            used_bulk[b] || push!(rem_legs, bulk_legs[b])
        end
        # Build external graph legs + Delta contractions tying bulk slot indices to external leg indices.
        # When the user called `self_energy(S_ON, n)` without explicit external indices,
        # synthesize canonical external leg indices (`e1`, `e2`, ...) so internal dummy
        # indices contract cleanly against the open external legs instead of leaking!
        ext_graph_legs = Vector{ExternalLeg}(undef, n_ext)
        ext_delta_tensors = TensorAtom[]
        for m in 1:n_ext
            bl = bulk_legs[chosen_ext[m]]
            eo_slot = ext_ops[m].slots[1]
            leg_idxs = if !isempty(eo_slot.indices)
                copy(eo_slot.indices)
            elseif !isempty(bl.indices)
                n_bi = length(bl.indices)
                SymIndex[
                    SymIndex(
                        n_bi == 1 ? Symbol(:e, m) : Symbol(:e, m, :_, r),
                        bl.indices[r].space,
                        EXTERNAL_COPY_ID,
                    ) for r in 1:n_bi
                ]
            else
                EMPTY_SYM_INDICES
            end
            ext_graph_legs[m] = ExternalLeg(UInt16(m), bl.site, bl.field, leg_idxs)
            if !isempty(bl.indices) && !isempty(leg_idxs)
                for r in eachindex(bl.indices)
                    push!(
                        ext_delta_tensors, to_tensor_atom(Delta(bl.indices[r], leg_idxs[r]))
                    )
                end
            end
        end

        # Compute Grassmann sign of pulling chosen_ext slots to the front in order 1..n_ext
        perm_pos = Int[]
        for m in 1:n_ext
            b = chosen_ext[m]
            bulk_legs[b].field.family.stats === FieldStatistics.Fermionic &&
                push!(perm_pos, b)
        end
        for b in 1:n_bulk
            (
                !used_bulk[b] &&
                bulk_legs[b].field.family.stats === FieldStatistics.Fermionic
            ) && push!(perm_pos, b)
        end
        inv_cnt = 0
        for i in eachindex(perm_pos), j in (i + 1):length(perm_pos)
            perm_pos[i] > perm_pos[j] && (inv_cnt += 1)
        end
        ext_pull_sign = isodd(inv_cnt) ? -1 : 1

        # Match remaining internal legs with online causal pruning & bosonic slot collapsing
        n_rem = length(rem_legs)
        rem_slot_groups = _build_bosonic_slot_groups(rem_legs)
        partners = Vector{Vector{Tuple{Int,Int,Int}}}(undef, n_rem)
        for i in 1:n_rem
            pi = Tuple{Int,Int,Int}[]
            li = rem_legs[i]
            for j in 1:n_rem
                i == j && continue
                lj = rem_legs[j]
                if can_contract(propagators, li.field, lj.field)
                    f_a, f_b =
                        if !li.field.family.self_conjugate &&
                            li.field.orientation === Orientation.Barred &&
                            lj.field.orientation === Orientation.Unbarred
                            (lj.field, li.field)
                        else
                            (li.field, lj.field)
                        end
                    spec = propagator_spec(
                        propagators, f_a, f_b, contour, basis; role=edge_role
                    )
                    if !physical || _is_edge_physical(spec)
                        cu, cv, ok = _pair_causal_arc(li, lj, spec, eq_class)
                        if !physical || ok
                            push!(pi, (j, cu, cv))
                        end
                    end
                end
            end
            isempty(pi) && return nothing
            partners[i] = pi
        end

        used_rem = fill(false, n_rem)
        pairs = Vector{Tuple{Int,Int}}(undef, n_int_pairs)
        adj = zeros(UInt128, n_sites)
        if prune_causal && !_seed_fixed_causal_adj!(adj, fixed_edges)
            return nothing
        end
        # Amputated phase:
        # - SelfEnergyRole (G = G0 + G0 Σ G0): (-i) * (-1) * i^n_int = +i * i^n_int
        # - VertexRole (i Γ^{(N)} = sum of amputated diagrams): (-i) * i^n_int
        amp_pref = if role_flag == UInt8(3)
            Coeff(ComplexRationals(0, -1))
        else
            Coeff(ComplexRationals(0, 1))
        end
        amp_phase = amp_pref * Coeff(ComplexRationals(0, 1)^n_int_pairs)

        _foreach_wick_matching_pruned!(
            partners,
            rem_slot_groups,
            used_rem,
            pairs,
            adj,
            prune_causal,
            1,
            n_int_pairs,
            1,
            ext_mult,
        ) do matched, mult
            edges_vec = copy(fixed_edges)
            edge_tensors = copy(ext_delta_tensors)
            orient_sign = 1
            for (ei, (a, b)) in enumerate(matched)
                la, lb = rem_legs[a], rem_legs[b]
                src, dst, sf, df, si, di, spec, sgn = _normalize_edge_endpoints(
                    la, lb, propagators, contour, basis, edge_role
                )
                if physical && !_is_edge_physical(spec)
                    return nothing
                end
                orient_sign *= sgn
                eid = UInt16(length(fixed_edges) + ei)
                push!(edges_vec, PropagatorEdge(src, dst, sf, df, spec, eid, si))
                append!(edge_tensors, edge_index_tensor(propagators, sf, df, si, di, eid))
            end

            if physical && !prune_causal && _has_causal_cycle(n_sites, edges_vec)
                return nothing
            end
            if connected && !_is_graph_connected(n_sites, edges_vec)
                return nothing
            end
            if onepi && !_is_graph_onepi(n_sites, ext_graph_legs, edges_vec)
                return nothing
            end
            if twopi && !_is_graph_twopi(n_sites, ext_graph_legs, edges_vec)
                return nothing
            end
            if skeleton && !is_skeleton(FeynmanGraph(O, n_sites, ext_graph_legs, edges_vec))
                return nothing
            end

            gsign =
                ext_pull_sign * _matching_grassmann_sign(rem_legs, matched) * orient_sign
            t_weight, skel = _contract_site_tensors(all_tensors, edge_tensors)
            iszero(t_weight) && return nothing

            base_fk = FactorKey(all_cfields, all_kernels, TensorAtom[], all_mom)
            base_w = WeightExpr(base_fk, base_coeff * amp_phase * Coeff(gsign * mult))
            full_w = base_w * t_weight
            iszero(full_w) && return nothing

            g = canonicalize_graph(O, n_sites, ext_graph_legs, edges_vec, skel)
            dk = DiagramKey{CoordinateRep}(g)
            if haskey(acc, dk)
                merged = acc[dk] + full_w
                if iszero(merged)
                    delete!(acc, dk)
                else
                    acc[dk] = merged
                end
            else
                acc[dk] = full_w
            end
        end
        return nothing
    end
    clist = cand_lists[k]
    nc = length(clist)
    for idx in 1:nc
        b = clist[idx]
        used_bulk[b] && continue
        gb = bulk_slot_groups[b]
        seen_earlier = false
        for prev in 1:(idx - 1)
            bp = clist[prev]
            if !used_bulk[bp] && bulk_slot_groups[bp] == gb
                seen_earlier = true
                break
            end
        end
        seen_earlier && continue
        cnt = 1
        for nxt in (idx + 1):nc
            bn = clist[nxt]
            if !used_bulk[bn] && bulk_slot_groups[bn] == gb
                cnt += 1
            end
        end
        used_bulk[b] = true
        chosen_ext[k] = b
        _accumulate_amputated_rec!(
            k + 1,
            ext_mult * cnt,
            acc,
            ext_ops,
            bulk_legs,
            fixed_edges,
            O,
            n_sites,
            base_coeff,
            all_cfields,
            all_kernels,
            all_mom,
            all_tensors,
            connected,
            onepi,
            twopi,
            skeleton,
            physical,
            propagators,
            contour,
            basis,
            edge_role,
            role_flag,
            n_ext,
            n_bulk,
            n_int_pairs,
            cand_lists,
            chosen_ext,
            used_bulk,
            bulk_slot_groups,
            eq_class,
            prune_causal,
        )
        used_bulk[b] = false
    end
    return nothing
end

"""
    bubble(op1, op2; channel=:ph, propagators=DefaultPropagatorRule(),
           contour=KeldyshContour(), basis=SymmetricRAK()) -> DiagramExpr{MomentumRep, SelfEnergyRole}

Construct the 1-loop polarization (`channel=:ph`) or Cooper-pair (`channel=:pp`) bubble
from either two composite `QExpr` operators (e.g. currents `j_μ, j_ν`) or two `FieldFamily`s.
"""
function bubble(
    op1,
    op2;
    channel::Symbol=:ph,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour::AbstractContour=KeldyshContour(),
    basis::AbstractContourBasis=SymmetricRAK(),
)::DiagramExpr{MomentumRep,SelfEnergyRole}
    channel in (:ph, :pp) ||
        throw(ArgumentError("bubble channel must be :ph or :pp, got :$channel"))
    if op1 isa PropagatorHandle && op2 isa PropagatorHandle
        return bubble(
            op1.family1,
            op2.family1;
            channel=channel,
            propagators=propagators,
            contour=contour,
            basis=basis,
        )
    end
    if op1 isa FieldFamily && op2 isa FieldFamily
        # Build physical retarded density/pair bilinears ⟨O_c O_q⟩ on the rotated contour
        # (⟨O_q O_q⟩ vanishes identically by Keldysh causality!).
        c1, q1_f = if op1 isa FieldFamily{Fermion}
            (op1[Two], op1[One])
        else
            (op1[Classical], op1[Quantum])
        end
        c2, q2_f = if op2 isa FieldFamily{Fermion}
            (op2[Two], op2[One])
        else
            (op2[Classical], op2[Quantum])
        end
        q1 = if channel === :ph
            bar(c1) * c2 + bar(q1_f) * q2_f
        else
            c1 * c2 + q1_f * q2_f
        end
        q2 = if channel === :ph
            bar(q2_f) * c1 + bar(c2) * q1_f
        else
            bar(q2_f) * bar(c1) + bar(c2) * bar(q1_f)
        end
        return fourier_transform(
            correlator(
                QExpr(contour_meta(contour, basis)),
                (q1, q2),
                0;
                connected=true,
                propagators,
                contour,
                basis,
                representation=:coordinate,
                role=SelfEnergyRole,
            )::DiagramExpr{CoordinateRep,SelfEnergyRole},
        )
    end
    return fourier_transform(
        correlator(
            QExpr(contour_meta(contour, basis)),
            (op1, op2),
            0;
            connected=true,
            propagators,
            contour,
            basis,
            representation=:coordinate,
            role=SelfEnergyRole,
        )::DiagramExpr{CoordinateRep,SelfEnergyRole},
    )
end

#########################
#  Role-Aware Covariant / Contravariant `change_basis` on DiagramExpr
#########################

function _basis_from_meta(cm::ContourMeta)::AbstractContourBasis
    if cm.basis_tag === :AsymmetricRAK
        return AsymmetricRAK()
    elseif cm.basis_tag === :LarkinOvchinnikov
        return LarkinOvchinnikov()
    elseif cm.basis_tag === :MajoranaRAK
        return MajoranaRAK()
    elseif cm.basis_tag === :ContourPM
        return ContourPM()
    else
        return SymmetricRAK()
    end
end

function _contour_from_meta(cm::ContourMeta)::AbstractContour
    if cm.contour_tag === :KonstantinovPerelContour
        return KonstantinovPerelContour(cm.contour_β > 0 ? cm.contour_β : 1.0)
    else
        return KeldyshContour()
    end
end

function _leg_rotation_matrix(
    contour::AbstractContour,
    is_fermion::Bool,
    is_real::Bool,
    is_barred::Bool,
    src_basis::AbstractContourBasis,
    dst_basis::AbstractContourBasis,
    contravariant::Bool,
)::Mat2{Coeff}
    U_src = if is_barred
        barred_rotation_matrix(contour, src_basis, is_fermion, is_real)
    else
        unbarred_rotation_matrix(contour, src_basis, is_fermion, is_real)
    end
    U_dst = if is_barred
        barred_rotation_matrix(contour, dst_basis, is_fermion, is_real)
    else
        unbarred_rotation_matrix(contour, dst_basis, is_fermion, is_real)
    end
    if contravariant
        return transpose(inv(U_src) * U_dst)
    else
        return inv(U_dst) * U_src
    end
end

function _branch_to_basis_idx(b::BranchId)::Int
    if b.kind === BranchKind.Rotated
        return Int(b.slot)
    elseif b.kind === BranchKind.Contour
        return b.slot > 0 ? 1 : 2
    end
    return throw(
        ArgumentError(
            "change_basis on DiagramExpr requires Contour or Rotated branch, got $b"
        ),
    )
end

function _basis_idx_to_branch(
    idx::Int, fold::Int16, dst_basis::AbstractContourBasis
)::BranchId
    if dst_basis isa ContourPM
        return BranchId(BranchKind.Contour, fold, idx == 1 ? Int8(1) : Int8(-1))
    end
    return BranchId(BranchKind.Rotated, fold, Int8(idx))
end

"""
    change_basis(d::DiagramExpr{Rep, Role}, dst_basis::AbstractContourBasis)

Exact invertible basis transformation on a `DiagramExpr`:
- **Covariant** (`PropagatorRole`, `CorrelatorRole`): transforms external legs by `U_dst⁻¹ U_src`.
- **Contravariant** (`SelfEnergyRole`, `VertexRole`, `BetheSalpeterRole`): transforms amputated
  external legs by `(U_src⁻¹ U_dst)ᵀ`, so `change_basis(self_energy(S, n), B) == self_energy(change_basis(S, B), n)`
  commutes strictly!
"""
function change_basis(
    d::DiagramExpr{Rep,Role}, dst_basis::AbstractContourBasis
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    src_basis = _basis_from_meta(d.contour)
    c_obj = _contour_from_meta(d.contour)
    is_f = !isempty(d.families) && d.families[1].stats === FieldStatistics.Fermionic
    is_r = !isempty(d.families) && d.families[1].self_conjugate
    new_meta = contour_meta(c_obj, dst_basis; is_fermion=is_f, is_real=is_r)
    typeof(src_basis) === typeof(dst_basis) && return d

    contravariant =
        Role <: SelfEnergyRole || Role <: VertexRole || Role <: BetheSalpeterRole

    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        g = k.graph
        n_legs = length(g.legs)
        leg_choices = Vector{Vector{Tuple{BranchId,Coeff}}}(undef, n_legs)
        for (li, leg) in enumerate(g.legs)
            if leg.field.branch.kind === BranchKind.Imaginary
                leg_choices[li] = Tuple{BranchId,Coeff}[(leg.field.branch, one(Coeff))]
                continue
            end
            is_f_l = leg.field.family.stats === FieldStatistics.Fermionic
            is_r_l = leg.field.family.self_conjugate
            is_bar = leg.field.orientation === Orientation.Barred
            M = _leg_rotation_matrix(
                c_obj, is_f_l, is_r_l, is_bar, src_basis, dst_basis, contravariant
            )
            old_idx = _branch_to_basis_idx(leg.field.branch)
            opts = Tuple{BranchId,Coeff}[]
            for new_idx in 1:2
                cval = if new_idx == 1
                    old_idx == 1 ? M.a11 : M.a12
                else
                    old_idx == 1 ? M.a21 : M.a22
                end
                iszero(cval) || push!(
                    opts,
                    (_basis_idx_to_branch(new_idx, leg.field.branch.fold, dst_basis), cval),
                )
            end
            leg_choices[li] = opts
        end

        n_edges = length(g.edges)
        edge_choices = Vector{Vector{Tuple{PropagatorEdge,Coeff}}}(undef, n_edges)
        for (ei, e) in enumerate(g.edges)
            if e.spec.role === LineRole.Kernel ||
                e.spec.role === LineRole.Disorder ||
                e.spec.role === LineRole.Resummed ||
                e.src_field.branch.kind === BranchKind.Imaginary ||
                e.dst_field.branch.kind === BranchKind.Imaginary
                edge_choices[ei] = Tuple{PropagatorEdge,Coeff}[(e, one(Coeff))]
                continue
            end
            is_f1, is_r1 = e.src_field.family.stats === FieldStatistics.Fermionic,
            e.src_field.family.self_conjugate
            is_b1 = e.src_field.orientation === Orientation.Barred
            U_s1 = if is_b1
                barred_rotation_matrix(c_obj, src_basis, is_f1, is_r1)
            else
                unbarred_rotation_matrix(c_obj, src_basis, is_f1, is_r1)
            end
            U_d1 = if is_b1
                barred_rotation_matrix(c_obj, dst_basis, is_f1, is_r1)
            else
                unbarred_rotation_matrix(c_obj, dst_basis, is_f1, is_r1)
            end
            M1 = inv(U_s1) * U_d1

            is_f2, is_r2 = e.dst_field.family.stats === FieldStatistics.Fermionic,
            e.dst_field.family.self_conjugate
            is_b2 = e.dst_field.orientation === Orientation.Barred
            U_s2 = if is_b2
                barred_rotation_matrix(c_obj, src_basis, is_f2, is_r2)
            else
                unbarred_rotation_matrix(c_obj, src_basis, is_f2, is_r2)
            end
            U_d2 = if is_b2
                barred_rotation_matrix(c_obj, dst_basis, is_f2, is_r2)
            else
                unbarred_rotation_matrix(c_obj, dst_basis, is_f2, is_r2)
            end
            M2 = inv(U_s2) * U_d2
            o1 = _branch_to_basis_idx(e.src_field.branch)
            o2 = _branch_to_basis_idx(e.dst_field.branch)
            eopts = Tuple{PropagatorEdge,Coeff}[]
            for n1 in 1:2, n2 in 1:2
                c1 = o1 == 1 ? (n1 == 1 ? M1.a11 : M1.a12) : (n1 == 1 ? M1.a21 : M1.a22)
                c2 = o2 == 1 ? (n2 == 1 ? M2.a11 : M2.a12) : (n2 == 1 ? M2.a21 : M2.a22)
                c12 = c1 * c2
                iszero(c12) && continue
                nb1 = _basis_idx_to_branch(n1, e.src_field.branch.fold, dst_basis)
                nb2 = _basis_idx_to_branch(n2, e.dst_field.branch.fold, dst_basis)
                nsf = FieldSpec(
                    e.src_field.family,
                    e.src_field.orientation,
                    nb1,
                    e.src_field.reg,
                    e.src_field.deriv,
                    e.src_field.indexed_derivs,
                )
                ndf = FieldSpec(
                    e.dst_field.family,
                    e.dst_field.orientation,
                    nb2,
                    e.dst_field.reg,
                    e.dst_field.deriv,
                    e.dst_field.indexed_derivs,
                )
                comp, causal, is_sym = _classify_keldysh_component(
                    nsf, ndf, c_obj, dst_basis
                )
                nspec = PropagatorLineSpec(
                    e.spec.name,
                    e.spec.role,
                    comp,
                    causal,
                    is_sym,
                    e.spec.is_index_diagonal,
                    e.spec.is_static,
                )
                if d.is_physical && !_is_edge_physical(nspec)
                    continue
                end
                push!(
                    eopts,
                    (
                        PropagatorEdge(
                            e.src_site,
                            e.dst_site,
                            nsf,
                            ndf,
                            nspec,
                            e.edge_id,
                            e.index_spaces,
                        ),
                        c12,
                    ),
                )
            end
            edge_choices[ei] = eopts
        end

        leg_iter = n_legs == 0 ? [()] : Iterators.product(leg_choices...)
        edge_iter = n_edges == 0 ? [()] : Iterators.product(edge_choices...)
        prune_rotated_physical = d.is_physical && !(dst_basis isa ContourPM)
        for lc in leg_iter
            c_leg = one(Coeff)
            new_legs = Vector{ExternalLeg}(undef, n_legs)
            for li in 1:n_legs
                nb, cv = lc[li]
                c_leg = c_leg * cv
                ol = g.legs[li]
                nf = FieldSpec(
                    ol.field.family,
                    ol.field.orientation,
                    nb,
                    ol.field.reg,
                    ol.field.deriv,
                    ol.field.indexed_derivs,
                )
                new_legs[li] = ExternalLeg(ol.leg_id, ol.site, nf, ol.indices)
            end
            iszero(c_leg) && continue
            if prune_rotated_physical &&
                Role <: SelfEnergyRole &&
                n_legs == 2 &&
                _two_point_component(
                    FeynmanGraph(
                        Int(g.n_vertices),
                        Int(g.n_sites),
                        new_legs,
                        PropagatorEdge[],
                        EMPTY_INDEX_SKELETON,
                        Int[],
                    ),
                    SelfEnergyRole,
                ) === :formal
                continue
            end
            for ec in edge_iter
                c_edge = one(Coeff)
                new_edges = Vector{PropagatorEdge}(undef, n_edges)
                for ei in 1:n_edges
                    ne, cv = ec[ei]
                    c_edge = c_edge * cv
                    new_edges[ei] = ne
                end
                c_tot = c_leg * c_edge
                iszero(c_tot) && continue
                if prune_rotated_physical && _has_causal_cycle(Int(g.n_sites), new_edges)
                    continue
                end
                ng = canonicalize_graph(
                    Int(g.n_vertices), Int(g.n_sites), new_legs, new_edges, g.skeleton
                )
                nk = if Rep === CoordinateRep
                    DiagramKey{CoordinateRep}(ng)
                elseif Rep === MomentumRep
                    DiagramKey{MomentumRep}(ng, route_graph_momenta(ng))
                else
                    DiagramKey{Rep}(ng, route_graph_momenta(ng))
                end
                nw = WeightExpr(c_tot) * w
                if haskey(out, nk)
                    merged = out[nk] + nw
                    if iszero(merged)
                        delete!(out, nk)
                    else
                        out[nk] = merged
                    end
                else
                    out[nk] = nw
                end
            end
        end
    end

    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), new_meta, copy(d.resummed)
    )
end
