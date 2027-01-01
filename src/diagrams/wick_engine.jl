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

"""
Lines that a one-particle irreducible diagram may not be cut at. A self-energy of a target is
irreducible in the lines of the target's S₀ block only: other fields are integrated out.
"""
struct IrreducibleLines
    active::Bool
    every_field::Bool
    fields::Vector{FieldFamily{Mixed}}
end
IrreducibleLines(active::Bool) = IrreducibleLines(active, true, FieldFamily{Mixed}[])
IrreducibleLines(fields::Vector{FieldFamily{Mixed}}) = IrreducibleLines(true, false, fields)

function is_cuttable(lines::IrreducibleLines, e::PropagatorEdge)::Bool
    e.spec.role === LineRole.Kernel && return false
    return lines.every_field || e.src_field.family in lines.fields
end

function _is_graph_onepi(
    n_sites::Int,
    _legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    lines::IrreducibleLines=IrreducibleLines(true),
)::Bool
    _is_graph_connected(n_sites, edges) || return false
    n_sites <= 1 && return true
    # Removing any single cuttable line must leave ALL sites connected (this also rejects
    # 1PR tadpole trees).
    n_edges = length(edges)
    for cut in 1:n_edges
        is_cuttable(lines, edges[cut]) || continue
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

# Whether an equal-time G^R (`Forward`) or G^A (`Backward`) is nonzero. A Lindblad/Trotter
# shift decides: G^R needs ε_src > ε_dst, G^A needs ε_src < ε_dst. Without a shift θ(0) = 1/2,
# so both survive if the equal-time commutator does: a complex field with its own conjugate.
# Itô MSRJ fields have θ(0) = 0. An unshifted time derivative is not defined and is dropped.
function equal_time_arc_survives(
    src::FieldSpec, dst::FieldSpec, causal::CausalDirection.T
)::Bool
    shift = subtraction((src.reg, dst.reg))
    shift == 0 || return (shift > 0) == (causal === CausalDirection.Forward)
    return isequal(src.family, dst.family) &&
           !src.family.self_conjugate &&
           src.orientation !== dst.orientation &&
           src.family.kind !== FieldKindTag.MSR &&
           !(:t in derivative_axes(src.deriv)) &&
           !(:t in derivative_axes(dst.deriv))
end

# At equal, unshifted times G^A = -G^R. Writing every such G^A as -G^R in place makes the pair
# cancel or merge exactly. Returns the accumulated sign.
function canonicalize_equal_time_arcs!(
    edges::Vector{PropagatorEdge}, eq_class::Vector{Int}
)::Int
    sign = 1
    for (i, e) in pairs(edges)
        is_unshifted_equal_time_advanced(e, eq_class) || continue
        spec = PropagatorLineSpec(
            e.spec.name,
            e.spec.role,
            PropagatorComponent.Retarded,
            CausalDirection.Forward,
            e.spec.is_symmetric,
            e.spec.is_index_diagonal,
            e.spec.is_static,
            e.spec.fold_pair,
            e.spec.pairing,
        )
        edges[i] = PropagatorEdge(
            e.src_site,
            e.dst_site,
            other_rotated_slot(e.src_field),
            other_rotated_slot(e.dst_field),
            spec,
            e.edge_id,
            e.index_spaces,
        )
        sign = -sign
    end
    return sign
end

function is_unshifted_equal_time_advanced(e::PropagatorEdge, eq_class::Vector{Int})::Bool
    return e.spec.component === PropagatorComponent.Advanced &&
           e.src_field.branch.kind === BranchKind.Rotated &&
           e.dst_field.branch.kind === BranchKind.Rotated &&
           e.src_field.reg === e.dst_field.reg &&
           eq_class[Int(e.src_site)] == eq_class[Int(e.dst_site)] &&
           equal_time_arc_survives(e.src_field, e.dst_field, e.spec.causal)
end

function other_rotated_slot(f::FieldSpec)::FieldSpec
    branch = BranchId(f.branch.kind, f.branch.fold, 3 - Int(f.branch.slot))
    return FieldSpec(f.family, f.orientation, branch, f.reg, f.deriv, f.indexed_derivs)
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
                equal_time_arc_survives(e.src_field, e.dst_field, c) || return true
                continue
            end
            adj[u] |= (UInt128(1) << (v - 1))
        else # Backward: v -> u
            if u == v
                equal_time_arc_survives(e.src_field, e.dst_field, c) || return true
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

@inline function _is_majorana_prop_edge(e::PropagatorEdge)::Bool
    return e.spec.role !== LineRole.Kernel &&
           e.spec.role !== LineRole.Disorder &&
           e.src_field.family.self_conjugate &&
           e.dst_field.family.self_conjugate &&
           e.src_field.family.stats === FieldStatistics.Fermionic
end

@inline function _is_real_boson_prop_edge(e::PropagatorEdge)::Bool
    return e.spec.role !== LineRole.Kernel &&
           e.spec.role !== LineRole.Disorder &&
           e.src_field.family.self_conjugate &&
           e.dst_field.family.self_conjugate &&
           e.src_field.family.stats === FieldStatistics.Bosonic
end

@inline function _is_majorana_antisym_self_edge(e::PropagatorEdge)::Bool
    return _is_majorana_prop_edge(e) && (
        e.spec.component === PropagatorComponent.Keldysh ||
        e.spec.component === PropagatorComponent.TimeOrdered ||
        e.spec.component === PropagatorComponent.AntiTimeOrdered ||
        e.spec.component === PropagatorComponent.Formal
    )
end

function _canonicalize_edge_direction_signed(
    e::PropagatorEdge
)::Tuple{PropagatorEdge,Int8,Bool}
    out_edge = e
    sgn = Int8(1)
    flipped = false
    if e.spec.is_symmetric
        if (!isequal(e.src_field, e.dst_field) && isless(e.dst_field, e.src_field)) ||
            (isequal(e.src_field, e.dst_field) && e.dst_site < e.src_site)
            out_edge = PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                e.spec,
                e.edge_id,
                e.index_spaces,
            )
            flipped = true
        end
    elseif _is_real_boson_prop_edge(e)
        if e.spec.component === PropagatorComponent.Advanced &&
            e.spec.causal === CausalDirection.Backward
            # Exact self-conjugate bosonic symmetry: G^A(u, v) === +G^R(v, u)
            rspec = PropagatorLineSpec(
                e.spec.name,
                e.spec.role,
                PropagatorComponent.Retarded,
                CausalDirection.Forward,
                e.spec.is_symmetric,
                e.spec.is_index_diagonal,
                e.spec.is_static,
                e.spec.fold_pair,
                e.spec.pairing,
            )
            out_edge = PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                rspec,
                e.edge_id,
                e.index_spaces,
            )
            flipped = true
        elseif e.spec.component === PropagatorComponent.Greater
            # Exact self-conjugate bosonic contour symmetry: G^>(u, v) === +G^<(v, u)
            lspec = PropagatorLineSpec(
                e.spec.name,
                e.spec.role,
                PropagatorComponent.Lesser,
                CausalDirection.NonCausal,
                false,
                e.spec.is_index_diagonal,
                e.spec.is_static,
                e.spec.fold_pair,
                e.spec.pairing,
            )
            out_edge = PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                lspec,
                e.edge_id,
                e.index_spaces,
            )
            flipped = true
        end
    elseif _is_majorana_prop_edge(e)
        if e.spec.component === PropagatorComponent.Advanced &&
            e.spec.causal === CausalDirection.Backward
            # Exact Majorana Grassmann antisymmetry: G^A(u, v) === -G^R(v, u)
            rspec = PropagatorLineSpec(
                e.spec.name,
                e.spec.role,
                PropagatorComponent.Retarded,
                CausalDirection.Forward,
                false,
                e.spec.is_index_diagonal,
                e.spec.is_static,
                e.spec.fold_pair,
                e.spec.pairing,
            )
            out_edge = PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                rspec,
                e.edge_id,
                e.index_spaces,
            )
            sgn = Int8(-1)
            flipped = true
        elseif e.spec.component === PropagatorComponent.Greater
            # Exact Majorana contour antisymmetry: G^>(u, v) === -G^<(v, u)
            lspec = PropagatorLineSpec(
                e.spec.name,
                e.spec.role,
                PropagatorComponent.Lesser,
                CausalDirection.NonCausal,
                false,
                e.spec.is_index_diagonal,
                e.spec.is_static,
                e.spec.fold_pair,
                e.spec.pairing,
            )
            out_edge = PropagatorEdge(
                e.dst_site,
                e.src_site,
                e.dst_field,
                e.src_field,
                lspec,
                e.edge_id,
                e.index_spaces,
            )
            sgn = Int8(-1)
            flipped = true
        elseif _is_majorana_antisym_self_edge(e)
            # Exact Majorana Grassmann antisymmetry: G^K(u, v) = -G^K(v, u), G^T(u, v) = -G^T(v, u), ...
            if (!isequal(e.src_field, e.dst_field) && isless(e.dst_field, e.src_field)) ||
                (isequal(e.src_field, e.dst_field) && e.dst_site < e.src_site)
                out_edge = PropagatorEdge(
                    e.dst_site,
                    e.src_site,
                    e.dst_field,
                    e.src_field,
                    e.spec,
                    e.edge_id,
                    e.index_spaces,
                )
                sgn = Int8(-1)
                flipped = true
            end
        end
    elseif e.spec.role === LineRole.Bare &&
        !isequal(e.src_field.family, e.dst_field.family) &&
        e.src_field.orientation === e.dst_field.orientation &&
        isless(e.dst_field.family, e.src_field.family)
        # Canonicalize cross-species anomalous propagator orientation so F_{ba}(2,1)
        # always lowers to ±F_{ab}(1,2) with a < b (bosonic +1, fermionic -1) and
        # conjugate Keldysh/contour component (R <-> A, lesser <-> greater).
        new_comp, new_causal = if e.spec.component === PropagatorComponent.Retarded
            (PropagatorComponent.Advanced, CausalDirection.Backward)
        elseif e.spec.component === PropagatorComponent.Advanced
            (PropagatorComponent.Retarded, CausalDirection.Forward)
        elseif e.spec.component === PropagatorComponent.Lesser
            (PropagatorComponent.Greater, CausalDirection.NonCausal)
        elseif e.spec.component === PropagatorComponent.Greater
            (PropagatorComponent.Lesser, CausalDirection.NonCausal)
        else
            (e.spec.component, e.spec.causal)
        end
        new_spec = PropagatorLineSpec(
            e.spec.name,
            e.spec.role,
            new_comp,
            new_causal,
            e.spec.is_symmetric,
            e.spec.is_index_diagonal,
            e.spec.is_static,
            e.spec.fold_pair,
            e.spec.pairing,
        )
        out_edge = PropagatorEdge(
            e.dst_site,
            e.src_site,
            e.dst_field,
            e.src_field,
            new_spec,
            e.edge_id,
            e.index_spaces,
        )
        sgn = e.src_field.family.stats === FieldStatistics.Fermionic ? Int8(-1) : Int8(1)
        flipped = true
    end
    return (out_edge, sgn, flipped)
end

function _canonicalize_edge_direction(e::PropagatorEdge)::PropagatorEdge
    return first(_canonicalize_edge_direction_signed(e))
end

edge_tensor_sort_key(t::TensorAtom) = (t.edge_id, t.species, t.name, length(t.indices))

function _canon_diag_skeleton_relabel(
    vts::Vector{TensorAtom}, ets::Vector{TensorAtom}, free_idxs::Vector{SymIndex}
)::IndexSkeleton
    sorted_ets = stable_sort_by(ets, edge_tensor_sort_key)
    mapping = Dict{Tuple{Symbol,IndexSpace,UInt16},SymIndex}()
    counter = Ref(0)
    function _remap_idx(idx::SymIndex)::SymIndex
        idx.copy_id == EXTERNAL_COPY_ID && return idx
        key = (idx.name, idx.space, idx.copy_id)
        mapped = get(mapping, key, nothing)
        if mapped === nothing
            c = counter[] + 1
            counter[] = c
            mapped = SymIndex(Symbol(:_k, c), idx.space, idx.variance, UInt16(0))
            mapping[key] = mapped
        else
            mapped = SymIndex(mapped.name, idx.space, idx.variance, UInt16(0))
        end
        return mapped
    end
    new_ets = Vector{TensorAtom}(undef, length(sorted_ets))
    for i in eachindex(sorted_ets)
        t = sorted_ets[i]
        new_idxs = SymIndex[_remap_idx(idx) for idx in t.indices]
        new_ets[i] = TensorAtom(
            t.species,
            t.name,
            new_idxs;
            custom_species=t.custom_species,
            edge_id=t.edge_id,
            mom1=t.mom1,
            mom2=t.mom2,
            symmetry=t.symmetry,
        )
    end
    stable_sort!(new_ets)
    new_vts = Vector{TensorAtom}(undef, length(vts))
    for i in eachindex(vts)
        t = vts[i]
        new_idxs = SymIndex[_remap_idx(idx) for idx in t.indices]
        new_vts[i] = TensorAtom(
            t.species,
            t.name,
            new_idxs;
            custom_species=t.custom_species,
            edge_id=t.edge_id,
            mom1=t.mom1,
            mom2=t.mom2,
            symmetry=t.symmetry,
        )
    end
    stable_sort!(new_vts)
    return IndexSkeleton(new_vts, new_ets, free_idxs)
end

function _canonicalize_diag_skeleton(
    skeleton::IndexSkeleton,
    new_edges::Vector{PropagatorEdge},
    old_to_new_eid::Vector{UInt16},
    flipped::Vector{Bool},
)::IndexSkeleton
    isempty(skeleton.edge_tensors) && return skeleton
    any(
        t -> t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp,
        skeleton.edge_tensors,
    ) || return skeleton

    remapped_ets = Vector{TensorAtom}(undef, length(skeleton.edge_tensors))
    for i in eachindex(skeleton.edge_tensors)
        t = skeleton.edge_tensors[i]
        if t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp
            old_id = Int(t.edge_id)
            new_id = old_to_new_eid[old_id]
            idxs = if flipped[old_id] && length(t.indices) == 2
                SymIndex[t.indices[2], t.indices[1]]
            else
                copy(t.indices)
            end
            remapped_ets[i] = TensorAtom(
                t.species,
                t.name,
                idxs;
                custom_species=t.custom_species,
                edge_id=new_id,
                mom1=t.mom1,
                mom2=t.mom2,
                symmetry=t.symmetry,
            )
        else
            remapped_ets[i] = t
        end
    end

    # Group identical parallel edges (same endpoints, fields, spec, index_spaces) so
    # isomorphic index-contraction topologies canonicalize to the same IndexSkeleton.
    n_e = length(new_edges)
    groups = Vector{Vector{Int}}()
    i = 1
    while i <= n_e
        j = i
        ei = new_edges[i]
        while j < n_e
            en = new_edges[j + 1]
            if en.src_site == ei.src_site &&
                en.dst_site == ei.dst_site &&
                isequal(en.spec, ei.spec) &&
                isequal(en.src_field, ei.src_field) &&
                isequal(en.dst_field, ei.dst_field) &&
                isequal(en.index_spaces, ei.index_spaces)
                j += 1
            else
                break
            end
        end
        if j > i
            push!(groups, collect(i:j))
        end
        i = j + 1
    end

    best = _canon_diag_skeleton_relabel(
        skeleton.vertex_tensors, remapped_ets, skeleton.free_indices
    )
    isempty(groups) && return best

    total_perms = 1
    for g in groups
        length(g) > 4 && return best
        total_perms *= factorial(length(g))
        total_perms > 24 && return best
    end

    group_perms = [collect(Combinatorics.permutations(g)) for g in groups]
    n_g = length(groups)
    choice = ones(Int, n_g)
    eid_map = collect(UInt16(1):UInt16(n_e))
    while true
        for k in 1:n_e
            eid_map[k] = UInt16(k)
        end
        for gi in 1:n_g
            orig_g = groups[gi]
            perm_g = group_perms[gi][choice[gi]]
            for p_idx in eachindex(orig_g)
                eid_map[orig_g[p_idx]] = UInt16(perm_g[p_idx])
            end
        end
        cand_ets = TensorAtom[
            if t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp
                TensorAtom(
                    t.species,
                    t.name,
                    copy(t.indices);
                    custom_species=t.custom_species,
                    edge_id=eid_map[Int(t.edge_id)],
                    mom1=t.mom1,
                    mom2=t.mom2,
                    symmetry=t.symmetry,
                )
            else
                t
            end for t in remapped_ets
        ]
        cand = _canon_diag_skeleton_relabel(
            skeleton.vertex_tensors, cand_ets, skeleton.free_indices
        )
        if isless(cand, best)
            best = cand
        end
        # Odometer increment
        pos = n_g
        while pos >= 1
            choice[pos] += 1
            if choice[pos] <= length(group_perms[pos])
                break
            end
            choice[pos] = 1
            pos -= 1
        end
        pos == 0 && break
    end
    return best
end

function _apply_site_perm_signed(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    perm::Vector{Int},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
    pre_flipped::Union{Nothing,Vector{Bool}}=nothing,
)::Tuple{Vector{ExternalLeg},Vector{PropagatorEdge},Vector{Int},Int8,IndexSkeleton}
    new_legs = ExternalLeg[
        ExternalLeg(l.leg_id, UInt16(perm[Int(l.site)]), l.field, l.indices) for l in legs
    ]
    stable_sort!(new_legs)
    n_e = length(edges)
    mapped_edges = Vector{PropagatorEdge}(undef, n_e)
    net_sign = Int8(1)
    total_flipped = Vector{Bool}(undef, n_e)
    for i in 1:n_e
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
        ce, sgn, did_flip = _canonicalize_edge_direction_signed(ne)
        mapped_edges[i] = ce
        net_sign = Int8(net_sign * sgn)
        pf = pre_flipped === nothing ? false : pre_flipped[i]
        total_flipped[i] = pf ⊻ did_flip
    end
    order = stable_sortperm(mapped_edges)
    new_edges = Vector{PropagatorEdge}(undef, n_e)
    old_to_new_eid = Vector{UInt16}(undef, n_e)
    for i in 1:n_e
        orig_idx = order[i]
        e = mapped_edges[orig_idx]
        old_to_new_eid[orig_idx] = UInt16(i)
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
    new_skel = _canonicalize_diag_skeleton(
        skeleton, new_edges, old_to_new_eid, total_flipped
    )
    topo = Int[]
    sizehint!(topo, 2 * n_e)
    for e in new_edges
        push!(topo, Int(e.src_site), Int(e.dst_site))
    end
    return (new_legs, new_edges, topo, net_sign, new_skel)
end

function _site_leg_signature(legs::Vector{ExternalLeg}, s::Int)
    sig = Tuple{UInt16,FieldSpec,Vector{SymIndex}}[]
    for l in legs
        Int(l.site) == s && push!(sig, (l.leg_id, l.field, l.indices))
    end
    stable_sort!(sig)
    return sig
end

@inline function _is_edge_graph_undirected(e::PropagatorEdge)::Bool
    return (e.spec.is_symmetric || _is_majorana_antisym_self_edge(e)) &&
           isequal(e.src_field, e.dst_field)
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

function dedup_sorted!(v::Vector{T})::Vector{T} where {T}
    n = length(v)
    n <= 1 && return v
    write_idx = 1
    @inbounds for i in 2:n
        if !isequal(v[i], v[write_idx])
            write_idx += 1
            v[write_idx] = v[i]
        end
    end
    resize!(v, write_idx)
    return v
end

function _canonicalize_graph_with_perm_signed(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
)::Tuple{FeynmanGraph,Vector{Int},Int8}
    if n_sites <= 1
        site_perm = collect(1:n_sites)
        nl, ne, topo, sgn, nskel = _apply_site_perm_signed(
            n_vertices, n_sites, legs, edges, site_perm, skeleton
        )
        return (FeynmanGraph(n_vertices, n_sites, nl, ne, nskel, topo), site_perm, sgn)
    end
    if n_sites == 2
        p1 = Int[1, 2]
        nl1, ne1, topo1, sgn1, nskel1 = _apply_site_perm_signed(
            n_vertices, n_sites, legs, edges, p1, skeleton
        )
        g1 = FeynmanGraph(n_vertices, n_sites, nl1, ne1, nskel1, topo1)

        p2 = Int[2, 1]
        nl2, ne2, topo2, sgn2, nskel2 = _apply_site_perm_signed(
            n_vertices, n_sites, legs, edges, p2, skeleton
        )
        g2 = FeynmanGraph(n_vertices, n_sites, nl2, ne2, nskel2, topo2)

        if isless(g2, g1)
            return (g2, p2, sgn2)
        end
        return (g1, p1, sgn1)
    end
    # Exact McKay-style canonical labeling via GraphCombinations.canonicalize! using
    # native multi-edge-color ColoredDiGraph (zero subdivision vertices).
    site_sigs = [_site_leg_signature(legs, s) for s in 1:n_sites]
    uniq_site_sigs = copy(site_sigs)
    stable_sort!(uniq_site_sigs)
    dedup_sorted!(uniq_site_sigs)

    # Pre-canonicalize self-conjugate G^A(u,v) -> ±G^R(v,u), G^>(u,v) -> ±G^<(v,u), etc.
    n_edges = length(edges)
    canon_in_edges = Vector{PropagatorEdge}(undef, n_edges)
    pre_flipped = Vector{Bool}(undef, n_edges)
    s1 = Int8(1)
    @inbounds for i in 1:n_edges
        ce, sgn, did_flip = _canonicalize_edge_direction_signed(edges[i])
        canon_in_edges[i] = ce
        pre_flipped[i] = did_flip
        s1 = Int8(s1 * sgn)
    end
    edge_keys = [_edge_subdivision_color_key(e) for e in canon_in_edges]
    uniq_edge_keys = copy(edge_keys)
    stable_sort!(uniq_edge_keys)
    dedup_sorted!(uniq_edge_keys)

    scratch = _canonical_order_scratch()
    builder = scratch.builder
    empty!(builder)
    @inbounds for s in 1:n_sites
        push_vertex!(builder, searchsortedfirst(uniq_site_sigs, site_sigs[s]))
    end
    @inbounds for i in 1:n_edges
        e = canon_in_edges[i]
        u = Int(e.src_site)
        v = Int(e.dst_site)
        ec = searchsortedfirst(uniq_edge_keys, edge_keys[i])
        push!(builder, (u, v, ec))
        if _is_edge_graph_undirected(e) && u != v
            push!(builder, (v, u, ec))
        end
    end

    result = canonicalize!(scratch.workspace, builder)
    perm = canonical_permutation(result)
    site_perm = Vector{Int}(undef, n_sites)
    @inbounds for rank in 1:n_sites
        site_perm[perm[rank]] = rank
    end
    best_legs, best_edges, best_topo, s2, best_skel = _apply_site_perm_signed(
        n_vertices, n_sites, legs, canon_in_edges, site_perm, skeleton, pre_flipped
    )
    return (
        FeynmanGraph(n_vertices, n_sites, best_legs, best_edges, best_skel, best_topo),
        site_perm,
        Int8(s1 * s2),
    )
end

function canonicalize_graph_signed(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
)::Tuple{FeynmanGraph,Int8}
    g, _, sgn = _canonicalize_graph_with_perm_signed(
        n_vertices, n_sites, legs, edges, skeleton
    )
    return (g, sgn)
end

function canonicalize_graph(
    n_vertices::Int,
    n_sites::Int,
    legs::Vector{ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton=EMPTY_INDEX_SKELETON,
)::FeynmanGraph
    return first(
        _canonicalize_graph_with_perm_signed(n_vertices, n_sites, legs, edges, skeleton)
    )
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
    :_,
    LineRole.Kernel,
    PropagatorComponent.Static,
    CausalDirection.NonCausal,
    true,
    true,
    true,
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
        custom_species=ta.custom_species,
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
    S::QExpr
)::Tuple{Vector{_VertexTemplate},Vector{FieldFamily{Mixed}}}
    isempty(S.terms) && return (_VertexTemplate[], FieldFamily{Mixed}[])
    templates = _VertexTemplate[]
    fams = FieldFamily{Mixed}[]
    for (mono, w) in S.terms
        isempty(mono.fields) && continue
        for (fk, c) in w.terms
            iszero(c) && continue
            # Detect two-site bilocal kernel V(x - y) or V(x, y)
            bilocal_k = nothing
            site1_coord = :_
            site2_coord = :_
            extra_ks = KernelAtom[]
            for ka in fk.kernels
                is_diff_bilocal =
                    bilocal_k === nothing &&
                    length(ka.args) == 1 &&
                    length(ka.args[1].terms) == 2 &&
                    abs(ka.args[1].terms[1].second) == Int8(1) &&
                    abs(ka.args[1].terms[2].second) == Int8(1) &&
                    ka.args[1].terms[1].second == -ka.args[1].terms[2].second
                is_twoarg_bilocal =
                    bilocal_k === nothing &&
                    length(ka.args) == 2 &&
                    is_single_coord(ka.args[1]) &&
                    is_single_coord(ka.args[2]) &&
                    coord_symbol(ka.args[1]) !== coord_symbol(ka.args[2])
                if is_diff_bilocal || is_twoarg_bilocal
                    if is_diff_bilocal
                        t1, t2 = ka.args[1].terms[1], ka.args[1].terms[2]
                        site1_coord = t1.second > 0 ? t1.first : t2.first
                        site2_coord = t1.second > 0 ? t2.first : t1.first
                    else
                        site1_coord = coord_symbol(ka.args[1])
                        site2_coord = coord_symbol(ka.args[2])
                    end
                    causal = if ka.component === KernelComponent.Retarded
                        CausalDirection.Forward
                    elseif ka.component === KernelComponent.Advanced
                        CausalDirection.Backward
                    else
                        CausalDirection.NonCausal
                    end
                    bilocal_k = PropagatorLineSpec(
                        ka.name,
                        LineRole.Kernel,
                        kernel_to_propagator_component(ka.component),
                        causal,
                        ka.symmetric && ka.component === KernelComponent.Keldysh ||
                            !ka.retarded,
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
                        custom_species=t.custom_species,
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
    next_id = 0
    if n <= 16
        @inbounds for i in 1:n
            li = legs[i]
            if li.field.family.stats === FieldStatistics.Fermionic
                # Never collapse fermionic slots (exact Grassmann position required)
                next_id += 1
                groups[i] = next_id
            else
                gid = 0
                for j in 1:(i - 1)
                    lj = legs[j]
                    if lj.field.family.stats !== FieldStatistics.Fermionic &&
                        li.site == lj.site &&
                        li.is_external == lj.is_external &&
                        li.ext_leg_id == lj.ext_leg_id &&
                        isequal(li.field, lj.field) &&
                        isequal(li.indices, lj.indices)
                        gid = groups[j]
                        break
                    end
                end
                if gid == 0
                    next_id += 1
                    gid = next_id
                end
                groups[i] = gid
            end
        end
        return groups
    end
    key_map = Dict{Tuple{UInt16,FieldSpec,Vector{SymIndex},Bool,UInt16},Int}()
    @inbounds for i in 1:n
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
            return (0, 0, equal_time_arc_survives(sf, df, c))
        end
        return (u, v, true)
    else
        if u == v
            return (0, 0, equal_time_arc_survives(sf, df, c))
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
        sf, df = if spec.role === LineRole.Disorder
            (
                FieldSpec(
                    lb.field.family,
                    lb.field.orientation,
                    UNBRANCHED_BRANCH,
                    lb.field.reg,
                    lb.field.deriv,
                    lb.field.indexed_derivs,
                ),
                FieldSpec(
                    la.field.family,
                    la.field.orientation,
                    UNBRANCHED_BRANCH,
                    la.field.reg,
                    la.field.deriv,
                    la.field.indexed_derivs,
                ),
            )
        else
            (lb.field, la.field)
        end
        return (lb.site, la.site, sf, df, lb.indices, la.indices, spec, sgn)
    else
        spec = propagator_spec(rule, la.field, lb.field, contour, basis; role=edge_role)
        sf, df = if spec.role === LineRole.Disorder
            (
                FieldSpec(
                    la.field.family,
                    la.field.orientation,
                    UNBRANCHED_BRANCH,
                    la.field.reg,
                    la.field.deriv,
                    la.field.indexed_derivs,
                ),
                FieldSpec(
                    lb.field.family,
                    lb.field.orientation,
                    UNBRANCHED_BRANCH,
                    lb.field.reg,
                    lb.field.deriv,
                    lb.field.indexed_derivs,
                ),
            )
        else
            (la.field, lb.field)
        end
        return (la.site, lb.site, sf, df, la.indices, lb.indices, spec, 1)
    end
end

function _is_edge_physical(spec::PropagatorLineSpec)::Bool
    spec.component === PropagatorComponent.Formal && return false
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

    # Separate matrix propagator edge tensors (EdgeProp) from Delta/vertex tensors
    has_edge_prop = any(t -> t.species === TensorSpecies.EdgeProp, all_ts)
    if !has_edge_prop
        # Fast path: contract all Kronecker Deltas / Pauli / SU(N) / custom tensors via Phase 1 engine!
        te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)])
        contracted = contract_tensors(te)
        return (WeightExpr(contracted), EMPTY_INDEX_SKELETON)
    end

    # Matrix/spinor path: contract all Delta tensors first (eliminating redundant internal indices
    # via substitution while keeping EdgeProp and vertex matrix tensors intact for traces/Ward)
    te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)])
    contracted = contract_tensors(te)
    # Build IndexSkeleton recording the non-trivial matrix chain
    vts = TensorAtom[t for t in vertex_tensors if t.species !== TensorSpecies.Delta]
    ets = TensorAtom[t for t in edge_tensors if t.species === TensorSpecies.EdgeProp]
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

function _meta_canonical_basis(cm::ContourMeta)::StoredContourBasis
    bkind = cm.basis_kind
    (bkind === BasisKind.Default || bkind === BasisKind.SymmetricRAK) &&
        return STORED_SYMMETRIC_RAK
    bkind === BasisKind.AsymmetricRAK && return STORED_ASYMMETRIC_RAK
    bkind === BasisKind.LarkinOvchinnikov && return STORED_LARKIN_OVCHINNIKOV
    bkind === BasisKind.MajoranaRAK && return STORED_MAJORANA_RAK
    bkind === BasisKind.ContourPM && return STORED_CONTOUR_PM
    return stored_basis(cm)
end

function _with_meta_cb(f::F, cm::ContourMeta) where {F}
    return f(stored_contour(cm), _meta_canonical_basis(cm))
end

function _with_resolved_cb(f::F, S::QExpr, contour_kw, basis_kw) where {F}
    if contour_kw !== nothing
        c = as_contour(contour_kw)
        b = if basis_kw !== nothing
            _as_stored_basis(c, as_contour_basis(basis_kw))
        else
            _meta_canonical_basis(S.contour)
        end
        return f(as_stored_contour(c), b)
    end
    c_obj = stored_contour(S.contour)
    if basis_kw !== nothing
        return f(c_obj, _as_stored_basis(c_obj, as_contour_basis(basis_kw)))
    end
    return f(c_obj, _meta_canonical_basis(S.contour))
end

@inline function _append_edge_tensors!(dst::Vector{TensorAtom}, src::Vector{TensorAtom})
    append!(dst, src)
    return dst
end
@inline function _append_edge_tensors!(dst::Vector{TensorAtom}, src)
    for t in src
        push!(dst, to_tensor_atom(t))
    end
    return dst
end

function _two_point_ext_pairs_for_action(
    fam::FieldFamily, is_amputated::Bool, S::QExpr, basis_kw, contour_kw=nothing
)::Vector{Tuple{FieldAtom,FieldAtom}}
    c_norm = contour_kw === nothing ? nothing : as_contour(contour_kw)
    c_for_b = c_norm !== nothing ? as_stored_contour(c_norm) : stored_contour(S.contour)
    b = if basis_kw !== nothing
        _as_stored_basis(c_for_b, as_contour_basis(basis_kw))
    else
        _meta_canonical_basis(S.contour)
    end
    has_mat =
        S.contour.has_imaginary ||
        (c_norm !== nothing && any(br -> is_imaginary(c_norm, br), branches(c_norm)))
    return _two_point_rotated_ext_pairs(fam, is_amputated, b, has_mat)
end

const _DiagramRepArg = Union{
    Type{MomentumRep},
    Type{CoordinateRep},
    Type{<:WignerRep},
    MomentumRep,
    CoordinateRep,
    WignerRep,
}

@inline _validate_rep_arg(::_DiagramRepArg)::Nothing = nothing

@inline function _finalize_diagram_rep(
    coord_expr::DiagramExpr{CoordinateRep,Role}, ::Union{Type{MomentumRep},MomentumRep}
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    return fourier_transform(coord_expr)
end
@inline function _finalize_diagram_rep(
    coord_expr::DiagramExpr{CoordinateRep,Role}, ::Union{Type{CoordinateRep},CoordinateRep}
)::DiagramExpr{CoordinateRep,Role} where {Role<:AbstractDiagramRole}
    return coord_expr
end
@inline function _finalize_diagram_rep(
    coord_expr::DiagramExpr{CoordinateRep,Role}, ::Union{Type{WignerRep{O}},WignerRep{O}}
)::DiagramExpr{WignerRep{O},Role} where {O,Role<:AbstractDiagramRole}
    return wigner_transform(fourier_transform(coord_expr); gradient_order=Val(O))
end
@inline function _finalize_diagram_rep(
    coord_expr::DiagramExpr{CoordinateRep,Role}, ::Type{WignerRep}
)::DiagramExpr{WignerRep{0},Role} where {Role<:AbstractDiagramRole}
    return wigner_transform(fourier_transform(coord_expr); gradient_order=Val(0))
end

function _cartesian_ext_ops(
    parsed_ops::Vector{Vector{_ExternalOpSite}}
)::Vector{Vector{_ExternalOpSite}}
    n = length(parsed_ops)
    n == 0 && return Vector{_ExternalOpSite}[_ExternalOpSite[]]
    for v in parsed_ops
        isempty(v) && return Vector{_ExternalOpSite}[]
    end
    out = Vector{_ExternalOpSite}[]
    choice = ones(Int, n)
    while true
        row = Vector{_ExternalOpSite}(undef, n)
        @inbounds for i in 1:n
            row[i] = parsed_ops[i][choice[i]]
        end
        push!(out, row)
        pos = n
        while pos >= 1
            choice[pos] += 1
            if choice[pos] <= length(parsed_ops[pos])
                break
            end
            choice[pos] = 1
            pos -= 1
        end
        pos == 0 && break
    end
    return out
end

@inline _role_type(::Type{R}) where {R<:AbstractDiagramRole} = R
@inline _role_type(::R) where {R<:AbstractDiagramRole} = R

function _correlator_impl(
    ::Type{RoleT},
    S::QExpr,
    ops,
    order::Union{Int,AbstractUnitRange{Int}},
    connected::Bool,
    amputated::Bool,
    onepi::IrreducibleLines,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour,
    basis,
    representation::_DiagramRepArg,
) where {RoleT<:AbstractDiagramRole}
    _validate_rep_arg(representation)
    orders = order isa Int ? (order:order) : UnitRange{Int}(first(order), last(order))
    coord_expr = _with_resolved_cb(S, contour, basis) do c_obj, b_obj
        is_f, is_r = _infer_action_fermion_flags(S)
        cmeta = contour_meta(c_obj, b_obj; is_fermion=is_f, is_real=is_r)
        return _correlator_with_cb(
            RoleT,
            S,
            ops,
            orders,
            connected,
            amputated,
            onepi,
            twopi,
            skeleton,
            physical,
            propagators,
            c_obj,
            b_obj,
            cmeta,
        )
    end
    return _finalize_diagram_rep(coord_expr, representation)
end

"""
    correlator(S::Action, ops, order;
               connected=true, amputated=false, onepi=false, twopi=false,
               skeleton=false, physical=true, rule=contraction_rule(S),
               representation=MomentumRep, role=CorrelatorRole())

Unified general `N`-point Wick contraction engine producing a [`DiagramExpr`](@ref).

Supports:
- Arbitrary `N >= 0` external operators `ops` (empty `()` for vacuum 2PI, elementary fields,
  branch-pinned `at_branch(φ, b)`, or composite `QExpr` currents `j_μ`)
- `order::Int` or `order::AbstractUnitRange{Int}` (e.g. `1:2`)
- Multi-coupling actions `S = S_g + S_γ` preserving every coupling sector (`g^2`, `gγ`, `γ^2`)
- Two-site bilocal kernel vertices `V^{R,A,K}(x - y)`
- [`QuenchedDisorder`](@ref) static impurity lines (`ω_q = 0`, spatial `q ≠ 0`)
- Composable [`PropagatorRule`](@ref) (anomalous BEC/BCS, non-diagonal matrix propagators, mixing)
- Any external [`AbstractContour`](@ref) (e.g. [`KonstantinovPerelContour`](@ref) or custom contours).
"""
function correlator(
    S::Action,
    ops,
    order::Union{Int,AbstractUnitRange{Int}};
    connected::Bool=true,
    amputated::Bool=false,
    onepi::Bool=false,
    twopi::Bool=false,
    skeleton::Bool=false,
    physical::Bool=true,
    rule::AbstractPropagatorRule=PropagatorRule(),
    representation::_DiagramRepArg=MomentumRep,
    role::Union{Type{<:AbstractDiagramRole},AbstractDiagramRole}=CorrelatorRole(),
)
    refuse_drive(S)
    diagrams = _correlator_impl(
        _role_type(role),
        S.S_int,
        ops,
        order,
        connected,
        amputated,
        IrreducibleLines(onepi),
        twopi,
        skeleton,
        physical,
        combine_rules(rule, S),
        nothing,
        nothing,
        representation,
    )
    return with_free_action(diagrams, S.S0)
end

# A PropagatorRule adds to the lines of S₀; any other rule replaces them.
combine_rules(rule::PropagatorRule, S::Action) = rule | contraction_rule(S)
combine_rules(rule::AbstractPropagatorRule, ::Action) = rule

"""Diagram verbs do not drop linear terms: shift the field to its background first."""
function refuse_drive(S::Action)::Nothing
    (S.is_shifted || iszero(S.S_lin)) && return nothing
    return throw(
        ArgumentError(
            "the action has linear (drive) terms $(S.S_lin); shift the field to its background first: shift(S, ψ => φ)",
        ),
    )
end

function multinomial_coeff(exponents::Vector{Int})::Int
    s = 0
    res = 1
    @inbounds for k in exponents
        k == 0 && continue
        s += k
        res *= binomial(s, k)
    end
    return res
end

function _correlator_with_cb(
    ::Type{RoleT},
    S::QExpr,
    ops,
    order::Union{Int,AbstractUnitRange{Int}},
    connected::Bool,
    amputated::Bool,
    onepi::IrreducibleLines,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    c_obj::AbstractContour,
    b_obj::AbstractContourBasis,
    cmeta::ContourMeta,
)::DiagramExpr{CoordinateRep,RoleT} where {RoleT<:AbstractDiagramRole}

    # Parse vertex templates from S
    templates, fams = _extract_vertex_templates(S)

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

    # Cartesian product over composite external operator terms (zero splatting)
    ext_combos = _cartesian_ext_ops(parsed_ops)

    edge_role = (twopi || skeleton) ? LineRole.Full : LineRole.Bare
    orders = order isa Int ? (order:order) : order

    coord_acc = Dict{DiagramKey{CoordinateRep},WeightExpr}()

    role_flag = if RoleT <: PropagatorRole
        UInt8(1)
    elseif RoleT <: SelfEnergyRole
        UInt8(2)
    elseif RoleT <: VertexRole
        UInt8(3)
    elseif RoleT <: EffectiveActionRole
        UInt8(4)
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
            mult = multinomial_coeff(exponents)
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

    return DiagramExpr{CoordinateRep,RoleT}(
        coord_acc, physical, fams, cmeta, EMPTY_RESUMMED, NO_FREE_ACTION
    )
end

struct KeldyshCausalRule
    pair_causal::Matrix{Int8}
end

@inline function causal_reaches(
    edges::AbstractVector{ColoredPortEdge},
    pair_causal::Matrix{Int8},
    start::Int,
    target::Int,
)::Bool
    reached = UInt128(1) << (start - 1)
    target_bit = UInt128(1) << (target - 1)
    m = length(edges) - 1
    @inbounds while true
        changed = false
        for i in 1:m
            e = edges[i]
            d = pair_causal[e.source_port_color, e.target_port_color]
            d == Int8(0) && continue
            eu = e.source
            ev = e.target
            eu == ev && continue
            s, t = d == Int8(1) ? (eu, ev) : (ev, eu)
            if !iszero(reached & (UInt128(1) << (s - 1)))
                tbit = UInt128(1) << (t - 1)
                if iszero(reached & tbit)
                    !iszero(tbit & target_bit) && return true
                    reached |= tbit
                    changed = true
                end
            end
        end
        changed || return false
    end
end

function keep(
    rule::KeldyshCausalRule, state::UndirectedPortState, edge::ColoredPortEdge
)::Bool
    d = @inbounds rule.pair_causal[edge.source_port_color, edge.target_port_color]
    d == Int8(0) && return true
    u = edge.source
    v = edge.target
    u == v && return true
    src, dst = d == Int8(1) ? (u, v) : (v, u)
    return !causal_reaches(port_edges(state), rule.pair_causal, dst, src)
end

@inline function port_field_less(a::FieldSpec, b::FieldSpec)::Bool
    oa = a.orientation === Orientation.Unbarred ? 0 : 1
    ob = b.orientation === Orientation.Unbarred ? 0 : 1
    oa != ob && return oa < ob
    return isless(a, b)
end

@inline function strip_disorder_branch(f::FieldSpec, spec::PropagatorLineSpec)::FieldSpec
    spec.role === LineRole.Disorder || return f
    return FieldSpec(
        f.family, f.orientation, UNBRANCHED_BRANCH, f.reg, f.deriv, f.indexed_derivs
    )
end

@inline function bigint_to_coeff(x::BigInt)::Coeff
    return Coeff(Int64(x))
end

function vertex_symmetry_order(template_idxs::Vector{Int})::Int
    n = length(template_idxs)
    n <= 1 && return 1
    sym = 1
    run = 1
    @inbounds for i in 2:n
        if template_idxs[i] == template_idxs[i - 1]
            run += 1
            sym *= run
        else
            run = 1
        end
    end
    return sym
end

function should_use_gc_wick(
    gc_mode::Int,
    template_idxs::Vector{Int},
    chosen::Vector{_VertexTemplate},
    twopi::Bool,
    n_ext::Int,
)::Bool
    gc_mode == -1 && return false
    gc_mode == 1 && return true
    s_vert = vertex_symmetry_order(template_idxs)
    twopi && n_ext == 0 && length(chosen) >= 3 && s_vert >= 4 && return true
    s_vert < 6 && return false
    has_fermions = false
    seen = FieldSpec[]
    for vt in chosen
        for sl in vt.slots
            sl.field.family.stats === FieldStatistics.Fermionic && (has_fermions = true)
            sl.field in seen || push!(seen, sl.field)
        end
    end
    if !has_fermions
        return length(seen) <= 2 || s_vert >= 24
    end
    return s_vert >= 48
end

function ports_count_feasible(
    ports::Matrix{Int}, allowed::BitArray{4}, loops::BitArray{3}
)::Bool
    n, np = size(ports)
    num_colors = size(allowed, 1)
    totals = zeros(Int, np)
    @inbounds for p in 1:np, v in 1:n
        totals[p] += ports[v, p]
    end
    @inbounds for p1 in 1:np
        need = totals[p1]
        need == 0 && continue
        avail = 0
        for p2 in 1:np
            t2 = totals[p2]
            t2 == 0 && continue
            compat = false
            for c1 in 1:num_colors
                if loops[c1, p1, p2]
                    compat = true
                    break
                end
                for c2 in 1:num_colors
                    if allowed[c1, p1, c2, p2]
                        compat = true
                        break
                    end
                end
                compat && break
            end
            compat && (avail += t2)
        end
        avail < need && return false
    end
    return true
end

function can_use_gc_wick(
    O::Int,
    fixed_edges::Vector{PropagatorEdge},
    all_tensors::Vector{TensorAtom},
    bulk_legs::Vector{_WickLeg},
    ext_ops::Vector{_ExternalOpSite},
)::Bool
    O >= 1 || return false
    isempty(fixed_edges) || return false
    isempty(all_tensors) || return false
    length(ext_ops) + O <= 128 || return false
    @inbounds for bl in bulk_legs
        isempty(bl.indices) || return false
    end
    @inbounds for eo in ext_ops
        for sl in eo.slots
            isempty(sl.indices) || return false
        end
    end
    return true
end

function accumulate_gc_wick!(
    acc::Dict{DiagramKey{CoordinateRep},WeightExpr},
    chosen::Vector{_VertexTemplate},
    template_idxs::Vector{Int},
    ext_ops::Vector{_ExternalOpSite},
    O::Int,
    base_coeff::Coeff,
    all_cfields::Vector{CFieldAtom},
    all_kernels::Vector{KernelAtom},
    all_mom::MomentumMonomial,
    connected::Bool,
    is_amputated::Bool,
    onepi::IrreducibleLines,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
    role_flag::UInt8,
)::Bool
    n_ext = length(ext_ops)
    n_bulk_legs = 0
    @inbounds for vt in chosen
        n_bulk_legs += length(vt.slots)
    end
    if is_amputated
        (n_bulk_legs < n_ext || isodd(n_bulk_legs - n_ext)) && return true
        n_int_pairs = (n_bulk_legs - n_ext) ÷ 2
    else
        total_half = n_bulk_legs
        @inbounds for eo in ext_ops
            total_half += length(eo.slots)
        end
        (isodd(total_half) || total_half == 0) && return true
        n_int_pairs = total_half ÷ 2
    end

    # Collect unique real FieldSpecs and sort Unbarred before Barred so normal
    # contractions have p1 < p2 in canonical Unbarred -> Barred orientation.
    real_fields = FieldSpec[]
    if !is_amputated
        for eo in ext_ops
            for sl in eo.slots
                sl.field in real_fields || push!(real_fields, sl.field)
            end
        end
    end
    for vt in chosen
        for sl in vt.slots
            sl.field in real_fields || push!(real_fields, sl.field)
        end
    end
    sort!(real_fields; lt=port_field_less)

    n_dummy = is_amputated ? n_ext : 0
    n_real = length(real_fields)
    np = n_dummy + n_real
    field_to_port = Dict{FieldSpec,Int}()
    sizehint!(field_to_port, n_real)
    for (i, fs) in enumerate(real_fields)
        field_to_port[fs] = n_dummy + i
    end

    # Remap vertex colors contiguously: external vertices get 1..n_ext,
    # bulk vertices are grouped by template index in template_idxs.
    n_verts_gc = n_ext + O
    vcolors = Vector{Int}(undef, n_verts_gc)
    for m in 1:n_ext
        vcolors[m] = m
    end
    bulk_color_map = Dict{Int,Int}()
    next_color = n_ext
    for v in 1:O
        ti = template_idxs[v]
        c = get(bulk_color_map, ti, 0)
        if c == 0
            next_color += 1
            bulk_color_map[ti] = next_color
            c = next_color
        end
        vcolors[n_ext + v] = c
    end
    num_vcolors = next_color

    # Build vertex x port-color count matrix and check for fermionic slots.
    ports = zeros(Int, n_verts_gc, np)
    has_fermions = false
    if is_amputated
        for m in 1:n_ext
            ports[m, m] = 1
            if ext_ops[m].slots[1].field.family.stats === FieldStatistics.Fermionic
                has_fermions = true
            end
        end
    else
        for m in 1:n_ext
            for sl in ext_ops[m].slots
                pc = field_to_port[sl.field]
                ports[m, pc] += 1
                if sl.field.family.stats === FieldStatistics.Fermionic
                    has_fermions = true
                end
            end
        end
    end
    for v in 1:O
        for sl in chosen[v].slots
            pc = field_to_port[sl.field]
            ports[n_ext + v, pc] += 1
            if sl.field.family.stats === FieldStatistics.Fermionic
                has_fermions = true
            end
        end
    end

    # Build admissibility matrices, precomputed propagator specs, and causal direction table.
    allowed = falses(num_vcolors, np, num_vcolors, np)
    loops = falses(num_vcolors, np, np)
    pair_causal = zeros(Int8, np, np)
    pair_spec = Matrix{PropagatorLineSpec}(undef, np, np)
    pair_sf = Matrix{FieldSpec}(undef, np, np)
    pair_df = Matrix{FieldSpec}(undef, np, np)
    has_causal = false

    for i1 in 1:n_real
        p1 = n_dummy + i1
        f1 = real_fields[i1]
        for i2 in i1:n_real
            p2 = n_dummy + i2
            f2 = real_fields[i2]
            can_contract(propagators, f1, f2) || continue
            spec = propagator_spec(propagators, f1, f2, contour, basis; role=edge_role)
            if physical && !_is_edge_physical(spec)
                continue
            end
            sf = strip_disorder_branch(f1, spec)
            df = strip_disorder_branch(f2, spec)
            if p1 == p2
                probe = PropagatorEdge(UInt16(1), UInt16(2), sf, df, spec, UInt16(0))
                # Anomalous complex F^K is directed in KC's DiagramIR; fall back to direct matcher.
                _is_edge_graph_undirected(probe) || return false
            end
            pair_spec[p1, p2] = spec
            pair_sf[p1, p2] = sf
            pair_df[p1, p2] = df

            dir = if spec.causal === CausalDirection.Forward
                has_causal = true
                Int8(1)
            elseif spec.causal === CausalDirection.Backward
                has_causal = true
                Int8(-1)
            else
                Int8(0)
            end
            pair_causal[p1, p2] = dir
            pair_causal[p2, p1] = dir

            c_start = is_amputated ? (n_ext + 1) : 1
            for c1 in c_start:num_vcolors, c2 in c_start:num_vcolors
                allowed[c1, p1, c2, p2] = true
                allowed[c2, p2, c1, p1] = true
            end

            loop_ok =
                !physical || dir == Int8(0) || equal_time_arc_survives(f1, f2, spec.causal)
            if loop_ok
                for c in c_start:num_vcolors
                    if !is_amputated && connected && O > 0 && c <= n_ext
                        continue
                    end
                    loops[c, p1, p2] = true
                    loops[c, p2, p1] = true
                end
            end
        end
    end

    # Amputated mode: wire each dummy boundary vertex m (port color m) to matching bulk ports.
    if is_amputated
        for m in 1:n_ext
            ef = ext_ops[m].slots[1].field
            matched_any = false
            for i_b in 1:n_real
                bf = real_fields[i_b]
                if isequal(bf.family, ef.family) &&
                    bf.orientation === ef.orientation &&
                    isequal(bf.branch, ef.branch)
                    pb = n_dummy + i_b
                    matched_any = true
                    for cb in (n_ext + 1):num_vcolors
                        allowed[m, m, cb, pb] = true
                        allowed[cb, pb, m, m] = true
                    end
                end
            end
            matched_any || return true
        end
    end

    # Fast O(np) global port-count feasibility check (eliminates impossible branch sectors).
    ports_count_feasible(ports, allowed, loops) || return true

    # Build signed port ordering in exact Grassmann slot order when fermions are present.
    signed_ports = NTuple{2,Int}[]
    n_ferm_ext = 0
    if has_fermions
        if is_amputated
            for m in 1:n_ext
                if ext_ops[m].slots[1].field.family.stats === FieldStatistics.Fermionic
                    push!(signed_ports, (m, m))
                    n_ferm_ext += 1
                end
            end
        else
            for m in 1:n_ext
                for sl in ext_ops[m].slots
                    if sl.field.family.stats === FieldStatistics.Fermionic
                        push!(signed_ports, (m, field_to_port[sl.field]))
                    end
                end
            end
        end
        for v in 1:O
            for sl in chosen[v].slots
                if sl.field.family.stats === FieldStatistics.Fermionic
                    push!(signed_ports, (n_ext + v, field_to_port[sl.field]))
                end
            end
        end
    end
    ext_dummy_sign = is_amputated && isodd(div(n_ferm_ext * (n_ferm_ext - 1), 2)) ? -1 : 1

    # Structural connectivity constraints enforced in-flight inside GC edge_ccp.
    min_ec = if twopi || (onepi.active && onepi.every_field && skeleton)
        3
    elseif onepi.active && onepi.every_field
        2
    else
        0
    end
    conn = (connected || min_ec > 0) ? Connected : AnyConnectivity
    constraints = GraphConstraints(; connectivity=conn, min_edge_connectivity=min_ec)
    boundary_verts = is_amputated ? collect(1:n_ext) : Int[]

    problem = UndirectedPortMatching(ports, vcolors, allowed, loops)
    use_causal_prune = physical && has_causal
    transport = if has_fermions
        signs = PfaffianSigns(signed_ports)
        if use_causal_prune
            PrunedPfaffianSigns(signs, KeldyshCausalRule(pair_causal))
        else
            signs
        end
    else
        if use_causal_prune
            PrunedMultiplicities(KeldyshCausalRule(pair_causal))
        else
            Multiplicities()
        end
    end

    phase = if is_amputated
        amp_pref = if role_flag == UInt8(3)
            Coeff(ComplexRationals(0, -1))
        else
            Coeff(ComplexRationals(0, 1))
        end
        amp_pref * Coeff(ComplexRationals(0, 1)^n_int_pairs)
    else
        role_phase = role_flag == UInt8(1) ? Coeff(ComplexRationals(0, -1)) : one(Coeff)
        role_phase * Coeff(ComplexRationals(0, 1)^n_int_pairs)
    end
    coeff_pref = base_coeff * phase
    base_fk = FactorKey(all_cfields, all_kernels, TensorAtom[], all_mom)
    n_sites_out = is_amputated ? O : n_verts_gc
    n_verts_out = O
    need_leaf_skeleton = skeleton && min_ec < 3
    site_classes = collect(1:n_sites_out)

    fixed_ext_legs = if is_amputated
        ExternalLeg[]
    else
        ExternalLeg[
            ExternalLeg(eo.leg_id, UInt16(m), eo.slots[1].field, EMPTY_SYM_INDICES) for
            (m, eo) in enumerate(ext_ops)
        ]
    end

    foreach_graph(problem, constraints; transport, boundary_vertices=boundary_verts) do res
        w_gc = res.weight
        iszero(w_gc) && return nothing
        pedges = res.port_edges
        edges_vec = Vector{PropagatorEdge}(undef, n_int_pairs)
        ext_legs = is_amputated ? Vector{ExternalLeg}(undef, n_ext) : fixed_ext_legs
        ei = 0
        n_dis = 0
        @inbounds for pe in pedges
            p1 = pe.source_port_color
            p2 = pe.target_port_color
            if is_amputated && p1 <= n_dummy
                bulk_site = UInt16(pe.target - n_ext)
                bf = real_fields[p2 - n_dummy]
                ext_legs[p1] = ExternalLeg(UInt16(p1), bulk_site, bf, EMPTY_SYM_INDICES)
            else
                ei += 1
                u_site = UInt16(is_amputated ? (pe.source - n_ext) : pe.source)
                v_site = UInt16(is_amputated ? (pe.target - n_ext) : pe.target)
                pspec = pair_spec[p1, p2]
                pspec.role === LineRole.Disorder && (n_dis += 1)
                edges_vec[ei] = PropagatorEdge(
                    u_site,
                    v_site,
                    pair_sf[p1, p2],
                    pair_df[p1, p2],
                    pspec,
                    UInt16(ei),
                    EMPTY_SYM_INDICES,
                )
            end
        end

        if onepi.active &&
            !onepi.every_field &&
            !_is_graph_onepi(n_sites_out, ext_legs, edges_vec, onepi)
            return nothing
        end
        if need_leaf_skeleton &&
            !is_skeleton(FeynmanGraph(n_verts_out, n_sites_out, ext_legs, edges_vec))
            return nothing
        end

        arc_sign = if physical
            canonicalize_equal_time_arcs!(edges_vec, site_classes)
        else
            1
        end
        g, canon_sgn = canonicalize_graph_signed(
            n_verts_out, n_sites_out, ext_legs, edges_vec, EMPTY_INDEX_SKELETON
        )
        total_sgn = ext_dummy_sign * Int(canon_sgn) * arc_sign
        signed_mult = total_sgn < 0 ? -w_gc : w_gc
        # Static quenched disorder contractions ⟨V_imp V_imp⟩ = D_imp carry no dynamical i.
        eff_pref =
            n_dis == 0 ? coeff_pref : coeff_pref * Coeff(ComplexRationals(0, -1)^n_dis)
        full_w = WeightExpr(base_fk, eff_pref * bigint_to_coeff(signed_mult))
        iszero(full_w) && return nothing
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
        return nothing
    end
    return true
end

function _accumulate_order_correlator!(
    acc::Dict{DiagramKey{CoordinateRep},WeightExpr},
    chosen::Vector{_VertexTemplate},
    idxs::Vector{Int},
    ext_combos,
    O::Int,
    order_pref::Coeff,
    connected::Bool,
    amputated::Bool,
    onepi::IrreducibleLines,
    twopi::Bool,
    skeleton::Bool,
    physical::Bool,
    propagators::AbstractPropagatorRule,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    edge_role::LineRole.T,
    role_flag::UInt8=UInt8(0),
    gc_mode::Int=0,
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
            # Only the family matters: slot and derivatives belong to the vertex legs.
            dummy_f = FieldSpec(
                vt.slots[1].field.family, Orientation.Unbarred, UNBRANCHED_BRANCH
            )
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
            scoped_field = if isempty(sl.field.indexed_derivs)
                sl.field
            else
                FieldSpec(
                    sl.field.family,
                    sl.field.orientation,
                    sl.field.branch,
                    sl.field.reg,
                    sl.field.deriv,
                    SymIndex[_scope_symindex(i, v) for i in sl.field.indexed_derivs],
                )
            end
            push!(
                bulk_legs, _WickLeg(UInt16(s), scoped_field, scoped_idxs, false, UInt16(0))
            )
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
            if should_use_gc_wick(gc_mode, idxs, chosen, twopi, length(ext_ops)) &&
                can_use_gc_wick(O, fixed_edges, all_tensors, bulk_legs, ext_ops) &&
                accumulate_gc_wick!(
                    acc,
                    chosen,
                    idxs,
                    ext_ops,
                    O,
                    ext_coeff,
                    all_cfields,
                    all_kernels,
                    all_mom,
                    connected,
                    true,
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
        if should_use_gc_wick(gc_mode, idxs, chosen, twopi, length(ext_ops)) &&
            can_use_gc_wick(O, fixed_edges, all_tensors, bulk_legs, ext_ops) &&
            accumulate_gc_wick!(
                acc,
                chosen,
                idxs,
                ext_ops,
                O,
                ext_coeff,
                all_cfields,
                all_kernels,
                all_mom,
                connected,
                false,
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
                diag_edge_atoms = TensorAtom[]
                keep_diag_skeleton = (role_flag == UInt8(4))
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
                    edge_spaces = if isempty(si)
                        EMPTY_SYM_INDICES
                    else
                        SymIndex[
                            SymIndex(Symbol(:_s, r), si[r].space, UInt16(0)) for
                            r in eachindex(si)
                        ]
                    end
                    push!(
                        edges_vec, PropagatorEdge(src, dst, sf, df, spec, eid, edge_spaces)
                    )
                    et = edge_index_tensor(propagators, sf, df, si, di, eid)
                    _append_edge_tensors!(edge_tensors, et)
                    if keep_diag_skeleton && !isempty(si)
                        if spec.is_index_diagonal
                            for r in eachindex(si)
                                is_mink =
                                    si[r].space.metric ===
                                    MetricKind.MinkowskiMostlyMinus ||
                                    si[r].space.metric === MetricKind.MinkowskiMostlyPlus
                                push!(
                                    diag_edge_atoms,
                                    TensorAtom(
                                        TensorSpecies.DiagEdge,
                                        is_mink ? :η : :δ,
                                        SymIndex[si[r], di[r]];
                                        edge_id=eid,
                                    ),
                                )
                            end
                        else
                            for t in et
                                t.species === TensorSpecies.EdgeProp &&
                                    push!(diag_edge_atoms, t)
                            end
                        end
                    end
                end

                if physical && !prune_causal && _has_causal_cycle(n_sites, edges_vec)
                    return nothing
                end
                if connected && !_is_graph_connected(n_sites, edges_vec)
                    return nothing
                end
                if onepi.active &&
                    !_is_graph_onepi(n_sites, ext_graph_legs, edges_vec, onepi)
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
                if physical
                    gsign *= canonicalize_equal_time_arcs!(edges_vec, eq_class)
                end
                t_weight, skel = if keep_diag_skeleton && !isempty(diag_edge_atoms)
                    (
                        one(WeightExpr),
                        IndexSkeleton(copy(all_tensors), diag_edge_atoms, SymIndex[]),
                    )
                else
                    _contract_site_tensors(all_tensors, edge_tensors)
                end
                iszero(t_weight) && return nothing

                base_fk = FactorKey(all_cfields, all_kernels, TensorAtom[], all_mom)
                n_dis = count(e -> e.spec.role === LineRole.Disorder, edges_vec)
                eff_prop_phase = if n_dis == 0
                    prop_phase
                else
                    prop_phase * Coeff(ComplexRationals(0, -1)^n_dis)
                end
                base_w = WeightExpr(
                    base_fk, ext_coeff * eff_prop_phase * Coeff(gsign * mult)
                )
                full_w = base_w * t_weight
                iszero(full_w) && return nothing

                g, canon_sgn = canonicalize_graph_signed(
                    n_verts, n_sites, ext_graph_legs, edges_vec, skel
                )
                signed_w = canon_sgn == Int8(1) ? full_w : -full_w
                dk = DiagramKey{CoordinateRep}(g)
                if haskey(acc, dk)
                    merged = acc[dk] + signed_w
                    if iszero(merged)
                        delete!(acc, dk)
                    else
                        acc[dk] = merged
                    end
                else
                    acc[dk] = signed_w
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
    onepi::IrreducibleLines,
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
    onepi::IrreducibleLines,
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
                _append_edge_tensors!(
                    edge_tensors, edge_index_tensor(propagators, sf, df, si, di, eid)
                )
            end

            if physical && !prune_causal && _has_causal_cycle(n_sites, edges_vec)
                return nothing
            end
            if connected && !_is_graph_connected(n_sites, edges_vec)
                return nothing
            end
            if onepi.active && !_is_graph_onepi(n_sites, ext_graph_legs, edges_vec, onepi)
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
            if physical
                gsign *= canonicalize_equal_time_arcs!(edges_vec, eq_class)
            end
            t_weight, skel = _contract_site_tensors(all_tensors, edge_tensors)
            iszero(t_weight) && return nothing

            base_fk = FactorKey(all_cfields, all_kernels, TensorAtom[], all_mom)
            n_dis = count(e -> e.spec.role === LineRole.Disorder, edges_vec)
            eff_amp_phase = if n_dis == 0
                amp_phase
            else
                amp_phase * Coeff(ComplexRationals(0, -1)^n_dis)
            end
            base_w = WeightExpr(base_fk, base_coeff * eff_amp_phase * Coeff(gsign * mult))
            full_w = base_w * t_weight
            iszero(full_w) && return nothing

            g, canon_sgn = canonicalize_graph_signed(
                O, n_sites, ext_graph_legs, edges_vec, skel
            )
            signed_w = canon_sgn == Int8(1) ? full_w : -full_w
            dk = DiagramKey{CoordinateRep}(g)
            if haskey(acc, dk)
                merged = acc[dk] + signed_w
                if iszero(merged)
                    delete!(acc, dk)
                else
                    acc[dk] = merged
                end
            else
                acc[dk] = signed_w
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

function _retag_bubble_legs(
    raw_coord::DiagramExpr{CoordinateRep,SelfEnergyRole},
    leg1_spec::FieldSpec,
    leg2_spec::FieldSpec,
    phase::Coeff,
    out_fams::Vector{FieldFamily{Mixed}},
    rename_pair::Union{Nothing,Pair{FieldFamily{Mixed},FieldFamily{Mixed}}}=nothing,
)::DiagramExpr{CoordinateRep,SelfEnergyRole}
    out = Dict{DiagramKey{CoordinateRep},WeightExpr}()
    for (k, w) in raw_coord.terms
        g = k.graph
        length(g.legs) == 2 || continue
        new_legs = ExternalLeg[
            ExternalLeg(UInt16(1), g.legs[1].site, leg1_spec, EMPTY_SYM_INDICES),
            ExternalLeg(UInt16(2), g.legs[2].site, leg2_spec, EMPTY_SYM_INDICES),
        ]
        new_edges = if rename_pair === nothing
            g.edges
        else
            src_fam, dst_fam = rename_pair
            PropagatorEdge[
                PropagatorEdge(
                    e.src_site,
                    e.dst_site,
                    FieldSpec(
                        if isequal(e.src_field.family, src_fam)
                            dst_fam
                        else
                            e.src_field.family
                        end,
                        e.src_field.orientation,
                        e.src_field.branch,
                        e.src_field.reg,
                        e.src_field.deriv,
                        e.src_field.indexed_derivs,
                    ),
                    FieldSpec(
                        if isequal(e.dst_field.family, src_fam)
                            dst_fam
                        else
                            e.dst_field.family
                        end,
                        e.dst_field.orientation,
                        e.dst_field.branch,
                        e.dst_field.reg,
                        e.dst_field.deriv,
                        e.dst_field.indexed_derivs,
                    ),
                    e.spec,
                    e.edge_id,
                    e.index_spaces,
                ) for e in g.edges
            ]
        end
        ng, csgn = canonicalize_graph_signed(
            Int(g.n_vertices), Int(g.n_sites), new_legs, new_edges, g.skeleton
        )
        nk = DiagramKey{CoordinateRep}(ng)
        nw = WeightExpr(phase * Coeff(csgn)) * w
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
    return DiagramExpr{CoordinateRep,SelfEnergyRole}(
        out,
        raw_coord.is_physical,
        out_fams,
        raw_coord.contour,
        EMPTY_RESUMMED,
        NO_FREE_ACTION,
    )
end

"""
    bubble(op1, op2; channel=ChannelKind.ParticleHole, rule=PropagatorRule(),
           contour=KeldyshContour(), basis=SymmetricRAK()) -> DiagramExpr{MomentumRep, SelfEnergyRole}

Construct the 1-loop polarization (`channel=ChannelKind.ParticleHole`) or Cooper-pair
(`channel=ChannelKind.ParticleParticle`) bubble from either two composite `QExpr` operators
(e.g. currents `j_μ, j_ν`) or two `FieldFamily`s.
"""
function _is_unbranched_qexpr(e::QExpr)::Bool
    has_fields = false
    for (mono, _) in e.terms
        for fa in mono.fields
            has_fields = true
            is_unbranched(fa.branch) || return false
        end
    end
    return has_fields
end

function bubble(
    op1,
    op2;
    channel::ChannelKind.T=ChannelKind.ParticleHole,
    rule::AbstractPropagatorRule=PropagatorRule(),
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
)::DiagramExpr{MomentumRep,SelfEnergyRole}
    contour = as_contour(contour)
    basis = as_contour_basis(basis)
    (channel === ChannelKind.ParticleHole || channel === ChannelKind.ParticleParticle) ||
        throw(
            ArgumentError(
                "bubble channel must be ChannelKind.ParticleHole or ChannelKind.ParticleParticle, got $(channel)",
            ),
        )
    is_ph = channel === ChannelKind.ParticleHole
    if op1 isa Line && op2 isa Line
        return bubble(
            op1.a, op2.a; channel=channel, rule=rule, contour=contour, basis=basis
        )
    end
    chi_fam = FieldFamily{Mixed}(
        is_ph ? :Π_ph : :Π_pp,
        FieldIndices(),
        FieldStatistics.Bosonic,
        is_ph,
        is_ph ? 0 : 2,
        is_ph ? FieldKindTag.RealBoson : FieldKindTag.Boson,
    )
    if op1 isa FieldFamily && op2 isa FieldFamily
        # Same-species fermionic ParticleParticle pairing vanishes identically at a single local point
        # (ψ(x)ψ(x) = 0); construct the non-local/point-split Cooper-pair bubble via a
        # distinct fermionic copy and project both propagator lines back onto `op1`.
        same_ferm_pp = (!is_ph) && is_fermionic(op1) && isequal(op1, op2)
        eff_op2 = if same_ferm_pp
            FieldFamily{Fermion}(
                Symbol(:__pp_partner_, name(op1)),
                field_indices(op1);
                real=is_self_conjugate(op1),
                charge=field_charge(op1),
                kind=field_kind_tag(op1),
            )
        else
            op2
        end
        O1 = is_ph ? (bar(op1) * eff_op2) : (op1 * eff_op2)
        O2 = is_ph ? (bar(eff_op2) * op1) : (bar(eff_op2) * bar(op1))

        m1 = promote_family(Mixed, op1)
        m2 = promote_family(Mixed, op2)
        out_fams = isequal(m1, m2) ? FieldFamily{Mixed}[m1] : FieldFamily{Mixed}[m1, m2]
        rename_pair = same_ferm_pp ? (promote_family(Mixed, eff_op2) => m1) : nothing
        phase = Coeff(ComplexRationals(0, -1))
        leg1_orient = is_ph ? Orientation.Unbarred : Orientation.Barred

        if _is_pm_basis(basis)
            q1 = at_branch(O1, Forward)
            q2 = at_branch(O2, Forward)
            raw_coord = _correlator_impl(
                SelfEnergyRole,
                QExpr(contour_meta(contour, basis)),
                (q1, q2),
                0,
                true,
                false,
                IrreducibleLines(false),
                false,
                false,
                true,
                rule,
                contour,
                basis,
                CoordinateRep,
            )
            leg1_spec = FieldSpec(chi_fam, leg1_orient, Forward)
            leg2_spec = FieldSpec(chi_fam, Orientation.Unbarred, Forward)
            tagged = _retag_bubble_legs(
                raw_coord, leg1_spec, leg2_spec, phase, out_fams, rename_pair
            )
            return fourier_transform(tagged)
        else
            # Full physical Keldysh RAK polarization / Cooper bubble (:R, :A, :K):
            #   Π^R(1, 2) = -i ⟨O_c(1) O_q(2)⟩_conn  -> SelfEnergyRole legs (Quantum, Classical)
            #   Π^A(1, 2) = -i ⟨O_q(1) O_c(2)⟩_conn  -> SelfEnergyRole legs (Classical, Quantum)
            #   Π^K(1, 2) = -i ⟨O_c(1) O_c(2)⟩_conn  -> SelfEnergyRole legs (Quantum, Quantum)
            O1_c = keldysh_rotate(
                (at_branch(O1, Forward) + at_branch(O1, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O1_q = keldysh_rotate(
                (at_branch(O1, Forward) - at_branch(O1, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O2_c = keldysh_rotate(
                (at_branch(O2, Forward) + at_branch(O2, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O2_q = keldysh_rotate(
                (at_branch(O2, Forward) - at_branch(O2, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            comp_specs = (
                (O1_c, O2_q, ROTATED_FIRST, ROTATED_SECOND),
                (O1_q, O2_c, ROTATED_SECOND, ROTATED_FIRST),
                (O1_c, O2_c, ROTATED_FIRST, ROTATED_FIRST),
            )
            acc = zero(DiagramExpr{CoordinateRep,SelfEnergyRole})
            for (qa, qb, lb1, lb2) in comp_specs
                raw_coord = _correlator_impl(
                    SelfEnergyRole,
                    QExpr(contour_meta(contour, basis)),
                    (qa, qb),
                    0,
                    true,
                    false,
                    IrreducibleLines(false),
                    false,
                    false,
                    true,
                    rule,
                    contour,
                    basis,
                    CoordinateRep,
                )
                leg1_spec = FieldSpec(chi_fam, leg1_orient, lb1)
                leg2_spec = FieldSpec(chi_fam, Orientation.Unbarred, lb2)
                part = _retag_bubble_legs(
                    raw_coord, leg1_spec, leg2_spec, phase, out_fams, rename_pair
                )
                acc = isempty(acc) ? part : (acc + part)
            end
            return fourier_transform(acc)
        end
    end
    if op1 isa QExpr &&
        op2 isa QExpr &&
        _is_unbranched_qexpr(op1) &&
        _is_unbranched_qexpr(op2)
        phase = Coeff(ComplexRationals(0, -1))
        leg1_orient = is_ph ? Orientation.Unbarred : Orientation.Barred
        if _is_pm_basis(basis)
            q1 = at_branch(op1, Forward)
            q2 = at_branch(op2, Forward)
            raw_coord = _correlator_impl(
                SelfEnergyRole,
                QExpr(contour_meta(contour, basis)),
                (q1, q2),
                0,
                true,
                false,
                IrreducibleLines(false),
                false,
                false,
                true,
                rule,
                contour,
                basis,
                CoordinateRep,
            )
            leg1_spec = FieldSpec(chi_fam, leg1_orient, Forward)
            leg2_spec = FieldSpec(chi_fam, Orientation.Unbarred, Forward)
            tagged = _retag_bubble_legs(
                raw_coord, leg1_spec, leg2_spec, phase, copy(raw_coord.families)
            )
            return fourier_transform(tagged)
        else
            O1_c = keldysh_rotate(
                (at_branch(op1, Forward) + at_branch(op1, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O1_q = keldysh_rotate(
                (at_branch(op1, Forward) - at_branch(op1, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O2_c = keldysh_rotate(
                (at_branch(op2, Forward) + at_branch(op2, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            O2_q = keldysh_rotate(
                (at_branch(op2, Forward) - at_branch(op2, Backward)) * INV_SQRT2;
                contour,
                basis,
            )
            comp_specs = (
                (O1_c, O2_q, ROTATED_FIRST, ROTATED_SECOND),
                (O1_q, O2_c, ROTATED_SECOND, ROTATED_FIRST),
                (O1_c, O2_c, ROTATED_FIRST, ROTATED_FIRST),
            )
            acc = zero(DiagramExpr{CoordinateRep,SelfEnergyRole})
            for (qa, qb, lb1, lb2) in comp_specs
                raw_coord = _correlator_impl(
                    SelfEnergyRole,
                    QExpr(contour_meta(contour, basis)),
                    (qa, qb),
                    0,
                    true,
                    false,
                    IrreducibleLines(false),
                    false,
                    false,
                    true,
                    rule,
                    contour,
                    basis,
                    CoordinateRep,
                )
                leg1_spec = FieldSpec(chi_fam, leg1_orient, lb1)
                leg2_spec = FieldSpec(chi_fam, Orientation.Unbarred, lb2)
                part = _retag_bubble_legs(
                    raw_coord, leg1_spec, leg2_spec, phase, copy(raw_coord.families)
                )
                acc = isempty(acc) ? part : (acc + part)
            end
            return fourier_transform(acc)
        end
    end
    raw_coord = _correlator_impl(
        SelfEnergyRole,
        QExpr(contour_meta(contour, basis)),
        (op1, op2),
        0,
        true,
        false,
        IrreducibleLines(false),
        false,
        false,
        true,
        rule,
        contour,
        basis,
        CoordinateRep,
    )
    if !_is_pm_basis(basis) && (op1 isa QExpr || op2 isa QExpr)
        is_q1 = is_keldysh_causal(qexpr(op1); contour)
        is_q2 = is_keldysh_causal(qexpr(op2); contour)
        leg1_spec = FieldSpec(
            chi_fam, Orientation.Unbarred, is_q1 ? ROTATED_SECOND : ROTATED_FIRST
        )
        leg2_spec = FieldSpec(
            chi_fam, Orientation.Unbarred, is_q2 ? ROTATED_SECOND : ROTATED_FIRST
        )
        tagged = _retag_bubble_legs(
            raw_coord, leg1_spec, leg2_spec, one(Coeff), copy(raw_coord.families)
        )
        return fourier_transform(tagged)
    end
    return fourier_transform(raw_coord)
end

#########################
#  Role-Aware Covariant / Contravariant `change_basis` on DiagramExpr
#########################

function _infer_families_fermion_flags(fams::Vector{FieldFamily{Mixed}})::Tuple{Bool,Bool}
    has_boson = false
    has_fermion = false
    all_real = true
    any_dyn = false
    for fam in fams
        fam.kind === FieldKindTag.QuenchedDisorder && continue
        any_dyn = true
        if fam.stats === FieldStatistics.Fermionic
            has_fermion = true
        else
            has_boson = true
        end
        fam.self_conjugate || (all_real = false)
    end
    !any_dyn && return (false, false)
    if has_fermion && !has_boson
        return (true, all_real)
    elseif has_boson && !has_fermion
        return (false, all_real)
    else
        return (false, false)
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
    U_src = _as_mat2(
        if is_barred
            barred_rotation_matrix(contour, src_basis, is_fermion, is_real)
        else
            unbarred_rotation_matrix(contour, src_basis, is_fermion, is_real)
        end,
    )
    U_dst = _as_mat2(
        if is_barred
            barred_rotation_matrix(contour, dst_basis, is_fermion, is_real)
        else
            unbarred_rotation_matrix(contour, dst_basis, is_fermion, is_real)
        end,
    )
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
    if _is_pm_basis(dst_basis)
        return BranchId(BranchKind.Contour, fold, idx == 1 ? Int8(1) : Int8(-1))
    end
    return BranchId(BranchKind.Rotated, fold, Int8(idx))
end

@inline function _edge_causal_arc(e::PropagatorEdge)::Tuple{Int,Int,Bool}
    c = e.spec.causal
    c === CausalDirection.NonCausal && return (0, 0, true)
    u = Int(e.src_site)
    v = Int(e.dst_site)
    if c === CausalDirection.Forward
        if u == v
            return (0, 0, equal_time_arc_survives(e.src_field, e.dst_field, c))
        end
        return (u, v, true)
    else
        if u == v
            return (0, 0, equal_time_arc_survives(e.src_field, e.dst_field, c))
        end
        return (v, u, true)
    end
end

function _walk_edge_choices!(
    coord_acc::Dict{FeynmanGraph,WeightExpr},
    g::FeynmanGraph,
    w::WeightExpr,
    new_legs::Vector{ExternalLeg},
    edge_choices::Vector{Vector{Tuple{PropagatorEdge,Coeff}}},
    new_edges::Vector{PropagatorEdge},
    adj::Vector{UInt128},
    prune_rotated_physical::Bool,
    use_bitmask::Bool,
    ei::Int,
    n_edges::Int,
    c_acc::Coeff,
)::Nothing
    if ei > n_edges
        if prune_rotated_physical &&
            !use_bitmask &&
            _has_causal_cycle(Int(g.n_sites), new_edges)
            return nothing
        end
        edges = prune_rotated_physical ? copy(new_edges) : new_edges
        arc_sign = if prune_rotated_physical
            canonicalize_equal_time_arcs!(edges, _equal_time_classes(Int(g.n_sites), edges))
        else
            1
        end
        ng, csgn = canonicalize_graph_signed(
            Int(g.n_vertices), Int(g.n_sites), new_legs, edges, g.skeleton
        )
        nw = WeightExpr(arc_sign * Int(csgn) == 1 ? c_acc : -c_acc) * w
        if haskey(coord_acc, ng)
            merged = coord_acc[ng] + nw
            if iszero(merged)
                delete!(coord_acc, ng)
            else
                coord_acc[ng] = merged
            end
        else
            coord_acc[ng] = nw
        end
        return nothing
    end
    opts = edge_choices[ei]
    for (ne, cv) in opts
        c_next = c_acc * cv
        iszero(c_next) && continue
        if prune_rotated_physical && use_bitmask
            cu, cv_site, ok = _edge_causal_arc(ne)
            ok || continue
            if cu != 0
                _bitmask_reaches(adj, cv_site, cu) && continue
                old_adj = adj[cu]
                adj[cu] = old_adj | (UInt128(1) << (cv_site - 1))
                new_edges[ei] = ne
                _walk_edge_choices!(
                    coord_acc,
                    g,
                    w,
                    new_legs,
                    edge_choices,
                    new_edges,
                    adj,
                    prune_rotated_physical,
                    use_bitmask,
                    ei + 1,
                    n_edges,
                    c_next,
                )
                adj[cu] = old_adj
            else
                new_edges[ei] = ne
                _walk_edge_choices!(
                    coord_acc,
                    g,
                    w,
                    new_legs,
                    edge_choices,
                    new_edges,
                    adj,
                    prune_rotated_physical,
                    use_bitmask,
                    ei + 1,
                    n_edges,
                    c_next,
                )
            end
        else
            new_edges[ei] = ne
            _walk_edge_choices!(
                coord_acc,
                g,
                w,
                new_legs,
                edge_choices,
                new_edges,
                adj,
                prune_rotated_physical,
                use_bitmask,
                ei + 1,
                n_edges,
                c_next,
            )
        end
    end
    return nothing
end

function _walk_leg_choices!(
    coord_acc::Dict{FeynmanGraph,WeightExpr},
    g::FeynmanGraph,
    w::WeightExpr,
    leg_choices::Vector{Vector{Tuple{BranchId,Coeff}}},
    edge_choices::Vector{Vector{Tuple{PropagatorEdge,Coeff}}},
    new_legs::Vector{ExternalLeg},
    new_edges::Vector{PropagatorEdge},
    adj::Vector{UInt128},
    prune_rotated_physical::Bool,
    use_bitmask::Bool,
    is_se_role::Bool,
    li::Int,
    n_legs::Int,
    n_edges::Int,
    c_leg::Coeff,
)::Nothing
    if li > n_legs
        if prune_rotated_physical &&
            is_se_role &&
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
            ) === PropagatorComponent.Formal
            return nothing
        end
        _walk_edge_choices!(
            coord_acc,
            g,
            w,
            new_legs,
            edge_choices,
            new_edges,
            adj,
            prune_rotated_physical,
            use_bitmask,
            1,
            n_edges,
            c_leg,
        )
        return nothing
    end
    ol = g.legs[li]
    for (nb, cv) in leg_choices[li]
        c_next = c_leg * cv
        iszero(c_next) && continue
        nf = FieldSpec(
            ol.field.family,
            ol.field.orientation,
            nb,
            ol.field.reg,
            ol.field.deriv,
            ol.field.indexed_derivs,
        )
        new_legs[li] = ExternalLeg(ol.leg_id, ol.site, nf, ol.indices)
        _walk_leg_choices!(
            coord_acc,
            g,
            w,
            leg_choices,
            edge_choices,
            new_legs,
            new_edges,
            adj,
            prune_rotated_physical,
            use_bitmask,
            is_se_role,
            li + 1,
            n_legs,
            n_edges,
            c_next,
        )
    end
    return nothing
end

function _rotate_graph_to_basis!(
    coord_acc::Dict{FeynmanGraph,WeightExpr},
    g::FeynmanGraph,
    w::WeightExpr,
    c_obj::AbstractContour,
    src_basis::AbstractContourBasis,
    dst_basis::AbstractContourBasis,
    contravariant::Bool,
    is_physical::Bool,
    is_se_role::Bool,
)::Nothing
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
        isempty(opts) && return nothing
        leg_choices[li] = opts
    end

    n_edges = length(g.edges)
    edge_choices = Vector{Vector{Tuple{PropagatorEdge,Coeff}}}(undef, n_edges)
    for (ei, e) in enumerate(g.edges)
        if e.spec.role === LineRole.Kernel ||
            e.spec.role === LineRole.Disorder ||
            e.spec.role === LineRole.Resummed ||
            is_equal_time_line(e.spec) ||
            e.src_field.branch.kind === BranchKind.Imaginary ||
            e.dst_field.branch.kind === BranchKind.Imaginary
            edge_choices[ei] = Tuple{PropagatorEdge,Coeff}[(e, one(Coeff))]
            continue
        end
        is_f1, is_r1 = e.src_field.family.stats === FieldStatistics.Fermionic,
        e.src_field.family.self_conjugate
        is_b1 = e.src_field.orientation === Orientation.Barred
        U_s1 = _as_mat2(
            if is_b1
                barred_rotation_matrix(c_obj, src_basis, is_f1, is_r1)
            else
                unbarred_rotation_matrix(c_obj, src_basis, is_f1, is_r1)
            end,
        )
        U_d1 = _as_mat2(
            if is_b1
                barred_rotation_matrix(c_obj, dst_basis, is_f1, is_r1)
            else
                unbarred_rotation_matrix(c_obj, dst_basis, is_f1, is_r1)
            end,
        )
        M1 = inv(U_s1) * U_d1

        is_f2, is_r2 = e.dst_field.family.stats === FieldStatistics.Fermionic,
        e.dst_field.family.self_conjugate
        is_b2 = e.dst_field.orientation === Orientation.Barred
        U_s2 = _as_mat2(
            if is_b2
                barred_rotation_matrix(c_obj, src_basis, is_f2, is_r2)
            else
                unbarred_rotation_matrix(c_obj, src_basis, is_f2, is_r2)
            end,
        )
        U_d2 = _as_mat2(
            if is_b2
                barred_rotation_matrix(c_obj, dst_basis, is_f2, is_r2)
            else
                unbarred_rotation_matrix(c_obj, dst_basis, is_f2, is_r2)
            end,
        )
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
            comp, causal, is_sym, fold_pair = _classify_keldysh_component(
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
                fold_pair,
                e.spec.pairing,
            )
            if is_physical && !_is_edge_physical(nspec)
                continue
            end
            push!(
                eopts,
                (
                    PropagatorEdge(
                        e.src_site, e.dst_site, nsf, ndf, nspec, e.edge_id, e.index_spaces
                    ),
                    c12,
                ),
            )
        end
        isempty(eopts) && return nothing
        edge_choices[ei] = eopts
    end

    prune_rotated_physical = is_physical && !_is_pm_basis(dst_basis)
    n_sites = Int(g.n_sites)
    use_bitmask = prune_rotated_physical && n_sites <= 128
    adj = use_bitmask ? zeros(UInt128, n_sites) : UInt128[]
    new_legs = Vector{ExternalLeg}(undef, n_legs)
    new_edges = Vector{PropagatorEdge}(undef, n_edges)
    _walk_leg_choices!(
        coord_acc,
        g,
        w,
        leg_choices,
        edge_choices,
        new_legs,
        new_edges,
        adj,
        prune_rotated_physical,
        use_bitmask,
        is_se_role,
        1,
        n_legs,
        n_edges,
        one(Coeff),
    )
    return nothing
end

function _unbranched_topology_key(g::FeynmanGraph)::FeynmanGraph
    ulegs = ExternalLeg[
        ExternalLeg(
            l.leg_id,
            l.site,
            FieldSpec(
                l.field.family,
                l.field.orientation,
                if l.field.branch.kind === BranchKind.Imaginary
                    l.field.branch
                else
                    UNBRANCHED_BRANCH
                end,
                l.field.reg,
                l.field.deriv,
                l.field.indexed_derivs,
            ),
            l.indices,
        ) for l in g.legs
    ]
    uedges = PropagatorEdge[
        if e.spec.role === LineRole.Kernel ||
            e.spec.role === LineRole.Disorder ||
            e.spec.role === LineRole.Resummed
            e
        else
            sf = FieldSpec(
                e.src_field.family,
                e.src_field.orientation,
                if e.src_field.branch.kind === BranchKind.Imaginary
                    e.src_field.branch
                else
                    UNBRANCHED_BRANCH
                end,
                e.src_field.reg,
                e.src_field.deriv,
                e.src_field.indexed_derivs,
            )
            df = FieldSpec(
                e.dst_field.family,
                e.dst_field.orientation,
                if e.dst_field.branch.kind === BranchKind.Imaginary
                    e.dst_field.branch
                else
                    UNBRANCHED_BRANCH
                end,
                e.dst_field.reg,
                e.dst_field.deriv,
                e.dst_field.indexed_derivs,
            )
            is_self = sf.family.self_conjugate && df.family.self_conjugate
            uspec = PropagatorLineSpec(
                e.spec.name,
                e.spec.role,
                PropagatorComponent.Generic,
                CausalDirection.NonCausal,
                is_self,
                e.spec.is_index_diagonal,
                e.spec.is_static,
                ZERO_FOLD_PAIR,
                e.spec.pairing,
            )
            PropagatorEdge(
                e.src_site, e.dst_site, sf, df, uspec, e.edge_id, e.index_spaces
            )
        end for e in g.edges
    ]
    return canonicalize_graph(Int(g.n_vertices), Int(g.n_sites), ulegs, uedges, g.skeleton)
end

function _is_site_pm_eligible(g::FeynmanGraph)::Bool
    n_sites = Int(g.n_sites)
    (1 <= n_sites <= 6) || return false
    for l in g.legs
        (
            l.field.branch.kind === BranchKind.Rotated ||
            l.field.branch.kind === BranchKind.Contour
        ) || return false
        l.field.branch.fold == Int16(1) || return false
    end
    for e in g.edges
        e.spec.role === LineRole.Disorder && continue
        (e.spec.role === LineRole.Kernel || e.spec.role === LineRole.Resummed) &&
            return false
        (
            e.src_field.branch.kind === BranchKind.Rotated ||
            e.src_field.branch.kind === BranchKind.Contour
        ) || return false
        (
            e.dst_field.branch.kind === BranchKind.Rotated ||
            e.dst_field.branch.kind === BranchKind.Contour
        ) || return false
        (e.src_field.branch.fold == Int16(1) && e.dst_field.branch.fold == Int16(1)) ||
            return false
    end
    return true
end

function _solve_site_consistent_pm!(
    coord_acc::Dict{FeynmanGraph,WeightExpr},
    group::Vector{Tuple{FeynmanGraph,WeightExpr}},
    c_obj::AbstractContour,
    src_basis::AbstractContourBasis,
    contravariant::Bool,
    is_se_role::Bool,
)::Bool
    g0 = group[1][1]
    _is_site_pm_eligible(g0) || return false
    n_sites = Int(g0.n_sites)
    n_verts = Int(g0.n_vertices)
    n_masks = 1 << n_sites

    # Enumerate unique canonical site-consistent ContourPM basis diagrams D_1, ..., D_K (K <= 2^S)
    basis_pm = FeynmanGraph[]
    seen_pm = Set{FeynmanGraph}()
    sigma = Vector{BranchId}(undef, n_sites)
    for mask in 0:(n_masks - 1)
        for s in 1:n_sites
            sigma[s] = iszero(mask & (1 << (s - 1))) ? Forward : Backward
        end
        pm_legs = ExternalLeg[
            ExternalLeg(
                l.leg_id,
                l.site,
                FieldSpec(
                    l.field.family,
                    l.field.orientation,
                    sigma[Int(l.site)],
                    l.field.reg,
                    l.field.deriv,
                    l.field.indexed_derivs,
                ),
                l.indices,
            ) for l in g0.legs
        ]
        pm_edges = PropagatorEdge[
            if e.spec.role === LineRole.Disorder
                e
            else
                nsf = FieldSpec(
                    e.src_field.family,
                    e.src_field.orientation,
                    sigma[Int(e.src_site)],
                    e.src_field.reg,
                    e.src_field.deriv,
                    e.src_field.indexed_derivs,
                )
                ndf = FieldSpec(
                    e.dst_field.family,
                    e.dst_field.orientation,
                    sigma[Int(e.dst_site)],
                    e.dst_field.reg,
                    e.dst_field.deriv,
                    e.dst_field.indexed_derivs,
                )
                comp, causal, is_sym, fold_pair = _classify_keldysh_component(
                    nsf, ndf, c_obj, STORED_CONTOUR_PM
                )
                nspec = PropagatorLineSpec(
                    e.spec.name,
                    e.spec.role,
                    comp,
                    causal,
                    is_sym,
                    e.spec.is_index_diagonal,
                    e.spec.is_static,
                    fold_pair,
                    e.spec.pairing,
                )
                PropagatorEdge(
                    e.src_site, e.dst_site, nsf, ndf, nspec, e.edge_id, e.index_spaces
                )
            end for e in g0.edges
        ]
        ng, _ = canonicalize_graph_signed(n_verts, n_sites, pm_legs, pm_edges, g0.skeleton)
        if !(ng in seen_pm)
            push!(seen_pm, ng)
            push!(basis_pm, ng)
        end
    end

    K = length(basis_pm)
    K == 0 && return false

    # Compute exact forward map Φ(D_j) in src_basis for each j = 1..K
    col_accs = Vector{Dict{FeynmanGraph,WeightExpr}}(undef, K)
    row_idx = Dict{FeynmanGraph,Int}()
    for (rg, _) in group
        get!(row_idx, rg, length(row_idx) + 1)
    end
    for j in 1:K
        cacc = Dict{FeynmanGraph,WeightExpr}()
        _rotate_graph_to_basis!(
            cacc,
            basis_pm[j],
            one(WeightExpr),
            c_obj,
            STORED_CONTOUR_PM,
            src_basis,
            contravariant,
            true,
            is_se_role,
        )
        col_accs[j] = cacc
        for rg in keys(cacc)
            get!(row_idx, rg, length(row_idx) + 1)
        end
    end

    M = length(row_idx)
    M < K && return false

    A = fill(zero(Coeff), M, K)
    for j in 1:K
        for (rg, wj) in col_accs[j]
            isempty(wj.terms) && continue
            A[row_idx[rg], j] = wj.terms[1].second
        end
    end
    rhs = fill(zero(WeightExpr), M)
    for (rg, wr) in group
        ri = row_idx[rg]
        rhs[ri] = rhs[ri] + wr
    end

    # Exact Gauss-Jordan elimination over Coeff (Q(i, √2)) with WeightExpr RHS
    A_work = copy(A)
    b_work = copy(rhs)
    piv_row = 1
    for col in 1:K
        found = 0
        for r in piv_row:M
            if !iszero(A_work[r, col])
                found = r
                break
            end
        end
        found == 0 && return false
        if found != piv_row
            for c in col:K
                A_work[piv_row, c], A_work[found, c] = A_work[found, c], A_work[piv_row, c]
            end
            b_work[piv_row], b_work[found] = b_work[found], b_work[piv_row]
        end
        inv_piv = inv(A_work[piv_row, col])
        A_work[piv_row, col] = one(Coeff)
        for c in (col + 1):K
            A_work[piv_row, c] = A_work[piv_row, c] * inv_piv
        end
        b_work[piv_row] = WeightExpr(inv_piv) * b_work[piv_row]
        for r in 1:M
            r == piv_row && continue
            f = A_work[r, col]
            iszero(f) && continue
            A_work[r, col] = zero(Coeff)
            for c in (col + 1):K
                A_work[r, c] = A_work[r, c] - f * A_work[piv_row, c]
            end
            b_work[r] = b_work[r] - WeightExpr(f) * b_work[piv_row]
        end
        piv_row += 1
    end

    for r in (K + 1):M
        iszero(b_work[r]) || return false
    end

    # Exact zero-residual verification against original (A, rhs)
    for i in 1:M
        acc_i = zero(WeightExpr)
        for j in 1:K
            aij = A[i, j]
            iszero(aij) && continue
            acc_i = acc_i + WeightExpr(aij) * b_work[j]
        end
        isequal(acc_i, rhs[i]) || return false
    end

    for j in 1:K
        sj = b_work[j]
        iszero(sj) && continue
        ng = basis_pm[j]
        if haskey(coord_acc, ng)
            merged = coord_acc[ng] + sj
            if iszero(merged)
                delete!(coord_acc, ng)
            else
                coord_acc[ng] = merged
            end
        else
            coord_acc[ng] = sj
        end
    end
    return true
end

"""
    change_basis(d::DiagramExpr{Rep, Role}, dst_basis::AbstractContourBasis)

Exact invertible basis transformation on a [`DiagramExpr`](@ref).

- **Covariant** (`PropagatorRole`, `CorrelatorRole`): transforms external legs by `U_dst⁻¹ U_src`.
- **Contravariant** (`SelfEnergyRole`, `VertexRole`, `BetheSalpeterRole`): transforms amputated
  external legs by `(U_src⁻¹ U_dst)ᵀ`, so `change_basis(self_energy(S, n), B) == self_energy(change_basis(S, B), n)`
  commutes strictly.
"""
function change_basis(
    d::DiagramExpr{Rep,Role}, dst_basis::ContourBasisArg
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    dst_b = as_contour_basis(dst_basis)
    return _with_meta_cb(d.contour) do c_obj, src_basis
        return _change_basis_diagram_cb(d, c_obj, src_basis, _as_stored_basis(c_obj, dst_b))
    end
end

function _change_basis_diagram_cb(
    d::DiagramExpr{Rep,Role},
    c_obj::AbstractContour,
    src_basis::AbstractContourBasis,
    dst_basis::AbstractContourBasis,
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    is_f, is_r = _infer_families_fermion_flags(d.families)
    new_meta = contour_meta(c_obj, dst_basis; is_fermion=is_f, is_real=is_r)
    isequal(d.contour, new_meta) && return d
    _is_pm_basis(dst_basis) && (d = restore_equal_time_lines(d))
    free_action = change_basis(d.free_action, dst_basis; contour=c_obj)

    contravariant =
        Role <: SelfEnergyRole || Role <: VertexRole || Role <: BetheSalpeterRole
    is_se_role = Role <: SelfEnergyRole

    coord_acc = Dict{FeynmanGraph,WeightExpr}()
    if _is_pm_basis(dst_basis) && d.is_physical && !_is_pm_basis(src_basis)
        groups = Dict{FeynmanGraph,Vector{Tuple{FeynmanGraph,WeightExpr}}}()
        for (k, w) in d.terms
            iszero(w) && continue
            tkey = _unbranched_topology_key(k.graph)
            vec = get!(groups, tkey) do
                return Tuple{FeynmanGraph,WeightExpr}[]
            end
            push!(vec, (k.graph, w))
        end
        for grp in values(groups)
            if !_solve_site_consistent_pm!(
                coord_acc, grp, c_obj, src_basis, contravariant, is_se_role
            )
                for (g, w) in grp
                    _rotate_graph_to_basis!(
                        coord_acc,
                        g,
                        w,
                        c_obj,
                        src_basis,
                        dst_basis,
                        contravariant,
                        d.is_physical,
                        is_se_role,
                    )
                end
            end
        end
    else
        for (k, w) in d.terms
            iszero(w) && continue
            _rotate_graph_to_basis!(
                coord_acc,
                k.graph,
                w,
                c_obj,
                src_basis,
                dst_basis,
                contravariant,
                d.is_physical,
                is_se_role,
            )
        end
    end

    out = Dict{DiagramKey{Rep},WeightExpr}()
    sizehint!(out, length(coord_acc))
    for (ng, nw) in coord_acc
        iszero(nw) && continue
        nk = if Rep === CoordinateRep
            DiagramKey{CoordinateRep}(ng)
        else
            DiagramKey{Rep}(ng, route_graph_momenta(ng))
        end
        out[nk] = nw
    end

    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), new_meta, copy(d.resummed), free_action
    )
end
