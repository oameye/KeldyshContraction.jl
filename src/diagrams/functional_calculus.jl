# Closed functional calculus (`δ` / `differentiate`), `physical_project`,
# observable 2PI extractors (`self_energy`, `nambu_self_energy`, `bethe_salpeter`),
# `ResummedPropagator` (`dyson_resum`, `dyson_expand`), static-to-dynamic `substitute`
# guard, and `expand_skeleton`.

#########################
#  Physical Projection on DiagramExpr
#########################

"""
    physical_project(d::DiagramExpr)

Project a formal [`DiagramExpr`](@ref) onto the physical subspace by dropping diagrams with
unphysical (`G^{qq}`) internal edges or closed causal cycles.
"""
function physical_project(
    d::DiagramExpr{Rep,Role}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    d.is_physical && return d
    out = Dict{DiagramKey{Rep},WeightExpr}()
    is_se = Role <: SelfEnergyRole
    for (k, w) in d.terms
        g = k.graph
        all(e -> _is_edge_physical(e.spec), g.edges) || continue
        _has_causal_cycle(Int(g.n_sites), g.edges) && continue
        if is_se &&
            length(g.legs) == 2 &&
            _two_point_component(g, SelfEnergyRole) === PropagatorComponent.Formal
            continue
        end
        nk, nw = canonicalize_equal_time_arcs(k, w)
        merged = haskey(out, nk) ? out[nk] + nw : nw
        iszero(merged) ? delete!(out, nk) : (out[nk] = merged)
    end
    return DiagramExpr{Rep,Role}(out, true, copy(d.families), d.contour, copy(d.resummed))
end

# Equal-time G^A = -G^R on a finished diagram, see `canonicalize_equal_time_arcs!`. A weight that
# depends on the loop momenta is tied to the present routing, so that diagram stays as it is.
function canonicalize_equal_time_arcs(
    k::DiagramKey{Rep}, w::WeightExpr
)::Tuple{DiagramKey{Rep},WeightExpr} where {Rep<:AbstractDiagramRep}
    g = k.graph
    n_sites = Int(g.n_sites)
    eq_class = _equal_time_classes(n_sites, g.edges)
    any(e -> is_unshifted_equal_time_advanced(e, eq_class), g.edges) || return (k, w)
    is_routed = any(
        p ->
            !isempty(p.first.mom_monomial) ||
            any(t -> t.species === TensorSpecies.MomVec, p.first.tensors),
        w.terms,
    )
    is_routed && return (k, w)
    edges = copy(g.edges)
    sign = canonicalize_equal_time_arcs!(edges, eq_class)
    ng, canon_sign = canonicalize_graph_signed(
        Int(g.n_vertices), n_sites, copy(g.legs), edges, g.skeleton
    )
    return (_rebuild_key_for_rep(Rep, ng), sign * Int(canon_sign) == 1 ? w : -w)
end

#########################
#  Pure Commuting Functional Derivative `δ` (`differentiate`) on DiagramExpr
#########################

function _to_propagator_handle(target)::PropagatorHandle
    target isa PropagatorHandle && return target
    target isa FieldFamily && return G(target)
    target isa Field && return G(target)
    target isa FieldAtom && return G(target)
    return throw(
        ArgumentError(
            "expected PropagatorHandle (G/F/Fbar) or FieldFamily in δ, got $(typeof(target))",
        ),
    )
end

function _rebuild_key_for_rep(
    ::Type{CoordinateRep}, g::FeynmanGraph
)::DiagramKey{CoordinateRep}
    return DiagramKey{CoordinateRep}(g)
end

function _rebuild_key_for_rep(::Type{MomentumRep}, g::FeynmanGraph)::DiagramKey{MomentumRep}
    return DiagramKey{MomentumRep}(g, route_graph_momenta(g))
end

function _rebuild_key_for_rep(
    ::Type{WignerRep{O}}, g::FeynmanGraph
)::DiagramKey{WignerRep{O}} where {O}
    return DiagramKey{WignerRep{O}}(g, route_graph_momenta(g))
end

@inline function _has_diag_edge_skeleton(sk::IndexSkeleton)::Bool
    return any(
        t -> t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp,
        sk.edge_tensors,
    )
end

function _synthesize_cut_leg_indices(
    e::PropagatorEdge, id1::UInt16, id2::UInt16
)::Tuple{Vector{SymIndex},Vector{SymIndex}}
    if isempty(e.index_spaces)
        return (EMPTY_SYM_INDICES, EMPTY_SYM_INDICES)
    end
    n_sp = length(e.index_spaces)
    e1 = SymIndex[
        SymIndex(
            n_sp == 1 ? Symbol(:e, Int(id1)) : Symbol(:e, Int(id1), :_, r),
            e.index_spaces[r].space,
            EXTERNAL_COPY_ID,
        ) for r in 1:n_sp
    ]
    e2 = SymIndex[
        SymIndex(
            n_sp == 1 ? Symbol(:e, Int(id2)) : Symbol(:e, Int(id2), :_, r),
            e.index_spaces[r].space,
            EXTERNAL_COPY_ID,
        ) for r in 1:n_sp
    ]
    return (e1, e2)
end

function _cut_diag_skeleton(
    sk::IndexSkeleton,
    cut_eid::UInt16,
    l1_is_dst::Bool,
    idx1::Vector{SymIndex},
    idx2::Vector{SymIndex},
)::IndexSkeleton
    new_vts = copy(sk.vertex_tensors)
    new_ets = TensorAtom[]
    cut_slot = 0
    for t in sk.edge_tensors
        if (t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp) &&
            t.edge_id == cut_eid
            cut_slot += 1
            if cut_slot <= length(idx1) && length(t.indices) == 2
                src_i, dst_i = t.indices[1], t.indices[2]
                if l1_is_dst
                    ext1 = SymIndex(
                        idx1[cut_slot].name,
                        idx1[cut_slot].space,
                        dual(dst_i).variance,
                        EXTERNAL_COPY_ID,
                    )
                    ext2 = SymIndex(
                        idx2[cut_slot].name,
                        idx2[cut_slot].space,
                        dual(src_i).variance,
                        EXTERNAL_COPY_ID,
                    )
                    push!(new_vts, to_tensor_atom(Delta(dst_i, ext1)))
                    push!(new_vts, to_tensor_atom(Delta(src_i, ext2)))
                else
                    ext1 = SymIndex(
                        idx1[cut_slot].name,
                        idx1[cut_slot].space,
                        dual(src_i).variance,
                        EXTERNAL_COPY_ID,
                    )
                    ext2 = SymIndex(
                        idx2[cut_slot].name,
                        idx2[cut_slot].space,
                        dual(dst_i).variance,
                        EXTERNAL_COPY_ID,
                    )
                    push!(new_vts, to_tensor_atom(Delta(src_i, ext1)))
                    push!(new_vts, to_tensor_atom(Delta(dst_i, ext2)))
                end
            end
        elseif t.species === TensorSpecies.DiagEdge || t.species === TensorSpecies.EdgeProp
            new_eid = t.edge_id > cut_eid ? UInt16(Int(t.edge_id) - 1) : t.edge_id
            push!(
                new_ets,
                TensorAtom(
                    t.species,
                    t.name,
                    copy(t.indices);
                    custom_species=t.custom_species,
                    edge_id=new_eid,
                    mom1=t.mom1,
                    mom2=t.mom2,
                    symmetry=t.symmetry,
                ),
            )
        else
            push!(new_ets, t)
        end
    end
    return IndexSkeleton(new_vts, new_ets, sk.free_indices)
end

function _contract_diag_skeleton_weight(sk::IndexSkeleton)::WeightExpr
    all_ts = TensorAtom[]
    sizehint!(all_ts, length(sk.vertex_tensors) + length(sk.edge_tensors))
    append!(all_ts, sk.vertex_tensors)
    for t in sk.edge_tensors
        if t.species === TensorSpecies.DiagEdge && length(t.indices) == 2
            if t.name === :η
                push!(all_ts, to_tensor_atom(Metric(t.indices[1], t.indices[2])))
            else
                push!(all_ts, to_tensor_atom(Delta(t.indices[1], t.indices[2])))
            end
        else
            push!(all_ts, t)
        end
    end
    isempty(all_ts) && return one(WeightExpr)
    te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)])
    return WeightExpr(contract_tensors(te))
end

function _contract_diag_skeleton(
    d::DiagramExpr{Rep,Role}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    any_diag = false
    for (k, _) in d.terms
        sk = k.graph.skeleton
        if _has_diag_edge_skeleton(sk) || (
            isempty(sk.edge_tensors) &&
            !isempty(sk.vertex_tensors) &&
            !any(t -> t.species === TensorSpecies.EdgeProp, sk.vertex_tensors)
        )
            any_diag = true
            break
        end
    end
    any_diag || return d
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        g = k.graph
        sk = g.skeleton
        if _has_diag_edge_skeleton(sk) || (
            isempty(sk.edge_tensors) &&
            !isempty(sk.vertex_tensors) &&
            !any(t -> t.species === TensorSpecies.EdgeProp, sk.vertex_tensors)
        )
            tw = _contract_diag_skeleton_weight(sk)
            nw = w * tw
            iszero(nw) && continue
            # All vertex_tensors and edge_tensors (including :edge_prop) were already
            # folded into `nw` via `_contract_diag_skeleton_weight`; keeping them in
            # `out_sk` would double-count them in downstream `differentiate` and display.
            out_sk = EMPTY_INDEX_SKELETON
            ng, csgn = canonicalize_graph_signed(
                Int(g.n_vertices), Int(g.n_sites), g.legs, g.edges, out_sk
            )
            nk = _rebuild_key_for_rep(Rep, ng)
            sw = csgn == Int8(1) ? nw : -nw
            if haskey(out, nk)
                merged = out[nk] + sw
                if iszero(merged)
                    delete!(out, nk)
                else
                    out[nk] = merged
                end
            else
                out[nk] = sw
            end
        else
            if haskey(out, k)
                merged = out[k] + w
                if iszero(merged)
                    delete!(out, k)
                else
                    out[k] = merged
                end
            else
                out[k] = w
            end
        end
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

function _swap_bs_ext_pair_indices(w::WeightExpr)::WeightExpr
    raw = Pair{FactorKey,Coeff}[]
    sizehint!(raw, length(w.terms))
    function _swap_idx(idx::SymIndex)::SymIndex
        idx.copy_id == EXTERNAL_COPY_ID || return idx
        s = String(idx.name)
        new_name = if s == "e1"
            :e3
        elseif s == "e2"
            :e4
        elseif s == "e3"
            :e1
        elseif s == "e4"
            :e2
        elseif startswith(s, "e1_")
            Symbol("e3_", s[4:end])
        elseif startswith(s, "e2_")
            Symbol("e4_", s[4:end])
        elseif startswith(s, "e3_")
            Symbol("e1_", s[4:end])
        elseif startswith(s, "e4_")
            Symbol("e2_", s[4:end])
        else
            idx.name
        end
        return SymIndex(new_name, idx.space, idx.variance, idx.copy_id)
    end
    for (fk, c) in w.terms
        if isempty(fk.tensors)
            push!(raw, fk => c)
        else
            nts = TensorAtom[
                TensorAtom(
                    t.species,
                    t.name,
                    SymIndex[_swap_idx(i) for i in t.indices];
                    custom_species=t.custom_species,
                    edge_id=t.edge_id,
                    mom1=t.mom1,
                    mom2=t.mom2,
                    symmetry=t.symmetry,
                ) for t in fk.tensors
            ]
            push!(raw, FactorKey(fk.cfields, fk.kernels, nts, fk.mom_monomial) => c)
        end
    end
    return WeightExpr(raw)
end

# Canonicalize the 2-pair ordering of a 4-leg Bethe-Salpeter Hessian graph so that
# mixed partial derivatives δ(δ(Γ, h1), h2) == δ(δ(Γ, h2), h1) commute strictly.
function _canonicalize_bs_pairs_signed(
    n_vertices::Int,
    n_sites::Int,
    pair1::Tuple{ExternalLeg,ExternalLeg},
    pair2::Tuple{ExternalLeg,ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton,
)::Tuple{FeynmanGraph,Int8,Bool}
    # Try both pair orderings ((pair1 -> legs 1,2; pair2 -> legs 3,4) and swapped)
    # and pick the lexicographically smaller canonical graph.
    l_a = ExternalLeg[
        ExternalLeg(UInt16(1), pair1[1].site, pair1[1].field, pair1[1].indices),
        ExternalLeg(UInt16(2), pair1[2].site, pair1[2].field, pair1[2].indices),
        ExternalLeg(UInt16(3), pair2[1].site, pair2[1].field, pair2[1].indices),
        ExternalLeg(UInt16(4), pair2[2].site, pair2[2].field, pair2[2].indices),
    ]
    g_a, s_a = canonicalize_graph_signed(n_vertices, n_sites, l_a, edges, skeleton)

    l_b = ExternalLeg[
        ExternalLeg(UInt16(1), pair2[1].site, pair2[1].field, pair2[1].indices),
        ExternalLeg(UInt16(2), pair2[2].site, pair2[2].field, pair2[2].indices),
        ExternalLeg(UInt16(3), pair1[1].site, pair1[1].field, pair1[1].indices),
        ExternalLeg(UInt16(4), pair1[2].site, pair1[2].field, pair1[2].indices),
    ]
    g_b, s_b = canonicalize_graph_signed(n_vertices, n_sites, l_b, edges, skeleton)
    return isless(g_a, g_b) ? (g_a, s_a, false) : (g_b, s_b, true)
end

"""
    differentiate(Γ::DiagramExpr{Rep, EffectiveActionRole}, target; physical=false)

Pure mathematical functional derivative `δΓ₂ / δG` (with zero hidden `±i` or `2` factors;
use [`self_energy`](@ref) for the physical observable with statistics prefactor).

Defaults to `physical=false` so second derivatives `δ(δ(Γ₂, G(ψ)), F(ψ))` never lose
intermediate formal `G^{qq}` contributions.
"""
function _cut_edge_leg_indices(
    e::PropagatorEdge, id1::UInt16, id2::UInt16
)::Tuple{Vector{SymIndex},Vector{SymIndex},WeightExpr}
    if isempty(e.index_spaces) || !e.spec.is_index_diagonal
        return (EMPTY_SYM_INDICES, EMPTY_SYM_INDICES, one(WeightExpr))
    end
    n_sp = length(e.index_spaces)
    e1 = SymIndex[
        SymIndex(
            n_sp == 1 ? Symbol(:e, Int(id1)) : Symbol(:e, Int(id1), :_, r),
            e.index_spaces[r].space,
            EXTERNAL_COPY_ID,
        ) for r in 1:n_sp
    ]
    e2 = SymIndex[
        SymIndex(
            n_sp == 1 ? Symbol(:e, Int(id2)) : Symbol(:e, Int(id2), :_, r),
            e.index_spaces[r].space,
            EXTERNAL_COPY_ID,
        ) for r in 1:n_sp
    ]
    # Exact Schur's Lemma factor for cutting an index-diagonal propagator line G_{ab} = G δ_{ab}
    # from a traced vacuum bubble Γ₂[G]: δΓ₂/δG_{ba} = (1 / dim(V)) * (δΓ₂/δG) * δ_{ab}.
    dim_prod = one(Coeff)
    deltas = TensorAtom[]
    for r in 1:n_sp
        dim_prod = dim_prod * Coeff(space_dim(e.index_spaces[r].space))
        push!(deltas, to_tensor_atom(Delta(e1[r], e2[r])))
    end
    stable_sort!(deltas)
    fk = FactorKey(EMPTY_CFIELDS, EMPTY_KERNELS, deltas, MomentumMonomial())
    return (e1, e2, WeightExpr(fk, inv(dim_prod)))
end

function _cut_edge_leg_orientations(
    e::PropagatorEdge,
    handle::PropagatorHandle,
    id1::UInt16,
    id2::UInt16,
    idx1::Vector{SymIndex},
    idx2::Vector{SymIndex},
)::Vector{Tuple{ExternalLeg,ExternalLeg,Int}}
    # Exact symmetry of the cut propagator matrix:
    # - Symmetric (real boson G_{ab}(x,y)=+G_{ba}(y,x) or same-species bosonic
    #   anomalous F_{ab}(x,y)=+F_{ba}(y,x)): emit both (dst,src) and (src,dst) with +1.
    # - Antisymmetric (Majorana G_{ab}(x,y)=-G_{ba}(y,x) or same-species fermionic
    #   anomalous F_{ab}(x,y)=-F_{ba}(y,x)): emit (dst,src) with +1 and (src,dst) with -1.
    # - Directed (complex normal G or cross-species anomalous F_{12}):
    #   Σ_{ab} = ±δΓ₂/δG_{ba} emits (leg1 = dst, leg2 = src) with +1.
    same_species = isequal(e.src_field.family, e.dst_field.family)
    is_self_conj = e.src_field.family.self_conjugate && e.dst_field.family.self_conjugate
    is_same_orient = e.src_field.orientation === e.dst_field.orientation
    is_sym_prop =
        same_species &&
        (is_self_conj || is_same_orient) &&
        e.src_field.family.stats === FieldStatistics.Bosonic
    is_antisym_prop =
        same_species &&
        (is_self_conj || is_same_orient) &&
        e.src_field.family.stats === FieldStatistics.Fermionic
    if is_sym_prop
        return Tuple{ExternalLeg,ExternalLeg,Int}[
            (
                ExternalLeg(id1, e.dst_site, e.dst_field, idx1),
                ExternalLeg(id2, e.src_site, e.src_field, idx2),
                1,
            ),
            (
                ExternalLeg(id1, e.src_site, e.src_field, idx1),
                ExternalLeg(id2, e.dst_site, e.dst_field, idx2),
                1,
            ),
        ]
    elseif is_antisym_prop
        return Tuple{ExternalLeg,ExternalLeg,Int}[
            (
                ExternalLeg(id1, e.dst_site, e.dst_field, idx1),
                ExternalLeg(id2, e.src_site, e.src_field, idx2),
                1,
            ),
            (
                ExternalLeg(id1, e.src_site, e.src_field, idx1),
                ExternalLeg(id2, e.dst_site, e.dst_field, idx2),
                -1,
            ),
        ]
    else
        # Directed complex normal G(ψ, bar(ψ)) or cross-species anomalous F(f1, f2):
        # align leg1/leg2 with (handle.family2, handle.family1) when cross-species.
        swap_cross =
            !same_species &&
            isequal(e.src_field.family, handle.family2) &&
            isequal(e.dst_field.family, handle.family1)
        if swap_cross
            # Fermionic cross-species anomalous propagator obeys F_{ab}(1,2) = -F_{ba}(2,1)
            swap_sgn =
                if (
                    is_same_orient && e.src_field.family.stats === FieldStatistics.Fermionic
                )
                    -1
                else
                    1
                end
            return Tuple{ExternalLeg,ExternalLeg,Int}[(
                ExternalLeg(id1, e.src_site, e.src_field, idx1),
                ExternalLeg(id2, e.dst_site, e.dst_field, idx2),
                swap_sgn,
            )]
        else
            return Tuple{ExternalLeg,ExternalLeg,Int}[(
                ExternalLeg(id1, e.dst_site, e.dst_field, idx1),
                ExternalLeg(id2, e.src_site, e.src_field, idx2),
                1,
            )]
        end
    end
end

function vary(
    Γ::DiagramExpr{Rep,EffectiveActionRole},
    target::Union{PropagatorHandle,FieldFamily,Field,FieldAtom};
    physical::Bool=false,
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    handle = _to_propagator_handle(target)
    graph_acc = Dict{FeynmanGraph,WeightExpr}()

    for (k, w) in Γ.terms
        g = k.graph
        n_edges = length(g.edges)
        has_diag_sk = _has_diag_edge_skeleton(g.skeleton)
        for cut_idx in 1:n_edges
            e = g.edges[cut_idx]
            _edge_matches_handle(e, handle) || continue

            rem_edges = PropagatorEdge[g.edges[j] for j in 1:n_edges if j != cut_idx]
            if has_diag_sk
                idx1, idx2 = _synthesize_cut_leg_indices(e, UInt16(1), UInt16(2))
                w_adj = w
            else
                idx1, idx2, idx_w = _cut_edge_leg_indices(e, UInt16(1), UInt16(2))
                w_adj = w * idx_w
            end
            leg_orientations = _cut_edge_leg_orientations(
                e, handle, UInt16(1), UInt16(2), idx1, idx2
            )
            for (l1, l2, osgn) in leg_orientations
                l1_is_dst = (l1.site == e.dst_site && isequal(l1.field, e.dst_field))
                cut_sk = if has_diag_sk
                    _cut_diag_skeleton(g.skeleton, e.edge_id, l1_is_dst, idx1, idx2)
                else
                    g.skeleton
                end
                new_legs = ExternalLeg[l1, l2]
                ng, csgn = canonicalize_graph_signed(
                    Int(g.n_vertices), Int(g.n_sites), new_legs, rem_edges, cut_sk
                )
                net_sgn = osgn * Int(csgn)
                w_signed = net_sgn == 1 ? w_adj : -w_adj
                if haskey(graph_acc, ng)
                    merged = graph_acc[ng] + w_signed
                    if iszero(merged)
                        delete!(graph_acc, ng)
                    else
                        graph_acc[ng] = merged
                    end
                else
                    graph_acc[ng] = w_signed
                end
            end
        end
    end

    out = Dict{DiagramKey{Rep},WeightExpr}()
    sizehint!(out, length(graph_acc))
    for (ng, nw) in graph_acc
        iszero(nw) && continue
        out[_rebuild_key_for_rep(Rep, ng)] = nw
    end

    res = DiagramExpr{Rep,SelfEnergyRole}(
        out, false, copy(Γ.families), Γ.contour, copy(Γ.resummed)
    )
    return physical ? physical_project(_contract_diag_skeleton(res)) : res
end

function vary(
    Σ::DiagramExpr{Rep,SelfEnergyRole},
    target::Union{PropagatorHandle,FieldFamily,Field,FieldAtom};
    physical::Bool=false,
)::DiagramExpr{Rep,BetheSalpeterRole} where {Rep<:AbstractDiagramRep}
    handle = _to_propagator_handle(target)
    graph_acc = Dict{FeynmanGraph,WeightExpr}()

    for (k, w) in Σ.terms
        g = k.graph
        length(g.legs) == 2 || continue
        pair1 = (g.legs[1], g.legs[2])
        n_edges = length(g.edges)
        has_diag_sk = _has_diag_edge_skeleton(g.skeleton)
        for cut_idx in 1:n_edges
            e = g.edges[cut_idx]
            _edge_matches_handle(e, handle) || continue

            rem_edges = PropagatorEdge[g.edges[j] for j in 1:n_edges if j != cut_idx]
            if has_diag_sk
                idx3, idx4 = _synthesize_cut_leg_indices(e, UInt16(3), UInt16(4))
                w_adj = w
            else
                idx3, idx4, idx_w = _cut_edge_leg_indices(e, UInt16(3), UInt16(4))
                w_adj = w * idx_w
            end
            leg_orientations = _cut_edge_leg_orientations(
                e, handle, UInt16(3), UInt16(4), idx3, idx4
            )
            for (l3, l4, osgn) in leg_orientations
                l3_is_dst = (l3.site == e.dst_site && isequal(l3.field, e.dst_field))
                if has_diag_sk
                    cut_sk = _cut_diag_skeleton(
                        g.skeleton, e.edge_id, l3_is_dst, idx3, idx4
                    )
                    tw = _contract_diag_skeleton_weight(cut_sk)
                    iszero(tw) && continue
                    w_term = w_adj * tw
                    out_sk = EMPTY_INDEX_SKELETON
                else
                    w_term = w_adj
                    out_sk = g.skeleton
                end
                pair2 = (l3, l4)
                ng, csgn, swapped = _canonicalize_bs_pairs_signed(
                    Int(g.n_vertices), Int(g.n_sites), pair1, pair2, rem_edges, out_sk
                )
                w_eff = swapped ? _swap_bs_ext_pair_indices(w_term) : w_term
                net_sgn = osgn * Int(csgn)
                w_signed = net_sgn == 1 ? w_eff : -w_eff
                if haskey(graph_acc, ng)
                    merged = graph_acc[ng] + w_signed
                    if iszero(merged)
                        delete!(graph_acc, ng)
                    else
                        graph_acc[ng] = merged
                    end
                else
                    graph_acc[ng] = w_signed
                end
            end
        end
    end

    out = Dict{DiagramKey{Rep},WeightExpr}()
    sizehint!(out, length(graph_acc))
    for (ng, nw) in graph_acc
        iszero(nw) && continue
        out[_rebuild_key_for_rep(Rep, ng)] = nw
    end

    res = DiagramExpr{Rep,BetheSalpeterRole}(
        out, false, copy(Σ.families), Σ.contour, copy(Σ.resummed)
    )
    return physical ? physical_project(res) : res
end

function vary(
    d::DiagramExpr{Rep,Role},
    A::Union{CFieldAtom,CFieldFamily};
    mode::VariationMode.T=VariationMode.Total,
    physical::Bool=false,
)::DiagramExpr{Rep,VertexRole} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    return _with_meta_cb(d.contour) do c_obj, b_obj
        return _differentiate_cfield_cb(d, A, mode, physical, c_obj, b_obj)
    end
end

function _differentiate_cfield_cb(
    d::DiagramExpr{Rep,Role},
    A::Union{CFieldAtom,CFieldFamily},
    mode::VariationMode.T,
    physical::Bool,
    c_obj::AbstractContour,
    b_obj::AbstractContourBasis,
)::DiagramExpr{Rep,VertexRole} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    out = Dict{DiagramKey{Rep},WeightExpr}()

    function _cfield_matches(cf::CFieldAtom)::Bool
        if A isa CFieldAtom
            return isequal(cf, A)
        else
            return isequal(cf.family, A)
        end
    end

    # Source FieldSpec for the new external source leg attached in chain-rule terms
    src_name = A isa CFieldAtom ? A.family.name : A.name
    src_real = A isa CFieldAtom ? A.family.real : A.real
    src_branch = if A isa CFieldAtom && !is_unbranched(A.branch)
        A.branch
    elseif _is_pm_basis(b_obj)
        Forward
    else
        ROTATED_FIRST
    end
    src_orient = A isa CFieldAtom ? A.orientation : Orientation.Unbarred
    src_indices = A isa CFieldAtom ? copy(A.indices) : SymIndex[]
    src_fam = FieldFamily{Mixed}(
        src_name,
        FieldIndices(),
        FieldStatistics.Bosonic,
        src_real,
        src_real ? 0 : 1,
        FieldKindTag.Boson,
    )
    src_fspec = FieldSpec(src_fam, src_orient, src_branch)

    for (k, w) in d.terms
        g = k.graph

        # 1. Explicit partial derivative ∂Σ/∂A|_G on CFieldAtom factors in WeightExpr
        # Group by the actual matched CFieldAtom (branch, orientation, indices) so that
        # differentiating w.r.t. a CFieldFamily preserves A_c vs A_q faithfully!
        grouped_partials = Dict{
            Tuple{BranchId,Orientation.T,Vector{SymIndex}},Vector{Pair{FactorKey,Coeff}}
        }()
        for (fk, c) in w.terms
            for (ci, cf) in enumerate(fk.cfields)
                _cfield_matches(cf) || continue
                rem_cf = CFieldAtom[fk.cfields[j] for j in eachindex(fk.cfields) if j != ci]
                pkey = (cf.branch, cf.orientation, copy(cf.indices))
                bucket = get!(grouped_partials, pkey) do
                    return Pair{FactorKey,Coeff}[]
                end
                push!(
                    bucket, FactorKey(rem_cf, fk.kernels, fk.tensors, fk.mom_monomial) => c
                )
            end
        end
        for ((cf_br, cf_or, cf_idxs), partial_pairs) in grouped_partials
            pw = WeightExpr(partial_pairs)
            iszero(pw) && continue
            new_leg_id = UInt16(length(g.legs) + 1)
            attach_site = isempty(g.legs) ? UInt16(1) : g.legs[1].site
            leg_fspec = FieldSpec(src_fam, cf_or, cf_br)
            nlegs = vcat(
                g.legs,
                ExternalLeg[ExternalLeg(new_leg_id, attach_site, leg_fspec, cf_idxs)],
            )
            ng, csgn = canonicalize_graph_signed(
                Int(g.n_vertices), Int(g.n_sites), nlegs, g.edges, g.skeleton
            )
            nk = _rebuild_key_for_rep(Rep, ng)
            spw = csgn == Int8(1) ? pw : -pw
            out[nk] = get(out, nk, zero(WeightExpr)) + spw
            iszero(out[nk]) && delete!(out, nk)
        end

        # 2. Implicit Dyson chain-rule term (δΣ/δG) ∘ (G Λ_A G)
        # Compute exact basis-covariant 3-point source vertex matrix Λ_A^{(s)} from
        # Λ_A^{(s)}_{m_dst, m_src} = ∑_{b ∈ {+, -}} s_b (U_A)_{b,s} (U_dst)_{b,m_dst} (U_src)_{b,m_src}.
        if mode === VariationMode.Total
            U_A = _as_mat2(
                if src_orient === Orientation.Barred
                    barred_rotation_matrix(c_obj, b_obj, false, src_real)
                else
                    unbarred_rotation_matrix(c_obj, b_obj, false, src_real)
                end,
            )
            s_idx = _branch_to_basis_idx(src_branch)
            uA_p = s_idx == 1 ? U_A.a11 : U_A.a12
            uA_m = s_idx == 1 ? U_A.a21 : U_A.a22

            n_edges = length(g.edges)
            for split_idx in 1:n_edges
                e = g.edges[split_idx]
                e.spec.role === LineRole.Kernel && continue
                e.spec.role === LineRole.Disorder && continue
                e.src_field.branch.kind === BranchKind.Imaginary && continue
                e.dst_field.branch.kind === BranchKind.Imaginary && continue
                new_site = UInt16(Int(g.n_sites) + 1)
                is_f_e = e.src_field.family.stats === FieldStatistics.Fermionic
                is_r_e = e.src_field.family.self_conjugate
                U_dst = _as_mat2(
                    if e.dst_field.orientation === Orientation.Barred
                        barred_rotation_matrix(c_obj, b_obj, is_f_e, is_r_e)
                    else
                        unbarred_rotation_matrix(c_obj, b_obj, is_f_e, is_r_e)
                    end,
                )
                U_src = _as_mat2(
                    if e.src_field.orientation === Orientation.Barred
                        barred_rotation_matrix(c_obj, b_obj, is_f_e, is_r_e)
                    else
                        unbarred_rotation_matrix(c_obj, b_obj, is_f_e, is_r_e)
                    end,
                )

                for m_dst in 1:2, m_src in 1:2
                    ud_p = m_dst == 1 ? U_dst.a11 : U_dst.a12
                    ud_m = m_dst == 1 ? U_dst.a21 : U_dst.a22
                    us_p = m_src == 1 ? U_src.a11 : U_src.a12
                    us_m = m_src == 1 ? U_src.a21 : U_src.a22
                    v_coeff = uA_p * ud_p * us_p - uA_m * ud_m * us_m
                    iszero(v_coeff) && continue

                    b_md = _basis_idx_to_branch(m_dst, e.dst_field.branch.fold, b_obj)
                    b_ms = _basis_idx_to_branch(m_src, e.src_field.branch.fold, b_obj)
                    f_md = FieldSpec(
                        e.dst_field.family,
                        e.dst_field.orientation,
                        b_md,
                        e.dst_field.reg,
                        e.dst_field.deriv,
                        e.dst_field.indexed_derivs,
                    )
                    f_ms = FieldSpec(
                        e.src_field.family,
                        e.src_field.orientation,
                        b_ms,
                        e.src_field.reg,
                        e.src_field.deriv,
                        e.src_field.indexed_derivs,
                    )
                    cL, causL, symL, fpL = _classify_keldysh_component(
                        e.src_field, f_md, c_obj, b_obj
                    )
                    cR, causR, symR, fpR = _classify_keldysh_component(
                        f_ms, e.dst_field, c_obj, b_obj
                    )
                    if (d.is_physical || physical) && (
                        cL === PropagatorComponent.Formal ||
                        cR === PropagatorComponent.Formal
                    )
                        continue
                    end
                    specL = PropagatorLineSpec(
                        e.spec.name,
                        e.spec.role,
                        cL,
                        causL,
                        symL,
                        e.spec.is_index_diagonal,
                        e.spec.is_static,
                        fpL,
                        e.spec.pairing,
                    )
                    specR = PropagatorLineSpec(
                        e.spec.name,
                        e.spec.role,
                        cR,
                        causR,
                        symR,
                        e.spec.is_index_diagonal,
                        e.spec.is_static,
                        fpR,
                        e.spec.pairing,
                    )
                    e_left = PropagatorEdge(
                        e.src_site,
                        new_site,
                        e.src_field,
                        f_md,
                        specL,
                        UInt16(0),
                        e.index_spaces,
                    )
                    e_right = PropagatorEdge(
                        new_site,
                        e.dst_site,
                        f_ms,
                        e.dst_field,
                        specR,
                        UInt16(0),
                        e.index_spaces,
                    )
                    new_edges = PropagatorEdge[]
                    sizehint!(new_edges, n_edges + 1)
                    for j in 1:n_edges
                        j == split_idx && continue
                        push!(new_edges, g.edges[j])
                    end
                    push!(new_edges, e_left, e_right)
                    if (d.is_physical || physical) &&
                        !_is_pm_basis(b_obj) &&
                        _has_causal_cycle(Int(g.n_sites) + 1, new_edges)
                        continue
                    end
                    new_leg_id = UInt16(length(g.legs) + 1)
                    new_legs = vcat(
                        g.legs,
                        ExternalLeg[ExternalLeg(
                            new_leg_id, new_site, src_fspec, src_indices
                        )],
                    )
                    ng, csgn = canonicalize_graph_signed(
                        Int(g.n_vertices) + 1,
                        Int(g.n_sites) + 1,
                        new_legs,
                        new_edges,
                        g.skeleton,
                    )
                    nk = _rebuild_key_for_rep(Rep, ng)
                    sw = WeightExpr(csgn == Int8(1) ? v_coeff : -v_coeff) * w
                    out[nk] = get(out, nk, zero(WeightExpr)) + sw
                    iszero(out[nk]) && delete!(out, nk)
                end
            end
        end
    end

    res = DiagramExpr{Rep,VertexRole}(
        out, false, copy(d.families), d.contour, copy(d.resummed)
    )
    return physical ? physical_project(res) : res
end

#########################
#  Observable 2PI Extractors on DiagramExpr
#########################

function _twopi_self_energy_factor(handle::PropagatorHandle)::Coeff
    if handle.family1.stats === FieldStatistics.Fermionic
        return Coeff(-1)
    else
        # Both real-boson normal G and same-species bosonic anomalous F/Fbar already emit
        # both (dst, src) and (src, dst) orientations in `differentiate`, giving exact weight 1!
        return one(Coeff)
    end
end

"""
    self_energy(Γ::DiagramExpr{Rep, EffectiveActionRole}[, target]; physical=true) -> DiagramExpr{Rep, SelfEnergyRole}
    self_energy(Γ::DiagramExpr{Rep, EffectiveActionRole}, pair::Tuple{Any,Any}; physical=true) -> NambuSelfEnergy{Rep}

Derive the conserving Baym-Kadanoff 2PI self-energy `Σ = ±i δΓ₂/δG` by cutting one internal
propagator matching `target` (`Propagator(f)`, `Anomalous(f)`, `Fbar(f)`, or a field family).
Passing a `(f1, f2)` tuple returns the full 2x2 [`NambuSelfEnergy`](@ref).
"""
function self_energy(
    Γ::DiagramExpr{Rep,EffectiveActionRole}, target=nothing; physical::Bool=true
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    h = if target === nothing
        length(Γ.families) == 1 || throw(
            ArgumentError(
                "multi-family 2PI DiagramExpr requires an explicit target family or propagator handle",
            ),
        )
        G(only(Γ.families))
    else
        _to_propagator_handle(target)
    end
    raw = _contract_diag_skeleton(vary(Γ, h; physical=false))
    scaled = _twopi_self_energy_factor(h) * raw
    return physical ? physical_project(scaled) : scaled
end

"""
    NambuSelfEnergy{Rep}

Concrete 2x2 Nambu-Gor'kov self-energy block `(normal, anomalous, anomalous_bar, normal_transpose)`
extracted from a 2PI effective action.

Supports [`component`](@ref) (`NormalBlock`, `AnomalousBlock`, `AnomalousBarBlock`,
`NormalTransposeBlock`) and [`matrix`](@ref).
"""
struct NambuSelfEnergy{Rep<:AbstractDiagramRep}
    normal::DiagramExpr{Rep,SelfEnergyRole}
    anomalous::DiagramExpr{Rep,SelfEnergyRole}
    anomalous_bar::DiagramExpr{Rep,SelfEnergyRole}
    normal_transpose::DiagramExpr{Rep,SelfEnergyRole}
end

function Base.isequal(a::NambuSelfEnergy{Rep}, b::NambuSelfEnergy{Rep})::Bool where {Rep}
    return isequal(a.normal, b.normal) &&
           isequal(a.anomalous, b.anomalous) &&
           isequal(a.anomalous_bar, b.anomalous_bar) &&
           isequal(a.normal_transpose, b.normal_transpose)
end
Base.:(==)(a::NambuSelfEnergy, b::NambuSelfEnergy) = isequal(a, b)
function Base.hash(x::NambuSelfEnergy, h::UInt)
    return hash(
        NambuSelfEnergy,
        hash(
            x.normal_transpose, hash(x.anomalous_bar, hash(x.anomalous, hash(x.normal, h)))
        ),
    )
end

component(Σ::NambuSelfEnergy, ::NormalBlock) = Σ.normal
component(Σ::NambuSelfEnergy, ::AnomalousBlock) = Σ.anomalous
component(Σ::NambuSelfEnergy, ::AnomalousBarBlock) = Σ.anomalous_bar
component(Σ::NambuSelfEnergy, ::NormalTransposeBlock) = Σ.normal_transpose
function component(Σ::NambuSelfEnergy, which::AbstractComponent)
    return throw(
        ArgumentError(
            "unknown NambuSelfEnergy component $(typeof(which)); expected NormalBlock, AnomalousBlock, AnomalousBarBlock, or NormalTransposeBlock",
        ),
    )
end
Base.getindex(Σ::NambuSelfEnergy, which::ComponentArg) = component(Σ, which)

function Base.iszero(Σ::NambuSelfEnergy)::Bool
    return iszero(Σ.normal) &&
           iszero(Σ.anomalous) &&
           iszero(Σ.anomalous_bar) &&
           iszero(Σ.normal_transpose)
end
function Base.:+(
    a::NambuSelfEnergy{Rep}, b::NambuSelfEnergy{Rep}
)::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        a.normal + b.normal,
        a.anomalous + b.anomalous,
        a.anomalous_bar + b.anomalous_bar,
        a.normal_transpose + b.normal_transpose,
    )
end
function Base.:-(a::NambuSelfEnergy{Rep})::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        -a.normal, -a.anomalous, -a.anomalous_bar, -a.normal_transpose
    )
end
function Base.:-(
    a::NambuSelfEnergy{Rep}, b::NambuSelfEnergy{Rep}
)::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        a.normal - b.normal,
        a.anomalous - b.anomalous,
        a.anomalous_bar - b.anomalous_bar,
        a.normal_transpose - b.normal_transpose,
    )
end
function change_basis(
    Σ::NambuSelfEnergy{Rep}, dst_basis::ContourBasisArg
)::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        change_basis(Σ.normal, dst_basis),
        change_basis(Σ.anomalous, dst_basis),
        change_basis(Σ.anomalous_bar, dst_basis),
        change_basis(Σ.normal_transpose, dst_basis),
    )
end
function fourier_transform(Σ::NambuSelfEnergy)::NambuSelfEnergy{MomentumRep}
    return NambuSelfEnergy{MomentumRep}(
        fourier_transform(Σ.normal),
        fourier_transform(Σ.anomalous),
        fourier_transform(Σ.anomalous_bar),
        fourier_transform(Σ.normal_transpose),
    )
end
function wigner_transform(Σ::NambuSelfEnergy; gradient_order::Union{Val,Integer}=Val(0))
    return NambuSelfEnergy(
        wigner_transform(Σ.normal; gradient_order),
        wigner_transform(Σ.anomalous; gradient_order),
        wigner_transform(Σ.anomalous_bar; gradient_order),
        wigner_transform(Σ.normal_transpose; gradient_order),
    )
end

function map_coefficients(f, Σ::NambuSelfEnergy{Rep})::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        map_coefficients(f, Σ.normal),
        map_coefficients(f, Σ.anomalous),
        map_coefficients(f, Σ.anomalous_bar),
        map_coefficients(f, Σ.normal_transpose),
    )
end

function matrix(Σ::NambuSelfEnergy{Rep}) where {Rep}
    return DiagramExpr{Rep,SelfEnergyRole}[
        Σ.normal Σ.anomalous
        Σ.anomalous_bar Σ.normal_transpose
    ]
end

function physical_project(Σ::NambuSelfEnergy{Rep})::NambuSelfEnergy{Rep} where {Rep}
    return NambuSelfEnergy{Rep}(
        physical_project(Σ.normal),
        physical_project(Σ.anomalous),
        physical_project(Σ.anomalous_bar),
        physical_project(Σ.normal_transpose),
    )
end

function self_energy(
    Γ::DiagramExpr{Rep,EffectiveActionRole}, pair::Tuple{Any,Any}; physical::Bool=true
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    f1, f2 = pair
    Σ_11 = self_energy(Γ, G(f1); physical)
    Σ_22 = self_energy(Γ, G(f2); physical)
    Δ = self_energy(Γ, F(f1, f2); physical)
    Δbar = self_energy(Γ, Fbar(f1, f2); physical)
    return NambuSelfEnergy{Rep}(Σ_11, Δ, Δbar, Σ_22)
end

"""
    nambu_self_energy(Γ::DiagramExpr{Rep, EffectiveActionRole}, target_or_pair; physical=true) -> NambuSelfEnergy{Rep}

Extract the 2x2 Nambu self-energy block from a 2PI effective action `DiagramExpr`,
supporting both single-family BEC `ψ` and spin-singlet BCS `(ψ_up, ψ_dn)`.
"""
function nambu_self_energy(
    Γ::DiagramExpr{Rep,EffectiveActionRole}, target_or_pair; physical::Bool=true
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    if target_or_pair isa Tuple && length(target_or_pair) == 2
        return self_energy(Γ, target_or_pair; physical)
    end
    f = target_or_pair
    Σ_n = self_energy(Γ, G(f); physical)
    Δ = self_energy(Γ, F(f); physical)
    Δbar = self_energy(Γ, Fbar(f); physical)
    return NambuSelfEnergy{Rep}(Σ_n, Δ, Δbar, Σ_n)
end

"""
    bethe_salpeter(Γ::DiagramExpr{Rep, EffectiveActionRole}, h1, h2=h1; physical=true)
    bethe_salpeter(Σ::DiagramExpr{Rep, SelfEnergyRole}, h; physical=true)

Compute the four-point Bethe-Salpeter irreducible scattering kernel by differentiating a
2PI effective action twice (or a 2PI self-energy once) with respect to propagator handles.

See also [`twopi_action`](@ref), [`self_energy`](@ref), [`δ`](@ref).
"""
function bethe_salpeter(
    Γ::DiagramExpr{Rep,EffectiveActionRole}, t1=nothing, t2=t1; physical::Bool=true
)::DiagramExpr{Rep,BetheSalpeterRole} where {Rep<:AbstractDiagramRep}
    h1 = if t1 === nothing
        length(Γ.families) == 1 || throw(
            ArgumentError(
                "multi-family 2PI DiagramExpr requires explicit targets in bethe_salpeter",
            ),
        )
        G(only(Γ.families))
    else
        _to_propagator_handle(t1)
    end
    h2 = t2 === nothing ? h1 : _to_propagator_handle(t2)
    d1 = vary(Γ, h1; physical=false)
    d2 = vary(d1, h2; physical=false)
    return physical ? physical_project(d2) : d2
end

function bethe_salpeter(
    Σ::DiagramExpr{Rep,SelfEnergyRole}, target=nothing; physical::Bool=true
)::DiagramExpr{Rep,BetheSalpeterRole} where {Rep<:AbstractDiagramRep}
    h = if target === nothing
        length(Σ.families) == 1 || throw(
            ArgumentError(
                "multi-family SelfEnergy DiagramExpr requires explicit target in bethe_salpeter",
            ),
        )
        G(only(Σ.families))
    else
        _to_propagator_handle(target)
    end
    d = vary(Σ, h; physical=false)
    return physical ? physical_project(d) : d
end

#########################
#  Unified DiagramExpr Convenience Builders on QExpr
#########################

function _default_target_family(S::QExpr, target)::FieldFamily{Mixed}
    if target !== nothing
        return _to_mixed_fam(target)
    end
    fams = FieldFamily{Mixed}[]
    for (mono, _) in S.terms
        for fa in mono.fields
            fm = _to_mixed_fam(fa)
            fm in fams || push!(fams, fm)
        end
    end
    length(fams) == 1 || throw(
        ArgumentError(
            "multi-family action requires explicit `target` family (found $(length(fams)) families)",
        ),
    )
    return only(fams)
end

function _two_point_rotated_ext_pairs(
    fam::FieldFamily{Mixed},
    amputated::Bool,
    basis::AbstractContourBasis=SymmetricRAK(),
    has_matsubara::Bool=false,
)::Vector{Tuple{FieldAtom,FieldAtom}}
    if _is_pm_basis(basis)
        p_u = FieldAtom(
            fam.name,
            fam.stats,
            fam.kind,
            fam.self_conjugate,
            Int16(fam.charge),
            fam.indices,
            Orientation.Unbarred,
            Forward,
            SymIndex[],
            LOCAL_COORD,
            Regularization.Zero,
            DerivativeMultiIndex(),
            SymIndex[],
        )
        m_u = reconstruct_atom(p_u; branch=Backward)
        p_b = fam.self_conjugate ? p_u : bar(p_u)
        m_b = fam.self_conjugate ? m_u : bar(m_u)
        pairs = if amputated
            Tuple{FieldAtom,FieldAtom}[(p_b, p_u), (m_b, m_u), (p_b, m_u), (m_b, p_u)]
        else
            Tuple{FieldAtom,FieldAtom}[(p_u, p_b), (m_u, m_b), (p_u, m_b), (m_u, p_b)]
        end
        if has_matsubara
            M_u = reconstruct_atom(p_u; branch=Matsubara)
            M_b = fam.self_conjugate ? M_u : bar(M_u)
            if amputated
                push!(pairs, (M_b, M_u), (p_b, M_u), (M_b, p_u))
            else
                push!(pairs, (M_u, M_b), (p_u, M_b), (M_u, p_b))
            end
        end
        return pairs
    end
    s1_u = FieldAtom(
        fam.name,
        fam.stats,
        fam.kind,
        fam.self_conjugate,
        Int16(fam.charge),
        fam.indices,
        Orientation.Unbarred,
        ROTATED_FIRST,
        SymIndex[],
        LOCAL_COORD,
        Regularization.Zero,
        DerivativeMultiIndex(),
        SymIndex[],
    )
    s2_u = reconstruct_atom(s1_u; branch=ROTATED_SECOND)
    s1_b = fam.self_conjugate ? s1_u : bar(s1_u)
    s2_b = fam.self_conjugate ? s2_u : bar(s2_u)
    is_fermion = fam.stats === FieldStatistics.Fermionic
    pairs = if !is_fermion
        # Boson RAK (slot 1 = q, slot 2 = c):
        #   amputated Σ: (q_b, c_u)=R, (c_b, q_u)=A, (q_b, q_u)=K
        #   unamputated G: (c_u, q_b)=R, (q_u, c_b)=A, (c_u, c_b)=K
        if amputated
            Tuple{FieldAtom,FieldAtom}[(s1_b, s2_u), (s2_b, s1_u), (s1_b, s1_u)]
        else
            Tuple{FieldAtom,FieldAtom}[(s2_u, s1_b), (s1_u, s2_b), (s2_u, s2_b)]
        end
    elseif fam.self_conjugate || _is_majorana_basis(basis)
        # Majorana RAK:
        #   amputated Σ: (2,1)=R, (1,2)=A, (2,2)=K
        #   unamputated G: (1,2)=R, (2,1)=A, (1,1)=K
        if amputated
            Tuple{FieldAtom,FieldAtom}[(s2_b, s1_u), (s1_b, s2_u), (s2_b, s2_u)]
        else
            Tuple{FieldAtom,FieldAtom}[(s1_u, s2_b), (s2_u, s1_b), (s1_u, s1_b)]
        end
    else
        # Larkin-Ovchinnikov complex fermions: upper-triangular [R K; 0 A]
        #   amputated Σ: (1_b, 1_u)=R, (2_b, 2_u)=A, (1_b, 2_u)=K
        #   unamputated G: (1_u, 1_b)=R, (2_u, 2_b)=A, (1_u, 2_b)=K
        if amputated
            Tuple{FieldAtom,FieldAtom}[(s1_b, s1_u), (s2_b, s2_u), (s1_b, s2_u)]
        else
            Tuple{FieldAtom,FieldAtom}[(s1_u, s1_b), (s2_u, s2_b), (s1_u, s2_b)]
        end
    end
    if has_matsubara
        M_u = reconstruct_atom(s1_u; branch=Matsubara)
        M_b = fam.self_conjugate ? M_u : bar(M_u)
        if !is_fermion
            # Boson RAK: slot 1 = q, slot 2 = c
            if amputated
                push!(pairs, (M_b, M_u), (s1_b, M_u), (M_b, s1_u))
            else
                push!(pairs, (M_u, M_b), (s2_u, M_b), (M_u, s2_b))
            end
        elseif fam.self_conjugate || _is_majorana_basis(basis)
            # Majorana RAK: slot 1 = c, slot 2 = q
            if amputated
                push!(pairs, (M_b, M_u), (s2_b, M_u), (M_b, s2_u))
            else
                push!(pairs, (M_u, M_b), (s1_u, M_b), (M_u, s1_b))
            end
        else
            # Larkin-Ovchinnikov complex fermions:
            #   unbarred: slot 1 = c, slot 2 = q; barred: slot 1 = q, slot 2 = c
            if amputated
                push!(pairs, (M_b, M_u), (s1_b, M_u), (M_b, s2_u))
            else
                push!(pairs, (M_u, M_b), (s1_u, M_b), (M_u, s2_b))
            end
        end
    end
    return pairs
end

@noinline function self_energy_normalized(
    S::QExpr,
    orders::UnitRange{Int},
    fam::FieldFamily{Mixed},
    propagators::AbstractPropagatorRule,
    c_obj::StoredContour,
    b_obj::StoredContourBasis,
    skeleton::Bool,
    physical::Bool,
    check_charge::Bool,
)::DiagramExpr{CoordinateRep,SelfEnergyRole}
    has_mat = any(b -> is_imaginary(c_obj, b), branches(c_obj))
    pairs = _two_point_rotated_ext_pairs(fam, true, b_obj, has_mat)
    is_f, is_r = _infer_action_fermion_flags(S)
    cmeta = contour_meta(c_obj, b_obj; is_fermion=is_f, is_real=is_r)
    acc = zero(DiagramExpr{CoordinateRep,SelfEnergyRole})
    for (op1, op2) in pairs
        part = _correlator_with_cb(
            SelfEnergyRole,
            S,
            (op1, op2),
            orders,
            true,
            true,
            true,
            false,
            skeleton,
            physical,
            propagators,
            c_obj,
            b_obj,
            cmeta,
            check_charge,
        )
        acc = isempty(acc) ? part : (acc + part)
    end
    return acc
end

"""
    self_energy(S::QExpr, order; target=nothing, propagators=DefaultPropagatorRule(), ...)
    self_energy(A::Action, order; ...)

Compute the 1PI amputated self-energy as a [`DiagramExpr`](@ref) across single orders or
order ranges (for example `1:2`).

Supports multi-coupling actions, bilocal kernels, quenched disorder, matrix and anomalous
propagators, and custom contours or bases.
"""
function self_energy(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    skeleton::Bool=false,
    physical::Bool=true,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    _validate_rep_arg(representation)
    eff_props = _resolve_anomalous_propagators(propagators, anomalous)
    orders = order isa Int ? (order:order) : UnitRange{Int}(first(order), last(order))
    fam = _default_target_family(S, target)
    acc = _with_resolved_cb(S, contour, basis) do c_obj, b_obj
        return self_energy_normalized(
            S, orders, fam, eff_props, c_obj, b_obj, skeleton, physical, check_charge
        )
    end
    return _finalize_diagram_rep(acc, representation)
end

"""
    propagator(S::QExpr, order; target=nothing, propagators=DefaultPropagatorRule(), ...)
    propagator(A::Action, order; ...)

Compute the connected dressed two-point propagator as a unified
[`DiagramExpr{Rep, PropagatorRole}`](@ref) across arbitrary orders (`Int` or `AbstractUnitRange`).
"""
function propagator(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    physical::Bool=true,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    _validate_rep_arg(representation)
    eff_props = _resolve_anomalous_propagators(propagators, anomalous)
    fam = _default_target_family(S, target)
    pairs = _two_point_ext_pairs_for_action(fam, false, S, basis, contour)
    acc = zero(DiagramExpr{CoordinateRep,PropagatorRole})
    for (op1, op2) in pairs
        part = _correlator_impl(
            PropagatorRole,
            S,
            (op1, op2),
            order,
            true,
            false,
            false,
            false,
            false,
            physical,
            eff_props,
            contour,
            basis,
            CoordinateRep,
            check_charge,
        )
        acc = isempty(acc) ? part : (acc + part)
    end
    return _finalize_diagram_rep(acc, representation)
end

"""
    twopi_action(S::QExpr, order; propagators=DefaultPropagatorRule(), anomalous=false, ...)
    twopi_action(A::Action, order; ...)

Compute the 2PI vacuum effective action `Γ₂[G]` as a unified
[`DiagramExpr{Rep, EffectiveActionRole}`](@ref).
"""
function twopi_action(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    physical::Bool=false,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    if anomalous
        if propagators isa PropagatorRule
            eff_props = propagators | AnomalousPropagatorRule()
            return _correlator_impl(
                EffectiveActionRole,
                S,
                (),
                order,
                true,
                false,
                false,
                true,
                false,
                physical,
                eff_props,
                contour,
                basis,
                representation,
                check_charge,
            )
        end
        throw(
            ArgumentError(
                "Cannot combine a custom AbstractPropagatorRule with anomalous=true; handle anomalous contractions inside the custom rule.",
            ),
        )
    end
    return _correlator_impl(
        EffectiveActionRole,
        S,
        (),
        order,
        true,
        false,
        false,
        true,
        false,
        physical,
        propagators,
        contour,
        basis,
        representation,
        check_charge,
    )
end

function twopi_action(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}},
    propagators::AbstractPropagatorRule;
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    physical::Bool=false,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    return twopi_action(
        S,
        order;
        propagators,
        anomalous,
        contour,
        basis,
        physical,
        representation,
        check_charge,
    )
end

"""
    effective_vertex(S::QExpr, ops::Tuple, order; ...)
    effective_vertex(A::Action, ops::Tuple, order; ...)

Compute the 1PI amputated N-point effective vertex `Γ^(N)` as a unified
[`DiagramExpr{Rep, VertexRole}`](@ref).
"""
function effective_vertex(
    S::QExpr,
    ops::Union{Tuple,AbstractVector},
    order::Union{Int,AbstractUnitRange{Int}};
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    skeleton::Bool=false,
    physical::Bool=true,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    eff_props = _resolve_anomalous_propagators(propagators, anomalous)
    return _correlator_impl(
        VertexRole,
        S,
        ops,
        order,
        true,
        true,
        true,
        false,
        skeleton,
        physical,
        eff_props,
        contour,
        basis,
        representation,
        check_charge,
    )
end

# Action forwarding for all primary diagrammatic verbs
_action_propagators(A::Action, ::Nothing) = BareCorrelator(A.S0)
_action_propagators(::Action, propagators::AbstractPropagatorRule) = propagators

function _action_default_target(A::Action, target)
    target === nothing || return target
    if !iszero(A.S_int)
        return _default_target_family(A.S_int, nothing)
    end
    return _default_target_family(A.S0, nothing)
end

function bethe_salpeter(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    target2=target,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    anomalous::Bool=false,
    contour=nothing,
    basis=nothing,
    physical::Bool=true,
    representation::_DiagramRepArg=MomentumRep,
    check_charge::Bool=true,
)
    Γ = twopi_action(
        S,
        order;
        propagators,
        anomalous,
        contour,
        basis,
        physical=false,
        representation,
        check_charge,
    )
    return bethe_salpeter(Γ, target, target2; physical)
end

function bethe_salpeter(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return bethe_salpeter(
        A.S_int,
        order;
        target=_action_default_target(A, target),
        propagators=_action_propagators(A, propagators),
        kwargs...,
    )
end

function correlator(
    A::Action,
    ops,
    order::Union{Int,AbstractUnitRange{Int}};
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return correlator(
        A.S_int, ops, order; propagators=_action_propagators(A, propagators), kwargs...
    )
end

function propagator(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return propagator(
        A.S_int,
        order;
        target=_action_default_target(A, target),
        propagators=_action_propagators(A, propagators),
        kwargs...,
    )
end

function self_energy(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return self_energy(
        A.S_int,
        order;
        target=_action_default_target(A, target),
        propagators=_action_propagators(A, propagators),
        kwargs...,
    )
end

function twopi_action(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return twopi_action(
        A.S_int, order; propagators=_action_propagators(A, propagators), kwargs...
    )
end

function twopi_action(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}},
    propagators::AbstractPropagatorRule;
    kwargs...,
)
    return twopi_action(A.S_int, order, propagators; kwargs...)
end

function effective_vertex(
    A::Action,
    ops::Union{Tuple,AbstractVector},
    order::Union{Int,AbstractUnitRange{Int}};
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return effective_vertex(
        A.S_int, ops, order; propagators=_action_propagators(A, propagators), kwargs...
    )
end

#########################
#  2PI Condensate 1-Point EOM, Vacuum Contraction, Nambu Dyson & 4-Point Bethe-Salpeter Resummation
#########################

"""
    OnePointEOM{Rep}

Complete 2PI condensate equation of motion combining the tree-level classical saddle
`δS/δφ_q` (`tree::QExpr`) and the 2PI quantum-fluctuation source `δΓ₂/δφ_q`
(`quantum::DiagramExpr{Rep, VertexRole}`).
"""
struct OnePointEOM{Rep<:AbstractDiagramRep}
    tree::QExpr
    quantum::DiagramExpr{Rep,VertexRole}
end

Base.iszero(e::OnePointEOM) = iszero(e.tree) && iszero(e.quantum)
function Base.isequal(a::OnePointEOM{R}, b::OnePointEOM{R})::Bool where {R}
    return isequal(a.tree, b.tree) && isequal(a.quantum, b.quantum)
end
Base.:(==)(a::OnePointEOM, b::OnePointEOM) = isequal(a, b)
function Base.hash(e::OnePointEOM, h::UInt)
    return hash(OnePointEOM, hash(e.quantum, hash(e.tree, h)))
end
function Base.show(io::IO, e::OnePointEOM{Rep}) where {Rep}
    print(
        io,
        "OnePointEOM{",
        nameof(Rep),
        "}(tree=",
        length(e.tree.terms),
        " terms, quantum=",
        length(e.quantum),
        " diagrams)",
    )
    return nothing
end
function substitute(e::OnePointEOM{Rep}, rules::Pair...)::OnePointEOM{Rep} where {Rep}
    return OnePointEOM{Rep}(substitute(e.tree, rules...), substitute(e.quantum, rules...))
end
function simplify(e::OnePointEOM{Rep})::OnePointEOM{Rep} where {Rep}
    return OnePointEOM{Rep}(simplify(e.tree), simplify(e.quantum))
end

"""
    one_point_eom(S::QExpr, Γ2::DiagramExpr{Rep, EffectiveActionRole}, φ; mode=VariationMode.Partial, physical=true) -> OnePointEOM{Rep}
    one_point_eom(A::Action, Γ2::DiagramExpr{Rep, EffectiveActionRole}, φ; mode=VariationMode.Partial, physical=true) -> OnePointEOM{Rep}

Derive the complete 2PI condensate equation of motion
`δS/δφ_q + δΓ₂/δφ_q = 0`, pairing the tree-level Gross-Pitaevskii/saddle term with the
2PI quantum-fluctuation source `δ(Γ2, φ; mode=mode)`.
"""
function one_point_eom(
    S::QExpr,
    Γ2::DiagramExpr{Rep,EffectiveActionRole},
    φ::Union{CFieldFamily,CFieldAtom};
    mode::VariationMode.T=VariationMode.Partial,
    physical::Bool=true,
)::OnePointEOM{Rep} where {Rep<:AbstractDiagramRep}
    tree = one_point_eom(S, φ)
    # Match `one_point_eom(S, φ)` orientation: for complex c-fields vary w.r.t. bar(φ_q)
    # to obtain the EOM for φ; for real c-fields vary w.r.t. φ_q.
    φ_fam = φ isa CFieldFamily ? φ : φ.family
    φ_q_base = CFieldAtom(φ_fam; branch=ROTATED_FIRST)
    φ_q = if φ isa CFieldFamily
        φ.real ? φ_q_base : bar(φ_q_base)
    elseif is_unbranched(φ.branch)
        at_branch(φ, ROTATED_FIRST)
    else
        φ
    end
    q_raw = δ(Γ2, φ_q; mode=mode)
    q_part = if physical
        qp = physical_project(q_raw)
        # On the physical saddle-point branch, residual quantum condensate components vanish.
        sub_rules = φ_fam.real ? (φ_q_base => 0,) : (φ_q_base => 0, bar(φ_q_base) => 0)
        substitute(qp, sub_rules...)
    else
        q_raw
    end
    return OnePointEOM{Rep}(tree, q_part)
end

function one_point_eom(
    A::Action,
    Γ2::DiagramExpr{Rep,EffectiveActionRole},
    φ::Union{CFieldFamily,CFieldAtom};
    mode::VariationMode.T=VariationMode.Partial,
    physical::Bool=true,
)::OnePointEOM{Rep} where {Rep<:AbstractDiagramRep}
    return one_point_eom(
        A.S_bg + A.S_lin + A.S0 + A.S_int, Γ2, φ; mode=mode, physical=physical
    )
end

"""
    contract_vacuum(Γ::DiagramExpr{Rep, EffectiveActionRole}; rules=DEFAULT_TENSOR_RULES)

Contract all closed internal symmetry index loops (`O(N)`, `SU(N)`, Lorentz) inside a 2PI
vacuum functional `Γ₂[G]`, reducing tensor traces to exact `DimPoly` polynomials in `N`
ready for `large_n_order` and `truncate_large_n`.
"""
function contract_vacuum(
    Γ::DiagramExpr{Rep,EffectiveActionRole};
    rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES,
)::DiagramExpr{Rep,EffectiveActionRole} where {Rep<:AbstractDiagramRep}
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in Γ.terms
        sk = k.graph.skeleton
        all_ts = TensorAtom[]
        append!(all_ts, sk.vertex_tensors)
        for t in sk.edge_tensors
            if t.species === TensorSpecies.DiagEdge && length(t.indices) == 2
                if t.name === :η
                    push!(all_ts, to_tensor_atom(Metric(t.indices[1], t.indices[2])))
                else
                    push!(all_ts, to_tensor_atom(Delta(t.indices[1], t.indices[2])))
                end
            else
                push!(all_ts, t)
            end
        end
        sk_w = if isempty(all_ts)
            one(WeightExpr)
        else
            WeightExpr(
                contract_tensors(
                    TensorExpr(Pair{Vector{TensorAtom},DimPoly}[all_ts => one(DimPoly)]);
                    rules=rules,
                ),
            )
        end
        total_w = contract_tensors(canonicalize_indices(w * sk_w); rules=rules)
        iszero(total_w) && continue
        ng, csgn = canonicalize_graph_signed(
            Int(k.graph.n_vertices),
            Int(k.graph.n_sites),
            k.graph.legs,
            k.graph.edges,
            EMPTY_INDEX_SKELETON,
        )
        nk = DiagramKey{Rep}(ng, k.momentum)
        sw = csgn == Int8(1) ? total_w : -total_w
        merged = get(out, nk, zero(WeightExpr)) + sw
        if iszero(merged)
            delete!(out, nk)
        else
            out[nk] = merged
        end
    end
    return DiagramExpr{Rep,EffectiveActionRole}(
        out, Γ.is_physical, copy(Γ.families), Γ.contour, copy(Γ.resummed)
    )
end

"""
    NambuResummedPropagator{Rep}

Symbolic 2x2 Nambu-Gor'kov Dyson resummation `G_Nambu = G0_Nambu + G0_Nambu Σ_Nambu G_Nambu`
coupling normal (`G`) and anomalous (`F`, `Fbar`) propagators.
"""
struct NambuResummedPropagator{Rep<:AbstractDiagramRep}
    name::Symbol
    family1::FieldFamily{Mixed}
    family2::FieldFamily{Mixed}
    self_energy::NambuSelfEnergy{Rep}
    contour::ContourMeta
end

function Base.isequal(
    a::NambuResummedPropagator{R}, b::NambuResummedPropagator{R}
)::Bool where {R}
    return a.name === b.name &&
           isequal(a.family1, b.family1) &&
           isequal(a.family2, b.family2) &&
           isequal(a.self_energy, b.self_energy) &&
           isequal(a.contour, b.contour)
end
Base.:(==)(a::NambuResummedPropagator, b::NambuResummedPropagator) = isequal(a, b)
function Base.hash(W::NambuResummedPropagator, h::UInt)
    return hash(
        NambuResummedPropagator,
        hash(
            W.contour,
            hash(W.self_energy, hash(W.family2, hash(W.family1, hash(W.name, h)))),
        ),
    )
end
function Base.show(io::IO, W::NambuResummedPropagator{Rep}) where {Rep}
    print(
        io,
        "NambuResummedPropagator{",
        nameof(Rep),
        "}(",
        W.name,
        ", (",
        name(W.family1),
        ", ",
        name(W.family2),
        "))",
    )
    return nothing
end

function dyson_resum(
    bare, Σ::NambuSelfEnergy{Rep}; name::Symbol=:G_nambu
)::NambuResummedPropagator{Rep} where {Rep<:AbstractDiagramRep}
    f1, f2 = if bare isa Tuple && length(bare) == 2
        (_to_mixed_fam(bare[1]), _to_mixed_fam(bare[2]))
    else
        m = _to_mixed_fam(bare)
        (m, m)
    end
    return NambuResummedPropagator{Rep}(name, f1, f2, Σ, Σ.normal.contour)
end

"""
    NambuPropagator{Rep}

Concrete 2x2 Nambu-Gor'kov propagator block `(normal, anomalous, anomalous_bar, normal_transpose)`
returned by [`dyson_expand`](@ref) on a [`NambuResummedPropagator`](@ref).

Supports [`component`](@ref) / `getindex` (`NormalBlock`, `AnomalousBlock`,
`AnomalousBarBlock`, `NormalTransposeBlock`) and [`matrix`](@ref).
"""
struct NambuPropagator{Rep<:AbstractDiagramRep}
    normal::DiagramExpr{Rep,PropagatorRole}
    anomalous::DiagramExpr{Rep,PropagatorRole}
    anomalous_bar::DiagramExpr{Rep,PropagatorRole}
    normal_transpose::DiagramExpr{Rep,PropagatorRole}
end

function Base.isequal(a::NambuPropagator{Rep}, b::NambuPropagator{Rep})::Bool where {Rep}
    return isequal(a.normal, b.normal) &&
           isequal(a.anomalous, b.anomalous) &&
           isequal(a.anomalous_bar, b.anomalous_bar) &&
           isequal(a.normal_transpose, b.normal_transpose)
end
Base.:(==)(a::NambuPropagator, b::NambuPropagator) = isequal(a, b)
function Base.hash(x::NambuPropagator, h::UInt)
    return hash(
        NambuPropagator,
        hash(
            x.normal_transpose, hash(x.anomalous_bar, hash(x.anomalous, hash(x.normal, h)))
        ),
    )
end
function Base.show(io::IO, Gp::NambuPropagator{Rep}) where {Rep}
    print(
        io,
        "NambuPropagator{",
        nameof(Rep),
        "}(normal=",
        length(Gp.normal),
        ", anomalous=",
        length(Gp.anomalous),
        ", anomalous_bar=",
        length(Gp.anomalous_bar),
        ", normal_transpose=",
        length(Gp.normal_transpose),
        ")",
    )
    return nothing
end

component(Gp::NambuPropagator, ::NormalBlock) = Gp.normal
component(Gp::NambuPropagator, ::AnomalousBlock) = Gp.anomalous
component(Gp::NambuPropagator, ::AnomalousBarBlock) = Gp.anomalous_bar
component(Gp::NambuPropagator, ::NormalTransposeBlock) = Gp.normal_transpose
function component(Gp::NambuPropagator, which::AbstractComponent)
    return throw(
        ArgumentError(
            "unknown NambuPropagator component $(typeof(which)); expected NormalBlock, AnomalousBlock, AnomalousBarBlock, or NormalTransposeBlock",
        ),
    )
end
Base.getindex(Gp::NambuPropagator, which::ComponentArg) = component(Gp, which)

function matrix(Gp::NambuPropagator{Rep}) where {Rep}
    return DiagramExpr{Rep,PropagatorRole}[
        Gp.normal Gp.anomalous
        Gp.anomalous_bar Gp.normal_transpose
    ]
end

function matrix(W::NambuResummedPropagator{MomentumRep})
    return matrix(dyson_expand(W; max_order=1))
end
function component(W::NambuResummedPropagator{MomentumRep}, which::AbstractComponent)
    return component(dyson_expand(W; max_order=1), which)
end
function Base.getindex(W::NambuResummedPropagator{MomentumRep}, which::ComponentArg)
    return component(W, which)
end

function _split_rak_terms(d::DiagramExpr{MomentumRep,SelfEnergyRole})
    ins_R = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_A = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_K = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_other = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    for (k, w) in weighted_pairs(d)
        comp = _two_point_component(k.graph, SelfEnergyRole)
        if comp === PropagatorComponent.Retarded
            push!(ins_R, (k, w))
        elseif comp === PropagatorComponent.Advanced
            push!(ins_A, (k, w))
        elseif comp === PropagatorComponent.Keldysh
            push!(ins_K, (k, w))
        else
            push!(ins_other, (k, w))
        end
    end
    return (ins_R, ins_A, ins_K, ins_other)
end

function _accumulate_nambu_dyson_chain!(
    out::Dict{DiagramKey{MomentumRep},WeightExpr},
    bare_fams::Vector{FieldFamily{Mixed}},
    bare_specs::Vector{PropagatorLineSpec},
    out_comp::PropagatorComponent.T,
    bare_comps::Vector{PropagatorComponent.T},
    chosen_terms::Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
)
    total_w = one(WeightExpr)
    total_verts = 0
    all_edges = PropagatorEdge[]
    site_cursor = 1
    prev_exit_site = 1
    m = length(chosen_terms)
    for ci in 1:m
        k_i, w_i = chosen_terms[ci]
        total_w = total_w * w_i
        gi = k_i.graph
        total_verts += Int(gi.n_vertices)
        offset = site_cursor
        site_cursor += Int(gi.n_sites)
        in_site = isempty(gi.legs) ? (offset + 1) : (offset + Int(gi.legs[1].site))
        out_site = length(gi.legs) >= 2 ? (offset + Int(gi.legs[2].site)) : in_site
        _, _, fl_e, fr_e = dyson_external_legs(
            bare_fams[ci], bare_comps[ci], UInt16(prev_exit_site), UInt16(in_site)
        )
        push!(
            all_edges,
            PropagatorEdge(
                UInt16(prev_exit_site),
                UInt16(in_site),
                fl_e,
                fr_e,
                bare_spec_with_component(bare_specs[ci], bare_comps[ci]),
                UInt16(0),
            ),
        )
        for e in gi.edges
            push!(
                all_edges,
                PropagatorEdge(
                    UInt16(Int(e.src_site) + offset),
                    UInt16(Int(e.dst_site) + offset),
                    e.src_field,
                    e.dst_field,
                    e.spec,
                    UInt16(0),
                ),
            )
        end
        prev_exit_site = out_site
    end
    site_cursor += 1
    right_site = site_cursor
    _, _, fl_end, fr_end = dyson_external_legs(
        bare_fams[m + 1], bare_comps[m + 1], UInt16(prev_exit_site), UInt16(right_site)
    )
    push!(
        all_edges,
        PropagatorEdge(
            UInt16(prev_exit_site),
            UInt16(right_site),
            fl_end,
            fr_end,
            bare_spec_with_component(bare_specs[m + 1], bare_comps[m + 1]),
            UInt16(0),
        ),
    )
    l1, _, _, _ = dyson_external_legs(bare_fams[1], out_comp, UInt16(1), UInt16(right_site))
    _, l2, _, _ = dyson_external_legs(
        bare_fams[m + 1], out_comp, UInt16(1), UInt16(right_site)
    )
    gm, csgn = canonicalize_graph_signed(
        total_verts, site_cursor, ExternalLeg[l1, l2], all_edges
    )
    km = DiagramKey{MomentumRep}(gm, route_graph_momenta(gm))
    sw = csgn == Int8(1) ? total_w : -total_w
    if haskey(out, km)
        merged = out[km] + sw
        if iszero(merged)
            delete!(out, km)
        else
            out[km] = merged
        end
    else
        out[km] = sw
    end
    return nothing
end

function _expand_nambu_path_terms!(
    out::Dict{DiagramKey{MomentumRep},WeightExpr},
    bare_fams::Vector{FieldFamily{Mixed}},
    bare_specs::Vector{PropagatorLineSpec},
    out_comp::PropagatorComponent.T,
    bare_comps::Vector{PropagatorComponent.T},
    slot_lists::Vector{Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}},
)
    m = length(slot_lists)
    any(isempty, slot_lists) && return nothing
    choice = ones(Int, m)
    chosen = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}(undef, m)
    while true
        for ci in 1:m
            chosen[ci] = slot_lists[ci][choice[ci]]
        end
        _accumulate_nambu_dyson_chain!(
            out, bare_fams, bare_specs, out_comp, bare_comps, chosen
        )
        pos = m
        while pos >= 1
            choice[pos] += 1
            choice[pos] <= length(slot_lists[pos]) && break
            choice[pos] = 1
            pos -= 1
        end
        pos == 0 && break
    end
    return nothing
end

function _nambu_dyson_block(
    W::NambuResummedPropagator{MomentumRep},
    a::Int,
    b::Int,
    max_order::Int,
    rak_blocks::Matrix{
        Tuple{
            Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
            Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
            Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
            Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
        },
    },
    is_rak::Bool,
    fams::Tuple{FieldFamily{Mixed},FieldFamily{Mixed}},
    specs::Tuple{PropagatorLineSpec,PropagatorLineSpec},
    out_fams::Vector{FieldFamily{Mixed}},
)::DiagramExpr{MomentumRep,PropagatorRole}
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    # Order 0: bare diagonal propagator G_{0,aa} only on diagonal blocks (a == b)
    if a == b
        fam0 = fams[a]
        spec0 = specs[a]
        bare_comps0 = if is_rak
            PropagatorComponent.T[
                PropagatorComponent.Retarded,
                PropagatorComponent.Advanced,
                PropagatorComponent.Keldysh,
            ]
        else
            PropagatorComponent.T[spec0.component]
        end
        for comp in bare_comps0
            l1, l2, fl, fr = dyson_external_legs(fam0, comp, UInt16(1), UInt16(2))
            edges0 = PropagatorEdge[PropagatorEdge(
                UInt16(1),
                UInt16(2),
                fl,
                fr,
                bare_spec_with_component(spec0, comp),
                UInt16(1),
            )]
            g0 = canonicalize_graph(0, 2, ExternalLeg[l1, l2], edges0)
            out[DiagramKey{MomentumRep}(g0, route_graph_momenta(g0))] = one(WeightExpr)
        end
    end

    # Orders 1..max_order: exact 2x2 Nambu matrix product summing over all intermediate
    # Nambu indices s_1, ..., s_{m-1} ∈ {1, 2} with s_0 = a and s_m = b.
    for m in 1:max_order
        n_mid = m - 1
        n_paths = 1 << n_mid
        path = Vector{Int}(undef, m + 1)
        path[1] = a
        path[m + 1] = b
        for mask in 0:(n_paths - 1)
            for k in 1:n_mid
                path[k + 1] = ((mask >> (k - 1)) & 1) + 1
            end
            bare_fams = FieldFamily{Mixed}[fams[path[j]] for j in 1:(m + 1)]
            bare_specs = PropagatorLineSpec[specs[path[j]] for j in 1:(m + 1)]
            if is_rak
                s_R = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                    rak_blocks[path[j], path[j + 1]][1] for j in 1:m
                ]
                s_A = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                    rak_blocks[path[j], path[j + 1]][2] for j in 1:m
                ]
                s_K = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                    rak_blocks[path[j], path[j + 1]][3] for j in 1:m
                ]
                # Retarded chain
                _expand_nambu_path_terms!(
                    out,
                    bare_fams,
                    bare_specs,
                    PropagatorComponent.Retarded,
                    fill(PropagatorComponent.Retarded, m + 1),
                    s_R,
                )
                # Advanced chain
                _expand_nambu_path_terms!(
                    out,
                    bare_fams,
                    bare_specs,
                    PropagatorComponent.Advanced,
                    fill(PropagatorComponent.Advanced, m + 1),
                    s_A,
                )
                # Keldysh chain (exact Langreth product rule)
                for k_bare in 1:(m + 1)
                    bcomps = PropagatorComponent.T[
                        if j < k_bare
                            PropagatorComponent.Retarded
                        elseif j == k_bare
                            PropagatorComponent.Keldysh
                        else
                            PropagatorComponent.Advanced
                        end for j in 1:(m + 1)
                    ]
                    slists = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                        j < k_bare ? s_R[j] : s_A[j] for j in 1:m
                    ]
                    _expand_nambu_path_terms!(
                        out,
                        bare_fams,
                        bare_specs,
                        PropagatorComponent.Keldysh,
                        bcomps,
                        slists,
                    )
                end
                for k_ins in 1:m
                    bcomps = PropagatorComponent.T[
                        if j <= k_ins
                            PropagatorComponent.Retarded
                        else
                            PropagatorComponent.Advanced
                        end for j in 1:(m + 1)
                    ]
                    slists = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                        j < k_ins ? s_R[j] : (j == k_ins ? s_K[j] : s_A[j]) for j in 1:m
                    ]
                    _expand_nambu_path_terms!(
                        out,
                        bare_fams,
                        bare_specs,
                        PropagatorComponent.Keldysh,
                        bcomps,
                        slists,
                    )
                end
            else
                s_all = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                    vcat(
                        rak_blocks[path[j], path[j + 1]][1],
                        rak_blocks[path[j], path[j + 1]][2],
                        rak_blocks[path[j], path[j + 1]][3],
                        rak_blocks[path[j], path[j + 1]][4],
                    ) for j in 1:m
                ]
                _expand_nambu_path_terms!(
                    out,
                    bare_fams,
                    bare_specs,
                    specs[a].component,
                    PropagatorComponent.T[specs[path[j]].component for j in 1:(m + 1)],
                    s_all,
                )
            end
        end
    end
    return DiagramExpr{MomentumRep,PropagatorRole}(
        out, true, copy(out_fams), W.contour, EMPTY_RESUMMED
    )
end

function dyson_expand(
    W::NambuResummedPropagator{MomentumRep}; max_order::Int=1
)::NambuPropagator{MomentumRep}
    max_order >= 0 || throw(ArgumentError("max_order must be non-negative, got $max_order"))
    Σ = W.self_energy
    rak_blocks = [
        _split_rak_terms(Σ.normal) _split_rak_terms(Σ.anomalous)
        _split_rak_terms(Σ.anomalous_bar) _split_rak_terms(Σ.normal_transpose)
    ]
    is_rak =
        all(b -> isempty(b[4]), rak_blocks) &&
        any(b -> !isempty(b[1]) || !isempty(b[2]) || !isempty(b[3]), rak_blocks)
    fams = (W.family1, W.family2)
    specs = (_bare_line_from_arg(G(W.family1)), _bare_line_from_arg(G(W.family2)))
    out_fams = FieldFamily{Mixed}[W.family1]
    W.family2 in out_fams || push!(out_fams, W.family2)
    for blk in (Σ.normal, Σ.anomalous, Σ.anomalous_bar, Σ.normal_transpose)
        for f in blk.families
            f in out_fams || push!(out_fams, f)
        end
    end
    g11 = _nambu_dyson_block(W, 1, 1, max_order, rak_blocks, is_rak, fams, specs, out_fams)
    g12 = _nambu_dyson_block(W, 1, 2, max_order, rak_blocks, is_rak, fams, specs, out_fams)
    g21 = _nambu_dyson_block(W, 2, 1, max_order, rak_blocks, is_rak, fams, specs, out_fams)
    g22 = _nambu_dyson_block(W, 2, 2, max_order, rak_blocks, is_rak, fams, specs, out_fams)
    return NambuPropagator{MomentumRep}(g11, g12, g21, g22)
end

#########################
#  Analytic Ansatz `substitute` -> `Symbolics.Num`, `fdt_ansatz`, & Symbolic `WignerRep{1}`
#########################

"""
    FDTAnsatz{FDisp, TB, TM, TΓ}

Equilibrium Fluctuation-Dissipation Theorem propagator ansatz for analytic symbolic
substitution into momentum-space [`DiagramExpr`](@ref)s via `substitute(Σ, ansatz)`.
"""
struct FDTAnsatz{FDisp,TB,TM,TΓ}
    family::FieldFamily{Mixed}
    dispersion::FDisp
    β::TB
    μ::TM
    Γ::TΓ
end

function Base.show(io::IO, a::FDTAnsatz)
    print(io, "FDTAnsatz(", name(a.family), ", β=", a.β, ", μ=", a.μ, ", Γ=", a.Γ, ")")
    return nothing
end

"""
    fdt_ansatz(family; β, μ=0, dispersion=p -> p^2, Γ=Symbolics.variable(:η)) -> FDTAnsatz

Construct an equilibrium FDT propagator ansatz for `family` yielding symbolic
`G^R(ω, p) = 1 / (ω - ε(p) + μ + i Γ / 2)`, `G^A = (G^R)^*`, and
`G^K = F_eq(ω) * (G^R - G^A)` with `F_eq(ω) = coth(β ω / 2)` (bosons) or
`tanh(β ω / 2)` (fermions) when substituted into a momentum-space [`DiagramExpr`](@ref).
"""
function fdt_ansatz(family; β, μ=0, dispersion=p -> p^2, Γ=Symbolics.variable(:η))
    fam = _to_mixed_fam(family)
    return FDTAnsatz(fam, dispersion, β, μ, Γ)
end

function _eval_linear_momentum_symbolic(m::LinearMomentum, sym_vars::Vector{Num})::Num
    acc = Num(0)
    for j in 1:min(length(m), length(sym_vars))
        c = m[j]
        iszero(c) && continue
        acc = acc + (isone(denominator(c)) ? Int(numerator(c)) : c) * sym_vars[j]
    end
    return acc
end

function _eval_mom_monomial_symbolic(
    mm::MomentumMonomial, p_vars::Vector{Num}, ω_vars::Vector{Num}
)::Num
    isempty(mm.factors) && return Num(1)
    acc = Num(1)
    for f in mm.factors
        v = if f.axis === :t
            _eval_linear_momentum_symbolic(f.momentum, ω_vars)
        else
            _eval_linear_momentum_symbolic(f.momentum, p_vars)
        end
        acc = acc * v
    end
    return acc
end

function _eval_ansatz_edge(ansatz::FDTAnsatz, comp::PropagatorComponent.T, ω::Num, p::Num)
    ε = ansatz.dispersion(p) - ansatz.μ
    if comp === PropagatorComponent.Retarded
        return inv(ω - ε + im * ansatz.Γ / 2)
    elseif comp === PropagatorComponent.Advanced
        return inv(ω - ε - im * ansatz.Γ / 2)
    elseif comp === PropagatorComponent.Keldysh
        GR = inv(ω - ε + im * ansatz.Γ / 2)
        GA = inv(ω - ε - im * ansatz.Γ / 2)
        x = ansatz.β * ω / 2
        F_eq = is_fermionic(ansatz.family) ? tanh(x) : coth(x)
        return F_eq * (GR - GA)
    end
    return throw(
        ArgumentError(
            "fdt_ansatz does not support propagator component $(propagator_component_tag(comp)); expected Retarded, Advanced, or Keldysh",
        ),
    )
end

function _check_single_component_for_symbolic_sub(
    d::DiagramExpr{MomentumRep,Role}
) where {Role}
    if Role === SelfEnergyRole || Role === PropagatorRole
        seen = Set{PropagatorComponent.T}()
        for (k, w) in weighted_pairs(d)
            iszero(w) && continue
            push!(seen, _two_point_component(k.graph, Role))
        end
        if length(seen) > 1
            throw(
                ArgumentError(
                    "symbolic propagator substitution requires a single component (for example `Σ[Retarded]`); found multiple components $(collect(seen))",
                ),
            )
        end
    end
    return nothing
end

"""
    substitute(d::DiagramExpr{MomentumRep}, ansatz::FDTAnsatz...)
    substitute(d::DiagramExpr{MomentumRep}, rules::Pair{<:Any,<:Function}...)

Substitute one or more analytic [`FDTAnsatz`](@ref) objects (matched per species) or
component callable rules (`Retarded => (ω, p) -> ...`, `Advanced => ...`, `Keldysh => ...`)
into a single-component momentum-space [`DiagramExpr`](@ref), returning an exact
`Symbolics.Num` (or `Complex{Symbolics.Num}`) integrand over the diagram's routed external
and loop `(ω, p)` variables.
"""
function substitute(
    d::DiagramExpr{MomentumRep,Role}, ansatz1::FDTAnsatz, rest::FDTAnsatz...
) where {Role<:AbstractDiagramRole}
    isempty(d) && return Num(0)
    _check_single_component_for_symbolic_sub(d)
    ansatzes = (ansatz1, rest...)
    return _substitute_edge_fn(d) do e, ω_e, p_e
        efam = e.src_field.family
        matched = nothing
        for a in ansatzes
            if isequal(a.family, efam)
                matched = a
                break
            end
        end
        matched === nothing && throw(
            ArgumentError(
                "no FDTAnsatz supplied for field species `$(name(efam))` (supplied: $(join([string(name(a.family)) for a in ansatzes], ", ")))",
            ),
        )
        return _eval_ansatz_edge(matched, e.spec.component, ω_e, p_e)
    end
end

function substitute(
    d::DiagramExpr{MomentumRep,Role},
    r1::Pair{<:Any,<:Function},
    rest::Pair{<:Any,<:Function}...,
) where {Role<:AbstractDiagramRole}
    isempty(d) && return Num(0)
    _check_single_component_for_symbolic_sub(d)
    rmap = Dict{PropagatorComponent.T,Function}()
    for (k, fn) in (r1, rest...)
        k isa ComponentArg || throw(
            ArgumentError(
                "analytic function substitution on DiagramExpr requires an AbstractComponent selector on LHS, got $(typeof(k))",
            ),
        )
        rmap[to_propagator_component(as_component(k))] = fn
    end
    return _substitute_edge_fn(d) do e, ω_e, p_e
        comp = e.spec.component
        haskey(rmap, comp) || throw(
            ArgumentError(
                "analytic ansatz substitute missing rule for component $(propagator_component_tag(comp, e.spec.fold_pair))",
            ),
        )
        fn = rmap[comp]
        return applicable(fn, ω_e, p_e) ? fn(ω_e, p_e) : fn(p_e)
    end
end

function _substitute_edge_fn(edge_eval, d::DiagramExpr{MomentumRep})
    isempty(d) && return Num(0)
    total = Num(0)
    for (k, w) in weighted_pairs(d)
        iszero(w) && continue
        flow = k.momentum
        labels = flow.basis_labels
        p_vars = Num[Symbolics.variable(lbl) for lbl in labels]
        ω_vars = Num[Symbolics.variable(Symbol(:ω_, lbl)) for lbl in labels]
        w_sym = Num(0)
        for (fk, c) in w.terms
            iszero(c) && continue
            if !isempty(fk.kernels) || !isempty(fk.tensors) || !isempty(fk.cfields)
                throw(
                    ArgumentError(
                        "analytic ansatz substitute does not support unreduced kernels, tensors, or background c-fields in diagram weights",
                    ),
                )
            end
            w_sym =
                w_sym +
                to_num(c) * _eval_mom_monomial_symbolic(fk.mom_monomial, p_vars, ω_vars)
        end
        prod_edges = Num(1)
        for (ei, e) in enumerate(k.graph.edges)
            ef = flow.edge_flows[ei]
            p_e = _eval_linear_momentum_symbolic(ef.spatial, p_vars)
            ω_e = ef.is_static ? Num(0) : _eval_linear_momentum_symbolic(ef.freq, ω_vars)
            prod_edges = prod_edges * edge_eval(e, ω_e, p_e)
        end
        total = total + w_sym * prod_edges
    end
    return total
end

"""
    WignerGradientExpansion{Role}

Symbolic first-order Wigner-Moyal gradient expansion of a `DiagramExpr{WignerRep{1}, Role}`,
separating the local homogeneous `order0` diagram sum and the explicit `(i/2) Poisson`
first-order site-pair gradient contributions `order1`.
"""
struct WignerGradientExpansion{Role<:AbstractDiagramRole}
    order0::DiagramExpr{WignerRep{0},Role}
    order1::Vector{Tuple{DiagramKey{WignerRep{1}},WeightExpr,Vector{Tuple{Int,Int}}}}
end

function Base.isequal(
    a::WignerGradientExpansion{R1}, b::WignerGradientExpansion{R2}
)::Bool where {R1,R2}
    return R1 === R2 && isequal(a.order0, b.order0) && isequal(a.order1, b.order1)
end
Base.:(==)(a::WignerGradientExpansion, b::WignerGradientExpansion) = isequal(a, b)
function Base.hash(e::WignerGradientExpansion{R}, h::UInt) where {R}
    return hash(WignerGradientExpansion, hash(R, hash(e.order1, hash(e.order0, h))))
end

function Base.show(io::IO, e::WignerGradientExpansion{Role}) where {Role}
    print(
        io,
        "WignerGradientExpansion{",
        nameof(Role),
        "}(order0=",
        length(e.order0),
        " diagrams, order1=",
        length(e.order1),
        " gradient terms)",
    )
    return nothing
end

"""
    wigner_gradient_expand(d::DiagramExpr{WignerRep{1}, Role}) -> WignerGradientExpansion{Role}

Symbolically decompose a first-order Wigner diagram expression into its homogeneous
`WignerRep{0}` contribution and the list of directed edge pairs `(e_i, e_j)` generating
`(i/2) {G_i, G_j}_P` first-order Moyal gradient corrections.
"""
function wigner_gradient_expand(
    d::DiagramExpr{WignerRep{1},Role}
)::WignerGradientExpansion{Role} where {Role<:AbstractDiagramRole}
    d0 = DiagramExpr{WignerRep{0},Role}(
        Dict{DiagramKey{WignerRep{0}},WeightExpr}(
            DiagramKey{WignerRep{0}}(k.graph, k.momentum) => w for (k, w) in d.terms
        ),
        d.is_physical,
        copy(d.families),
        d.contour,
        copy(d.resummed),
    )
    ord1 = Tuple{DiagramKey{WignerRep{1}},WeightExpr,Vector{Tuple{Int,Int}}}[]
    for (k, w) in weighted_pairs(d)
        iszero(w) && continue
        g = k.graph
        # First-order Wigner gradient corrections arise strictly between edges with
        # distinct midpoint coordinates (so 2-site sunsets have identically zero O(∂_X)
        # Moyal correction because every propagator shares center (x_1 + x_2)/2!).
        Int(g.n_sites) <= 2 && continue
        edges_g = g.edges
        pairs_g = Tuple{Int,Int}[]
        for i in 1:length(edges_g)
            u1, v1 = edges_g[i].src_site, edges_g[i].dst_site
            p1 = (min(u1, v1), max(u1, v1))
            for j in (i + 1):length(edges_g)
                u2, v2 = edges_g[j].src_site, edges_g[j].dst_site
                p2 = (min(u2, v2), max(u2, v2))
                p1 == p2 && continue
                push!(pairs_g, (i, j))
            end
        end
        isempty(pairs_g) || push!(ord1, (k, w, pairs_g))
    end
    return WignerGradientExpansion{Role}(d0, ord1)
end

#########################
#  ResummedPropagator (`dyson_resum`, `dyson_expand`)
#########################

"""
    ResummedPropagator

Symbolic Dyson, RPA, or T-matrix resummed propagator representing `G = G₀ + G₀ Σ G` (or
`G - G₀` when `subtract_bare == true`).

Carries its bare [`PropagatorLineSpec`](@ref) and irreducible self-energy insertion.
"""
struct ResummedPropagator
    name::Symbol
    channel::ChannelKind.T
    bare::PropagatorLineSpec
    bare_family::FieldFamily{Mixed}
    insertion::DiagramExpr{MomentumRep,SelfEnergyRole}
    subtract_bare::Bool
    contour::ContourMeta
end

function Base.isequal(a::ResummedPropagator, b::ResummedPropagator)::Bool
    return a.name === b.name &&
           a.channel === b.channel &&
           isequal(a.bare, b.bare) &&
           isequal(a.bare_family, b.bare_family) &&
           isequal(a.insertion, b.insertion) &&
           a.subtract_bare == b.subtract_bare &&
           isequal(a.contour, b.contour)
end
Base.:(==)(a::ResummedPropagator, b::ResummedPropagator) = isequal(a, b)
function Base.hash(x::ResummedPropagator, h::UInt)
    return hash(
        ResummedPropagator,
        hash(
            x.contour,
            hash(
                x.subtract_bare,
                hash(
                    x.insertion,
                    hash(x.bare_family, hash(x.bare, hash(x.channel, hash(x.name, h)))),
                ),
            ),
        ),
    )
end

function _bare_line_from_arg(bare)::PropagatorLineSpec
    if bare isa PropagatorLineSpec
        return bare
    elseif bare isa FieldFamily || bare isa Field || bare isa FieldAtom
        return _bare_line_from_arg(G(bare))
    elseif bare isa PropagatorHandle
        pairing = if bare.kind === HandleKind.Anomalous
            PropagatorPairing.Anomalous
        elseif bare.kind === HandleKind.AnomalousBar
            PropagatorPairing.AnomalousBar
        else
            PropagatorPairing.Normal
        end
        bname = if bare.kind === HandleKind.Anomalous
            :F0
        elseif bare.kind === HandleKind.AnomalousBar
            :F0bar
        else
            :G0
        end
        return PropagatorLineSpec(
            bname,
            LineRole.Bare,
            PropagatorComponent.Retarded,
            CausalDirection.Forward,
            false,
            true,
            false,
            ZERO_FOLD_PAIR,
            pairing,
        )
    elseif bare isa Kernel
        return PropagatorLineSpec(
            bare.name,
            LineRole.Kernel,
            bare.retarded ? PropagatorComponent.Retarded : PropagatorComponent.Static,
            bare.retarded ? CausalDirection.Forward : CausalDirection.NonCausal,
            bare.symmetric,
            true,
            !bare.retarded,
        )
    elseif bare isa Coeff
        vs = ExactScalars.variables(bare)
        cname = length(vs) == 1 ? Symbol(string(only(vs))) : :V
        return PropagatorLineSpec(
            cname,
            LineRole.Kernel,
            PropagatorComponent.Static,
            CausalDirection.NonCausal,
            true,
            true,
            true,
        )
    else
        throw(
            ArgumentError(
                "expected FieldFamily, PropagatorHandle, Kernel, Coeff, or PropagatorLineSpec as bare propagator, got $(typeof(bare))",
            ),
        )
    end
end

function bare_family_from_arg(bare, bare_spec::PropagatorLineSpec)::FieldFamily{Mixed}
    if bare isa PropagatorHandle
        return bare.family1
    elseif bare isa FieldFamily || bare isa Field || bare isa FieldAtom
        return _to_mixed_fam(bare)
    end
    return FieldFamily{Mixed}(
        bare_spec.name,
        FieldIndices(),
        FieldStatistics.Bosonic,
        true,
        0,
        FieldKindTag.RealBoson,
    )
end

function component(W::ResummedPropagator, which::AbstractComponent)
    return component(dyson_expand(W; max_order=1), which)
end
Base.getindex(W::ResummedPropagator, which::ComponentArg) = component(W, which)

"""
    dyson_resum(bare, Σ::DiagramExpr{MomentumRep, SelfEnergyRole};
                name=:G_resum, subtract_bare=false, channel=ChannelKind.Dyson) -> ResummedPropagator

Construct a Dyson-resummed propagator `G = G₀ + G₀ Σ G` from a bare propagator handle or
kernel and an irreducible self-energy `Σ`.

Pass `subtract_bare=true` to form `G - G₀`, e.g. for Hubbard-Stratonovich regularized
response `dyson_resum(G(χ), Ω; subtract_bare=true)`.
"""
function dyson_resum(
    bare,
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    name::Symbol=:G_resum,
    subtract_bare::Bool=false,
    channel::ChannelKind.T=ChannelKind.Dyson,
)::ResummedPropagator
    bare_spec = _bare_line_from_arg(bare)
    bfam = bare_family_from_arg(bare, bare_spec)
    return ResummedPropagator(name, channel, bare_spec, bfam, Σ, subtract_bare, Σ.contour)
end

function bare_spec_with_component(
    base::PropagatorLineSpec, comp::PropagatorComponent.T
)::PropagatorLineSpec
    base.is_static && return base
    causal = if comp === PropagatorComponent.Retarded
        CausalDirection.Forward
    elseif comp === PropagatorComponent.Advanced
        CausalDirection.Backward
    else
        CausalDirection.NonCausal
    end
    return PropagatorLineSpec(
        base.name,
        base.role,
        comp,
        causal,
        comp === PropagatorComponent.Keldysh ? true : base.is_symmetric,
        base.is_index_diagonal,
        base.is_static,
        base.fold_pair,
        base.pairing,
    )
end

function dyson_external_legs(
    fam::FieldFamily{Mixed},
    comp::PropagatorComponent.T,
    left_site::UInt16,
    right_site::UInt16,
)::Tuple{ExternalLeg,ExternalLeg,FieldSpec,FieldSpec}
    bar_or = fam.self_conjugate ? Orientation.Unbarred : Orientation.Barred
    is_fermion = fam.stats === FieldStatistics.Fermionic
    if !is_fermion
        # Boson RAK PropagatorRole: (2,1)=R, (1,2)=A, (2,2)=K
        b1, b2 = if comp === PropagatorComponent.Advanced
            (ROTATED_FIRST, ROTATED_SECOND)
        elseif comp === PropagatorComponent.Keldysh
            (ROTATED_SECOND, ROTATED_SECOND)
        else
            (ROTATED_SECOND, ROTATED_FIRST)
        end
    elseif fam.self_conjugate
        # Majorana RAK PropagatorRole: (1,2)=R, (2,1)=A, (1,1)=K
        b1, b2 = if comp === PropagatorComponent.Advanced
            (ROTATED_SECOND, ROTATED_FIRST)
        elseif comp === PropagatorComponent.Keldysh
            (ROTATED_FIRST, ROTATED_FIRST)
        else
            (ROTATED_FIRST, ROTATED_SECOND)
        end
    else
        # Larkin-Ovchinnikov complex fermion PropagatorRole: (1,1)=R, (2,2)=A, (1,2)=K
        b1, b2 = if comp === PropagatorComponent.Advanced
            (ROTATED_SECOND, ROTATED_SECOND)
        elseif comp === PropagatorComponent.Keldysh
            (ROTATED_FIRST, ROTATED_SECOND)
        else
            (ROTATED_FIRST, ROTATED_FIRST)
        end
    end
    fl = FieldSpec(fam, Orientation.Unbarred, b1)
    fr = FieldSpec(fam, bar_or, b2)
    return (
        ExternalLeg(UInt16(1), left_site, fl, SymIndex[]),
        ExternalLeg(UInt16(2), right_site, fr, SymIndex[]),
        fl,
        fr,
    )
end

function accumulate_dyson_chain!(
    out::Dict{DiagramKey{MomentumRep},WeightExpr},
    fam::FieldFamily{Mixed},
    bare_base::PropagatorLineSpec,
    out_comp::PropagatorComponent.T,
    bare_comps::Vector{PropagatorComponent.T},
    chosen_terms::Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}},
)
    total_w = one(WeightExpr)
    total_verts = 0
    all_edges = PropagatorEdge[]
    site_cursor = 1
    prev_exit_site = 1
    m = length(chosen_terms)
    for ci in 1:m
        k_i, w_i = chosen_terms[ci]
        total_w = total_w * w_i
        gi = k_i.graph
        total_verts += Int(gi.n_vertices)
        offset = site_cursor
        site_cursor += Int(gi.n_sites)
        in_site = isempty(gi.legs) ? (offset + 1) : (offset + Int(gi.legs[1].site))
        out_site = length(gi.legs) >= 2 ? (offset + Int(gi.legs[2].site)) : in_site
        _, _, fl_e, fr_e = dyson_external_legs(
            fam, bare_comps[ci], UInt16(prev_exit_site), UInt16(in_site)
        )
        push!(
            all_edges,
            PropagatorEdge(
                UInt16(prev_exit_site),
                UInt16(in_site),
                fl_e,
                fr_e,
                bare_spec_with_component(bare_base, bare_comps[ci]),
                UInt16(0),
            ),
        )
        for e in gi.edges
            push!(
                all_edges,
                PropagatorEdge(
                    UInt16(Int(e.src_site) + offset),
                    UInt16(Int(e.dst_site) + offset),
                    e.src_field,
                    e.dst_field,
                    e.spec,
                    UInt16(0),
                ),
            )
        end
        prev_exit_site = out_site
    end
    site_cursor += 1
    right_site = site_cursor
    _, _, fl_end, fr_end = dyson_external_legs(
        fam, bare_comps[m + 1], UInt16(prev_exit_site), UInt16(right_site)
    )
    push!(
        all_edges,
        PropagatorEdge(
            UInt16(prev_exit_site),
            UInt16(right_site),
            fl_end,
            fr_end,
            bare_spec_with_component(bare_base, bare_comps[m + 1]),
            UInt16(0),
        ),
    )
    l1, l2, _, _ = dyson_external_legs(fam, out_comp, UInt16(1), UInt16(right_site))
    gm, csgn = canonicalize_graph_signed(
        total_verts, site_cursor, ExternalLeg[l1, l2], all_edges
    )
    km = DiagramKey{MomentumRep}(gm, route_graph_momenta(gm))
    sw = csgn == Int8(1) ? total_w : -total_w
    if haskey(out, km)
        merged = out[km] + sw
        if iszero(merged)
            delete!(out, km)
        else
            out[km] = merged
        end
    else
        out[km] = sw
    end
    return nothing
end

function expand_dyson_order_terms!(
    out::Dict{DiagramKey{MomentumRep},WeightExpr},
    fam::FieldFamily{Mixed},
    bare_base::PropagatorLineSpec,
    out_comp::PropagatorComponent.T,
    bare_comps::Vector{PropagatorComponent.T},
    slot_lists::Vector{Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}},
)
    m = length(slot_lists)
    any(isempty, slot_lists) && return nothing
    choice = ones(Int, m)
    chosen = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}(undef, m)
    while true
        for ci in 1:m
            chosen[ci] = slot_lists[ci][choice[ci]]
        end
        accumulate_dyson_chain!(out, fam, bare_base, out_comp, bare_comps, chosen)
        pos = m
        while pos >= 1
            choice[pos] += 1
            choice[pos] <= length(slot_lists[pos]) && break
            choice[pos] = 1
            pos -= 1
        end
        pos == 0 && break
    end
    return nothing
end

"""
    dyson_expand(R::ResummedPropagator; max_order::Int=1) -> DiagramExpr{MomentumRep, PropagatorRole}

Expand a [`ResummedPropagator`](@ref) as a geometric Dyson chain
`G₀ + G₀ Σ G₀ + G₀ Σ G₀ Σ G₀ + ...` up to `max_order` insertions of `R.insertion`,
respecting exact 2x2 Keldysh RAK Langreth matrix multiplication when `R` is on a rotated
Keldysh basis.
"""
function dyson_expand(
    R::ResummedPropagator; max_order::Int=1
)::DiagramExpr{MomentumRep,PropagatorRole}
    max_order >= 0 || throw(ArgumentError("max_order must be non-negative, got $max_order"))
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    fam = R.bare_family
    out_fams = copy(R.insertion.families)
    fam in out_fams || pushfirst!(out_fams, fam)

    # Detect whether insertion lives in rotated Keldysh RAK basis (R/A/K components)
    ins_R = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_A = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_K = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    ins_other = Tuple{DiagramKey{MomentumRep},WeightExpr}[]
    for (k, w) in weighted_pairs(R.insertion)
        comp = _two_point_component(k.graph, SelfEnergyRole)
        if comp === PropagatorComponent.Retarded
            push!(ins_R, (k, w))
        elseif comp === PropagatorComponent.Advanced
            push!(ins_A, (k, w))
        elseif comp === PropagatorComponent.Keldysh
            push!(ins_K, (k, w))
        else
            push!(ins_other, (k, w))
        end
    end
    is_rak = isempty(ins_other) && (!isempty(ins_R) || !isempty(ins_A) || !isempty(ins_K))

    # Order 0 (bare line G₀), omitted if subtract_bare == true
    if !R.subtract_bare
        bare_comps0 = if is_rak && !R.bare.is_static
            PropagatorComponent.T[
                PropagatorComponent.Retarded,
                PropagatorComponent.Advanced,
                PropagatorComponent.Keldysh,
            ]
        else
            PropagatorComponent.T[R.bare.component]
        end
        for comp in bare_comps0
            l1, l2, fl, fr = dyson_external_legs(fam, comp, UInt16(1), UInt16(2))
            edges0 = PropagatorEdge[PropagatorEdge(
                UInt16(1),
                UInt16(2),
                fl,
                fr,
                bare_spec_with_component(R.bare, comp),
                UInt16(1),
            )]
            g0 = canonicalize_graph(0, 2, ExternalLeg[l1, l2], edges0)
            out[DiagramKey{MomentumRep}(g0, route_graph_momenta(g0))] = one(WeightExpr)
        end
    end

    if is_rak
        for m in 1:max_order
            # Retarded chain: (G0 Σ ... Σ G0)^R = G0^R Σ^R ... Σ^R G0^R
            expand_dyson_order_terms!(
                out,
                fam,
                R.bare,
                PropagatorComponent.Retarded,
                fill(PropagatorComponent.Retarded, m + 1),
                fill(ins_R, m),
            )
            # Advanced chain: (G0 Σ ... Σ G0)^A = G0^A Σ^A ... Σ^A G0^A
            expand_dyson_order_terms!(
                out,
                fam,
                R.bare,
                PropagatorComponent.Advanced,
                fill(PropagatorComponent.Advanced, m + 1),
                fill(ins_A, m),
            )
            # Keldysh chain by exact Langreth product rule:
            # exactly one factor in (G0_1, Σ_1, G0_2, ..., Σ_m, G0_{m+1}) is Keldysh;
            # all factors to its left are Retarded and all factors to its right are Advanced.
            if !R.bare.is_static
                for k_bare in 1:(m + 1)
                    bcomps = PropagatorComponent.T[
                        if j < k_bare
                            PropagatorComponent.Retarded
                        elseif j == k_bare
                            PropagatorComponent.Keldysh
                        else
                            PropagatorComponent.Advanced
                        end for j in 1:(m + 1)
                    ]
                    slists = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                        j < k_bare ? ins_R : ins_A for j in 1:m
                    ]
                    expand_dyson_order_terms!(
                        out, fam, R.bare, PropagatorComponent.Keldysh, bcomps, slists
                    )
                end
            end
            for k_ins in 1:m
                bcomps = PropagatorComponent.T[
                    if j <= k_ins
                        PropagatorComponent.Retarded
                    else
                        PropagatorComponent.Advanced
                    end for j in 1:(m + 1)
                ]
                slists = Vector{Tuple{DiagramKey{MomentumRep},WeightExpr}}[
                    j < k_ins ? ins_R : (j == k_ins ? ins_K : ins_A) for j in 1:m
                ]
                expand_dyson_order_terms!(
                    out, fam, R.bare, PropagatorComponent.Keldysh, bcomps, slists
                )
            end
        end
    else
        ins_all = Tuple{DiagramKey{MomentumRep},WeightExpr}[
            (k, w) for (k, w) in weighted_pairs(R.insertion)
        ]
        for m in 1:max_order
            expand_dyson_order_terms!(
                out,
                fam,
                R.bare,
                R.bare.component,
                fill(R.bare.component, m + 1),
                fill(ins_all, m),
            )
        end
    end

    return DiagramExpr{MomentumRep,PropagatorRole}(
        out, true, out_fams, R.contour, EMPTY_RESUMMED
    )
end
# Note: `Base.show(::IO, ::ResummedPropagator)` is in `src/display/display_trait.jl`.

#########################
#  `substitute` on DiagramExpr (with Static-to-Dynamic Safety Guard)
#########################

function substitute(
    d::DiagramExpr{Rep,Role}, rules::Pair...
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    isempty(rules) && return d
    scalar_rules = Pair[]
    kernel_repl = Dict{Symbol,Any}()
    handle_repl = Pair{PropagatorHandle,ResummedPropagator}[]
    new_resummed = copy(d.resummed)

    for (lhs, rhs) in rules
        if lhs isa PropagatorHandle
            rhs isa ResummedPropagator || throw(
                ArgumentError(
                    "PropagatorHandle substitution on DiagramExpr requires a ResummedPropagator on RHS, got $(typeof(rhs))",
                ),
            )
            push!(handle_repl, lhs => rhs)
            rdef = ResummedLineDef(
                rhs.name,
                rhs.channel,
                rhs.bare,
                rhs.subtract_bare,
                weighted_pairs(rhs.insertion),
            )
            rdef in new_resummed || push!(new_resummed, rdef)
        elseif lhs isa Kernel
            if rhs isa ResummedPropagator
                if !lhs.retarded
                    throw(
                        ArgumentError(
                            "cannot substitute static kernel $(lhs.name) (retarded=false, where V^K ≡ 0 already pruned diagrams) with dynamic ResummedPropagator $(rhs.name); rebuild with a retarded Kernel / influence_action first to preserve G^R W^K and Σ^K_GW terms",
                        ),
                    )
                end
                kernel_repl[lhs.name] = rhs
                rdef = ResummedLineDef(
                    rhs.name,
                    rhs.channel,
                    rhs.bare,
                    rhs.subtract_bare,
                    weighted_pairs(rhs.insertion),
                )
                rdef in new_resummed || push!(new_resummed, rdef)
            elseif rhs isa Kernel
                if !lhs.retarded && rhs.retarded
                    throw(
                        ArgumentError(
                            "cannot substitute static kernel $(lhs.name) with retarded dynamic kernel $(rhs.name); rebuild with `influence_action`",
                        ),
                    )
                end
                kernel_repl[lhs.name] = rhs
            else
                throw(
                    ArgumentError(
                        "kernel substitution requires Kernel or ResummedPropagator on RHS, got $(typeof(rhs))",
                    ),
                )
            end
        else
            push!(scalar_rules, lhs => rhs)
        end
    end

    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        nw = isempty(scalar_rules) ? w : substitute(w, scalar_rules...)
        iszero(nw) && continue
        ng = k.graph
        if !isempty(kernel_repl) || !isempty(handle_repl)
            changed = false
            new_edges = Vector{PropagatorEdge}(undef, length(ng.edges))
            for (ei, e) in enumerate(ng.edges)
                if e.spec.role === LineRole.Kernel && haskey(kernel_repl, e.spec.name)
                    target = kernel_repl[e.spec.name]
                    nspec = if target isa ResummedPropagator
                        PropagatorLineSpec(
                            target.name,
                            LineRole.Resummed,
                            e.spec.component,
                            e.spec.causal,
                            e.spec.is_symmetric,
                            e.spec.is_index_diagonal,
                            false,
                        )
                    else # Kernel
                        PropagatorLineSpec(
                            target.name,
                            LineRole.Kernel,
                            e.spec.component,
                            e.spec.causal,
                            target.symmetric,
                            e.spec.is_index_diagonal,
                            !target.retarded,
                        )
                    end
                    new_edges[ei] = PropagatorEdge(
                        e.src_site, e.dst_site, e.src_field, e.dst_field, nspec, e.edge_id
                    )
                    changed = true
                elseif !isempty(handle_repl)
                    matched_rhs = nothing
                    for (h, r) in handle_repl
                        if _edge_matches_handle(e, h)
                            matched_rhs = r
                            break
                        end
                    end
                    if matched_rhs !== nothing
                        nspec = PropagatorLineSpec(
                            matched_rhs.name,
                            LineRole.Resummed,
                            e.spec.component,
                            e.spec.causal,
                            e.spec.is_symmetric,
                            e.spec.is_index_diagonal,
                            false,
                        )
                        new_edges[ei] = PropagatorEdge(
                            e.src_site,
                            e.dst_site,
                            e.src_field,
                            e.dst_field,
                            nspec,
                            e.edge_id,
                        )
                        changed = true
                    else
                        new_edges[ei] = e
                    end
                else
                    new_edges[ei] = e
                end
            end
            if changed
                ng = canonicalize_graph(
                    Int(ng.n_vertices), Int(ng.n_sites), ng.legs, new_edges, ng.skeleton
                )
            end
        end
        nk = ng === k.graph ? k : _rebuild_key_for_rep(Rep, ng)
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

    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, new_resummed
    )
end

function substitute(
    d::DiagramExpr{Rep,Role}, rules::AbstractDict
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    return substitute(d, (Pair(k, v) for (k, v) in rules)...)
end

function substitute(
    d::DiagramExpr{Rep,Role}, rules::AbstractVector{<:Pair}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    return substitute(d, rules...)
end

function simplify(
    d::DiagramExpr{Rep,Role}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    out = Dict{DiagramKey{Rep},WeightExpr}()
    sizehint!(out, length(d.terms))
    for (k, w) in d.terms
        sw = simplify(w)
        iszero(sw) && continue
        out[k] = sw
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

function substitute(
    n::NambuSelfEnergy{Rep}, rules::Pair...
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    return NambuSelfEnergy{Rep}(
        substitute(n.normal, rules...),
        substitute(n.anomalous, rules...),
        substitute(n.anomalous_bar, rules...),
        substitute(n.normal_transpose, rules...),
    )
end

function substitute(
    n::NambuSelfEnergy{Rep}, rules::AbstractDict
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    return substitute(n, (Pair(k, v) for (k, v) in rules)...)
end

function substitute(
    n::NambuSelfEnergy{Rep}, rules::AbstractVector{<:Pair}
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    return substitute(n, rules...)
end

function simplify(
    n::NambuSelfEnergy{Rep}
)::NambuSelfEnergy{Rep} where {Rep<:AbstractDiagramRep}
    return NambuSelfEnergy{Rep}(
        simplify(n.normal),
        simplify(n.anomalous),
        simplify(n.anomalous_bar),
        simplify(n.normal_transpose),
    )
end

#########################
#  Self-Contained `expand_skeleton` (Lowering Bold G -> G₀ + G₀ Σ G₀ + ...)
#########################

# Given a bare edge (src_field, dst_field) and a self-energy insertion graph `ins` with 2
# amputated external legs (leg1, leg2), determine the exact matching left & right bare edges
# completing the Dyson insertion G^{ab} -> G_0^{ac} (i Σ^{cd}) G_0^{db}!
function _splice_self_energy_into_edge(
    g::FeynmanGraph,
    edge_idx::Int,
    ins::FeynmanGraph,
    c_obj::AbstractContour,
    b_obj::AbstractContourBasis,
    is_physical::Bool,
)::Tuple{Bool,FeynmanGraph,Int8}
    length(ins.legs) == 2 || return (false, g, Int8(1))
    e = g.edges[edge_idx]
    e.spec.role === LineRole.Full || return (false, g, Int8(1))

    # In Dyson equation: G_{src, dst} = G0_{src, dst} + G0_{src, leg1_bar} * (i Σ_{leg1, leg2}) * G0_{leg2_bar, dst}
    # On an amputated self-energy Σ(leg1, leg2), leg1 contracts with an outgoing propagator from src,
    # and leg2 contracts with an incoming propagator to dst.
    # For rotated Keldysh basis:
    #   leg1 has branch b_l1 (q or cl) -> connects to e.src_field (branch b_src) via G0(b_src, b_l1_conj)
    #   leg2 has branch b_l2 (q or cl) -> connects to e.dst_field (branch b_dst) via G0(b_l2_conj, b_dst)
    # Wait: in our amputated self-energy leg convention:
    #   Σ_R has legs (bar(q), cl), Σ_A has (bar(cl), q), Σ_K has (bar(q), q).
    #   A contraction with G0 pairs Unbarred with Barred on the SAME branch indices!
    #   Specifically, in S_int = Σ_{ab} bar(ψ_a) ψ_b, contracting:
    #     ⟨ψ_src bar(ψ_a)⟩ = i G0(src, a)  and  ⟨ψ_b bar(ψ_dst)⟩ = i G0(b, dst).
    #   Here `leg1` IS `bar(ψ_a)` and `leg2` IS `ψ_b`!
    l1, l2 = ins.legs[1], ins.legs[2]
    # Check family compatibility
    isequal(e.src_field.family, l1.field.family) || return (false, g, Int8(1))
    isequal(e.dst_field.family, l2.field.family) || return (false, g, Int8(1))

    # Left bare propagator connects (e.src_field, l1.field)
    comp_L, causal_L, sym_L, fp_L = _classify_keldysh_component(
        e.src_field, l1.field, c_obj, b_obj
    )
    if is_physical && comp_L === PropagatorComponent.Formal
        return (false, g, Int8(1))
    end
    # Right bold propagator connects (l2.field, e.dst_field) per G = G_0 + G_0 Σ[G] G,
    # ensuring exact multi-insertions G_0 Σ G_0 Σ G_0 and nested insertions at all orders >= 3!
    comp_R, causal_R, sym_R, fp_R = _classify_keldysh_component(
        l2.field, e.dst_field, c_obj, b_obj
    )
    if is_physical && comp_R === PropagatorComponent.Formal
        return (false, g, Int8(1))
    end

    bname_L = if e.spec.pairing === PropagatorPairing.Anomalous
        :F0
    elseif e.spec.pairing === PropagatorPairing.AnomalousBar
        :F0bar
    elseif e.spec.role === LineRole.Full
        :G0
    else
        e.spec.name
    end
    spec_L = PropagatorLineSpec(
        bname_L,
        LineRole.Bare,
        comp_L,
        causal_L,
        sym_L,
        e.spec.is_index_diagonal,
        e.spec.is_static,
        fp_L,
        e.spec.pairing,
    )
    spec_R = PropagatorLineSpec(
        e.spec.name,
        LineRole.Full,
        comp_R,
        causal_R,
        sym_R,
        e.spec.is_index_diagonal,
        e.spec.is_static,
        fp_R,
        e.spec.pairing,
    )

    offset = Int(g.n_sites)
    s_in = UInt16(offset + Int(l1.site))
    s_out = UInt16(offset + Int(l2.site))

    new_edges = PropagatorEdge[]
    sizehint!(new_edges, length(g.edges) + length(ins.edges) + 1)
    for (j, ej) in enumerate(g.edges)
        j == edge_idx && continue
        push!(new_edges, ej)
    end
    # Preserve bold LineRole.Full and index_spaces on internal edges of insertion `ins` so
    # recursive expansion generates nested insertions (Σ_1 inside Σ_1) at order >= 3!
    for ei in ins.edges
        push!(
            new_edges,
            PropagatorEdge(
                UInt16(Int(ei.src_site) + offset),
                UInt16(Int(ei.dst_site) + offset),
                ei.src_field,
                ei.dst_field,
                ei.spec,
                UInt16(0),
                ei.index_spaces,
            ),
        )
    end
    push!(
        new_edges,
        PropagatorEdge(
            e.src_site, s_in, e.src_field, l1.field, spec_L, UInt16(0), e.index_spaces
        ),
        PropagatorEdge(
            s_out, e.dst_site, l2.field, e.dst_field, spec_R, UInt16(0), e.index_spaces
        ),
    )

    new_n_sites = Int(g.n_sites) + Int(ins.n_sites)
    if is_physical && _has_causal_cycle(new_n_sites, new_edges)
        return (false, g, Int8(1))
    end

    spliced_g, csgn = canonicalize_graph_signed(
        Int(g.n_vertices) + Int(ins.n_vertices), new_n_sites, g.legs, new_edges, g.skeleton
    )
    return (true, spliced_g, csgn)
end

function _collect_skeleton_insertions(
    ins::DiagramExpr{Rep,SelfEnergyRole}
)::Vector{Pair{DiagramKey{Rep},WeightExpr}} where {Rep<:AbstractDiagramRep}
    return weighted_pairs(ins)
end

function _collect_skeleton_insertions(ins_list::Union{Tuple,AbstractVector})
    pairs_out = Pair{DiagramKey,WeightExpr}[]
    for item in ins_list
        item isa DiagramExpr || throw(
            ArgumentError(
                "expand_skeleton insertions must be SelfEnergyRole DiagramExprs, got $(typeof(item))",
            ),
        )
        append!(pairs_out, weighted_pairs(item))
    end
    return pairs_out
end

function _collect_skeleton_insertions(ins_map::Union{AbstractDict,NamedTuple})
    pairs_out = Pair{DiagramKey,WeightExpr}[]
    for item in values(ins_map)
        item isa DiagramExpr || throw(
            ArgumentError(
                "expand_skeleton insertions must be SelfEnergyRole DiagramExprs, got $(typeof(item))",
            ),
        )
        append!(pairs_out, weighted_pairs(item))
    end
    return pairs_out
end

function _strip_insertion_ext_deltas(w_ins::WeightExpr, g_ins::FeynmanGraph)::WeightExpr
    length(g_ins.legs) == 2 || return w_ins
    i1 = g_ins.legs[1].indices
    i2 = g_ins.legs[2].indices
    (isempty(i1) || isempty(i2) || length(i1) != length(i2)) && return w_ins
    raw = Pair{FactorKey,Coeff}[]
    for (fk, c) in w_ins.terms
        isempty(fk.tensors) && (push!(raw, fk => c); continue)
        kept = TensorAtom[]
        for t in fk.tensors
            is_ext_delta = false
            if t.species === TensorSpecies.Delta && length(t.indices) == 2
                a, b = t.indices[1], t.indices[2]
                for r in eachindex(i1)
                    if (isequal(a, i1[r]) && isequal(b, i2[r])) ||
                        (isequal(a, i2[r]) && isequal(b, i1[r]))
                        is_ext_delta = true
                        break
                    end
                end
            end
            is_ext_delta || push!(kept, t)
        end
        push!(raw, FactorKey(fk.cfields, fk.kernels, kept, fk.mom_monomial) => c)
    end
    return WeightExpr(raw)
end

function _expand_skeleton_rec!(
    out::Dict{DiagramKey{Rep},WeightExpr},
    ins_pairs,
    c_obj::AbstractContour,
    b_obj::AbstractContourBasis,
    is_physical::Bool,
    max_order::Int,
    g::FeynmanGraph,
    w::WeightExpr,
    start_idx::Int,
)::Nothing where {Rep<:AbstractDiagramRep}
    next_full = 0
    for j in start_idx:length(g.edges)
        if g.edges[j].spec.role === LineRole.Full
            next_full = j
            break
        end
    end
    if next_full == 0
        if Int(g.n_vertices) <= max_order
            cg, csgn = canonicalize_graph_signed(
                Int(g.n_vertices), Int(g.n_sites), g.legs, g.edges, g.skeleton
            )
            ck = _rebuild_key_for_rep(Rep, cg)
            sw = csgn == Int8(1) ? w : -w
            if haskey(out, ck)
                merged = out[ck] + sw
                if iszero(merged)
                    delete!(out, ck)
                else
                    out[ck] = merged
                end
            else
                out[ck] = sw
            end
        end
        return nothing
    end

    # Branch 1: replace bold edge `next_full` by bare G₀ (0 insertions on this line)
    e = g.edges[next_full]
    bname = if e.spec.pairing === PropagatorPairing.Anomalous
        :F0
    elseif e.spec.pairing === PropagatorPairing.AnomalousBar
        :F0bar
    elseif e.spec.role === LineRole.Full
        :G0
    else
        e.spec.name
    end
    bspec = PropagatorLineSpec(
        bname,
        LineRole.Bare,
        e.spec.component,
        e.spec.causal,
        e.spec.is_symmetric,
        e.spec.is_index_diagonal,
        e.spec.is_static,
        e.spec.fold_pair,
        e.spec.pairing,
    )
    edges_bare = copy(g.edges)
    edges_bare[next_full] = PropagatorEdge(
        e.src_site, e.dst_site, e.src_field, e.dst_field, bspec, e.edge_id, e.index_spaces
    )
    g_bare = FeynmanGraph(
        Int(g.n_vertices), Int(g.n_sites), g.legs, edges_bare, g.skeleton, g.topology
    )
    _expand_skeleton_rec!(
        out, ins_pairs, c_obj, b_obj, is_physical, max_order, g_bare, w, next_full + 1
    )

    # Branch 2: insert a matching self-energy diagram `ins` onto bold edge `next_full`
    for (k_ins, w_ins) in ins_pairs
        g_ins = k_ins.graph
        Int(g.n_vertices) + Int(g_ins.n_vertices) <= max_order || continue
        ok, spliced, csgn = _splice_self_energy_into_edge(
            g, next_full, g_ins, c_obj, b_obj, is_physical
        )
        ok || continue
        w_ins_eff =
            e.spec.is_index_diagonal ? _strip_insertion_ext_deltas(w_ins, g_ins) : w_ins
        w_next = csgn == Int8(1) ? (w * w_ins_eff) : -(w * w_ins_eff)
        _expand_skeleton_rec!(
            out, ins_pairs, c_obj, b_obj, is_physical, max_order, spliced, w_next, 1
        )
    end
    return nothing
end

"""
    expand_skeleton(Σ_skel; max_order::Int)
    expand_skeleton(Σ_skel, Σ_ins; max_order::Int)
    expand_skeleton(S::Union{QExpr,Action}, Σ_skel; max_order::Int)

Expand a bold/skeleton self-energy `Σ_skel[G]` by substituting `G = G₀ + G₀ Σ G₀ + ...`
on every internal bold line up to vertex order `max_order`.

For multi-species models (such as Hubbard or Yukawa), pass all species self-energies via
`Σ_ins` (a `Tuple`, `Vector`, `Dict`, or `NamedTuple` of `SelfEnergyRole` diagrams) or
pass the action `S` as the first argument to compute cross-species insertions automatically.
"""
function expand_skeleton(
    Σ_skel::DiagramExpr{Rep,SelfEnergyRole}, Σ_ins=Σ_skel; max_order::Int
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    max_order >= 1 || throw(ArgumentError("max_order must be positive, got $max_order"))
    return _with_meta_cb(Σ_skel.contour) do c_obj, b_obj
        return _expand_skeleton_cb(Σ_skel, Σ_ins, max_order, c_obj, b_obj)
    end
end

function _expand_skeleton_cb(
    Σ_skel::DiagramExpr{Rep,SelfEnergyRole},
    Σ_ins,
    max_order::Int,
    c_obj::AbstractContour,
    b_obj::AbstractContourBasis,
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    ins_pairs = _collect_skeleton_insertions(Σ_ins)

    # Verify that every internal bold species in Σ_skel with room for a 1-loop insertion
    # is covered by Σ_ins, preventing silent omission of cross-species insertions.
    covered_fams = Set{FieldFamily{Mixed}}()
    for (k_ins, _) in ins_pairs
        if length(k_ins.graph.legs) == 2
            push!(covered_fams, k_ins.graph.legs[1].field.family)
            push!(covered_fams, k_ins.graph.legs[2].field.family)
        end
    end
    missing_fams = FieldFamily{Mixed}[]
    for (k, _) in Σ_skel.terms
        Int(k.graph.n_vertices) < max_order || continue
        for e in k.graph.edges
            e.spec.role === LineRole.Full || continue
            f = e.src_field.family
            if !(f in covered_fams) && !(f in missing_fams)
                push!(missing_fams, f)
            end
        end
    end
    if !isempty(missing_fams)
        fnames = join([string(f.name) for f in missing_fams], ", ")
        throw(
            ArgumentError(
                "expand_skeleton found internal bold propagator(s) for species ($fnames) not present in `Σ_ins`; pass all species self-energies as a Tuple/Dict (e.g. `expand_skeleton(Σ_up, (Σ_up, Σ_dn); max_order=$max_order)`) or call `expand_skeleton(S, Σ_skel; max_order=$max_order)`",
            ),
        )
    end

    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in weighted_pairs(Σ_skel)
        Int(k.graph.n_vertices) <= max_order || continue
        _expand_skeleton_rec!(
            out, ins_pairs, c_obj, b_obj, Σ_skel.is_physical, max_order, k.graph, w, 1
        )
    end

    return DiagramExpr{Rep,SelfEnergyRole}(
        out,
        Σ_skel.is_physical,
        copy(Σ_skel.families),
        Σ_skel.contour,
        copy(Σ_skel.resummed),
    )
end

function expand_skeleton(
    S::Union{QExpr,Action}, Σ_skel::DiagramExpr{Rep,SelfEnergyRole}; max_order::Int
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    max_order >= 1 || throw(ArgumentError("max_order must be positive, got $max_order"))
    needed = FieldFamily{Mixed}[]
    for (k, _) in Σ_skel.terms
        for e in k.graph.edges
            e.spec.role === LineRole.Full || continue
            f = e.src_field.family
            f in needed || push!(needed, f)
        end
    end
    rep_val = Rep === CoordinateRep ? CoordinateRep : MomentumRep
    ins_list = DiagramExpr{Rep,SelfEnergyRole}[]
    for f in needed
        Σ_f = self_energy(
            S,
            1:max_order;
            target=f,
            skeleton=true,
            physical=Σ_skel.is_physical,
            representation=rep_val,
        )
        push!(ins_list, Σ_f)
    end
    return expand_skeleton(Σ_skel, ins_list; max_order=max_order)
end

"""
    BetheSalpeterResummation

Symbolic 4-point Bethe-Salpeter ladder/RPA vertex resummation
`Γ = Γ₀ + Γ₀ Π Γ` across [`ChannelKind`](@ref) (`ParticleHole`, `ParticleParticle`,
`Diffuson`, `Cooperon`) channels. Supports `dyson_expand` and `collective_mode_poles`.
"""
struct BetheSalpeterResummation
    name::Symbol
    channel::ChannelKind.T
    resummed::ResummedPropagator
end

function Base.isequal(a::BetheSalpeterResummation, b::BetheSalpeterResummation)::Bool
    return a.name === b.name && a.channel === b.channel && isequal(a.resummed, b.resummed)
end
Base.:(==)(a::BetheSalpeterResummation, b::BetheSalpeterResummation) = isequal(a, b)
function Base.hash(B::BetheSalpeterResummation, h::UInt)
    return hash(
        BetheSalpeterResummation, hash(B.resummed, hash(B.channel, hash(B.name, h)))
    )
end
function Base.show(io::IO, B::BetheSalpeterResummation)
    print(
        io,
        "BetheSalpeterResummation(",
        B.name,
        ", channel=",
        B.channel,
        ", bare=",
        B.resummed.bare.name,
        ")",
    )
    return nothing
end

"""
    bethe_salpeter_resum(bare_vertex, Π::DiagramExpr{MomentumRep, SelfEnergyRole};
                         channel=ChannelKind.ParticleHole, name=:Γ_bs, subtract_bare=false) -> BetheSalpeterResummation

Construct a 4-point Bethe-Salpeter ladder/RPA resummation `Γ = Γ₀ + Γ₀ Π Γ` in channel
`ChannelKind.ParticleHole` (RPA), `ChannelKind.ParticleParticle` (Cooper T-matrix),
`ChannelKind.Diffuson`, or `ChannelKind.Cooperon`.
"""
function bethe_salpeter_resum(
    bare_vertex,
    Π::DiagramExpr{MomentumRep,SelfEnergyRole};
    channel::ChannelKind.T=ChannelKind.ParticleHole,
    name::Symbol=:Γ_bs,
    subtract_bare::Bool=false,
)::BetheSalpeterResummation
    channel !== ChannelKind.Dyson || throw(
        ArgumentError(
            "bethe_salpeter_resum channel must be ParticleHole, ParticleParticle, Diffuson, or Cooperon, got $(channel)",
        ),
    )
    W = dyson_resum(bare_vertex, Π; name=name, channel=channel, subtract_bare=subtract_bare)
    return BetheSalpeterResummation(name, channel, W)
end

function dyson_expand(
    B::BetheSalpeterResummation; max_order::Int=1
)::DiagramExpr{MomentumRep,PropagatorRole}
    return dyson_expand(B.resummed; max_order=max_order)
end

function component(B::BetheSalpeterResummation, which::AbstractComponent)
    return component(B.resummed, which)
end
Base.getindex(B::BetheSalpeterResummation, which::ComponentArg) = component(B, which)
