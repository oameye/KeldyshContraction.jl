# Generalized N-point & static-disorder affine momentum routing (`MomentumRep`),
# exact loop/external momentum shifting (`shift_momentum`), and algebraic Ward-Takahashi
# reduction (`ward_reduce`).

#########################
#  Generalized N-Point & Static-Disorder Affine Momentum Routing
#########################

function _basis_labels(n_ext::Int, n_loops::Int)::Vector{Symbol}
    labels = Vector{Symbol}(undef, n_ext + n_loops)
    if n_ext == 1
        labels[1] = :q
    else
        for i in 1:n_ext
            labels[i] = Symbol(:q, i)
        end
    end
    for j in 1:n_loops
        labels[n_ext + j] = Symbol(:l, j)
    end
    return labels
end

function _solve_conservation_flows(
    n_sites::Int,
    edge_endpoints::Vector{Tuple{Int,Int}},
    leg_sites::Vector{Int},
    n_ext::Int,
    ext_coeffs::Vector{Vector{MomentumCoefficient}},
)::Tuple{Vector{LinearMomentum},Int,Vector{Int}}
    n_edges = length(edge_endpoints)
    if n_edges == 0
        return LinearMomentum[], 0, Int[]
    end
    # Prefer edges with smaller directed (src, dst) multiplicity as pivot columns so parallel
    # edges (e.g. the two 1->2 lines of a sunset) receive symmetric free loop momenta (q1, q2)
    # while the unique return edge (2->1) gets the momentum-conserving pivot flow q1 + q2 - k.
    mult = Dict{Tuple{Int,Int},Int}()
    for ep in edge_endpoints
        ep[1] == ep[2] && continue
        mult[ep] = get(mult, ep, 0) + 1
    end
    col_order = stable_sort_by!(
        collect(1:n_edges), e -> (get(mult, edge_endpoints[e], typemax(Int)), e)
    )

    # Incidence matrix A (n_sites x n_edges): +1 incoming (dst), -1 outgoing (src)
    # Conservation at site s: sum_{dst=s} p_e - sum_{src=s} p_e + sum_{leg at s} p_leg = 0
    # => A * p_edges = -source * p_ext
    A = zeros(MomentumCoefficient, n_sites, n_edges)
    for (col, orig_e) in enumerate(col_order)
        src, dst = edge_endpoints[orig_e]
        src == dst && continue
        A[dst, col] += 1 // 1
        A[src, col] -= 1 // 1
    end
    source = zeros(MomentumCoefficient, n_sites, max(n_ext, 1))
    if n_ext > 0
        for (l, s) in enumerate(leg_sites)
            for j in 1:n_ext
                source[s, j] -= ext_coeffs[l][j]
            end
        end
    end

    reduced, transformed_source, pivots = _exact_rref_with_source(A, source)
    pivot_set = Set(pivots)
    free_cols_ordered = Int[c for c in 1:n_edges if !(c in pivot_set)]
    n_loops = length(free_cols_ordered)
    nbasis = n_ext + n_loops

    flows = Vector{LinearMomentum}(undef, n_edges)
    # Free edges get unit loop momenta
    for (idx, col) in enumerate(free_cols_ordered)
        coeffs = zeros(MomentumCoefficient, nbasis)
        coeffs[n_ext + idx] = 1 // 1
        flows[col_order[col]] = LinearMomentum(coeffs)
    end
    # Pivot edges solved in terms of external + free loop momenta
    for (row, pcol) in enumerate(pivots)
        coeffs = zeros(MomentumCoefficient, nbasis)
        for j in 1:n_ext
            coeffs[j] = transformed_source[row, j]
        end
        for (idx, fcol) in enumerate(free_cols_ordered)
            coeffs[n_ext + idx] = -reduced[row, fcol]
        end
        flows[col_order[pcol]] = LinearMomentum(coeffs)
    end
    free_orig_cols = Int[col_order[c] for c in free_cols_ordered]
    return flows, n_loops, free_orig_cols
end

function _solve_static_frequency_flows(
    n_sites::Int,
    edge_endpoints::Vector{Tuple{Int,Int}},
    is_static::Vector{Bool},
    spatial_free_cols::Vector{Int},
    leg_sites::Vector{Int},
    n_ext::Int,
    ext_coeffs::Vector{Vector{MomentumCoefficient}},
    nbasis::Int,
)::Vector{LinearMomentum}
    n_edges = length(edge_endpoints)
    n_edges == 0 && return LinearMomentum[]
    # Reorder columns so spatial pivot edges come FIRST and spatial free loop edges come LAST.
    # Then RREF of [A; E_static] keeps the maximum subset of `spatial_free_cols` as free
    # frequency variables, preserving exact 1-to-1 alignment between spatial loop index l_k
    # and frequency loop index ω_{l_k}!
    free_set = Set(spatial_free_cols)
    col_order = vcat(Int[c for c in 1:n_edges if !(c in free_set)], spatial_free_cols)
    spatial_loop_idx = Dict{Int,Int}(
        col => idx for (idx, col) in enumerate(spatial_free_cols)
    )

    static_cols = Int[k for k in 1:n_edges if is_static[col_order[k]]]
    n_rows = n_sites + length(static_cols)
    A = zeros(MomentumCoefficient, n_rows, n_edges)
    for (k, orig_e) in enumerate(col_order)
        src, dst = edge_endpoints[orig_e]
        src == dst && continue
        A[dst, k] += 1 // 1
        A[src, k] -= 1 // 1
    end
    for (r_off, k) in enumerate(static_cols)
        A[n_sites + r_off, k] = 1 // 1
    end

    source = zeros(MomentumCoefficient, n_rows, max(n_ext, 1))
    if n_ext > 0
        for (l, s) in enumerate(leg_sites)
            for j in 1:n_ext
                source[s, j] -= ext_coeffs[l][j]
            end
        end
    end

    reduced, transformed_source, pivots = _exact_rref_with_source(A, source)
    pivot_set = Set(pivots)
    freq_free_ks = Int[k for k in 1:n_edges if !(k in pivot_set)]

    # Assign each surviving free frequency column to its exact spatial loop basis slot
    freq_free_slots = Vector{Int}(undef, length(freq_free_ks))
    for (fi, k) in enumerate(freq_free_ks)
        orig_e = col_order[k]
        lidx = get(spatial_loop_idx, orig_e, fi)
        freq_free_slots[fi] = n_ext + lidx
    end

    flows = Vector{LinearMomentum}(undef, n_edges)
    for (fi, k) in enumerate(freq_free_ks)
        orig_e = col_order[k]
        coeffs = zeros(MomentumCoefficient, nbasis)
        coeffs[freq_free_slots[fi]] = 1 // 1
        flows[orig_e] = LinearMomentum(coeffs)
    end
    for (row, pk) in enumerate(pivots)
        orig_e = col_order[pk]
        coeffs = zeros(MomentumCoefficient, nbasis)
        for j in 1:n_ext
            coeffs[j] = transformed_source[row, j]
        end
        for (fi, fk) in enumerate(freq_free_ks)
            coeffs[freq_free_slots[fi]] = -reduced[row, fk]
        end
        flows[orig_e] = LinearMomentum(coeffs)
    end
    return flows
end

"""
    route_graph_momenta(g::FeynmanGraph) -> MomentumFlowData

Compute exact affine momentum and frequency routing for an arbitrary `N`-point
`FeynmanGraph`, supporting:
- Vacuum (`N = 0`), 1-point (`N = 1`), 2-point (`N = 2`), and general `N >= 3` diagrams
- Two-site bilocal `LineRole.Kernel` edges carrying momentum transfer `q`
- Static `QuenchedDisorder` (`spec.is_static == true`) lines carrying spatial momentum
  transfer at strictly zero frequency (`iszero(flow.freq)`).
"""
function route_graph_momenta(g::FeynmanGraph)::MomentumFlowData
    n_legs = length(g.legs)
    n_sites = Int(g.n_sites)
    n_edges = length(g.edges)

    # Independent external momenta: N >= 2 -> N - 1 independent momenta with p_N = -sum_{i=1}^{N-1} q_i
    n_ext = n_legs >= 2 ? (n_legs - 1) : 0
    ext_coeffs = Vector{Vector{MomentumCoefficient}}(undef, n_legs)
    for l in 1:n_legs
        v = zeros(MomentumCoefficient, max(n_ext, 1))
        if n_ext > 0
            if l <= n_ext
                v[l] = 1 // 1
            else
                for j in 1:n_ext
                    v[j] = -1 // 1
                end
            end
        end
        ext_coeffs[l] = v
    end

    leg_sites = Int[Int(l.site) for l in g.legs]
    edge_endpoints = Tuple{Int,Int}[(Int(e.src_site), Int(e.dst_site)) for e in g.edges]

    spatial_flows, n_loops, spatial_free_cols = _solve_conservation_flows(
        n_sites, edge_endpoints, leg_sites, n_ext, ext_coeffs
    )
    nbasis = n_ext + n_loops
    basis = MomentumBasis(nbasis)
    labels = _basis_labels(n_ext, n_loops)

    # External momenta embedded in the full (n_ext + n_loops) basis
    ext_momenta = Vector{LinearMomentum}(undef, n_legs)
    for l in 1:n_legs
        coeffs = zeros(MomentumCoefficient, nbasis)
        for j in 1:n_ext
            coeffs[j] = ext_coeffs[l][j]
        end
        ext_momenta[l] = LinearMomentum(coeffs)
    end

    # Check if any edge is static (QuenchedDisorder): solve frequency conservation in the
    # aligned spatial loop basis so each dynamical loop keeps its own ω_{l_k}!
    has_static = any(e -> e.spec.is_static, g.edges)
    edge_flows = Vector{MomentumEdgeFlow}(undef, n_edges)
    if !has_static
        for i in 1:n_edges
            edge_flows[i] = MomentumEdgeFlow(spatial_flows[i], spatial_flows[i], false)
        end
    else
        is_static_vec = Bool[e.spec.is_static for e in g.edges]
        freq_flows = _solve_static_frequency_flows(
            n_sites,
            edge_endpoints,
            is_static_vec,
            spatial_free_cols,
            leg_sites,
            n_ext,
            ext_coeffs,
            nbasis,
        )
        for i in 1:n_edges
            edge_flows[i] = MomentumEdgeFlow(
                spatial_flows[i], freq_flows[i], g.edges[i].spec.is_static
            )
        end
    end

    return MomentumFlowData(
        basis, labels, edge_flows, ext_momenta, UInt16(n_ext), UInt16(n_loops)
    )
end

#########################
#  Fourier Transform on DiagramExpr
#########################

function _strip_fs_deriv(fs::FieldSpec)::FieldSpec
    return FieldSpec(
        fs.family,
        fs.orientation,
        fs.branch,
        fs.reg,
        DerivativeMultiIndex(),
        EMPTY_SYM_INDICES,
    )
end

function _strip_and_route_derivatives(
    g::FeynmanGraph
)::Tuple{FeynmanGraph,MomentumFlowData,WeightExpr}
    has_deriv =
        any(
            e ->
                !isempty(e.src_field.deriv) ||
                !isempty(e.dst_field.deriv) ||
                !isempty(e.src_field.indexed_derivs) ||
                !isempty(e.dst_field.indexed_derivs),
            g.edges,
        ) || any(l -> !isempty(l.field.deriv) || !isempty(l.field.indexed_derivs), g.legs)
    if !has_deriv
        return (g, route_graph_momenta(g), one(WeightExpr))
    end

    raw_legs = ExternalLeg[
        ExternalLeg(l.leg_id, l.site, _strip_fs_deriv(l.field), l.indices) for l in g.legs
    ]
    raw_edges = PropagatorEdge[
        PropagatorEdge(
            e.src_site,
            e.dst_site,
            _strip_fs_deriv(e.src_field),
            _strip_fs_deriv(e.dst_field),
            e.spec,
            e.edge_id,
            e.index_spaces,
        ) for e in g.edges
    ]
    stripped_g, site_perm, canon_sgn = _canonicalize_graph_with_perm_signed(
        Int(g.n_vertices), Int(g.n_sites), raw_legs, raw_edges, g.skeleton
    )
    flow = route_graph_momenta(stripped_g)

    poly = canon_sgn == Int8(1) ? _kinematic_identity() : -_kinematic_identity()
    mom_vecs = TensorAtom[]
    mom_vec_phase = one(ComplexRationals)
    used_stripped = fill(false, length(stripped_g.edges))
    for e in g.edges
        u = UInt16(site_perm[Int(e.src_site)])
        v = UInt16(site_perm[Int(e.dst_site)])
        sf0 = _strip_fs_deriv(e.src_field)
        df0 = _strip_fs_deriv(e.dst_field)
        # Apply the exact same canonicalization rule used on stripped_g.edges to match the
        # edge and track whether its orientation flipped relative to e!
        cand_direct = PropagatorEdge(u, v, sf0, df0, e.spec, UInt16(0), e.index_spaces)
        cand_canon = _canonicalize_edge_direction(cand_direct)
        flipped =
            (cand_canon.src_site != u || cand_canon.dst_site != v) ||
            (u == v && !isequal(cand_canon.src_field, sf0))

        matched_ei = 0
        for (ei, se) in enumerate(stripped_g.edges)
            used_stripped[ei] && continue
            if se.src_site == cand_canon.src_site &&
                se.dst_site == cand_canon.dst_site &&
                isequal(se.src_field, cand_canon.src_field) &&
                isequal(se.dst_field, cand_canon.dst_field) &&
                isequal(se.spec, cand_canon.spec)
                matched_ei = ei
                used_stripped[ei] = true
                break
            end
        end
        matched_ei == 0 &&
            error("internal error aligning derivative edge during fourier_transform")
        p = flow.edge_flows[matched_ei].spatial
        # In stripped_g, momentum p flows from cand_canon.src -> cand_canon.dst.
        # If flipped, e.src_field sits at cand_canon.dst (incoming) and e.dst_field sits at cand_canon.src (outgoing).
        for axis in e.src_field.deriv
            poly *= _derivative_factor(p, axis, !flipped)
        end
        for axis in e.dst_field.deriv
            poly *= _derivative_factor(p, axis, flipped)
        end
        for μ in e.src_field.indexed_derivs
            mom_vec_phase *= if !flipped
                ComplexRationals(0 // 1, 1 // 1)
            else
                ComplexRationals(0 // 1, -1 // 1)
            end
            push!(mom_vecs, to_tensor_atom(MomVec(p, μ)))
        end
        for μ in e.dst_field.indexed_derivs
            mom_vec_phase *= if flipped
                ComplexRationals(0 // 1, 1 // 1)
            else
                ComplexRationals(0 // 1, -1 // 1)
            end
            push!(mom_vecs, to_tensor_atom(MomVec(p, μ)))
        end
    end

    for l in g.legs
        isempty(l.field.deriv) && isempty(l.field.indexed_derivs) && continue
        li = findfirst(sl -> sl.leg_id == l.leg_id, stripped_g.legs)
        li === nothing &&
            error("internal error aligning derivative leg during fourier_transform")
        p = flow.ext_momenta[li]
        is_out = l.field.orientation === Orientation.Unbarred
        for axis in l.field.deriv
            poly *= _derivative_factor(p, axis, is_out)
        end
        for μ in l.field.indexed_derivs
            mom_vec_phase *= if is_out
                ComplexRationals(0 // 1, 1 // 1)
            else
                ComplexRationals(0 // 1, -1 // 1)
            end
            push!(mom_vecs, to_tensor_atom(MomVec(p, μ)))
        end
    end

    if isempty(mom_vecs)
        pairs = Pair{FactorKey,Coeff}[]
        for (mono, cr) in poly
            iszero(cr) && continue
            fk = FactorKey(EMPTY_CFIELDS, EMPTY_KERNELS, EMPTY_TENSORS, mono)
            push!(pairs, fk => Coeff(cr))
        end
        return (stripped_g, flow, WeightExpr(pairs))
    end

    te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[mom_vecs => one(DimPoly)])
    contracted_vecs = contract_tensors(te)
    pairs = Pair{FactorKey,Coeff}[]
    for (mono, cr) in poly
        iszero(cr) && continue
        base_c = Coeff(cr * mom_vec_phase)
        for (ts, dp) in contracted_vecs.terms
            c_tot = base_c * Coeff(dp)
            iszero(c_tot) && continue
            fk = FactorKey(EMPTY_CFIELDS, EMPTY_KERNELS, ts, mono)
            push!(pairs, fk => c_tot)
        end
    end
    return (stripped_g, flow, WeightExpr(pairs))
end

function contract_weight_tensors(w::WeightExpr)::WeightExpr
    needs_contract = any(
        p ->
            any(t -> t.species === TensorSpecies.MomVec, p.first.tensors) &&
            length(p.first.tensors) >= 2,
        w.terms,
    )
    needs_contract || return w
    raw = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        if length(fk.tensors) >= 2 &&
            any(t -> t.species === TensorSpecies.MomVec, fk.tensors)
            te = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[fk.tensors => one(DimPoly)])
            ct = contract_tensors(te)
            for (ts, dp) in ct.terms
                nc = c * Coeff(dp)
                iszero(nc) && continue
                push!(raw, FactorKey(fk.cfields, fk.kernels, ts, fk.mom_monomial) => nc)
            end
        else
            push!(raw, fk => c)
        end
    end
    return WeightExpr(raw)
end

"""
    fourier_transform(d::DiagramExpr{CoordinateRep, Role}) -> DiagramExpr{MomentumRep, Role}
    fourier_transform(d::DiagramExpr{MomentumRep, Role}) -> DiagramExpr{MomentumRep, Role}

Transform a coordinate-space [`DiagramExpr`](@ref) to momentum space with exact momentum
conservation and derivative lowering.

Handles static disorder and bilocal kernels automatically. On a `MomentumRep` diagram,
returns `d` unchanged.

See also [`wigner_transform`](@ref), [`shift`](@ref).
"""
function fourier_transform(
    d::DiagramExpr{CoordinateRep,Role}
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    for (k, w) in d.terms
        stripped_g, flow, deriv_w = _strip_and_route_derivatives(k.graph)
        mw = contract_weight_tensors(w * deriv_w)
        iszero(mw) && continue
        mk = DiagramKey{MomentumRep}(stripped_g, flow)
        if haskey(out, mk)
            merged = out[mk] + mw
            if iszero(merged)
                delete!(out, mk)
            else
                out[mk] = merged
            end
        else
            out[mk] = mw
        end
    end
    return DiagramExpr{MomentumRep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

fourier_transform(d::DiagramExpr{MomentumRep,Role}) where {Role} = d

#########################
#  shift_momentum on DiagramExpr{MomentumRep, Role}
#########################

function _try_parse_rational_literal(ex)::Union{Nothing,MomentumCoefficient}
    ex isa Union{Integer,Rational} && return Rational{Int}(ex)
    if ex isa Expr && ex.head === :call
        op = ex.args[1]
        if op === :- && length(ex.args) == 2
            v = _try_parse_rational_literal(ex.args[2])
            return v === nothing ? nothing : -v
        elseif op === :+ && length(ex.args) == 2
            return _try_parse_rational_literal(ex.args[2])
        elseif (op === :// || op === :/) && length(ex.args) == 3
            a = _try_parse_rational_literal(ex.args[2])
            b = _try_parse_rational_literal(ex.args[3])
            return (a !== nothing && b !== nothing && !iszero(b)) ? (a / b) : nothing
        end
    end
    return nothing
end

function _accumulate_expr_momentum!(
    coeffs::Vector{MomentumCoefficient},
    ex,
    labels::Vector{Symbol},
    scale::MomentumCoefficient,
)::Nothing
    if ex isa Union{Integer,Rational} && iszero(ex)
        return nothing
    elseif ex isa Symbol
        j = findfirst(==(ex), labels)
        j === nothing && throw(
            ArgumentError("unknown momentum symbol $ex in shift_momentum (basis: $labels)"),
        )
        coeffs[j] += scale
        return nothing
    elseif ex isa Expr && ex.head === :call
        op = ex.args[1]
        nargs = length(ex.args) - 1
        if op === :+
            for i in 2:length(ex.args)
                _accumulate_expr_momentum!(coeffs, ex.args[i], labels, scale)
            end
            return nothing
        elseif op === :-
            if nargs == 1
                _accumulate_expr_momentum!(coeffs, ex.args[2], labels, -scale)
                return nothing
            elseif nargs == 2
                _accumulate_expr_momentum!(coeffs, ex.args[2], labels, scale)
                _accumulate_expr_momentum!(coeffs, ex.args[3], labels, -scale)
                return nothing
            end
        elseif op === :* && nargs >= 2
            num_scale = one(MomentumCoefficient)
            sym_term = nothing
            for i in 2:length(ex.args)
                rv = _try_parse_rational_literal(ex.args[i])
                if rv !== nothing
                    num_scale *= rv
                elseif sym_term === nothing
                    sym_term = ex.args[i]
                else
                    sym_term = nothing
                    break
                end
            end
            if sym_term !== nothing
                _accumulate_expr_momentum!(coeffs, sym_term, labels, scale * num_scale)
                return nothing
            elseif iszero(num_scale)
                return nothing
            end
        elseif (op === :/ || op === ://) && nargs == 2
            b = _try_parse_rational_literal(ex.args[3])
            if b !== nothing && !iszero(b)
                _accumulate_expr_momentum!(coeffs, ex.args[2], labels, scale / b)
                return nothing
            end
        end
    end
    return throw(
        ArgumentError(
            "shift_momentum RHS expression must be a linear rational combination of basis momenta $labels, got $ex",
        ),
    )
end

function _parse_momentum_shift(
    rule::Pair, labels::Vector{Symbol}
)::Tuple{Int,Vector{MomentumCoefficient}}
    lhs, rhs = rule
    lhs_sym = if lhs isa Symbol
        lhs
    elseif lhs isa Coeff || lhs isa Num || lhs isa SymbolicUtils.BasicSymbolic
        vs = ExactScalars.variables(Coeff(lhs))
        length(vs) == 1 || throw(
            ArgumentError(
                "shift_momentum LHS must be a single momentum variable, got $lhs"
            ),
        )
        Symbol(string(only(vs)))
    else
        throw(ArgumentError("unsupported shift_momentum LHS: $(typeof(lhs))"))
    end
    target_idx = findfirst(==(lhs_sym), labels)
    target_idx === nothing && return (0, MomentumCoefficient[])

    nbasis = length(labels)
    coeffs = zeros(MomentumCoefficient, nbasis)
    if rhs isa Symbol
        j = findfirst(==(rhs), labels)
        j === nothing && throw(
            ArgumentError(
                "unknown momentum symbol $rhs in shift_momentum (basis: $labels)"
            ),
        )
        coeffs[j] = 1 // 1
    elseif rhs isa Expr
        _accumulate_expr_momentum!(coeffs, rhs, labels, 1 // 1)
    elseif rhs isa Coeff || rhs isa Num || rhs isa SymbolicUtils.BasicSymbolic
        c = Coeff(rhs)
        for term in ExactScalars.terms(c)
            vs = ExactScalars.variables(term)
            length(vs) == 1 || throw(
                ArgumentError(
                    "shift_momentum RHS must be a linear combination of basis momenta, got $rhs",
                ),
            )
            v = only(vs)
            e = last(ExactScalars.order_bounds(term, v))
            e == 1 // 1 || throw(
                ArgumentError("shift_momentum RHS must be linear in $v, got exponent $e"),
            )
            s = Symbol(string(v))
            j = findfirst(==(s), labels)
            j === nothing && throw(
                ArgumentError(
                    "unknown momentum symbol $s in shift_momentum (basis: $labels)"
                ),
            )
            sc = term / Coeff(v)
            is_rational_scalar(sc) || throw(
                ArgumentError("shift_momentum coefficients must be rational, got $sc")
            )
            cr = to_complex_rational(sc)
            iszero(imag(cr)) || throw(
                ArgumentError("shift_momentum coefficients must be real rational, got $cr"),
            )
            coeffs[j] += real(cr)
        end
    elseif rhs isa AbstractDict || rhs isa AbstractVector{<:Pair}
        for (sym, val) in rhs
            j = findfirst(==(Symbol(sym)), labels)
            j === nothing && throw(
                ArgumentError(
                    "unknown momentum symbol $sym in shift_momentum (basis: $labels)"
                ),
            )
            coeffs[j] += Rational{Int}(val)
        end
    else
        throw(ArgumentError("unsupported shift_momentum RHS: $(typeof(rhs))"))
    end
    return (target_idx, coeffs)
end

function _apply_linear_shift(
    m::LinearMomentum, target_idx::Int, replacement::Vector{MomentumCoefficient}
)::LinearMomentum
    c_t = m[target_idx]
    iszero(c_t) && return m
    out = copy(m.coefficients)
    out[target_idx] = 0 // 1
    for j in eachindex(out)
        out[j] += c_t * replacement[j]
    end
    return LinearMomentum(out)
end

function _shift_weight_momenta(
    w::WeightExpr, target_idx::Int, repl::Vector{MomentumCoefficient}
)::WeightExpr
    pairs = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        new_ts =
            if any(
                t ->
                    t.species === TensorSpecies.MomVec ||
                    t.species === TensorSpecies.MomDot,
                fk.tensors,
            )
                TensorAtom[
                    if (
                        t.species === TensorSpecies.MomVec ||
                        t.species === TensorSpecies.MomDot
                    ) && length(t.mom1) == length(repl)
                        m1 = _apply_linear_shift(t.mom1, target_idx, repl)
                        m2 =
                            if t.species === TensorSpecies.MomDot &&
                                length(t.mom2) == length(repl)
                                _apply_linear_shift(t.mom2, target_idx, repl)
                            else
                                t.mom2
                            end
                        TensorAtom(
                            t.species,
                            t.name,
                            t.indices;
                            custom_species=t.custom_species,
                            edge_id=t.edge_id,
                            mom1=m1,
                            mom2=m2,
                            symmetry=t.symmetry,
                        )
                    else
                        t
                    end for t in fk.tensors
                ]
            else
                fk.tensors
            end
        new_mm = if !isempty(fk.mom_monomial)
            comps = MomentumComponent[
                if length(mc.momentum) == length(repl)
                    MomentumComponent(
                        _apply_linear_shift(mc.momentum, target_idx, repl), mc.axis
                    )
                else
                    mc
                end for mc in fk.mom_monomial
            ]
            MomentumMonomial(comps)
        else
            fk.mom_monomial
        end
        push!(pairs, FactorKey(fk.cfields, fk.kernels, new_ts, new_mm) => c)
    end
    return WeightExpr(pairs)
end

"""
    momenta(d::DiagramExpr) -> Vector{Symbol}

Return the ordered vector of distinct routed momentum basis labels (external and loop
momenta, e.g. `[:q, :l1]`) appearing in `d`. Returns an empty vector for coordinate-space
diagrams.
"""
function momenta(d::DiagramExpr{CoordinateRep})::Vector{Symbol}
    return Symbol[]
end
function momenta(d::DiagramExpr)::Vector{Symbol}
    labels = Symbol[]
    for (k, _) in weighted_pairs(d)
        for lbl in k.momentum.basis_labels
            lbl in labels || push!(labels, lbl)
        end
    end
    return labels
end

"""
    shift_momentum(d::DiagramExpr{MomentumRep, Role}, rule::Pair)

Apply an exact affine momentum shift (e.g. `shift_momentum(Π, :l1 => :(l1 - q))`,
`shift_momentum(Π, :l1 => Dict(:l1 => 1, :q => -1))`, or `shift_momentum(Π, l1 => l1 - q)`
with `@params l1 q`) across all routed propagator edges, derivative monomials, and momentum
tensors of `d`, merging identical diagrams.
"""
function shift_momentum(
    d::DiagramExpr{MomentumRep,Role}, rule::Pair
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    for (k, w) in d.terms
        flow = k.momentum
        if isempty(flow.edge_flows)
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end
        target_idx, repl = _parse_momentum_shift(rule, flow.basis_labels)
        if target_idx == 0
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end
        new_edges = Vector{MomentumEdgeFlow}(undef, length(flow.edge_flows))
        for i in eachindex(flow.edge_flows)
            ef = flow.edge_flows[i]
            new_sp = _apply_linear_shift(ef.spatial, target_idx, repl)
            new_fr = ef.is_static ? ef.freq : _apply_linear_shift(ef.freq, target_idx, repl)
            new_edges[i] = MomentumEdgeFlow(new_sp, new_fr, ef.is_static)
        end
        new_flow = MomentumFlowData(
            flow.basis,
            copy(flow.basis_labels),
            new_edges,
            copy(flow.ext_momenta),
            flow.n_external,
            flow.n_loops,
        )
        nw = _shift_weight_momenta(w, target_idx, repl)
        nk = DiagramKey{MomentumRep}(k.graph, new_flow)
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
    return DiagramExpr{MomentumRep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

#########################
#  Exact Ward-Takahashi Algebraic Reduction (`ward_reduce`)
#########################

function _canonicalize_single_edge_loop(
    g::FeynmanGraph, flow::MomentumFlowData
)::Tuple{FeynmanGraph,MomentumFlowData}
    # For a single-edge closed loop (tadpole) carrying momentum ±l1 + c*q,
    # loop-integral translation invariance ∫ d^d l f(l + c*q) = ∫ d^d l f(l)
    # shifts the loop variable l1 -> l1 - c*q so the edge carries pure l1.
    length(g.edges) == 1 || return (g, flow)
    ef = flow.edge_flows[1]
    n_ext = Int(flow.n_external)
    nbasis = length(flow.basis)
    loop_idx = 0
    for j in (n_ext + 1):nbasis
        if !iszero(ef.spatial[j])
            loop_idx = j
            break
        end
    end
    loop_idx == 0 && return (g, flow)
    # Canonical pure-loop momentum: e_loop
    pure = zeros(MomentumCoefficient, nbasis)
    pure[loop_idx] = 1 // 1
    pm = LinearMomentum(pure)
    new_ef = MomentumEdgeFlow(pm, ef.is_static ? zero(pm) : pm, ef.is_static)
    new_flow = MomentumFlowData(
        flow.basis,
        copy(flow.basis_labels),
        MomentumEdgeFlow[new_ef],
        copy(flow.ext_momenta),
        flow.n_external,
        flow.n_loops,
    )
    # Canonicalize single edge endpoints and edge_id to 1
    e = g.edges[1]
    canon_edge = PropagatorEdge(
        UInt16(1), UInt16(1), e.src_field, e.dst_field, e.spec, UInt16(1), e.index_spaces
    )
    # Collapse vertex/edge skeleton to canonical single-loop trace
    canon_graph = FeynmanGraph(
        UInt16(1),
        UInt16(1),
        ExternalLeg[],
        PropagatorEdge[canon_edge],
        EMPTY_INDEX_SKELETON,
        Int[1, 1],
    )
    return (canon_graph, new_flow)
end

"""
    ward_reduce(d::DiagramExpr{MomentumRep, Role}, q_sym::Union{Symbol,Coeff,Num}=:q)

Apply the exact algebraic Ward-Takahashi identity `q_μ γ^μ = S₀⁻¹(l + q) - S₀⁻¹(l)` to
momentum-space matrix-propagator diagrams.

Matches an external momentum four-vector `q_μ` contracted with a matrix vertex between two
matrix propagator edges whose momenta differ by `±q_sym`. Each matched 2-edge bubble splits
into the difference of two 1-edge tadpoles (`+S₀(l) - S₀(l + q)`), after which loop-momentum
translation invariance (`l -> l - q`) cancels identical tadpoles identically.
"""
function ward_reduce(
    d::DiagramExpr{MomentumRep,Role}, q_arg::Union{Symbol,Coeff,Num}=:q
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    q_sym = if q_arg isa Symbol
        q_arg
    else
        vs = ExactScalars.variables(Coeff(q_arg))
        length(vs) == 1 ||
            throw(ArgumentError("ward_reduce expects a single momentum symbol"))
        Symbol(string(only(vs)))
    end

    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    for (k, w) in d.terms
        flow = k.momentum
        g = k.graph
        if length(g.edges) != 2 || length(flow.edge_flows) != 2
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end
        q_idx = findfirst(==(q_sym), flow.basis_labels)
        if q_idx === nothing
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end

        # Check momentum difference between the 2 propagator edges equals ±q_sym
        p1 = flow.edge_flows[1].spatial
        p2 = flow.edge_flows[2].spatial
        q_unit = basis_momentum(flow.basis, q_idx)
        diff_12 = p2 - p1
        sum_12 = p2 + p1
        sign_q = if isequal(diff_12, q_unit)
            1
        elseif isequal(diff_12, -q_unit)
            -1
        elseif isequal(sum_12, q_unit)
            1
        elseif isequal(sum_12, -q_unit)
            -1
        else
            0
        end
        if sign_q == 0
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end

        # Require identical non-diagonal matrix propagator family and name; allow Keldysh
        # matrix components where (G_0^{-1})^R G_0^R = 1, (G_0^{-1})^A G_0^A = 1, and
        # on-shell (G_0^{-1}) G_0^K = 0 (and similarly G_0^{<,>} on ContourPM).
        e1, e2 = g.edges[1], g.edges[2]
        same_prop_kind =
            !e1.spec.is_index_diagonal &&
            !e2.spec.is_index_diagonal &&
            isequal(e1.src_field.family, e2.src_field.family) &&
            isequal(e1.dst_field.family, e2.dst_field.family) &&
            e1.spec.name === e2.spec.name
        if !same_prop_kind
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end
        c1, c2 = e1.spec.component, e2.spec.component
        is_inv1 =
            c1 === PropagatorComponent.Generic ||
            c1 === PropagatorComponent.Retarded ||
            c1 === PropagatorComponent.Advanced ||
            c1 === PropagatorComponent.TimeOrdered ||
            c1 === PropagatorComponent.AntiTimeOrdered ||
            c1 === PropagatorComponent.Matsubara
        is_inv2 =
            c2 === PropagatorComponent.Generic ||
            c2 === PropagatorComponent.Retarded ||
            c2 === PropagatorComponent.Advanced ||
            c2 === PropagatorComponent.TimeOrdered ||
            c2 === PropagatorComponent.AntiTimeOrdered ||
            c2 === PropagatorComponent.Matsubara
        is_onshell1 =
            c1 === PropagatorComponent.Keldysh ||
            c1 === PropagatorComponent.Lesser ||
            c1 === PropagatorComponent.Greater
        is_onshell2 =
            c2 === PropagatorComponent.Keldysh ||
            c2 === PropagatorComponent.Lesser ||
            c2 === PropagatorComponent.Greater
        # Inv-sign of S_0^{-1} G_0: +1 for R/A/T/M, -1 for Ttilde
        inv_sgn1 = c1 === PropagatorComponent.AntiTimeOrdered ? -1 : 1
        inv_sgn2 = c2 === PropagatorComponent.AntiTimeOrdered ? -1 : 1
        if !(is_inv1 || is_onshell1) || !(is_inv2 || is_onshell2)
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end

        for (fk, c) in w.terms
            # Match MomVec specifically by momentum symbol or unit vector along q_idx
            mv_pos = findfirst(
                t ->
                    t.species === TensorSpecies.MomVec && (
                        t.name === q_sym ||
                        isequal(t.mom1, q_unit) ||
                        (
                            q_idx <= length(t.mom1) &&
                            t.mom1[q_idx] == 1 // 1 &&
                            all(j -> j == q_idx || iszero(t.mom1[j]), 1:length(t.mom1))
                        )
                    ),
                fk.tensors,
            )
            if mv_pos === nothing
                wk = WeightExpr(Pair{FactorKey,Coeff}[fk => c])
                out[k] = get(out, k, zero(WeightExpr)) + wk
                continue
            end
            mv = fk.tensors[mv_pos]
            mu_idx = mv.indices[1]
            # Verify two EdgeProp matrix propagators are present and connected through
            # a conserved Dirac/vector-matrix vertex tensor contracting with mu_idx.
            ep_tensors = TensorAtom[
                t for t in fk.tensors if t.species === TensorSpecies.EdgeProp
            ]
            if length(ep_tensors) != 2
                wk = WeightExpr(Pair{FactorKey,Coeff}[fk => c])
                out[k] = get(out, k, zero(WeightExpr)) + wk
                continue
            end
            vt_pos = findfirst(
                i -> begin
                    i == mv_pos && return false
                    ta = fk.tensors[i]
                    ta.species === TensorSpecies.EdgeProp && return false
                    is_conserved_vertex =
                        ta.species === TensorSpecies.DiracGamma ||
                        (ta.species === TensorSpecies.Custom && ta.name === :γ)
                    is_conserved_vertex || return false
                    length(ta.indices) == 3 || return false
                    has_mu = any(
                        idx ->
                            idx.name === mu_idx.name &&
                            isequal(idx.space, mu_idx.space) &&
                            can_contract(mu_idx, idx),
                        ta.indices,
                    )
                    has_mu || return false
                    touches_ep1 = any(
                        idx -> any(
                            eidx -> same_index_label(idx, eidx),
                            ep_tensors[1].indices,
                        ),
                        ta.indices,
                    )
                    touches_ep2 = any(
                        idx -> any(
                            eidx -> same_index_label(idx, eidx),
                            ep_tensors[2].indices,
                        ),
                        ta.indices,
                    )
                    return touches_ep1 && touches_ep2
                end,
                eachindex(fk.tensors),
            )
            if vt_pos === nothing
                wk = WeightExpr(Pair{FactorKey,Coeff}[fk => c])
                out[k] = get(out, k, zero(WeightExpr)) + wk
                continue
            end

            # Keep all remaining tensors (e.g. the other vertex γ^ν) except mv, the contracted γ^μ,
            # and edge_prop tensors (which become a single surviving propagator trace).
            rem_tensors = TensorAtom[]
            for (ti, ta) in enumerate(fk.tensors)
                (ti == mv_pos || ti == vt_pos || ta.species === TensorSpecies.EdgeProp) &&
                    continue
                push!(rem_tensors, ta)
            end
            rem_fk = FactorKey(fk.cfields, fk.kernels, rem_tensors, fk.mom_monomial)

            # Ward-Takahashi split on Keldysh matrix propagators:
            #   q_μ γ^μ = sign_q * (S₀⁻¹(p2) - S₀⁻¹(p1))
            # => S₀(p1) (q_μ γ^μ) S₀(p2) =
            #      +sign_q * (S₀⁻¹(p2) S₀(p2)) * S₀(p1)  (survives iff e2 is invertible: R/A/T/Ttilde/M)
            #      -sign_q * (S₀⁻¹(p1) S₀(p1)) * S₀(p2)  (survives iff e1 is invertible: R/A/T/Ttilde/M)
            # On-shell components (K, lesser, greater) satisfy S₀⁻¹ G^{K,<,>} = 0, so
            # G^R(p+q) (q_μ γ^μ) G^K(p) + G^K(p+q) (q_μ γ^μ) G^A(p) = G^K(p) - G^K(p+q) -> 0!
            for (surv_idx, branch_sign, active) in
                ((1, sign_q * inv_sgn2, is_inv2), (2, -sign_q * inv_sgn1, is_inv1))
                active || continue
                surv_edge = g.edges[surv_idx]
                surv_flow = MomentumFlowData(
                    flow.basis,
                    copy(flow.basis_labels),
                    MomentumEdgeFlow[flow.edge_flows[surv_idx]],
                    copy(flow.ext_momenta),
                    flow.n_external,
                    flow.n_loops,
                )
                sub_g = FeynmanGraph(
                    UInt16(1),
                    UInt16(1),
                    ExternalLeg[],
                    PropagatorEdge[surv_edge],
                    EMPTY_INDEX_SKELETON,
                    Int[1, 1],
                )
                canon_g, canon_flow = _canonicalize_single_edge_loop(sub_g, surv_flow)
                nk = DiagramKey{MomentumRep}(canon_g, canon_flow)
                nw = WeightExpr(Pair{FactorKey,Coeff}[rem_fk => Coeff(branch_sign) * c])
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

    return DiagramExpr{MomentumRep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

shift(d::DiagramExpr{MomentumRep,Role}, pair::Pair) where {Role} = shift_momentum(d, pair)
