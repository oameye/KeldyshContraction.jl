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
)::Tuple{Vector{LinearMomentum},Int}
    n_edges = length(edge_endpoints)
    if n_edges == 0
        return LinearMomentum[], 0
    end
    # Incidence matrix A (n_sites x n_edges): +1 incoming (dst), -1 outgoing (src)
    # Conservation at site s: sum_{dst=s} p_e - sum_{src=s} p_e + sum_{leg at s} p_leg = 0
    # => A * p_edges = -source * p_ext
    A = zeros(MomentumCoefficient, n_sites, n_edges)
    for (e, (src, dst)) in enumerate(edge_endpoints)
        src == dst && continue
        A[dst, e] += 1 // 1
        A[src, e] -= 1 // 1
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
    free_cols = Int[c for c in 1:n_edges if !(c in pivot_set)]
    n_loops = length(free_cols)
    nbasis = n_ext + n_loops

    flows = Vector{LinearMomentum}(undef, n_edges)
    # Free edges get unit loop momenta
    for (idx, col) in enumerate(free_cols)
        coeffs = zeros(MomentumCoefficient, nbasis)
        coeffs[n_ext + idx] = 1 // 1
        flows[col] = LinearMomentum(coeffs)
    end
    # Pivot edges solved in terms of external + free loop momenta
    for (row, pcol) in enumerate(pivots)
        coeffs = zeros(MomentumCoefficient, nbasis)
        for j in 1:n_ext
            coeffs[j] = transformed_source[row, j]
        end
        for (idx, fcol) in enumerate(free_cols)
            coeffs[n_ext + idx] = -reduced[row, fcol]
        end
        flows[pcol] = LinearMomentum(coeffs)
    end
    return flows, n_loops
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

    spatial_flows, n_loops = _solve_conservation_flows(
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

    # Check if any edge is static (QuenchedDisorder): solve frequency conservation separately
    has_static = any(e -> e.spec.is_static, g.edges)
    edge_flows = Vector{MomentumEdgeFlow}(undef, n_edges)
    if !has_static
        for i in 1:n_edges
            edge_flows[i] = MomentumEdgeFlow(spatial_flows[i], spatial_flows[i], false)
        end
    else
        # Static edges carry ω = 0; only dynamical edges participate in frequency routing
        dyn_indices = Int[i for i in 1:n_edges if !g.edges[i].spec.is_static]
        dyn_endpoints = Tuple{Int,Int}[edge_endpoints[i] for i in dyn_indices]
        dyn_freq_raw, n_freq_loops = _solve_conservation_flows(
            n_sites, dyn_endpoints, leg_sites, n_ext, ext_coeffs
        )
        # Embed dynamical frequency flows into the shared basis dimension
        zero_mom = LinearMomentum(zeros(MomentumCoefficient, nbasis))
        dyn_map = Dict{Int,LinearMomentum}()
        for (k, eidx) in enumerate(dyn_indices)
            raw = dyn_freq_raw[k]
            coeffs = zeros(MomentumCoefficient, nbasis)
            for j in 1:min(length(raw), nbasis)
                coeffs[j] = raw[j]
            end
            dyn_map[eidx] = LinearMomentum(coeffs)
        end
        for i in 1:n_edges
            if g.edges[i].spec.is_static
                edge_flows[i] = MomentumEdgeFlow(spatial_flows[i], zero_mom, true)
            else
                edge_flows[i] = MomentumEdgeFlow(spatial_flows[i], dyn_map[i], false)
            end
        end
    end

    return MomentumFlowData(
        basis, labels, edge_flows, ext_momenta, UInt16(n_ext), UInt16(n_loops)
    )
end

#########################
#  Fourier Transform on DiagramExpr
#########################

function fourier_transform(
    d::DiagramExpr{CoordinateRep,Role}
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()
    for (k, w) in d.terms
        flow = route_graph_momenta(k.graph)
        mk = DiagramKey{MomentumRep}(k.graph, flow)
        if haskey(out, mk)
            merged = out[mk] + w
            if iszero(merged)
                delete!(out, mk)
            else
                out[mk] = merged
            end
        else
            out[mk] = w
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

function _parse_momentum_shift(
    rule::Pair, labels::Vector{Symbol}
)::Tuple{Int,Vector{MomentumCoefficient}}
    lhs, rhs = rule
    lhs_sym = if lhs isa Symbol
        lhs
    elseif lhs isa Coeff || lhs isa Num || lhs isa SymbolicUtils.BasicSymbolic
        vs = ExactCoefficients.variables(Coeff(lhs))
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
    elseif rhs isa Coeff || rhs isa Num || rhs isa SymbolicUtils.BasicSymbolic
        c = Coeff(rhs)
        for term in ExactCoefficients.poly_terms(c)
            vs = ExactCoefficients.variables(term)
            length(vs) == 1 || throw(
                ArgumentError(
                    "shift_momentum RHS must be a linear combination of basis momenta, got $rhs",
                ),
            )
            v = only(vs)
            e = ExactCoefficients.max_exponent(term, v)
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

"""
    shift_momentum(d::DiagramExpr{MomentumRep, Role}, rule::Pair)

Apply an exact affine momentum shift (e.g. `shift_momentum(Π, :l1 => Dict(:l1 => 1, :q => -1))`
or `shift_momentum(Π, l1 => l1 - q)` with `@params l1 q`) across all routed propagator
edges of `d`, merging any diagrams that become identical after the shift.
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
        nk = DiagramKey{MomentumRep}(k.graph, new_flow)
        if haskey(out, nk)
            merged = out[nk] + w
            if iszero(merged)
                delete!(out, nk)
            else
                out[nk] = merged
            end
        else
            out[nk] = w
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
        UInt16(1), UInt16(1), e.src_field, e.dst_field, e.spec, UInt16(1)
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
momentum-space diagrams containing a momentum vector `MomVec(q_sym, μ)` contracted with a
matrix vertex inserted between two matrix propagator edges whose momenta differ by `±q_sym`.

Each matched 2-edge bubble splits into the exact difference of two 1-edge tadpole loops
(`+S₀(l) - S₀(l + q)`), after which loop-momentum translation invariance (`l -> l - q`)
cancels identical tadpoles identically (e.g. QED 1-loop `ward_reduce(MomVec(:q, μ) * Π, :q) == 0`).
"""
function ward_reduce(
    d::DiagramExpr{MomentumRep,Role}, q_arg::Union{Symbol,Coeff,Num}=:q
)::DiagramExpr{MomentumRep,Role} where {Role<:AbstractDiagramRole}
    q_sym = if q_arg isa Symbol
        q_arg
    else
        vs = ExactCoefficients.variables(Coeff(q_arg))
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

        # Check each WeightExpr term for MomVec(q_sym, μ) contracted with a vertex tensor
        e1, e2 = g.edges[1], g.edges[2]
        same_prop_kind =
            isequal(e1.src_field.family, e2.src_field.family) &&
            isequal(e1.dst_field.family, e2.dst_field.family) &&
            e1.spec.name === e2.spec.name
        if !same_prop_kind
            out[k] = get(out, k, zero(WeightExpr)) + w
            continue
        end

        for (fk, c) in w.terms
            # Find a MomVec matching q_sym (by name or unit external momentum) contracted with a vertex tensor
            mv_pos = findfirst(
                t ->
                    t.species === :MomVec && (
                        t.name === q_sym ||
                        isequal(t.mom1, q_unit) ||
                        (length(t.mom1) == 1 && t.mom1[1] == 1 // 1)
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
            # Find a vertex tensor sharing the Lorentz index label of mu_idx
            vt_pos = findfirst(
                i ->
                    i != mv_pos &&
                    fk.tensors[i].species !== :edge_prop &&
                    any(
                        idx -> idx.name === mu_idx.name && isequal(idx.space, mu_idx.space),
                        fk.tensors[i].indices,
                    ),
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
                (ti == mv_pos || ti == vt_pos || ta.species === :edge_prop) && continue
                push!(rem_tensors, ta)
            end
            rem_fk = FactorKey(fk.cfields, fk.kernels, rem_tensors, fk.mom_monomial)

            # Ward-Takahashi split:
            #   q_μ γ^μ = S₀⁻¹(p2) - S₀⁻¹(p1)  (up to sign_q)
            # => S₀(p1) (q_μ γ^μ) S₀(p2) = sign_q * (S₀(p1) - S₀(p2))
            for (surv_idx, branch_sign) in ((1, sign_q), (2, -sign_q))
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
