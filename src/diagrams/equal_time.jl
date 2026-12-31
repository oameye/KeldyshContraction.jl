# Equal-time lines as exact numbers.
#
# A line that starts and ends at one time is fixed by the canonical commutator, whatever the
# state or the dispersion: ∫dω/2π Gᴿ = -iθ(s) and ∫dω/2π Gᴬ = iθ(-s), with s the time shift of
# the vertex and θ(0) = 1/2. Such a line becomes an `EqualTime` line of value 1. Its spatial
# loop integral stays: it is δ(0) = ∫_l 1 of the commutator, which cancels the vacuum part of Gᴷ.

const EQUAL_TIME_LINE = :δ
const SINGLE_MODE_LINE = :one

is_equal_time_line(spec::PropagatorLineSpec)::Bool =
    spec.component === PropagatorComponent.EqualTime

function without_equal_time_lines(g::FeynmanGraph)::FeynmanGraph
    any(e -> is_equal_time_line(e.spec), g.edges) || return g
    edges = filter(e -> !is_equal_time_line(e.spec), g.edges)
    return FeynmanGraph(g.n_vertices, g.n_sites, g.legs, edges, g.skeleton, g.topology)
end

"""
    evaluate_equal_time_lines(d::DiagramExpr{CoordinateRep}, S::Action)

Replace every equal-time Gᴿ and Gᴬ in `d` by its exact value.
"""
function evaluate_equal_time_lines(
    d::DiagramExpr{CoordinateRep,Role}, S::Action
)::DiagramExpr{CoordinateRep,Role} where {Role<:AbstractDiagramRole}
    d.is_physical || return with_free_action(d, S)
    names = Dict{FieldFamily{Mixed},Symbol}()
    for family in d.families
        has_canonical_commutator(S, family) || continue
        names[family] = is_single_mode(S, family) ? SINGLE_MODE_LINE : EQUAL_TIME_LINE
    end
    out = Dict{DiagramKey{CoordinateRep},WeightExpr}()
    for (key, w) in d.terms
        graph, factor = evaluate_equal_time_lines(key.graph, names)
        iszero(factor) && continue
        new_key = DiagramKey{CoordinateRep}(graph)
        new_weight = isone(factor) ? w : factor * w
        merged = haskey(out, new_key) ? out[new_key] + new_weight : new_weight
        iszero(merged) ? delete!(out, new_key) : (out[new_key] = merged)
    end
    return DiagramExpr{CoordinateRep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), free_part(S)
    )
end

function evaluate_equal_time_lines(
    g::FeynmanGraph, names::Dict{FieldFamily{Mixed},Symbol}
)::Tuple{FeynmanGraph,Coeff}
    n_sites = Int(g.n_sites)
    classes = _equal_time_classes(n_sites, g.edges)
    is_causal_arc(e) =
        classes[Int(e.src_site)] == classes[Int(e.dst_site)] &&
        e.src_field.branch.kind === BranchKind.Rotated &&
        (
            e.spec.component === PropagatorComponent.Retarded ||
            e.spec.component === PropagatorComponent.Advanced
        )
    factor = one(Coeff)
    is_shift_spent = true
    edges = copy(g.edges)
    for (i, e) in pairs(edges)
        is_causal_arc(e) || continue
        if has_exact_equal_time_value(e, names)
            factor *= equal_time_value(e)
            iszero(factor) && return (g, factor)
            edges[i] = equal_time_edge(e, names[e.src_field.family])
        else
            is_shift_spent = false
        end
    end
    legs = g.legs
    if is_shift_spent
        # A time shift only decides equal-time lines. Without one left it carries no information.
        legs = ExternalLeg[
            ExternalLeg(l.leg_id, l.site, unshifted(l.field), l.indices) for l in g.legs
        ]
        map!(edges, edges) do e
            return PropagatorEdge(
                e.src_site,
                e.dst_site,
                unshifted(e.src_field),
                unshifted(e.dst_field),
                e.spec,
                e.edge_id,
                e.index_spaces,
            )
        end
    end
    edges == g.edges && legs == g.legs && return (g, factor)
    graph, sign = canonicalize_graph_signed(
        Int(g.n_vertices), n_sites, copy(legs), edges, g.skeleton
    )
    return (graph, Int(sign) * factor)
end

function has_exact_equal_time_value(
    e::PropagatorEdge, names::Dict{FieldFamily{Mixed},Symbol}
)::Bool
    return e.spec.is_index_diagonal &&
           (e.spec.role === LineRole.Bare || e.spec.role === LineRole.Full) &&
           haskey(names, e.src_field.family) &&
           haskey(names, e.dst_field.family) &&
           !(e.src_field.family.self_conjugate && is_fermionic(e.src_field.family)) &&
           !(:t in derivative_axes(e.src_field.deriv)) &&
           !(:t in derivative_axes(e.dst_field.deriv))
end

function equal_time_value(e::PropagatorEdge)::Coeff
    # Fields that commute at equal times: a real field, two species, or ψ with itself.
    is_canonical_pair =
        isequal(e.src_field.family, e.dst_field.family) &&
        !e.src_field.family.self_conjugate &&
        e.spec.pairing === PropagatorPairing.Normal
    is_canonical_pair || return zero(Coeff)
    shift = sign(subtraction((e.src_field.reg, e.dst_field.reg)))
    is_retarded = e.spec.component === PropagatorComponent.Retarded
    step = is_retarded ? (1 + shift) // 2 : (1 - shift) // 2
    return Coeff((is_retarded ? -im : im) * step)
end

function equal_time_edge(e::PropagatorEdge, name::Symbol)::PropagatorEdge
    spec = PropagatorLineSpec(
        name,
        e.spec.role,
        PropagatorComponent.EqualTime,
        CausalDirection.NonCausal,
        false,
        e.spec.is_index_diagonal,
        true,
        e.spec.fold_pair,
        e.spec.pairing,
    )
    return with_causal_slots(e, spec, e.spec.component === PropagatorComponent.Retarded)
end

# The two ends of a line in the slots of Gᴿ.
function with_causal_slots(
    e::PropagatorEdge, spec::PropagatorLineSpec, is_retarded::Bool
)::PropagatorEdge
    src = is_retarded ? e.src_field : other_rotated_slot(e.src_field)
    dst = is_retarded ? e.dst_field : other_rotated_slot(e.dst_field)
    return PropagatorEdge(e.src_site, e.dst_site, src, dst, spec, e.edge_id, e.index_spaces)
end

function unshifted(f::FieldSpec)::FieldSpec
    return FieldSpec(
        f.family, f.orientation, f.branch, Regularization.Zero, f.deriv, f.indexed_derivs
    )
end

"""
    restore_equal_time_lines(d::DiagramExpr)

Write every `EqualTime` line of `d` as 2i times the unshifted equal-time Gᴿ, which has the
same value. For operations that work line by line on Gᴿ, Gᴬ and Gᴷ.
"""
function restore_equal_time_lines(
    d::DiagramExpr{Rep,Role}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    any(k -> any(e -> is_equal_time_line(e.spec), k.graph.edges), keys(d.terms)) || return d
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (key, w) in d.terms
        g = key.graph
        n_lines = count(e -> is_equal_time_line(e.spec), g.edges)
        if n_lines == 0
            out[key] = haskey(out, key) ? out[key] + w : w
            continue
        end
        edges = map(g.edges) do e
            is_equal_time_line(e.spec) || return e
            spec = PropagatorLineSpec(
                :G0,
                e.spec.role,
                PropagatorComponent.Retarded,
                CausalDirection.Forward,
                false,
                e.spec.is_index_diagonal,
                false,
                e.spec.fold_pair,
                e.spec.pairing,
            )
            return with_causal_slots(e, spec, true)
        end
        graph, sign = canonicalize_graph_signed(
            Int(g.n_vertices), Int(g.n_sites), copy(g.legs), edges, g.skeleton
        )
        new_key = _rebuild_key_for_rep(Rep, graph)
        new_weight = (Int(sign) * Coeff(2im)^n_lines) * w
        out[new_key] = haskey(out, new_key) ? out[new_key] + new_weight : new_weight
    end
    return DiagramExpr{Rep,Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

#########################
#  What S₀ says about a field
#########################

function free_terms(S::Action, family::FieldFamily)
    return (
        (mono, w) for (mono, w) in S.S0.terms if
        length(mono.fields) == 2 && any(a -> a.name === family.name, mono.fields)
    )
end

"""
Whether the time derivative in S₀ is that of a canonical pair, i ψ̄ ∂ₜ ψ. A field without
terms in S₀ is taken to be canonical.
"""
function has_canonical_commutator(S::Action, family::FieldFamily)::Bool
    is_absent = true
    kinetic = Dict{Tuple{Int,Int},Coeff}()
    for (mono, w) in free_terms(S, family)
        is_absent = false
        a, b = mono.fields
        order_a = Int(derivative_order(a.deriv, 1))
        order_b = Int(derivative_order(b.deriv, 1))
        order_a + order_b == 0 && continue
        family.self_conjugate && continue
        order_a + order_b == 1 && a.name === b.name || return false
        for (factor, c) in w.terms
            is_unit_factor_key(factor) || return false
            # i ψ̄ ∂ₜψ = -i (∂ₜψ̄) ψ up to a total derivative
            is_on_bar = (order_a == 1 ? a : b).orientation === Orientation.Barred
            bar_first = a.orientation === Orientation.Barred
            slots = Int.(
                bar_first ? (a.branch.slot, b.branch.slot) : (b.branch.slot, a.branch.slot)
            )
            sign = (is_on_bar ? -1 : 1) * (is_fermionic(family) && !bar_first ? -1 : 1)
            kinetic[slots] = get(kinetic, slots, zero(Coeff)) + sign * c
        end
    end
    is_absent && return true
    family.self_conjugate && return true
    return !isempty(kinetic) && all(c -> isequal(c, Coeff(im)), values(kinetic))
end

"""
Whether `S` treats `family` as one mode without a position: S₀ contains it, and no spatial
derivative, kernel or index attaches to it.
"""
function is_single_mode(S::Action, family::FieldFamily)::Bool
    isempty(free_terms(S, family)) && return false
    for part in (S.S0, S.S_int), (mono, w) in part.terms
        any(a -> a.name === family.name, mono.fields) || continue
        for a in mono.fields
            a.name === family.name || continue
            all(axis -> axis === :t, derivative_axes(a.deriv)) || return false
            isempty(a.indexed_derivs) || return false
        end
        all(p -> isempty(p.first.kernels), w.terms) || return false
    end
    return true
end
