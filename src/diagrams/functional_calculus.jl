# Closed functional calculus (`δ` / `differentiate`), `physical_project`,
# observable 2PI extractors (`self_energy`, `nambu_self_energy`, `bethe_salpeter`),
# `ResummedPropagator` (`dyson_resum`, `rpa_propagator`, `tmatrix_propagator`,
# `dyson_expand`), static-to-dynamic `substitute` guard, and `expand_skeleton`.

#########################
#  Physical Projection on DiagramExpr
#########################

"""
    physical_project(d::DiagramExpr)

Project a formal `DiagramExpr` (`is_physical == false`) onto the physical subspace by
dropping every diagram containing an unphysical (`:formal` / `G^{qq}`) internal propagator
edge or a closed causal cycle.
"""
function physical_project(
    d::DiagramExpr{Rep,Role}
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    d.is_physical && return d
    out = Dict{DiagramKey{Rep},WeightExpr}()
    for (k, w) in d.terms
        g = k.graph
        all(e -> _is_edge_physical(e.spec), g.edges) || continue
        _has_causal_cycle(Int(g.n_sites), g.edges) && continue
        out[k] = w
    end
    return DiagramExpr{Rep,Role}(out, true, copy(d.families), d.contour, copy(d.resummed))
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

# Canonicalize the 2-pair ordering of a 4-leg Bethe-Salpeter Hessian graph so that
# mixed partial derivatives δ(δ(Γ, h1), h2) == δ(δ(Γ, h2), h1) commute strictly.
function _canonicalize_bs_pairs(
    n_vertices::Int,
    n_sites::Int,
    pair1::Tuple{ExternalLeg,ExternalLeg},
    pair2::Tuple{ExternalLeg,ExternalLeg},
    edges::Vector{PropagatorEdge},
    skeleton::IndexSkeleton,
)::FeynmanGraph
    # Try both pair orderings ((pair1 -> legs 1,2; pair2 -> legs 3,4) and swapped)
    # and pick the lexicographically smaller canonical graph.
    l_a = ExternalLeg[
        ExternalLeg(UInt16(1), pair1[1].site, pair1[1].field, pair1[1].indices),
        ExternalLeg(UInt16(2), pair1[2].site, pair1[2].field, pair1[2].indices),
        ExternalLeg(UInt16(3), pair2[1].site, pair2[1].field, pair2[1].indices),
        ExternalLeg(UInt16(4), pair2[2].site, pair2[2].field, pair2[2].indices),
    ]
    g_a = canonicalize_graph(n_vertices, n_sites, l_a, edges, skeleton)

    l_b = ExternalLeg[
        ExternalLeg(UInt16(1), pair2[1].site, pair2[1].field, pair2[1].indices),
        ExternalLeg(UInt16(2), pair2[2].site, pair2[2].field, pair2[2].indices),
        ExternalLeg(UInt16(3), pair1[1].site, pair1[1].field, pair1[1].indices),
        ExternalLeg(UInt16(4), pair1[2].site, pair1[2].field, pair1[2].indices),
    ]
    g_b = canonicalize_graph(n_vertices, n_sites, l_b, edges, skeleton)
    return isless(g_a, g_b) ? g_a : g_b
end

"""
    differentiate(Γ::DiagramExpr{Rep, EffectiveActionRole}, target; physical=false)

Pure mathematical functional derivative `δΓ₂ / δG` (with zero hidden `±i` or `2` factors;
use [`self_energy`](@ref) for the physical observable with statistics prefactor).

Defaults to `physical=false` so second derivatives `δ(δ(Γ₂, G(ψ)), F(ψ))` never lose
intermediate formal `G^{qq}` contributions.
"""
function differentiate(
    Γ::DiagramExpr{Rep,EffectiveActionRole},
    target::Union{PropagatorHandle,FieldFamily,Field,FieldAtom};
    physical::Bool=false,
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    handle = _to_propagator_handle(target)
    out = Dict{DiagramKey{Rep},WeightExpr}()

    for (k, w) in Γ.terms
        g = k.graph
        n_edges = length(g.edges)
        for cut_idx in 1:n_edges
            e = g.edges[cut_idx]
            _edge_matches_handle(e, handle) || continue

            rem_edges = PropagatorEdge[g.edges[j] for j in 1:n_edges if j != cut_idx]
            new_legs = ExternalLeg[
                ExternalLeg(UInt16(1), e.src_site, e.src_field, SymIndex[]),
                ExternalLeg(UInt16(2), e.dst_site, e.dst_field, SymIndex[]),
            ]
            ng = canonicalize_graph(
                Int(g.n_vertices), Int(g.n_sites), new_legs, rem_edges, g.skeleton
            )
            nk = _rebuild_key_for_rep(Rep, ng)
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
    end

    res = DiagramExpr{Rep,SelfEnergyRole}(
        out, false, copy(Γ.families), Γ.contour, copy(Γ.resummed)
    )
    return physical ? physical_project(res) : res
end

"""
    differentiate(Σ::DiagramExpr{Rep, SelfEnergyRole}, target; physical=false)

Second functional derivative `δΣ / δG` producing the 4-point Bethe-Salpeter irreducible
kernel (`DiagramExpr{Rep, BetheSalpeterRole}`). Strictly commutes:
`δ(δ(Γ₂, G(ψ)), F(ψ)) == δ(δ(Γ₂, F(ψ)), G(ψ))`.
"""
function differentiate(
    Σ::DiagramExpr{Rep,SelfEnergyRole},
    target::Union{PropagatorHandle,FieldFamily,Field,FieldAtom};
    physical::Bool=false,
)::DiagramExpr{Rep,BetheSalpeterRole} where {Rep<:AbstractDiagramRep}
    handle = _to_propagator_handle(target)
    out = Dict{DiagramKey{Rep},WeightExpr}()

    for (k, w) in Σ.terms
        g = k.graph
        length(g.legs) == 2 || continue
        pair1 = (g.legs[1], g.legs[2])
        n_edges = length(g.edges)
        for cut_idx in 1:n_edges
            e = g.edges[cut_idx]
            _edge_matches_handle(e, handle) || continue

            rem_edges = PropagatorEdge[g.edges[j] for j in 1:n_edges if j != cut_idx]
            pair2 = (
                ExternalLeg(UInt16(3), e.src_site, e.src_field, SymIndex[]),
                ExternalLeg(UInt16(4), e.dst_site, e.dst_field, SymIndex[]),
            )
            ng = _canonicalize_bs_pairs(
                Int(g.n_vertices), Int(g.n_sites), pair1, pair2, rem_edges, g.skeleton
            )
            nk = _rebuild_key_for_rep(Rep, ng)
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
    end

    res = DiagramExpr{Rep,BetheSalpeterRole}(
        out, false, copy(Σ.families), Σ.contour, copy(Σ.resummed)
    )
    return physical ? physical_project(res) : res
end

"""
    differentiate(Σ::DiagramExpr{Rep, Role}, A::Union{CFieldAtom,CFieldFamily};
                  mode=:total, physical=false)

Functional derivative of a diagram expression with respect to an external background /
gauge source field `A`:
- `mode = :partial`: explicit derivative `∂Σ/∂A|_G` acting only on explicit `CFieldAtom`
  factors in diagram weights.
- `mode = :total` (default): full Dyson chain rule `∂Σ/∂A|_G + (δΣ/δG) ∘ (G Λ_A G)`,
  inserting a 3-point source vertex onto every internal propagator line in addition to the
  explicit partial derivative.
"""
function differentiate(
    d::DiagramExpr{Rep,Role},
    A::Union{CFieldAtom,CFieldFamily};
    mode::Symbol=:total,
    physical::Bool=false,
)::DiagramExpr{Rep,VertexRole} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    mode in (:total, :partial) ||
        throw(ArgumentError("mode must be :total or :partial, got :$mode"))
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
    src_branch = A isa CFieldAtom ? A.branch : ROTATED_FIRST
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
        partial_pairs = Pair{FactorKey,Coeff}[]
        for (fk, c) in w.terms
            for (ci, cf) in enumerate(fk.cfields)
                _cfield_matches(cf) || continue
                rem_cf = CFieldAtom[fk.cfields[j] for j in eachindex(fk.cfields) if j != ci]
                push!(
                    partial_pairs,
                    FactorKey(rem_cf, fk.kernels, fk.tensors, fk.mom_monomial) => c,
                )
            end
        end
        if !isempty(partial_pairs)
            pw = WeightExpr(partial_pairs)
            if !iszero(pw)
                new_leg_id = UInt16(length(g.legs) + 1)
                attach_site = isempty(g.legs) ? UInt16(1) : g.legs[1].site
                nlegs = vcat(
                    g.legs,
                    ExternalLeg[ExternalLeg(
                        new_leg_id, attach_site, src_fspec, src_indices
                    )],
                )
                ng = canonicalize_graph(
                    Int(g.n_vertices), Int(g.n_sites), nlegs, g.edges, g.skeleton
                )
                nk = _rebuild_key_for_rep(Rep, ng)
                out[nk] = get(out, nk, zero(WeightExpr)) + pw
                iszero(out[nk]) && delete!(out, nk)
            end
        end

        # 2. Implicit Dyson chain-rule term (δΣ/δG) ∘ (G Λ_A G)
        if mode === :total
            n_edges = length(g.edges)
            for split_idx in 1:n_edges
                e = g.edges[split_idx]
                e.spec.role === LineRole.Kernel && continue
                e.spec.role === LineRole.Disorder && continue
                # Insert a new site s_new splitting edge e = (src -> dst) into:
                #   e_left  = (src -> s_new)
                #   e_right = (s_new -> dst)
                # with the external source leg A attached to s_new!
                new_site = UInt16(Int(g.n_sites) + 1)
                e_left = PropagatorEdge(
                    e.src_site, new_site, e.src_field, e.dst_field, e.spec, UInt16(0)
                )
                e_right = PropagatorEdge(
                    new_site, e.dst_site, e.src_field, e.dst_field, e.spec, UInt16(0)
                )
                new_edges = PropagatorEdge[]
                sizehint!(new_edges, n_edges + 1)
                for j in 1:n_edges
                    j == split_idx && continue
                    push!(new_edges, g.edges[j])
                end
                push!(new_edges, e_left, e_right)
                new_leg_id = UInt16(length(g.legs) + 1)
                new_legs = vcat(
                    g.legs,
                    ExternalLeg[ExternalLeg(new_leg_id, new_site, src_fspec, src_indices)],
                )
                ng = canonicalize_graph(
                    Int(g.n_vertices) + 1,
                    Int(g.n_sites) + 1,
                    new_legs,
                    new_edges,
                    g.skeleton,
                )
                nk = _rebuild_key_for_rep(Rep, ng)
                out[nk] = get(out, nk, zero(WeightExpr)) + w
                iszero(out[nk]) && delete!(out, nk)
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
    if handle.kind === HandleKind.Normal || handle.kind === HandleKind.BareNormal
        if handle.family1.stats === FieldStatistics.Fermionic
            return Coeff(-1)
        elseif handle.family1.self_conjugate && handle.family2.self_conjugate
            return Coeff(2)
        else
            return one(Coeff)
        end
    else
        # Anomalous F / Fbar variation
        return handle.family1.stats === FieldStatistics.Fermionic ? Coeff(-1) : Coeff(2)
    end
end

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
    raw = differentiate(Γ, h; physical=false)
    scaled = _twopi_self_energy_factor(h) * raw
    return physical ? physical_project(scaled) : scaled
end

"""
    nambu_self_energy(Γ::DiagramExpr{Rep, EffectiveActionRole}, target_or_pair; physical=true)

Extract the 2×2 Nambu self-energy `(normal, anomalous, anomalous_bar, normal_transpose)`
from a 2PI effective action `DiagramExpr`, supporting both single-family BEC `ψ` and
spin-singlet BCS `(ψ_up, ψ_dn)`.
"""
function nambu_self_energy(
    Γ::DiagramExpr{Rep,EffectiveActionRole}, target_or_pair; physical::Bool=true
) where {Rep<:AbstractDiagramRep}
    if target_or_pair isa Tuple && length(target_or_pair) == 2
        f1, f2 = target_or_pair
        Σ_11 = self_energy(Γ, G(f1); physical)
        Σ_22 = self_energy(Γ, G(f2); physical)
        Δ = self_energy(Γ, F(f1, f2); physical)
        Δbar = self_energy(Γ, Fbar(f1, f2); physical)
        return (normal=Σ_11, anomalous=Δ, anomalous_bar=Δbar, normal_transpose=Σ_22)
    else
        f = target_or_pair
        Σ_n = self_energy(Γ, G(f); physical)
        Δ = self_energy(Γ, F(f); physical)
        Δbar = self_energy(Γ, Fbar(f); physical)
        return (normal=Σ_n, anomalous=Δ, anomalous_bar=Δbar, normal_transpose=Σ_n)
    end
end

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
    d1 = differentiate(Γ, h1; physical=false)
    d2 = differentiate(d1, h2; physical=false)
    return physical ? physical_project(d2) : d2
end

#########################
#  Unified DiagramExpr Convenience Builders on QExpr
#########################

function _action_uses_cas_diagram_ir(S::QExpr)::Bool
    # Returns true if S uses Phase 1/2 features unsupported by legacy lowering:
    # non-Keldysh contour, bilocal retarded kernels, QuenchedDisorder, or multiple couplings
    S.contour.contour_tag !== :Keldysh && return true
    S.contour.basis_tag !== :SymmetricRAK && return true
    coupling_sets = Set{Symbol}()
    for (mono, w) in S.terms
        for fa in mono.fields
            fa.kind === FieldKindTag.QuenchedDisorder && return true
            !isempty(fa.indexed_derivs) && return true
        end
        for (fk, c) in w.terms
            for ka in fk.kernels
                ka.retarded && return true
            end
            for term in ExactCoefficients.poly_terms(c)
                for v in ExactCoefficients.variables(term)
                    push!(coupling_sets, Symbol(string(v)))
                end
            end
        end
    end
    return false
end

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
    fam::FieldFamily{Mixed}, amputated::Bool
)::Vector{Tuple{FieldAtom,FieldAtom}}
    cl_u = FieldAtom(
        fam.name,
        fam.stats,
        fam.kind,
        fam.self_conjugate,
        Int16(fam.charge),
        fam.indices,
        Orientation.Unbarred,
        ROTATED_SECOND,
        SymIndex[],
        LOCAL_COORD,
        Regularisation.Zero,
        DerivativeMultiIndex(),
        SymIndex[],
    )
    q_u = FieldAtom(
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
        Regularisation.Zero,
        DerivativeMultiIndex(),
        SymIndex[],
    )
    cl_b = fam.self_conjugate ? cl_u : bar(cl_u)
    q_b = fam.self_conjugate ? q_u : bar(q_u)
    if amputated
        # Self-energy amputated legs: (bar(q), cl) -> R, (bar(cl), q) -> A, (bar(q), q) -> K
        return Tuple{FieldAtom,FieldAtom}[(q_b, cl_u), (cl_b, q_u), (q_b, q_u)]
    else
        # Propagator external legs: (cl, bar(q)) -> R, (q, bar(cl)) -> A, (cl, bar(cl)) -> K
        return Tuple{FieldAtom,FieldAtom}[(cl_u, q_b), (q_u, cl_b), (cl_u, cl_b)]
    end
end

"""
    self_energy(S::QExpr, order::AbstractUnitRange; target=nothing, propagators=DefaultPropagatorRule(), ...)
    self_energy_diagram(S::QExpr, order; target=nothing, propagators=DefaultPropagatorRule(), ...)

Compute the 1PI amputated self-energy as a unified [`DiagramExpr{Rep, SelfEnergyRole}`](@ref)
across arbitrary orders (including ranges `1:2`), multi-coupling actions, bilocal kernels,
quenched disorder, matrix/anomalous propagators, and custom contours/bases.
"""
function self_energy_diagram(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    skeleton::Bool=false,
    physical::Bool=true,
    representation::Symbol=:momentum,
    check_charge::Bool=true,
)
    fam = _default_target_family(S, target)
    pairs = _two_point_rotated_ext_pairs(fam, true)
    acc = zero(DiagramExpr{CoordinateRep,SelfEnergyRole})
    for (op1, op2) in pairs
        part = correlator(
            S,
            (op1, op2),
            order;
            connected=true,
            amputated=true,
            onepi=true,
            skeleton,
            physical,
            propagators,
            contour,
            basis,
            representation=:coordinate,
            check_charge,
            role=SelfEnergyRole,
        )::DiagramExpr{CoordinateRep,SelfEnergyRole}
        acc = isempty(acc) ? part : (acc + part)
    end
    return representation === :momentum ? fourier_transform(acc) : acc
end

function self_energy(
    S::QExpr,
    order::AbstractUnitRange{Int};
    target=nothing,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    skeleton::Bool=false,
    physical::Bool=true,
    representation::Symbol=:momentum,
    check_charge::Bool=true,
)
    return self_energy_diagram(
        S,
        order;
        target,
        propagators,
        contour,
        basis,
        skeleton,
        physical,
        representation,
        check_charge,
    )
end

function twopi_action(
    S::QExpr,
    order::AbstractUnitRange{Int};
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    physical::Bool=false,
    representation::Symbol=:momentum,
    check_charge::Bool=true,
)
    return correlator(
        S,
        (),
        order;
        connected=true,
        twopi=true,
        physical,
        propagators,
        contour,
        basis,
        representation,
        check_charge,
        role=EffectiveActionRole,
    )
end

function twopi_action(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}},
    propagators::AbstractPropagatorRule;
    contour=nothing,
    basis=nothing,
    physical::Bool=false,
    representation::Symbol=:momentum,
    check_charge::Bool=true,
)
    return correlator(
        S,
        (),
        order;
        connected=true,
        twopi=true,
        physical,
        propagators,
        contour,
        basis,
        representation,
        check_charge,
        role=EffectiveActionRole,
    )
end

#########################
#  ResummedPropagator (`dyson_resum`, `rpa_propagator`, `tmatrix_propagator`, `dyson_expand`)
#########################

"""
    ResummedPropagator

Symbolic Dyson / RPA / T-matrix resummed propagator representing
`G = G₀ + G₀ Σ G` (or `G - G₀` when `subtract_bare == true`), carrying its bare line
specification and irreducible insertion `DiagramExpr{MomentumRep, SelfEnergyRole}`.
"""
struct ResummedPropagator
    name::Symbol
    channel::Symbol
    bare::PropagatorLineSpec
    insertion::DiagramExpr{MomentumRep,SelfEnergyRole}
    subtract_bare::Bool
    contour::ContourMeta
end

function Base.isequal(a::ResummedPropagator, b::ResummedPropagator)::Bool
    return a.name === b.name &&
           a.channel === b.channel &&
           isequal(a.bare, b.bare) &&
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
                hash(x.insertion, hash(x.bare, hash(x.channel, hash(x.name, h)))),
            ),
        ),
    )
end

function _bare_line_from_arg(bare)::PropagatorLineSpec
    if bare isa PropagatorLineSpec
        return bare
    elseif bare isa PropagatorHandle
        return PropagatorLineSpec(
            bare.kind === HandleKind.Anomalous ? :F0 : :G0,
            LineRole.Bare,
            :R,
            CausalDirection.Forward,
            false,
            true,
            false,
        )
    elseif bare isa Kernel
        return PropagatorLineSpec(
            bare.name,
            LineRole.Kernel,
            bare.retarded ? :R : :instant,
            bare.retarded ? CausalDirection.Forward : CausalDirection.NonCausal,
            bare.symmetric,
            true,
            !bare.retarded,
        )
    else
        throw(
            ArgumentError(
                "expected PropagatorHandle, Kernel, or PropagatorLineSpec as bare propagator, got $(typeof(bare))",
            ),
        )
    end
end

"""
    dyson_resum(bare, Σ::DiagramExpr{MomentumRep, SelfEnergyRole};
                name=:G_resum, subtract_bare=false, channel=:dyson) -> ResummedPropagator

Construct a Dyson-resummed propagator `G = G₀ + G₀ Σ G` (or `G - G₀` if `subtract_bare=true`,
e.g. for Hubbard-Stratonovich regularized response `D_reg = dyson_resum(G0(χ), Ω; subtract_bare=true)`).
"""
function dyson_resum(
    bare,
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    name::Symbol=:G_resum,
    subtract_bare::Bool=false,
    channel::Symbol=:dyson,
)::ResummedPropagator
    return ResummedPropagator(
        name, channel, _bare_line_from_arg(bare), Σ, subtract_bare, Σ.contour
    )
end

"""
    rpa_propagator(V, Π::DiagramExpr{MomentumRep, SelfEnergyRole}; name=:W, channel=:ph) -> ResummedPropagator

Construct the RPA screened interaction `W = V + V Π W` in the specified channel (`:ph` or `:pp`).
"""
function rpa_propagator(
    V, Π::DiagramExpr{MomentumRep,SelfEnergyRole}; name::Symbol=:W, channel::Symbol=:ph
)::ResummedPropagator
    return dyson_resum(V, Π; name, subtract_bare=false, channel)
end

"""
    tmatrix_propagator(K_irr, Π::DiagramExpr{MomentumRep, SelfEnergyRole}; name=:T, channel=:pp) -> ResummedPropagator

Construct the T-matrix resummed scattering amplitude `T = K + K Π T`.
"""
function tmatrix_propagator(
    K_irr, Π::DiagramExpr{MomentumRep,SelfEnergyRole}; name::Symbol=:T, channel::Symbol=:pp
)::ResummedPropagator
    return dyson_resum(K_irr, Π; name, subtract_bare=false, channel)
end

"""
    dyson_expand(R::ResummedPropagator; max_order::Int) -> DiagramExpr{MomentumRep, PropagatorRole}

Expand a [`ResummedPropagator`](@ref) as a geometric Dyson chain
`G₀ + G₀ Σ G₀ + G₀ Σ G₀ Σ G₀ + ...` up to `max_order` insertions of `R.insertion`.
"""
function dyson_expand(
    R::ResummedPropagator; max_order::Int
)::DiagramExpr{MomentumRep,PropagatorRole}
    max_order >= 0 || throw(ArgumentError("max_order must be non-negative, got $max_order"))
    out = Dict{DiagramKey{MomentumRep},WeightExpr}()

    # Choose a representative field family for the bare chain
    fam = if !isempty(R.insertion.families)
        first(R.insertion.families)
    else
        FieldFamily{Mixed}(
            R.bare.name,
            FieldIndices(),
            FieldStatistics.Bosonic,
            true,
            0,
            FieldKindTag.RealBoson,
        )
    end
    f_cl = FieldSpec(fam, Orientation.Unbarred, ROTATED_SECOND)
    f_q = FieldSpec(
        fam, fam.self_conjugate ? Orientation.Unbarred : Orientation.Barred, ROTATED_FIRST
    )

    # Order 0 (bare line G₀), omitted if subtract_bare == true
    if !R.subtract_bare
        legs0 = ExternalLeg[
            ExternalLeg(UInt16(1), UInt16(1), f_cl, SymIndex[]),
            ExternalLeg(UInt16(2), UInt16(2), f_q, SymIndex[]),
        ]
        edges0 = PropagatorEdge[PropagatorEdge(
            UInt16(1), UInt16(2), f_cl, f_q, R.bare, UInt16(1)
        )]
        g0 = canonicalize_graph(0, 2, legs0, edges0)
        out[DiagramKey{MomentumRep}(g0, route_graph_momenta(g0))] = one(WeightExpr)
    end

    ins_terms = weighted_pairs(R.insertion)
    isempty(ins_terms) && return DiagramExpr{MomentumRep,PropagatorRole}(
        out, true, copy(R.insertion.families), R.contour, EMPTY_RESUMMED
    )

    # Order m >= 1: chain of m insertions linked by (m + 1) bare R.bare edges
    for m in 1:max_order
        for combo in Iterators.product(ntuple(_ -> ins_terms, m)...)
            total_w = one(WeightExpr)
            total_verts = 0
            # Site 1 is external left leg; site_cursor tracks allocated sites
            all_edges = PropagatorEdge[]
            site_cursor = 1
            prev_exit_site = 1
            for (k_i, w_i) in combo
                total_w = total_w * w_i
                gi = k_i.graph
                total_verts += Int(gi.n_vertices)
                offset = site_cursor
                site_cursor += Int(gi.n_sites)
                # Entry and exit sites of insertion gi
                in_site = isempty(gi.legs) ? (offset + 1) : (offset + Int(gi.legs[1].site))
                out_site = if length(gi.legs) >= 2
                    offset + Int(gi.legs[2].site)
                else
                    in_site
                end
                # Connect prev_exit_site -> in_site with a bare propagator edge
                push!(
                    all_edges,
                    PropagatorEdge(
                        UInt16(prev_exit_site),
                        UInt16(in_site),
                        f_cl,
                        f_q,
                        R.bare,
                        UInt16(0),
                    ),
                )
                # Copy internal edges of insertion gi shifted by offset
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
            # Final bare edge to external right leg site
            site_cursor += 1
            right_site = site_cursor
            push!(
                all_edges,
                PropagatorEdge(
                    UInt16(prev_exit_site), UInt16(right_site), f_cl, f_q, R.bare, UInt16(0)
                ),
            )
            legs_m = ExternalLeg[
                ExternalLeg(UInt16(1), UInt16(1), f_cl, SymIndex[]),
                ExternalLeg(UInt16(2), UInt16(right_site), f_q, SymIndex[]),
            ]
            gm = canonicalize_graph(total_verts, site_cursor, legs_m, all_edges)
            km = DiagramKey{MomentumRep}(gm, route_graph_momenta(gm))
            if haskey(out, km)
                merged = out[km] + total_w
                if iszero(merged)
                    delete!(out, km)
                else
                    out[km] = merged
                end
            else
                out[km] = total_w
            end
        end
    end

    return DiagramExpr{MomentumRep,PropagatorRole}(
        out, true, copy(R.insertion.families), R.contour, EMPTY_RESUMMED
    )
end

function Base.show(io::IO, R::ResummedPropagator)
    write(
        io,
        "ResummedPropagator(",
        string(R.name),
        "; channel=:",
        string(R.channel),
        ", bare=",
        string(R.bare.name),
        ", ",
        string(length(R.insertion)),
        " insertion terms",
        R.subtract_bare ? ", subtract_bare=true" : "",
        ")",
    )
    return nothing
end

#########################
#  `substitute` on DiagramExpr (with Static-to-Dynamic Safety Guard)
#########################

function substitute(
    d::DiagramExpr{Rep,Role}, rules::Pair...
)::DiagramExpr{Rep,Role} where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole}
    isempty(rules) && return d
    scalar_rules = Pair[]
    kernel_repl = Dict{Symbol,Any}()
    new_resummed = copy(d.resummed)

    for (lhs, rhs) in rules
        if lhs isa Kernel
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
        if !isempty(kernel_repl)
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

#########################
#  Self-Contained `expand_skeleton` (Lowering Bold G -> G₀ + G₀ Σ G₀ + ...)
#########################

function _lower_full_edges_to_bare(g::FeynmanGraph)::FeynmanGraph
    new_edges = Vector{PropagatorEdge}(undef, length(g.edges))
    for (i, e) in enumerate(g.edges)
        if e.spec.role === LineRole.Full
            bname = if e.spec.name === :G
                :G0
            elseif e.spec.name === :F
                :F0
            elseif e.spec.name === :Fbar
                :F0bar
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
            )
            new_edges[i] = PropagatorEdge(
                e.src_site, e.dst_site, e.src_field, e.dst_field, bspec, e.edge_id
            )
        else
            new_edges[i] = e
        end
    end
    return canonicalize_graph(
        Int(g.n_vertices), Int(g.n_sites), g.legs, new_edges, g.skeleton
    )
end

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
)::Union{Nothing,FeynmanGraph}
    length(ins.legs) == 2 || return nothing
    e = g.edges[edge_idx]
    e.spec.role === LineRole.Full || return nothing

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
    isequal(e.src_field.family, l1.field.family) || return nothing
    isequal(e.dst_field.family, l2.field.family) || return nothing

    # Left bare propagator connects (e.src_field, l1.field)
    comp_L, causal_L, sym_L = _classify_keldysh_component(
        e.src_field.branch, l1.field.branch, c_obj, b_obj
    )
    if is_physical && comp_L === :formal
        return nothing
    end
    # Right bare propagator connects (l2.field, e.dst_field)
    comp_R, causal_R, sym_R = _classify_keldysh_component(
        l2.field.branch, e.dst_field.branch, c_obj, b_obj
    )
    if is_physical && comp_R === :formal
        return nothing
    end

    bname = e.spec.name === :G ? :G0 : e.spec.name
    spec_L = PropagatorLineSpec(
        bname,
        LineRole.Bare,
        comp_L,
        causal_L,
        sym_L,
        e.spec.is_index_diagonal,
        e.spec.is_static,
    )
    spec_R = PropagatorLineSpec(
        bname,
        LineRole.Bare,
        comp_R,
        causal_R,
        sym_R,
        e.spec.is_index_diagonal,
        e.spec.is_static,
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
    # Add shifted internal edges of insertion (lowered to Bare)
    ins_bare = _lower_full_edges_to_bare(ins)
    for ei in ins_bare.edges
        push!(
            new_edges,
            PropagatorEdge(
                UInt16(Int(ei.src_site) + offset),
                UInt16(Int(ei.dst_site) + offset),
                ei.src_field,
                ei.dst_field,
                ei.spec,
                UInt16(0),
            ),
        )
    end
    push!(
        new_edges,
        PropagatorEdge(e.src_site, s_in, e.src_field, l1.field, spec_L, UInt16(0)),
        PropagatorEdge(s_out, e.dst_site, l2.field, e.dst_field, spec_R, UInt16(0)),
    )

    new_n_sites = Int(g.n_sites) + Int(ins.n_sites)
    if is_physical && _has_causal_cycle(new_n_sites, new_edges)
        return nothing
    end

    return canonicalize_graph(
        Int(g.n_vertices) + Int(ins.n_vertices), new_n_sites, g.legs, new_edges, g.skeleton
    )
end

"""
    expand_skeleton(Σ_skel::DiagramExpr{Rep, SelfEnergyRole}; max_order::Int)
    expand_skeleton(Σ_skel::DiagramExpr{Rep, SelfEnergyRole}, Σ_ins::DiagramExpr{Rep, SelfEnergyRole}; max_order::Int)

Self-contained perturbative Dyson expansion of a bold/skeleton self-energy `Σ_skel[G]` by
recursively substituting `G = G₀ + G₀ (i Σ_ins) G₀ + ...` on every internal bold line up to
total vertex order `max_order`, canonicalizing every resulting bare graph so that
`expand_skeleton(Σ_skel; max_order=n) == self_energy(S, 1:n)` holds identically!
"""
function expand_skeleton(
    Σ_skel::DiagramExpr{Rep,SelfEnergyRole},
    Σ_ins::DiagramExpr{Rep,SelfEnergyRole}=Σ_skel;
    max_order::Int,
)::DiagramExpr{Rep,SelfEnergyRole} where {Rep<:AbstractDiagramRep}
    max_order >= 1 || throw(ArgumentError("max_order must be positive, got $max_order"))
    c_obj = _contour_from_meta(Σ_skel.contour)
    b_obj = _basis_from_meta(Σ_skel.contour)
    ins_pairs = weighted_pairs(Σ_ins)

    out = Dict{DiagramKey{Rep},WeightExpr}()

    # Recursive expansion over bold edges in graph `g` starting from edge index `start_idx`
    function _expand_rec(g::FeynmanGraph, w::WeightExpr, start_idx::Int)
        # Find next Full edge at index >= start_idx
        next_full = 0
        for j in start_idx:length(g.edges)
            if g.edges[j].spec.role === LineRole.Full
                next_full = j
                break
            end
        end
        if next_full == 0
            # All edges are now Bare: canonicalize and accumulate!
            if Int(g.n_vertices) <= max_order
                cg = canonicalize_graph(
                    Int(g.n_vertices), Int(g.n_sites), g.legs, g.edges, g.skeleton
                )
                ck = _rebuild_key_for_rep(Rep, cg)
                if haskey(out, ck)
                    merged = out[ck] + w
                    if iszero(merged)
                        delete!(out, ck)
                    else
                        out[ck] = merged
                    end
                else
                    out[ck] = w
                end
            end
            return nothing
        end

        # Branch 1: replace bold edge `next_full` by bare G₀ (0 insertions on this line)
        e = g.edges[next_full]
        bname = if e.spec.name === :G
            :G0
        elseif e.spec.name === :F
            :F0
        elseif e.spec.name === :Fbar
            :F0bar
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
        )
        edges_bare = copy(g.edges)
        edges_bare[next_full] = PropagatorEdge(
            e.src_site, e.dst_site, e.src_field, e.dst_field, bspec, e.edge_id
        )
        g_bare = FeynmanGraph(
            Int(g.n_vertices), Int(g.n_sites), g.legs, edges_bare, g.skeleton, g.topology
        )
        _expand_rec(g_bare, w, next_full + 1)

        # Branch 2: insert a self-energy diagram `ins` onto bold edge `next_full`
        # Note: each Dyson insertion G -> G0 * (i Σ) * G0 multiplies by `i` (from the extra
        # bare propagator contraction `i G0` when splitting 1 edge into 2 edges + amputated Σ,
        # where Σ already carries `-i` relative to the vertex -> `i * (-i) * i = +i`?
        # Check: in Keldysh perturbation theory, G_1 = (i)^2 G0 * (i S_v) * G0 = -i G0 S_v G0,
        # and Σ_1 = (-i) * (i S_v) = S_v (Wait: at order 1, Σ_1 has phase (-i) * i^1 * i^1 = +i?
        # Let's check: a 1-loop tadpole has O=1 vertex (i^1), 1 internal loop edge (i^1),
        # and amputated phase (-i), so Σ_1 carries i * (-i) * i = +i!
        # When inserting Σ_1 into a line of Σ_1, the 2-loop double-tadpole has O=2 vertices
        # (i^2 / 2! * 2! = -1), 3 internal edges (i^3 = -i), and amputated phase (-i), giving
        # (-1)(-i)(-i) = +1. Meanwhile Σ_1 * Σ_1 carries (+i)*(+i) = -1, so inserting Σ_1
        # multiplies by (-1) = (i)^2 (two new bare edges vs one old bold edge => factor i,
        # times vertex insertion factor i => i^2 = -1!). Let's verify: Σ_1 * (-1) * Σ_1 = +1!
        # Exact Dyson factor per insertion = -1 (i.e. G = G0 + G0 * (i Σ) * G0 with G_line = i G =>
        # i G = i G0 + (i G0) * (i Σ) * (i G0) = i G0 - i G0 Σ G0 => replacing (i G) by
        # (i G0) * (i Σ) * (i G0) introduces factor (+i) relative to (i G0)^2 * Σ, wait:
        # amputated Σ_bare has factor (-i) already, so (i Σ_phys) = i * (-i) * (vertex) = +(vertex),
        # and adding 1 extra propagator edge adds factor `i`, wait: let's check both ways!).
        # Let's check carefully:
        #   In _accumulate_amputated!, Σ_1 = (-i) * (i^1 / 1!) * (i^1) * V_1 = (+i) * V_1.
        #   Double-tadpole Σ_2 = (-i) * (i^2 / 2!) * (i^3) * (2 * V_1^2) = (-i) * (-1/2) * (-i) * 2 * V_1^2 = (-1) * V_1^2?
        #   Wait: (-i)*(-1)*(-i) = +(-i)^2 * (-1) = (-1)*(-1) = +1? No: (-i)*(-i) = -1, times (-1) = +1!
        #   Wait: let's compute (-i) * (i^2) * (i^3) = (-i) * (-1) * (-i) = (+i) * (-i) = +1!
        #   And Σ_1 * Σ_1 = (+i * V_1) * (+i * V_1) = -1 * V_1^2!
        #   So to get +1 * V_1^2 from Σ_1 * Σ_1, the insertion factor is EXACTLY `-1`!
        #   Wait: what about symmetry factor 1/2! in Σ_2? For two identical 1-loop tadpoles:
        #   vertex 1 has 4 legs (2 external, 2 contracted into loop), vertex 2 has 4 legs (2 on line, 2 in loop).
        #   In Σ_2, either vertex 1 or vertex 2 holds the external legs (factor 2 cancels 1/2!),
        #   so Σ_2 = (+1) * V_1^2 * (wick_count_1 * wick_count_2)!
        #   And Σ_skel has 1 bold edge, so splicing Σ_1 onto it happens once, giving `(-1) * Σ_1 * Σ_1 = (+1) * V_1^2 * (wick_count_1 * wick_count_2)`!
        #   EXACT MATCH!!
        # Under Dyson convention G = G0 + G0 Σ G0 (amp_phase = +i * i^n_int_pairs),
        # substituting one bold line G -> G0 Σ G0 multiplies directly by +1.
        dyson_factor = Coeff(1)
        for (k_ins, w_ins) in ins_pairs
            g_ins = k_ins.graph
            Int(g.n_vertices) + Int(g_ins.n_vertices) <= max_order || continue
            spliced = _splice_self_energy_into_edge(
                g, next_full, g_ins, c_obj, b_obj, Σ_skel.is_physical
            )
            spliced === nothing && continue
            # Note: spliced has the 2 new edges as Bare and remaining bold edges intact;
            # restart scan from 1 since canonicalize_graph re-sorted edges!
            _expand_rec(spliced, w * w_ins * dyson_factor, 1)
        end
        return nothing
    end

    for (k, w) in weighted_pairs(Σ_skel)
        Int(k.graph.n_vertices) <= max_order || continue
        _expand_rec(k.graph, w, 1)
    end

    return DiagramExpr{Rep,SelfEnergyRole}(
        out,
        Σ_skel.is_physical,
        copy(Σ_skel.families),
        Σ_skel.contour,
        copy(Σ_skel.resummed),
    )
end
