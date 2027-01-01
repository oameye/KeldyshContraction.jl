# Layer 4: Three-Tier Numerical Compilation (`CompiledPlan`, `CompiledCollision`,
# `CompiledContourSelfEnergy`, `compile`, `emit_code`, and safety-guarded
# `evaluate(::DiagramExpr, ...)`).

#########################
#  Safety Guard: Propagator-less `evaluate(::DiagramExpr, momenta)`
#########################

function evaluate(d::DiagramExpr{CoordinateRep}, args...; kwargs...)
    return throw(
        ArgumentError(
            "evaluate(::DiagramExpr{CoordinateRep}, ...) requires Fourier transform first (`fourier_transform(d)`) or `compile(d, grid)`",
        ),
    )
end

"""
    evaluate(d::DiagramExpr{MomentumRep}, momenta; G, params=NamedTuple())
    evaluate(d::DiagramExpr{WignerRep{O}}, momenta; G, params=NamedTuple())

Evaluate a momentum-space or Wigner-space [`DiagramExpr`](@ref) at numeric `momenta` using
explicit propagator evaluators `G`.

Pass `G` as a callable `(comp::AbstractComponent, line::Line, p) -> val` or a `NamedTuple`
`(R=..., A=..., K=...)`. For `WignerRep{1}` and `WignerRep{2}`, passing a
[`WignerJet`](@ref)-returning evaluator performs genuine [`moyal_star`](@ref) gradient
expansion across site-separated edges. Calling `evaluate(d, momenta)` without `G=...` throws
`ArgumentError`; for repeated quadrature or AD, use [`compile`](@ref).
"""
function evaluate(d::DiagramExpr{MomentumRep}, momenta; G=nothing, params=NamedTuple())
    G === nothing && throw(
        ArgumentError(
            "evaluate(::DiagramExpr, momenta) requires explicit propagator functions via keyword `G=...` (or use `compile(Σ, domain; lines)`)",
        ),
    )
    plan = compile_callbacks(d; G=G, component=AllComponents())
    n_ext = length(plan.ext_vars)
    n_loop = length(plan.loop_vars)
    length(momenta) == n_ext + n_loop || throw(
        DimensionMismatch(
            "expected $(n_ext + n_loop) momentum arguments ($(n_ext) external + $(n_loop) loop), got $(length(momenta))",
        ),
    )
    ext_vals = ntuple(i -> momenta[i], n_ext)
    loop_vals = [momenta[n_ext + i] for i in 1:n_loop]
    return _eval_compiled_plan(plan, loop_vals, ext_vals, params)
end

function evaluate(
    d::DiagramExpr{WignerRep{O},Role}, momenta; G=nothing, params=NamedTuple()
) where {O,Role<:AbstractDiagramRole}
    G === nothing && throw(
        ArgumentError(
            "evaluate(::DiagramExpr, momenta) requires explicit propagator functions via keyword `G=...` (or use `compile(Σ, domain; lines)`)",
        ),
    )
    plan = compile_callbacks(d; G=G, component=AllComponents())
    n_ext = length(plan.ext_vars)
    n_loop = length(plan.loop_vars)
    length(momenta) == n_ext + n_loop || throw(
        DimensionMismatch(
            "expected $(n_ext + n_loop) momentum arguments ($(n_ext) external + $(n_loop) loop), got $(length(momenta))",
        ),
    )
    ext_vals = ntuple(i -> momenta[i], n_ext)
    loop_vals = [momenta[n_ext + i] for i in 1:n_loop]
    return _eval_compiled_plan(plan, loop_vals, ext_vals, params)
end

#########################
#  Tier 1: `CompiledPlan` for `DiagramExpr{MomentumRep|WignerRep{O}, Role}`
#########################

"""Compiled single propagator edge evaluation instruction."""
struct CompiledEdgeOp
    line::Line
    component::PropagatorComponent.T
    fold_pair::Tuple{Int16,Int16}
    mom_coeffs::Vector{Rational{Int}}
    mom_coeffs_f64::Vector{Float64}
    freq_coeffs::Vector{Rational{Int}}
    freq_coeffs_f64::Vector{Float64}
    has_distinct_freq::Bool
    is_static::Bool
    site_pair::Tuple{UInt16,UInt16}
    ext_coeff::Float64
end

"""Concrete sentinel indicating no optional edge evaluator was supplied."""
struct NoEdgeEvaluator end

"""Concrete bundle of role-specific edge evaluators for `CompiledPlan`."""
struct CompiledEdgeEvaluators{GF,FF,FBF,KF,DF,WF}
    normal::GF
    anomalous::FF
    anomalous_bar::FBF
    kernel::KF
    disorder::DF
    resummed::WF
end

"""Pre-extracted parameter-monomial term inside a compiled diagram term."""
struct CompiledCoeffTerm
    scalar::ExactNum
    scalar_f64::ComplexF64
    param_powers::Vector{Tuple{Int,Int}}
end

function CompiledCoeffTerm(scalar::ExactNum, param_powers::Vector{Tuple{Int,Int}})
    return CompiledCoeffTerm(
        scalar, ExactScalars.evaluate(ComplexF64, scalar), param_powers
    )
end

"""Compiled diagram contribution instruction."""
struct CompiledTermOp
    component::PropagatorComponent.T
    edges::Vector{CompiledEdgeOp}
    wigner_bundles::Vector{Vector{Int}}
    coeff_terms::Vector{CompiledCoeffTerm}
    kinematic::MomentumPolynomial{ComplexRationals}
    has_kin::Bool
    n_basis::Int
    measure_inv_f64::Float64
end

"""
    CompiledPlan

Concrete, AD-safe, Integrals.jl-ready compiled evaluator for a momentum-space or
Wigner-space `DiagramExpr` (any diagram role).

Callable in two forms:
- Positional (`Integrals.jl`-ready): `plan(u::AbstractVector, p)` where `u` holds loop
  momenta and `p` is a `NamedTuple`/`Dict`/`AbstractVector` providing external momenta and
  coupling parameters.
- Interactive keyword: `plan(; k=..., q=..., g=...)`.

Inspect variable names via `ext_vars(plan)`, `loop_vars(plan)`, and `param_vars(plan)`.
"""
struct CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    terms::Vector{CompiledTermOp}
    terms_R::Vector{CompiledTermOp}
    terms_A::Vector{CompiledTermOp}
    terms_K::Vector{CompiledTermOp}
    families::Vector{FieldFamily{Mixed}}
    ext_vars::Vector{Symbol}
    loop_vars::Vector{Symbol}
    param_vars::Vector{Symbol}
    propagator_eval::GF
    spatial_dim::Int
    include_measure::Bool
    selected_component::PropagatorComponent.T
end

ext_vars(p::CompiledPlan) = p.ext_vars
loop_vars(p::CompiledPlan) = p.loop_vars
param_vars(p::CompiledPlan) = p.param_vars

struct _NamedTuplePropagatorAdapter{NT<:NamedTuple}
    funcs::NT
end

@inline function _propagator_component_symbol(
    c::PropagatorComponent.T, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)::Symbol
    c === PropagatorComponent.Retarded && return :R
    c === PropagatorComponent.Advanced && return :A
    c === PropagatorComponent.Keldysh && return :K
    c === PropagatorComponent.Lesser && return :lesser
    c === PropagatorComponent.Greater && return :greater
    c === PropagatorComponent.TimeOrdered && return :T
    c === PropagatorComponent.AntiTimeOrdered && return :Ttilde
    c === PropagatorComponent.Matsubara && return :M
    c === PropagatorComponent.RightMixing && return :rm
    c === PropagatorComponent.LeftMixing && return :lm
    c === PropagatorComponent.Formal && return :formal
    c === PropagatorComponent.Static && return :static
    c === PropagatorComponent.General && return :general
    c === PropagatorComponent.Generic && return :G
    c === PropagatorComponent.EqualTime && return :one
    return Symbol(propagator_component_tag(c, fold_pair))
end

@inline function (a::_NamedTuplePropagatorAdapter)(
    comp::PropagatorComponent.T, _family, p, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)
    if comp === PropagatorComponent.Retarded && haskey(a.funcs, :R)
        return a.funcs.R(p)
    elseif comp === PropagatorComponent.Advanced && haskey(a.funcs, :A)
        return a.funcs.A(p)
    elseif comp === PropagatorComponent.Keldysh && haskey(a.funcs, :K)
        return a.funcs.K(p)
    elseif comp === PropagatorComponent.TimeOrdered && haskey(a.funcs, :T)
        return a.funcs.T(p)
    elseif comp === PropagatorComponent.AntiTimeOrdered && haskey(a.funcs, :Ttilde)
        return a.funcs.Ttilde(p)
    elseif comp === PropagatorComponent.Lesser && haskey(a.funcs, :lesser)
        return a.funcs.lesser(p)
    elseif comp === PropagatorComponent.Greater && haskey(a.funcs, :greater)
        return a.funcs.greater(p)
    elseif comp === PropagatorComponent.Matsubara && haskey(a.funcs, :M)
        return a.funcs.M(p)
    elseif comp === PropagatorComponent.RightMixing && haskey(a.funcs, :rm)
        return a.funcs.rm(p)
    elseif comp === PropagatorComponent.LeftMixing && haskey(a.funcs, :lm)
        return a.funcs.lm(p)
    elseif comp === PropagatorComponent.Static && haskey(a.funcs, :static)
        return a.funcs.static(p)
    else
        sym = _propagator_component_symbol(comp, fold_pair)
        haskey(a.funcs, sym) && return getproperty(a.funcs, sym)(p)
    end
    return throw(KeyError(comp))
end

@inline _wrap_propagator_eval(G::NamedTuple) = _NamedTuplePropagatorAdapter(G)
@inline _wrap_propagator_eval(G) = G

struct _NamedKeyEdgeAdapter{NT<:NamedTuple}
    funcs::NT
end

@inline function _lookup_named_edge(
    ::NamedTuple{()}, name::Symbol, comp::PropagatorComponent.T, fold_pair, p
)
    return throw(KeyError(name))
end
@inline function _lookup_named_edge(
    nt::NamedTuple{Names}, name::Symbol, comp::PropagatorComponent.T, fold_pair, p
) where {Names}
    if Names[1] === name
        entry = getfield(nt, 1)
        if entry isa NamedTuple
            return _NamedTuplePropagatorAdapter(entry)(comp, name, p, fold_pair)
        else
            return entry(p)
        end
    end
    return _lookup_named_edge(
        NamedTuple{Base.tail(Names)}(Base.tail(Tuple(nt))), name, comp, fold_pair, p
    )
end

@inline function (a::_NamedKeyEdgeAdapter)(
    comp::PropagatorComponent.T, line::Line, p, fold_pair::Tuple{Int16,Int16}=ZERO_FOLD_PAIR
)
    return _lookup_named_edge(a.funcs, line.name, comp, fold_pair, p)
end

const _COMPONENT_NT_KEYS = (
    :R, :A, :K, :T, :Ttilde, :lesser, :greater, :M, :rm, :lm, :static
)

@inline _wrap_optional_edge_eval(ev::NoEdgeEvaluator) = ev
@inline function _wrap_optional_edge_eval(ev::NamedTuple{Names}) where {Names}
    if !isempty(Names) && all(k -> k in _COMPONENT_NT_KEYS, Names)
        return _NamedTuplePropagatorAdapter(ev)
    end
    return _NamedKeyEdgeAdapter(ev)
end
@inline _wrap_optional_edge_eval(ev) = ev

function _basis_var_symbol(v::MomentumVariable)::Symbol
    return Symbol(string(v))
end

function _normalize_compile_component(comp::ComponentArg)::PropagatorComponent.T
    return to_propagator_component(as_component(comp))
end

function _bfs_site_distances(adj::Vector{Vector{Int}}, start::Int)::Vector{Int}
    n = length(adj)
    dist = fill(typemax(Int), n)
    (1 <= start <= n) || return dist
    dist[start] = 0
    queue = Int[start]
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        du = dist[u]
        for v in adj[u]
            if dist[v] == typemax(Int)
                dist[v] = du + 1
                push!(queue, v)
            end
        end
    end
    return dist
end

# Precompute topologically ordered Wigner bundles from external leg 1 (left/outgoing)
# through internal vertices (with attached self-loop tadpoles at each vertex) to external
# leg 2 (right/incoming). Parallel edges between the same pair of sites share one bundle
# (pointwise product), while sequential bundles combine via non-commutative Moyal star.
function _order_wigner_bundles(g::FeynmanGraph)::Vector{Vector{Int}}
    isempty(g.edges) && return Vector{Int}[]
    n_sites = Int(g.n_sites)
    self_edges = [Int[] for _ in 1:n_sites]
    pair_edges = Dict{Tuple{Int,Int},Vector{Int}}()
    adj = [Int[] for _ in 1:n_sites]
    for (i, e) in enumerate(g.edges)
        u = Int(e.src_site)
        v = Int(e.dst_site)
        if u == v
            push!(self_edges[u], i)
        else
            key = u < v ? (u, v) : (v, u)
            if !haskey(pair_edges, key)
                pair_edges[key] = Int[]
                push!(adj[u], v)
                push!(adj[v], u)
            end
            push!(pair_edges[key], i)
        end
    end
    for s in 1:n_sites
        stable_sort!(adj[s])
    end

    s_start = isempty(g.legs) ? 1 : Int(g.legs[1].site)
    s_end = length(g.legs) >= 2 ? Int(g.legs[end].site) : s_start

    d_start = _bfs_site_distances(adj, s_start)
    d_end = _bfs_site_distances(adj, s_end)

    sites = collect(1:n_sites)
    if s_start != s_end
        stable_sort_by!(
            sites,
            s -> (
                s == s_start ? 0 : (s == s_end ? 2 : 1),
                d_start[s],
                d_end[s] == typemax(Int) ? 0 : -d_end[s],
                s,
            ),
        )
    else
        stable_sort_by!(sites, s -> (s == s_start ? 0 : 1, d_start[s], s))
    end

    pos = Vector{Int}(undef, n_sites)
    for (idx, s) in enumerate(sites)
        pos[s] = idx
    end

    bundles = Vector{Int}[]
    for s in sites
        if !isempty(self_edges[s])
            push!(bundles, self_edges[s])
        end
        fwd_nbrs = Int[t for t in adj[s] if pos[t] > pos[s]]
        stable_sort_by!(fwd_nbrs, t -> pos[t])
        for t in fwd_nbrs
            key = s < t ? (s, t) : (t, s)
            push!(bundles, pair_edges[key])
        end
    end
    return bundles
end

"""
    compile_callbacks(d::DiagramExpr{MomentumRep|WignerRep{O}, Role}; G, F=..., Fbar=..., K=..., D=..., W=..., component=AllComponents, spatial_dim=1, include_measure=false) -> CompiledPlan
    compile(Σ::DiagramExpr{Rep, SelfEnergyRole}, grid::ContourGrid; params=NamedTuple()) -> CompiledContourSelfEnergy
    compile_kernel(C::CollisionKernel[, grid::MomentumGrid]; grid, dispersion, params=NamedTuple(), width=0.05, measure_factor=nothing) -> CompiledCollision
    compile_kernel(C_nl::NonlocalCollisionKernel; grid, dispersion, V=nothing, D=nothing, params=NamedTuple(), width=0.05, measure_factor=nothing) -> CompiledNonlocalCollision
    compile_kernel(fw::FiniteWidthFrequencyCollision|MultiSectorFiniteWidthCollision; grid, model, params=NamedTuple(), ω=nothing, measure_factor=nothing) -> CompiledFiniteWidthCollision

Compile any symbolic Keldysh diagram or kinetic collision expression into a concrete,
AD-safe numerical evaluator across all 5 compilation tiers:

1. **Diagram integrand (`CompiledPlan`)**: Pass `G` as a `NamedTuple` `(R=..., A=..., K=...)`
   or callable `(comp::AbstractComponent, line::Line, p) -> val` (plus optional `F`/`Fbar`/`K`/`D`/`W`
   evaluators). For `WignerRep{1}` and `WignerRep{2}`, edges connecting distinct site pairs
   combine via [`moyal_star`](@ref) when `G` returns [`WignerJet`](@ref) values.
2. **Real-time / KP contour self-energy (`CompiledContourSelfEnergy`)**: Pass a positional
   [`ContourGrid`](@ref) to evaluate two-time [`ContourBlock`](@ref) self-energies.
3. **Strict-quasiparticle Boltzmann RHS (`CompiledCollision`)**: SciML-compatible
   `(du, u, p, t)` / `(u, p)` / `(u; params=...)` callable on a [`MomentumGrid`](@ref).
4. **Non-local / quenched-disorder collision RHS (`CompiledNonlocalCollision`)**: Supports
   momentum-dependent interaction `V(q)` or disorder `D(q)` form factors.
5. **Finite-width spectral collision RHS (`CompiledFiniteWidthCollision`)**: Evaluates
   off-shell spectral integrals for any `AbstractSpectralModel` such as `Lorentzian`.
"""
function compile_callbacks(
    Σ::DiagramExpr{WignerRep{O},Role};
    G,
    F=NoEdgeEvaluator(),
    Fbar=NoEdgeEvaluator(),
    K=NoEdgeEvaluator(),
    D=NoEdgeEvaluator(),
    W=NoEdgeEvaluator(),
    component::ComponentArg=AllComponents(),
    spatial_dim::Int=1,
    include_measure::Bool=false,
) where {O,Role<:AbstractDiagramRole}
    return _compile_diagram_plan(
        Σ, Val(O), G, F, Fbar, K, D, W, component, spatial_dim, include_measure
    )
end

function compile_callbacks(
    Σ::DiagramExpr{MomentumRep,Role};
    G,
    F=NoEdgeEvaluator(),
    Fbar=NoEdgeEvaluator(),
    K=NoEdgeEvaluator(),
    D=NoEdgeEvaluator(),
    W=NoEdgeEvaluator(),
    component::ComponentArg=AllComponents(),
    spatial_dim::Int=1,
    include_measure::Bool=false,
) where {Role<:AbstractDiagramRole}
    return _compile_diagram_plan(
        Σ, Val(0), G, F, Fbar, K, D, W, component, spatial_dim, include_measure
    )
end

function compile(
    Σ::DiagramExpr{CoordinateRep,SelfEnergyRole}; grid::ContourGrid, params=NamedTuple()
)
    return compile(Σ, grid; params=params)
end

# Closure-independent IR builder for CompiledPlan so `compile(Σ; G=user_fn)` does not
# recompile the diagram-lowering pipeline for every new propagator closure type.
@noinline function _build_plan_ir(
    Σ::DiagramExpr{Rep,Role}, ::Val{O}, component::ComponentArg, spatial_dim::Int
) where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole,O}
    spatial_dim >= 1 || throw(ArgumentError("spatial_dim must be >= 1"))
    norm_comp = _normalize_compile_component(component)
    norm_comp === PropagatorComponent.Formal &&
        throw(ArgumentError("cannot compile formal zero component $(component)"))

    families = FieldFamily{Mixed}[]
    fam_index = Dict{FieldFamily{Mixed},Int}()
    for f in Σ.families
        if !haskey(fam_index, f)
            push!(families, f)
            fam_index[f] = length(families)
        end
    end

    ext_syms = Symbol[]
    loop_syms = Symbol[]
    param_syms = Symbol[]
    param_index = Dict{Symbol,Int}()

    for (key, w) in Σ.terms
        iszero(w) && continue
        flow = key.momentum
        n_ext = Int(flow.n_external)
        if isempty(ext_syms) && n_ext > 0
            for i in 1:n_ext
                lbl = if i <= length(flow.basis_labels)
                    flow.basis_labels[i]
                else
                    _basis_var_symbol(flow.basis[i])
                end
                push!(ext_syms, lbl)
            end
        end
        n_loop = Int(flow.n_loops)
        while length(loop_syms) < n_loop
            idx = length(loop_syms) + 1
            pos = n_ext + idx
            lbl = if pos <= length(flow.basis_labels)
                flow.basis_labels[pos]
            elseif pos <= length(flow.basis)
                _basis_var_symbol(flow.basis[pos])
            else
                Symbol(:l, idx)
            end
            push!(loop_syms, lbl)
        end
        for e in key.graph.edges
            if !haskey(fam_index, e.src_field.family)
                push!(families, e.src_field.family)
                fam_index[e.src_field.family] = length(families)
            end
            if !haskey(fam_index, e.dst_field.family)
                push!(families, e.dst_field.family)
                fam_index[e.dst_field.family] = length(families)
            end
        end
        for (_, c) in w.terms
            for v in ExactScalars.variables(c)
                s = Symbol(string(v))
                if !haskey(param_index, s)
                    push!(param_syms, s)
                    param_index[s] = length(param_syms)
                end
            end
        end
    end
    stable_sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
    end

    compiled_terms = CompiledTermOp[]
    terms_R = CompiledTermOp[]
    terms_A = CompiledTermOp[]
    terms_K = CompiledTermOp[]
    is_two_point_role = (Role <: SelfEnergyRole || Role <: PropagatorRole)
    has_non_rak_comp = false

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = if length(g.legs) == 2 && is_two_point_role
            _two_point_component(g, Role)
        else
            PropagatorComponent.General
        end
        if norm_comp !== PropagatorComponent.General && comp !== norm_comp
            continue
        end
        if !(
            comp === PropagatorComponent.Retarded ||
            comp === PropagatorComponent.Advanced ||
            comp === PropagatorComponent.Keldysh
        )
            has_non_rak_comp = true
        end
        ext_scale = if Role <: SelfEnergyRole && !isempty(g.legs)
            _ext_self_energy_scale(_family_basis_norm(Σ.contour, g.legs[1].field.family), comp)
        elseif Role <: PropagatorRole && !isempty(g.legs)
            inv(_edge_basis_scale(_family_basis_norm(Σ.contour, g.legs[1].field.family), comp))
        else
            one(ExactNum)
        end
        edge_ops = CompiledEdgeOp[]
        edge_scale = one(ExactNum)
        n_ext_flow = Int(flow.n_external)
        for (i, e) in enumerate(g.edges)
            is_equal_time_line(e.spec) && continue
            ecomp = e.spec.component
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, ecomp)
            mom = flow.edge_flows[i].spatial
            fmom = flow.edge_flows[i].freq
            coeffs = Rational{Int}[Rational{Int}(mom[j]) for j in 1:length(mom)]
            coeffs_f64 = Float64[float(c) for c in coeffs]
            fcoeffs = Rational{Int}[Rational{Int}(fmom[j]) for j in 1:length(fmom)]
            fcoeffs_f64 = Float64[float(c) for c in fcoeffs]
            distinct_freq = (coeffs != fcoeffs)
            spair = minmax(e.src_site, e.dst_site)
            ecoeff = (n_ext_flow > 0 && !isempty(coeffs)) ? float(coeffs[1]) : 0.0
            push!(
                edge_ops,
                CompiledEdgeOp(
                    Line(e),
                    ecomp,
                    e.spec.fold_pair,
                    coeffs,
                    coeffs_f64,
                    fcoeffs,
                    fcoeffs_f64,
                    distinct_freq,
                    e.spec.is_static,
                    spair,
                    ecoeff,
                ),
            )
        end
        wbundles =
            O == 0 ? Vector{Int}[] : _order_wigner_bundles(without_equal_time_lines(g))

        kin_groups = Dict{MomentumMonomial,Vector{CompiledCoeffTerm}}()
        for (fk, c) in w.terms
            iszero(c) && continue
            isempty(fk.kernels) || throw(
                ArgumentError(
                    "CompiledPlan cannot silently drop KernelAtom $(fk.kernels[1])"
                ),
            )
            isempty(fk.tensors) || throw(
                ArgumentError(
                    "CompiledPlan cannot silently drop uncontracted TensorAtom $(fk.tensors[1])",
                ),
            )
            isempty(fk.cfields) || throw(
                ArgumentError(
                    "CompiledPlan cannot silently drop CFieldAtom $(fk.cfields[1]); substitute or evaluate background fields first",
                ),
            )
            scaled = c * ext_scale * edge_scale
            cterms = get!(kin_groups, fk.mom_monomial, CompiledCoeffTerm[])
            for mono in ExactScalars.terms(scaled)
                vars = ExactScalars.variables(mono)
                pp = Tuple{Int,Int}[]
                prod_vars = one(ExactNum)
                for v in vars
                    e = last(ExactScalars.order_bounds(mono, v))
                    isone(denominator(e)) || throw(
                        ArgumentError(
                            "CompiledPlan requires integer parameter powers, got $e"
                        ),
                    )
                    ei = Int(numerator(e))
                    push!(pp, (param_index[Symbol(string(v))], ei))
                    prod_vars = prod_vars * (ExactNum(v)^ei)
                end
                scalar_part = mono / prod_vars
                push!(cterms, CompiledCoeffTerm(scalar_part, pp))
            end
        end
        term_loops = length(flow.basis) - n_ext_flow
        meas_inv_f64 =
            term_loops > 0 ? inv((2 * Float64(pi))^(term_loops * spatial_dim)) : 1.0
        for (mm, cterms) in kin_groups
            isempty(cterms) && continue
            kin_poly = MomentumPolynomial(mm, one(ComplexRationals))
            top = CompiledTermOp(
                comp,
                edge_ops,
                wbundles,
                cterms,
                kin_poly,
                !_is_trivial_kinematic(kin_poly),
                length(flow.basis),
                meas_inv_f64,
            )
            push!(compiled_terms, top)
            if comp === PropagatorComponent.Retarded
                push!(terms_R, top)
            elseif comp === PropagatorComponent.Advanced
                push!(terms_A, top)
            elseif comp === PropagatorComponent.Keldysh
                push!(terms_K, top)
            end
        end
    end

    scalar_mode =
        (norm_comp !== PropagatorComponent.General) ||
        !is_two_point_role ||
        has_non_rak_comp
    is_empty = isempty(compiled_terms)
    return (
        compiled_terms,
        terms_R,
        terms_A,
        terms_K,
        families,
        ext_syms,
        loop_syms,
        param_syms,
        norm_comp,
        scalar_mode,
        is_empty,
    )
end

function validate_plan_evaluators(
    compiled_terms::Vector{CompiledTermOp}, F, Fbar, K, D, W
)::Nothing
    for term in compiled_terms
        for eop in term.edges
            if eop.line.role === LineRole.Kernel
                K isa NoEdgeEvaluator && throw(
                    ArgumentError(
                        "CompiledPlan contains kernel edge `$(eop.line.name)` ($(propagator_component_tag(eop.component, eop.fold_pair))); pass keyword `K=...`",
                    ),
                )
            elseif eop.line.role === LineRole.Disorder
                D isa NoEdgeEvaluator && throw(
                    ArgumentError(
                        "CompiledPlan contains quenched disorder edge `$(eop.line.name)`; pass keyword `D=...`",
                    ),
                )
            elseif eop.line.role === LineRole.Resummed
                W isa NoEdgeEvaluator && throw(
                    ArgumentError(
                        "CompiledPlan contains resummed line `$(eop.line.name)` ($(propagator_component_tag(eop.component, eop.fold_pair))); pass keyword `W=...`",
                    ),
                )
            elseif eop.line.role === LineRole.Custom
                throw(
                    ArgumentError(
                        "CompiledPlan does not support LineRole.Custom edge `$(eop.line.name)`; use LineRole.Bare, LineRole.Full, LineRole.Kernel, LineRole.Disorder, or LineRole.Resummed",
                    ),
                )
            elseif eop.line.pairing === PropagatorPairing.Anomalous
                F isa NoEdgeEvaluator && throw(
                    ArgumentError(
                        "CompiledPlan contains anomalous propagator `$(eop.line.name)` ($(propagator_component_tag(eop.component, eop.fold_pair))); pass keyword `F=...`",
                    ),
                )
            elseif eop.line.pairing === PropagatorPairing.AnomalousBar
                Fbar isa NoEdgeEvaluator && throw(
                    ArgumentError(
                        "CompiledPlan contains anomalous propagator `$(eop.line.name)` ($(propagator_component_tag(eop.component, eop.fold_pair))); pass keyword `Fbar=...`",
                    ),
                )
            end
        end
    end
    return nothing
end

function _compile_diagram_plan(
    Σ::DiagramExpr{Rep,Role},
    ::Val{O},
    G,
    F,
    Fbar,
    K,
    D,
    W,
    component::ComponentArg,
    spatial_dim::Int,
    include_measure::Bool,
) where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole,O}
    (compiled_terms, terms_R, terms_A, terms_K, families, ext_syms, loop_syms, param_syms, norm_comp, scalar_mode, is_empty) = _build_plan_ir(
        Σ, Val(O), component, spatial_dim
    )
    validate_plan_evaluators(compiled_terms, F, Fbar, K, D, W)
    ek = Tuple(ext_syms)
    lk = Tuple(loop_syms)
    pk = Tuple(param_syms)
    g_eval = _wrap_propagator_eval(G)
    evals =
        if F isa NoEdgeEvaluator &&
            Fbar isa NoEdgeEvaluator &&
            K isa NoEdgeEvaluator &&
            D isa NoEdgeEvaluator &&
            W isa NoEdgeEvaluator
            g_eval
        else
            CompiledEdgeEvaluators(
                g_eval,
                _wrap_optional_edge_eval(F),
                _wrap_optional_edge_eval(Fbar),
                _wrap_optional_edge_eval(K),
                _wrap_optional_edge_eval(D),
                _wrap_optional_edge_eval(W),
            )
        end
    return CompiledPlan{typeof(evals),spatial_dim,norm_comp,O,scalar_mode,ek,lk,pk,is_empty}(
        compiled_terms,
        terms_R,
        terms_A,
        terms_K,
        families,
        ext_syms,
        loop_syms,
        param_syms,
        evals,
        spatial_dim,
        include_measure,
        norm_comp,
    )
end

@noinline function throw_missing_param(sym::Symbol)
    return throw(KeyError(sym))
end

@noinline function throw_missing_species(sym::Symbol)
    return throw(KeyError("ContourBlock NamedTuple missing species :$sym"))
end

@inline function _lookup_param(params::NamedTuple, sym::Symbol)
    haskey(params, sym) && return getproperty(params, sym)
    return throw_missing_param(sym)
end
function _lookup_param(params::AbstractDict, sym::Symbol)
    haskey(params, sym) && return params[sym]
    for (k, v) in params
        if k isa Coeff
            vs = ExactScalars.variables(k)
            if length(vs) == 1 && Symbol(string(only(vs))) === sym
                return v
            end
        elseif k isa AbstractString && Symbol(k) === sym
            return v
        end
    end
    return throw_missing_param(sym)
end

# Type-stable zero-allocation NamedTuple extraction by compile-time symbol tuple `Val{KS}`.
@inline _extract_nt_by_keys(::NamedTuple, ::Val{()}) = ()
@inline function _extract_nt_by_keys(p::NamedTuple, ::Val{KS}) where {KS}
    k1 = KS[1]::Symbol
    haskey(p, k1) || throw_missing_param(k1)
    return (getfield(p, k1), _extract_nt_by_keys(p, Val(Base.tail(KS)))...)
end

# Type-stable zero-allocation NamedTuple lookup by runtime Symbol, converting to `CT`.
@inline function _lookup_param_as(::Type{CT}, ::NamedTuple{()}, sym::Symbol)::CT where {CT}
    return throw_missing_param(sym)
end
@inline function _lookup_param_as(
    ::Type{CT}, p::NamedTuple{Names}, sym::Symbol
)::CT where {CT,Names}
    Names[1] === sym && return convert(CT, getfield(p, 1))
    return _lookup_param_as(CT, NamedTuple{Base.tail(Names)}(Base.tail(Tuple(p))), sym)
end
@inline function _lookup_param_as(
    ::Type{CT}, params::AbstractDict, sym::Symbol
)::CT where {CT}
    return convert(CT, _lookup_param(params, sym))
end

@inline function use_f64_fastpath(::Type{RT})::Bool where {RT<:Real}
    RT === Float64 && return true
    (RT <: AbstractFloat || RT <: Integer || RT <: Rational) && return false
    return isbitstype(RT) && (promote_type(RT, Float64) === RT)
end

@inline function eval_coeff_scalar(::Type{T}, ct::CompiledCoeffTerm)::T where {T<:Number}
    if T === ComplexF64
        return ct.scalar_f64
    elseif use_f64_fastpath(real(T))
        return convert(T, ct.scalar_f64)
    end
    return _eval_coeff(T, ct.scalar)
end

function _eval_coeff_terms(
    cterms::Vector{CompiledCoeffTerm}, param_vals, ::Type{T}
) where {T<:Number}
    acc = zero(T)
    @inbounds for ct in cterms
        v = eval_coeff_scalar(T, ct)
        for (pidx, pow) in ct.param_powers
            pv = param_vals[pidx]
            v = v * (pow == 1 ? pv : (pow == 2 ? pv * pv : pv^pow))
        end
        acc = acc + v
    end
    return acc
end

@inline _promote_mom_val(::Type{RT}, x::Real) where {RT<:Real} = convert(RT, x)
@inline _promote_mom_val(::Type{RT}, x::Complex) where {RT<:Real} = convert(Complex{RT}, x)
@inline _promote_mom_val(::Type{RT}, x::Tuple) where {RT<:Real} =
    map(v -> _promote_mom_val(RT, v), x)
@inline _promote_mom_val(::Type{RT}, x::NamedTuple{K}) where {RT<:Real,K} =
    NamedTuple{K}(map(v -> _promote_mom_val(RT, v), values(x)))
@inline _promote_mom_val(::Type{RT}, x::AbstractVector) where {RT<:Real} =
    map(v -> _promote_mom_val(RT, v), x)

@inline _promote_mom_collection(::Type{RT}, xs::Tuple) where {RT<:Real} =
    map(v -> _promote_mom_val(RT, v), xs)
@inline _promote_mom_collection(::Type{RT}, xs::AbstractVector{RT}) where {RT<:Real} = xs
@inline _promote_mom_collection(
    ::Type{RT}, xs::AbstractVector{NTuple{D,RT}}
) where {RT<:Real,D} = xs
@inline _promote_mom_collection(::Type{RT}, xs::AbstractVector) where {RT<:Real} =
    [_promote_mom_val(RT, v) for v in xs]

@inline _promote_param_collection(::Type{PT}, ps::Tuple) where {PT<:Number} =
    map(v -> convert(PT, v), ps)
@inline _promote_param_collection(::Type{PT}, ps::AbstractVector{PT}) where {PT<:Number} =
    ps
@inline _promote_param_collection(::Type{PT}, ps::AbstractVector) where {PT<:Number} =
    PT[convert(PT, v) for v in ps]

@inline function _basis_val_at(
    ext_vals, loop_vals, n_ext::Int, i::Int, ::Type{RT}
) where {RT<:Real}
    return if i <= n_ext
        _promote_mom_val(RT, @inbounds ext_vals[i])
    else
        _promote_mom_val(RT, @inbounds loop_vals[i - n_ext])
    end
end

@inline function _basis_val_at(ext_vals, loop_vals, n_ext::Int, i::Int)
    return i <= n_ext ? (@inbounds ext_vals[i]) : (@inbounds loop_vals[i - n_ext])
end

@inline scale_momentum_f64(c::Float64, p) = c * p
@inline scale_momentum_f64(c::Float64, p::Tuple) = map(x -> c * x, p)
@inline function scale_momentum_f64(c::Float64, p::NamedTuple{K}) where {K}
    return NamedTuple{K}(map(x -> c * x, values(p)))
end

function _eval_linear_combo_split(
    coeffs::Vector{Float64}, ext_vals, loop_vals, n_ext::Int, ::Type{RT}
) where {RT<:Real}
    acc = scale_momentum_f64(
        @inbounds(coeffs[1]), _basis_val_at(ext_vals, loop_vals, n_ext, 1, RT)
    )
    @inbounds for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = _add_momentum(
            acc, scale_momentum_f64(c, _basis_val_at(ext_vals, loop_vals, n_ext, i, RT))
        )
    end
    return acc
end

function _eval_linear_combo_split(
    coeffs::Vector{Rational{Int}}, ext_vals, loop_vals, n_ext::Int, ::Type{RT}
) where {RT<:Real}
    acc = _scale_momentum(
        @inbounds(coeffs[1]), _basis_val_at(ext_vals, loop_vals, n_ext, 1, RT)
    )
    @inbounds for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = _add_momentum(
            acc, _scale_momentum(c, _basis_val_at(ext_vals, loop_vals, n_ext, i, RT))
        )
    end
    return acc
end

@inline function combine_freq_spatial(p_freq, p_spatial, ::Val{SD}) where {SD}
    return p_spatial
end

@inline function combine_freq_spatial(p_freq::Tuple, p_spatial::Tuple, ::Val{SD}) where {SD}
    if length(p_spatial) == SD + 1 && !isempty(p_freq)
        return (p_freq[1], Base.tail(p_spatial)...)
    end
    return p_spatial
end

@inline function combine_freq_spatial(
    p_freq::AbstractVector{T1}, p_spatial::AbstractVector{T2}, ::Val{SD}
) where {T1,T2,SD}
    if length(p_spatial) == SD + 1 && !isempty(p_freq)
        T = promote_type(T1, T2)
        out = Vector{T}(undef, length(p_spatial))
        @inbounds out[1] = convert(T, p_freq[1])
        @inbounds for i in 2:length(p_spatial)
            out[i] = convert(T, p_spatial[i])
        end
        return out
    end
    return p_spatial
end

@inline function combine_freq_spatial(
    p_freq::NamedTuple{Names}, p_spatial::NamedTuple{Names}, ::Val{SD}
) where {Names,SD}
    if haskey(p_spatial, :ω)
        return merge(p_spatial, (; ω=p_freq.ω))
    elseif haskey(p_spatial, :omega)
        return merge(p_spatial, (; omega=p_freq.omega))
    end
    return p_spatial
end

@inline function eval_edge_momentum(
    eop::CompiledEdgeOp, ext_vals, loop_vals, n_ext::Int, ::Type{RT}, ::Val{SD}=Val(1)
) where {RT<:Real,SD}
    p_spatial = if use_f64_fastpath(RT)
        _eval_linear_combo_split(eop.mom_coeffs_f64, ext_vals, loop_vals, n_ext, RT)
    else
        _eval_linear_combo_split(eop.mom_coeffs, ext_vals, loop_vals, n_ext, RT)
    end
    if !eop.has_distinct_freq
        return p_spatial
    end
    p_freq = if use_f64_fastpath(RT)
        _eval_linear_combo_split(eop.freq_coeffs_f64, ext_vals, loop_vals, n_ext, RT)
    else
        _eval_linear_combo_split(eop.freq_coeffs, ext_vals, loop_vals, n_ext, RT)
    end
    return combine_freq_spatial(p_freq, p_spatial, Val(SD))
end

@inline function _invoke_edge_eval(
    ev::_NamedTuplePropagatorAdapter, eop::CompiledEdgeOp, line::Line, p_edge
)
    return ev(eop.component, line, p_edge, eop.fold_pair)
end

@inline function _invoke_edge_eval(
    ev::_NamedKeyEdgeAdapter, eop::CompiledEdgeOp, line::Line, p_edge
)
    return ev(eop.component, line, p_edge, eop.fold_pair)
end

@inline function _invoke_edge_eval(ev, eop::CompiledEdgeOp, line::Line, p_edge)
    comp = eop.component
    if comp === PropagatorComponent.Retarded
        return ev(Retarded(), line, p_edge)
    elseif comp === PropagatorComponent.Advanced
        return ev(Advanced(), line, p_edge)
    elseif comp === PropagatorComponent.Keldysh
        return ev(Keldysh(), line, p_edge)
    elseif comp === PropagatorComponent.Lesser
        return ev(Lesser(), line, p_edge)
    elseif comp === PropagatorComponent.Greater
        return ev(Greater(), line, p_edge)
    elseif comp === PropagatorComponent.TimeOrdered
        return ev(TimeOrdered(), line, p_edge)
    elseif comp === PropagatorComponent.AntiTimeOrdered
        return ev(AntiTimeOrdered(), line, p_edge)
    elseif comp === PropagatorComponent.Matsubara
        return ev(Matsubara, line, p_edge)
    elseif comp === PropagatorComponent.RightMixing
        return ev(RightMixing(), line, p_edge)
    elseif comp === PropagatorComponent.LeftMixing
        return ev(LeftMixing(), line, p_edge)
    elseif comp === PropagatorComponent.Wightman
        return ev(Wightman(eop.fold_pair[1], eop.fold_pair[2]), line, p_edge)
    else
        return ev(AllComponents(), line, p_edge)
    end
end

@inline function eval_compiled_edge(prop_eval, eop::CompiledEdgeOp, p_edge)
    return _invoke_edge_eval(prop_eval, eop, eop.line, p_edge)
end

@inline function eval_compiled_edge(
    evals::CompiledEdgeEvaluators, eop::CompiledEdgeOp, p_edge
)
    line = eop.line
    if line.role === LineRole.Kernel
        return _invoke_edge_eval(evals.kernel, eop, line, p_edge)
    elseif line.role === LineRole.Disorder
        return _invoke_edge_eval(evals.disorder, eop, line, p_edge)
    elseif line.role === LineRole.Resummed
        return _invoke_edge_eval(evals.resummed, eop, line, p_edge)
    elseif line.pairing === PropagatorPairing.Anomalous
        return _invoke_edge_eval(evals.anomalous, eop, line, p_edge)
    elseif line.pairing === PropagatorPairing.AnomalousBar
        return _invoke_edge_eval(evals.anomalous_bar, eop, line, p_edge)
    end
    return _invoke_edge_eval(evals.normal, eop, line, p_edge)
end

function _eval_linear_combo_split(
    coeffs::Vector{Rational{Int}}, ext_vals, loop_vals, n_ext::Int
)
    acc = _scale_momentum(coeffs[1], _basis_val_at(ext_vals, loop_vals, n_ext, 1))
    @inbounds for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = _add_momentum(
            acc, _scale_momentum(c, _basis_val_at(ext_vals, loop_vals, n_ext, i))
        )
    end
    return acc
end

@inline function _is_trivial_kinematic(k::MomentumPolynomial)::Bool
    return isempty(k) || (length(k) == 1 && isempty(first(first(k))))
end

@inline _nested_scalar_type(::Type{T}) where {T<:Number} = T
@inline _nested_scalar_type(::Type{Tuple{}}) = Float64
@inline function _nested_scalar_type(::Type{T}) where {T<:Tuple}
    return promote_type(map(_nested_scalar_type, fieldtypes(T))...)
end
@inline function _nested_scalar_type(::Type{NamedTuple{K,V}}) where {K,V<:Tuple}
    return _nested_scalar_type(V)
end
@inline _nested_scalar_type(::Type{A}) where {A<:AbstractArray} =
    _nested_scalar_type(eltype(A))
@inline _nested_scalar_type(::Type) = Float64

@inline _scale_jet_field(x::Number, c::Real) = c * x
@inline _scale_jet_field(x::Tuple, c::Real) = map(v -> c * v, x)
@inline _scale_jet_field(x::AbstractArray, c::Real) = c .* x
@inline _scale_jet_field(::Nothing, ::Real) = nothing

@inline function _pullback_edge_jet(j::WignerJet{0}, ::Real)
    return j
end
@inline function _pullback_edge_jet(j::WignerJet{1}, c_ext::Real)
    c_ext == 1 && return j
    return WignerJet(j.value, j.dX, _scale_jet_field(j.dp, c_ext); signature=j.signature)
end
@inline function _pullback_edge_jet(j::WignerJet{2}, c_ext::Real)
    c_ext == 1 && return j
    return WignerJet(
        j.value,
        j.dX,
        _scale_jet_field(j.dp, c_ext),
        j.d2XX,
        _scale_jet_field(j.d2Xp, c_ext),
        _scale_jet_field(j.d2pp, c_ext * c_ext);
        signature=j.signature,
    )
end
@inline _pullback_edge_jet(x, ::Real) = x

@inline function _eval_wigner_bundle(
    b_idxs::Vector{Int},
    edges::Vector{CompiledEdgeOp},
    prop_eval::GF,
    ext_vals,
    loop_vals,
    n_ext::Int,
    ::Type{RT},
    ::Val{SD}=Val(1),
) where {GF,RT<:Real,SD}
    e1 = @inbounds edges[b_idxs[1]]
    p1 = eval_edge_momentum(e1, ext_vals, loop_vals, n_ext, RT, Val(SD))
    bundle = _pullback_edge_jet(eval_compiled_edge(prop_eval, e1, p1), e1.ext_coeff)
    @inbounds for k in 2:length(b_idxs)
        ek = edges[b_idxs[k]]
        pk = eval_edge_momentum(ek, ext_vals, loop_vals, n_ext, RT, Val(SD))
        gk = _pullback_edge_jet(eval_compiled_edge(prop_eval, ek, pk), ek.ext_coeff)
        bundle = bundle * gk
    end
    return bundle
end

@inline function _fold_wigner_bundles(
    ::Val{1},
    b1::WignerJet,
    bundles::Vector{Vector{Int}},
    edges::Vector{CompiledEdgeOp},
    prop_eval::GF,
    ext_vals,
    loop_vals,
    n_ext::Int,
    ::Type{RT},
    prefactor,
    ::Val{SD}=Val(1),
) where {GF,RT<:Real,SD}
    j1 = _truncate_jet(b1, Val(1))
    length(bundles) == 1 && return prefactor * j1
    b2 = _truncate_jet(
        _eval_wigner_bundle(
            bundles[2], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
        ),
        Val(1),
    )
    v0 = j1 * b2
    v1 = (im // 2) * moyal_poisson_bracket(j1, b2)
    @inbounds for k in 3:length(bundles)
        bk = _truncate_jet(
            _eval_wigner_bundle(
                bundles[k], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
            ),
            Val(1),
        )
        v1 = v1 * bk.value + (im // 2) * moyal_poisson_bracket(v0, bk)
        v0 = v0 * bk
    end
    res = _rebuild_jet(
        Val(1), v0.value + v1, v0.dX, v0.dp, nothing, nothing, nothing, v0.signature
    )
    return prefactor * res
end

@inline function _fold_wigner_bundles(
    ::Val{2},
    b1::WignerJet{2},
    bundles::Vector{Vector{Int}},
    edges::Vector{CompiledEdgeOp},
    prop_eval::GF,
    ext_vals,
    loop_vals,
    n_ext::Int,
    ::Type{RT},
    prefactor,
    ::Val{SD}=Val(1),
) where {GF,RT<:Real,SD}
    length(bundles) == 1 && return prefactor * b1
    b2 = _eval_wigner_bundle(
        bundles[2], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
    )
    sig12 = _merge_signatures(b1.signature, b2.signature)
    v0 = b1 * b2
    v1 = _moyal_bracket_jet1(b1, b2, sig12)
    v2 = _moyal_second_order(b1, b2, sig12)
    @inbounds for k in 3:length(bundles)
        bk = _eval_wigner_bundle(
            bundles[k], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
        )
        sig = _merge_signatures(v0.signature, bk.signature)
        v2 =
            v2 * bk.value +
            (im // 2) * _signed_bracket(v1.dX, v1.dp, bk.dX, bk.dp, sig) +
            _moyal_second_order(v0, bk, sig)
        v1 = v1 * _truncate_jet(bk, Val(1)) + _moyal_bracket_jet1(v0, bk, sig)
        v0 = v0 * bk
    end
    res = _rebuild_jet(
        Val(2),
        v0.value + v1.value + v2,
        _jet_add(v0.dX, v1.dX),
        _jet_add(v0.dp, v1.dp),
        v0.d2XX,
        v0.d2Xp,
        v0.d2pp,
        v0.signature,
    )
    return prefactor * res
end

@inline function _fold_wigner_bundles(
    ::Val{O},
    b1,
    bundles::Vector{Vector{Int}},
    edges::Vector{CompiledEdgeOp},
    prop_eval::GF,
    ext_vals,
    loop_vals,
    n_ext::Int,
    ::Type{RT},
    prefactor,
    ::Val{SD}=Val(1),
) where {O,GF,RT<:Real,SD}
    acc = b1
    @inbounds for k in 2:length(bundles)
        bk = _eval_wigner_bundle(
            bundles[k], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
        )
        acc = acc * bk
    end
    return prefactor * acc
end

@inline function _combine_wigner_edges(
    edges::Vector{CompiledEdgeOp},
    bundles::Vector{Vector{Int}},
    prop_eval::GF,
    ::Val{O},
    ext_vals,
    loop_vals,
    n_ext::Int,
    prefactor,
    ::Type{RT},
    ::Val{SD}=Val(1),
) where {GF,O,RT<:Real,SD}
    if O == 0
        prod_val = prefactor
        @inbounds for eop in edges
            p_edge = eval_edge_momentum(eop, ext_vals, loop_vals, n_ext, RT, Val(SD))
            gval = eval_compiled_edge(prop_eval, eop, p_edge)
            prod_val = prod_val * gval
        end
        return prod_val
    end

    isempty(edges) && throw(
        ArgumentError(
            "WignerRep{$O} compiled term has no propagator edges; use WignerRep{0} for contact terms",
        ),
    )

    # Genuine WignerRep{1|2} gradient expansion along precomputed topological bundle chain:
    # 1. Parallel edges on the same site pair multiply pointwise (`*` on WignerJet{O})
    #    after momentum chain-rule pullback by `eop.ext_coeff`.
    # 2. Sequential site-pair / vertex-tadpole bundles fold along the causal chain from
    #    external leg 1 to external leg 2 via exact graded Moyal star (associative at O=1,2).
    b1 = _eval_wigner_bundle(
        bundles[1], edges, prop_eval, ext_vals, loop_vals, n_ext, RT, Val(SD)
    )
    return _fold_wigner_bundles(
        Val(O),
        b1,
        bundles,
        edges,
        prop_eval,
        ext_vals,
        loop_vals,
        n_ext,
        RT,
        prefactor,
        Val(SD),
    )
end

@noinline function _eval_term_kinematic_nontrivial(
    kinematic::MomentumPolynomial, ext_vals, loop_vals, n_ext::Int, ::Type{CT}
)::CT where {CT}
    total = zero(CT)
    for (monomial, coefficient) in kinematic
        tval = convert(CT, coefficient)
        for comp in monomial
            m = comp.momentum
            axis = comp.axis
            acc = zero(CT)
            @inbounds for i in 1:length(m)
                c = m[i]
                iszero(c) && continue
                ax_val = if i <= n_ext
                    convert(CT, _momentum_axis_value(ext_vals[i], axis))
                else
                    convert(CT, _momentum_axis_value(loop_vals[i - n_ext], axis))
                end
                acc = acc + convert(CT, c) * ax_val
            end
            tval = tval * acc
        end
        total = total + tval
    end
    return total
end

@inline function _eval_term_kinematic(
    term::CompiledTermOp, ext_vals, loop_vals, n_ext::Int, ::Type{CT}
)::CT where {CT}
    term.has_kin || return one(CT)
    return _eval_term_kinematic_nontrivial(term.kinematic, ext_vals, loop_vals, n_ext, CT)
end

@inline function _promote_plan_scalar_type(ext_vals, loop_vals, param_vals)
    T_base = promote_type(
        Float64,
        _nested_scalar_type(typeof(ext_vals)),
        _nested_scalar_type(typeof(loop_vals)),
        _nested_scalar_type(typeof(param_vals)),
    )
    return float(real(T_base))
end

@inline function _promote_plan_param_type(param_vals, ::Type{RT}) where {RT<:Real}
    T_p = _nested_scalar_type(typeof(param_vals))
    return T_p <: Complex ? Complex{RT} : RT
end

@inline function _extract_param_vals(
    ::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}, params::NamedTuple
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    return _extract_nt_by_keys(params, Val(PK))
end

function _extract_param_vals(plan::CompiledPlan, params)
    isempty(plan.param_vars) && return ()
    return [_lookup_param(params, s) for s in plan.param_vars]
end

@inline function _extract_param_vals_from_vec(
    ::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}, p::AbstractVector{T}
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty,T}
    n_p = length(PK)
    n_p == 0 && return ()
    offset = length(EK) * SD
    return ntuple(i -> @inbounds(p[offset + i]), Val(n_p))
end

@inline function eval_term_measure(
    term::CompiledTermOp, include_measure::Bool, n_ext::Int, ::Val{SD}, ::Type{RT}
) where {SD,RT<:Real}
    if use_f64_fastpath(RT)
        return include_measure ? term.measure_inv_f64 : 1.0
    end
    if include_measure
        term_loops = term.n_basis - n_ext
        if term_loops > 0
            return inv((2 * convert(RT, pi))^(term_loops * SD))
        end
    end
    return one(RT)
end

function _eval_single_term(
    term::CompiledTermOp,
    prop_eval::GF,
    include_measure::Bool,
    ::Val{SD},
    ::Val{O},
    ext_vals,
    loop_vals,
    param_vals,
    n_ext::Int,
    ::Type{RT},
    ::Type{CT},
) where {GF,SD,O,RT<:Real,CT}
    cval = _eval_coeff_terms(term.coeff_terms, param_vals, CT)
    kval = _eval_term_kinematic(term, ext_vals, loop_vals, n_ext, CT)
    term_measure = eval_term_measure(term, include_measure, n_ext, Val(SD), RT)
    pref = cval * kval * term_measure
    return _combine_wigner_edges(
        term.edges,
        term.wigner_bundles,
        prop_eval,
        Val(O),
        ext_vals,
        loop_vals,
        n_ext,
        pref,
        RT,
        Val(SD),
    )
end

function _eval_nonempty_terms(
    terms::Vector{CompiledTermOp},
    prop_eval::GF,
    include_measure::Bool,
    ::Val{SD},
    ::Val{O},
    ext_vals,
    loop_vals,
    param_vals,
    n_ext::Int,
    ::Type{RT},
    ::Type{CT},
) where {GF,SD,O,RT<:Real,CT}
    acc = _eval_single_term(
        @inbounds(terms[1]),
        prop_eval,
        include_measure,
        Val(SD),
        Val(O),
        ext_vals,
        loop_vals,
        param_vals,
        n_ext,
        RT,
        CT,
    )
    @inbounds for i in 2:length(terms)
        acc =
            acc + _eval_single_term(
                terms[i],
                prop_eval,
                include_measure,
                Val(SD),
                Val(O),
                ext_vals,
                loop_vals,
                param_vals,
                n_ext,
                RT,
                CT,
            )
    end
    return acc
end

function _eval_compiled_plan_core(
    plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,true}, loop_vals, ext_vals, param_vals
) where {GF,SD,SC,O,SMode,EK,LK,PK}
    RT = _promote_plan_scalar_type(ext_vals, loop_vals, param_vals)
    CT = Complex{RT}
    return SMode ? zero(CT) : (; R=zero(CT), A=zero(CT), K=zero(CT))
end

function _eval_compiled_plan_core(
    plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,false}, loop_vals, ext_vals, param_vals
) where {GF,SD,SC,O,SMode,EK,LK,PK}
    RT = _promote_plan_scalar_type(ext_vals, loop_vals, param_vals)
    CT = Complex{RT}
    PT = _promote_plan_param_type(param_vals, RT)
    ext_hom = _promote_mom_collection(RT, ext_vals)
    loop_hom = _promote_mom_collection(RT, loop_vals)
    param_hom = _promote_param_collection(PT, param_vals)
    n_ext = length(ext_hom)
    prop_eval = plan.propagator_eval
    include_measure = plan.include_measure

    if SMode
        return _eval_nonempty_terms(
            plan.terms,
            prop_eval,
            include_measure,
            Val(SD),
            Val(O),
            ext_hom,
            loop_hom,
            param_hom,
            n_ext,
            RT,
            CT,
        )
    else
        has_R = !isempty(plan.terms_R)
        has_A = !isempty(plan.terms_A)
        has_K = !isempty(plan.terms_K)
        if has_R
            val_R = _eval_nonempty_terms(
                plan.terms_R,
                prop_eval,
                include_measure,
                Val(SD),
                Val(O),
                ext_hom,
                loop_hom,
                param_hom,
                n_ext,
                RT,
                CT,
            )
            val_A = if has_A
                _eval_nonempty_terms(
                    plan.terms_A,
                    prop_eval,
                    include_measure,
                    Val(SD),
                    Val(O),
                    ext_hom,
                    loop_hom,
                    param_hom,
                    n_ext,
                    RT,
                    CT,
                )
            else
                zero(val_R)
            end
            val_K = if has_K
                _eval_nonempty_terms(
                    plan.terms_K,
                    prop_eval,
                    include_measure,
                    Val(SD),
                    Val(O),
                    ext_hom,
                    loop_hom,
                    param_hom,
                    n_ext,
                    RT,
                    CT,
                )
            else
                zero(val_R)
            end
            return (; R=val_R, A=val_A, K=val_K)
        elseif has_A
            val_A = _eval_nonempty_terms(
                plan.terms_A,
                prop_eval,
                include_measure,
                Val(SD),
                Val(O),
                ext_hom,
                loop_hom,
                param_hom,
                n_ext,
                RT,
                CT,
            )
            val_R = zero(val_A)
            val_K = if has_K
                _eval_nonempty_terms(
                    plan.terms_K,
                    prop_eval,
                    include_measure,
                    Val(SD),
                    Val(O),
                    ext_hom,
                    loop_hom,
                    param_hom,
                    n_ext,
                    RT,
                    CT,
                )
            else
                zero(val_A)
            end
            return (; R=val_R, A=val_A, K=val_K)
        else
            val_K = _eval_nonempty_terms(
                plan.terms_K,
                prop_eval,
                include_measure,
                Val(SD),
                Val(O),
                ext_hom,
                loop_hom,
                param_hom,
                n_ext,
                RT,
                CT,
            )
            val_R = zero(val_K)
            val_A = zero(val_K)
            return (; R=val_R, A=val_A, K=val_K)
        end
    end
end

function _eval_compiled_plan(plan::CompiledPlan, loop_vals, ext_vals, params)
    param_vals = _extract_param_vals(plan, params)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

@inline function _unpack_loop_vector(u::AbstractVector{T}, ::Val{NL}, ::Val{1}) where {T,NL}
    length(u) == NL || throw(
        DimensionMismatch(
            "expected loop vector u of length $NL ($NL loops × dim 1), got $(length(u))"
        ),
    )
    return u
end

@inline function _unpack_loop_vector(
    u::AbstractVector{T}, ::Val{NL}, ::Val{SD}
) where {T,NL,SD}
    expected = NL * SD
    length(u) == expected || throw(
        DimensionMismatch(
            "expected loop vector u of length $expected ($NL loops × dim $SD), got $(length(u))",
        ),
    )
    return ntuple(i -> ntuple(d -> @inbounds(u[(i - 1) * SD + d]), Val(SD)), Val(NL))
end

@inline function _unpack_ext_vector(p::AbstractVector{T}, ::Val{NE}, ::Val{1}) where {T,NE}
    return ntuple(i -> @inbounds(p[i]), Val(NE))
end

@inline function _unpack_ext_vector(
    p::AbstractVector{T}, ::Val{NE}, ::Val{SD}
) where {T,NE,SD}
    return ntuple(i -> ntuple(d -> @inbounds(p[(i - 1) * SD + d]), Val(SD)), Val(NE))
end

# Integrals.jl-ready positional call: `plan(u::AbstractVector, p)`
function (plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty})(
    u::AbstractVector, p::AbstractVector
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    loop_vals = _unpack_loop_vector(u, Val(length(LK)), Val(SD))
    ext_vals = _unpack_ext_vector(p, Val(length(EK)), Val(SD))
    param_vals = _extract_param_vals_from_vec(plan, p)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

function (plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty})(
    u::AbstractVector, p::NamedTuple=NamedTuple()
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    loop_vals = _unpack_loop_vector(u, Val(length(LK)), Val(SD))
    ext_vals = _extract_nt_by_keys(p, Val(EK))
    param_vals = _extract_nt_by_keys(p, Val(PK))
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

function (plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty})(
    u::AbstractVector, p
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    loop_vals = _unpack_loop_vector(u, Val(length(LK)), Val(SD))
    ext_vals = [_lookup_param(p, s) for s in plan.ext_vars]
    param_vals = _extract_param_vals(plan, p)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

# Interactive keyword call: `plan(; k=..., q=..., g=...)`
function (plan::CompiledPlan{GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty})(;
    kwargs...
) where {GF,SD,SC,O,SMode,EK,LK,PK,IsEmpty}
    kw = NamedTuple(kwargs)
    ext_vals = _extract_nt_by_keys(kw, Val(EK))
    loop_vals = _extract_nt_by_keys(kw, Val(LK))
    param_vals = _extract_nt_by_keys(kw, Val(PK))
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

#########################
#  Tier 2: `CompiledCollision` (SciML ODE-Ready, Multi-Species, Zero Dynamic Dispatch)
#########################

struct _CompiledDispAtom
    fam_idx::Int
    momentum::LinearMomentum
    coeff::Int
    basis_slot::Int
    extra_idx::Int
end

struct _CompiledSupport
    shells::Vector{Vector{_CompiledDispAtom}}
    pvs::Vector{Vector{_CompiledDispAtom}}
end

struct _CompiledOccMono
    fam_idxs::Vector{Int}
    momenta::Vector{LinearMomentum}
    basis_slots::Vector{Int}
    extra_idxs::Vector{Int}
    coeff::ComplexRationals
    coeff_re_f64::Float64
end

struct _CompiledCollisionTerm
    parameter::ParameterMonomial
    param_powers::Vector{Tuple{Int,Int}}
    n_basis::Int
    ext_idx::Int
    monomials::Vector{_CompiledOccMono}
    support::_CompiledSupport
    extra_momenta::Vector{LinearMomentum}
    extra_coeffs_f64::Vector{Vector{Float64}}
    kinematic::MomentumPolynomial{ComplexRationals}
    has_kin::Bool
    has_support::Bool
    extra1_only_fam::Int
end

function pure_basis_slot(mom::LinearMomentum)::Int
    slot = 0
    @inbounds for i in 1:length(mom)
        c = mom[i]
        if iszero(c)
            continue
        elseif c == 1 && slot == 0
            slot = i
        else
            return 0
        end
    end
    return slot
end

struct _GridLookup{D,T<:Real}
    is_structured::Bool
    axes::NTuple{D,Vector{T}}
    is_uniform::NTuple{D,Bool}
    origins::NTuple{D,T}
    inv_steps::NTuple{D,T}
    linear_map::Array{Int,D}
end

function _build_grid_lookup(grid::MomentumGrid{1,T}) where {T<:Real}
    pts = grid.points
    n = length(pts)
    is_unif = false
    origin = pts[1][1]
    inv_step = zero(T)
    if n >= 2
        step = pts[2][1] - origin
        if step > zero(T)
            tol = max(convert(T, 1e-10), convert(T, 1e-10) * abs(pts[end][1] - origin))
            is_unif = true
            @inbounds for i in 2:n
                if abs((pts[i][1] - origin) - (i - 1) * step) > tol
                    is_unif = false
                    break
                end
            end
            if is_unif
                inv_step = inv(step)
            end
        end
    end
    return _GridLookup{1,T}(
        false, (T[],), (is_unif,), (origin,), (inv_step,), Vector{Int}(undef, 0)
    )
end

function _build_grid_lookup(grid::MomentumGrid{D,T}) where {D,T<:Real}
    pts = grid.points
    n = length(pts)
    axes = ntuple(Val(D)) do k
        vals = T[pt[k] for pt in pts]
        stable_sort!(vals)
        uniq = T[vals[1]]
        tol = max(convert(T, 1e-12), convert(T, 1e-12) * abs(vals[end] - vals[1]))
        for i in 2:length(vals)
            if vals[i] - uniq[end] > tol
                push!(uniq, vals[i])
            end
        end
        return uniq
    end
    dims = ntuple(k -> length(axes[k]), Val(D))
    if prod(dims) != n
        return _GridLookup{D,T}(
            false,
            axes,
            ntuple(_ -> false, Val(D)),
            ntuple(_ -> zero(T), Val(D)),
            ntuple(_ -> zero(T), Val(D)),
            Array{Int,D}(undef, ntuple(_ -> 0, Val(D))),
        )
    end
    linear_map = zeros(Int, dims)
    valid = true
    for (idx, pt) in enumerate(pts)
        cidx = ntuple(Val(D)) do k
            ax = axes[k]
            nk = length(ax)
            x = pt[k]
            lo = 1
            hi = nk
            while hi - lo > 1
                mid = (lo + hi) >>> 1
                if ax[mid] <= x
                    lo = mid
                else
                    hi = mid
                end
            end
            return abs(x - ax[lo]) <= abs(x - ax[hi]) ? lo : hi
        end
        if linear_map[cidx...] != 0
            valid = false
            break
        end
        linear_map[cidx...] = idx
    end
    if !valid || any(iszero, linear_map)
        return _GridLookup{D,T}(
            false,
            axes,
            ntuple(_ -> false, Val(D)),
            ntuple(_ -> zero(T), Val(D)),
            ntuple(_ -> zero(T), Val(D)),
            Array{Int,D}(undef, ntuple(_ -> 0, Val(D))),
        )
    end
    is_unif = ntuple(Val(D)) do k
        ax = axes[k]
        nk = length(ax)
        nk <= 2 && return true
        step = ax[2] - ax[1]
        step > zero(T) || return false
        tol = max(convert(T, 1e-10), convert(T, 1e-10) * abs(ax[end] - ax[1]))
        for i in 2:nk
            if abs((ax[i] - ax[1]) - (i - 1) * step) > tol
                return false
            end
        end
        return true
    end
    origins = ntuple(k -> axes[k][1], Val(D))
    inv_steps = ntuple(Val(D)) do k
        ax = axes[k]
        return (is_unif[k] && length(ax) >= 2) ? inv(ax[2] - ax[1]) : zero(T)
    end
    return _GridLookup{D,T}(true, axes, is_unif, origins, inv_steps, linear_map)
end

struct _SingleSpeciesDispersion{F}
    f::F
end
@inline (d::_SingleSpeciesDispersion)(_fam_idx::Int, p) = d.f(p)

struct _MultiSpeciesDispersion{FT<:Tuple}
    funcs::FT
end
@inline function (d::_MultiSpeciesDispersion)(fam_idx::Int, p)
    # Concrete small-tuple dispatch without runtime boxing
    fs = d.funcs
    n = length(fs)
    fam_idx == 1 && return fs[1](p)
    n >= 2 && fam_idx == 2 && return fs[2](p)
    n >= 3 && fam_idx == 3 && return fs[3](p)
    n >= 4 && fam_idx == 4 && return fs[4](p)
    return fs[fam_idx](p)
end

"""
    CompiledCollision

Concrete, AD-safe, SciML-compatible compiled Boltzmann collision operator on a discrete
[`MomentumGrid`](@ref).

Supports both single-species (`u::AbstractVector`) and multi-species
(`u::NamedTuple` / `u::Dict` keyed by species name or `FieldFamily`) kinetics:
- In-place SciML ODE RHS: `rhs!(du, u, p, t)`
- Out-of-place functional evaluation: `du = rhs(u, p)` (100% `ForwardDiff`-compatible!).
"""
struct CompiledCollision{D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM}
    grid::MomentumGrid{D,T}
    grid_lookup::_GridLookup{D,T}
    grid_bounds::NTuple{D,Tuple{T,T}}
    dispersion::FDisp
    terms::Vector{_CompiledCollisionTerm}
    families::Vector{FieldFamily{Mixed}}
    family_names::Vector{Symbol}
    param_vars::Vector{Symbol}
    default_params::P
    delta_width::W
    measure_factor::T
end

function _compute_grid_bounds(grid::MomentumGrid{D,T}) where {D,T}
    if grid.periodic
        return ntuple(_ -> (-convert(T, Inf), convert(T, Inf)), Val(D))
    end
    pts = grid.points
    return ntuple(Val(D)) do k
        lo = pts[1][k]
        hi = pts[1][k]
        @inbounds for i in 2:length(pts)
            v = pts[i][k]
            v < lo && (lo = v)
            v > hi && (hi = v)
        end
        return (lo, hi)
    end
end

@inline _to_mixed_family(f::FieldFamily{Mixed})::FieldFamily{Mixed} = f
@inline function _to_mixed_family(
    f::FieldFamily{S}
)::FieldFamily{Mixed} where {S<:Statistics}
    return FieldFamily{Mixed}(
        f.name, f.indices, f.stats, f.self_conjugate, f.charge, f.kind, f.traits
    )
end

"""
    compile_kernel(K::CollisionKernel; grid::MomentumGrid, dispersion, params=NamedTuple(), width=0.05) -> CompiledCollision

Compile a symbolic `CollisionKernel` onto a discrete `MomentumGrid` into a SciML
ODE-compatible callable `(du, u, p, t)` and `(u, p)`.

For multi-species kernels (e.g. Hubbard spin-up/down or Bose-Fermi mixtures), pass
`dispersion` as a `NamedTuple`/`Dict` (e.g. `(cu = p -> p^2/2, cd = p -> p^2/4)`) or a
shared function `p -> ε`, and evaluate with per-species occupations `u = (cu=u_up, cd=u_dn)`.
"""
# Closure- and param-independent IR builder for CompiledCollision so `compile(K; ...)`
# does not recompile the kernel-lowering pipeline for every new dispersion closure type.
@noinline function _build_collision_ir(
    K::CollisionKernel{C,S}, grid::MomentumGrid{D,T}
) where {C<:Number,S<:Statistics,D,T<:Real}
    families = FieldFamily{Mixed}[]
    fam_index = Dict{FieldFamily{Mixed},Int}()
    function _reg_fam!(f::FieldFamily)::Int
        fm = _to_mixed_family(f)
        if haskey(fam_index, fm)
            return fam_index[fm]
        end
        push!(families, fm)
        idx = length(families)
        fam_index[fm] = idx
        return idx
    end
    _reg_fam!(target_family(K))

    param_syms = Symbol[]
    param_index = Dict{Symbol,Int}()
    for (sec, poly) in K.terms
        for pw in parameters(sec).powers
            if !haskey(param_index, pw.name)
                push!(param_syms, pw.name)
                param_index[pw.name] = length(param_syms)
            end
        end
        supp = frequency_support(sec)
        for sh in supp.shells
            for (atom, _) in sh.energy
                _reg_fam!(atom.family)
            end
        end
        for pv in supp.principal_values
            for (atom, _) in pv.energy
                _reg_fam!(atom.family)
            end
        end
        for (mono, _) in poly
            for atom in mono
                _reg_fam!(atom.family)
            end
        end
    end
    stable_sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
    end

    compiled = _CompiledCollisionTerm[]
    for (sec, poly) in K.terms
        basis = momentum_basis(sec)
        ext_idx = _external_basis_index(basis, external_wigner_momentum(sec))
        extra_momenta = LinearMomentum[]
        extra_coeffs_f64 = Vector{Float64}[]
        extra_index = Dict{LinearMomentum,Int}()
        function register_momentum_slot(mom::LinearMomentum)::Tuple{Int,Int}
            bs = pure_basis_slot(mom)
            bs > 0 && return (bs, 0)
            ei = get(extra_index, mom, 0)
            if ei == 0
                push!(extra_momenta, mom)
                push!(extra_coeffs_f64, Float64[float(mom[j]) for j in 1:length(mom)])
                ei = length(extra_momenta)
                extra_index[mom] = ei
            end
            return (0, ei)
        end

        supp = frequency_support(sec)
        c_shells = Vector{Vector{_CompiledDispAtom}}(undef, length(supp.shells))
        for (si, sh) in enumerate(supp.shells)
            c_shells[si] = _CompiledDispAtom[
                let (bs, ei) = register_momentum_slot(atom.momentum)
                    _CompiledDispAtom(
                        _reg_fam!(atom.family), atom.momentum, Int(c), bs, ei
                    )
                end for (atom, c) in sh.energy
            ]
        end
        c_pvs = Vector{Vector{_CompiledDispAtom}}(undef, length(supp.principal_values))
        for (pi_idx, pv) in enumerate(supp.principal_values)
            c_pvs[pi_idx] = _CompiledDispAtom[
                let (bs, ei) = register_momentum_slot(atom.momentum)
                    _CompiledDispAtom(
                        _reg_fam!(atom.family), atom.momentum, Int(c), bs, ei
                    )
                end for (atom, c) in pv.energy
            ]
        end
        monos = _CompiledOccMono[]
        sizehint!(monos, length(poly))
        extra1_only_fam = -1
        for (mono, v) in poly
            fidxs = Int[_reg_fam!(atom.family) for atom in mono]
            moms = LinearMomentum[atom.momentum for atom in mono]
            bslots = Vector{Int}(undef, length(moms))
            eidxs = Vector{Int}(undef, length(moms))
            for j in eachindex(moms)
                bs, ei = register_momentum_slot(moms[j])
                bslots[j] = bs
                eidxs[j] = ei
                if ei == 1
                    f = fidxs[j]
                    if extra1_only_fam == -1
                        extra1_only_fam = f
                    elseif extra1_only_fam != f
                        extra1_only_fam = 0
                    end
                end
            end
            cr = convert(ComplexRationals, v)
            iszero(imag(cr)) || throw(
                ArgumentError(
                    "compile(::CollisionKernel) encountered a non-real collision rate coefficient ($cr); check for uncanceled imaginary PV/interference sectors or non-Hermitian couplings",
                ),
            )
            push!(monos, _CompiledOccMono(fidxs, moms, bslots, eidxs, cr, float(real(cr))))
        end
        extra1_only_fam == -1 && (extra1_only_fam = 0)
        kin = kinematic_factor(sec)
        has_kin = !_is_trivial_kinematic(kin)
        has_support = !(isempty(c_shells) && isempty(c_pvs))
        pm = parameters(sec)
        pp = Tuple{Int,Int}[(param_index[pw.name], Int(pw.exponent)) for pw in pm.powers]
        push!(
            compiled,
            _CompiledCollisionTerm(
                pm,
                pp,
                length(basis),
                ext_idx,
                monos,
                _CompiledSupport(c_shells, c_pvs),
                extra_momenta,
                extra_coeffs_f64,
                kin,
                has_kin,
                has_support,
                extra1_only_fam,
            ),
        )
    end

    fnames = Symbol[f.name for f in families]
    bounds = _compute_grid_bounds(grid)
    lookup = _build_grid_lookup(grid)
    return (compiled, families, fnames, param_syms, bounds, lookup)
end

function compile_kernel(
    K::CollisionKernel{C,S},
    grid::MomentumGrid{D,T};
    dispersion,
    params::P=NamedTuple(),
    width::Real=0.05,
    measure_factor::Union{Nothing,Real}=nothing,
) where {C<:Number,S<:Statistics,D,T<:Real,P}
    return compile_kernel(K; grid, dispersion, params, width, measure_factor)
end

function compile_kernel(
    K::CollisionKernel{C,S};
    grid::MomentumGrid{D,T},
    dispersion,
    params::P=NamedTuple(),
    width::Real=0.05,
    measure_factor::Union{Nothing,Real}=nothing,
) where {C<:Number,S<:Statistics,D,T<:Real,P}
    mf = if measure_factor === nothing
        grid.measure_factor
    else
        convert(T, measure_factor)
    end
    WT = float(promote_type(T, typeof(width)))
    w_val = convert(WT, width)

    compiled, families, fnames, param_syms, bounds, lookup = _build_collision_ir(K, grid)
    disp_wrapped = _wrap_collision_dispersion(dispersion, families)
    fn_tup = Tuple(fnames)
    pk_tup = Tuple(param_syms)
    loop_mask = UInt8(0)
    for t in compiled
        nl = t.n_basis - 1
        bit = nl <= 3 ? (UInt8(1) << nl) : UInt8(0x10)
        loop_mask |= bit
    end
    return CompiledCollision{D,T,WT,S,typeof(disp_wrapped),P,fn_tup,pk_tup,loop_mask}(
        grid,
        lookup,
        bounds,
        disp_wrapped,
        compiled,
        families,
        fnames,
        param_syms,
        params,
        w_val,
        mf,
    )
end

function _wrap_collision_dispersion(dispersion, families::Vector{FieldFamily{Mixed}})
    if dispersion isa NamedTuple || dispersion isa AbstractDict
        ftup = ntuple(length(families)) do i
            f = families[i]
            if dispersion isa NamedTuple
                haskey(dispersion, f.name) ||
                    throw(KeyError("dispersion NamedTuple is missing species :$(f.name)"))
                getproperty(dispersion, f.name)
            else
                if haskey(dispersion, f)
                    dispersion[f]
                elseif haskey(dispersion, f.name)
                    dispersion[f.name]
                else
                    throw(KeyError("dispersion Dict is missing species $(f.name)"))
                end
            end
        end
        return _MultiSpeciesDispersion(ftup)
    end
    return _SingleSpeciesDispersion(dispersion)
end

@inline function _eval_collision_param(
    pp::Vector{Tuple{Int,Int}}, pvals, ::Type{ET}
)::ET where {ET}
    acc = one(ET)
    @inbounds for (pidx, pow) in pp
        acc = acc * (convert(ET, pvals[pidx])^pow)
    end
    return acc
end

@inline function _extract_collision_params(
    ::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM}, params::NamedTuple, ::Type{ET}
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM,ET}
    raw = _extract_nt_by_keys(params, Val(PK))
    return map(v -> convert(ET, v), raw)
end

function _extract_collision_params(c::CompiledCollision, params, ::Type{ET}) where {ET}
    isempty(c.param_vars) && return ()
    return ET[convert(ET, _lookup_param(params, s)) for s in c.param_vars]
end

@inline function _nearest_axis_index(
    ax::Vector{T}, is_unif::Bool, origin::T, inv_step::T, x::T
)::Int where {T<:Real}
    n = length(ax)
    n <= 1 && return 1
    @inbounds begin
        x <= ax[1] && return 1
        x >= ax[n] && return n
        if is_unif
            lo = clamp(floor(Int, (x - origin) * inv_step) + 1, 1, n - 1)
            hi = lo + 1
            return (x - ax[lo]) <= (ax[hi] - x) ? lo : hi
        end
        lo = 1
        hi = n
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if ax[mid] <= x
                lo = mid
            else
                hi = mid
            end
        end
        return (x - ax[lo]) <= (ax[hi] - x) ? lo : hi
    end
end

@inline function _wrap_periodic_coord(x::T, ax::Vector{T}, step::T)::T where {T<:Real}
    lo = @inbounds ax[1]
    hi = @inbounds ax[end]
    L = (hi - lo) + step
    L > zero(T) || return lo
    return mod(x - lo, L) + lo
end

# Interpolated, zero-outside-domain momentum lookup (or exact Brillouin-zone wrap when grid.periodic == true).
@inline function _eval_grid_occupation(
    grid::MomentumGrid{1,T}, lookup::_GridLookup{1,T}, u::AbstractVector, p
) where {T}
    pts = grid.points
    n = length(pts)
    x_raw = p isa Tuple ? p[1] : p
    x = convert(T, real(x_raw))
    n == 1 && return if (grid.periodic || isapprox(x, pts[1][1]; atol=1e-12))
        (@inbounds u[1])
    else
        zero(eltype(u))
    end
    @inbounds x1 = pts[1][1]
    @inbounds xn = pts[n][1]
    if grid.periodic
        step = lookup.is_uniform[1] ? inv(lookup.inv_steps[1]) : (pts[2][1] - pts[1][1])
        L = (xn - x1) + step
        if L > zero(T)
            x = mod(x - x1, L) + x1
            if x >= xn
                t = (x - xn) / step
                return @inbounds (one(t) - t) * u[n] + t * u[1]
            end
        end
    elseif x < x1 || x > xn
        return zero(eltype(u))
    end
    @inbounds if T <: AbstractFloat && lookup.is_uniform[1]
        lo = clamp(floor(Int, (x - lookup.origins[1]) * lookup.inv_steps[1]) + 1, 1, n - 1)
        if x < pts[lo][1] && lo > 1
            lo -= 1
        elseif x > pts[lo + 1][1] && lo < n - 1
            lo += 1
        end
        hi = lo + 1
        xlo = pts[lo][1]
        xhi = pts[hi][1]
        if xhi == xlo
            return u[lo]
        end
        t = (x - xlo) / (xhi - xlo)
        return (one(t) - t) * u[lo] + t * u[hi]
    end
    lo = 1
    hi = n
    @inbounds while hi - lo > 1
        mid = (lo + hi) >>> 1
        if pts[mid][1] <= x
            lo = mid
        else
            hi = mid
        end
    end
    @inbounds xlo = pts[lo][1]
    @inbounds xhi = pts[hi][1]
    if xhi == xlo
        return @inbounds u[lo]
    end
    t = (x - xlo) / (xhi - xlo)
    return @inbounds (one(t) - t) * u[lo] + t * u[hi]
end

@inline function _eval_grid_occupation(
    grid::MomentumGrid{D,T}, lookup::_GridLookup{D,T}, u::AbstractVector, p
) where {D,T}
    if lookup.is_structured
        idxs = ntuple(Val(D)) do k
            xk = convert(T, real(p[k]))
            if grid.periodic && length(lookup.axes[k]) >= 2
                if lookup.is_uniform[k]
                    nk_ax = length(lookup.axes[k])
                    return mod(
                        round(Int, (xk - lookup.origins[k]) * lookup.inv_steps[k]), nk_ax
                    ) + 1
                end
                step_k = lookup.axes[k][2] - lookup.axes[k][1]
                xk = _wrap_periodic_coord(xk, lookup.axes[k], step_k)
            end
            return _nearest_axis_index(
                lookup.axes[k],
                lookup.is_uniform[k],
                lookup.origins[k],
                lookup.inv_steps[k],
                xk,
            )
        end
        return @inbounds u[lookup.linear_map[idxs...]]
    end
    pts = grid.points
    best_i = 1
    best_d = typemax(T)
    @inbounds for i in eachindex(pts)
        d = zero(T)
        pt = pts[i]
        for k in 1:D
            diff = convert(T, real(p[k])) - pt[k]
            d += diff * diff
        end
        if d < best_d
            best_d = d
            best_i = i
        end
    end
    return @inbounds u[best_i]
end

@inline function _eval_species_occ(
    grid::MomentumGrid, lookup::_GridLookup, u_vecs::Tuple, fam_idx::Int, p, ::Type{ET}
)::ET where {ET}
    n = length(u_vecs)
    fam_idx == 1 && return convert(ET, _eval_grid_occupation(grid, lookup, u_vecs[1], p))
    n >= 2 &&
        fam_idx == 2 &&
        return convert(ET, _eval_grid_occupation(grid, lookup, u_vecs[2], p))
    n >= 3 &&
        fam_idx == 3 &&
        return convert(ET, _eval_grid_occupation(grid, lookup, u_vecs[3], p))
    n >= 4 &&
        fam_idx == 4 &&
        return convert(ET, _eval_grid_occupation(grid, lookup, u_vecs[4], p))
    return convert(ET, _eval_grid_occupation(grid, lookup, u_vecs[fam_idx], p))
end

@inline function eval_species_occ_idx(
    u_vecs::Tuple, fam_idx::Int, idx::Int, ::Type{ET}
)::ET where {ET}
    n = length(u_vecs)
    @inbounds begin
        fam_idx == 1 && return convert(ET, u_vecs[1][idx])
        n >= 2 && fam_idx == 2 && return convert(ET, u_vecs[2][idx])
        n >= 3 && fam_idx == 3 && return convert(ET, u_vecs[3][idx])
        n >= 4 && fam_idx == 4 && return convert(ET, u_vecs[4][idx])
        return convert(ET, u_vecs[fam_idx][idx])
    end
end

@inline function eval_disp_point(
    disp::_SingleSpeciesDispersion, p, ::Type{ST}
) where {ST<:Real}
    return convert_energy(ST, disp.f(p))
end
@inline function eval_disp_point(
    disp::_MultiSpeciesDispersion, p, ::Type{ST}
) where {ST<:Real}
    return map(f -> convert_energy(ST, f(p)), disp.funcs)
end

# The type of a total energy, and its value without lines.
@inline zero_energy(::Any, ::Type{ST}) where {ST<:Real} = zero(ST)
@inline function zero_energy(
    ::_MultiSpeciesDispersion{<:Tuple{ModelDispersion,Vararg{ModelDispersion}}}, ::Type{ST}
) where {ST<:Real}
    return zero(LineEnergy{ST})
end
@inline function zero_energy(
    ::_SingleSpeciesDispersion{<:ModelDispersion}, ::Type{ST}
) where {ST<:Real}
    return zero(LineEnergy{ST})
end
@inline zero_disp_point(d::_SingleSpeciesDispersion, ::Type{ST}) where {ST<:Real} =
    zero_energy(d, ST)
@inline function zero_disp_point(
    d::_MultiSpeciesDispersion{FT}, ::Type{ST}
) where {FT<:Tuple,ST<:Real}
    return ntuple(_ -> zero_energy(d, ST), Val(fieldcount(FT)))
end

@inline function lookup_basis_disp(
    basis_disps::Tuple{ST,Vararg{ST}}, _fam_idx::Int, slot::Int
)::ST where {ST<:Union{Real,LineEnergy}}
    return @inbounds basis_disps[slot]
end
@inline function lookup_basis_disp(
    basis_disps::Tuple{Tuple,Vararg{Tuple}}, fam_idx::Int, slot::Int
)
    return @inbounds basis_disps[slot][fam_idx]
end

@inline function eval_extra_momentum(
    mom::LinearMomentum, coeffs_f64::Vector{Float64}, basis_moms, ::Type{T}
) where {T<:Real}
    if use_f64_fastpath(T)
        acc = scale_momentum_f64(@inbounds(coeffs_f64[1]), @inbounds(basis_moms[1]))
        @inbounds for i in 2:length(coeffs_f64)
            c = coeffs_f64[i]
            iszero(c) && continue
            acc = _add_momentum(acc, scale_momentum_f64(c, basis_moms[i]))
        end
        return acc
    end
    return evaluate_linear_momentum(mom, basis_moms)
end

@inline function eval_mono_coeff(::Type{ET}, mono::_CompiledOccMono)::ET where {ET}
    if ET <: Real && use_f64_fastpath(ET)
        return ET === Float64 ? mono.coeff_re_f64 : convert(ET, mono.coeff_re_f64)
    end
    return _coeff_for_du(ET, mono.coeff)
end

@inline function _eval_compiled_support(
    support::_CompiledSupport, dispersion, basis_moms, η, ::Type{ST}
)::ST where {ST<:Real}
    η_s = convert(ST, η)
    acc = one(ST)
    @inbounds for sh in support.shells
        ΔE = zero_energy(dispersion, ST)
        for atom in sh
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + atom.coeff * convert_energy(ST, dispersion(atom.fam_idx, p))
        end
        acc = acc * shell_factor(ΔE, η_s)
    end
    @inbounds for pv in support.pvs
        ΔE = zero_energy(dispersion, ST)
        for atom in pv
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + atom.coeff * convert_energy(ST, dispersion(atom.fam_idx, p))
        end
        acc = acc * principal_value_factor(ΔE, η_s)
    end
    return acc
end

@inline function eval_support_extra1(
    support::_CompiledSupport, dispersion, basis_disps, p_ex1, η, ::Type{ST}
)::ST where {ST<:Real}
    η_s = convert(ST, η)
    acc = one(ST)
    @inbounds for sh in support.shells
        ΔE = zero_energy(dispersion, ST)
        for atom in sh
            bslot = atom.basis_slot
            e = if bslot > 0
                lookup_basis_disp(basis_disps, atom.fam_idx, bslot)
            else
                convert_energy(ST, dispersion(atom.fam_idx, p_ex1))
            end
            ΔE = ΔE + atom.coeff * e
        end
        acc = acc * shell_factor(ΔE, η_s)
    end
    @inbounds for pv in support.pvs
        ΔE = zero_energy(dispersion, ST)
        for atom in pv
            bslot = atom.basis_slot
            e = if bslot > 0
                lookup_basis_disp(basis_disps, atom.fam_idx, bslot)
            else
                convert_energy(ST, dispersion(atom.fam_idx, p_ex1))
            end
            ΔE = ΔE + atom.coeff * e
        end
        acc = acc * principal_value_factor(ΔE, η_s)
    end
    return acc
end

@inline function eval_support_general(
    support::_CompiledSupport,
    extra_momenta::Vector{LinearMomentum},
    extra_coeffs_f64::Vector{Vector{Float64}},
    dispersion,
    basis_moms,
    basis_disps,
    η,
    ::Type{T},
    ::Type{ST},
)::ST where {T<:Real,ST<:Real}
    η_s = convert(ST, η)
    acc = one(ST)
    @inbounds for sh in support.shells
        ΔE = zero_energy(dispersion, ST)
        for atom in sh
            bslot = atom.basis_slot
            e = if bslot > 0
                lookup_basis_disp(basis_disps, atom.fam_idx, bslot)
            else
                ei = atom.extra_idx
                p = eval_extra_momentum(
                    extra_momenta[ei], extra_coeffs_f64[ei], basis_moms, T
                )
                convert_energy(ST, dispersion(atom.fam_idx, p))
            end
            ΔE = ΔE + atom.coeff * e
        end
        acc = acc * shell_factor(ΔE, η_s)
    end
    @inbounds for pv in support.pvs
        ΔE = zero_energy(dispersion, ST)
        for atom in pv
            bslot = atom.basis_slot
            e = if bslot > 0
                lookup_basis_disp(basis_disps, atom.fam_idx, bslot)
            else
                ei = atom.extra_idx
                p = eval_extra_momentum(
                    extra_momenta[ei], extra_coeffs_f64[ei], basis_moms, T
                )
                convert_energy(ST, dispersion(atom.fam_idx, p))
            end
            ΔE = ΔE + atom.coeff * e
        end
        acc = acc * principal_value_factor(ΔE, η_s)
    end
    return acc
end

@inline function _coeff_for_du(::Type{ET}, cr::ComplexRationals) where {ET<:Real}
    return convert(ET, real(cr))
end
@inline function _coeff_for_du(::Type{ET}, cr::ComplexRationals) where {ET<:Complex}
    return convert(ET, cr)
end

@inline function _in_grid_bounds(bounds::NTuple{1,Tuple{T,T}}, p)::Bool where {T}
    x = p isa Tuple ? p[1] : p
    lo, hi = bounds[1]
    tol = max(convert(T, 1e-12), convert(T, 1e-12) * abs(hi - lo))
    return (lo - tol) <= x <= (hi + tol)
end

@inline function _in_grid_bounds(bounds::Tuple, p)::Bool
    @inbounds for k in eachindex(bounds)
        lo, hi = bounds[k]
        tol = max(oftype(lo, 1e-12), oftype(lo, 1e-12) * abs(hi - lo))
        pk = p[k]
        if pk < lo - tol || pk > hi + tol
            return false
        end
    end
    return true
end

function _all_compiled_momenta_in_grid(
    bounds::Tuple{Tuple{T,T},Vararg{Tuple{T,T}}}, term::_CompiledCollisionTerm, basis_moms
)::Bool where {T<:Real}
    ex_moms = term.extra_momenta
    ex_f64 = term.extra_coeffs_f64
    @inbounds for i in eachindex(ex_moms)
        p_a = eval_extra_momentum(ex_moms[i], ex_f64[i], basis_moms, T)
        _in_grid_bounds(bounds, p_a) || return false
    end
    return true
end

@inline function _grid_pt(pts::Vector{NTuple{1,T}}, i::Int) where {T}
    return @inbounds pts[i][1]
end
@inline function _grid_pt(pts::Vector, i::Int)
    return @inbounds pts[i]
end

# A grid point has spatial components only; kinematic factors read (t, x, y, z).
spatial_four_momentum(p::T) where {T<:Real} = (zero(T), p, zero(T), zero(T))
function spatial_four_momentum(p::Tuple{T,Vararg{T}}) where {T<:Real}
    return ntuple(i -> 2 <= i <= length(p) + 1 ? p[i - 1] : zero(T), Val(4))
end

@noinline function _eval_collision_kinematic(
    kinematic::MomentumPolynomial{ComplexRationals}, basis_moms, ::Type{ET}
)::ET where {ET}
    kval = evaluate_kinematic_factor(kinematic, map(spatial_four_momentum, basis_moms))
    if ET <: Real && !iszero(imag(kval))
        throw(
            ArgumentError(
                "collision kernel kinematic factor evaluated to non-real value ($kval) for real occupation type $ET",
            ),
        )
    end
    return ET <: Real ? convert(ET, real(kval)) : convert(ET, kval)
end

function _eval_occ_monomials(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    monomials::Vector{_CompiledOccMono},
    u_vecs::Tuple,
    basis_moms,
    ::Type{ET},
)::ET where {D,T,ET}
    acc = zero(ET)
    @inbounds for mono in monomials
        tval = eval_mono_coeff(ET, mono)
        for j in eachindex(mono.momenta)
            p_a = evaluate_linear_momentum(mono.momenta[j], basis_moms)
            tval = tval * _eval_species_occ(grid, lookup, u_vecs, mono.fam_idxs[j], p_a, ET)
        end
        acc = acc + tval
    end
    return acc
end

@noinline function eval_occ_monomials_extra1(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    monomials::Vector{_CompiledOccMono},
    extra1_only_fam::Int,
    u_vecs::Tuple,
    basis_idxs,
    p_ex1,
    ::Type{ET},
)::ET where {D,T,ET}
    has_cached = extra1_only_fam > 0
    u_ex1 = if has_cached
        _eval_species_occ(grid, lookup, u_vecs, extra1_only_fam, p_ex1, ET)
    else
        zero(ET)
    end
    acc = zero(ET)
    @inbounds for mono in monomials
        tval = eval_mono_coeff(ET, mono)
        fidxs = mono.fam_idxs
        bslots = mono.basis_slots
        for j in eachindex(bslots)
            bslot = bslots[j]
            fval = if bslot > 0
                eval_species_occ_idx(u_vecs, fidxs[j], basis_idxs[bslot], ET)
            elseif has_cached
                u_ex1
            else
                _eval_species_occ(grid, lookup, u_vecs, fidxs[j], p_ex1, ET)
            end
            tval = tval * fval
        end
        acc = acc + tval
    end
    return acc
end

@noinline function eval_occ_monomials_general(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    monomials::Vector{_CompiledOccMono},
    extra_momenta::Vector{LinearMomentum},
    extra_coeffs_f64::Vector{Vector{Float64}},
    u_vecs::Tuple,
    basis_moms,
    basis_idxs,
    ::Type{ET},
)::ET where {D,T,ET}
    acc = zero(ET)
    @inbounds for mono in monomials
        tval = eval_mono_coeff(ET, mono)
        fidxs = mono.fam_idxs
        bslots = mono.basis_slots
        eidxs = mono.extra_idxs
        for j in eachindex(bslots)
            bslot = bslots[j]
            fval = if bslot > 0
                eval_species_occ_idx(u_vecs, fidxs[j], basis_idxs[bslot], ET)
            else
                ei = eidxs[j]
                p_a = eval_extra_momentum(
                    extra_momenta[ei], extra_coeffs_f64[ei], basis_moms, T
                )
                _eval_species_occ(grid, lookup, u_vecs, fidxs[j], p_a, ET)
            end
            tval = tval * fval
        end
        acc = acc + tval
    end
    return acc
end

@inline function accum_collision_point_extra1(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    dispersion,
    delta_width,
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    basis_moms,
    basis_idxs,
    basis_disps,
    p_ex1,
    w_pref,
    ::Type{ET},
    ::Type{ST},
)::ET where {D,T,ET,ST<:Real}
    sup = if term.has_support
        eval_support_extra1(term.support, dispersion, basis_disps, p_ex1, delta_width, ST)
    else
        one(ST)
    end
    kval = if term.has_kin
        _eval_collision_kinematic(term.kinematic, basis_moms, ET)
    else
        one(ET)
    end
    base = convert(ET, w_pref * sup * kval)
    return base * eval_occ_monomials_extra1(
        grid, lookup, term.monomials, term.extra1_only_fam, u_vecs, basis_idxs, p_ex1, ET
    )
end

@inline function accum_collision_point_general(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    dispersion,
    delta_width,
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    basis_moms,
    basis_idxs,
    basis_disps,
    w_pref,
    ::Type{ET},
    ::Type{ST},
)::ET where {D,T,ET,ST<:Real}
    sup = if term.has_support
        eval_support_general(
            term.support,
            term.extra_momenta,
            term.extra_coeffs_f64,
            dispersion,
            basis_moms,
            basis_disps,
            delta_width,
            T,
            ST,
        )
    else
        one(ST)
    end
    kval = if term.has_kin
        _eval_collision_kinematic(term.kinematic, basis_moms, ET)
    else
        one(ET)
    end
    base = convert(ET, w_pref * sup * kval)
    return base * eval_occ_monomials_general(
        grid,
        lookup,
        term.monomials,
        term.extra_momenta,
        term.extra_coeffs_f64,
        u_vecs,
        basis_moms,
        basis_idxs,
        ET,
    )
end

@inline function _accum_collision_point_parts(
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    basis_moms,
    w_pref,
    ::Type{ET},
    ::Type{ST},
)::ET where {D,T,ET,ST<:Real}
    _all_compiled_momenta_in_grid(bounds, term, basis_moms) || return zero(ET)
    sup = _eval_compiled_support(term.support, dispersion, basis_moms, delta_width, ST)
    kval = if term.has_kin
        _eval_collision_kinematic(term.kinematic, basis_moms, ET)
    else
        one(ET)
    end
    base = convert(ET, w_pref * sup * kval)
    return base * _eval_occ_monomials(grid, lookup, term.monomials, u_vecs, basis_moms, ET)
end

@inline function _build_basis_moms_1(ext_idx::Int, p_ext, p1)
    return ext_idx == 1 ? (p_ext, p1) : (p1, p_ext)
end

@inline function _build_basis_moms_2(ext_idx::Int, p_ext, p1, p2)
    return if ext_idx == 1
        (p_ext, p1, p2)
    else
        (ext_idx == 2 ? (p1, p_ext, p2) : (p1, p2, p_ext))
    end
end

@inline function _build_basis_moms_3(ext_idx::Int, p_ext, p1, p2, p3)
    return if ext_idx == 1
        (p_ext, p1, p2, p3)
    else
        (
            if ext_idx == 2
                (p1, p_ext, p2, p3)
            else
                (ext_idx == 3 ? (p1, p2, p_ext, p3) : (p1, p2, p3, p_ext))
            end
        )
    end
end

function _eval_collision_generic_rec!(
    slot::Int,
    n_basis::Int,
    eidx::Int,
    w_acc,
    basis_moms::AbstractVector,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    mf::T,
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    ::Type{ET},
    ::Type{ST},
)::ET where {D,T,ET,ST<:Real}
    if slot > n_basis
        return _accum_collision_point_parts(
            grid,
            lookup,
            bounds,
            dispersion,
            delta_width,
            term,
            u_vecs,
            basis_moms,
            w_acc,
            ET,
            ST,
        )
    end
    if slot == eidx
        return _eval_collision_generic_rec!(
            slot + 1,
            n_basis,
            eidx,
            w_acc,
            basis_moms,
            grid,
            lookup,
            bounds,
            dispersion,
            delta_width,
            mf,
            term,
            u_vecs,
            ET,
            ST,
        )
    end
    pts = grid.points
    wts = grid.weights
    acc = zero(ET)
    @inbounds for i in eachindex(pts)
        basis_moms[slot] = _grid_pt(pts, i)
        acc += _eval_collision_generic_rec!(
            slot + 1,
            n_basis,
            eidx,
            w_acc * (wts[i] * mf),
            basis_moms,
            grid,
            lookup,
            bounds,
            dispersion,
            delta_width,
            mf,
            term,
            u_vecs,
            ET,
            ST,
        )
    end
    return acc
end

@noinline function _eval_collision_term_0!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T,ET,ST<:Real}
    pts = grid.points
    has_sup = term.has_support
    n_extra = length(term.extra_momenta)
    zdisp = zero_disp_point(dispersion, ST)
    @inbounds for ext_i in eachindex(pts)
        p_ext = _grid_pt(pts, ext_i)
        bm = (p_ext,)
        bidxs = (ext_i,)
        if n_extra == 1
            p_ex1 = eval_extra_momentum(
                term.extra_momenta[1], term.extra_coeffs_f64[1], bm, T
            )
            _in_grid_bounds(bounds, p_ex1) || continue
            ε_ext = has_sup ? eval_disp_point(dispersion, p_ext, ST) : zdisp
            du[ext_i] += accum_collision_point_extra1(
                grid,
                lookup,
                dispersion,
                delta_width,
                term,
                u_vecs,
                bm,
                bidxs,
                (ε_ext,),
                p_ex1,
                pval,
                ET,
                ST,
            )
        else
            if n_extra > 1
                _all_compiled_momenta_in_grid(bounds, term, bm) || continue
            end
            ε_ext = has_sup ? eval_disp_point(dispersion, p_ext, ST) : zdisp
            du[ext_i] += accum_collision_point_general(
                grid,
                lookup,
                dispersion,
                delta_width,
                term,
                u_vecs,
                bm,
                bidxs,
                (ε_ext,),
                pval,
                ET,
                ST,
            )
        end
    end
    return du
end

@noinline function _eval_collision_term_1!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    mf::T,
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T,ET,ST<:Real}
    pts = grid.points
    wts = grid.weights
    eidx = term.ext_idx
    has_sup = term.has_support
    n_extra = length(term.extra_momenta)
    zdisp = zero_disp_point(dispersion, ST)
    @inbounds for ext_i in eachindex(pts)
        p_ext = _grid_pt(pts, ext_i)
        ε_ext = has_sup ? eval_disp_point(dispersion, p_ext, ST) : zdisp
        acc = zero(ET)
        for i1 in eachindex(pts)
            p1 = _grid_pt(pts, i1)
            w1 = (wts[i1] * mf) * pval
            bm = _build_basis_moms_1(eidx, p_ext, p1)
            bidxs = _build_basis_moms_1(eidx, ext_i, i1)
            if n_extra == 1
                p_ex1 = eval_extra_momentum(
                    term.extra_momenta[1], term.extra_coeffs_f64[1], bm, T
                )
                _in_grid_bounds(bounds, p_ex1) || continue
                ε_1 = has_sup ? eval_disp_point(dispersion, p1, ST) : zdisp
                bdisps = _build_basis_moms_1(eidx, ε_ext, ε_1)
                acc += accum_collision_point_extra1(
                    grid,
                    lookup,
                    dispersion,
                    delta_width,
                    term,
                    u_vecs,
                    bm,
                    bidxs,
                    bdisps,
                    p_ex1,
                    w1,
                    ET,
                    ST,
                )
            else
                if n_extra > 1
                    _all_compiled_momenta_in_grid(bounds, term, bm) || continue
                end
                ε_1 = has_sup ? eval_disp_point(dispersion, p1, ST) : zdisp
                bdisps = _build_basis_moms_1(eidx, ε_ext, ε_1)
                acc += accum_collision_point_general(
                    grid,
                    lookup,
                    dispersion,
                    delta_width,
                    term,
                    u_vecs,
                    bm,
                    bidxs,
                    bdisps,
                    w1,
                    ET,
                    ST,
                )
            end
        end
        du[ext_i] += acc
    end
    return du
end

@noinline function _eval_collision_term_2!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    mf::T,
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T,ET,ST<:Real}
    pts = grid.points
    wts = grid.weights
    eidx = term.ext_idx
    has_sup = term.has_support
    n_extra = length(term.extra_momenta)
    zdisp = zero_disp_point(dispersion, ST)
    @inbounds for ext_i in eachindex(pts)
        p_ext = _grid_pt(pts, ext_i)
        ε_ext = has_sup ? eval_disp_point(dispersion, p_ext, ST) : zdisp
        acc = zero(ET)
        for i1 in eachindex(pts)
            p1 = _grid_pt(pts, i1)
            ε_1 = has_sup ? eval_disp_point(dispersion, p1, ST) : zdisp
            w1 = (wts[i1] * mf) * pval
            for i2 in eachindex(pts)
                p2 = _grid_pt(pts, i2)
                w12 = w1 * (wts[i2] * mf)
                bm = _build_basis_moms_2(eidx, p_ext, p1, p2)
                bidxs = _build_basis_moms_2(eidx, ext_i, i1, i2)
                if n_extra == 1
                    p_ex1 = eval_extra_momentum(
                        term.extra_momenta[1], term.extra_coeffs_f64[1], bm, T
                    )
                    _in_grid_bounds(bounds, p_ex1) || continue
                    ε_2 = has_sup ? eval_disp_point(dispersion, p2, ST) : zdisp
                    bdisps = _build_basis_moms_2(eidx, ε_ext, ε_1, ε_2)
                    acc += accum_collision_point_extra1(
                        grid,
                        lookup,
                        dispersion,
                        delta_width,
                        term,
                        u_vecs,
                        bm,
                        bidxs,
                        bdisps,
                        p_ex1,
                        w12,
                        ET,
                        ST,
                    )
                else
                    if n_extra > 1
                        _all_compiled_momenta_in_grid(bounds, term, bm) || continue
                    end
                    ε_2 = has_sup ? eval_disp_point(dispersion, p2, ST) : zdisp
                    bdisps = _build_basis_moms_2(eidx, ε_ext, ε_1, ε_2)
                    acc += accum_collision_point_general(
                        grid,
                        lookup,
                        dispersion,
                        delta_width,
                        term,
                        u_vecs,
                        bm,
                        bidxs,
                        bdisps,
                        w12,
                        ET,
                        ST,
                    )
                end
            end
        end
        du[ext_i] += acc
    end
    return du
end

@noinline function _eval_collision_term_3!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    mf::T,
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T,ET,ST<:Real}
    pts = grid.points
    wts = grid.weights
    eidx = term.ext_idx
    has_sup = term.has_support
    n_extra = length(term.extra_momenta)
    zdisp = zero_disp_point(dispersion, ST)
    @inbounds for ext_i in eachindex(pts)
        p_ext = _grid_pt(pts, ext_i)
        ε_ext = has_sup ? eval_disp_point(dispersion, p_ext, ST) : zdisp
        acc = zero(ET)
        for i1 in eachindex(pts)
            p1 = _grid_pt(pts, i1)
            ε_1 = has_sup ? eval_disp_point(dispersion, p1, ST) : zdisp
            w1 = (wts[i1] * mf) * pval
            for i2 in eachindex(pts)
                p2 = _grid_pt(pts, i2)
                ε_2 = has_sup ? eval_disp_point(dispersion, p2, ST) : zdisp
                w12 = w1 * (wts[i2] * mf)
                for i3 in eachindex(pts)
                    p3 = _grid_pt(pts, i3)
                    w123 = w12 * (wts[i3] * mf)
                    bm = _build_basis_moms_3(eidx, p_ext, p1, p2, p3)
                    bidxs = _build_basis_moms_3(eidx, ext_i, i1, i2, i3)
                    if n_extra == 1
                        p_ex1 = eval_extra_momentum(
                            term.extra_momenta[1], term.extra_coeffs_f64[1], bm, T
                        )
                        _in_grid_bounds(bounds, p_ex1) || continue
                        ε_3 = has_sup ? eval_disp_point(dispersion, p3, ST) : zdisp
                        bdisps = _build_basis_moms_3(eidx, ε_ext, ε_1, ε_2, ε_3)
                        acc += accum_collision_point_extra1(
                            grid,
                            lookup,
                            dispersion,
                            delta_width,
                            term,
                            u_vecs,
                            bm,
                            bidxs,
                            bdisps,
                            p_ex1,
                            w123,
                            ET,
                            ST,
                        )
                    else
                        if n_extra > 1
                            _all_compiled_momenta_in_grid(bounds, term, bm) || continue
                        end
                        ε_3 = has_sup ? eval_disp_point(dispersion, p3, ST) : zdisp
                        bdisps = _build_basis_moms_3(eidx, ε_ext, ε_1, ε_2, ε_3)
                        acc += accum_collision_point_general(
                            grid,
                            lookup,
                            dispersion,
                            delta_width,
                            term,
                            u_vecs,
                            bm,
                            bidxs,
                            bdisps,
                            w123,
                            ET,
                            ST,
                        )
                    end
                end
            end
        end
        du[ext_i] += acc
    end
    return du
end

@noinline function _eval_collision_term_generic!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    mf::T,
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T,ET,ST<:Real}
    pts = grid.points
    eidx = term.ext_idx
    BM = D == 1 ? T : NTuple{D,T}
    basis_moms = Vector{BM}(undef, term.n_basis)
    @inbounds for ext_i in eachindex(pts)
        basis_moms[eidx] = _grid_pt(pts, ext_i)
        du[ext_i] += _eval_collision_generic_rec!(
            1,
            term.n_basis,
            eidx,
            pval,
            basis_moms,
            grid,
            lookup,
            bounds,
            dispersion,
            delta_width,
            mf,
            term,
            u_vecs,
            ET,
            ST,
        )
    end
    return du
end

function _eval_collision_term!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    grid::MomentumGrid{D,T},
    grid_lookup::_GridLookup{D,T},
    grid_bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    measure_factor::T,
    ::Val{LM},
    term::_CompiledCollisionTerm,
    pval,
    ::Type{ST},
) where {D,T<:Real,LM,ET,ST<:Real}
    n_loops = term.n_basis - 1
    if ((LM & UInt8(0x01)) != UInt8(0)) && n_loops == 0
        _eval_collision_term_0!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            term,
            pval,
            ST,
        )
    elseif ((LM & UInt8(0x02)) != UInt8(0)) && n_loops == 1
        _eval_collision_term_1!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            measure_factor,
            term,
            pval,
            ST,
        )
    elseif ((LM & UInt8(0x04)) != UInt8(0)) && n_loops == 2
        _eval_collision_term_2!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            measure_factor,
            term,
            pval,
            ST,
        )
    elseif ((LM & UInt8(0x08)) != UInt8(0)) && n_loops == 3
        _eval_collision_term_3!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            measure_factor,
            term,
            pval,
            ST,
        )
    elseif (LM & UInt8(0x10)) != UInt8(0)
        _eval_collision_term_generic!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            measure_factor,
            term,
            pval,
            ST,
        )
    end
    return du
end

@inline function _get_species_vec(u::NamedTuple, ::Val{S}, npts::Int) where {S}
    haskey(u, S) || throw(KeyError("occupation NamedTuple is missing species :$S"))
    v = getfield(u, S)
    length(v) == npts || throw(
        DimensionMismatch(
            "occupation vector for :$S has length $(length(v)), expected $npts"
        ),
    )
    return v
end

@inline function _extract_collision_nt(u::NamedTuple, ::Val{FN}, npts::Int) where {FN}
    n = length(FN)
    n == 0 && return ()
    n == 1 && return (_get_species_vec(u, Val(FN[1]), npts),)
    n == 2 && return (
        _get_species_vec(u, Val(FN[1]), npts), _get_species_vec(u, Val(FN[2]), npts)
    )
    n == 3 && return (
        _get_species_vec(u, Val(FN[1]), npts),
        _get_species_vec(u, Val(FN[2]), npts),
        _get_species_vec(u, Val(FN[3]), npts),
    )
    n == 4 && return (
        _get_species_vec(u, Val(FN[1]), npts),
        _get_species_vec(u, Val(FN[2]), npts),
        _get_species_vec(u, Val(FN[3]), npts),
        _get_species_vec(u, Val(FN[4]), npts),
    )
    return ntuple(i -> _get_species_vec(u, Val(FN[i]), npts), Val(n))
end

@inline function _resolve_collision_state(
    c::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM}, u::AbstractVector
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM}
    if length(FN) == 1
        length(u) == length(c.grid) || throw(
            DimensionMismatch(
                "state vector length must match MomentumGrid length $(length(c.grid))"
            ),
        )
        return (u,)
    end
    fstr = join(string.(c.family_names), ", ")
    return throw(
        ArgumentError(
            "multi-species CompiledCollision involves species ($fstr); pass per-species occupations as a NamedTuple (e.g. `($(c.family_names[1])=u1, $(c.family_names[2])=u2)`) or Dict instead of a single vector",
        ),
    )
end

@inline function _resolve_collision_state(
    c::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM}, u::NamedTuple
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM}
    return _extract_collision_nt(u, Val(FN), length(c.grid))
end

function _resolve_collision_state(
    c::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM}, u::AbstractDict
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM}
    npts = length(c.grid)
    return ntuple(Val(length(FN))) do i
        fam = c.families[i]
        v = if haskey(u, fam)
            u[fam]
        elseif haskey(u, fam.name)
            u[fam.name]
        else
            throw(KeyError("occupation Dict is missing species $(fam.name)"))
        end
        length(v) == npts || throw(
            DimensionMismatch(
                "occupation vector for $(fam.name) has length $(length(v)), expected $npts",
            ),
        )
        return v
    end
end

energy_scalar_type(::Type{T}) where {T<:Number} = float(real(T))
energy_scalar_type(::Type{LineEnergy{T}}) where {T} = T

@inline function _dispersion_scalar_type(
    disp::_SingleSpeciesDispersion, p0, ::Val{NF}
) where {NF}
    return energy_scalar_type(typeof(disp(1, p0)))
end
@inline function _dispersion_scalar_type(
    disp::_MultiSpeciesDispersion, p0, ::Val{NF}
) where {NF}
    ts = ntuple(i -> energy_scalar_type(typeof(disp(i, p0))), Val(NF))
    return promote_type(ts...)
end

@inline _params_num_eltype(::NamedTuple{()}) = Float64
@inline function _params_num_eltype(p::NamedTuple{Names,Vals}) where {Names,Vals}
    return _nested_scalar_type(Vals)
end
function _params_num_eltype(p::AbstractDict)
    ET = Float64
    for v in values(p)
        v isa Number && (ET = promote_type(ET, typeof(v)))
    end
    return ET
end

function _eval_collision_at_ext!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    terms::Vector{_CompiledCollisionTerm},
    grid::MomentumGrid{D,T},
    grid_lookup::_GridLookup{D,T},
    grid_bounds::NTuple{D,Tuple{T,T}},
    dispersion,
    delta_width,
    measure_factor::T,
    ::Val{LM},
    pvals,
    ::Type{ST},
) where {D,T<:Real,LM,ET,ST<:Real}
    length(du) == length(grid) || throw(
        DimensionMismatch(
            "output vector length must match MomentumGrid length $(length(grid))"
        ),
    )
    fill!(du, zero(ET))
    for term in terms
        pval = _eval_collision_param(term.param_powers, pvals, ET)
        iszero(pval) && continue
        _eval_collision_term!(
            du,
            u_vecs,
            grid,
            grid_lookup,
            grid_bounds,
            dispersion,
            delta_width,
            measure_factor,
            Val(LM),
            term,
            pval,
            ST,
        )
    end
    return du
end

# SciML ODE in-place RHS: `(du, u, p, t)`
function (c::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM})(
    du::AbstractVector{ET}, u, p, _t
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM,ET}
    u_vecs = _resolve_collision_state(c, u)
    DT = _dispersion_scalar_type(c.dispersion, _grid_pt(c.grid.points, 1), Val(length(FN)))
    ST = promote_type(W, DT)
    pvals = _extract_collision_params(c, p, ET)
    return _eval_collision_at_ext!(
        du,
        u_vecs,
        c.terms,
        c.grid,
        c.grid_lookup,
        c.grid_bounds,
        c.dispersion,
        c.delta_width,
        c.measure_factor,
        Val(LM),
        pvals,
        ST,
    )
end

# Out-of-place AD-safe evaluation: `(u, p)`
function (c::CompiledCollision{D,T,W,S,FDisp,P,FN,PK,LM})(
    u, p=c.default_params
) where {D,T<:Real,W<:Real,S<:Statistics,FDisp,P,FN,PK,LM}
    u_vecs = _resolve_collision_state(c, u)
    DT = _dispersion_scalar_type(c.dispersion, _grid_pt(c.grid.points, 1), Val(length(FN)))
    ST = promote_type(W, DT)
    ET = promote_type(map(eltype, u_vecs)..., _params_num_eltype(p), ST)
    du = Vector{ET}(undef, length(c.grid))
    pvals = _extract_collision_params(c, p, ET)
    return _eval_collision_at_ext!(
        du,
        u_vecs,
        c.terms,
        c.grid,
        c.grid_lookup,
        c.grid_bounds,
        c.dispersion,
        c.delta_width,
        c.measure_factor,
        Val(LM),
        pvals,
        ST,
    )
end

#########################
#  `emit_code`: Pure-String Julia Code Emitter
#########################

function _emit_kinematic_expr(
    kin::MomentumPolynomial{ComplexRationals}, basis_syms::Vector{Symbol}
)::String
    _is_trivial_kinematic(kin) && return ""
    tparts = String[]
    for (mono, coeff_cr) in kin
        iszero(coeff_cr) && continue
        c_val = ComplexF64(coeff_cr)
        factors = String[iszero(imag(c_val)) ? string(real(c_val)) : "($c_val)"]
        for comp in mono
            mparts = String[]
            for (bi, coeff_r) in enumerate(comp.momentum)
                iszero(coeff_r) && continue
                bs = string(basis_syms[bi])
                if coeff_r == 1
                    push!(mparts, bs)
                elseif coeff_r == -1
                    push!(mparts, "(-$bs)")
                else
                    push!(mparts, "($(float(coeff_r)) * $bs)")
                end
            end
            m_str = isempty(mparts) ? "0.0" : "(" * join(mparts, " + ") * ")"
            push!(factors, m_str)
        end
        push!(tparts, join(factors, " * "))
    end
    isempty(tparts) && return "0.0"
    return "(" * join(tparts, " + ") * ")"
end

"""
    emit_code(expr; fn_name=:eval_self_energy) -> String

Emit self-contained standalone Julia source code evaluating a compiled plan or
momentum-space [`DiagramExpr`](@ref).

Preserves all derivative kinematic factors and supports both 2-point `(R, A, K)` and general
N-point roles.
"""
function emit_code(
    plan::CompiledPlan{GF,SD,SC,O,SMode}; fn_name::Symbol=:eval_self_energy
)::String where {GF,SD,SC,O,SMode}
    O == 0 || throw(
        ArgumentError(
            "emit_code does not support WignerRep{$O} Moyal-star plans; evaluate the CompiledPlan directly or use WignerRep{0}",
        ),
    )
    for term in plan.terms
        for eop in term.edges
            if !is_field_line(eop.line.role) ||
                eop.line.pairing !== PropagatorPairing.Normal ||
                is_mixed(eop.line) ||
                eop.has_distinct_freq
                throw(
                    ArgumentError(
                        "emit_code currently supports only normal frequency-locked propagator edges; found edge role $(eop.line.role) (pairing=$(eop.line.pairing), distinct_freq=$(eop.has_distinct_freq)). Evaluate the CompiledPlan directly instead.",
                    ),
                )
            end
        end
    end
    io = IOBuffer()
    args = vcat(plan.ext_vars, plan.loop_vars, plan.param_vars)
    arg_str = join(string.(args), ", ")
    println(io, "function ", fn_name, "(G, ", arg_str, ")")
    println(io, "    # Auto-generated by KeldyshContraction.emit_code")
    if SMode
        println(io, "    val = 0.0 + 0.0im")
    else
        println(io, "    val_R = 0.0 + 0.0im")
        println(io, "    val_A = 0.0 + 0.0im")
        println(io, "    val_K = 0.0 + 0.0im")
    end
    basis_syms = vcat(plan.ext_vars, plan.loop_vars)
    n_ext = length(plan.ext_vars)
    multi_fam = length(plan.families) > 1
    for (ti, term) in enumerate(plan.terms)
        cparts = String[]
        for ct in term.coeff_terms
            s = string(ExactScalars.evaluate(ComplexF64, ct.scalar))
            factors = String["($s)"]
            for (pidx, pow) in ct.param_powers
                pname = string(plan.param_vars[pidx])
                push!(factors, pow == 1 ? pname : "($pname^$pow)")
            end
            push!(cparts, join(factors, " * "))
        end
        c_expr = isempty(cparts) ? "0.0" : join(cparts, " + ")
        efactors = String["($c_expr)"]
        kin_str = _emit_kinematic_expr(term.kinematic, basis_syms)
        isempty(kin_str) || push!(efactors, kin_str)
        term_loops = term.n_basis - n_ext
        if plan.include_measure && term_loops > 0
            push!(efactors, "((2 * pi)^(-$(term_loops * SD)))")
        end
        for eop in term.edges
            mparts = String[]
            for (bi, coeff_r) in enumerate(eop.mom_coeffs)
                iszero(coeff_r) && continue
                bs = string(basis_syms[bi])
                if coeff_r == 1
                    push!(mparts, bs)
                elseif coeff_r == -1
                    push!(mparts, "(-$bs)")
                else
                    push!(mparts, "($(float(coeff_r)) * $bs)")
                end
            end
            m_expr = isempty(mparts) ? "0.0" : join(mparts, " + ")
            comp_str = propagator_component_tag(eop.component, eop.fold_pair)
            if multi_fam
                fname = string(eop.line.a.name)
                ctok = if eop.component === PropagatorComponent.Retarded
                    "Retarded()"
                elseif eop.component === PropagatorComponent.Advanced
                    "Advanced()"
                elseif eop.component === PropagatorComponent.Keldysh
                    "Keldysh()"
                elseif eop.component === PropagatorComponent.Lesser
                    "Lesser()"
                elseif eop.component === PropagatorComponent.Greater
                    "Greater()"
                elseif eop.component === PropagatorComponent.TimeOrdered
                    "TimeOrdered()"
                elseif eop.component === PropagatorComponent.AntiTimeOrdered
                    "AntiTimeOrdered()"
                elseif eop.component === PropagatorComponent.Matsubara
                    "Matsubara"
                elseif eop.component === PropagatorComponent.RightMixing
                    "RightMixing()"
                elseif eop.component === PropagatorComponent.LeftMixing
                    "LeftMixing()"
                else
                    "AllComponents()"
                end
                push!(efactors, "G($ctok, :$fname, $m_expr)")
            else
                push!(efactors, "G.$comp_str($m_expr)")
            end
        end
        println(io, "    t$ti = ", join(efactors, " * "))
        if SMode
            println(io, "    val += t$ti")
        else
            target_acc = if term.component === PropagatorComponent.Retarded
                "val_R"
            else
                (term.component === PropagatorComponent.Advanced ? "val_A" : "val_K")
            end
            println(io, "    $target_acc += t$ti")
        end
    end
    if SMode
        println(io, "    return val")
    else
        println(io, "    return (; R=val_R, A=val_A, K=val_K)")
    end
    println(io, "end")
    return String(take!(io))
end

function emit_code(
    Σ::DiagramExpr{MomentumRep,Role}; fn_name::Symbol=:eval_self_energy
)::String where {Role<:AbstractDiagramRole}
    dummy = (R=identity, A=identity, K=identity)
    return emit_code(compile_callbacks(Σ; G=dummy); fn_name=fn_name)
end

#########################
#  Tier 3: `compile(::DiagramExpr, ::ContourGrid)` (1-Time HF + 2-Time Smooth, Multi-Species)
#########################

"""An equal-time line of one field, `(lesser G^< + greater G^>)(t, t)`."""
struct EqualTimeLoop
    family::Int
    lesser::Float64
    greater::Float64
end

# G^T and G^T̃ at equal times are (G^< + G^>)/2, without the time shift of a normal-ordered vertex.
function EqualTimeLoop(family::Int, e::PropagatorEdge)
    e.spec.component === PropagatorComponent.Lesser && return EqualTimeLoop(family, 1, 0)
    e.spec.component === PropagatorComponent.Greater && return EqualTimeLoop(family, 0, 1)
    shift = sign(subtraction((e.src_field.reg, e.dst_field.reg)))
    e.spec.component === PropagatorComponent.AntiTimeOrdered && (shift = -shift)
    return EqualTimeLoop(family, (1 - shift) / 2, (1 + shift) / 2)
end
struct _ContourHFDiagram
    loops::Vector{EqualTimeLoop}
    coeff_terms::Vector{CompiledCoeffTerm}
    is_fermion::Bool
end

struct _ContourTwoTimeDiagram
    fwd_fam_idxs::Vector{Int}
    bwd_fam_idxs::Vector{Int}
    coeff_terms::Vector{CompiledCoeffTerm}
end

"""
    CompiledContourSelfEnergy

Concrete two-time contour self-energy evaluator on a [`ContourGrid`](@ref) (supporting
both [`KeldyshContour`](@ref) and [`KonstantinovPerelContour`](@ref), single-species and
multi-species models).

Callable in two forms:
- Out-of-place: `Σ_fn(G; params=...) -> (; hf, corr)`
- In-place: `Σ_fn(out_hf, out_corr, G; params=...)`

For multi-species models (e.g. spin-polarized Hubbard), pass `G` as a `NamedTuple` or
`Dict` keyed by species name or `FieldFamily` (e.g. `(cu=G_up, cd=G_dn)`). Passing a single
`ContourBlock` evaluates the species-symmetric case.
"""
struct CompiledContourSelfEnergy{C<:AbstractContour,T<:Real,P}
    grid::ContourGrid{C,T}
    hf_diagrams::Vector{_ContourHFDiagram}
    corr_diagrams::Vector{_ContourTwoTimeDiagram}
    families::Vector{FieldFamily{Mixed}}
    param_vars::Vector{Symbol}
    default_params::P
end

function _extract_compiled_coeff_terms(
    w::WeightExpr, param_index::Dict{Symbol,Int}, scale::ExactNum
)::Vector{CompiledCoeffTerm}
    out = CompiledCoeffTerm[]
    for (fk, c) in w.terms
        if !isempty(fk.kernels) ||
            !isempty(fk.tensors) ||
            !isempty(fk.cfields) ||
            !isempty(fk.mom_monomial)
            throw(
                ArgumentError(
                    "compile(::DiagramExpr, ::ContourGrid) only supports local scalar interactions without uncontracted kernels, tensors, background c-fields, or derivative momenta",
                ),
            )
        end
        scaled = c * scale
        for mono in ExactScalars.terms(scaled)
            vars = ExactScalars.variables(mono)
            pp = Tuple{Int,Int}[]
            prod_vars = one(ExactNum)
            for v in vars
                e = last(ExactScalars.order_bounds(mono, v))
                isone(denominator(e)) || throw(
                    ArgumentError(
                        "compile(::DiagramExpr, ::ContourGrid) requires integer parameter powers, got $e",
                    ),
                )
                ei = Int(numerator(e))
                push!(pp, (param_index[Symbol(string(v))], ei))
                prod_vars = prod_vars * (ExactNum(v)^ei)
            end
            push!(out, CompiledCoeffTerm(mono / prod_vars, pp))
        end
    end
    return out
end

# A ContourBlock stores the normal line of one field.
function require_storable_line(e::PropagatorEdge)::Nothing
    line = Line(e)
    line.pairing === PropagatorPairing.Normal && !is_mixed(line) && return nothing
    return throw(
        ArgumentError(
            "compile(::DiagramExpr, ::ContourGrid) has no two-time block for the line $line"
        ),
    )
end

function refuse_dissipative_vertex()
    return throw(
        ArgumentError(
            "compile(::DiagramExpr, ::ContourGrid) takes Hamiltonian vertices: the noise of a loss or pump vertex is a δ function in time",
        ),
    )
end

# Grid- and params-independent IR builder for CompiledContourSelfEnergy so
# `compile(Σ, grid; params=...)` never recompiles lowering for new user NamedTuple types.
@noinline function _build_contour_self_energy_ir(
    Σ::DiagramExpr{Rep,SelfEnergyRole}
) where {Rep<:AbstractDiagramRep}
    Σ_pm = change_basis(Σ, ContourPM())

    families = FieldFamily{Mixed}[]
    fam_index = Dict{FieldFamily{Mixed},Int}()
    function _reg_cfam!(f::FieldFamily)::Int
        fm = _to_mixed_family(f)
        if haskey(fam_index, fm)
            return fam_index[fm]
        end
        push!(families, fm)
        idx = length(families)
        fam_index[fm] = idx
        return idx
    end
    for f in Σ_pm.families
        _reg_cfam!(f)
    end

    param_syms = Symbol[]
    param_index = Dict{Symbol,Int}()
    for (_k, w) in Σ_pm.terms
        for (_fk, c) in w.terms
            for v in ExactScalars.variables(c)
                s = Symbol(string(v))
                if !haskey(param_index, s)
                    push!(param_syms, s)
                    param_index[s] = length(param_syms)
                end
            end
        end
    end
    stable_sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
    end

    hf_weights = Dict{Tuple{Vector{Tuple{Int,Float64,Float64}},Bool},WeightExpr}()
    corr_weights = Dict{Tuple{Vector{Int},Vector{Int}},WeightExpr}()

    for (key, w) in Σ_pm.terms
        iszero(w) && continue
        g = key.graph
        length(g.legs) == 2 || continue
        foreach(require_storable_line, g.edges)
        comp = _two_point_component(g, SelfEnergyRole)
        s_out = g.legs[1].site
        s_in = g.legs[2].site
        is_ferm = is_fermionic(g.legs[1].field.family)

        if Int(g.n_sites) == 1 && s_out == s_in
            comp in (PropagatorComponent.Lesser, PropagatorComponent.Greater) &&
                refuse_dissipative_vertex()
            comp === PropagatorComponent.TimeOrdered || continue
            loops = map(g.edges) do e
                l = EqualTimeLoop(_reg_cfam!(e.src_field.family), e)
                return (l.family, l.lesser, l.greater)
            end
            hk = (stable_sort!(loops), is_ferm)
            hf_weights[hk] = get(hf_weights, hk, zero(WeightExpr)) + w
        elseif Int(g.n_sites) == 2 && s_out != s_in
            comp === PropagatorComponent.Lesser || continue
            fwd_fams = Int[]
            bwd_fams = Int[]
            maj_sign = 1
            for e in g.edges
                fam = e.src_field.family
                fi = _reg_cfam!(fam)
                e.src_site == e.dst_site ||
                    e.spec.component === (
                        if e.src_site == s_out
                            PropagatorComponent.Lesser
                        else
                            PropagatorComponent.Greater
                        end
                    ) ||
                    refuse_dissipative_vertex()
                if e.src_site == s_out && e.dst_site == s_in
                    push!(fwd_fams, fi)
                elseif e.src_site == s_in && e.dst_site == s_out
                    if is_self_conjugate(fam)
                        # Real scalar: G^>(t_2, t_1) == +G^<(t_1, t_2)
                        # Majorana:    G^>(t_2, t_1) == -G^<(t_1, t_2)
                        is_fermionic(fam) && (maj_sign = -maj_sign)
                        push!(fwd_fams, fi)
                    else
                        push!(bwd_fams, fi)
                    end
                else
                    throw(
                        ArgumentError(
                            "compile(::DiagramExpr, ::ContourGrid) does not support 2-site self-loop mixed diagrams",
                        ),
                    )
                end
            end
            stable_sort!(fwd_fams)
            stable_sort!(bwd_fams)
            # In ContourPM, contravariant Σ_pm = τ_3 Σ_Langreth τ_3 (τ_3 = diag(+1, -1)),
            # so the (+, -) component equals -Σ^< (whereas diagonal (+, +) is +Σ^T).
            ck = (fwd_fams, bwd_fams)
            corr_weights[ck] =
                get(corr_weights, ck, zero(WeightExpr)) - (maj_sign == 1 ? w : -w)
        else
            throw(
                ArgumentError(
                    "compile(::DiagramExpr, ::ContourGrid) supports 1-site Hartree-Fock diagrams and 2-site diagrams with one leg on each site; got $(g.n_sites) sites with the legs on $(s_out) and $(s_in). A self-energy with skeleton=true has no such self-energy insertions",
                ),
            )
        end
    end

    hf_list = _ContourHFDiagram[]
    for hk in stable_sort!(collect(keys(hf_weights)))
        w = hf_weights[hk]
        iszero(w) && continue
        cterms = _extract_compiled_coeff_terms(w, param_index, one(ExactNum))
        push!(
            hf_list, _ContourHFDiagram([EqualTimeLoop(l...) for l in hk[1]], cterms, hk[2])
        )
    end

    corr_list = _ContourTwoTimeDiagram[]
    for ck in stable_sort!(collect(keys(corr_weights)))
        w = corr_weights[ck]
        iszero(w) && continue
        cterms = _extract_compiled_coeff_terms(w, param_index, one(ExactNum))
        push!(corr_list, _ContourTwoTimeDiagram(ck[1], ck[2], cterms))
    end

    return (hf_list, corr_list, families, param_syms)
end

"""
    compile(Σ::DiagramExpr{Rep, SelfEnergyRole}, grid::ContourGrid; params=NamedTuple()) -> CompiledContourSelfEnergy

Compile a symbolic self-energy `DiagramExpr` into a two-time contour evaluator on `grid`
(supporting both [`KeldyshContour`](@ref) and [`KonstantinovPerelContour`](@ref)).

Automatically splits singular 1-time Hartree-Fock tadpole diagrams (`Σ^HF(t) δ_C(z, z')`)
from smooth 2-time correlation diagrams (e.g. 2nd-Born sunset `Σ^corr(z, z')`), returning a
callable `Σ_fn(G; params=...) -> (; hf, corr)` ready for Kadanoff-Baym time-stepping.
"""
function compile(
    Σ::DiagramExpr{Rep,SelfEnergyRole}, grid::ContourGrid{C,T}; params::P=NamedTuple()
) where {Rep<:AbstractDiagramRep,C<:AbstractContour,T<:Real,P}
    hf_list, corr_list, families, param_syms = _build_contour_self_energy_ir(
        restore_equal_time_lines(Σ)
    )
    return CompiledContourSelfEnergy{C,T,P}(
        grid, hf_list, corr_list, families, param_syms, params
    )
end

@inline function _kp_jump_val(storage, is_fermion::Bool, nτ::Int, ::Type{CT})::CT where {CT}
    GM = storage.matsubara
    ξ = is_fermion ? -one(CT) : one(CT)
    return @inbounds convert(CT, GM[1, 1]) - ξ * convert(CT, GM[nτ, 1])
end

@inline function _storage_lesser_at(
    storages::Tuple, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    n = length(storages)
    @inbounds begin
        slot == 1 && return convert(CT, storages[1].lesser[i, j])
        n >= 2 && slot == 2 && return convert(CT, storages[2].lesser[i, j])
        n >= 3 && slot == 3 && return convert(CT, storages[3].lesser[i, j])
        n >= 4 && slot == 4 && return convert(CT, storages[4].lesser[i, j])
        return convert(CT, storages[slot].lesser[i, j])
    end
end

@inline function _storage_greater_at(
    storages::Tuple, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    n = length(storages)
    @inbounds begin
        slot == 1 && return convert(CT, storages[1].greater[i, j])
        n >= 2 && slot == 2 && return convert(CT, storages[2].greater[i, j])
        n >= 3 && slot == 3 && return convert(CT, storages[3].greater[i, j])
        n >= 4 && slot == 4 && return convert(CT, storages[4].greater[i, j])
        return convert(CT, storages[slot].greater[i, j])
    end
end

@inline function _storage_matsubara_at(
    storages::Tuple, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    n = length(storages)
    @inbounds begin
        slot == 1 && return convert(CT, storages[1].matsubara[i, j])
        n >= 2 && slot == 2 && return convert(CT, storages[2].matsubara[i, j])
        n >= 3 && slot == 3 && return convert(CT, storages[3].matsubara[i, j])
        n >= 4 && slot == 4 && return convert(CT, storages[4].matsubara[i, j])
        return convert(CT, storages[slot].matsubara[i, j])
    end
end

@inline function _storage_rm_at(
    storages::Tuple, slot::Int, i::Int, k::Int, ::Type{CT}
)::CT where {CT}
    n = length(storages)
    @inbounds begin
        slot == 1 && return convert(CT, storages[1].right_mixing[i, k])
        n >= 2 && slot == 2 && return convert(CT, storages[2].right_mixing[i, k])
        n >= 3 && slot == 3 && return convert(CT, storages[3].right_mixing[i, k])
        n >= 4 && slot == 4 && return convert(CT, storages[4].right_mixing[i, k])
        return convert(CT, storages[slot].right_mixing[i, k])
    end
end

@inline function _storage_lm_at(
    storages::Tuple, slot::Int, k::Int, i::Int, ::Type{CT}
)::CT where {CT}
    n = length(storages)
    @inbounds begin
        slot == 1 && return convert(CT, storages[1].left_mixing[k, i])
        n >= 2 && slot == 2 && return convert(CT, storages[2].left_mixing[k, i])
        n >= 3 && slot == 3 && return convert(CT, storages[3].left_mixing[k, i])
        n >= 4 && slot == 4 && return convert(CT, storages[4].left_mixing[k, i])
        return convert(CT, storages[slot].left_mixing[k, i])
    end
end

@inline function _storage_lesser_at(
    storages::Vector, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    return @inbounds convert(CT, storages[slot].lesser[i, j])
end
@inline function _storage_greater_at(
    storages::Vector, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    return @inbounds convert(CT, storages[slot].greater[i, j])
end
@inline function _storage_matsubara_at(
    storages::Vector, slot::Int, i::Int, j::Int, ::Type{CT}
)::CT where {CT}
    return @inbounds convert(CT, storages[slot].matsubara[i, j])
end
@inline function _storage_rm_at(
    storages::Vector, slot::Int, i::Int, k::Int, ::Type{CT}
)::CT where {CT}
    return @inbounds convert(CT, storages[slot].right_mixing[i, k])
end
@inline function _storage_lm_at(
    storages::Vector, slot::Int, k::Int, i::Int, ::Type{CT}
)::CT where {CT}
    return @inbounds convert(CT, storages[slot].left_mixing[k, i])
end

@inline function _find_nt_slot(::Val{Names}, sym::Symbol)::Int where {Names}
    @inbounds for i in 1:length(Names)
        Names[i] === sym && return i
    end
    return throw_missing_species(sym)
end

function _build_fam_slot_map(
    families::Vector{FieldFamily{Mixed}}, ::Val{Names}
)::NTuple{8,Int} where {Names}
    nf = length(families)
    return ntuple(Val(8)) do i
        return i <= nf ? _find_nt_slot(Val(Names), @inbounds(families[i].name)) : 1
    end
end

@inline _slot_for_fam(::Nothing, ::Int) = 1
@inline _slot_for_fam(slot_map::NTuple{8,Int}, fi::Int) = @inbounds slot_map[fi]
@inline _slot_for_fam(slot_map::Vector{Int}, fi::Int) = @inbounds slot_map[fi]

function _extract_contour_pvals_tuple(
    param_vars::Vector{Symbol}, params, ::Type{CT}
)::NTuple{8,CT} where {CT<:Number}
    np = length(param_vars)
    return ntuple(Val(8)) do i
        return i <= np ? _lookup_param_as(CT, params, @inbounds(param_vars[i])) : zero(CT)
    end
end

@inline function eval_contour_kp_branches!(
    ::KeldyshStorage,
    ::Int,
    ::Int,
    ::Vector{_ContourTwoTimeDiagram},
    _storages,
    _is_ferm_flags,
    _slot_map,
    _pvals,
    ::Type{CT},
) where {CT}
    return nothing
end

@inline function eval_contour_kp_branches!(
    out_storage::KPStorage,
    nt::Int,
    nτ::Int,
    corr_diagrams::Vector{_ContourTwoTimeDiagram},
    storages,
    is_ferm_flags,
    slot_map,
    pvals,
    ::Type{CT},
) where {CT}
    ΣM = out_storage.matsubara
    Σrm = out_storage.right_mixing
    Σlm = out_storage.left_mixing
    fill!(ΣM, zero(CT))
    fill!(Σrm, zero(CT))
    fill!(Σlm, zero(CT))
    jumps = if storages isa Tuple
        ntuple(k -> _kp_jump_val(storages[k], is_ferm_flags[k], nτ, CT), Val(length(storages)))
    else
        CT[_kp_jump_val(storages[k], is_ferm_flags[k], nτ, CT) for k in eachindex(storages)]
    end
    for d in corr_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        n_tot = length(d.fwd_fam_idxs) + length(d.bwd_fam_idxs)
        cval_m = cval * (im^(n_tot - 1))
        @inbounds for j in 1:nτ, i in 1:nτ
            vM = cval_m
            for fi in d.fwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                vM *= _storage_matsubara_at(storages, slot, i, j, CT)
            end
            for fi in d.bwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                g_bwd = if i == j
                    _storage_matsubara_at(storages, slot, i, i, CT) - jumps[slot]
                else
                    _storage_matsubara_at(storages, slot, j, i, CT)
                end
                vM *= g_bwd
            end
            ΣM[i, j] += vM
        end
        @inbounds for k in 1:nτ, i in 1:nt
            vrm = cval
            vlm = cval
            for fi in d.fwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                vrm *= _storage_rm_at(storages, slot, i, k, CT)
                vlm *= _storage_lm_at(storages, slot, k, i, CT)
            end
            for fi in d.bwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                vrm *= _storage_lm_at(storages, slot, k, i, CT)
                vlm *= _storage_rm_at(storages, slot, i, k, CT)
            end
            Σrm[i, k] += vrm
            Σlm[k, i] += vlm
        end
    end
    return nothing
end

@noinline function _eval_contour_self_energy_kernel!(
    hf::AbstractVector{CT},
    out_storage,
    nt::Int,
    nτ::Int,
    hf_diagrams::Vector{_ContourHFDiagram},
    corr_diagrams::Vector{_ContourTwoTimeDiagram},
    storages,
    is_ferm_flags,
    slot_map,
    pvals,
) where {CT}
    # 1. Singular 1-time Hartree-Fock vector Σ^HF(t_i)
    fill!(hf, zero(CT))
    for d in hf_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for i in 1:nt
            prod_v = cval
            for l in d.loops
                slot = _slot_for_fam(slot_map, l.family)
                prod_v *=
                    l.lesser * _storage_lesser_at(storages, slot, i, i, CT) +
                    l.greater * _storage_greater_at(storages, slot, i, i, CT)
            end
            hf[i] += prod_v
        end
    end

    # 2. Smooth 2-time correlation self-energy real-time components
    ΣL = out_storage.lesser
    ΣG = out_storage.greater
    ΣR = out_storage.retarded
    ΣA = out_storage.advanced
    fill!(ΣL, zero(CT))
    fill!(ΣG, zero(CT))
    fill!(ΣR, zero(CT))
    fill!(ΣA, zero(CT))
    for d in corr_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for j in 1:nt, i in 1:nt
            vL = cval
            vG = cval
            for fi in d.fwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                vL *= _storage_lesser_at(storages, slot, i, j, CT)
                vG *= _storage_greater_at(storages, slot, i, j, CT)
            end
            for fi in d.bwd_fam_idxs
                slot = _slot_for_fam(slot_map, fi)
                vL *= _storage_greater_at(storages, slot, j, i, CT)
                vG *= _storage_lesser_at(storages, slot, j, i, CT)
            end
            ΣL[i, j] += vL
            ΣG[i, j] += vG
        end
    end
    @inbounds for j in 1:nt, i in 1:nt
        diff = ΣG[i, j] - ΣL[i, j]
        if i > j
            ΣR[i, j] = diff
        elseif i == j
            ΣR[i, j] = 0.5 * diff
            ΣA[i, j] = -0.5 * diff
        else
            ΣA[i, j] = -diff
        end
    end

    # 3. Konstantinov-Perel Matsubara and mixing branches (no-op for KeldyshStorage)
    eval_contour_kp_branches!(
        out_storage, nt, nτ, corr_diagrams, storages, is_ferm_flags, slot_map, pvals, CT
    )
    return nothing
end

function _eval_contour_self_energy_storages!(
    hf::AbstractVector{CT},
    out_storage,
    nt::Int,
    nτ::Int,
    hf_diagrams::Vector{_ContourHFDiagram},
    corr_diagrams::Vector{_ContourTwoTimeDiagram},
    param_vars::Vector{Symbol},
    storages,
    is_ferm_flags,
    slot_map,
    params::NamedTuple{PNames},
) where {CT,PNames}
    if length(PNames) <= 8
        if length(param_vars) > 8
            for s in param_vars
                haskey(params, s) || throw_missing_param(s)
            end
        end
        pvals = _extract_contour_pvals_tuple(param_vars, params, CT)
        _eval_contour_self_energy_kernel!(
            hf,
            out_storage,
            nt,
            nτ,
            hf_diagrams,
            corr_diagrams,
            storages,
            is_ferm_flags,
            slot_map,
            pvals,
        )
        return nothing
    end
    pvec = CT[_lookup_param_as(CT, params, s) for s in param_vars]
    _eval_contour_self_energy_kernel!(
        hf,
        out_storage,
        nt,
        nτ,
        hf_diagrams,
        corr_diagrams,
        storages,
        is_ferm_flags,
        slot_map,
        pvec,
    )
    return nothing
end

function _eval_contour_self_energy_storages!(
    hf::AbstractVector{CT},
    out_storage,
    nt::Int,
    nτ::Int,
    hf_diagrams::Vector{_ContourHFDiagram},
    corr_diagrams::Vector{_ContourTwoTimeDiagram},
    param_vars::Vector{Symbol},
    storages,
    is_ferm_flags,
    slot_map,
    params,
) where {CT}
    pvec = CT[_lookup_param_as(CT, params, s) for s in param_vars]
    _eval_contour_self_energy_kernel!(
        hf,
        out_storage,
        nt,
        nτ,
        hf_diagrams,
        corr_diagrams,
        storages,
        is_ferm_flags,
        slot_map,
        pvec,
    )
    return nothing
end

function _eval_contour_self_energy_dispatch!(
    hf::AbstractVector,
    out_corr::ContourBlock{C,S},
    fn::CompiledContourSelfEnergy{C,T},
    G::ContourBlock{C,SG,Storage},
    params,
) where {C<:AbstractContour,T<:Real,S<:Statistics,SG<:Statistics,Storage}
    _eval_contour_self_energy_storages!(
        hf,
        out_corr.storage,
        length(fn.grid.times),
        length(fn.grid.taus),
        fn.hf_diagrams,
        fn.corr_diagrams,
        fn.param_vars,
        (G.storage,),
        (SG === Fermion,),
        nothing,
        params,
    )
    return (; hf, corr=out_corr)
end

function _eval_contour_self_energy_dispatch!(
    hf::AbstractVector,
    out_corr::ContourBlock{C,S},
    fn::CompiledContourSelfEnergy{C,T},
    G::NamedTuple{Names,Vals},
    params,
) where {C<:AbstractContour,T<:Real,S<:Statistics,Names,Vals}
    storages = map(gb -> gb.storage, values(G))
    is_ferm_flags = map(gb -> statistics(gb) === Fermion, values(G))
    nt = length(fn.grid.times)
    nτ = length(fn.grid.taus)
    if length(Names) <= 8
        if length(fn.families) > 8
            for f in fn.families
                _find_nt_slot(Val(Names), f.name)
            end
        end
        slot_map = _build_fam_slot_map(fn.families, Val(Names))
        _eval_contour_self_energy_storages!(
            hf,
            out_corr.storage,
            nt,
            nτ,
            fn.hf_diagrams,
            fn.corr_diagrams,
            fn.param_vars,
            storages,
            is_ferm_flags,
            slot_map,
            params,
        )
        return (; hf, corr=out_corr)
    end
    slot_vec = Int[_find_nt_slot(Val(Names), f.name) for f in fn.families]
    _eval_contour_self_energy_storages!(
        hf,
        out_corr.storage,
        nt,
        nτ,
        fn.hf_diagrams,
        fn.corr_diagrams,
        fn.param_vars,
        storages,
        is_ferm_flags,
        slot_vec,
        params,
    )
    return (; hf, corr=out_corr)
end

function _eval_contour_self_energy_dispatch!(
    hf::AbstractVector,
    out_corr::ContourBlock{C,S},
    fn::CompiledContourSelfEnergy{C,T},
    G::AbstractDict,
    params,
) where {C<:AbstractContour,T<:Real,S<:Statistics}
    blocks = [
        if haskey(G, f)
            G[f]
        elseif haskey(G, f.name)
            G[f.name]
        else
            throw(KeyError("ContourBlock Dict missing species $(f.name)"))
        end for f in fn.families
    ]
    storages = [gb.storage for gb in blocks]
    is_ferm_flags = Bool[statistics(gb) === Fermion for gb in blocks]
    slot_vec = collect(1:length(blocks))
    _eval_contour_self_energy_storages!(
        hf,
        out_corr.storage,
        length(fn.grid.times),
        length(fn.grid.taus),
        fn.hf_diagrams,
        fn.corr_diagrams,
        fn.param_vars,
        storages,
        is_ferm_flags,
        slot_vec,
        params,
    )
    return (; hf, corr=out_corr)
end

@inline function _contour_input_eltype(G::ContourBlock)
    return eltype(G.storage.retarded)
end
@inline function _contour_input_eltype(G::NamedTuple)
    return promote_type(map(gb -> eltype(gb.storage.retarded), values(G))...)
end
function _contour_input_eltype(G::AbstractDict)
    ET = Float64
    for gb in values(G)
        ET = promote_type(ET, eltype(gb.storage.retarded))
    end
    return ET
end

@inline _contour_first_block(G::ContourBlock, ::CompiledContourSelfEnergy) = G
@inline function _contour_first_block(
    G::NamedTuple{Names}, fn::CompiledContourSelfEnergy
) where {Names}
    return getfield(G, _find_nt_slot(Val(Names), fn.families[1].name))
end
function _contour_first_block(G::AbstractDict, fn::CompiledContourSelfEnergy)
    f = fn.families[1]
    return haskey(G, f) ? G[f] : G[f.name]
end

@inline _contour_target_stats(
    G::ContourBlock{C,S}, ::CompiledContourSelfEnergy
) where {C,S} = S
@inline function _contour_target_stats(
    G::NamedTuple{Names,Vals}, fn::CompiledContourSelfEnergy
) where {Names,Vals}
    # If all blocks in G share one Statistics type S, infer S at compile time
    T1 = fieldtype(Vals, 1)
    S1 = statistics(getfield(G, 1))
    all_same = all(
        i -> fieldtype(Vals, i) <: ContourBlock{<:AbstractContour,S1}, 1:length(Names)
    )
    all_same && return S1
    return statistics(_contour_first_block(G, fn))
end
function _contour_target_stats(G::AbstractDict, fn::CompiledContourSelfEnergy)
    return statistics(_contour_first_block(G, fn))
end

@noinline function alloc_keldysh_storage(::Type{CT}, nt::Int) where {CT}
    return KeldyshStorage{Matrix{CT}}(
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
    )
end

@noinline function alloc_kp_storage(::Type{CT}, nt::Int, nτ::Int) where {CT}
    return KPStorage{Matrix{CT}}(
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nt, nt),
        Matrix{CT}(undef, nτ, nτ),
        Matrix{CT}(undef, nt, nτ),
        Matrix{CT}(undef, nτ, nt),
    )
end

function _alloc_out_corr(
    c::KeldyshContour, ::Type{S}, ::Type{CT}, nt::Int, ::Int
) where {S<:Statistics,CT}
    st = alloc_keldysh_storage(CT, nt)
    return ContourBlock{KeldyshContour,S,KeldyshStorage{Matrix{CT}}}(c, st)
end

function _alloc_out_corr(
    c::KonstantinovPerelContour{B}, ::Type{S}, ::Type{CT}, nt::Int, nτ::Int
) where {B<:Real,S<:Statistics,CT}
    st = alloc_kp_storage(CT, nt, nτ)
    return ContourBlock{KonstantinovPerelContour{B},S,KPStorage{Matrix{CT}}}(c, st)
end

function _eval_contour_self_energy(
    fn::CompiledContourSelfEnergy{C,T}, G, params
) where {C<:AbstractContour,T<:Real}
    S = _contour_target_stats(G, fn)
    ET = promote_type(_contour_input_eltype(G), _params_num_eltype(params))
    CT = Complex{float(real(ET))}
    nt = length(fn.grid.times)
    nτ = length(fn.grid.taus)
    hf = Vector{CT}(undef, nt)
    out_corr = _alloc_out_corr(fn.grid.contour, S, CT, nt, nτ)
    return _eval_contour_self_energy_dispatch!(hf, out_corr, fn, G, params)
end

function (fn::CompiledContourSelfEnergy)(G; params=fn.default_params)
    return _eval_contour_self_energy(fn, G, params)
end
function (fn::CompiledContourSelfEnergy)(
    out_hf::AbstractVector, out_corr::ContourBlock, G; params=fn.default_params
)
    return _eval_contour_self_energy_dispatch!(out_hf, out_corr, fn, G, params)
end

#########################
#  Compiled Non-Local V(q)/D(q) Collision & Finite-Width Lorentzian Collision
#########################

"""
    CompiledNonlocalCollision

Concrete, AD-safe compiled evaluator for a `NonlocalCollisionKernel` carrying
momentum-dependent static potentials `V(q)` or quenched disorder form factors `D_imp(q)`.
"""
struct CompiledNonlocalCollision{C<:Number,D,T<:Real,WT<:Real,S<:Statistics,FDisp,FK,P}
    grid::MomentumGrid{D,T}
    lookup::_GridLookup{D,T}
    bounds::NTuple{D,Tuple{T,T}}
    dispersion::FDisp
    kernel_eval::FK
    terms::Vector{NonlocalCollisionTerm{C,S}}
    families::Vector{FieldFamily{S}}
    default_params::P
    width::WT
    measure_factor::T
end

function Base.show(io::IO, c::CompiledNonlocalCollision)
    print(
        io,
        "CompiledNonlocalCollision(grid_points=",
        length(c.grid),
        ", terms=",
        length(c.terms),
        ")",
    )
    return nothing
end

function _eval_nonlocal_kernel_map(kmap, kname::Symbol, q)
    if kmap isa Function
        return kmap(q)
    elseif kmap isa NamedTuple
        haskey(kmap, kname) ||
            throw(KeyError("missing non-local kernel evaluator :$kname in V/D map"))
        return getfield(kmap, kname)(q)
    elseif kmap isa AbstractDict
        haskey(kmap, kname) ||
            throw(KeyError("missing non-local kernel evaluator :$kname in V/D map"))
        return kmap[kname](q)
    end
    return throw(
        ArgumentError(
            "non-local kernel evaluator must be a Function, NamedTuple, or Dict, got $(typeof(kmap))",
        ),
    )
end

function _eval_lin_mom_point(
    m::LinearMomentum, basis_pts::Vector{P}
)::P where {P<:Tuple{Real,Vararg{Real}}}
    D = fieldcount(P)
    T = eltype(P)
    return ntuple(Val(D)) do d
        acc = zero(T)
        @inbounds for j in 1:min(length(m), length(basis_pts))
            c = m[j]
            iszero(c) && continue
            acc += convert(T, float(c)) * basis_pts[j][d]
        end
        return acc
    end
end

function _merge_nonlocal_kernel_evaluators(V, D, has_kernels::Bool, ::Type{T}) where {T}
    if V === nothing && D === nothing
        has_kernels && throw(
            ArgumentError(
                "compile(::NonlocalCollisionKernel) requires a `V=...` or `D=...` momentum-dependent kernel evaluator",
            ),
        )
        return _q -> one(T)
    elseif V !== nothing && D === nothing
        return V
    elseif V === nothing && D !== nothing
        return D
    elseif V isa NamedTuple && D isa NamedTuple
        return merge(V, D)
    elseif V isa AbstractDict && D isa AbstractDict
        return merge(V, D)
    else
        throw(
            ArgumentError(
                "cannot pass both `V` and `D` unless both are NamedTuples or Dicts keyed by kernel name",
            ),
        )
    end
end

function compile_kernel(
    C_nl::NonlocalCollisionKernel{C,S};
    grid::MomentumGrid{Dim,T},
    dispersion,
    V=nothing,
    D=nothing,
    params::P=NamedTuple(),
    width::Real=0.05,
    measure_factor::Union{Nothing,Real}=nothing,
) where {C<:Number,S<:Statistics,Dim,T<:Real,P}
    has_kernels = any(term -> !isempty(term.kernels), C_nl.terms)
    k_eval = _merge_nonlocal_kernel_evaluators(V, D, has_kernels, T)
    mf = measure_factor === nothing ? grid.measure_factor : convert(T, measure_factor)
    WT = float(promote_type(T, typeof(width)))
    fams = FieldFamily{S}[C_nl.target]
    for term in C_nl.terms
        for (mono, _) in term.polynomial
            for atom in mono
                any(f -> isequal(f, atom.family), fams) || push!(fams, atom.family)
            end
        end
    end
    disp_w = _wrap_collision_dispersion(dispersion, fams)
    return CompiledNonlocalCollision{C,Dim,T,WT,S,typeof(disp_w),typeof(k_eval),P}(
        grid,
        _build_grid_lookup(grid),
        _compute_grid_bounds(grid),
        disp_w,
        k_eval,
        C_nl.terms,
        fams,
        params,
        convert(WT, width),
        mf,
    )
end

@inline function _wrap_periodic_point(
    grid::MomentumGrid{D,T}, lookup::_GridLookup{D,T}, p::NTuple{D,T}
)::NTuple{D,T} where {D,T<:Real}
    grid.periodic || return p
    return ntuple(Val(D)) do k
        if lookup.is_structured && length(lookup.axes[k]) >= 2
            step_k = if lookup.is_uniform[k]
                inv(lookup.inv_steps[k])
            else
                (lookup.axes[k][2] - lookup.axes[k][1])
            end
            return _wrap_periodic_coord(p[k], lookup.axes[k], step_k)
        elseif D == 1 && length(grid.points) >= 2
            step1 = grid.points[2][1] - grid.points[1][1]
            x0 = grid.points[1][1]
            L = (grid.points[end][1] - x0) + step1
            return x0 + mod(p[1] - x0, L)
        end
        return p[k]
    end
end

function (c::CompiledNonlocalCollision{C,D,T,WT,S})(
    u::AbstractVector{ET}; params=c.default_params
)::Vector{ET} where {C,D,T,WT,S,ET<:Number}
    pts = c.grid.points
    wts = c.grid.weights
    nk = length(pts)
    length(u) == nk || throw(DimensionMismatch("expected occupation vector of length $nk"))
    out = zeros(ET, nk)
    w_val = c.width

    for term in c.terms
        sec = term.sector
        nb = length(momentum_basis(sec))
        nloops = nb - 1
        ext_idx = _external_basis_index(momentum_basis(sec), external_wigner_momentum(sec))
        pm = parameters(sec)
        pscale = if isempty(pm.powers)
            one(ET)
        else
            convert(ET, eval_param_monomial_for_projection(pm, params))
        end
        supp = frequency_support(sec)
        kin = kinematic_factor(sec)
        has_kin = !_is_trivial_kinematic(kin)
        mf_pow = convert(ET, c.measure_factor^nloops)
        basis_pts = Vector{NTuple{D,T}}(undef, nb)

        function _loop_eval!(k_idx::Int, depth::Int, w_prod::T)
            if depth > nloops
                # Evaluate non-local kernel product ∏ V(q_i)
                k_prod = one(ET)
                for kf in term.kernels
                    q_pt = _wrap_periodic_point(
                        c.grid, c.lookup, _eval_lin_mom_point(kf.momentum, basis_pts)
                    )
                    q_arg = D == 1 ? q_pt[1] : q_pt
                    k_prod =
                        k_prod * convert(
                            ET, _eval_nonlocal_kernel_map(c.kernel_eval, kf.name, q_arg)
                        )
                end
                # Evaluate frequency support: EnergyShell carries 2π δ(Δε) ≈ 2w / (Δε² + w²)
                supp_w = one(WT)
                for sh in supp.shells
                    de = zero_energy(c.dispersion, WT)
                    for (da, coeff_e) in sh.energy
                        p_a = _wrap_periodic_point(
                            c.grid, c.lookup, _eval_lin_mom_point(da.momentum, basis_pts)
                        )
                        p_arg = D == 1 ? p_a[1] : p_a
                        ep = eval_disp_point(c.dispersion, p_arg, WT)
                        de += Int(coeff_e) * ep
                    end
                    supp_w *= shell_factor(de, w_val)
                end
                for pv in supp.principal_values
                    de = zero_energy(c.dispersion, WT)
                    for (da, coeff_e) in pv.energy
                        p_a = _wrap_periodic_point(
                            c.grid, c.lookup, _eval_lin_mom_point(da.momentum, basis_pts)
                        )
                        p_arg = D == 1 ? p_a[1] : p_a
                        ep = eval_disp_point(c.dispersion, p_arg, WT)
                        de += Int(coeff_e) * ep
                    end
                    supp_w *= principal_value_factor(de, w_val)
                end
                iszero(supp_w) && return nothing
                kin_val = if has_kin
                    bmoms = D == 1 ? [pt[1] for pt in basis_pts] : basis_pts
                    _eval_collision_kinematic(kin, bmoms, ET)
                else
                    one(ET)
                end
                # Evaluate occupation polynomial
                poly_val = zero(ET)
                for (mono, mc) in term.polynomial
                    mp = ET <: Real ? convert(ET, real(mc)) : convert(ET, mc)
                    for atom in mono
                        p_a = _eval_lin_mom_point(atom.momentum, basis_pts)
                        occ = _eval_grid_occupation(c.grid, c.lookup, u, p_a)
                        mp = mp * convert(ET, occ)
                    end
                    poly_val = poly_val + mp
                end
                out[k_idx] +=
                    pscale *
                    mf_pow *
                    convert(ET, w_prod) *
                    k_prod *
                    kin_val *
                    convert(ET, supp_w) *
                    poly_val
                return nothing
            end
            slot = depth < ext_idx ? depth : (depth + 1)
            for qi in 1:nk
                basis_pts[slot] = pts[qi]
                _loop_eval!(k_idx, depth + 1, w_prod * wts[qi])
            end
            return nothing
        end

        for k_idx in 1:nk
            basis_pts[ext_idx] = pts[k_idx]
            _loop_eval!(k_idx, 1, one(T))
        end
    end
    return out
end

function (c::CompiledNonlocalCollision)(u::AbstractVector, p)
    return c(u; params=(p === nothing ? c.default_params : p))
end
function (c::CompiledNonlocalCollision)(du::AbstractVector, u::AbstractVector, p, _t)
    copyto!(du, c(u; params=(p === nothing ? c.default_params : p)))
    return du
end

"""
    CompiledFiniteWidthCollision

Concrete, AD-safe compiled evaluator for a finite-width `Lorentzian` collision
kernel (`FiniteWidthFrequencyCollision` or `MultiSectorFiniteWidthCollision`).
"""
struct CompiledFiniteWidthCollision{D,T<:Real,M,P,EV}
    grid::MomentumGrid{D,T}
    lookup::_GridLookup{D,T}
    model::M
    default_params::P
    evaluated::EV
    measure_factor::T
end

function Base.show(io::IO, c::CompiledFiniteWidthCollision)
    print(io, "CompiledFiniteWidthCollision(grid_points=", length(c.grid), ")")
    return nothing
end

function require_all_resolved(ev::FiniteWidthEvaluatedCollision)::Nothing
    n_unsupported =
        length(finite_width_unsupported_terms(ev.offset)) +
        length(finite_width_unsupported_terms(ev.distribution_coefficient))
    n_unsupported == 0 || throw(
        ArgumentError(
            "$n_unsupported term(s) of this collision kernel have no analytic finite-width " *
            "value. Compiling only the others would give a wrong rate.",
        ),
    )
    return nothing
end

function compile_kernel(
    fw::FiniteWidthFrequencyCollision;
    grid::MomentumGrid{D,T},
    model::AbstractSpectralModel,
    params::P=NamedTuple(),
    ω::Union{Nothing,Real}=nothing,
    measure_factor::Union{Nothing,Real}=nothing,
) where {D,T<:Real,P}
    ev = evaluate(fw, model; ω=ω)
    require_all_resolved(ev)
    mf = measure_factor === nothing ? grid.measure_factor : convert(T, measure_factor)
    return CompiledFiniteWidthCollision{D,T,typeof(model),P,typeof(ev)}(
        grid, _build_grid_lookup(grid), model, params, ev, mf
    )
end

function compile_kernel(
    mfw::MultiSectorFiniteWidthCollision;
    grid::MomentumGrid{D,T},
    model::AbstractSpectralModel,
    params::P=NamedTuple(),
    ω::Union{Nothing,Real}=nothing,
    measure_factor::Union{Nothing,Real}=nothing,
) where {D,T<:Real,P}
    evs = evaluate(mfw, model; ω=ω)
    foreach(require_all_resolved, values(evs))
    mf = measure_factor === nothing ? grid.measure_factor : convert(T, measure_factor)
    return CompiledFiniteWidthCollision{D,T,typeof(model),P,typeof(evs)}(
        grid, _build_grid_lookup(grid), model, params, evs, mf
    )
end

function _eval_fw_evaluated_sector!(
    out::Vector{ET},
    ev,
    grid::MomentumGrid{D,T},
    lookup::_GridLookup{D,T},
    u::AbstractVector{ET},
    pscale::ET,
    mf::T,
) where {D,T,ET<:Number}
    pts = grid.points
    wts = grid.weights
    nk = length(pts)
    # Sum offset and distribution_coefficient resolved terms evaluated at each k on grid,
    # applying the exact occupation-projection factor `C_n = (σ_S / 2) * I_package`!
    for (expr_obj, is_dist) in ((ev.offset, false), (ev.distribution_coefficient, true))
        for (term, wval) in expr_obj.resolved
            basis = momentum_basis(term.source)
            nb = length(basis)
            nloops = nb - 1
            ext_idx = _external_basis_index(basis, external_wigner_momentum(term.source))
            mf_pow = convert(ET, mf^nloops)
            σ_target = is_fermionic(term.target) ? -one(ET) : one(ET)
            half_sigma = σ_target / convert(ET, 2)
            val_c = half_sigma * (ET <: Real ? convert(ET, real(wval)) : convert(ET, wval))
            basis_pts = Vector{NTuple{D,T}}(undef, nb)
            # Extract statistical weight atoms from source kinetic monomial
            stat_atoms = kinetic_lines(term.source.carrier)

            function _loop_fw!(k_idx::Int, depth::Int, w_prod::T)
                if depth > nloops
                    prod_f = one(ET)
                    for ln in stat_atoms
                        if ln.statistical === DistributionWeight
                            p_a = _eval_lin_mom_point(ln.momentum, basis_pts)
                            n_a = _eval_grid_occupation(grid, lookup, u, p_a)
                            σ = is_fermionic(ln.family) ? -one(ET) : one(ET)
                            prod_f = prod_f * (one(ET) + 2 * σ * convert(ET, n_a))
                        end
                    end
                    if is_dist
                        n_k = convert(ET, u[k_idx])
                        prod_f = prod_f * (one(ET) + 2 * σ_target * n_k)
                    end
                    out[k_idx] += pscale * mf_pow * convert(ET, w_prod) * val_c * prod_f
                    return nothing
                end
                slot = depth < ext_idx ? depth : (depth + 1)
                for qi in 1:nk
                    basis_pts[slot] = pts[qi]
                    _loop_fw!(k_idx, depth + 1, w_prod * wts[qi])
                end
                return nothing
            end

            for k_idx in 1:nk
                basis_pts[ext_idx] = pts[k_idx]
                _loop_fw!(k_idx, 1, one(T))
            end
        end
    end
    return nothing
end

function (c::CompiledFiniteWidthCollision{D,T})(
    u::AbstractVector{ET}; params=c.default_params
)::Vector{ET} where {D,T,ET<:Number}
    nk = length(c.grid)
    length(u) == nk || throw(DimensionMismatch("expected occupation vector of length $nk"))
    out = zeros(ET, nk)
    lookup = c.lookup
    if c.evaluated isa AbstractDict
        for (pm, ev) in c.evaluated
            pscale = if isempty(pm.powers)
                one(ET)
            else
                convert(ET, eval_param_monomial_for_projection(pm, params))
            end
            _eval_fw_evaluated_sector!(out, ev, c.grid, lookup, u, pscale, c.measure_factor)
        end
    else
        pm = parameters(c.evaluated)
        pscale = if isempty(pm.powers)
            one(ET)
        else
            convert(ET, eval_param_monomial_for_projection(pm, params))
        end
        _eval_fw_evaluated_sector!(
            out, c.evaluated, c.grid, lookup, u, pscale, c.measure_factor
        )
    end
    return out
end

function (c::CompiledFiniteWidthCollision)(u::AbstractVector, p)
    return c(u; params=(p === nothing ? c.default_params : p))
end
function (c::CompiledFiniteWidthCollision)(du::AbstractVector, u::AbstractVector, p, _t)
    copyto!(du, c(u; params=(p === nothing ? c.default_params : p)))
    return du
end
