# Layer 4: Two-Tier Numerical Compilation (`CompiledPlan`, `CompiledCollision`,
# `CompiledContourSelfEnergy`, `compile`, `emit_code`, and safety-guarded
# `evaluate(::DiagramExpr, ...)`).

#########################
#  Safety Guard: Propagator-less `evaluate(::DiagramExpr, momenta)`
#########################

"""
    evaluate(d::DiagramExpr{MomentumRep}, momenta; G, params=NamedTuple())

Evaluate a momentum-space [`DiagramExpr`](@ref) at numeric `momenta` using explicit
propagator evaluators `G` (a callable `(comp::Symbol, family, p) -> val` or a `NamedTuple`
`(R=..., A=..., K=...)`).

Calling `evaluate(d, momenta)` without `G=...` throws `ArgumentError` to prevent silently
dropping propagators. For repeated quadrature or AD, use [`compile`](@ref).
"""
function evaluate(d::DiagramExpr{MomentumRep}, momenta; G=nothing, params=NamedTuple())
    G === nothing && throw(
        ArgumentError(
            "evaluate(::DiagramExpr, momenta) requires explicit propagator functions via keyword `G=...` (or use `compile(Σ; G=...)`)",
        ),
    )
    plan = compile(d; G=G, component=:all)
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
    return evaluate(
        DiagramExpr{MomentumRep,Role}(
            Dict{DiagramKey{MomentumRep},WeightExpr}(
                DiagramKey{MomentumRep}(k.graph, k.momentum) => w for (k, w) in d.terms
            ),
            d.is_physical,
            copy(d.families),
            d.contour,
            copy(d.resummed),
        ),
        momenta;
        G=G,
        params=params,
    )
end

function evaluate(d::DiagramExpr{CoordinateRep}, args...; kwargs...)
    return throw(
        ArgumentError(
            "evaluate(::DiagramExpr{CoordinateRep}, ...) requires Fourier transform first (`fourier_transform(d)`) or `compile(d, grid)`",
        ),
    )
end

#########################
#  Tier 1: `CompiledPlan` for `DiagramExpr{MomentumRep, SelfEnergyRole}`
#########################

"""Compiled single propagator edge evaluation instruction."""
struct CompiledEdgeOp
    family_idx::Int
    component::Symbol
    mom_coeffs::Vector{Rational{Int}}
    is_static::Bool
end

"""Pre-extracted parameter-monomial term inside a compiled diagram term."""
struct CompiledCoeffTerm
    scalar::ExactNum
    param_powers::Vector{Tuple{Int,Int}}
end

"""Compiled diagram contribution instruction."""
struct CompiledTermOp
    component::Symbol
    edges::Vector{CompiledEdgeOp}
    coeff_terms::Vector{CompiledCoeffTerm}
    kinematic::MomentumPolynomial{ComplexRationals}
    n_basis::Int
end

"""
    CompiledPlan

Concrete, AD-safe, Integrals.jl-ready compiled evaluator for a momentum-space
`DiagramExpr{MomentumRep, SelfEnergyRole}`.

Callable in two forms:
- Positional (`Integrals.jl`-ready): `plan(u::AbstractVector, p)` where `u` holds loop
  momenta and `p` is a `NamedTuple`/`Dict`/`AbstractVector` providing external momenta and
  coupling parameters.
- Interactive keyword: `plan(; k=..., q=..., g=...)`.

Inspect variable names via `ext_vars(plan)`, `loop_vars(plan)`, and `param_vars(plan)`.
"""
struct CompiledPlan{GF}
    terms::Vector{CompiledTermOp}
    families::Vector{FieldFamily{Mixed}}
    ext_vars::Vector{Symbol}
    loop_vars::Vector{Symbol}
    param_vars::Vector{Symbol}
    propagator_eval::GF
    spatial_dim::Int
    include_measure::Bool
    selected_component::Symbol
end

ext_vars(p::CompiledPlan) = p.ext_vars
loop_vars(p::CompiledPlan) = p.loop_vars
param_vars(p::CompiledPlan) = p.param_vars

struct _NamedTuplePropagatorAdapter{NT<:NamedTuple}
    funcs::NT
end

@inline function (a::_NamedTuplePropagatorAdapter)(comp::Symbol, _family, p)
    if comp === :R && haskey(a.funcs, :R)
        return a.funcs.R(p)
    elseif comp === :A && haskey(a.funcs, :A)
        return a.funcs.A(p)
    elseif comp === :K && haskey(a.funcs, :K)
        return a.funcs.K(p)
    elseif haskey(a.funcs, comp)
        return getproperty(a.funcs, comp)(p)
    end
    return throw(KeyError(comp))
end

@inline _wrap_propagator_eval(G::NamedTuple) = _NamedTuplePropagatorAdapter(G)
@inline _wrap_propagator_eval(G) = G

function _basis_var_symbol(v::MomentumVariable)::Symbol
    return Symbol(string(v))
end

"""
    compile(d::DiagramExpr{MomentumRep, Role}; G, component=:all, backend=:plan, spatial_dim=1, include_measure=false) -> CompiledPlan
    compile(d::DiagramExpr{WignerRep{O}, Role}; G, component=:all, backend=:plan, spatial_dim=1, include_measure=false) -> CompiledPlan

Compile a momentum-space or Wigner-space `DiagramExpr` (any diagram role) into a concrete,
AD-safe `CompiledPlan`.
"""
function compile(
    Σ::DiagramExpr{WignerRep{O},Role}; kwargs...
) where {O,Role<:AbstractDiagramRole}
    m = DiagramExpr{MomentumRep,Role}(
        Dict{DiagramKey{MomentumRep},WeightExpr}(
            DiagramKey{MomentumRep}(k.graph, k.momentum) => w for (k, w) in Σ.terms
        ),
        Σ.is_physical,
        copy(Σ.families),
        Σ.contour,
        copy(Σ.resummed),
    )
    return compile(m; kwargs...)
end

function compile(
    Σ::DiagramExpr{MomentumRep,Role};
    G,
    component::Symbol=:all,
    backend::Symbol=:plan,
    spatial_dim::Int=1,
    include_measure::Bool=false,
) where {Role<:AbstractDiagramRole}
    backend === :plan || throw(
        ArgumentError("unsupported compile backend :$backend; supported backend is :plan"),
    )
    spatial_dim >= 1 || throw(ArgumentError("spatial_dim must be >= 1"))
    (component === :all || component === :R || component === :A || component === :K) ||
        throw(ArgumentError("component must be :all, :R, :A, or :K, got :$component"))

    # Collect unique families, external/loop momentum names, and parameter names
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
            else
                _basis_var_symbol(flow.basis[pos])
            end
            push!(loop_syms, lbl)
        end
        for e in key.graph.edges
            f = e.src_field.family
            if !haskey(fam_index, f)
                push!(families, f)
                fam_index[f] = length(families)
            end
        end
        for (_fk, c) in w.terms
            for v in ExactCoefficients.variables(c)
                s = Symbol(string(v))
                if !haskey(param_index, s)
                    push!(param_syms, s)
                    param_index[s] = length(param_syms)
                end
            end
        end
    end
    sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
    end

    btag = Σ.contour.basis_tag
    compiled_terms = CompiledTermOp[]

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = if length(g.legs) == 2 && (Role <: SelfEnergyRole || Role <: PropagatorRole)
            _two_point_component(g, Role)
        else
            :all
        end
        if component !== :all && comp !== component
            continue
        end
        ext_scale = if Role <: SelfEnergyRole && !isempty(g.legs)
            _ext_self_energy_scale(_family_basis_norm(Σ.contour, g.legs[1].field.family), comp)
        elseif Role <: PropagatorRole && !isempty(g.legs)
            _edge_basis_scale(_family_basis_norm(Σ.contour, g.legs[1].field.family), comp)
        else
            one(ExactNum)
        end
        edge_ops = CompiledEdgeOp[]
        edge_scale = one(ExactNum)
        for (i, e) in enumerate(g.edges)
            ecomp = e.spec.component
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, ecomp)
            mom = flow.edge_flows[i].spatial
            coeffs = Rational{Int}[Rational{Int}(mom[j]) for j in 1:length(mom)]
            push!(
                edge_ops,
                CompiledEdgeOp(
                    fam_index[e.src_field.family], ecomp, coeffs, e.spec.is_static
                ),
            )
        end

        # Group WeightExpr terms by kinematic MomentumMonomial so derivative factors are
        # evaluated faithfully rather than silently dropped!
        kin_groups = Dict{MomentumMonomial,Vector{CompiledCoeffTerm}}()
        for (fk, c) in w.terms
            iszero(c) && continue
            isempty(fk.kernels) || throw(
                ArgumentError(
                    "CompiledPlan cannot silently drop KernelAtom $(fk.kernels[1])",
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
            for mono in ExactCoefficients.poly_terms(scaled)
                vars = ExactCoefficients.variables(mono)
                pp = Tuple{Int,Int}[]
                prod_vars = one(ExactNum)
                for v in vars
                    e = ExactCoefficients.max_exponent(mono, v)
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
        for (mm, cterms) in kin_groups
            isempty(cterms) && continue
            push!(
                compiled_terms,
                CompiledTermOp(
                    comp,
                    edge_ops,
                    cterms,
                    MomentumPolynomial(mm, one(ComplexRationals)),
                    length(flow.basis),
                ),
            )
        end
    end

    g_eval = _wrap_propagator_eval(G)
    return CompiledPlan{typeof(g_eval)}(
        compiled_terms,
        families,
        ext_syms,
        loop_syms,
        param_syms,
        g_eval,
        spatial_dim,
        include_measure,
        component,
    )
end

@inline function _lookup_param(params::NamedTuple, sym::Symbol)
    haskey(params, sym) && return getproperty(params, sym)
    return throw(KeyError(sym))
end
function _lookup_param(params::AbstractDict, sym::Symbol)
    haskey(params, sym) && return params[sym]
    for (k, v) in params
        if k isa Coeff
            vs = ExactCoefficients.variables(k)
            if length(vs) == 1 && Symbol(string(only(vs))) === sym
                return v
            end
        elseif k isa AbstractString && Symbol(k) === sym
            return v
        end
    end
    return throw(KeyError(sym))
end

function _eval_param_values(plan::CompiledPlan, params)
    return [_lookup_param(params, s) for s in plan.param_vars]
end

function _eval_coeff_terms(
    cterms::Vector{CompiledCoeffTerm}, param_vals::AbstractVector, ::Type{T}
) where {T<:Number}
    acc = zero(T)
    for ct in cterms
        v = _eval_coeff(T, ct.scalar)
        for (pidx, pow) in ct.param_powers
            v = v * (param_vals[pidx]^pow)
        end
        acc = acc + v
    end
    return acc
end

function _eval_linear_combo(coeffs::Vector{Rational{Int}}, basis_vals)
    # Works for scalars, tuples, and SVectors/Vectors (100% AD-safe!)
    acc = coeffs[1] * basis_vals[1]
    for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = acc + c * basis_vals[i]
    end
    return acc
end

@inline _nested_scalar_type(::Type{T}) where {T<:Number} = T
@inline _nested_scalar_type(::Type{T}) where {T<:Tuple} = promote_type(fieldtypes(T)...)
@inline _nested_scalar_type(::Type{A}) where {A<:AbstractArray} = _nested_scalar_type(eltype(A))
@inline _nested_scalar_type(::Type) = Float64

function _eval_compiled_plan(plan::CompiledPlan, loop_vals, ext_vals, params)
    param_vals = isempty(plan.param_vars) ? Float64[] : _eval_param_values(plan, params)

    # Determine concrete AD-safe promotion scalar type
    T_base = Float64
    for v in ext_vals
        T_base = promote_type(T_base, _nested_scalar_type(typeof(v)))
    end
    for v in loop_vals
        T_base = promote_type(T_base, _nested_scalar_type(typeof(v)))
    end
    for v in param_vals
        T_base = promote_type(T_base, typeof(v))
    end
    RT = float(real(T_base))
    CT = Complex{RT}

    val_R = zero(CT)
    val_A = zero(CT)
    val_K = zero(CT)
    have_R = false
    have_A = false
    have_K = false

    n_ext = length(ext_vals)
    two_pi = 2 * convert(RT, pi)
    for term in plan.terms
        basis_vals = ntuple(term.n_basis) do i
            i <= n_ext ? ext_vals[i] : loop_vals[i - n_ext]
        end

        cval = _eval_coeff_terms(term.coeff_terms, param_vals, CT)
        iszero(cval) && continue
        kval = if isempty(term.kinematic) ||
            (length(term.kinematic) == 1 && isempty(first(first(term.kinematic))))
            one(CT)
        else
            evaluate_kinematic_factor(term.kinematic, basis_vals)
        end
        iszero(kval) && continue
        term_loops = term.n_basis - n_ext
        term_measure = if plan.include_measure && term_loops > 0
            inv(two_pi^(term_loops * plan.spatial_dim))
        else
            one(real(T_base))
        end
        prod_val = cval * kval * term_measure
        for eop in term.edges
            p_edge = _eval_linear_combo(eop.mom_coeffs, basis_vals)
            gval = plan.propagator_eval(
                eop.component, plan.families[eop.family_idx], p_edge
            )
            prod_val = prod_val * gval
        end
        if term.component === :R
            val_R = have_R ? (val_R + prod_val) : prod_val
            have_R = true
        elseif term.component === :A
            val_A = have_A ? (val_A + prod_val) : prod_val
            have_A = true
        elseif term.component === :K
            val_K = have_K ? (val_K + prod_val) : prod_val
            have_K = true
        end
    end

    if plan.selected_component === :R
        return val_R
    elseif plan.selected_component === :A
        return val_A
    elseif plan.selected_component === :K
        return val_K
    end
    return (; R=val_R, A=val_A, K=val_K)
end

function _unpack_loop_vector(u::AbstractVector, n_loops::Int, spatial_dim::Int)
    expected = n_loops * spatial_dim
    length(u) == expected || throw(
        DimensionMismatch(
            "expected loop vector u of length $expected ($n_loops loops × dim $spatial_dim), got $(length(u))",
        ),
    )
    if spatial_dim == 1
        return [u[i] for i in 1:n_loops]
    end
    return [ntuple(d -> u[(i - 1) * spatial_dim + d], spatial_dim) for i in 1:n_loops]
end

# Integrals.jl-ready positional call: `plan(u::AbstractVector, p)`
function (plan::CompiledPlan)(u::AbstractVector, p=NamedTuple())
    loop_vals = _unpack_loop_vector(u, length(plan.loop_vars), plan.spatial_dim)
    ext_vals = if p isa AbstractVector
        n_ext = length(plan.ext_vars)
        n_ext_coords = n_ext * plan.spatial_dim
        ext_list = if plan.spatial_dim == 1
            [p[i] for i in 1:n_ext]
        else
            [ntuple(d -> p[(i - 1) * plan.spatial_dim + d], plan.spatial_dim) for i in 1:n_ext]
        end
        param_dict = Dict{Symbol,eltype(p)}()
        for (idx, s) in enumerate(plan.param_vars)
            param_dict[s] = p[n_ext_coords + idx]
        end
        return _eval_compiled_plan(plan, loop_vals, ext_list, param_dict)
    else
        [_lookup_param(p, s) for s in plan.ext_vars]
    end
    return _eval_compiled_plan(plan, loop_vals, ext_vals, p)
end

# Interactive keyword call: `plan(; k=..., q=..., g=...)`
function (plan::CompiledPlan)(; kwargs...)
    kw = NamedTuple(kwargs)
    ext_vals = [_lookup_param(kw, s) for s in plan.ext_vars]
    loop_vals = [_lookup_param(kw, s) for s in plan.loop_vars]
    return _eval_compiled_plan(plan, loop_vals, ext_vals, kw)
end

#########################
#  Tier 2: `CompiledCollision` (SciML ODE-Ready)
#########################

struct _CompiledCollisionTerm{S<:Statistics}
    parameter::ParameterMonomial
    n_basis::Int
    ext_idx::Int
    polynomial::OccupationPolynomial{ComplexRationals,S}
    support::FrequencySupport{S}
    kinematic::MomentumPolynomial{ComplexRationals}
end

"""
    CompiledCollision

Concrete, AD-safe, SciML-compatible compiled Boltzmann collision operator on a discrete
[`MomentumGrid`](@ref).

Supports both:
- In-place SciML ODE RHS: `rhs!(du, u, p, t)`
- Out-of-place functional evaluation: `du = rhs(u, p)` (100% `ForwardDiff`-compatible!).
"""
struct CompiledCollision{D,T<:Real,S<:Statistics,FDisp,P}
    grid::MomentumGrid{D,T}
    dispersion::FDisp
    terms::Vector{_CompiledCollisionTerm{S}}
    default_params::P
    delta_width::T
    measure_factor::T
end

"""
    compile(K::CollisionKernel; backend=:plan, grid::MomentumGrid, dispersion, params=NamedTuple(), width=0.05) -> CompiledCollision

Compile a symbolic [`CollisionKernel`](@ref) onto a discrete `MomentumGrid` into a SciML
ODE-compatible callable `(du, u, p, t)` and `(u, p)`.
"""
function compile(
    K::CollisionKernel{C,S};
    backend::Symbol=:plan,
    grid::MomentumGrid{D,T},
    dispersion::FDisp,
    params::P=NamedTuple(),
    width::Real=0.05,
    measure_factor::Union{Nothing,Real}=nothing,
) where {C<:Number,S<:Statistics,D,T<:Real,FDisp,P}
    backend === :plan || throw(
        ArgumentError("unsupported compile backend :$backend; supported backend is :plan"),
    )
    mf = measure_factor === nothing ? inv((2 * convert(T, pi))^D) : convert(T, measure_factor)
    compiled = _CompiledCollisionTerm{S}[]
    for (sec, poly) in K.terms
        basis = momentum_basis(sec)
        ext_idx = _external_basis_index(basis, external_wigner_momentum(sec))
        cr_terms = Pair{OccupationMonomial{S},ComplexRationals}[
            m => convert(ComplexRationals, v) for (m, v) in poly
        ]
        push!(
            compiled,
            _CompiledCollisionTerm{S}(
                parameters(sec),
                length(basis),
                ext_idx,
                OccupationPolynomial{ComplexRationals,S}(cr_terms),
                frequency_support(sec),
                kinematic_factor(sec),
            ),
        )
    end
    return CompiledCollision{D,T,S,FDisp,P}(
        grid, dispersion, compiled, params, convert(T, width), mf
    )
end

function _eval_param_monomial(pm::ParameterMonomial, params)
    acc = 1
    for pw in pm.powers
        v = _lookup_param(params, pw.name)
        acc = acc * (v^pw.exponent)
    end
    return acc
end

# Interpolated, zero-outside-domain momentum lookup (never clamps out-of-range momenta to boundary!).
function _eval_grid_occupation(grid::MomentumGrid{1,T}, u::AbstractVector, p) where {T}
    pts = grid.points
    n = length(pts)
    x = p isa Tuple ? p[1] : p
    n == 1 && return isapprox(x, pts[1][1]; atol=1e-12) ? u[1] : zero(eltype(u))
    x1 = pts[1][1]
    xn = pts[n][1]
    if x < x1 || x > xn
        # Zero outside grid domain preserves exact particle-number and energy conservation!
        return zero(eltype(u))
    end
    # Binary search on sorted 1D grid (with linear interpolation)
    lo = 1
    hi = n
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        if pts[mid][1] <= x
            lo = mid
        else
            hi = mid
        end
    end
    xlo = pts[lo][1]
    xhi = pts[hi][1]
    if xhi == xlo
        return u[lo]
    end
    t = (x - xlo) / (xhi - xlo)
    return (one(t) - t) * u[lo] + t * u[hi]
end

function _eval_grid_occupation(grid::MomentumGrid{D,T}, u::AbstractVector, p) where {D,T}
    pts = grid.points
    best_i = 1
    best_d = typemax(Float64)
    @inbounds for i in eachindex(pts)
        d = 0.0
        pt = pts[i]
        for k in 1:D
            diff = Float64(p[k]) - Float64(pt[k])
            d += diff * diff
        end
        if d < best_d
            best_d = d
            best_i = i
        end
    end
    return u[best_i]
end

function _eval_energy_support(support::FrequencySupport, dispersion, basis_moms, η::Real)
    acc = one(η)
    for shell in support.shells
        ΔE = zero(η)
        for (atom, c) in shell.energy
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + convert(typeof(η), c) * dispersion(p)
        end
        # EnergyShell represents 2π δ(ΔE): regularized Lorentzian 2η / (ΔE^2 + η^2) integrates to 2π!
        acc = acc * (2 * η / (ΔE * ΔE + η * η))
    end
    for pv in support.principal_values
        ΔE = zero(η)
        for (atom, c) in pv.energy
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + convert(typeof(η), c) * dispersion(p)
        end
        acc = acc * (ΔE / (ΔE * ΔE + η * η))
    end
    return acc
end

@inline function _coeff_for_du(::Type{ET}, cr::ComplexRationals) where {ET<:Real}
    return real(convert(Complex{ET}, cr))
end
@inline function _coeff_for_du(::Type{ET}, cr::ComplexRationals) where {ET<:Complex}
    return convert(ET, cr)
end

function _in_grid_domain(grid::MomentumGrid{1,T}, p)::Bool where {T}
    pts = grid.points
    x = p isa Tuple ? p[1] : p
    x1 = pts[1][1]
    xn = pts[end][1]
    tol = max(convert(T, 1e-12), convert(T, 1e-12) * abs(xn - x1))
    return (x1 - tol) <= x <= (xn + tol)
end

function _in_grid_domain(grid::MomentumGrid{D,T}, p)::Bool where {D,T}
    pts = grid.points
    for k in 1:D
        lo = minimum(pt -> pt[k], pts)
        hi = maximum(pt -> pt[k], pts)
        tol = max(convert(T, 1e-12), convert(T, 1e-12) * abs(hi - lo))
        pk = p[k]
        if pk < lo - tol || pk > hi + tol
            return false
        end
    end
    return true
end

function _all_term_momenta_in_grid(
    grid::MomentumGrid, support::FrequencySupport, poly::OccupationPolynomial, basis_moms
)::Bool
    for shell in support.shells
        for (atom, _) in shell.energy
            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
            _in_grid_domain(grid, p_a) || return false
        end
    end
    for pv in support.principal_values
        for (atom, _) in pv.energy
            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
            _in_grid_domain(grid, p_a) || return false
        end
    end
    for (mono, _) in poly
        for atom in mono
            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
            _in_grid_domain(grid, p_a) || return false
        end
    end
    return true
end

function _eval_collision_at_ext!(
    du::AbstractVector, u::AbstractVector, c::CompiledCollision{D,T}, params
) where {D,T}
    npts = length(c.grid)
    length(u) == npts && length(du) == npts ||
        throw(DimensionMismatch("state vector length must match MomentumGrid length $npts"))
    ET = eltype(du)
    fill!(du, zero(ET))
    pts = c.grid.points
    wts = c.grid.weights
    mf = c.measure_factor

    for term in c.terms
        pval = _eval_param_monomial(term.parameter, params)
        iszero(pval) && continue
        n_loops = term.n_basis - 1
        has_kin = !(
            isempty(term.kinematic) ||
            (length(term.kinematic) == 1 && isempty(first(first(term.kinematic))))
        )
        for ext_i in 1:npts
            p_ext = D == 1 ? pts[ext_i][1] : pts[ext_i]
            acc_ext = zero(ET)
            if n_loops == 0
                basis_moms = (p_ext,)
                _all_term_momenta_in_grid(c.grid, term.support, term.polynomial, basis_moms) ||
                    continue
                sup = _eval_energy_support(
                    term.support, c.dispersion, basis_moms, c.delta_width
                )
                kval = has_kin ? evaluate_kinematic_factor(term.kinematic, basis_moms) : one(ET)
                for (mono, coeff_cr) in term.polynomial
                    tval = pval * sup * kval * _coeff_for_du(ET, coeff_cr)
                    for atom in mono
                        p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
                        tval = tval * _eval_grid_occupation(c.grid, u, p_a)
                    end
                    acc_ext = acc_ext + tval
                end
            else
                for loop_tup in Iterators.product(ntuple(_ -> 1:npts, n_loops)...)
                    w_loop = one(T)
                    basis_moms = ntuple(term.n_basis) do slot
                        if slot == term.ext_idx
                            p_ext
                        else
                            lslot = slot < term.ext_idx ? slot : slot - 1
                            idx = loop_tup[lslot]
                            D == 1 ? pts[idx][1] : pts[idx]
                        end
                    end
                    _all_term_momenta_in_grid(
                        c.grid, term.support, term.polynomial, basis_moms
                    ) || continue
                    for idx in loop_tup
                        w_loop *= wts[idx] * mf
                    end
                    sup = _eval_energy_support(
                        term.support, c.dispersion, basis_moms, c.delta_width
                    )
                    kval = has_kin ? evaluate_kinematic_factor(term.kinematic, basis_moms) : one(ET)
                    for (mono, coeff_cr) in term.polynomial
                        tval = w_loop * pval * sup * kval * _coeff_for_du(ET, coeff_cr)
                        for atom in mono
                            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
                            tval = tval * _eval_grid_occupation(c.grid, u, p_a)
                        end
                        acc_ext = acc_ext + tval
                    end
                end
            end
            du[ext_i] = du[ext_i] + acc_ext
        end
    end
    return du
end

# SciML ODE in-place RHS: `(du, u, p, t)`
function (c::CompiledCollision)(du::AbstractVector, u::AbstractVector, p, _t)
    return _eval_collision_at_ext!(du, u, c, p)
end

# Out-of-place AD-safe evaluation: `(u, p)`
function (c::CompiledCollision)(u::AbstractVector, p=c.default_params)
    # Infer promoted output element type (supports ForwardDiff.Dual in u OR p!)
    ET = eltype(u)
    if p isa NamedTuple
        for v in values(p)
            v isa Number && (ET = promote_type(ET, typeof(v)))
        end
    elseif p isa AbstractDict
        for v in values(p)
            v isa Number && (ET = promote_type(ET, typeof(v)))
        end
    end
    du = Vector{ET}(undef, length(u))
    return _eval_collision_at_ext!(du, u, c, p)
end

#########################
#  `emit_code`: Pure-String Julia Code Emitter
#########################

"""
    emit_code(expr; lang=:julia) -> String

Emit clean, self-contained standalone Julia source code evaluating a `CompiledPlan`
or momentum-space `DiagramExpr{MomentumRep, SelfEnergyRole}`.
"""
function emit_code(plan::CompiledPlan; lang::Symbol=:julia)::String
    lang === :julia || throw(
        ArgumentError("unsupported emit_code language :$lang; only :julia is supported")
    )
    io = IOBuffer()
    args = vcat(plan.ext_vars, plan.loop_vars, plan.param_vars)
    arg_str = join(string.(args), ", ")
    println(io, "function eval_self_energy(G, ", arg_str, ")")
    println(io, "    # Auto-generated by KeldyshContraction.emit_code")
    println(io, "    val_R = 0.0 + 0.0im")
    println(io, "    val_A = 0.0 + 0.0im")
    println(io, "    val_K = 0.0 + 0.0im")
    basis_syms = vcat(plan.ext_vars, plan.loop_vars)
    n_ext = length(plan.ext_vars)
    multi_fam = length(plan.families) > 1
    for (ti, term) in enumerate(plan.terms)
        cparts = String[]
        for ct in term.coeff_terms
            s = string(ExactCoefficients.scalar_value(ComplexF64, ct.scalar))
            factors = String["($s)"]
            for (pidx, pow) in ct.param_powers
                pname = string(plan.param_vars[pidx])
                push!(factors, pow == 1 ? pname : "($pname^$pow)")
            end
            push!(cparts, join(factors, " * "))
        end
        c_expr = isempty(cparts) ? "0.0" : join(cparts, " + ")
        efactors = String["($c_expr)"]
        term_loops = term.n_basis - n_ext
        if plan.include_measure && term_loops > 0
            push!(efactors, "((2 * pi)^(-$(term_loops * plan.spatial_dim)))")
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
            if multi_fam
                fname = string(plan.families[eop.family_idx].name)
                push!(efactors, "G(:$(eop.component), :$fname, $m_expr)")
            else
                push!(efactors, "G.$(eop.component)($m_expr)")
            end
        end
        target_acc =
            term.component === :R ? "val_R" : (term.component === :A ? "val_A" : "val_K")
        println(io, "    t$ti = ", join(efactors, " * "))
        println(io, "    $target_acc += t$ti")
    end
    if plan.selected_component === :R
        println(io, "    return val_R")
    elseif plan.selected_component === :A
        println(io, "    return val_A")
    elseif plan.selected_component === :K
        println(io, "    return val_K")
    else
        println(io, "    return (; R=val_R, A=val_A, K=val_K)")
    end
    println(io, "end")
    return String(take!(io))
end

function emit_code(Σ::DiagramExpr{MomentumRep,SelfEnergyRole}; lang::Symbol=:julia)::String
    dummy = (R=identity, A=identity, K=identity)
    return emit_code(compile(Σ; G=dummy); lang=lang)
end

#########################
#  Tier 3: `compile_contour` (1-Time HF + 2-Time Smooth ContourBlock Self-Energy)
#########################

struct _ContourHFDiagram
    n_self_loops::Int
    coeff_terms::Vector{CompiledCoeffTerm}
    is_fermion::Bool
end

struct _ContourTwoTimeDiagram
    n_forward::Int    # edges from site s_out -> s_in
    n_backward::Int   # edges from site s_in -> s_out
    coeff_terms::Vector{CompiledCoeffTerm}
end

"""
    CompiledContourSelfEnergy

Concrete compiled two-time contour self-energy evaluator splitting singular 1-time
Hartree-Fock potentials `Σ^HF(t)` from smooth 2-time correlation self-energies
`Σ^corr(z, z')` (as a [`ContourBlock`](@ref)).

Callable as:
- Out-of-place: `(hf, corr) = Σ_fn(G::ContourBlock; params=...)`
- In-place: `Σ_fn!(out_hf, out_corr::ContourBlock, G::ContourBlock; params=...)`
"""
struct CompiledContourSelfEnergy{C<:AbstractContour,T<:Real,P}
    grid::ContourGrid{C,T}
    hf_diagrams::Vector{_ContourHFDiagram}
    corr_diagrams::Vector{_ContourTwoTimeDiagram}
    param_vars::Vector{Symbol}
    default_params::P
end

function _extract_compiled_coeff_terms(
    w::WeightExpr, param_index::Dict{Symbol,Int}, scale::ExactNum
)::Vector{CompiledCoeffTerm}
    out = CompiledCoeffTerm[]
    for (_fk, c) in w.terms
        scaled = c * scale
        for mono in ExactCoefficients.poly_terms(scaled)
            vars = ExactCoefficients.variables(mono)
            pp = Tuple{Int,Int}[]
            prod_vars = one(ExactNum)
            for v in vars
                e = ExactCoefficients.max_exponent(mono, v)
                isone(denominator(e)) || throw(
                    ArgumentError(
                        "compile_contour requires integer parameter powers, got $e"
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

"""
    compile_contour(Σ::DiagramExpr{Rep, SelfEnergyRole}, grid::ContourGrid; params=NamedTuple()) -> CompiledContourSelfEnergy

Compile a symbolic self-energy `DiagramExpr` into a two-time contour evaluator on `grid`
(supporting both [`KeldyshContour`](@ref) and [`KonstantinovPerelContour`](@ref)).

Automatically splits singular 1-time Hartree-Fock tadpole diagrams (`Σ^HF(t) δ_C(z, z')`)
from smooth 2-time correlation diagrams (e.g. 2nd-Born sunset `Σ^corr(z, z')`), returning a
callable `Σ_fn(G; params=...) -> (; hf, corr)` ready for Kadanoff-Baym time-stepping.
"""
function compile(
    Σ::DiagramExpr{Rep,SelfEnergyRole}, grid::ContourGrid{C,T}; params::P=NamedTuple()
) where {Rep<:AbstractDiagramRep,C<:AbstractContour,T<:Real,P}
    # Convert to exact ContourPM (+, -) basis via change_basis so all RAK/LO/AsymmetricRAK
    # weights are combined deterministically with zero guesswork!
    Σ_pm = change_basis(Σ, ContourPM())

    param_syms = Symbol[]
    param_index = Dict{Symbol,Int}()
    for (_k, w) in Σ_pm.terms
        for (_fk, c) in w.terms
            for v in ExactCoefficients.variables(c)
                s = Symbol(string(v))
                if !haskey(param_index, s)
                    push!(param_syms, s)
                    param_index[s] = length(param_syms)
                end
            end
        end
    end
    sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
    end

    # Sum exact contour weights deterministically by (n_self_loops, is_ferm) for 1-site HF
    # and by (n_forward, n_backward) for 2-site smooth correlation self-energies.
    hf_weights = Dict{Tuple{Int,Bool},WeightExpr}()
    corr_weights = Dict{Tuple{Int,Int},WeightExpr}()

    for (key, w) in Σ_pm.terms
        iszero(w) && continue
        g = key.graph
        length(g.legs) == 2 || continue
        comp = _two_point_component(g, SelfEnergyRole)
        s_out = g.legs[1].site
        s_in = g.legs[2].site
        is_ferm = is_fermionic(g.legs[1].field.family)

        if Int(g.n_sites) == 1 && s_out == s_in
            # 1-site HF tadpole: read from Σ^T (`(+, +)` contour component)
            comp === :T || continue
            n_loops = length(g.edges)
            # In ContourPM, each equal-time G^T(t, t) = G^<(t, t) for normal-ordered density:
            # G^<(t, t) = i ξ n(t), so n_loops factors of G^< already equal (i ξ)^n_loops * n^n_loops.
            # Keep exact contour weight directly on (G^<)^n_loops!
            hk = (n_loops, is_ferm)
            hf_weights[hk] = get(hf_weights, hk, zero(WeightExpr)) + w
        elseif Int(g.n_sites) == 2 && s_out != s_in
            # 2-site correlation self-energy: read exact contour weight from Σ^< (`(+, -)` legs)!
            # In Σ^<(t_1, t_2) (s_out on +, s_in on -):
            # - forward edge (s_out -> s_in) is G^<(t_1, t_2)
            # - backward edge (s_in -> s_out) is G^>(t_2, t_1)
            comp === :lesser || continue
            nf = 0
            nb = 0
            for e in g.edges
                if e.src_site == s_out && e.dst_site == s_in
                    nf += 1
                elseif e.src_site == s_in && e.dst_site == s_out
                    nb += 1
                else
                    throw(
                        ArgumentError(
                            "compile(::DiagramExpr, ::ContourGrid) does not support 2-site self-loop mixed diagrams"
                        ),
                    )
                end
            end
            # In ContourPM, contravariant Σ_pm = τ_3 Σ_Langreth τ_3 (τ_3 = diag(+1, -1)),
            # so the (+, -) component equals -Σ^< (whereas diagonal (+, +) is +Σ^T).
            # Negate w to obtain the exact Langreth correlation self-energy Σ^<(t_1, t_2)
            # with causal Im Σ^R(ω) <= 0!
            ck = (nf, nb)
            corr_weights[ck] = get(corr_weights, ck, zero(WeightExpr)) - w
        elseif Int(g.n_sites) > 2
            throw(
                ArgumentError(
                    "compile(::DiagramExpr, ::ContourGrid) currently supports 1-site Hartree-Fock and 2-site local correlation diagrams; got $(g.n_sites) sites",
                ),
            )
        end
    end

    hf_list = _ContourHFDiagram[]
    for hk in sort!(collect(keys(hf_weights)))
        w = hf_weights[hk]
        iszero(w) && continue
        cterms = _extract_compiled_coeff_terms(w, param_index, one(ExactNum))
        push!(hf_list, _ContourHFDiagram(hk[1], cterms, hk[2]))
    end

    corr_list = _ContourTwoTimeDiagram[]
    for ck in sort!(collect(keys(corr_weights)))
        w = corr_weights[ck]
        iszero(w) && continue
        cterms = _extract_compiled_coeff_terms(w, param_index, one(ExactNum))
        push!(corr_list, _ContourTwoTimeDiagram(ck[1], ck[2], cterms))
    end

    return CompiledContourSelfEnergy{C,T,P}(grid, hf_list, corr_list, param_syms, params)
end

function compile_contour(
    Σ::DiagramExpr{Rep,SelfEnergyRole}, grid::ContourGrid{C,T}; params::P=NamedTuple()
) where {Rep<:AbstractDiagramRep,C<:AbstractContour,T<:Real,P}
    return compile(Σ, grid; params=params)
end

function _eval_contour_self_energy!(
    hf::AbstractVector,
    out_corr::ContourBlock{C,S},
    fn::CompiledContourSelfEnergy{C,T},
    G::ContourBlock{C,S},
    params,
) where {C<:AbstractContour,T<:Real,S<:Statistics}
    pvals = if isempty(fn.param_vars)
        Float64[]
    else
        [_lookup_param(params, s) for s in fn.param_vars]
    end
    CT = eltype(hf)
    nt = length(fn.grid.times)

    # 1. Singular 1-time Hartree-Fock vector Σ^HF(t_i) = Σ c_hf * (G^<(t_i, t_i))^n_loops
    fill!(hf, zero(CT))
    GL = G.storage.lesser
    GG = G.storage.greater
    for d in fn.hf_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for i in 1:nt
            hf[i] += cval * (GL[i, i]^d.n_self_loops)
        end
    end

    # 2. Smooth 2-time correlation self-energy ContourBlock
    ΣL = out_corr.storage.lesser
    ΣG = out_corr.storage.greater
    ΣR = out_corr.storage.retarded
    ΣA = out_corr.storage.advanced
    fill!(ΣL, zero(CT))
    fill!(ΣG, zero(CT))
    fill!(ΣR, zero(CT))
    fill!(ΣA, zero(CT))
    for d in fn.corr_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for j in 1:nt, i in 1:nt
            ΣL[i, j] += cval * (GL[i, j]^d.n_forward) * (GG[j, i]^d.n_backward)
            ΣG[i, j] += cval * (GG[i, j]^d.n_forward) * (GL[j, i]^d.n_backward)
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

    if C <: KonstantinovPerelContour
        nτ = length(fn.grid.taus)
        GM = G.storage.matsubara
        Grm = G.storage.right_mixing
        Glm = G.storage.left_mixing
        ΣM = out_corr.storage.matsubara
        Σrm = out_corr.storage.right_mixing
        Σlm = out_corr.storage.left_mixing
        fill!(ΣM, zero(CT))
        fill!(Σrm, zero(CT))
        fill!(Σlm, zero(CT))
        ξ = S === Fermion ? -one(CT) : one(CT)
        jump = GM[1, 1] - ξ * GM[nτ, 1]
        for d in fn.corr_diagrams
            cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
            # Stefanucci-van Leeuwen convention: G^M = -i G_C, Σ^M = -i Σ_C
            # => Σ^M = c_C * i^(nf + nb - 1) * (G^M)^nf * (G^M)^nb (exact KMS!).
            m_phase = im^(d.n_forward + d.n_backward - 1)
            cval_m = cval * m_phase
            @inbounds for j in 1:nτ, i in 1:nτ
                g_fwd = GM[i, j]
                # Exact Matsubara discontinuity G^M(0^-) = G^M(0^+) - jump on diagonal τ_i = τ_j
                # (for canonical unit-weight G, jump = -1 => G^M(0^-) = G^M(0^+) + 1)
                # so Σ^M[i, i] = Σ^M(0^+) obeys exact KMS Σ^M(0^+) = -i Σ^>(0, 0).
                g_bwd = i == j ? (GM[i, i] - jump) : GM[j, i]
                ΣM[i, j] += cval_m * (g_fwd^d.n_forward) * (g_bwd^d.n_backward)
            end
            @inbounds for k in 1:nτ, i in 1:nt
                Σrm[i, k] += cval * (Grm[i, k]^d.n_forward) * (Glm[k, i]^d.n_backward)
                Σlm[k, i] += cval * (Glm[k, i]^d.n_forward) * (Grm[i, k]^d.n_backward)
            end
        end
    end
    return (; hf, corr=out_corr)
end

function _eval_contour_self_energy(
    fn::CompiledContourSelfEnergy{C,T}, G::ContourBlock{C,S}, params
) where {C<:AbstractContour,T<:Real,S<:Statistics}
    ET = eltype(G.storage.retarded)
    CT = Complex{float(real(ET))}
    nt = length(fn.grid.times)
    hf = Vector{CT}(undef, nt)
    out_corr = if C <: KonstantinovPerelContour
        nτ = length(fn.grid.taus)
        ContourBlock(
            G.contour,
            S;
            retarded=Matrix{CT}(undef, nt, nt),
            advanced=Matrix{CT}(undef, nt, nt),
            lesser=Matrix{CT}(undef, nt, nt),
            greater=Matrix{CT}(undef, nt, nt),
            matsubara=Matrix{CT}(undef, nτ, nτ),
            right_mixing=Matrix{CT}(undef, nt, nτ),
            left_mixing=Matrix{CT}(undef, nτ, nt),
        )
    else
        ContourBlock(
            G.contour,
            S;
            retarded=Matrix{CT}(undef, nt, nt),
            advanced=Matrix{CT}(undef, nt, nt),
            lesser=Matrix{CT}(undef, nt, nt),
            greater=Matrix{CT}(undef, nt, nt),
        )
    end
    return _eval_contour_self_energy!(hf, out_corr, fn, G, params)
end

function (fn::CompiledContourSelfEnergy)(G::ContourBlock; params=fn.default_params)
    return _eval_contour_self_energy(fn, G, params)
end
function (fn::CompiledContourSelfEnergy)(
    out_hf::AbstractVector,
    out_corr::ContourBlock,
    G::ContourBlock;
    params=fn.default_params,
)
    return _eval_contour_self_energy!(out_hf, out_corr, fn, G, params)
end
