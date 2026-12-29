# Layer 4: Two-Tier Numerical Compilation (`CompiledPlan`, `CompiledCollision`,
# `CompiledLinearizedCollision`, `CompiledContourSelfEnergy`, `compile`, `compile_contour`,
# `emit_code`, and safety-guarded `evaluate(::DiagramExpr, ...)`).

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

function evaluate(d::DiagramExpr{CoordinateRep}, args...; kwargs...)
    return throw(
        ArgumentError(
            "evaluate(::DiagramExpr{CoordinateRep}, ...) requires Fourier transform first (`fourier_transform(d)`) or `compile_contour(d, grid)`",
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
    compile(Σ::DiagramExpr{MomentumRep, SelfEnergyRole}; G, component=:all, backend=:plan, spatial_dim=1, include_measure=false) -> CompiledPlan

Compile a momentum-space self-energy `DiagramExpr` into a concrete, AD-safe [`CompiledPlan`](@ref).
"""
function compile(
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    G,
    component::Symbol=:all,
    backend::Symbol=:plan,
    spatial_dim::Int=1,
    include_measure::Bool=false,
)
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

    norm = Σ.contour.norm
    btag = Σ.contour.basis_tag
    compiled_terms = CompiledTermOp[]

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = _two_point_component(g, SelfEnergyRole)
        if component !== :all && comp !== component
            continue
        end
        ext_scale = _ext_self_energy_scale(norm, comp)
        edge_ops = CompiledEdgeOp[]
        edge_scale = one(ExactNum)
        for (i, e) in enumerate(g.edges)
            ecomp = e.spec.component
            edge_scale = edge_scale * _edge_basis_scale(norm, ecomp)
            mom = flow.edge_flows[i].spatial
            coeffs = Rational{Int}[Rational{Int}(mom[j]) for j in 1:length(mom)]
            push!(
                edge_ops,
                CompiledEdgeOp(
                    fam_index[e.src_field.family], ecomp, coeffs, e.spec.is_static
                ),
            )
        end

        cterms = CompiledCoeffTerm[]
        for (_fk, c) in w.terms
            scaled = c * ext_scale * edge_scale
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
        push!(
            compiled_terms,
            CompiledTermOp(
                comp,
                edge_ops,
                cterms,
                MomentumPolynomial(MomentumMonomial(), one(ComplexRationals)),
                length(flow.basis),
            ),
        )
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
@inline function _lookup_param(params::AbstractDict, sym::Symbol)
    return params[sym]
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

function _eval_compiled_plan(plan::CompiledPlan, loop_vals, ext_vals, params)
    param_vals = isempty(plan.param_vars) ? Float64[] : _eval_param_values(plan, params)

    # Determine concrete AD-safe promotion scalar type
    T_base = Float64
    for v in ext_vals
        T_base = promote_type(T_base, eltype(v))
    end
    for v in loop_vals
        T_base = promote_type(T_base, eltype(v))
    end
    for v in param_vals
        T_base = promote_type(T_base, typeof(v))
    end
    CT = Complex{real(T_base)}

    measure = if plan.include_measure && !isempty(plan.loop_vars)
        inv((2 * convert(real(T_base), pi))^(length(plan.loop_vars) * plan.spatial_dim))
    else
        one(real(T_base))
    end

    val_R = zero(CT)
    val_A = zero(CT)
    val_K = zero(CT)
    have_R = false
    have_A = false
    have_K = false

    n_ext = length(ext_vals)
    for term in plan.terms
        basis_vals = Vector{Any}(undef, term.n_basis)
        for i in 1:n_ext
            basis_vals[i] = ext_vals[i]
        end
        for i in 1:(term.n_basis - n_ext)
            basis_vals[n_ext + i] = loop_vals[i]
        end

        cval = _eval_coeff_terms(term.coeff_terms, param_vals, CT)
        iszero(cval) && continue
        prod_val = cval * measure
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
#  Tier 2: `CompiledCollision` & `CompiledLinearizedCollision` (SciML ODE-Ready)
#########################

struct _CompiledCollisionTerm{S<:Statistics}
    parameter::ParameterMonomial
    n_basis::Int
    ext_idx::Int
    polynomial::OccupationPolynomial{ComplexRationals,S}
    support::FrequencySupport{S}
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
    measure_factor::Real=1,
) where {C<:Number,S<:Statistics,D,T<:Real,FDisp,P}
    backend === :plan || throw(
        ArgumentError("unsupported compile backend :$backend; supported backend is :plan"),
    )
    compiled = _CompiledCollisionTerm{S}[]
    for (sec, poly) in K.terms
        basis = momentum_basis(sec)
        ext_idx = _external_basis_index(basis, external_wigner_momentum(sec))
        # Convert polynomial coefficients to ComplexRationals for uniform concrete storage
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
            ),
        )
    end
    return CompiledCollision{D,T,S,FDisp,P}(
        grid, dispersion, compiled, params, convert(T, width), convert(T, measure_factor)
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

function _nearest_grid_index(grid::MomentumGrid{D,T}, p) where {D,T}
    pts = grid.points
    best_i = 1
    best_d = typemax(Float64)
    @inbounds for i in eachindex(pts)
        d = 0.0
        pt = pts[i]
        for k in 1:D
            pk = D == 1 && !(p isa Tuple) ? Float64(p) : Float64(p[k])
            diff = pk - Float64(pt[k])
            d += diff * diff
        end
        if d < best_d
            best_d = d
            best_i = i
        end
    end
    return best_i
end

function _eval_energy_support(support::FrequencySupport, dispersion, basis_moms, η::Real)
    acc = one(η)
    for shell in support.shells
        ΔE = zero(η)
        for (atom, c) in shell.energy
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + convert(typeof(η), c) * dispersion(p)
        end
        # Regularized energy-conserving delta: δ_η(ΔE) = (1/π) η / (ΔE^2 + η^2)
        acc = acc * (η / (convert(typeof(η), pi) * (ΔE * ΔE + η * η)))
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

function _eval_collision_at_ext!(
    du::AbstractVector, u::AbstractVector, c::CompiledCollision{D,T}, params
) where {D,T}
    npts = length(c.grid)
    length(u) == npts && length(du) == npts ||
        throw(DimensionMismatch("state vector length must match MomentumGrid length $npts"))
    fill!(du, zero(eltype(du)))
    pts = c.grid.points
    wts = c.grid.weights
    mf = c.measure_factor

    for term in c.terms
        pval = _eval_param_monomial(term.parameter, params)
        iszero(pval) && continue
        n_loops = term.n_basis - 1
        for ext_i in 1:npts
            p_ext = D == 1 ? pts[ext_i][1] : pts[ext_i]
            acc_ext = zero(eltype(du))
            if n_loops == 0
                basis_moms = (p_ext,)
                sup = _eval_energy_support(
                    term.support, c.dispersion, basis_moms, c.delta_width
                )
                for (mono, coeff_cr) in term.polynomial
                    tval = pval * sup * real(convert(Complex{eltype(du)}, coeff_cr))
                    for atom in mono
                        p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
                        idx = _nearest_grid_index(c.grid, p_a)
                        tval = tval * u[idx]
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
                    for idx in loop_tup
                        w_loop *= wts[idx] * mf
                    end
                    sup = _eval_energy_support(
                        term.support, c.dispersion, basis_moms, c.delta_width
                    )
                    for (mono, coeff_cr) in term.polynomial
                        tval =
                            w_loop *
                            pval *
                            sup *
                            real(convert(Complex{eltype(du)}, coeff_cr))
                        for atom in mono
                            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
                            idx = _nearest_grid_index(c.grid, p_a)
                            tval = tval * u[idx]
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

Emit clean, self-contained standalone Julia source code evaluating a [`CompiledPlan`](@ref)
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
    for (ti, term) in enumerate(plan.terms)
        # Emit coefficient expression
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
            push!(efactors, "G.$(eop.component)($m_expr)")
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
function compile_contour(
    Σ::DiagramExpr{Rep,SelfEnergyRole}, grid::ContourGrid{C,T}; params::P=NamedTuple()
) where {Rep<:AbstractDiagramRep,C<:AbstractContour,T<:Real,P}
    param_syms = Symbol[]
    param_index = Dict{Symbol,Int}()
    for (_k, w) in Σ.terms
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

    # Deduplicate by topology using the physical retarded / contour sector so each
    # local HF tadpole and 2-site correlation skeleton enters once with its exact factor.
    hf_list = _ContourHFDiagram[]
    corr_list = _ContourTwoTimeDiagram[]
    seen_hf = Set{Int}()
    seen_corr = Set{Tuple{Int,Int}}()

    norm = Σ.contour.norm
    btag = Σ.contour.basis_tag
    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        length(g.legs) == 2 || continue
        comp = _two_point_component(g, SelfEnergyRole)
        # Use retarded component to determine each distinct local HF or 2-time correlation diagram
        comp === :R || continue
        s_out = g.legs[1].site
        s_in = g.legs[2].site
        is_ferm = is_fermionic(g.legs[1].field.family)

        if s_out == s_in && Int(g.n_sites) == 1
            n_loops = length(g.edges)
            if !(n_loops in seen_hf)
                push!(seen_hf, n_loops)
                cterms = _extract_compiled_coeff_terms(w, param_index, norm.gr_scale)
                push!(hf_list, _ContourHFDiagram(n_loops, cterms, is_ferm))
            end
        elseif s_out != s_in && Int(g.n_sites) == 2
            nf = 0
            nb = 0
            for e in g.edges
                if e.src_site == s_out && e.dst_site == s_in
                    nf += 1
                elseif e.src_site == s_in && e.dst_site == s_out
                    nb += 1
                end
            end
            sig = (nf, nb)
            if !(sig in seen_corr) && (nf + nb == length(g.edges))
                push!(seen_corr, sig)
                # Normalize RAK-basis sunset weight back to contour-basis weight:
                # For 2nd-Born g^2 sunset, Σ^≷(z1, z2) = c_corr * G^≷(z1, z2)^nf * G^≶(z2, z1)^nb
                cterms = _extract_compiled_coeff_terms(w, param_index, norm.gr_scale)
                push!(corr_list, _ContourTwoTimeDiagram(nf, nb, cterms))
            end
        end
    end

    return CompiledContourSelfEnergy{C,T,P}(grid, hf_list, corr_list, param_syms, params)
end

function _eval_contour_self_energy(
    fn::CompiledContourSelfEnergy{C,T}, G::ContourBlock{C,S}, params
) where {C<:AbstractContour,T<:Real,S<:Statistics}
    pvals = if isempty(fn.param_vars)
        Float64[]
    else
        [_lookup_param(params, s) for s in fn.param_vars]
    end
    ET = eltype(G.storage.retarded)
    CT = Complex{float(real(ET))}
    nt = length(fn.grid.times)
    ξ = kms_statistics_sign(S)

    # 1. Singular 1-time Hartree-Fock vector Σ^HF(t_i)
    hf = zeros(CT, nt)
    GL = G.storage.lesser
    GG = G.storage.greater
    for d in fn.hf_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for i in 1:nt
            dens = (-im * ξ) * GL[i, i]
            hf[i] += cval * (dens^d.n_self_loops)
        end
    end

    # 2. Smooth 2-time correlation self-energy ContourBlock
    ΣL = zeros(CT, nt, nt)
    ΣG = zeros(CT, nt, nt)
    for d in fn.corr_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for j in 1:nt, i in 1:nt
            ΣL[i, j] += cval * (GL[i, j]^d.n_forward) * (GG[j, i]^d.n_backward)
            ΣG[i, j] += cval * (GG[i, j]^d.n_forward) * (GL[j, i]^d.n_backward)
        end
    end
    ΣR = zeros(CT, nt, nt)
    ΣA = zeros(CT, nt, nt)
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
        ΣM = zeros(CT, nτ, nτ)
        Σrm = zeros(CT, nt, nτ)
        Σlm = zeros(CT, nτ, nt)
        for d in fn.corr_diagrams
            cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
            @inbounds for j in 1:nτ, i in 1:nτ
                ΣM[i, j] += cval * (GM[i, j]^d.n_forward) * (GM[j, i]^d.n_backward)
            end
            @inbounds for k in 1:nτ, i in 1:nt
                Σrm[i, k] += cval * (Grm[i, k]^d.n_forward) * (Glm[k, i]^d.n_backward)
                Σlm[k, i] += cval * (Glm[k, i]^d.n_forward) * (Grm[i, k]^d.n_backward)
            end
        end
        corr = ContourBlock(
            G.contour,
            S;
            retarded=ΣR,
            advanced=ΣA,
            lesser=ΣL,
            greater=ΣG,
            matsubara=ΣM,
            right_mixing=Σrm,
            left_mixing=Σlm,
        )
        return (; hf, corr)
    else
        corr = ContourBlock(G.contour, S; retarded=ΣR, advanced=ΣA, lesser=ΣL, greater=ΣG)
        return (; hf, corr)
    end
end

function (fn::CompiledContourSelfEnergy)(G::ContourBlock; params=fn.default_params)
    return _eval_contour_self_energy(fn, G, params)
end
