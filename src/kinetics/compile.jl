# Layer 4: Three-Tier Numerical Compilation (`CompiledPlan`, `CompiledCollision`,
# `CompiledContourSelfEnergy`, `compile`, `emit_code`, and safety-guarded
# `evaluate(::DiagramExpr, ...)`).

#########################
#  Safety Guard: Propagator-less `evaluate(::DiagramExpr, momenta)`
#########################

"""
    evaluate(d::DiagramExpr{MomentumRep}, momenta; G, params=NamedTuple())
    evaluate(d::DiagramExpr{WignerRep{O}}, momenta; G, params=NamedTuple())

Evaluate a momentum-space or Wigner-space [`DiagramExpr`](@ref) at numeric `momenta` using
explicit propagator evaluators `G` (a callable `(comp::Symbol, family, p) -> val` or a
`NamedTuple` `(R=..., A=..., K=...)`).

For `WignerRep{1}` and `WignerRep{2}`, passing a `WignerJet`-returning evaluator `G`
performs genuine Moyal star (`moyal_star`) gradient expansion across site-separated edges.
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
            "evaluate(::DiagramExpr{CoordinateRep}, ...) requires Fourier transform first (`fourier_transform(d)`) or `compile(d, grid)`",
        ),
    )
end

#########################
#  Tier 1: `CompiledPlan` for `DiagramExpr{MomentumRep|WignerRep{O}, Role}`
#########################

"""Compiled single propagator edge evaluation instruction."""
struct CompiledEdgeOp
    family_idx::Int
    component::Symbol
    mom_coeffs::Vector{Rational{Int}}
    is_static::Bool
    site_pair::Tuple{UInt16,UInt16}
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

Concrete, AD-safe, Integrals.jl-ready compiled evaluator for a momentum-space or
Wigner-space `DiagramExpr` (any diagram role).

Callable in two forms:
- Positional (`Integrals.jl`-ready): `plan(u::AbstractVector, p)` where `u` holds loop
  momenta and `p` is a `NamedTuple`/`Dict`/`AbstractVector` providing external momenta and
  coupling parameters.
- Interactive keyword: `plan(; k=..., q=..., g=...)`.

Inspect variable names via `ext_vars(plan)`, `loop_vars(plan)`, and `param_vars(plan)`.
"""
struct CompiledPlan{GF,SD,SC,O,SMode}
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

const _VALID_COMPILE_COMPONENTS = (
    :all, :R, :A, :K, :T, :Ttilde, :lesser, :greater, :M, :rm, :lm
)

"""
    compile(d::DiagramExpr{MomentumRep, Role}; G, component=:all, spatial_dim=1, include_measure=false) -> CompiledPlan
    compile(d::DiagramExpr{WignerRep{O}, Role}; G, component=:all, spatial_dim=1, include_measure=false) -> CompiledPlan

Compile a momentum-space or Wigner-space `DiagramExpr` (any diagram role) into a concrete,
AD-safe `CompiledPlan`.

For `WignerRep{1}` and `WignerRep{2}`, edges connecting distinct site pairs are combined via
[`moyal_star`](@ref) when `G` returns [`WignerJet`](@ref) values, preserving genuine
first- and second-order gradient expansion terms.
"""
function compile(
    Σ::DiagramExpr{WignerRep{O},Role};
    G,
    component::Symbol=:all,
    backend::Symbol=:plan,
    spatial_dim::Int=1,
    include_measure::Bool=false,
) where {O,Role<:AbstractDiagramRole}
    return _compile_diagram_plan(
        Σ, Val(O), G, component, backend, spatial_dim, include_measure
    )
end

function compile(
    Σ::DiagramExpr{MomentumRep,Role};
    G,
    component::Symbol=:all,
    backend::Symbol=:plan,
    spatial_dim::Int=1,
    include_measure::Bool=false,
) where {Role<:AbstractDiagramRole}
    return _compile_diagram_plan(
        Σ, Val(0), G, component, backend, spatial_dim, include_measure
    )
end

function _compile_diagram_plan(
    Σ::DiagramExpr{Rep,Role},
    ::Val{O},
    G,
    component::Symbol,
    backend::Symbol,
    spatial_dim::Int,
    include_measure::Bool,
) where {Rep<:AbstractDiagramRep,Role<:AbstractDiagramRole,O}
    backend === :plan || throw(
        ArgumentError("unsupported compile backend :$backend; supported backend is :plan"),
    )
    spatial_dim >= 1 || throw(ArgumentError("spatial_dim must be >= 1"))
    component in _VALID_COMPILE_COMPONENTS || throw(
        ArgumentError(
            "component must be one of $(_VALID_COMPILE_COMPONENTS), got :$component"
        ),
    )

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

    compiled_terms = CompiledTermOp[]
    is_two_point_role = (Role <: SelfEnergyRole || Role <: PropagatorRole)
    has_non_rak_comp = false

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        comp = if length(g.legs) == 2 && is_two_point_role
            _two_point_component(g, Role)
        else
            :all
        end
        if component !== :all && comp !== component
            continue
        end
        if !(comp === :R || comp === :A || comp === :K)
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
        for (i, e) in enumerate(g.edges)
            ecomp = e.spec.component
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, ecomp)
            mom = flow.edge_flows[i].spatial
            coeffs = Rational{Int}[Rational{Int}(mom[j]) for j in 1:length(mom)]
            spair = minmax(e.src_site, e.dst_site)
            push!(
                edge_ops,
                CompiledEdgeOp(
                    fam_index[e.src_field.family], ecomp, coeffs, e.spec.is_static, spair
                ),
            )
        end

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

    scalar_mode = (component !== :all) || !is_two_point_role || has_non_rak_comp
    g_eval = _wrap_propagator_eval(G)
    return CompiledPlan{typeof(g_eval),spatial_dim,component,O,scalar_mode}(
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

@inline function _eval_coeff_terms(
    cterms::Vector{CompiledCoeffTerm}, param_vals::AbstractVector, ::Type{T}
) where {T<:Number}
    acc = zero(T)
    @inbounds for ct in cterms
        v = _eval_coeff(T, ct.scalar)
        for (pidx, pow) in ct.param_powers
            v = v * (param_vals[pidx]^pow)
        end
        acc = acc + v
    end
    return acc
end

@inline function _basis_val_at(ext_vals, loop_vals, n_ext::Int, i::Int)
    return i <= n_ext ? ext_vals[i] : loop_vals[i - n_ext]
end

function _eval_linear_combo_split(
    coeffs::Vector{Rational{Int}}, ext_vals, loop_vals, n_ext::Int
)
    acc = coeffs[1] * _basis_val_at(ext_vals, loop_vals, n_ext, 1)
    @inbounds for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = acc + c * _basis_val_at(ext_vals, loop_vals, n_ext, i)
    end
    return acc
end

function _eval_linear_combo(coeffs::Vector{Rational{Int}}, basis_vals)
    acc = coeffs[1] * basis_vals[1]
    @inbounds for i in 2:length(coeffs)
        c = coeffs[i]
        iszero(c) && continue
        acc = acc + c * basis_vals[i]
    end
    return acc
end

@inline function _is_trivial_kinematic(k::MomentumPolynomial)::Bool
    return isempty(k) || (length(k) == 1 && isempty(first(first(k))))
end

@inline _nested_scalar_type(::Type{T}) where {T<:Number} = T
@inline _nested_scalar_type(::Type{T}) where {T<:Tuple} = promote_type(fieldtypes(T)...)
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

@inline function _combine_wigner_edges(
    edges::Vector{CompiledEdgeOp},
    plan::CompiledPlan{GF,SD,SC,O},
    ext_vals,
    loop_vals,
    n_ext::Int,
    prefactor,
) where {GF,SD,SC,O}
    if O == 0 || isempty(edges)
        prod_val = prefactor
        @inbounds for eop in edges
            p_edge = _eval_linear_combo_split(eop.mom_coeffs, ext_vals, loop_vals, n_ext)
            gval = plan.propagator_eval(
                eop.component, plan.families[eop.family_idx], p_edge
            )
            prod_val = prod_val * gval
        end
        return prod_val
    end

    # Genuine WignerRep{1|2} gradient expansion:
    # 1. Each edge's momentum derivatives are pulled back via the chain rule
    #    ∂_{p_ext} G(p_e) = (∂p_e / ∂p_ext) G'(p_e) using `eop.mom_coeffs[1]`.
    # 2. Edges sharing the same site pair (u, v) multiply pointwise in coordinate space
    #    (`*` on WignerJet{O}, preserving full X/p jet derivatives).
    # 3. Bundles on distinct site pairs represent coordinate convolutions and combine via
    #    exact `moyal_star(..., order=Val(O))` when evaluated on `WignerJet` propagators.
    n_e = length(edges)
    used = fill(false, n_e)
    acc = nothing
    for i in 1:n_e
        used[i] && continue
        sp = edges[i].site_pair
        p_i = _eval_linear_combo_split(edges[i].mom_coeffs, ext_vals, loop_vals, n_ext)
        c_i = isempty(edges[i].mom_coeffs) ? 0.0 : float(edges[i].mom_coeffs[1])
        bundle = _pullback_edge_jet(
            plan.propagator_eval(
                edges[i].component, plan.families[edges[i].family_idx], p_i
            ),
            c_i,
        )
        used[i] = true
        for j in (i + 1):n_e
            used[j] && continue
            if edges[j].site_pair == sp
                p_j = _eval_linear_combo_split(
                    edges[j].mom_coeffs, ext_vals, loop_vals, n_ext
                )
                c_j = isempty(edges[j].mom_coeffs) ? 0.0 : float(edges[j].mom_coeffs[1])
                gj = _pullback_edge_jet(
                    plan.propagator_eval(
                        edges[j].component, plan.families[edges[j].family_idx], p_j
                    ),
                    c_j,
                )
                bundle = bundle * gj
                used[j] = true
            end
        end
        if acc === nothing
            acc = bundle
        elseif acc isa WignerJet && bundle isa WignerJet
            mval = moyal_star(acc, bundle; order=Val(O))
            prod_j = acc * bundle
            acc = _rebuild_jet(
                Val(O),
                mval,
                prod_j.dX,
                prod_j.dp,
                prod_j.d2XX,
                prod_j.d2Xp,
                prod_j.d2pp,
                prod_j.signature,
            )
        else
            acc = acc * bundle
        end
    end
    return prefactor * acc
end

function _eval_term_kinematic(
    term::CompiledTermOp, ext_vals, loop_vals, n_ext::Int, ::Type{CT}
)::CT where {CT}
    _is_trivial_kinematic(term.kinematic) && return one(CT)
    basis_vals = [_basis_val_at(ext_vals, loop_vals, n_ext, i) for i in 1:term.n_basis]
    return convert(CT, evaluate_kinematic_factor(term.kinematic, basis_vals))
end

@inline function _promote_plan_scalar_type(ext_vals, loop_vals, param_vals)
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
    return float(real(T_base))
end

function _extract_param_vals(plan::CompiledPlan, params)
    isempty(plan.param_vars) && return Float64[]
    return [_lookup_param(params, s) for s in plan.param_vars]
end

function _extract_param_vals_from_vec(
    plan::CompiledPlan{GF,SD}, p::AbstractVector{T}
) where {GF,SD,T}
    n_p = length(plan.param_vars)
    n_p == 0 && return Float64[]
    offset = length(plan.ext_vars) * SD
    out = Vector{T}(undef, n_p)
    @inbounds for i in 1:n_p
        out[i] = p[offset + i]
    end
    return out
end

function _eval_compiled_plan_core(
    plan::CompiledPlan{GF,SD,SC,O,SMode}, loop_vals, ext_vals, param_vals
) where {GF,SD,SC,O,SMode}
    RT = _promote_plan_scalar_type(ext_vals, loop_vals, param_vals)
    CT = Complex{RT}
    n_ext = length(ext_vals)
    two_pi = 2 * convert(RT, pi)

    if SMode
        acc = zero(CT)
        have_acc = false
        for term in plan.terms
            cval = _eval_coeff_terms(term.coeff_terms, param_vals, CT)
            iszero(cval) && continue
            kval = _eval_term_kinematic(term, ext_vals, loop_vals, n_ext, CT)
            iszero(kval) && continue
            term_loops = term.n_basis - n_ext
            term_measure = if plan.include_measure && term_loops > 0
                inv(two_pi^(term_loops * SD))
            else
                one(RT)
            end
            pref = cval * kval * term_measure
            prod_val = _combine_wigner_edges(
                term.edges, plan, ext_vals, loop_vals, n_ext, pref
            )
            if !have_acc
                acc = prod_val
                have_acc = true
            else
                acc = acc + prod_val
            end
        end
        return acc
    else
        val_R = zero(CT)
        val_A = zero(CT)
        val_K = zero(CT)
        have_R = false
        have_A = false
        have_K = false
        for term in plan.terms
            cval = _eval_coeff_terms(term.coeff_terms, param_vals, CT)
            iszero(cval) && continue
            kval = _eval_term_kinematic(term, ext_vals, loop_vals, n_ext, CT)
            iszero(kval) && continue
            term_loops = term.n_basis - n_ext
            term_measure = if plan.include_measure && term_loops > 0
                inv(two_pi^(term_loops * SD))
            else
                one(RT)
            end
            pref = cval * kval * term_measure
            prod_val = _combine_wigner_edges(
                term.edges, plan, ext_vals, loop_vals, n_ext, pref
            )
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
        return (; R=val_R, A=val_A, K=val_K)
    end
end

function _eval_compiled_plan(plan::CompiledPlan, loop_vals, ext_vals, params)
    param_vals = _extract_param_vals(plan, params)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

@inline function _unpack_loop_vector(u::AbstractVector{T}, n_loops::Int, ::Val{1}) where {T}
    length(u) == n_loops || throw(
        DimensionMismatch(
            "expected loop vector u of length $n_loops ($n_loops loops × dim 1), got $(length(u))",
        ),
    )
    return u
end

function _unpack_loop_vector(u::AbstractVector{T}, n_loops::Int, ::Val{SD}) where {T,SD}
    expected = n_loops * SD
    length(u) == expected || throw(
        DimensionMismatch(
            "expected loop vector u of length $expected ($n_loops loops × dim $SD), got $(length(u))",
        ),
    )
    out = Vector{NTuple{SD,T}}(undef, n_loops)
    @inbounds for i in 1:n_loops
        base = (i - 1) * SD
        out[i] = ntuple(d -> u[base + d], Val(SD))
    end
    return out
end

@inline function _unpack_ext_vector(p::AbstractVector{T}, n_ext::Int, ::Val{1}) where {T}
    out = Vector{T}(undef, n_ext)
    @inbounds for i in 1:n_ext
        out[i] = p[i]
    end
    return out
end

function _unpack_ext_vector(p::AbstractVector{T}, n_ext::Int, ::Val{SD}) where {T,SD}
    out = Vector{NTuple{SD,T}}(undef, n_ext)
    @inbounds for i in 1:n_ext
        base = (i - 1) * SD
        out[i] = ntuple(d -> p[base + d], Val(SD))
    end
    return out
end

# Integrals.jl-ready positional call: `plan(u::AbstractVector, p)`
function (plan::CompiledPlan{GF,SD})(u::AbstractVector, p::AbstractVector) where {GF,SD}
    loop_vals = _unpack_loop_vector(u, length(plan.loop_vars), Val(SD))
    ext_vals = _unpack_ext_vector(p, length(plan.ext_vars), Val(SD))
    param_vals = _extract_param_vals_from_vec(plan, p)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

function (plan::CompiledPlan{GF,SD})(u::AbstractVector, p=NamedTuple()) where {GF,SD}
    loop_vals = _unpack_loop_vector(u, length(plan.loop_vars), Val(SD))
    ext_vals = [_lookup_param(p, s) for s in plan.ext_vars]
    param_vals = _extract_param_vals(plan, p)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

# Interactive keyword call: `plan(; k=..., q=..., g=...)`
function (plan::CompiledPlan)(; kwargs...)
    kw = NamedTuple(kwargs)
    ext_vals = [_lookup_param(kw, s) for s in plan.ext_vars]
    loop_vals = [_lookup_param(kw, s) for s in plan.loop_vars]
    param_vals = _extract_param_vals(plan, kw)
    return _eval_compiled_plan_core(plan, loop_vals, ext_vals, param_vals)
end

#########################
#  Tier 2: `CompiledCollision` (SciML ODE-Ready, Multi-Species, Zero Dynamic Dispatch)
#########################

struct _CompiledDispAtom
    fam_idx::Int
    momentum::LinearMomentum
    coeff::Int
end

struct _CompiledSupport
    shells::Vector{Vector{_CompiledDispAtom}}
    pvs::Vector{Vector{_CompiledDispAtom}}
end

struct _CompiledOccMono
    fam_idxs::Vector{Int}
    momenta::Vector{LinearMomentum}
    coeff::ComplexRationals
end

struct _CompiledCollisionTerm
    parameter::ParameterMonomial
    n_basis::Int
    ext_idx::Int
    monomials::Vector{_CompiledOccMono}
    support::_CompiledSupport
    kinematic::MomentumPolynomial{ComplexRationals}
    has_kin::Bool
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

"""
    CompiledCollision

Concrete, AD-safe, SciML-compatible compiled Boltzmann collision operator on a discrete
[`MomentumGrid`](@ref).

Supports both single-species (`u::AbstractVector`) and multi-species
(`u::NamedTuple` / `u::Dict` keyed by species name or `FieldFamily`) kinetics:
- In-place SciML ODE RHS: `rhs!(du, u, p, t)`
- Out-of-place functional evaluation: `du = rhs(u, p)` (100% `ForwardDiff`-compatible!).
"""
struct CompiledCollision{D,T<:Real,S<:Statistics,FDisp,P,NF}
    grid::MomentumGrid{D,T}
    grid_bounds::NTuple{D,Tuple{T,T}}
    dispersion::FDisp
    terms::Vector{_CompiledCollisionTerm}
    families::Vector{FieldFamily{Mixed}}
    family_names::NTuple{NF,Symbol}
    default_params::P
    delta_width::T
    measure_factor::T
end

function _compute_grid_bounds(grid::MomentumGrid{D,T}) where {D,T}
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
        f.name, f.indices, f.stats, f.self_conjugate, f.charge, f.kind
    )
end

"""
    compile(K::CollisionKernel; grid::MomentumGrid, dispersion, params=NamedTuple(), width=0.05) -> CompiledCollision

Compile a symbolic [`CollisionKernel`](@ref) onto a discrete `MomentumGrid` into a SciML
ODE-compatible callable `(du, u, p, t)` and `(u, p)`.

For multi-species kernels (e.g. Hubbard spin-up/down or Bose-Fermi mixtures), pass
`dispersion` as a `NamedTuple`/`Dict` (e.g. `(cu = p -> p^2/2, cd = p -> p^2/4)`) or a
shared function `p -> ε`, and evaluate with per-species occupations `u = (cu=u_up, cd=u_dn)`.
"""
function compile(
    K::CollisionKernel{C,S};
    backend::Symbol=:plan,
    grid::MomentumGrid{D,T},
    dispersion,
    params::P=NamedTuple(),
    width::Real=0.05,
    measure_factor::Union{Nothing,Real}=nothing,
) where {C<:Number,S<:Statistics,D,T<:Real,P}
    backend === :plan || throw(
        ArgumentError("unsupported compile backend :$backend; supported backend is :plan"),
    )
    mf = if measure_factor === nothing
        inv((2 * convert(T, pi))^D)
    else
        convert(T, measure_factor)
    end

    # Collect all distinct species appearing in occupations and dispersions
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

    for (sec, poly) in K.terms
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

    compiled = _CompiledCollisionTerm[]
    for (sec, poly) in K.terms
        basis = momentum_basis(sec)
        ext_idx = _external_basis_index(basis, external_wigner_momentum(sec))
        supp = frequency_support(sec)
        c_shells = Vector{Vector{_CompiledDispAtom}}(undef, length(supp.shells))
        for (si, sh) in enumerate(supp.shells)
            c_shells[si] = _CompiledDispAtom[
                _CompiledDispAtom(_reg_fam!(atom.family), atom.momentum, Int(c)) for
                (atom, c) in sh.energy
            ]
        end
        c_pvs = Vector{Vector{_CompiledDispAtom}}(undef, length(supp.principal_values))
        for (pi_idx, pv) in enumerate(supp.principal_values)
            c_pvs[pi_idx] = _CompiledDispAtom[
                _CompiledDispAtom(_reg_fam!(atom.family), atom.momentum, Int(c)) for
                (atom, c) in pv.energy
            ]
        end
        monos = _CompiledOccMono[]
        sizehint!(monos, length(poly))
        for (mono, v) in poly
            fidxs = Int[_reg_fam!(atom.family) for atom in mono]
            moms = LinearMomentum[atom.momentum for atom in mono]
            push!(monos, _CompiledOccMono(fidxs, moms, convert(ComplexRationals, v)))
        end
        kin = kinematic_factor(sec)
        has_kin = !_is_trivial_kinematic(kin)
        push!(
            compiled,
            _CompiledCollisionTerm(
                parameters(sec),
                length(basis),
                ext_idx,
                monos,
                _CompiledSupport(c_shells, c_pvs),
                kin,
                has_kin,
            ),
        )
    end

    disp_wrapped = _wrap_collision_dispersion(dispersion, families)
    nf = length(families)
    fnames = ntuple(i -> families[i].name, nf)
    bounds = _compute_grid_bounds(grid)
    return CompiledCollision{D,T,S,typeof(disp_wrapped),P,nf}(
        grid,
        bounds,
        disp_wrapped,
        compiled,
        families,
        fnames,
        params,
        convert(T, width),
        mf,
    )
end

@inline function _eval_param_monomial(pm::ParameterMonomial, params)
    isempty(pm.powers) && return 1.0
    p1 = pm.powers[1]
    acc = _lookup_param(params, p1.name)^p1.exponent
    @inbounds for i in 2:length(pm.powers)
        pw = pm.powers[i]
        v = _lookup_param(params, pw.name)
        acc = acc * (v^pw.exponent)
    end
    return acc
end

# Interpolated, zero-outside-domain momentum lookup (never clamps out-of-range momenta to boundary!).
@inline function _eval_grid_occupation(
    grid::MomentumGrid{1,T}, u::AbstractVector, p
) where {T}
    pts = grid.points
    n = length(pts)
    x = p isa Tuple ? p[1] : p
    n == 1 && return isapprox(x, pts[1][1]; atol=1e-12) ? u[1] : zero(eltype(u))
    x1 = pts[1][1]
    xn = pts[n][1]
    if x < x1 || x > xn
        return zero(eltype(u))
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
    grid::MomentumGrid{D,T}, u::AbstractVector, p
) where {D,T}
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

@inline function _eval_species_occ(grid::MomentumGrid, u_vecs::Tuple, fam_idx::Int, p)
    n = length(u_vecs)
    fam_idx == 1 && return _eval_grid_occupation(grid, u_vecs[1], p)
    n >= 2 && fam_idx == 2 && return _eval_grid_occupation(grid, u_vecs[2], p)
    n >= 3 && fam_idx == 3 && return _eval_grid_occupation(grid, u_vecs[3], p)
    n >= 4 && fam_idx == 4 && return _eval_grid_occupation(grid, u_vecs[4], p)
    return _eval_grid_occupation(grid, u_vecs[fam_idx], p)
end

@inline function _eval_compiled_support(
    support::_CompiledSupport, dispersion, basis_moms, η::T
) where {T<:Real}
    acc = one(T)
    @inbounds for sh in support.shells
        ΔE = zero(T)
        for atom in sh
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + atom.coeff * convert(T, dispersion(atom.fam_idx, p))
        end
        acc = acc * (2 * η / (ΔE * ΔE + η * η))
    end
    @inbounds for pv in support.pvs
        ΔE = zero(T)
        for atom in pv
            p = evaluate_linear_momentum(atom.momentum, basis_moms)
            ΔE = ΔE + atom.coeff * convert(T, dispersion(atom.fam_idx, p))
        end
        acc = acc * (ΔE / (ΔE * ΔE + η * η))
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
    bounds::Tuple, term::_CompiledCollisionTerm, basis_moms
)::Bool
    @inbounds for sh in term.support.shells
        for atom in sh
            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
            _in_grid_bounds(bounds, p_a) || return false
        end
    end
    @inbounds for pv in term.support.pvs
        for atom in pv
            p_a = evaluate_linear_momentum(atom.momentum, basis_moms)
            _in_grid_bounds(bounds, p_a) || return false
        end
    end
    @inbounds for mono in term.monomials
        for mom in mono.momenta
            p_a = evaluate_linear_momentum(mom, basis_moms)
            _in_grid_bounds(bounds, p_a) || return false
        end
    end
    return true
end

@inline function _grid_pt(pts::Vector{NTuple{1,T}}, i::Int) where {T}
    return @inbounds pts[i][1]
end
@inline function _grid_pt(pts::Vector, i::Int)
    return @inbounds pts[i]
end

@inline function _accum_collision_point(
    c::CompiledCollision{D,T},
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    basis_moms,
    w_pref,
    ::Type{ET},
)::ET where {D,T,ET}
    _all_compiled_momenta_in_grid(c.grid_bounds, term, basis_moms) || return zero(ET)
    sup = _eval_compiled_support(term.support, c.dispersion, basis_moms, c.delta_width)
    kval = if term.has_kin
        convert(ET, real(evaluate_kinematic_factor(term.kinematic, basis_moms)))
    else
        one(ET)
    end
    base = w_pref * sup * kval
    acc = zero(ET)
    @inbounds for mono in term.monomials
        tval = base * _coeff_for_du(ET, mono.coeff)
        for j in eachindex(mono.momenta)
            p_a = evaluate_linear_momentum(mono.momenta[j], basis_moms)
            tval = tval * _eval_species_occ(c.grid, u_vecs, mono.fam_idxs[j], p_a)
        end
        acc = acc + tval
    end
    return acc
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
    pts::Vector{NTuple{D,T}},
    wts::Vector{T},
    mf::T,
    c::CompiledCollision{D,T},
    term::_CompiledCollisionTerm,
    u_vecs::Tuple,
    ::Type{ET},
)::ET where {D,T,ET}
    if slot > n_basis
        return _accum_collision_point(c, term, u_vecs, basis_moms, w_acc, ET)
    end
    if slot == eidx
        return _eval_collision_generic_rec!(
            slot + 1, n_basis, eidx, w_acc, basis_moms, pts, wts, mf, c, term, u_vecs, ET
        )
    end
    acc = zero(ET)
    @inbounds for i in eachindex(pts)
        basis_moms[slot] = _grid_pt(pts, i)
        acc += _eval_collision_generic_rec!(
            slot + 1,
            n_basis,
            eidx,
            w_acc * (wts[i] * mf),
            basis_moms,
            pts,
            wts,
            mf,
            c,
            term,
            u_vecs,
            ET,
        )
    end
    return acc
end

function _eval_collision_term_generic!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    c::CompiledCollision{D,T},
    term::_CompiledCollisionTerm,
    pval,
) where {D,T,ET}
    pts = c.grid.points
    wts = c.grid.weights
    mf = c.measure_factor
    eidx = term.ext_idx
    BM = D == 1 ? T : NTuple{D,T}
    basis_moms = Vector{BM}(undef, term.n_basis)
    @inbounds for ext_i in eachindex(pts)
        basis_moms[eidx] = _grid_pt(pts, ext_i)
        du[ext_i] += _eval_collision_generic_rec!(
            1, term.n_basis, eidx, pval, basis_moms, pts, wts, mf, c, term, u_vecs, ET
        )
    end
    return du
end

function _eval_collision_term!(
    du::AbstractVector{ET},
    u_vecs::Tuple,
    c::CompiledCollision{D,T},
    term::_CompiledCollisionTerm,
    pval,
) where {D,T,ET}
    npts = length(c.grid)
    pts = c.grid.points
    wts = c.grid.weights
    mf = c.measure_factor
    n_loops = term.n_basis - 1
    eidx = term.ext_idx

    if n_loops == 0
        @inbounds for ext_i in 1:npts
            p_ext = _grid_pt(pts, ext_i)
            du[ext_i] += _accum_collision_point(c, term, u_vecs, (p_ext,), pval, ET)
        end
    elseif n_loops == 1
        @inbounds for ext_i in 1:npts
            p_ext = _grid_pt(pts, ext_i)
            acc = zero(ET)
            for i1 in 1:npts
                p1 = _grid_pt(pts, i1)
                w1 = (wts[i1] * mf) * pval
                bm = _build_basis_moms_1(eidx, p_ext, p1)
                acc += _accum_collision_point(c, term, u_vecs, bm, w1, ET)
            end
            du[ext_i] += acc
        end
    elseif n_loops == 2
        @inbounds for ext_i in 1:npts
            p_ext = _grid_pt(pts, ext_i)
            acc = zero(ET)
            for i1 in 1:npts
                p1 = _grid_pt(pts, i1)
                w1 = (wts[i1] * mf) * pval
                for i2 in 1:npts
                    p2 = _grid_pt(pts, i2)
                    w12 = w1 * (wts[i2] * mf)
                    bm = _build_basis_moms_2(eidx, p_ext, p1, p2)
                    acc += _accum_collision_point(c, term, u_vecs, bm, w12, ET)
                end
            end
            du[ext_i] += acc
        end
    elseif n_loops == 3
        @inbounds for ext_i in 1:npts
            p_ext = _grid_pt(pts, ext_i)
            acc = zero(ET)
            for i1 in 1:npts
                p1 = _grid_pt(pts, i1)
                w1 = (wts[i1] * mf) * pval
                for i2 in 1:npts
                    p2 = _grid_pt(pts, i2)
                    w12 = w1 * (wts[i2] * mf)
                    for i3 in 1:npts
                        p3 = _grid_pt(pts, i3)
                        w123 = w12 * (wts[i3] * mf)
                        bm = _build_basis_moms_3(eidx, p_ext, p1, p2, p3)
                        acc += _accum_collision_point(c, term, u_vecs, bm, w123, ET)
                    end
                end
            end
            du[ext_i] += acc
        end
    else
        _eval_collision_term_generic!(du, u_vecs, c, term, pval)
    end
    return du
end

@inline function _resolve_collision_state(
    c::CompiledCollision{D,T,S,FDisp,P,1}, u::AbstractVector
) where {D,T,S,FDisp,P}
    length(u) == length(c.grid) || throw(
        DimensionMismatch(
            "state vector length must match MomentumGrid length $(length(c.grid))"
        ),
    )
    return (u,)
end

function _resolve_collision_state(
    c::CompiledCollision{D,T,S,FDisp,P,NF}, u::AbstractVector
) where {D,T,S,FDisp,P,NF}
    fstr = join(string.(c.family_names), ", ")
    return throw(
        ArgumentError(
            "multi-species CompiledCollision involves species ($fstr); pass per-species occupations as a NamedTuple (e.g. `($(c.family_names[1])=u1, $(c.family_names[2])=u2)`) or Dict instead of a single vector",
        ),
    )
end

function _resolve_collision_state(
    c::CompiledCollision{D,T,S,FDisp,P,NF}, u::NamedTuple
) where {D,T,S,FDisp,P,NF}
    npts = length(c.grid)
    return ntuple(Val(NF)) do i
        sym = c.family_names[i]
        haskey(u, sym) || throw(KeyError("occupation NamedTuple is missing species :$sym"))
        v = getproperty(u, sym)
        length(v) == npts || throw(
            DimensionMismatch(
                "occupation vector for :$sym has length $(length(v)), expected $npts"
            ),
        )
        return v
    end
end

function _resolve_collision_state(
    c::CompiledCollision{D,T,S,FDisp,P,NF}, u::AbstractDict
) where {D,T,S,FDisp,P,NF}
    npts = length(c.grid)
    return ntuple(Val(NF)) do i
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

function _eval_collision_at_ext!(
    du::AbstractVector{ET}, u_vecs::Tuple, c::CompiledCollision, params
) where {ET}
    length(du) == length(c.grid) || throw(
        DimensionMismatch(
            "output vector length must match MomentumGrid length $(length(c.grid))"
        ),
    )
    fill!(du, zero(ET))
    for term in c.terms
        pval = _eval_param_monomial(term.parameter, params)
        iszero(pval) && continue
        _eval_collision_term!(du, u_vecs, c, term, pval)
    end
    return du
end

# SciML ODE in-place RHS: `(du, u, p, t)`
function (c::CompiledCollision)(du::AbstractVector, u, p, _t)
    u_vecs = _resolve_collision_state(c, u)
    return _eval_collision_at_ext!(du, u_vecs, c, p)
end

# Out-of-place AD-safe evaluation: `(u, p)`
function (c::CompiledCollision)(u, p=c.default_params)
    u_vecs = _resolve_collision_state(c, u)
    ET = promote_type(map(eltype, u_vecs)...)
    if p isa NamedTuple
        for v in values(p)
            v isa Number && (ET = promote_type(ET, typeof(v)))
        end
    elseif p isa AbstractDict
        for v in values(p)
            v isa Number && (ET = promote_type(ET, typeof(v)))
        end
    end
    du = Vector{ET}(undef, length(c.grid))
    return _eval_collision_at_ext!(du, u_vecs, c, p)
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
    emit_code(expr; lang=:julia) -> String

Emit clean, self-contained standalone Julia source code evaluating a `CompiledPlan`
or momentum-space `DiagramExpr` (preserving all derivative kinematic factors and
supporting both 2-point `(R, A, K)` and general N-point roles).
"""
function emit_code(
    plan::CompiledPlan{GF,SD,SC,O,SMode};
    lang::Symbol=:julia,
    fn_name::Symbol=:eval_self_energy,
)::String where {GF,SD,SC,O,SMode}
    lang === :julia || throw(
        ArgumentError("unsupported emit_code language :$lang; only :julia is supported")
    )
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
            if multi_fam
                fname = string(plan.families[eop.family_idx].name)
                push!(efactors, "G(:$(eop.component), :$fname, $m_expr)")
            else
                push!(efactors, "G.$(eop.component)($m_expr)")
            end
        end
        println(io, "    t$ti = ", join(efactors, " * "))
        if SMode
            println(io, "    val += t$ti")
        else
            target_acc = if term.component === :R
                "val_R"
            else
                (term.component === :A ? "val_A" : "val_K")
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
    Σ::DiagramExpr{MomentumRep,Role}; lang::Symbol=:julia
)::String where {Role<:AbstractDiagramRole}
    dummy = (R=identity, A=identity, K=identity)
    return emit_code(compile(Σ; G=dummy); lang=lang)
end

#########################
#  Tier 3: `compile(::DiagramExpr, ::ContourGrid)` (1-Time HF + 2-Time Smooth, Multi-Species)
#########################

struct _ContourHFDiagram
    loop_fam_idxs::Vector{Int}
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
        for mono in ExactCoefficients.poly_terms(scaled)
            vars = ExactCoefficients.variables(mono)
            pp = Tuple{Int,Int}[]
            prod_vars = one(ExactNum)
            for v in vars
                e = ExactCoefficients.max_exponent(mono, v)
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

    hf_weights = Dict{Tuple{Vector{Int},Bool},WeightExpr}()
    corr_weights = Dict{Tuple{Vector{Int},Vector{Int}},WeightExpr}()

    for (key, w) in Σ_pm.terms
        iszero(w) && continue
        g = key.graph
        length(g.legs) == 2 || continue
        comp = _two_point_component(g, SelfEnergyRole)
        s_out = g.legs[1].site
        s_in = g.legs[2].site
        is_ferm = is_fermionic(g.legs[1].field.family)

        if Int(g.n_sites) == 1 && s_out == s_in
            comp === :T || continue
            loop_fams = sort!(Int[_reg_cfam!(e.src_field.family) for e in g.edges])
            hk = (loop_fams, is_ferm)
            hf_weights[hk] = get(hf_weights, hk, zero(WeightExpr)) + w
        elseif Int(g.n_sites) == 2 && s_out != s_in
            comp === :lesser || continue
            fwd_fams = Int[]
            bwd_fams = Int[]
            for e in g.edges
                fi = _reg_cfam!(e.src_field.family)
                if e.src_site == s_out && e.dst_site == s_in
                    push!(fwd_fams, fi)
                elseif e.src_site == s_in && e.dst_site == s_out
                    push!(bwd_fams, fi)
                else
                    throw(
                        ArgumentError(
                            "compile(::DiagramExpr, ::ContourGrid) does not support 2-site self-loop mixed diagrams",
                        ),
                    )
                end
            end
            sort!(fwd_fams)
            sort!(bwd_fams)
            # In ContourPM, contravariant Σ_pm = τ_3 Σ_Langreth τ_3 (τ_3 = diag(+1, -1)),
            # so the (+, -) component equals -Σ^< (whereas diagonal (+, +) is +Σ^T).
            ck = (fwd_fams, bwd_fams)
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

    return CompiledContourSelfEnergy{C,T,P}(
        grid, hf_list, corr_list, families, param_syms, params
    )
end

function _resolve_contour_blocks(
    fn::CompiledContourSelfEnergy{C}, G::ContourBlock{C,S}
)::Vector{ContourBlock{C,S}} where {C<:AbstractContour,S<:Statistics}
    return fill(G, max(1, length(fn.families)))
end

function _resolve_contour_blocks(
    fn::CompiledContourSelfEnergy{C}, G::NamedTuple
) where {C<:AbstractContour}
    out = ContourBlock{C}[]
    for f in fn.families
        sym = f.name
        haskey(G, sym) || throw(KeyError("ContourBlock NamedTuple missing species :$sym"))
        push!(out, getproperty(G, sym))
    end
    return out
end

function _resolve_contour_blocks(
    fn::CompiledContourSelfEnergy{C}, G::AbstractDict
) where {C<:AbstractContour}
    return [
        if haskey(G, f)
            G[f]
        elseif haskey(G, f.name)
            G[f.name]
        else
            throw(KeyError("ContourBlock Dict missing species $(f.name)"))
        end for f in fn.families
    ]
end

function _eval_contour_self_energy!(
    hf::AbstractVector,
    out_corr::ContourBlock{C,S},
    fn::CompiledContourSelfEnergy{C,T},
    G_blocks::Vector{<:ContourBlock{C}},
    params,
) where {C<:AbstractContour,T<:Real,S<:Statistics}
    pvals = if isempty(fn.param_vars)
        Float64[]
    else
        [_lookup_param(params, s) for s in fn.param_vars]
    end
    CT = eltype(hf)
    nt = length(fn.grid.times)

    # 1. Singular 1-time Hartree-Fock vector Σ^HF(t_i)
    fill!(hf, zero(CT))
    for d in fn.hf_diagrams
        cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
        @inbounds for i in 1:nt
            prod_v = cval
            for fi in d.loop_fam_idxs
                prod_v *= G_blocks[fi].storage.lesser[i, i]
            end
            hf[i] += prod_v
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
            vL = cval
            vG = cval
            for fi in d.fwd_fam_idxs
                vL *= G_blocks[fi].storage.lesser[i, j]
                vG *= G_blocks[fi].storage.greater[i, j]
            end
            for fi in d.bwd_fam_idxs
                vL *= G_blocks[fi].storage.greater[j, i]
                vG *= G_blocks[fi].storage.lesser[j, i]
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

    if C <: KonstantinovPerelContour
        nτ = length(fn.grid.taus)
        ΣM = out_corr.storage.matsubara
        Σrm = out_corr.storage.right_mixing
        Σlm = out_corr.storage.left_mixing
        fill!(ΣM, zero(CT))
        fill!(Σrm, zero(CT))
        fill!(Σlm, zero(CT))
        jumps = Vector{CT}(undef, length(G_blocks))
        for fi in eachindex(G_blocks)
            GM_f = G_blocks[fi].storage.matsubara
            ξ_f = statistics(G_blocks[fi]) === Fermion ? -one(CT) : one(CT)
            jumps[fi] = GM_f[1, 1] - ξ_f * GM_f[nτ, 1]
        end
        for d in fn.corr_diagrams
            cval = _eval_coeff_terms(d.coeff_terms, pvals, CT)
            n_tot = length(d.fwd_fam_idxs) + length(d.bwd_fam_idxs)
            cval_m = cval * (im^(n_tot - 1))
            @inbounds for j in 1:nτ, i in 1:nτ
                vM = cval_m
                for fi in d.fwd_fam_idxs
                    vM *= G_blocks[fi].storage.matsubara[i, j]
                end
                for fi in d.bwd_fam_idxs
                    GM_f = G_blocks[fi].storage.matsubara
                    g_bwd = i == j ? (GM_f[i, i] - jumps[fi]) : GM_f[j, i]
                    vM *= g_bwd
                end
                ΣM[i, j] += vM
            end
            @inbounds for k in 1:nτ, i in 1:nt
                vrm = cval
                vlm = cval
                for fi in d.fwd_fam_idxs
                    vrm *= G_blocks[fi].storage.right_mixing[i, k]
                    vlm *= G_blocks[fi].storage.left_mixing[k, i]
                end
                for fi in d.bwd_fam_idxs
                    vrm *= G_blocks[fi].storage.left_mixing[k, i]
                    vlm *= G_blocks[fi].storage.right_mixing[i, k]
                end
                Σrm[i, k] += vrm
                Σlm[k, i] += vlm
            end
        end
    end
    return (; hf, corr=out_corr)
end

function _eval_contour_self_energy(
    fn::CompiledContourSelfEnergy{C,T}, G, params
) where {C<:AbstractContour,T<:Real}
    G_blocks = _resolve_contour_blocks(fn, G)
    G0 = G_blocks[1]
    S = statistics(G0)
    ET = promote_type([eltype(gb.storage.retarded) for gb in G_blocks]...)
    CT = Complex{float(real(ET))}
    nt = length(fn.grid.times)
    hf = Vector{CT}(undef, nt)
    out_corr = if C <: KonstantinovPerelContour
        nτ = length(fn.grid.taus)
        ContourBlock(
            G0.contour,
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
            G0.contour,
            S;
            retarded=Matrix{CT}(undef, nt, nt),
            advanced=Matrix{CT}(undef, nt, nt),
            lesser=Matrix{CT}(undef, nt, nt),
            greater=Matrix{CT}(undef, nt, nt),
        )
    end
    return _eval_contour_self_energy!(hf, out_corr, fn, G_blocks, params)
end

function (fn::CompiledContourSelfEnergy)(G; params=fn.default_params)
    return _eval_contour_self_energy(fn, G, params)
end
function (fn::CompiledContourSelfEnergy)(
    out_hf::AbstractVector, out_corr::ContourBlock, G; params=fn.default_params
)
    G_blocks = _resolve_contour_blocks(fn, G)
    return _eval_contour_self_energy!(out_hf, out_corr, fn, G_blocks, params)
end
