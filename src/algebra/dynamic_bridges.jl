# Inherently dynamic protocol bridges that map a runtime tag, enum, Symbol, or AST node
# onto distinct concrete types (field traits, contour basis tags, pinch policy symbols,
# runtime-to-type-parameter compiler builders, and TermInterface's operator dispatch).
# Kept outside the `@stable` block so the rest of the package stays strictly checked by
# DispatchDoctor in error mode without stability exemptions.

@inline function exchange_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Fermion ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.Ghost ||
        tag === FieldKindTag.PopovFedotov
        return GrassmannExchange()
    end
    return CommutingExchange()
end

@inline function exchange_statistics(f::FieldFamily)
    return f.stats === FieldStatistics.Fermionic ? GrassmannExchange() : CommutingExchange()
end

@inline function exchange_statistics(a::FieldAtom)
    return a.stats === FieldStatistics.Fermionic ? GrassmannExchange() : CommutingExchange()
end

@inline function causal_structure(tag::FieldKindTag.T)
    tag === FieldKindTag.QuenchedDisorder && return StaticDisorderCausal()
    return DynamicalCausal()
end

@inline function causal_structure(t::FieldTraitFlags)
    if t.causal == CAUSAL_STATIC_DISORDER
        return StaticDisorderCausal()
    elseif t.causal == CAUSAL_INSTANTANEOUS
        return InstantaneousCausal()
    end
    return DynamicalCausal()
end

@inline causal_structure(f::FieldFamily) = causal_structure(f.traits)
@inline causal_structure(a::FieldAtom) = causal_structure(a.traits)

@inline function conjugation_structure(tag::FieldKindTag.T)
    if tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.QuenchedDisorder ||
        tag === FieldKindTag.MSR
        return RealConjugation()
    end
    return ComplexConjugation()
end

@inline function conjugation_structure(f::FieldFamily)
    return f.self_conjugate ? RealConjugation() : ComplexConjugation()
end

@inline function conjugation_structure(a::FieldAtom)
    return a.real ? RealConjugation() : ComplexConjugation()
end

@inline function kms_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Boson ||
        tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Ghost
        return PeriodicKMS()
    elseif tag === FieldKindTag.Fermion || tag === FieldKindTag.Majorana
        return AntiperiodicKMS()
    elseif tag === FieldKindTag.PopovFedotov
        return TwistedKMS(1 // 2)
    elseif tag === FieldKindTag.MSR
        return ClassicalFDT()
    else
        return NoKMS()
    end
end

@inline function kms_statistics(t::FieldTraitFlags)
    if t.kms == KMS_PERIODIC
        return PeriodicKMS()
    elseif t.kms == KMS_ANTIPERIODIC
        return AntiperiodicKMS()
    elseif t.kms == KMS_TWISTED
        return TwistedKMS(t.kms_phase)
    elseif t.kms == KMS_CLASSICAL_FDT
        return ClassicalFDT()
    else
        return NoKMS()
    end
end

@inline kms_statistics(f::FieldFamily) = kms_statistics(f.traits)
@inline kms_statistics(a::FieldAtom) = kms_statistics(a.traits)

function basis_from_tag(tag::Symbol)::AbstractContourBasis
    tag === :DefaultBasis && return DefaultBasis()
    tag === :SymmetricRAK && return SymmetricRAK()
    tag === :AsymmetricRAK && return AsymmetricRAK()
    tag === :LarkinOvchinnikov && return LarkinOvchinnikov()
    tag === :MajoranaRAK && return MajoranaRAK()
    tag === :ContourPM && return ContourPM()
    return DefaultBasis()
end

function _normalize_pinch_policy(pinch::Symbol, resolved_only::Bool)
    if resolved_only
        return Val(:regular)
    elseif pinch === :error
        return Val(:error)
    elseif pinch === :regular
        return Val(:regular)
    elseif pinch === :all
        return Val(:all)
    else
        throw(
            ArgumentError(
                "unknown pinch policy :$pinch; expected :error, :regular, or :all"
            ),
        )
    end
end
function _normalize_pinch_policy(pinch::Val, resolved_only::Bool)
    return resolved_only ? Val(:regular) : pinch
end

function collision_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Union{Symbol,Val}=Val(:error),
    resolved_only::Bool=false,
)
    p = _normalize_pinch_policy(pinch, resolved_only)
    return _collision_kernel_stable(Σ, spectral, p)
end

function collision_kernel(
    Σ::DiagramExpr{WignerRep{O},SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Union{Symbol,Val}=Val(:error),
    resolved_only::Bool=false,
) where {O}
    return throw(
        ArgumentError(
            "collision_kernel extracts the local strict-quasiparticle collision integral at WignerRep{0}; got WignerRep{$O}. For gradient order $O >= 1, evaluate inhomogeneous diagrams via `compile(Σ; G=...)` with `WignerJet{$O}` propagators and `kadanoff_baym_lhs`.",
        ),
    )
end

function collision_kernel(
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Union{Symbol,Val}=Val(:error),
    resolved_only::Bool=false,
)
    return collision_kernel(
        wigner_transform(Σ; gradient_order=Val(0));
        spectral=spectral,
        pinch=pinch,
        resolved_only=resolved_only,
    )
end

function collision_kernel(
    Σ::DiagramExpr{CoordinateRep,SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Union{Symbol,Val}=Val(:error),
    resolved_only::Bool=false,
)
    return collision_kernel(fourier_transform(Σ); spectral, pinch, resolved_only)
end

"""
    collision_kernel(S::QExpr, order; target=nothing, spectral=Quasiparticle(), pinch=:error)
    collision_kernel(A::Action, order; target=nothing, spectral=Quasiparticle(), pinch=:error)
    collision_kernel(Σ::DiagramExpr; spectral=Quasiparticle(), pinch=:error)

Compile a perturbative action, [`DiagramExpr`](@ref) self-energy, or intermediate kinetic
expression to a canonical strict-quasiparticle [`CollisionKernel`](@ref).

Throws an error if genuine causal-frequency pinches or unresolved finite-Trotter states remain;
pass `pinch=:regular` (or `resolved_only=true`) to discard unresolved branches explicitly,
`pinch=:all` to retain both branches, or `spectral=Lorentzian` for finite-width evaluation.

# Examples

```jldoctest
julia> @qfields ϕ::Boson; @params γ;

julia> S = lindblad_action(ϕ^2, γ);

julia> length(collision_kernel(S, 1))
1
```

See also [`CollisionKernel`](@ref), [Quantum kinetic theory](@ref kinetics-theory).
"""
function collision_kernel(
    S::QExpr,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    spectral=Quasiparticle(),
    pinch::Union{Symbol,Val}=Val(:error),
    resolved_only::Bool=false,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    check_charge::Bool=true,
)
    Σ = self_energy(
        S,
        order;
        target,
        propagators,
        contour,
        basis,
        physical=true,
        representation=Val(:momentum),
        check_charge,
    )
    return collision_kernel(Σ; spectral, pinch, resolved_only)
end

function collision_kernel(
    A::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    propagators::Union{Nothing,AbstractPropagatorRule}=nothing,
    kwargs...,
)
    return collision_kernel(
        A.S_int,
        order;
        target=_action_default_target(A, target),
        propagators=_action_propagators(A, propagators),
        kwargs...,
    )
end

function project(
    kernel::BackgroundLinearizedCollisionKernel,
    modes::Tuple{Vararg{Pair}};
    grid=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(kernel, modes, V)
end

function project(
    response::FiniteWidthLinearization,
    modes::Tuple{Vararg{Pair}};
    grid=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(response, modes, V)
end

function project(
    kernel::LinearizedCollisionIntegrandKernel,
    modes::Tuple{Vararg{Pair}};
    grid::Union{Nothing,MomentumGrid}=nothing,
    quadrature::Union{Nothing,MomentumGrid}=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    eff_grid = grid === nothing ? quadrature : grid
    eff_grid === nothing && throw(
        ArgumentError(
            "Galerkin pair projection of a LinearizedCollisionIntegrandKernel requires `grid=MomentumGrid(...)`",
        ),
    )
    return _project_with_grid(kernel, modes, eff_grid, V)
end

function TermInterface.operation(e::QExpr)
    length(e) > 1 && return (+)
    mono, w = e.terms[1]
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) +
        length(fk.cfields) +
        length(fk.kernels) +
        length(fk.tensors) +
        length(mono.fields)
    if n_factors == 1
        if length(mono.fields) == 1 && TermInterface.iscall(mono.fields[1])
            return TermInterface.operation(mono.fields[1])
        elseif length(fk.tensors) == 1 && TermInterface.iscall(fk.tensors[1])
            return TermInterface.operation(fk.tensors[1])
        end
    end
    return (*)
end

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
    norm_comp = _normalize_compile_component(component)
    norm_comp in _VALID_COMPILE_COMPONENTS || throw(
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
        end
        for (_, c) in w.terms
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
            :all
        end
        if norm_comp !== :all && comp !== norm_comp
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
        n_ext_flow = Int(flow.n_external)
        for (i, e) in enumerate(g.edges)
            ecomp = e.spec.component
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, ecomp)
            mom = flow.edge_flows[i].spatial
            coeffs = Rational{Int}[Rational{Int}(mom[j]) for j in 1:length(mom)]
            spair = minmax(e.src_site, e.dst_site)
            ecoeff = (n_ext_flow > 0 && !isempty(coeffs)) ? float(coeffs[1]) : 0.0
            push!(
                edge_ops,
                CompiledEdgeOp(
                    fam_index[e.src_field.family],
                    ecomp,
                    coeffs,
                    e.spec.is_static,
                    spair,
                    ecoeff,
                ),
            )
        end
        wbundles = O == 0 ? Vector{Int}[] : _order_wigner_bundles(g)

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
                    e = last(ExactCoefficients.order_bounds(mono, v))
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
            top = CompiledTermOp(
                comp,
                edge_ops,
                wbundles,
                cterms,
                MomentumPolynomial(mm, one(ComplexRationals)),
                length(flow.basis),
            )
            push!(compiled_terms, top)
            if comp === :R
                push!(terms_R, top)
            elseif comp === :A
                push!(terms_A, top)
            elseif comp === :K
                push!(terms_K, top)
            end
        end
    end

    scalar_mode = (norm_comp !== :all) || !is_two_point_role || has_non_rak_comp
    is_empty = isempty(compiled_terms)
    ek = Tuple(ext_syms)
    lk = Tuple(loop_syms)
    pk = Tuple(param_syms)
    g_eval = _wrap_propagator_eval(G)
    return CompiledPlan{
        typeof(g_eval),spatial_dim,norm_comp,O,scalar_mode,ek,lk,pk,is_empty
    }(
        compiled_terms,
        terms_R,
        terms_A,
        terms_K,
        families,
        ext_syms,
        loop_syms,
        param_syms,
        g_eval,
        spatial_dim,
        include_measure,
        norm_comp,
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
    WT = float(promote_type(T, typeof(width)))
    w_val = convert(WT, width)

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
    sort!(param_syms)
    for (i, s) in enumerate(param_syms)
        param_index[s] = i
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
                kin,
                has_kin,
            ),
        )
    end

    disp_wrapped = _wrap_collision_dispersion(dispersion, families)
    fnames = Symbol[f.name for f in families]
    fn_tup = Tuple(fnames)
    pk_tup = Tuple(param_syms)
    bounds = _compute_grid_bounds(grid)
    lookup = _build_grid_lookup(grid)
    return CompiledCollision{D,T,WT,S,typeof(disp_wrapped),P,fn_tup,pk_tup}(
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

"""
    correlator(S::QExpr, ops, order;
               connected=true, amputated=false, onepi=false, twopi=false,
               skeleton=false, physical=true, propagators=DefaultPropagatorRule(),
               contour=nothing, basis=nothing, representation=:momentum,
               check_charge=true, role=nothing)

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
    S::QExpr,
    ops,
    order::Union{Int,AbstractUnitRange{Int}};
    connected::Bool=true,
    amputated::Bool=false,
    onepi::Bool=false,
    twopi::Bool=false,
    skeleton::Bool=false,
    physical::Bool=true,
    propagators::AbstractPropagatorRule=DefaultPropagatorRule(),
    contour=nothing,
    basis=nothing,
    representation::_DiagramRepArg=Val(:momentum),
    check_charge::Bool=true,
    role::Union{Type{<:AbstractDiagramRole},AbstractDiagramRole}=CorrelatorRole(),
)
    return _correlator_impl(
        _role_type(role),
        S,
        ops,
        order,
        connected,
        amputated,
        onepi,
        twopi,
        skeleton,
        physical,
        propagators,
        contour,
        basis,
        representation,
        check_charge,
    )
end

"""
    evaluate(d::DiagramExpr{MomentumRep}, momenta; G, params=NamedTuple())
    evaluate(d::DiagramExpr{WignerRep{O}}, momenta; G, params=NamedTuple())

Evaluate a momentum-space or Wigner-space [`DiagramExpr`](@ref) at numeric `momenta` using
explicit propagator evaluators `G`.

Pass `G` as a callable `(comp::Symbol, family, p) -> val` or a `NamedTuple`
`(R=..., A=..., K=...)`. For `WignerRep{1}` and `WignerRep{2}`, passing a
[`WignerJet`](@ref)-returning evaluator performs genuine [`moyal_star`](@ref) gradient
expansion across site-separated edges. Calling `evaluate(d, momenta)` without `G=...` throws
`ArgumentError`; for repeated quadrature or AD, use [`compile`](@ref).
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

function ContourBlock(c::C, ::Type{S}; kwargs...) where {C<:AbstractContour,S<:Statistics}
    comps = block_components(c)
    kw = NamedTuple(kwargs)
    for k in keys(kw)
        k in comps || throw(
            ArgumentError(
                "unknown component :$k for contour $(typeof(c)); expected components $comps",
            ),
        )
    end
    raw = _extract_comp_tuple(kw, Val(comps))
    T = promote_type(map(typeof, raw)...)
    vals = map(v -> convert(T, v), raw)
    N = length(comps)
    return ContourBlock{C,S,GenericContourStorage{comps,T,N}}(
        c, GenericContourStorage{comps,T,N}(NamedTuple{comps}(vals))
    )
end

"""
    render(x, format::Symbol=:plain; kwargs...) -> Rendered{format}
    render(io::IO, x, format::Symbol=:plain; kwargs...) -> Nothing

Render any Keldysh CAS object to `:plain`, `:latex`, `:typst`, `:svg`, `:tikz`, or `:dot`.

Returns a `Rendered` `AbstractString` wrapper with native rich `MIME` display in notebooks.
"""
function render(
    x,
    format::Symbol=:plain;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)
    if format === :plain
        return Rendered{:plain}(sprint(show, MIME"text/plain"(), x))
    elseif format === :latex
        return Rendered{:latex}(latex_string(x))
    elseif format === :typst
        return Rendered{:typst}(typst_string(x))
    elseif format === :tikz
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :tikz is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:tikz}(to_tikz(x; standalone, component, caption, boson_style))
    elseif format === :dot
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :dot is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:dot}(to_dot(x; graph_name, component, caption))
    elseif format === :svg
        (x isa DiagramExpr || x isa DisplayDocument) || throw(
            ArgumentError(
                "render format :svg is only supported for DiagramExpr (got $(typeof(x))); use :plain, :latex, or :typst",
            ),
        )
        return Rendered{:svg}(to_svg(x; width, height, columns, component, caption))
    end
    return throw(
        ArgumentError(
            "unknown render format :$format; expected :plain, :latex, :typst, :tikz, :dot, or :svg",
        ),
    )
end
