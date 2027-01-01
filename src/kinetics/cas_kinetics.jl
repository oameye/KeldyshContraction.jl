# Layer 4: Direct `DiagramExpr` -> Wigner -> Kinetic -> Collision Pipeline,
# Algebraic `CollisionKernel` operations (including per-channel `dilute_limit`,
# `classical_limit`, `regular_branch`, `pinch_branch`, `sector`, `coeff`),
# `Quasiparticle`, `MomentumGrid`, `project(..., grid=...)`,
# and unified `collective_mode_poles` for `ResummedLine`.

#########################
#  Package-Owned AD-Safe Scalar Evaluator (bridged by ext/KeldyshForwardDiffExt.jl)
#########################

function _eval_coeff(::Type{T}, c::ExactNum)::T where {T<:Number}
    return ExactScalars.evaluate(T, c)
end

#########################
#  Direct DiagramExpr -> Wigner -> Kinetic -> Collision Pipeline (Zero Re-Lowering)
#########################

"""
    wigner_transform(d::DiagramExpr{MomentumRep, Role}; gradient_order=Val(0))
    wigner_transform(d::DiagramExpr{CoordinateRep, Role}; gradient_order=Val(0))

Promote a [`DiagramExpr`](@ref) directly to Wigner representation
`DiagramExpr{WignerRep{O}, Role}` with zero re-lowering.

Preserves exact contour provenance (`BasisNormalization`), symbolic weights, kernels,
tensors, and graph topology.
"""
function wigner_transform(
    d::DiagramExpr{MomentumRep,Role}; gradient_order::Union{Val,Integer}=Val(0)
) where {Role<:AbstractDiagramRole}
    O = gradient_order isa Val ? _val_int(gradient_order) : Int(gradient_order)
    (O == 0 || O == 1 || O == 2) || throw(
        ArgumentError(
            "unsupported Wigner gradient order $O; supported orders are 0, 1, 2 (or Val(0), Val(1), Val(2))",
        ),
    )
    return _wigner_transform_momentum(d, Val(O))
end

@inline _val_int(::Val{O}) where {O} = Int(O)

function _wigner_transform_momentum(
    d::DiagramExpr{MomentumRep,Role}, ::Val{O}
)::DiagramExpr{WignerRep{O},Role} where {Role<:AbstractDiagramRole,O}
    out = Dict{DiagramKey{WignerRep{O}},WeightExpr}()
    sizehint!(out, length(d.terms))
    for (k, w) in d.terms
        iszero(w) && continue
        out[DiagramKey{WignerRep{O}}(k.graph, k.momentum)] = w
    end
    return DiagramExpr{WignerRep{O},Role}(
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed), d.free_action
    )
end

function wigner_transform(
    d::DiagramExpr{CoordinateRep,Role}; gradient_order::Union{Val,Integer}=Val(0)
) where {Role<:AbstractDiagramRole}
    return wigner_transform(fourier_transform(d); gradient_order=gradient_order)
end

@inline function _family_basis_norm(cm::ContourMeta, fam::FieldFamily)::BasisNormalization
    bkind = cm.basis_kind
    bkind === BasisKind.ContourPM && return UNIT_BASIS_NORMALIZATION
    is_f = fam.stats === FieldStatistics.Fermionic
    is_r = fam.self_conjugate
    if bkind === BasisKind.SymmetricRAK
        return basis_normalization(
            KeldyshContour(), SymmetricRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif bkind === BasisKind.AsymmetricRAK
        return basis_normalization(
            KeldyshContour(), AsymmetricRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif bkind === BasisKind.LarkinOvchinnikov
        return basis_normalization(
            KeldyshContour(), LarkinOvchinnikov(); is_fermion=is_f, is_real=is_r
        )
    elseif bkind === BasisKind.MajoranaRAK
        return basis_normalization(
            KeldyshContour(), MajoranaRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif bkind === BasisKind.Default
        return basis_normalization(
            KeldyshContour(), DefaultBasis(); is_fermion=is_f, is_real=is_r
        )
    end
    # Custom external AbstractContourBasis: compute per-family normalization from stored matrices.
    return basis_normalization(
        stored_contour(cm), stored_basis(cm); is_fermion=is_f, is_real=is_r
    )
end

@inline function _edge_basis_scale(
    norm::BasisNormalization, comp::PropagatorComponent.T
)::ExactNum
    comp === PropagatorComponent.Keldysh && return norm.gk_scale
    comp === PropagatorComponent.Retarded && return norm.gr_scale
    comp === PropagatorComponent.Advanced && return norm.ga_scale
    return one(ExactNum)
end

@inline function _ext_self_energy_scale(
    norm::BasisNormalization, comp::PropagatorComponent.T
)::ExactNum
    comp === PropagatorComponent.Keldysh && return norm.sigmak_to_phys
    comp === PropagatorComponent.Retarded && return norm.gr_scale
    comp === PropagatorComponent.Advanced && return norm.ga_scale
    return one(ExactNum)
end

@inline function _diagram_edge_to_kinetic_line(
    e::PropagatorEdge,
    mom::LinearMomentum,
    comp_ext::PropagatorComponent.T=PropagatorComponent.Retarded,
    leg1_site::UInt16=UInt16(0),
    leg2_site::UInt16=UInt16(0),
)::Tuple{KineticLine{Mixed},Int8,Int8,PropagatorComponent.T}
    comp = e.spec.component
    p_out = Position(Int(e.src_site))
    p_in = Position(Int(e.dst_site))
    reg_shift =
        if e.src_site == e.dst_site &&
            (comp === PropagatorComponent.Retarded || comp === PropagatorComponent.Advanced)
            Int8(Int(e.src_field.reg) - Int(e.dst_field.reg))
        else
            Int8(0)
        end
    # For self-conjugate fields (RealBoson / Majorana), graph canonicalization folds
    # G^A(u, v) into ±G^R(v, u). In single-pole quasiparticle kinetics, G^A(ω, p) = (G^R(ω, p))^*
    # requires restoring backward causal edges (leg2 -> leg1, or all non-tadpole edges in Σ^A)
    # back to KineticAdvanced so Σ^R - Σ^A and R*R + A*A cancel principal-value parts identically.
    if comp === PropagatorComponent.Retarded &&
        e.src_field.family.self_conjugate &&
        leg1_site != leg2_site &&
        e.src_site == leg2_site &&
        e.dst_site == leg1_site
        flip_sgn =
            e.src_field.family.stats === FieldStatistics.Fermionic ? Int8(-1) : Int8(1)
        return KineticLine{Mixed}(
            e.src_field.family,
            p_in,
            p_out,
            -reg_shift,
            -mom,
            KineticAdvanced,
            NoStatisticalWeight,
        ),
        Int8(0), flip_sgn,
        PropagatorComponent.Advanced
    end
    if comp === PropagatorComponent.Keldysh
        return KineticLine{Mixed}(
            e.src_field.family,
            p_out,
            p_in,
            reg_shift,
            mom,
            KineticSpectral,
            DistributionWeight,
        ),
        Int8(1), Int8(1),
        PropagatorComponent.Keldysh
    elseif comp === PropagatorComponent.Retarded
        return KineticLine{Mixed}(
            e.src_field.family,
            p_out,
            p_in,
            reg_shift,
            mom,
            KineticRetarded,
            NoStatisticalWeight,
        ),
        Int8(0), Int8(1),
        PropagatorComponent.Retarded
    elseif comp === PropagatorComponent.Advanced
        return KineticLine{Mixed}(
            e.src_field.family,
            p_out,
            p_in,
            reg_shift,
            mom,
            KineticAdvanced,
            NoStatisticalWeight,
        ),
        Int8(0), Int8(1),
        PropagatorComponent.Advanced
    else
        return KineticLine{Mixed}(
            e.src_field.family,
            p_out,
            p_in,
            reg_shift,
            mom,
            KineticSpectral,
            NoStatisticalWeight,
        ),
        Int8(0), Int8(1),
        comp
    end
end

"""
Value of background fields in units of their physical amplitude: φ_q = 0 and φ_c = √2 φ (φ in
AsymmetricRAK), as in [`substitute`](@ref) of an action.
"""
function background_amplitude(contour::ContourMeta, cfields::Vector{CFieldAtom})::Coeff
    amplitude = one(Coeff)
    for cf in cfields
        is_unbranched(cf.branch) && continue
        cf.branch.slot == ROTATED_FIRST.slot && return zero(Coeff)
        contour.basis_kind === BasisKind.AsymmetricRAK || (amplitude *= SQRT2)
    end
    return amplitude
end

function _split_coeff_for_lowering(
    c::Coeff, cfields::Vector{CFieldAtom}, dim_vars::Set{Symbol}
)::Vector{Tuple{Coeff,ParameterMonomial,Coeff}}
    out = Tuple{Coeff,ParameterMonomial,Coeff}[]
    for term in ExactScalars.terms(c)
        vars = ExactScalars.variables(term)
        powers = ParameterPower[]
        for cf in cfields
            sym = if cf.orientation === Orientation.Barred
                Symbol(cf.family.name, :_bar)
            else
                cf.family.name
            end
            push!(powers, ParameterPower(sym, 1))
        end
        coupling_factor = one(Coeff)
        dim_factor = one(Coeff)
        for v in vars
            s = Symbol(string(v))
            e = last(ExactScalars.order_bounds(term, v))
            cv = Coeff(v)
            if !(s in dim_vars) && isone(denominator(e)) && e > 0
                push!(powers, ParameterPower(s, Int(numerator(e))))
                coupling_factor = coupling_factor * (cv^Int(numerator(e)))
            else
                dim_factor = dim_factor * (cv^e)
            end
        end
        scalar_part = term / (coupling_factor * dim_factor)
        pm = isempty(powers) ? one(ParameterMonomial) : ParameterMonomial(powers)
        push!(out, (scalar_part, pm, dim_factor))
    end
    return out
end

function _diagram_expr_to_kinetic_sectors(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}
)::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}}
    # Auto-rotate ContourPM self-energies to rotated RAK/LO basis before kinetic lowering
    if Σ.contour.basis_kind === BasisKind.ContourPM
        is_f = !isempty(Σ.families) && Σ.families[1].stats === FieldStatistics.Fermionic
        is_r = !isempty(Σ.families) && Σ.families[1].self_conjugate
        dst = if is_f
            (is_r ? STORED_MAJORANA_RAK : STORED_LARKIN_OVCHINNIKOV)
        else
            STORED_SYMMETRIC_RAK
        end
        Σ = wigner_transform(
            change_basis(
                DiagramExpr{MomentumRep,SelfEnergyRole}(
                    Dict{DiagramKey{MomentumRep},WeightExpr}(
                        DiagramKey{MomentumRep}(k.graph, k.momentum) => w for
                        (k, w) in Σ.terms
                    ),
                    Σ.is_physical,
                    copy(Σ.families),
                    Σ.contour,
                    copy(Σ.resummed),
                    Σ.free_action,
                ),
                dst,
            );
            gradient_order=Val(0),
        )
    end

    ctx = HomogeneousWignerContext()
    norm = Σ.contour.norm
    dim_vars = Set{Symbol}()

    # Group lowered terms by ParameterMonomial so multi-coupling actions preserve every sector!
    grouped = Dict{
        ParameterMonomial,
        Tuple{
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            Int,
        },
    }()

    target_fam = nothing

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        length(g.legs) == 2 || throw(
            ArgumentError(
                "kinetic lowering requires a 2-leg SelfEnergyRole diagram, got $(length(g.legs)) legs",
            ),
        )
        Int(flow.n_external) == 1 || throw(
            ArgumentError(
                "homogeneous kinetic lowering requires 1 external momentum, got $(flow.n_external)",
            ),
        )
        comp = _two_point_component(g, SelfEnergyRole)
        (
            comp === PropagatorComponent.Keldysh ||
            comp === PropagatorComponent.Retarded ||
            comp === PropagatorComponent.Advanced
        ) || continue

        leg_fam = g.legs[1].field.family
        isequal(leg_fam, g.legs[2].field.family) || throw(
            ArgumentError(
                "kinetic lowering requires diagonal external leg families, got $(leg_fam) vs $(g.legs[2].field.family)",
            ),
        )
        leg_kms = kms_statistics(leg_fam)
        if !(leg_kms isa PeriodicKMS || leg_kms isa AntiperiodicKMS)
            throw(
                ArgumentError(
                    "homogeneous quantum quasiparticle collision_kernel requires PeriodicKMS or AntiperiodicKMS statistics; got $(typeof(leg_kms)) on `$(leg_fam.name)`. Use `compile(Σ, domain; lines)` or MSR/Martin-Siggia-Rose equations directly",
                ),
            )
        end
        if !leg_fam.self_conjugate &&
            g.legs[1].field.orientation === g.legs[2].field.orientation
            throw(
                ArgumentError(
                    "homogeneous normal-state quasiparticle collision_kernel does not support anomalous external self-energy legs on `$(leg_fam.name)`",
                ),
            )
        end
        if target_fam === nothing
            target_fam = leg_fam
        elseif !isequal(target_fam, leg_fam)
            throw(
                ArgumentError(
                    "self-energy mixes multiple target families ($(target_fam) and $(leg_fam)); select a single target family first",
                ),
            )
        end

        n_edges = length(g.edges)
        lines = KineticLine{Mixed}[]
        sizehint!(lines, n_edges)
        keldysh_count = Int8(0)
        edge_scale = one(ExactNum)
        flip_sign = Int8(1)
        leg1_site = g.legs[1].site
        leg2_site = g.legs[2].site
        @inbounds for i in 1:n_edges
            e = g.edges[i]
            if e.spec.role === LineRole.Disorder
                # Static quenched disorder line (ω_q = 0, no distribution function):
                # contributes a static momentum-transfer factor without entering frequency reduction.
                continue
            end
            if e.spec.role === LineRole.Kernel && !e.spec.is_static
                # Dynamic colored-bath kernel D^R, D^A, D^K from `influence_action`:
                # lower as a bosonic bath line carrying its own thermal/bath occupation n_D(q).
                bath_fam = FieldFamily{Mixed}(
                    e.spec.name,
                    FieldIndices(),
                    FieldStatistics.Bosonic,
                    true,
                    0,
                    FieldKindTag.RealBoson,
                )
                b_out = Position(Int(e.src_site))
                b_in = Position(Int(e.dst_site))
                bmom = flow.edge_flows[i].spatial
                bcomp = e.spec.component
                if bcomp === PropagatorComponent.Keldysh
                    if leg1_site != leg2_site &&
                        e.src_site == leg2_site &&
                        e.dst_site == leg1_site
                        push!(
                            lines,
                            KineticLine{Mixed}(
                                bath_fam,
                                b_in,
                                b_out,
                                Int8(0),
                                -bmom,
                                KineticSpectral,
                                DistributionWeight,
                            ),
                        )
                    else
                        push!(
                            lines,
                            KineticLine{Mixed}(
                                bath_fam,
                                b_out,
                                b_in,
                                Int8(0),
                                bmom,
                                KineticSpectral,
                                DistributionWeight,
                            ),
                        )
                    end
                    keldysh_count += Int8(1)
                elseif bcomp === PropagatorComponent.Retarded
                    if leg1_site != leg2_site &&
                        e.src_site == leg2_site &&
                        e.dst_site == leg1_site
                        push!(
                            lines,
                            KineticLine{Mixed}(
                                bath_fam,
                                b_in,
                                b_out,
                                Int8(0),
                                -bmom,
                                KineticAdvanced,
                                NoStatisticalWeight,
                            ),
                        )
                    else
                        push!(
                            lines,
                            KineticLine{Mixed}(
                                bath_fam,
                                b_out,
                                b_in,
                                Int8(0),
                                bmom,
                                KineticRetarded,
                                NoStatisticalWeight,
                            ),
                        )
                    end
                elseif bcomp === PropagatorComponent.Advanced
                    push!(
                        lines,
                        KineticLine{Mixed}(
                            bath_fam,
                            b_out,
                            b_in,
                            Int8(0),
                            bmom,
                            KineticAdvanced,
                            NoStatisticalWeight,
                        ),
                    )
                else
                    push!(
                        lines,
                        KineticLine{Mixed}(
                            bath_fam,
                            b_out,
                            b_in,
                            Int8(0),
                            bmom,
                            KineticSpectral,
                            NoStatisticalWeight,
                        ),
                    )
                end
                continue
            end
            if is_equal_time_line(e.spec)
                # 1 = ∫dω/2π A(ω): a spectral line that carries no occupation
                push!(
                    lines,
                    KineticLine{Mixed}(
                        e.src_field.family,
                        Position(Int(e.src_site)),
                        Position(Int(e.dst_site)),
                        Int8(0),
                        flow.edge_flows[i].spatial,
                        KineticSpectral,
                        NoStatisticalWeight,
                    ),
                )
                continue
            end
            if e.spec.role === LineRole.Kernel ||
                e.spec.role === LineRole.Resummed ||
                e.spec.role === LineRole.Custom ||
                e.spec.is_static
                throw(
                    ArgumentError(
                        "homogeneous quasiparticle kinetic lowering does not support $(e.spec.role) / static edge $(e.spec.name); use `compile(Σ, domain; lines)` or `kinetic_kernel(Σ)` for static non-local V(q) / resummed diagrams",
                    ),
                )
            end
            src_kms = kms_statistics(e.src_field.family)
            dst_kms = kms_statistics(e.dst_field.family)
            if !(
                (src_kms isa PeriodicKMS || src_kms isa AntiperiodicKMS) &&
                (dst_kms isa PeriodicKMS || dst_kms isa AntiperiodicKMS)
            )
                throw(
                    ArgumentError(
                        "homogeneous quantum quasiparticle collision_kernel requires PeriodicKMS or AntiperiodicKMS propagator edges; got $(typeof(src_kms)) / $(typeof(dst_kms)) on $(e.spec.name)",
                    ),
                )
            end
            if !e.src_field.family.self_conjugate &&
                e.src_field.orientation === e.dst_field.orientation
                throw(
                    ArgumentError(
                        "homogeneous normal-state quasiparticle collision_kernel does not support anomalous propagator edge $(e.spec.name) (`F`/`Fbar`); use `compile(Σ, domain; lines)`",
                    ),
                )
            end
            line, is_k, fsgn, eff_comp = _diagram_edge_to_kinetic_line(
                e, flow.edge_flows[i].spatial, comp, leg1_site, leg2_site
            )
            push!(lines, line)
            keldysh_count += is_k
            flip_sign *= fsgn
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, eff_comp)
        end

        ext_norm = _family_basis_norm(Σ.contour, leg_fam)
        ext_scale = _ext_self_energy_scale(ext_norm, comp)
        phase = (-im)^Int(keldysh_count) * Int(flip_sign)
        vord = Int(g.n_vertices)

        # Split exact WeightExpr into coupling monomial sectors, preserving derivative kinematics
        # and refusing to silently drop KernelAtom, TensorAtom, or non-trivial DimPoly factors!
        for (fkey, coeff_val) in w.terms
            iszero(coeff_val) && continue
            isempty(fkey.kernels) || throw(
                ArgumentError(
                    "kinetic lowering cannot drop non-local KernelAtom $(fkey.kernels[1]); use `compile(Σ, domain; lines)`",
                ),
            )
            isempty(fkey.tensors) || throw(
                ArgumentError(
                    "kinetic lowering cannot drop uncontracted TensorAtom $(fkey.tensors[1]); contract tensors first",
                ),
            )
            kterm = KineticTerm{Mixed}(
                KineticMonomial(lines),
                g.topology,
                flow.basis,
                flow.basis[1],
                MomentumPolynomial(fkey.mom_monomial, one(ComplexRationals)),
            )
            scaled =
                coeff_val *
                ext_scale *
                edge_scale *
                exact_scalar(phase) *
                background_amplitude(Σ.contour, fkey.cfields)
            iszero(scaled) && continue
            pieces = _split_coeff_for_lowering(scaled, fkey.cfields, dim_vars)
            for (scalar_part, pm, dim_part) in pieces
                isone(dim_part) || throw(
                    ArgumentError(
                        "kinetic lowering cannot silently drop negative/fractional symbolic factor $(dim_part); substitute its value via `substitute(Σ, ...)` first",
                    ),
                )
                is_rational_scalar(scalar_part) || throw(
                    ArgumentError(
                        "kinetic frequency reduction requires rational numerical prefactors per coupling sector; got $(scalar_part)",
                    ),
                )
                num_val = to_complex_rational(scalar_part)
                iszero(num_val) && continue
                if !haskey(grouped, pm)
                    grouped[pm] = (
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        vord,
                    )
                end
                k_expr, r_expr, a_expr, _old_ord = grouped[pm]
                if comp === PropagatorComponent.Keldysh
                    push!(k_expr, kterm, num_val)
                elseif comp === PropagatorComponent.Retarded
                    push!(r_expr, kterm, num_val)
                else
                    push!(a_expr, kterm, num_val)
                end
            end
        end
    end

    target_fam === nothing &&
        throw(ArgumentError("cannot lower an empty SelfEnergy DiagramExpr to kinetics"))

    result = KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}[]
    for pm in stable_sort_by!(collect(keys(grouped)), string)
        k_expr, r_expr, a_expr, vord = grouped[pm]
        push!(result, KineticSelfEnergy(k_expr, r_expr, a_expr, vord, pm, target_fam, ctx))
    end
    return result
end

"""
    kinetic_expression(Σ::DiagramExpr{WignerRep{0}, SelfEnergyRole})
    kinetic_expression(Σ::DiagramExpr{MomentumRep, SelfEnergyRole})

Lower a single-coupling-sector unified `DiagramExpr` self-energy directly to a
`KineticSelfEnergy`, honoring `Σ.contour.norm` (`BasisNormalization`) and derivative kinematics.
For multi-coupling actions, select a sector first via `Σ[g^2]` or call `kinetic_kernel(Σ)`.
"""
function kinetic_expression(Σ::DiagramExpr{WignerRep{0},SelfEnergyRole})
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("empty self-energy cannot produce kinetic expression"))
    length(sectors) == 1 && return only(sectors)
    return throw(
        ArgumentError(
            "kinetic_expression expects a single coupling sector (found $(length(sectors)) sectors); select one via `Σ[g^2]` or call `kinetic_kernel(Σ)` directly",
        ),
    )
end

function kinetic_expression(Σ::DiagramExpr{MomentumRep,SelfEnergyRole})
    return kinetic_expression(wigner_transform(Σ; gradient_order=Val(0)))
end

function off_shell_collision(Σ::DiagramExpr{WignerRep{0},SelfEnergyRole})
    return off_shell_collision(kinetic_expression(Σ))
end
function off_shell_collision(Σ::DiagramExpr{MomentumRep,SelfEnergyRole})
    return off_shell_collision(kinetic_expression(Σ))
end

function spectral_dispersive(Σ::DiagramExpr{WignerRep{0},SelfEnergyRole})
    return spectral_dispersive(off_shell_collision(Σ))
end
function spectral_dispersive(Σ::DiagramExpr{MomentumRep,SelfEnergyRole})
    return spectral_dispersive(off_shell_collision(Σ))
end

#########################
#  Algebraic Operations, Pinch Branches & Limits on CollisionKernel
#########################

function Base.zero(
    a::CollisionKernelData{K,V,S,G,Ctx,Tag}
) where {K,V,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    return CollisionKernelData{K,V,S,G,Ctx,Tag}(
        Dict{K,V}(), a.order, a.target, a.parameter, a.context
    )
end
Base.iszero(a::CollisionKernelData) = isempty(a.terms)

function Base.:+(
    a::CollisionKernel{C1,S,G,Ctx}, b::CollisionKernel{C2,S,G,Ctx}
) where {C1<:Number,C2<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    isequal(a.target, b.target) || throw(
        ArgumentError(
            "cannot add CollisionKernels with different target families: $(a.target) vs $(b.target)",
        ),
    )
    isequal(a.context, b.context) || throw(
        ArgumentError("cannot add CollisionKernels with incompatible Wigner contexts")
    )
    D = promote_type(C1, C2)
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{D,S}}()
    for (sec, poly) in a.terms
        out[sec] = one(D) * poly
    end
    for (sec, poly) in b.terms
        promoted = one(D) * poly
        if haskey(out, sec)
            combined = out[sec] + promoted
            if iszero(combined)
                delete!(out, sec)
            else
                out[sec] = combined
            end
        elseif !iszero(promoted)
            out[sec] = promoted
        end
    end
    pm = a.parameter == b.parameter ? a.parameter : one(ParameterMonomial)
    ord = max(a.order, b.order)
    return CollisionKernel{D,S,G,Ctx}(out, ord, a.target, pm, a.context)
end

function Base.:-(a::CollisionKernel{C,S,G,Ctx}) where {C<:Number,S<:Statistics,G,Ctx}
    return (-one(C)) * a
end

function Base.:-(
    a::CollisionKernel{C1,S,G,Ctx}, b::CollisionKernel{C2,S,G,Ctx}
) where {C1<:Number,C2<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return a + (-b)
end

function Base.:*(
    c::Number, a::CollisionKernel{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    D = promote_type(typeof(c), C)
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{D,S}}()
    if !iszero(c)
        for (sec, poly) in a.terms
            scaled = convert(D, c) * poly
            iszero(scaled) || (out[sec] = scaled)
        end
    end
    return CollisionKernel{D,S,G,Ctx}(out, a.order, a.target, a.parameter, a.context)
end
Base.:*(a::CollisionKernel, c::Number) = c * a

function _target_param_monomial(x)::ParameterMonomial
    x isa ParameterMonomial && return x
    x isa Symbol && return ParameterMonomial(x)
    if x isa Number
        isone(x) && return one(ParameterMonomial)
        throw(ArgumentError("expected coupling monomial or `1`, got number $x"))
    end
    if x isa Coeff
        pieces = _split_coeff_for_lowering(x, CFieldAtom[], Set{Symbol}())
        length(pieces) == 1 ||
            throw(ArgumentError("expected a single coupling monomial, got $(x)"))
        return pieces[1][2]
    end
    return parameter_monomial(x)
end

function map_coefficients(
    f, C::CollisionKernel{T,S,G,Ctx}
) where {T<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    mapped_entries = Tuple{
        CollisionKernelSector{S},Vector{Pair{OccupationMonomial{S},Any}}
    }[]
    VT = Union{}
    for (sec, poly) in C.terms
        pairs_sec = Pair{OccupationMonomial{S},Any}[]
        for (m, v) in poly
            nv = f(v)
            iszero(nv) && continue
            VT = VT === Union{} ? typeof(nv) : promote_type(VT, typeof(nv))
            push!(pairs_sec, m => nv)
        end
        isempty(pairs_sec) || push!(mapped_entries, (sec, pairs_sec))
    end
    RT = VT === Union{} ? T : VT
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{RT,S}}()
    for (sec, pairs_sec) in mapped_entries
        typed = Pair{OccupationMonomial{S},RT}[m => convert(RT, v) for (m, v) in pairs_sec]
        out[sec] = OccupationPolynomial{RT,S}(typed)
    end
    return CollisionKernel{RT,S,G,Ctx}(out, C.order, C.target, C.parameter, C.context)
end

"""
    sector(C::CollisionKernel, mono)
    C[mono]

Extract all collision-kernel terms matching the exact coupling monomial `mono`
(e.g. `C[g^2]`, `C[g * γ]`).
"""
function sector(
    C::CollisionKernel{T,S,G,Ctx}, mono
) where {T<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    pm = _target_param_monomial(mono)
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{T,S}}()
    for (sec, poly) in C.terms
        sec.parameter == pm && (out[sec] = poly)
    end
    return CollisionKernel{T,S,G,Ctx}(out, C.order, C.target, pm, C.context)
end

function Base.getindex(C::CollisionKernel, mono)
    return sector(C, mono)
end

function coeff(
    C::CollisionKernel{T,S,G,Ctx}, mono
) where {T<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    pm = _target_param_monomial(mono)
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{T,S}}()
    one_pm = one(ParameterMonomial)
    for (sec, poly) in C.terms
        sec.parameter == pm || continue
        stripped = CollisionKernelSector{S}(
            one_pm, sec.basis, sec.external_momentum, sec.kinematic, sec.support
        )
        out[stripped] = haskey(out, stripped) ? (out[stripped] + poly) : poly
    end
    return CollisionKernel{T,S,G,Ctx}(out, C.order, C.target, one_pm, C.context)
end

"""
    dilute_limit(C::CollisionKernel)

Take the per-channel dilute (Maxwell-Boltzmann, `n ≪ 1`) limit of a `CollisionKernel`.

Operates **independently on each scattering channel (sector)**, retaining the minimum-degree
occupation monomials within that channel (`1 ± n -> 1`) so lower-body and higher-body
channels (e.g. 1-body pump + 2-body loss) are both preserved accurately.
"""
function dilute_limit(
    C::CollisionKernel{T,S,G,Ctx}
) where {T<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{T,S}}()
    for (sec, poly) in C.terms
        isempty(poly) && continue
        min_deg = minimum(m -> length(first(m)), poly)
        kept = Pair{OccupationMonomial{S},T}[
            m => v for (m, v) in poly if length(m) == min_deg
        ]
        if !isempty(kept)
            out[sec] = OccupationPolynomial{T,S}(kept)
        end
    end
    return CollisionKernel{T,S,G,Ctx}(out, C.order, C.target, C.parameter, C.context)
end

"""
    classical_limit(C::CollisionKernel)

Take the per-channel classical wave (`n ≫ 1`, Zakharov wave-kinetic) limit of a
`CollisionKernel`, retaining the highest-degree occupation monomials within each scattering
channel.
"""
function classical_limit(
    C::CollisionKernel{T,S,G,Ctx}
) where {T<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{T,S}}()
    for (sec, poly) in C.terms
        isempty(poly) && continue
        max_deg = maximum(m -> length(first(m)), poly)
        kept = Pair{OccupationMonomial{S},T}[
            m => v for (m, v) in poly if length(m) == max_deg
        ]
        if !isempty(kept)
            out[sec] = OccupationPolynomial{T,S}(kept)
        end
    end
    return CollisionKernel{T,S,G,Ctx}(out, C.order, C.target, C.parameter, C.context)
end

"""
    regular_branch(x)

Return the finite regular collision branch of a `ReducedFrequencyCollision` (compiled to a
`CollisionKernel`) or a `CollisionKernel`.
"""
regular_branch(C::CollisionKernel) = C
function regular_branch(R::ReducedFrequencyCollision)
    return kinetic_kernel(resolved_only(R))
end

"""
    pinch_branch(x)

Return the causal-pinch / unresolved Trotter branch of a `ReducedFrequencyCollision` (or an
empty `NamedTuple` for a regular `CollisionKernel`).
"""
function pinch_branch(R::ReducedFrequencyCollision)
    return (; blocked=reduced_blocked_terms(R), unresolved=reduced_trotter_terms(R))
end
function pinch_branch(::CollisionKernel{T,S}) where {T,S}
    return (; blocked=Dict{ParameterMonomial,Int}(), unresolved=Tuple[])
end

#########################
#  Quasiparticle Spectral Model
#########################

"""Strict zero-width spectral model `A(ω) = 2π δ(ω - ε_p)` of the kinetic engine."""
struct StrictQuasiparticle <: AbstractSpectralModel end

#########################
#  Direct collision_kernel on DiagramExpr & Extended QExpr pinch/spectral Contract
#########################

function _compile_qp_kinetic_sector(KΣ::KineticSelfEnergy, ::RegularPinch)
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    occ = reduce_occupations(resolved_only(R))
    return kinetic_kernel(quotient_momenta(occ))
end

function _compile_qp_kinetic_sector(KΣ::KineticSelfEnergy, ::StrictPinch)
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    return kinetic_kernel(R)
end

function _compile_qp_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    pinch::Union{StrictPinch,RegularPinch},
)
    acc = _compile_qp_kinetic_sector(sectors[1], pinch)
    for i in 2:length(sectors)
        acc = acc + _compile_qp_kinetic_sector(sectors[i], pinch)
    end
    return acc
end

const _QPSpectralArg = Union{Nothing,StrictQuasiparticle,Type{StrictQuasiparticle}}
const _FiniteWidthSpectralArg = Union{Type{<:AbstractSpectralModel},AbstractSpectralModel}

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::StrictPinch,
)
    return _compile_qp_sectors(sectors, StrictPinch())
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::RegularPinch,
)
    return _compile_qp_sectors(sectors, RegularPinch())
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::AllPinch,
)
    length(sectors) == 1 || throw(
        ArgumentError(
            "multi-coupling DiagramExpr collision compilation currently supports quasiparticle kernels (pinch=StrictPinch or RegularPinch); select a single sector via Σ[g^2] for finite-width or pinch=AllPinch",
        ),
    )
    return reduce_frequencies(spectral_dispersive(off_shell_collision(sectors[1])))
end

"""
    MultiSectorFiniteWidthCollision{C,S,G,Ctx}

Multi-coupling finite-width collision container holding one
`FiniteWidthFrequencyCollision` per coupling sector `ParameterMonomial`.
Supports `sector(mfw, m)`, `mfw[m]`, `evaluate(mfw, model; ω=...)`, `linearize`, and
`compile`.
"""
struct MultiSectorFiniteWidthCollision{C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    sectors::Dict{ParameterMonomial,FiniteWidthFrequencyCollision{C,S,G,Ctx}}
    order::Int
    target::FieldFamily{S}
end

function Base.isequal(
    a::MultiSectorFiniteWidthCollision, b::MultiSectorFiniteWidthCollision
)::Bool
    return a.order == b.order &&
           isequal(a.target, b.target) &&
           isequal(a.sectors, b.sectors)
end
function Base.:(==)(a::MultiSectorFiniteWidthCollision, b::MultiSectorFiniteWidthCollision)
    return isequal(a, b)
end
function Base.hash(m::MultiSectorFiniteWidthCollision, h::UInt)
    return hash(
        MultiSectorFiniteWidthCollision, hash(m.sectors, hash(m.target, hash(m.order, h)))
    )
end

Base.length(m::MultiSectorFiniteWidthCollision) = length(m.sectors)
Base.isempty(m::MultiSectorFiniteWidthCollision) = isempty(m.sectors)
target_family(m::MultiSectorFiniteWidthCollision) = m.target
function sector(m::MultiSectorFiniteWidthCollision, mono)
    pm = _target_param_monomial(mono)
    haskey(m.sectors, pm) || throw(KeyError(pm))
    return m.sectors[pm]
end
Base.getindex(m::MultiSectorFiniteWidthCollision, mono) = sector(m, mono)
function Base.show(io::IO, m::MultiSectorFiniteWidthCollision)
    print(
        io,
        "MultiSectorFiniteWidthCollision(order=",
        m.order,
        ", target=",
        name(m.target),
        ", sectors=",
        length(m.sectors),
        ")",
    )
    return nothing
end

function evaluate(
    mfw::MultiSectorFiniteWidthCollision,
    model::AbstractSpectralModel;
    ω::Union{Nothing,Real}=nothing,
)
    out = Dict{ParameterMonomial,Any}()
    for (pm, fw) in mfw.sectors
        # Skip zero / purely dispersive sectors with no resolved spectral lines (e.g. 1-loop Hartree)
        has_lines =
            any(
                t -> finite_width_reduction_kind(first(t)) !== FiniteWidthUnsupported,
                fw.offset.terms,
            ) || any(
                t -> finite_width_reduction_kind(first(t)) !== FiniteWidthUnsupported,
                fw.distribution_coefficient.terms,
            )
        has_lines || continue
        try
            out[pm] = evaluate(fw, model; ω=ω)
        catch e
            e isa ArgumentError && occursin("no resolved spectral lines", e.msg) && continue
            rethrow()
        end
    end
    return out
end

function linearize(
    mfw::MultiSectorFiniteWidthCollision,
    model::AbstractSpectralModel,
    bg;
    response=nothing,
    ω::Union{Nothing,Real}=nothing,
)
    out = Dict{ParameterMonomial,Any}()
    for (pm, fw) in mfw.sectors
        try
            out[pm] = linearize(fw, model, bg; response=response, ω=ω)
        catch e
            e isa ArgumentError && occursin("no resolved spectral lines", e.msg) && continue
            rethrow()
        end
    end
    return out
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_FiniteWidthSpectralArg,
    ::StrictPinch,
)
    if length(sectors) == 1
        return finite_width_frequency_collision(
            spectral_dispersive(off_shell_collision(sectors[1]))
        )
    end
    out = Dict{
        ParameterMonomial,
        FiniteWidthFrequencyCollision{ComplexRationals,Mixed,0,HomogeneousWignerContext},
    }()
    max_ord = 0
    for kse in sectors
        fw = finite_width_frequency_collision(spectral_dispersive(off_shell_collision(kse)))
        out[parameters(kse)] = fw
        max_ord = max(max_ord, order(kse))
    end
    return MultiSectorFiniteWidthCollision{
        ComplexRationals,Mixed,0,HomogeneousWignerContext
    }(
        out, max_ord, target_family(sectors[1])
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral::_FiniteWidthSpectralArg,
    ::RegularPinch,
)
    return throw(
        ArgumentError(
            "pinch=RegularPinch() is only supported for strict-quasiparticle kinetics, not spectral=$spectral",
        ),
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral::_FiniteWidthSpectralArg,
    ::AllPinch,
)
    return throw(
        ArgumentError(
            "pinch=AllPinch() is only supported for strict-quasiparticle kinetics, not spectral=$spectral",
        ),
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral,
    ::AbstractPinchPolicy,
)
    return throw(ArgumentError("unsupported spectral argument $(spectral)"))
end

"""
    NonlocalKernelFactor(name, momentum)

Momentum-dependent static interaction or disorder form factor `name(momentum)` carried by a
`NonlocalCollisionKernel` term.
"""
struct NonlocalKernelFactor
    name::Symbol
    momentum::LinearMomentum
end

function Base.isequal(a::NonlocalKernelFactor, b::NonlocalKernelFactor)::Bool
    return a.name === b.name && isequal(a.momentum, b.momentum)
end
Base.:(==)(a::NonlocalKernelFactor, b::NonlocalKernelFactor) = isequal(a, b)
function Base.hash(x::NonlocalKernelFactor, h::UInt)
    return hash(NonlocalKernelFactor, hash(x.momentum, hash(x.name, h)))
end
function Base.isless(a::NonlocalKernelFactor, b::NonlocalKernelFactor)::Bool
    a.name === b.name || return isless(a.name, b.name)
    return _vec_isless(a.momentum.coefficients, b.momentum.coefficients)
end

"""
    NonlocalCollisionTerm{C,S}

One frequency-reduced non-local collision term combining a `CollisionKernelSector`,
a sorted list of static momentum-transfer form factors (`V(q)` / `D_imp(q)`), and an
`OccupationPolynomial`.
"""
struct NonlocalCollisionTerm{C<:Number,S<:Statistics}
    sector::CollisionKernelSector{S}
    kernels::Vector{NonlocalKernelFactor}
    polynomial::OccupationPolynomial{C,S}
end

function Base.isequal(a::NonlocalCollisionTerm, b::NonlocalCollisionTerm)::Bool
    return isequal(a.sector, b.sector) &&
           isequal(a.kernels, b.kernels) &&
           isequal(a.polynomial, b.polynomial)
end
Base.:(==)(a::NonlocalCollisionTerm, b::NonlocalCollisionTerm) = isequal(a, b)
function Base.hash(t::NonlocalCollisionTerm, h::UInt)
    return hash(
        NonlocalCollisionTerm, hash(t.polynomial, hash(t.kernels, hash(t.sector, h)))
    )
end

"""
    NonlocalCollisionKernel{C,S}

Collision kernel retaining explicit momentum-dependent static interaction form factors
`V(q)` (or momentum-dependent quenched disorder `D_imp(q)`). Compiles cleanly via
`compile(C_nl; grid, dispersion, V=..., D=..., params=...)`.
"""
struct NonlocalCollisionKernel{C<:Number,S<:Statistics}
    terms::Vector{NonlocalCollisionTerm{C,S}}
    order::Int
    target::FieldFamily{S}
end

function Base.isequal(a::NonlocalCollisionKernel, b::NonlocalCollisionKernel)::Bool
    return a.order == b.order && isequal(a.target, b.target) && isequal(a.terms, b.terms)
end
Base.:(==)(a::NonlocalCollisionKernel, b::NonlocalCollisionKernel) = isequal(a, b)
function Base.hash(C::NonlocalCollisionKernel, h::UInt)
    return hash(NonlocalCollisionKernel, hash(C.terms, hash(C.target, hash(C.order, h))))
end

Base.isempty(C::NonlocalCollisionKernel) = isempty(C.terms)
Base.length(C::NonlocalCollisionKernel) = length(C.terms)
target_family(C::NonlocalCollisionKernel) = C.target
order(C::NonlocalCollisionKernel) = C.order

function Base.show(io::IO, C::NonlocalCollisionKernel)
    print(
        io,
        "NonlocalCollisionKernel(order=",
        C.order,
        ", target=",
        name(C.target),
        ", terms=",
        length(C.terms),
        ")",
    )
    return nothing
end

function _has_static_nonlocal_kernel_edges(Σ::DiagramExpr)::Bool
    for (key, w) in Σ.terms
        iszero(w) && continue
        for e in key.graph.edges
            if e.spec.role === LineRole.Kernel && e.spec.is_static
                return true
            end
        end
    end
    return false
end

function _canonicalize_nonlocal_momentum(m::LinearMomentum)::LinearMomentum
    for c in m.coefficients
        iszero(c) && continue
        return c < 0 ? -m : m
    end
    return m
end

function _lower_nonlocal_collision_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}, pinch::AbstractPinchPolicy
)::NonlocalCollisionKernel{ComplexRationals,Mixed}
    kernel, pinched = lower_nonlocal_kernel(Σ)
    pinch isa StrictPinch &&
        !isempty(pinched) &&
        throw(
            ArgumentError(
                "non-local collision kernel encountered unresolved causal-frequency pinches; pass `pinch=RegularPinch` to keep regular sectors",
            ),
        )
    return kernel
end

"""
A frequency integral with a pinch, without its coupling: `integral` is the sector with the
denominators of a causal integral, or the state of an equal-time integral that has no value.
"""
struct PinchedIntegral{T}
    parameter::ParameterMonomial
    kernels::Vector{NonlocalKernelFactor}
    integral::T
end
function Base.isequal(a::PinchedIntegral, b::PinchedIntegral)::Bool
    return isequal(a.parameter, b.parameter) &&
           isequal(a.kernels, b.kernels) &&
           isequal(a.integral, b.integral)
end
Base.:(==)(a::PinchedIntegral, b::PinchedIntegral) = isequal(a, b)
function Base.hash(x::PinchedIntegral, h::UInt)
    return hash(PinchedIntegral, hash(x.integral, hash(x.kernels, hash(x.parameter, h))))
end

const CausalIntegral = Tuple{
    CanonicalFrequencySector{Mixed},Vector{CausalFrequencyDenominator{Mixed}}
}
const EqualTimeIntegral = TrotterFrequencyState{ComplexRationals,Mixed}

"""The pinched part of a collision integral, a linear combination of frequency integrals."""
struct PinchedPart
    causal::Dict{PinchedIntegral{CausalIntegral},ComplexRationals}
    equal_time::Dict{PinchedIntegral{EqualTimeIntegral},ComplexRationals}
end
function PinchedPart()
    return PinchedPart(
        Dict{PinchedIntegral{CausalIntegral},ComplexRationals}(),
        Dict{PinchedIntegral{EqualTimeIntegral},ComplexRationals}(),
    )
end

Base.length(P::PinchedPart)::Int = length(P.causal) + length(P.equal_time)
Base.isempty(P::PinchedPart)::Bool = length(P) == 0
function Base.isequal(a::PinchedPart, b::PinchedPart)::Bool
    return isequal(a.causal, b.causal) && isequal(a.equal_time, b.equal_time)
end
Base.:(==)(a::PinchedPart, b::PinchedPart) = isequal(a, b)
function Base.hash(P::PinchedPart, h::UInt)
    return hash(PinchedPart, hash(P.causal, hash(P.equal_time, h)))
end

function add_pinched!(terms::Dict{K,V}, key::K, c::V) where {K<:PinchedIntegral,V}
    total = get(terms, key, zero(V)) + c
    iszero(total) ? delete!(terms, key) : (terms[key] = total)
    return terms
end

"""Apply `f(parameter) -> (parameter, factor)` to the coupling of every integral."""
function map_couplings(f::F, P::PinchedPart)::PinchedPart where {F}
    return PinchedPart(map_couplings(f, P.causal), map_couplings(f, P.equal_time))
end
function map_couplings(f::F, terms::Dict{PinchedIntegral{T},V}) where {F,T,V}
    out = empty(terms)
    for (x, c) in terms
        parameter, factor = f(x.parameter)
        y = PinchedIntegral{T}(parameter, x.kernels, x.integral)
        add_pinched!(out, y, convert(V, factor * c))
    end
    return out
end
Base.:-(P::PinchedPart) = map_couplings(p -> (p, -1), P)
function Base.:+(a::PinchedPart, b::PinchedPart)::PinchedPart
    return PinchedPart(
        foldl((t, (x, c)) -> add_pinched!(t, x, c), b.causal; init=copy(a.causal)),
        foldl((t, (x, c)) -> add_pinched!(t, x, c), b.equal_time; init=copy(a.equal_time)),
    )
end
Base.:-(a::PinchedPart, b::PinchedPart) = a + (-b)

function sector(P::PinchedPart, m)::PinchedPart
    parameter = _target_param_monomial(m)
    return map_couplings(p -> (p, p == parameter ? 1 : 0), P)
end
function coeff(P::PinchedPart, m)::PinchedPart
    return map_couplings(_ -> (one(ParameterMonomial), 1), sector(P, m))
end
function substitute(P::PinchedPart, rules::Pair...)::PinchedPart
    num_rules, sym_rules = parameter_rules(rules)
    return map_couplings(p -> _substitute_param_monomial(p, num_rules, sym_rules), P)
end

"""Add the integrals of `R` that have a pinch."""
function add_pinched!(
    P::PinchedPart,
    R::ReducedFrequencyCollision,
    kernels::Vector{NonlocalKernelFactor}=NonlocalKernelFactor[],
)::PinchedPart
    for blocked in values(reduced_blocked_terms(R))
        s = canonical_frequency_sector(blocked)
        bare = CanonicalFrequencySector{Mixed}(
            one(ParameterMonomial), s.basis, s.external_momentum, s.kinematic, s.statistical
        )
        for term in causal_frequency_terms(blocked.expression)
            x = PinchedIntegral{CausalIntegral}(
                s.parameter, kernels, (bare, causal_frequency_denominators(term))
            )
            add_pinched!(
                P.causal, x, convert(ComplexRationals, causal_frequency_coefficient(term))
            )
        end
    end
    for state in reduced_trotter_terms(R)
        bare = EqualTimeIntegral(
            state.source,
            one(ComplexRationals),
            state.statistical,
            one(ParameterMonomial),
            state.active_line_indices,
            state.active_frequency_indices,
        )
        x = PinchedIntegral{EqualTimeIntegral}(state.parameter, kernels, bare)
        add_pinched!(P.equal_time, x, convert(ComplexRationals, state.coefficient))
    end
    return P
end

"""The regular non-local kernel of `Σ` and its pinched part."""
function lower_nonlocal_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}
)::Tuple{NonlocalCollisionKernel{ComplexRationals,Mixed},PinchedPart}
    ctx = HomogeneousWignerContext()
    dim_vars = Set{Symbol}()
    # Group by (ParameterMonomial, sorted static kernel factors) so every distinct V(q1)*V(q2)
    # channel reduces its dynamical matter lines cleanly via reduce_frequencies!
    GroupKey = Tuple{ParameterMonomial,Vector{NonlocalKernelFactor}}
    grouped = Dict{
        GroupKey,
        Tuple{
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext},
            Int,
        },
    }()
    target_fam = nothing
    max_vord = 0

    for (key, w) in Σ.terms
        iszero(w) && continue
        g = key.graph
        flow = key.momentum
        length(g.legs) == 2 || continue
        comp = _two_point_component(g, SelfEnergyRole)
        (
            comp === PropagatorComponent.Keldysh ||
            comp === PropagatorComponent.Retarded ||
            comp === PropagatorComponent.Advanced
        ) || continue
        leg_fam = g.legs[1].field.family
        target_fam === nothing && (target_fam = leg_fam)
        lines = KineticLine{Mixed}[]
        kfactors = NonlocalKernelFactor[]
        keldysh_count = Int8(0)
        edge_scale = one(ExactNum)
        flip_sign = Int8(1)
        leg1_site = g.legs[1].site
        leg2_site = g.legs[2].site
        for (i, e) in enumerate(g.edges)
            if (e.spec.role === LineRole.Kernel || e.spec.role === LineRole.Disorder) &&
                e.spec.is_static
                kmom = if e.spec.is_symmetric
                    _canonicalize_nonlocal_momentum(flow.edge_flows[i].spatial)
                else
                    flow.edge_flows[i].spatial
                end
                push!(kfactors, NonlocalKernelFactor(e.spec.name, kmom))
                continue
            end
            line, is_k, fsgn, eff_comp = _diagram_edge_to_kinetic_line(
                e, flow.edge_flows[i].spatial, comp, leg1_site, leg2_site
            )
            push!(lines, line)
            keldysh_count += is_k
            flip_sign *= fsgn
            enorm = _family_basis_norm(Σ.contour, e.src_field.family)
            edge_scale = edge_scale * _edge_basis_scale(enorm, eff_comp)
        end
        stable_sort!(kfactors)
        ext_norm = _family_basis_norm(Σ.contour, leg_fam)
        ext_scale = _ext_self_energy_scale(ext_norm, comp)
        phase = (-im)^Int(keldysh_count) * Int(flip_sign)
        vord = Int(g.n_vertices)
        max_vord = max(max_vord, vord)

        for (fkey, coeff_val) in w.terms
            iszero(coeff_val) && continue
            kterm = KineticTerm{Mixed}(
                KineticMonomial(lines),
                g.topology,
                flow.basis,
                flow.basis[1],
                MomentumPolynomial(fkey.mom_monomial, one(ComplexRationals)),
            )
            scaled =
                coeff_val *
                ext_scale *
                edge_scale *
                exact_scalar(phase) *
                background_amplitude(Σ.contour, fkey.cfields)
            iszero(scaled) && continue
            pieces = _split_coeff_for_lowering(scaled, fkey.cfields, dim_vars)
            for (scalar_part, pm, _) in pieces
                is_rational_scalar(scalar_part) || continue
                num_val = to_complex_rational(scalar_part)
                iszero(num_val) && continue
                gk = (pm, kfactors)
                if !haskey(grouped, gk)
                    grouped[gk] = (
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        KineticExpression{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
                            ctx
                        ),
                        vord,
                    )
                end
                eR, eA, eK, prev_ord = grouped[gk]
                if comp === PropagatorComponent.Retarded
                    push!(eR, kterm, num_val)
                elseif comp === PropagatorComponent.Advanced
                    push!(eA, kterm, num_val)
                else
                    push!(eK, kterm, num_val)
                end
                if vord > prev_ord
                    grouped[gk] = (eR, eA, eK, vord)
                end
            end
        end
    end
    target_fam === nothing &&
        throw(ArgumentError("cannot build NonlocalCollisionKernel from empty SelfEnergy"))

    nl_terms = NonlocalCollisionTerm{ComplexRationals,Mixed}[]
    pinched = PinchedPart()
    for ((pm, kfactors), (eR, eA, eK, vord)) in grouped
        kse = KineticSelfEnergy(eK, eR, eA, vord, pm, target_fam, ctx)
        red = reduce_frequencies(spectral_dispersive(off_shell_collision(kse)))
        add_pinched!(pinched, red, kfactors)
        occ = reduce_occupations(red)
        for (rsec, poly) in occ.terms
            iszero(poly) && continue
            csec = CollisionKernelSector{Mixed}(
                rsec.parameter,
                rsec.basis,
                rsec.external_momentum,
                rsec.kinematic,
                rsec.support,
            )
            push!(
                nl_terms,
                NonlocalCollisionTerm{ComplexRationals,Mixed}(csec, kfactors, poly),
            )
        end
    end
    kernel = NonlocalCollisionKernel{ComplexRationals,Mixed}(nl_terms, max_vord, target_fam)
    return kernel, pinched
end

function _has_elastic_disorder_only(Σ::DiagramExpr)::Bool
    has_dis = false
    for (key, w) in Σ.terms
        iszero(w) && continue
        for e in key.graph.edges
            if e.spec.role === LineRole.Disorder
                has_dis = true
            elseif e.spec.role === LineRole.Kernel
                return false
            end
        end
    end
    return has_dis
end

function _lower_elastic_disorder_collision_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}
)::CollisionKernel{ComplexRationals,Mixed,0,HomogeneousWignerContext}
    # For elastic quenched disorder (ω_D = 0), every dynamical matter line in a 1-loop Born
    # rainbow carries the external frequency ω_k (not a loop frequency), producing an exact
    # elastic energy-conservation shell δ(ε(k) - ε(p)) with collision factor ∝ [n(p) - n(k)].
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("cannot build collision_kernel from empty SelfEnergy"))
    ctx = HomogeneousWignerContext()
    merged_terms = Dict{
        CollisionKernelSector{Mixed},OccupationPolynomial{ComplexRationals,Mixed}
    }()
    max_ord = 0
    target_fam = target_family(sectors[1])
    for kse in sectors
        max_ord = max(max_ord, order(kse))
        red = reduce_frequencies(spectral_dispersive(off_shell_collision(kse)))
        occ = reduce_occupations(red)
        for (rsec, poly) in occ.terms
            iszero(poly) && continue
            supp = frequency_support(rsec)
            if isempty(supp.shells)
                # Attach exact elastic energy-conservation shell δ(ε(k) - ε(p)) between
                # external momentum k and the scattered mode momentum p.
                basis = momentum_basis(rsec)
                ext_idx = _external_basis_index(basis, external_wigner_momentum(rsec))
                k_mom = basis_momentum(basis, ext_idx)
                atoms = _collect_polynomial_atoms(poly)
                p_atom = findfirst(a -> !isequal(a.momentum, k_mom), atoms)
                if p_atom !== nothing
                    p_mom = atoms[p_atom].momentum
                    ef = _canonical_energy_form(
                        Pair{DispersionAtom{Mixed},EnergyCoefficient}[
                            DispersionAtom{Mixed}(target_fam, k_mom) => 1 // 1,
                            DispersionAtom{Mixed}(target_fam, p_mom) => -1 // 1,
                        ],
                        Int16(length(basis)),
                    )
                    eshell, _ = energy_shell(ef)
                    supp = FrequencySupport(
                        EnergyShell{Mixed}[eshell], supp.principal_values
                    )
                end
            end
            csec = CollisionKernelSector{Mixed}(
                rsec.parameter, rsec.basis, rsec.external_momentum, rsec.kinematic, supp
            )
            merged_terms[csec] =
                haskey(merged_terms, csec) ? (merged_terms[csec] + poly) : poly
        end
    end
    pm_out = length(sectors) == 1 ? parameters(sectors[1]) : one(ParameterMonomial)
    return CollisionKernel{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
        merged_terms, max_ord, target_fam, pm_out, ctx
    )
end

function _collision_kernel_stable(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}, spectral, pinch::AbstractPinchPolicy
)
    norm_spectral =
        if spectral === nothing ||
            spectral === StrictQuasiparticle ||
            spectral isa StrictQuasiparticle
            StrictQuasiparticle()
        elseif spectral isa AbstractSpectralModel
            throw(
                ArgumentError(
                    "pass `spectral=$(typeof(spectral))` (the model type, e.g. `spectral=Lorentzian`) to `collision_kernel` to build a FiniteWidthFrequencyCollision, then call `evaluate(fw, $(spectral))` or `linearize(fw, $(spectral), bg)`",
                ),
            )
        else
            spectral
        end
    if norm_spectral isa StrictQuasiparticle && _has_static_nonlocal_kernel_edges(Σ)
        return _lower_nonlocal_collision_kernel(Σ, pinch)
    end
    if norm_spectral isa StrictQuasiparticle && _has_elastic_disorder_only(Σ)
        return _lower_elastic_disorder_collision_kernel(Σ)
    end
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("cannot build collision_kernel from empty SelfEnergy"))
    return _compile_collision_sectors(sectors, norm_spectral, pinch)
end

function kinetic_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole};
    spectral=StrictQuasiparticle(),
    pinch::PinchPolicyArg=StrictPinch(),
)
    return _collision_kernel_stable(Σ, spectral, as_pinch_policy(pinch))
end

function kinetic_kernel(
    Σ::DiagramExpr{WignerRep{O},SelfEnergyRole};
    spectral=StrictQuasiparticle(),
    pinch::PinchPolicyArg=StrictPinch(),
) where {O}
    return throw(
        ArgumentError(
            "collision_kernel extracts the local strict-quasiparticle collision integral at WignerRep{0}; got WignerRep{$O}. For gradient order $O >= 1, evaluate inhomogeneous diagrams via `compile(Σ, domain; lines)` with `WignerJet{$O}` propagators and `kadanoff_baym_lhs`.",
        ),
    )
end

function kinetic_kernel(
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    spectral=StrictQuasiparticle(),
    pinch::PinchPolicyArg=StrictPinch(),
)
    return kinetic_kernel(
        wigner_transform(Σ; gradient_order=Val(0)); spectral=spectral, pinch=pinch
    )
end

function kinetic_kernel(
    Σ::DiagramExpr{CoordinateRep,SelfEnergyRole};
    spectral=StrictQuasiparticle(),
    pinch::PinchPolicyArg=StrictPinch(),
)
    return kinetic_kernel(fourier_transform(Σ); spectral, pinch)
end

function kinetic_kernel(
    S::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    spectral=StrictQuasiparticle(),
    pinch::PinchPolicyArg=StrictPinch(),
)
    return kinetic_kernel(kinetic_self_energy(S, order; target); spectral, pinch)
end

"""`Σ` of the vertices, plus one-body loss and pump. Those sit in S₀ and enter a rate once."""
function kinetic_self_energy(
    S::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    rule::AbstractPropagatorRule=PropagatorRule(),
)
    field = target === nothing ? target_family(S, nothing) : target
    Σ = self_energy(S, order; target=field, rule)
    one_body = self_energy(one_body_vertices(S), 1; target=field)
    return isempty(one_body) ? Σ : Σ + one_body
end

#########################
#  MomentumGrid & Quadrature Projection
#########################

"""
    MomentumGrid(points, weights; measure=(2π)^(-D), periodic=false)
    MomentumGrid(xs::AbstractVector; weights=nothing, measure=(2π)^(-1), periodic=false)

Concrete discrete `D`-dimensional momentum grid with quadrature weights, phase-space
measure factor `(2π)^(-D)`, and optional Brillouin-zone periodicity (`periodic=true`) for
numerical collision compilation and Chapman-Enskog projection. Iterating a grid gives its points.
`MomentumGrid(ks; dim=3)` is a radial grid.
"""
struct MomentumGrid{D,T<:Real}
    points::Vector{NTuple{D,T}}
    weights::Vector{T}
    measure_factor::T
    periodic::Bool

    function MomentumGrid{D,T}(
        points::Vector{NTuple{D,T}},
        weights::Vector{T},
        measure_factor::T=inv((2 * convert(T, pi))^D),
        periodic::Bool=false,
    ) where {D,T<:Real}
        length(points) == length(weights) || throw(
            DimensionMismatch("MomentumGrid points and weights must have equal length")
        )
        isempty(points) && throw(ArgumentError("MomentumGrid must be non-empty"))
        return new{D,T}(points, weights, measure_factor, periodic)
    end
end

function MomentumGrid(
    xs::AbstractVector{T};
    weights=nothing,
    measure::Union{Nothing,Real}=nothing,
    periodic::Bool=false,
    dim::Int=1,
) where {T<:Real}
    if dim != 1
        (weights === nothing && measure === nothing && !periodic) ||
            throw(ArgumentError("dim=$dim sets the weights and the measure"))
        return radial_momentum_grid(xs; dim)
    end
    FT = float(T)
    n = length(xs)
    n >= 1 || throw(ArgumentError("MomentumGrid requires at least 1 point"))
    pts = NTuple{1,FT}[(convert(FT, x),) for x in xs]
    wts = if weights === nothing
        if n == 1
            FT[one(FT)]
        elseif periodic
            step = convert(FT, xs[2] - xs[1])
            fill(step, n)
        else
            w = Vector{FT}(undef, n)
            w[1] = convert(FT, xs[2] - xs[1]) / 2
            for i in 2:(n - 1)
                w[i] = convert(FT, xs[i + 1] - xs[i - 1]) / 2
            end
            w[n] = convert(FT, xs[n] - xs[n - 1]) / 2
            w
        end
    else
        FT[convert(FT, v) for v in weights]
    end
    mf = measure === nothing ? inv(2 * convert(FT, pi)) : convert(FT, measure)
    return MomentumGrid{1,FT}(pts, wts, mf, periodic)
end

function MomentumGrid(
    points::AbstractVector{P},
    weights::AbstractVector{W};
    measure::Union{Nothing,Real}=nothing,
    periodic::Bool=false,
) where {P<:Tuple{Real,Vararg{Real}},W<:Real}
    D = fieldcount(P)
    T = promote_type(fieldtypes(P)...)
    FT = float(promote_type(T, W))
    pts = NTuple{D,FT}[ntuple(i -> convert(FT, p[i]), D) for p in points]
    wts = FT[convert(FT, v) for v in weights]
    mf = if measure === nothing
        inv((2 * convert(FT, pi))^D)
    else
        convert(FT, measure)
    end
    return MomentumGrid{D,FT}(pts, wts, mf, periodic)
end

function MomentumGrid(
    points::AbstractVector{P};
    weights::Union{Nothing,AbstractVector}=nothing,
    measure::Union{Nothing,Real}=nothing,
    periodic::Bool=false,
) where {P<:Tuple{Real,Vararg{Real}}}
    D = fieldcount(P)
    FT = float(promote_type(fieldtypes(P)...))
    wts =
        weights === nothing ? ones(FT, length(points)) : FT[convert(FT, v) for v in weights]
    return MomentumGrid(points, wts; measure=measure, periodic=periodic)
end

"""
    radial_momentum_grid(ks::AbstractVector{<:Real}; dim::Int=2) -> MomentumGrid{1}

Construct a conservative isotropic radial momentum grid in `dim ∈ (2, 3)` dimensions with
exact spherical shell Jacobian weights `S_{d-1} k^{d-1} dk / (2π)^d` (`k dk / (2π)` in 2D,
`k^2 dk / (2π^2)` in 3D) and `measure_factor = 1`.
"""
function radial_momentum_grid(ks::AbstractVector{T}; dim::Int=2) where {T<:Real}
    dim in (2, 3) ||
        throw(ArgumentError("radial_momentum_grid supports dim=2 or dim=3, got $dim"))
    FT = float(T)
    n = length(ks)
    n >= 1 || throw(ArgumentError("radial_momentum_grid requires at least 1 point"))
    dk = if n == 1
        FT[one(FT)]
    else
        w = Vector{FT}(undef, n)
        w[1] = convert(FT, ks[2] - ks[1]) / 2
        for i in 2:(n - 1)
            w[i] = convert(FT, ks[i + 1] - ks[i - 1]) / 2
        end
        w[n] = convert(FT, ks[n] - ks[n - 1]) / 2
        w
    end
    pref = dim == 2 ? inv(2 * convert(FT, pi)) : inv(2 * convert(FT, pi)^2)
    pts = NTuple{1,FT}[(convert(FT, k),) for k in ks]
    wts = FT[pref * (convert(FT, ks[i])^(dim - 1)) * dk[i] for i in 1:n]
    return MomentumGrid{1,FT}(pts, wts, one(FT), false)
end

Base.length(g::MomentumGrid) = length(g.points)

# The points as the user wrote them: numbers in 1D and on a radial grid, tuples otherwise.
grid_point(k::Tuple{Real}) = only(k)
grid_point(k::Tuple) = k
function Base.iterate(g::MomentumGrid, i::Int=1)
    return i > length(g) ? nothing : (grid_point(g.points[i]), i + 1)
end
Base.eltype(::Type{MomentumGrid{1,T}}) where {T} = T
Base.eltype(::Type{MomentumGrid{D,T}}) where {D,T} = NTuple{D,T}

"""
    project(C::CollisionKernel, bg, modes::Tuple{Vararg{Pair}};
            grid::MomentumGrid, dispersion, params=NamedTuple(), width=0.05, value_type=Float64)

Assemble the physical Chapman-Enskog Galerkin collision matrix
`K_{ij} = ∫ dk w_k conj(φ_i(k)) * (δC/δn)[bg](φ_j)(k)` directly on `grid` with coupling
parameters `params`, dispersion `dispersion`, and broadened energy-conservation width
`width`. Conserved hydrodynamic invariants (e.g. `φ = 1`, `φ = ε(k)`) appear as exact zero
rows up to quadrature accuracy (with right zero modes `n0(1 + σ n0) φ`).
"""
function project(
    C::CollisionKernel,
    bg,
    modes::Tuple{Vararg{Pair}};
    grid::MomentumGrid{D,QT},
    dispersion,
    params=NamedTuple(),
    width::Real=0.05,
    value_type::Type{V}=Float64,
)::ProjectedCollisionMatrix where {D,QT<:Real,V<:Number}
    isempty(modes) && throw(ArgumentError("Galerkin mode tuple must be non-empty"))
    cc = compile_kernel(C; grid=grid, dispersion=dispersion, params=params, width=width)
    pts = grid.points
    wts = grid.weights
    mf = grid.measure_factor
    nk = length(pts)
    m = length(modes)
    T = float(promote_type(V, QT))
    RT = real(T)

    n0 = Vector{T}(undef, nk)
    for i in 1:nk
        p = D == 1 ? pts[i][1] : pts[i]
        n0[i] = if bg isa Number
            convert(T, bg)
        elseif bg isa AbstractVector
            convert(T, bg[i])
        else
            convert(T, bg(p))
        end
    end

    phi = Matrix{T}(undef, nk, m)
    for j in 1:m
        fn = modes[j].second
        for i in 1:nk
            p = D == 1 ? pts[i][1] : pts[i]
            phi[i, j] = convert(T, fn(p))
        end
    end

    base_scale = max(one(RT), maximum(abs, n0))
    mat = zeros(T, m, m)
    n_plus = Vector{T}(undef, nk)
    n_minus = Vector{T}(undef, nk)
    for j in 1:m
        phi_scale = max(one(RT), maximum(abs, @view phi[:, j]))
        h = sqrt(eps(RT)) * base_scale / phi_scale
        for i in 1:nk
            n_plus[i] = n0[i] + h * phi[i, j]
            n_minus[i] = n0[i] - h * phi[i, j]
        end
        c_plus = cc(n_plus)
        c_minus = cc(n_minus)
        for a in 1:m
            acc = zero(T)
            for i in 1:nk
                dc_i = (c_plus[i] - c_minus[i]) / (2 * h)
                acc += wts[i] * conj(phi[i, a]) * dc_i
            end
            mat[a, j] = mf * acc
        end
    end
    labels = map(first, modes)
    return ProjectedCollisionMatrix{T,typeof(labels),typeof(labels)}(labels, labels, mat)
end

function _project_with_grid(
    kernel::LinearizedCollisionIntegrandKernel,
    modes::Tuple{Vararg{Pair}},
    grid::MomentumGrid{D,QT},
    ::Type{V},
) where {D,QT,V<:Number}
    isempty(modes) && throw(ArgumentError("Galerkin mode tuple must be non-empty"))
    labels = map(first, modes)
    m = length(modes)
    T = promote_type(V, QT)
    mat = zeros(T, m, m)
    pts = grid.points
    wts = grid.weights
    mf = grid.measure_factor

    for (sec, integrand) in kernel.terms
        basis = momentum_basis(sec)
        nbasis = length(basis)
        ext_idx = _external_basis_index(basis, external_wigner_momentum(sec))
        kin = kinematic_factor(sec)
        # Integrate over Cartesian product of basis momenta on grid (zero runtime-splat odometer)
        npts = length(pts)
        idx_vec = ones(Int, nbasis)
        basis_moms = Vector{D == 1 ? QT : NTuple{D,QT}}(undef, nbasis)
        while true
            w_total = one(T)
            @inbounds for b in 1:nbasis
                k = idx_vec[b]
                basis_moms[b] = D == 1 ? pts[k][1] : pts[k]
                w_total *= wts[k] * mf
            end
            kval = evaluate_kinematic_factor(kin, basis_moms)
            if !iszero(kval)
                lin_pt = integrand(basis_moms)
                p_ext = basis_moms[ext_idx]
                for (atom, response_coeff) in lin_pt
                    p_atom = evaluate_linear_momentum(atom.momentum, basis_moms)
                    for j in 1:m
                        rj = modes[j].second(p_atom)
                        iszero(rj) && continue
                        for i in 1:m
                            li = conj(modes[i].second(p_ext))
                            val = w_total * kval * response_coeff * rj * li
                            mat[i, j] += T <: Real ? convert(T, real(val)) : convert(T, val)
                        end
                    end
                end
            end
            pos = nbasis
            while pos >= 1
                idx_vec[pos] += 1
                if idx_vec[pos] <= npts
                    break
                end
                idx_vec[pos] = 1
                pos -= 1
            end
            pos == 0 && break
        end
    end
    return ProjectedCollisionMatrix{T,typeof(labels),typeof(labels)}(labels, labels, mat)
end

function project(
    kernel::BackgroundLinearizedCollisionKernel,
    modes::Tuple{Vararg{Pair}};
    grid=nothing,
    params=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(kernel, modes, V; params=params)
end

function project(
    response::FiniteWidthLinearization,
    modes::Tuple{Vararg{Pair}};
    params=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(response, modes, V; params=params)
end

function project(
    kernel::LinearizedCollisionIntegrandKernel,
    modes::Tuple{Vararg{Pair}};
    grid::Union{Nothing,MomentumGrid}=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    grid === nothing && throw(
        ArgumentError(
            "Galerkin pair projection of a LinearizedCollisionIntegrandKernel requires `grid=MomentumGrid(...)`",
        ),
    )
    return _project_with_grid(kernel, modes, grid, V)
end

#########################
#  Unified collective_mode_poles for ResummedLine
#########################

function _scalar_det(x::Number)
    return complex(float(x))
end
function _scalar_det(x::AbstractMatrix)
    return complex(float(LinearAlgebra.det(x)))
end

function _secant_pole(
    denom_fn, Ω0::Number, tol::Real, maxiter::Int
)::CollectiveModePole{Float64}
    Ω_prev = convert(ComplexF64, Ω0)
    f_prev = _scalar_det(denom_fn(Ω_prev))
    if abs(f_prev) <= tol
        return CollectiveModePole(Ω_prev, abs(f_prev))
    end
    step = max(1e-6, 1e-6 * abs(Ω_prev))
    Ω_curr = Ω_prev + complex(step, -0.5 * step)
    f_curr = _scalar_det(denom_fn(Ω_curr))
    for _ in 1:maxiter
        if abs(f_curr) <= tol
            return CollectiveModePole(Ω_curr, abs(f_curr))
        end
        df = f_curr - f_prev
        iszero(df) && break
        Ω_next = Ω_curr - f_curr * (Ω_curr - Ω_prev) / df
        isfinite(Ω_next) || error("ResummedLine pole solver diverged at Ω = $Ω_curr")
        Ω_prev, f_prev = Ω_curr, f_curr
        Ω_curr = Ω_next
        f_curr = _scalar_det(denom_fn(Ω_curr))
    end
    abs(f_curr) <= tol || error(
        "ResummedLine pole solver did not converge within $maxiter iterations (|f| = $(abs(f_curr)))",
    )
    return CollectiveModePole(Ω_curr, abs(f_curr))
end

"""
    collective_mode_poles(W::ResummedLine; denominator, guesses, tol=1e-12, maxiter=64)
    collective_mode_poles(W::ResummedLine; G, grid, guesses, ext=0.0, params=NamedTuple(), V_val=1.0, tol=1e-12, maxiter=64)

Solve the collective-mode pole equation `det(denominator(Ω)) = 0` starting from complex
frequency guesses `guesses`.

Handles scalar RPA denominators `1 - V(q) Π^R(q, Ω) = 0` as well as matrix T-matrix and
Bethe-Salpeter resummations `det(I - K Π(Ω)) = 0`. Returns a vector of `CollectiveModePole`s
sorted by frequency.
"""
function collective_mode_poles(
    B::BetheSalpeterResummation; kwargs...
)::Vector{CollectiveModePole{Float64}}
    return collective_mode_poles(B.resummed; kwargs...)
end

function collective_mode_poles(
    W::ResummedLine;
    denominator=nothing,
    G=nothing,
    ext=0.0,
    grid=nothing,
    params=NamedTuple(),
    V_val=1.0,
    guesses,
    tol::Real=1e-12,
    maxiter::Int=64,
)::Vector{CollectiveModePole{Float64}}
    denom_fn = if denominator !== nothing
        denominator
    else
        G === nothing && throw(
            ArgumentError(
                "collective_mode_poles(W::ResummedLine) requires either `denominator=Ω -> ...` or `G=...` (propagator evaluator for W.insertion)",
            ),
        )
        grid === nothing && throw(
            ArgumentError(
                "collective_mode_poles(W; G=...) requires `grid::MomentumGrid` to integrate W.insertion",
            ),
        )
        plan = compile_callbacks(W.insertion; G=G, component=Retarded())
        pts = grid.points
        wts = grid.weights
        mf = grid.measure_factor
        ext_sym = isempty(plan.ext_vars) ? :q : plan.ext_vars[1]
        # `W.insertion` already carries the exact Wick diagram sign (including closed fermion loop
        # `-1` for :ph and `+1` for :pp), matching `dyson_expand` `(1 - G_0 Σ)^{-1} G_0`.
        sign_rpa = -1
        function (Ω)
            ext_vec = if ext isa Tuple || ext isa AbstractVector
                vcat(ComplexF64[Ω], ComplexF64[complex(float(x)) for x in ext])
            else
                ComplexF64[Ω, complex(float(ext))]
            end
            p_ext = merge(NamedTuple(params), NamedTuple{(ext_sym,)}((ext_vec,)))
            acc = zero(ComplexF64)
            for (pt, wt) in zip(pts, wts)
                lvec = vcat(
                    ComplexF64[zero(ComplexF64)],
                    ComplexF64[complex(float(x)) for x in pt],
                )
                acc += wt * plan([lvec], p_ext)
            end
            return one(ComplexF64) + sign_rpa * V_val * mf * acc
        end
    end
    tol_root = max(1e-6, 100 * float(tol))
    poles = CollectiveModePole{Float64}[]
    for Ω0 in guesses
        p = _secant_pole(denom_fn, Ω0, tol, maxiter)
        if !any(q -> abs(complex(q) - complex(p)) <= tol_root, poles)
            push!(poles, p)
        end
    end
    stable_sort_by!(poles, mode_frequency)
    return poles
end

#########################
#  `substitute` & `simplify` on CollisionKernel
#########################

function _param_rule_name(lhs)::Symbol
    lhs isa Symbol && return lhs
    if lhs isa Coeff
        vs = ExactScalars.variables(lhs)
        if length(vs) == 1 && isequal(lhs, ExactNum(only(vs)))
            return Symbol(string(only(vs)))
        end
    elseif lhs isa Num || lhs isa SymbolicUtils.BasicSymbolic
        s = Symbol(string(lhs))
        Base.isidentifier(string(s)) && return s
    end
    return throw(
        ArgumentError(
            "unsupported CollisionKernel substitution key `$(lhs)` of type $(typeof(lhs)); expected a single parameter symbol or variable",
        ),
    )
end

function _substitute_param_monomial(
    pm::ParameterMonomial,
    num_rules::Dict{Symbol,ComplexRationals},
    sym_rules::Dict{Symbol,Symbol},
)::Tuple{ParameterMonomial,ComplexRationals}
    scale = one(ComplexRationals)
    pows = Dict{Symbol,Int}()
    for pw in pm.powers
        e = Int(pw.exponent)
        if haskey(num_rules, pw.name)
            v = num_rules[pw.name]
            scale = scale * (v^e)
        elseif haskey(sym_rules, pw.name)
            dst = sym_rules[pw.name]
            pows[dst] = get(pows, dst, 0) + e
        else
            pows[pw.name] = get(pows, pw.name, 0) + e
        end
    end
    new_powers = ParameterPower[ParameterPower(k, v) for (k, v) in pows if v != 0]
    sort!(new_powers)
    return ParameterMonomial(new_powers), scale
end

function substitute(
    kernel::CollisionKernel{C,S,G,Ctx}, rules::Pair...
) where {C,S<:Statistics,G,Ctx<:AbstractWignerContext}
    isempty(rules) && return kernel
    num_rules, sym_rules = parameter_rules(rules)
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}}()
    for (sec, poly) in kernel.terms
        new_pm, scale = _substitute_param_monomial(sec.parameter, num_rules, sym_rules)
        iszero(scale) && continue
        scaled_poly = convert(C, scale) * poly
        iszero(scaled_poly) && continue
        new_sec = CollisionKernelSector{S}(
            new_pm, sec.basis, sec.external_momentum, sec.kinematic, sec.support
        )
        if haskey(out, new_sec)
            merged = out[new_sec] + scaled_poly
            if iszero(merged)
                delete!(out, new_sec)
            else
                out[new_sec] = merged
            end
        else
            out[new_sec] = scaled_poly
        end
    end
    new_root_pm, _ = _substitute_param_monomial(kernel.parameter, num_rules, sym_rules)
    return CollisionKernel{C,S,G,Ctx}(
        out, kernel.order, kernel.target, new_root_pm, kernel.context
    )
end

function parameter_rules(rules)
    num_rules = Dict{Symbol,ComplexRationals}()
    sym_rules = Dict{Symbol,Symbol}()
    for (lhs, rhs) in rules
        name = _param_rule_name(lhs)
        if rhs isa Union{Integer,Rational,Complex{<:Integer},Complex{<:Rational}}
            num_rules[name] = convert(ComplexRationals, rhs)
        elseif rhs isa Coeff
            vs = ExactScalars.variables(rhs)
            if isempty(vs)
                num_rules[name] = if is_rational_scalar(rhs)
                    to_complex_rational(rhs)
                else
                    z = ExactScalars.evaluate(ComplexF64, rhs)
                    convert(
                        ComplexRationals,
                        rationalize(Int64, real(z)) + im * rationalize(Int64, imag(z)),
                    )
                end
            elseif length(vs) == 1 && isequal(rhs, ExactNum(only(vs)))
                sym_rules[name] = Symbol(string(only(vs)))
            else
                throw(
                    ArgumentError(
                        "CollisionKernel parameter substitution requires a rational/integer number or single parameter variable on RHS, got `$(rhs)`",
                    ),
                )
            end
        elseif rhs isa Symbol
            sym_rules[name] = rhs
        elseif rhs isa AbstractFloat || rhs isa Complex{<:AbstractFloat}
            num_rules[name] = convert(
                ComplexRationals,
                rationalize(Int64, real(rhs)) + im * rationalize(Int64, imag(rhs)),
            )
        else
            throw(
                ArgumentError(
                    "unsupported CollisionKernel substitution value `$(rhs)` of type $(typeof(rhs))",
                ),
            )
        end
    end
    return num_rules, sym_rules
end

function substitute(kernel::CollisionKernel, rules::AbstractDict)
    return substitute(kernel, (Pair(k, v) for (k, v) in rules)...)
end

function substitute(kernel::CollisionKernel, rules::AbstractVector{<:Pair})
    return substitute(kernel, rules...)
end

function simplify(
    kernel::CollisionKernel{C,S,G,Ctx}
) where {C,S<:Statistics,G,Ctx<:AbstractWignerContext}
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}}()
    for (sec, poly) in kernel.terms
        cleaned = Pair{OccupationMonomial{S},C}[
            m => c for (m, c) in poly.terms if !iszero(c)
        ]
        isempty(cleaned) && continue
        out[sec] = OccupationPolynomial{C,S}(cleaned)
    end
    return CollisionKernel{C,S,G,Ctx}(
        out, kernel.order, kernel.target, kernel.parameter, kernel.context
    )
end
