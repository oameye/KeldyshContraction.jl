# Layer 4: Direct `DiagramExpr` -> Wigner -> Kinetic -> Collision Pipeline,
# Algebraic `CollisionKernel` operations (including per-channel `dilute_limit`,
# `classical_limit`, `regular_branch`, `pinch_branch`, `sector`, `coeff`),
# `Quasiparticle`, `MomentumGrid`, `project(..., grid=...)`,
# and unified `collective_mode_poles` for `ResummedPropagator`.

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

Preserves exact contour provenance ([`BasisNormalization`](@ref)), symbolic weights, kernels,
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
        out, d.is_physical, copy(d.families), d.contour, copy(d.resummed)
    )
end

function wigner_transform(
    d::DiagramExpr{CoordinateRep,Role}; gradient_order::Union{Val,Integer}=Val(0)
) where {Role<:AbstractDiagramRole}
    return wigner_transform(fourier_transform(d); gradient_order=gradient_order)
end

@inline function _family_basis_norm(cm::ContourMeta, fam::FieldFamily)::BasisNormalization
    btag = cm.basis_tag
    btag === :ContourPM && return UNIT_BASIS_NORMALIZATION
    is_f = fam.stats === FieldStatistics.Fermionic
    is_r = fam.self_conjugate
    if btag === :SymmetricRAK
        return basis_normalization(
            KeldyshContour(), SymmetricRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif btag === :AsymmetricRAK
        return basis_normalization(
            KeldyshContour(), AsymmetricRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif btag === :LarkinOvchinnikov
        return basis_normalization(
            KeldyshContour(), LarkinOvchinnikov(); is_fermion=is_f, is_real=is_r
        )
    elseif btag === :MajoranaRAK
        return basis_normalization(
            KeldyshContour(), MajoranaRAK(); is_fermion=is_f, is_real=is_r
        )
    elseif btag === :DefaultBasis
        return basis_normalization(
            KeldyshContour(), DefaultBasis(); is_fermion=is_f, is_real=is_r
        )
    end
    # Custom external AbstractContourBasis: compute per-family normalization from stored matrices.
    return basis_normalization(
        KeldyshContour(), stored_basis(cm); is_fermion=is_f, is_real=is_r
    )
end

@inline function _edge_basis_scale(norm::BasisNormalization, comp::Symbol)::ExactNum
    comp === :K && return norm.gk_scale
    comp === :R && return norm.gr_scale
    comp === :A && return norm.ga_scale
    return one(ExactNum)
end

@inline function _ext_self_energy_scale(norm::BasisNormalization, comp::Symbol)::ExactNum
    comp === :K && return norm.sigmak_to_phys
    comp === :R && return norm.gr_scale
    comp === :A && return norm.ga_scale
    return one(ExactNum)
end

@inline function _diagram_edge_to_kinetic_line(
    e::PropagatorEdge,
    mom::LinearMomentum,
    comp_ext::Symbol=:R,
    leg1_site::UInt16=UInt16(0),
    leg2_site::UInt16=UInt16(0),
)::Tuple{KineticLine{Mixed},Int8,Int8,Symbol}
    comp = e.spec.component
    p_out = Position(Int(e.src_site))
    p_in = Position(Int(e.dst_site))
    reg_shift = if e.src_site == e.dst_site && (comp === :R || comp === :A)
        Int8(Int(e.src_field.reg) - Int(e.dst_field.reg))
    else
        Int8(0)
    end
    # For self-conjugate fields (RealBoson / Majorana), graph canonicalization folds
    # G^A(u, v) into ±G^R(v, u). In single-pole quasiparticle kinetics, G^A(ω, p) = (G^R(ω, p))^*
    # requires restoring backward causal edges (leg2 -> leg1, or all non-tadpole edges in Σ^A)
    # back to KineticAdvanced so Σ^R - Σ^A and R*R + A*A cancel principal-value parts identically.
    if comp === :R &&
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
        :A
    end
    if comp === :K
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
        :K
    elseif comp === :R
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
        :R
    elseif comp === :A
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
        :A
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
    if Σ.contour.basis_tag === :ContourPM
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
        (comp === :K || comp === :R || comp === :A) || continue

        leg_fam = g.legs[1].field.family
        isequal(leg_fam, g.legs[2].field.family) || throw(
            ArgumentError(
                "kinetic lowering requires diagonal external leg families, got $(leg_fam) vs $(g.legs[2].field.family)",
            ),
        )
        if leg_fam.kind === FieldKindTag.MSR
            throw(
                ArgumentError(
                    "homogeneous quantum quasiparticle collision_kernel does not support ClassicalFDT / MSRField stochastic fields (`$(leg_fam.name)`); use `compile(Σ; G=...)` or MSR/Martin-Siggia-Rose equations directly",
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
        lines = Vector{KineticLine{Mixed}}(undef, n_edges)
        keldysh_count = Int8(0)
        edge_scale = one(ExactNum)
        flip_sign = Int8(1)
        leg1_site = g.legs[1].site
        leg2_site = g.legs[2].site
        @inbounds for i in 1:n_edges
            e = g.edges[i]
            if e.spec.role === LineRole.Disorder ||
                e.spec.role === LineRole.Kernel ||
                e.spec.role === LineRole.Resummed ||
                e.spec.is_static
                throw(
                    ArgumentError(
                        "homogeneous quasiparticle kinetic lowering does not support $(e.spec.role) / static edge $(e.spec.name); use `compile(Σ; G=...)` for general kernel/disorder/resummed diagrams",
                    ),
                )
            end
            if e.src_field.family.kind === FieldKindTag.MSR ||
                e.dst_field.family.kind === FieldKindTag.MSR
                throw(
                    ArgumentError(
                        "homogeneous quantum quasiparticle collision_kernel does not support ClassicalFDT / MSRField propagator edge $(e.spec.name)",
                    ),
                )
            end
            if !e.src_field.family.self_conjugate &&
                e.src_field.orientation === e.dst_field.orientation
                throw(
                    ArgumentError(
                        "homogeneous normal-state quasiparticle collision_kernel does not support anomalous propagator edge $(e.spec.name) (`F`/`Fbar`); Bogoliubov/Nambu kinetics is not yet lowered automatically",
                    ),
                )
            end
            line, is_k, fsgn, eff_comp = _diagram_edge_to_kinetic_line(
                e, flow.edge_flows[i].spatial, comp, leg1_site, leg2_site
            )
            lines[i] = line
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
                    "kinetic lowering cannot drop non-local KernelAtom $(fkey.kernels[1]); use `compile(Σ; G=...)`",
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
            scaled = coeff_val * ext_scale * edge_scale * exact_scalar(phase)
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
                if comp === :K
                    push!(k_expr, kterm, num_val)
                elseif comp === :R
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
For multi-coupling actions, select a sector first via `Σ[g^2]` or call `collision_kernel(Σ)`.
"""
function kinetic_expression(Σ::DiagramExpr{WignerRep{0},SelfEnergyRole})
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("empty self-energy cannot produce kinetic expression"))
    length(sectors) == 1 && return only(sectors)
    return throw(
        ArgumentError(
            "kinetic_expression expects a single coupling sector (found $(length(sectors)) sectors); select one via `Σ[g^2]` or call `collision_kernel(Σ)` directly",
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
    return collision_kernel(resolved_only(R))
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

"""
    Quasiparticle()

Strict zero-width quasiparticle spectral model `A(ω) = 2π δ(ω - ε_p)`.
"""
struct Quasiparticle <: AbstractSpectralModel end

#########################
#  Direct collision_kernel on DiagramExpr & Extended QExpr pinch/spectral Contract
#########################

function _compile_qp_kinetic_sector(KΣ::KineticSelfEnergy, ::Val{:regular})
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    occ = reduce_occupations(resolved_only(R))
    return collision_kernel(quotient_momenta(occ))
end

function _compile_qp_kinetic_sector(KΣ::KineticSelfEnergy, ::Val{:error})
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    return collision_kernel(R)
end

function _compile_qp_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    pinch::Union{Val{:error},Val{:regular}},
)
    acc = _compile_qp_kinetic_sector(sectors[1], pinch)
    for i in 2:length(sectors)
        acc = acc + _compile_qp_kinetic_sector(sectors[i], pinch)
    end
    return acc
end

const _QPSpectralArg = Union{Nothing,Quasiparticle,Type{Quasiparticle}}
const _FiniteWidthSpectralArg = Union{Type{<:AbstractSpectralModel},AbstractSpectralModel}

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::Val{:error},
)
    return _compile_qp_sectors(sectors, Val(:error))
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::Val{:regular},
)
    return _compile_qp_sectors(sectors, Val(:regular))
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_QPSpectralArg,
    ::Val{:all},
)
    length(sectors) == 1 || throw(
        ArgumentError(
            "multi-coupling DiagramExpr collision compilation currently supports quasiparticle kernels (pinch=:error or :regular); select a single sector via Σ[g^2] for finite-width or pinch=:all",
        ),
    )
    return reduce_frequencies(spectral_dispersive(off_shell_collision(sectors[1])))
end

function _compile_collision_sectors(
    sectors::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    ::_FiniteWidthSpectralArg,
    ::Val{:error},
)
    length(sectors) == 1 || throw(
        ArgumentError(
            "multi-coupling DiagramExpr collision compilation currently supports quasiparticle kernels (pinch=:error or :regular); select a single sector via Σ[g^2] for finite-width or pinch=:all",
        ),
    )
    return finite_width_frequency_collision(
        spectral_dispersive(off_shell_collision(sectors[1]))
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral::_FiniteWidthSpectralArg,
    ::Val{:regular},
)
    return throw(
        ArgumentError(
            "resolved_only=true / pinch=:regular is only supported for strict-quasiparticle kinetics, not spectral=$spectral",
        ),
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral::_FiniteWidthSpectralArg,
    ::Val{:all},
)
    return throw(
        ArgumentError(
            "resolved_only=true / pinch=:all is only supported for strict-quasiparticle kinetics, not spectral=$spectral",
        ),
    )
end

function _compile_collision_sectors(
    ::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}},
    spectral,
    ::Val,
)
    return throw(ArgumentError("unsupported spectral argument $(spectral)"))
end

function _collision_kernel_stable(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}, spectral, pinch::Val
)
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("cannot build collision_kernel from empty SelfEnergy"))
    return _compile_collision_sectors(sectors, spectral, pinch)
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

#########################
#  MomentumGrid & Quadrature Projection
#########################

"""
    MomentumGrid(points, weights; measure_factor=(2π)^(-D))
    MomentumGrid(xs::AbstractVector; weights=nothing, measure_factor=(2π)^(-1))

Concrete discrete `D`-dimensional momentum grid with quadrature weights and phase-space
measure factor `(2π)^(-D)` for numerical collision compilation and Chapman-Enskog projection.
"""
struct MomentumGrid{D,T<:Real}
    points::Vector{NTuple{D,T}}
    weights::Vector{T}
    measure_factor::T

    function MomentumGrid{D,T}(
        points::Vector{NTuple{D,T}},
        weights::Vector{T},
        measure_factor::T=inv((2 * convert(T, pi))^D),
    ) where {D,T<:Real}
        length(points) == length(weights) || throw(
            DimensionMismatch("MomentumGrid points and weights must have equal length")
        )
        isempty(points) && throw(ArgumentError("MomentumGrid must be non-empty"))
        return new{D,T}(points, weights, measure_factor)
    end
end

function MomentumGrid(
    xs::AbstractVector{T}; weights=nothing, measure_factor::Union{Nothing,Real}=nothing
) where {T<:Real}
    FT = float(T)
    n = length(xs)
    n >= 1 || throw(ArgumentError("MomentumGrid requires at least 1 point"))
    pts = NTuple{1,FT}[(convert(FT, x),) for x in xs]
    wts = if weights === nothing
        if n == 1
            FT[one(FT)]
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
    mf = measure_factor === nothing ? inv(2 * convert(FT, pi)) : convert(FT, measure_factor)
    return MomentumGrid{1,FT}(pts, wts, mf)
end

function MomentumGrid(
    points::AbstractVector{P},
    weights::AbstractVector{W};
    measure_factor::Union{Nothing,Real}=nothing,
) where {P<:Tuple{Real,Vararg{Real}},W<:Real}
    D = fieldcount(P)
    T = promote_type(fieldtypes(P)...)
    FT = float(promote_type(T, W))
    pts = NTuple{D,FT}[ntuple(i -> convert(FT, p[i]), D) for p in points]
    wts = FT[convert(FT, v) for v in weights]
    mf = if measure_factor === nothing
        inv((2 * convert(FT, pi))^D)
    else
        convert(FT, measure_factor)
    end
    return MomentumGrid{D,FT}(pts, wts, mf)
end

function MomentumGrid(
    points::AbstractVector{P};
    weights::Union{Nothing,AbstractVector}=nothing,
    measure_factor::Union{Nothing,Real}=nothing,
) where {P<:Tuple{Real,Vararg{Real}}}
    D = fieldcount(P)
    FT = float(promote_type(fieldtypes(P)...))
    wts =
        weights === nothing ? ones(FT, length(points)) : FT[convert(FT, v) for v in weights]
    return MomentumGrid(points, wts; measure_factor=measure_factor)
end

Base.length(g::MomentumGrid) = length(g.points)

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
    grid=nothing,
    params=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(response, modes, V; params=params)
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

#########################
#  Unified collective_mode_poles for ResummedPropagator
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
        isfinite(Ω_next) || error("ResummedPropagator pole solver diverged at Ω = $Ω_curr")
        Ω_prev, f_prev = Ω_curr, f_curr
        Ω_curr = Ω_next
        f_curr = _scalar_det(denom_fn(Ω_curr))
    end
    abs(f_curr) <= tol || error(
        "ResummedPropagator pole solver did not converge within $maxiter iterations (|f| = $(abs(f_curr)))",
    )
    return CollectiveModePole(Ω_curr, abs(f_curr))
end

"""
    collective_mode_poles(W::ResummedPropagator; denominator, guesses, tol=1e-12, maxiter=64)
    collective_mode_poles(W::ResummedPropagator; G, loop_grid, guesses, ext=0.0, params=NamedTuple(), V_val=1.0, tol=1e-12, maxiter=64)

Solve the collective-mode pole equation `det(denominator(Ω)) = 0` starting from complex
frequency guesses `guesses`.

Handles scalar RPA denominators `1 - V(q) Π^R(q, Ω) = 0` as well as matrix T-matrix and
Bethe-Salpeter resummations `det(I - K Π(Ω)) = 0`. Returns a vector of `CollectiveModePole`s
sorted by frequency.
"""
function collective_mode_poles(
    W::ResummedPropagator;
    denominator=nothing,
    G=nothing,
    ext=0.0,
    grid=nothing,
    loop_grid=grid,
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
                "collective_mode_poles(W::ResummedPropagator) requires either `denominator=Ω -> ...` or `G=...` (propagator evaluator for W.insertion)",
            ),
        )
        loop_grid === nothing && throw(
            ArgumentError(
                "collective_mode_poles(W; G=...) requires `grid::MomentumGrid` (or `loop_grid::MomentumGrid`) to integrate W.insertion",
            ),
        )
        plan = compile(W.insertion; G=G, component=:R)
        pts = loop_grid.points
        wts = loop_grid.weights
        mf = loop_grid.measure_factor
        ext_sym = isempty(plan.ext_vars) ? :q : plan.ext_vars[1]
        # `W.insertion` already carries the exact Wick diagram sign (including closed fermion loop
        # `-1` for :ph and `+1` for :pp), matching `dyson_expand` `(1 - G_0 Σ)^{-1} G_0`.
        sign_rpa = -1
        function (Ω)
            ext_vec = if ext isa Tuple || ext isa AbstractVector
                vcat(ComplexF64[complex(float(x)) for x in ext], ComplexF64[Ω])
            else
                ComplexF64[complex(float(ext)), Ω]
            end
            p_ext = merge(NamedTuple(params), NamedTuple{(ext_sym,)}((ext_vec,)))
            acc = zero(ComplexF64)
            for (pt, wt) in zip(pts, wts)
                lvec = vcat(
                    ComplexF64[complex(float(x)) for x in pt],
                    ComplexF64[zero(ComplexF64)],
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
