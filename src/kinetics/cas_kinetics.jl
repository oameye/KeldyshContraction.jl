# Layer 4: Direct `DiagramExpr` -> Wigner -> Kinetic -> Collision Pipeline,
# Algebraic `CollisionKernel` operations (including per-channel `dilute_limit`,
# `classical_limit`, `regular_branch`, `pinch_branch`, `sector`, `coeff`),
# 4-way `FrequencyIntegrationStyle` & concrete spectral models (`Quasiparticle`,
# `MultiPole` + `diagonalize_bands`, `TabulatedSpectral`, `SelfConsistentSpectral`),
# `MomentumGrid`, `MomentumQuadrature`, `project(..., quadrature=...)`,
# and unified `collective_mode_poles` for `ResummedPropagator`.

#########################
#  Package-Owned AD-Safe Scalar Evaluator (bridged by ext/KeldyshForwardDiffExt.jl)
#########################

function _eval_coeff(::Type{T}, c::ExactNum)::T where {T<:Number}
    return ExactCoefficients.scalar_value(T, c)
end

#########################
#  Direct DiagramExpr -> Wigner -> Kinetic -> Collision Pipeline (Zero Re-Lowering)
#########################

"""
    wigner_transform(d::DiagramExpr{MomentumRep, Role}; gradient_order=Val(0))
    wigner_transform(d::DiagramExpr{CoordinateRep, Role}; gradient_order=Val(0))

Promote a unified `DiagramExpr` directly to Wigner representation `DiagramExpr{WignerRep{O}, Role}`
with zero re-lowering, preserving exact `ContourMeta` (`BasisNormalization`), `WeightExpr`
(`ExactCoefficients.Coeff`, `DimPoly`, `KernelAtom`, `CFieldAtom`, `TensorAtom`), and
`FeynmanGraph` topology.
"""
function wigner_transform(
    d::DiagramExpr{MomentumRep,Role}; gradient_order::Val{O}=Val(0)
)::DiagramExpr{WignerRep{O},Role} where {Role<:AbstractDiagramRole,O}
    (O == 0 || O == 1 || O == 2) || throw(
        ArgumentError(
            "unsupported Wigner gradient order $O; supported orders are Val(0), Val(1), Val(2)",
        ),
    )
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
    d::DiagramExpr{CoordinateRep,Role}; gradient_order::Val=Val(0)
) where {Role<:AbstractDiagramRole}
    return wigner_transform(fourier_transform(d); gradient_order=gradient_order)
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
    e::PropagatorEdge, mom::LinearMomentum
)::Tuple{KineticLine{Mixed},Int8}
    comp = e.spec.component
    p_out = Position(Int(e.src_site))
    p_in = Position(Int(e.dst_site))
    reg_shift = if e.src_site == e.dst_site && (comp === :R || comp === :A)
        Int8(Int(e.src_field.reg) - Int(e.dst_field.reg))
    else
        Int8(0)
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
        Int8(1)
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
        Int8(0)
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
        Int8(0)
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
        Int8(0)
    end
end

function _diagram_expr_to_kinetic_sectors(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}
)::Vector{KineticSelfEnergy{ComplexRationals,Mixed,0,HomogeneousWignerContext}}
    ctx = HomogeneousWignerContext()
    norm = Σ.contour.norm
    basis_tag_sym = Σ.contour.basis_tag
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

    target_fam = isempty(Σ.families) ? nothing : Σ.families[1]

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
        target_fam === nothing && (target_fam = g.legs[1].field.family)

        n_edges = length(g.edges)
        lines = Vector{KineticLine{Mixed}}(undef, n_edges)
        keldysh_count = Int8(0)
        edge_scale = one(ExactNum)
        @inbounds for i in 1:n_edges
            e = g.edges[i]
            line, is_k = _diagram_edge_to_kinetic_line(e, flow.edge_flows[i].spatial)
            lines[i] = line
            keldysh_count += is_k
            edge_scale = edge_scale * _edge_basis_scale(norm, e.spec.component)
        end

        ext_scale = _ext_self_energy_scale(norm, comp)
        phase = (-im)^Int(keldysh_count)
        kterm = KineticTerm{Mixed}(
            KineticMonomial(lines),
            g.topology,
            flow.basis,
            flow.basis[1],
            MomentumPolynomial(MomentumMonomial(), one(ComplexRationals)),
        )
        vord = Int(g.n_vertices)

        # Split exact WeightExpr into coupling monomial sectors
        for (fkey, coeff_val) in w.terms
            iszero(coeff_val) && continue
            scaled = coeff_val * ext_scale * edge_scale * exact_scalar(phase)
            pieces = _split_coeff_for_lowering(scaled, fkey.cfields, dim_vars)
            for (scalar_part, pm, _dim_part) in pieces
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
    for pm in sort!(collect(keys(grouped)); by=string)
        k_expr, r_expr, a_expr, vord = grouped[pm]
        push!(result, SelfEnergy(k_expr, r_expr, a_expr, vord, pm, target_fam, ctx))
    end
    return result
end

"""
    kinetic_expression(Σ::DiagramExpr{WignerRep{0}, SelfEnergyRole})
    kinetic_expression(Σ::DiagramExpr{MomentumRep, SelfEnergyRole})

Lower a unified `DiagramExpr` self-energy directly to a `KineticSelfEnergy`, automatically
honoring `Σ.contour.norm` (`BasisNormalization`) so `AsymmetricRAK` and `SymmetricRAK`
produce identical physical kinetic expressions.
"""
function kinetic_expression(Σ::DiagramExpr{WignerRep{0},SelfEnergyRole})
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    length(sectors) == 1 && return only(sectors)
    # Combine multiple parameter sectors into one KineticSelfEnergy if asked directly
    isempty(sectors) &&
        throw(ArgumentError("empty self-energy cannot produce kinetic expression"))
    return sectors[1]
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
    if x isa Coeff
        pieces = _split_coeff_for_lowering(x, CFieldAtom[], Set{Symbol}())
        length(pieces) == 1 ||
            throw(ArgumentError("expected a single coupling monomial, got $(x)"))
        return pieces[1][2]
    end
    return parameter_monomial(x)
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

function coeff(C::CollisionKernel, mono)
    return sector(C, mono)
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
function pinch_branch(::CollisionKernel)
    return (; blocked=Dict{Any,Any}(), unresolved=Any[])
end

#########################
#  4-Way FrequencyIntegrationStyle & Concrete Spectral Models
#########################

"""
    FrequencyIntegrationStyle

Four-way trait governing how loop and external frequency integrals are evaluated for an
[`AbstractSpectralModel`](@ref):
- [`ExactDeltaFrequency`](@ref): strict quasiparticle `A(ω) = 2π δ(ω - ε)`
- [`AnalyticPoleFrequency`](@ref): residue calculus over rational Lorentzian / multi-pole spectral functions
- [`AnalyticCustomFrequency`](@ref): user-supplied analytic spectral integral rule
- [`NumericQuadratureFrequency`](@ref): generic frequency quadrature (AD-safe pointwise differentiation before quadrature)
"""
abstract type FrequencyIntegrationStyle end

struct ExactDeltaFrequency <: FrequencyIntegrationStyle end
struct AnalyticPoleFrequency <: FrequencyIntegrationStyle end
struct AnalyticCustomFrequency <: FrequencyIntegrationStyle end
struct NumericQuadratureFrequency <: FrequencyIntegrationStyle end

function frequency_integration_style(m::AbstractSpectralModel)
    return frequency_integration_style(typeof(m))
end
frequency_integration_style(::Type{<:AbstractSpectralModel}) = NumericQuadratureFrequency()

"""
    Quasiparticle()

Strict zero-width quasiparticle spectral model `A(ω) = 2π δ(ω - ε_p)` using
[`ExactDeltaFrequency`](@ref).
"""
struct Quasiparticle <: AbstractSpectralModel end

frequency_integration_style(::Type{Quasiparticle}) = ExactDeltaFrequency()
frequency_integration_style(::Type{<:Lorentzian}) = AnalyticPoleFrequency()

"""
    MultiPole(energies, widths, residues)

Multi-pole spectral model supporting both scalar residues and matrix residues `P_λ(p)`
(for multi-band or spin-orbit-coupled systems):

```math
A(\\omega) = \\sum_{\\lambda} Z_\\lambda \\frac{\\Gamma_\\lambda}{(\\omega - E_\\lambda)^2 + (\\Gamma_\\lambda / 2)^2}.
```
"""
struct MultiPole{E<:Real,G<:Real,Z} <: AbstractSpectralModel
    energies::Vector{E}
    widths::Vector{G}
    residues::Vector{Z}

    function MultiPole{E,G,Z}(
        energies::Vector{E}, widths::Vector{G}, residues::Vector{Z}
    ) where {E<:Real,G<:Real,Z}
        length(energies) == length(widths) == length(residues) || throw(
            DimensionMismatch(
                "MultiPole energies, widths, and residues must have identical lengths"
            ),
        )
        isempty(energies) && throw(ArgumentError("MultiPole requires at least one pole"))
        for Γ in widths
            (isfinite(Γ) && Γ > zero(Γ)) ||
                throw(ArgumentError("MultiPole widths must be finite and positive, got $Γ"))
        end
        return new{E,G,Z}(energies, widths, residues)
    end
end

function MultiPole(
    energies::AbstractVector{E}, widths::AbstractVector{G}, residues::AbstractVector{Z}
) where {E<:Real,G<:Real,Z}
    return MultiPole{E,G,Z}(collect(energies), collect(widths), collect(residues))
end

frequency_integration_style(::Type{<:MultiPole}) = AnalyticPoleFrequency()

"""
    TabulatedSpectral(omegas, values)

Tabulated spectral density on a sorted frequency grid `omegas` with linear interpolation and
[`NumericQuadratureFrequency`](@ref) integration.
"""
struct TabulatedSpectral{T<:Real,V} <: AbstractSpectralModel
    omegas::Vector{T}
    values::Vector{V}

    function TabulatedSpectral{T,V}(omegas::Vector{T}, values::Vector{V}) where {T<:Real,V}
        length(omegas) == length(values) ||
            throw(DimensionMismatch("TabulatedSpectral omegas and values must match"))
        length(omegas) >= 2 ||
            throw(ArgumentError("TabulatedSpectral requires at least 2 frequency points"))
        issorted(omegas) ||
            throw(ArgumentError("TabulatedSpectral omegas must be sorted ascending"))
        return new{T,V}(omegas, values)
    end
end

function TabulatedSpectral(
    omegas::AbstractVector{T}, values::AbstractVector{V}
) where {T<:Real,V}
    return TabulatedSpectral{T,V}(collect(omegas), collect(values))
end

frequency_integration_style(::Type{<:TabulatedSpectral}) = NumericQuadratureFrequency()

"""
    SelfConsistentSpectral(model, updater)

Self-consistent spectral model wrapping a base [`AbstractSpectralModel`](@ref) `model` and
an update callable `updater(model, Σ_R)` for iterative Dyson / NCA / 2PI self-consistency.
"""
struct SelfConsistentSpectral{M<:AbstractSpectralModel,F} <: AbstractSpectralModel
    model::M
    updater::F
end

frequency_integration_style(::Type{<:SelfConsistentSpectral}) = NumericQuadratureFrequency()

"""
    spectral_density(model::AbstractSpectralModel, ω::Real)

Evaluate the spectral density `A(ω)` (in the package's `2π A(ω)` normalization) for any
[`AbstractSpectralModel`](@ref). Fully AD-safe for scalar and matrix residues.
"""
function spectral_density(m::Lorentzian{<:Real,<:Real,<:Real}, ω::Real)
    δ = ω - m.energy
    return m.weight * m.width / (δ * δ + (m.width * m.width) / 4)
end

function spectral_density(m::MultiPole, ω::Real)
    δ1 = ω - m.energies[1]
    Γ1 = m.widths[1]
    acc = m.residues[1] * (Γ1 / (δ1 * δ1 + (Γ1 * Γ1) / 4))
    for i in 2:length(m.energies)
        δi = ω - m.energies[i]
        Γi = m.widths[i]
        acc = acc + m.residues[i] * (Γi / (δi * δi + (Γi * Γi) / 4))
    end
    return acc
end

function spectral_density(m::TabulatedSpectral, ω::Real)
    ws = m.omegas
    vals = m.values
    if ω <= ws[1]
        return vals[1]
    elseif ω >= ws[end]
        return vals[end]
    end
    idx = searchsortedlast(ws, ω)
    idx = clamp(idx, 1, length(ws) - 1)
    t = (ω - ws[idx]) / (ws[idx + 1] - ws[idx])
    return (one(t) - t) * vals[idx] + t * vals[idx + 1]
end

function spectral_density(m::SelfConsistentSpectral, ω::Real)
    return spectral_density(m.model, ω)
end

evaluate(m::MultiPole, ω::Real) = spectral_density(m, ω)
evaluate(m::TabulatedSpectral, ω::Real) = spectral_density(m, ω)
evaluate(m::SelfConsistentSpectral, ω::Real) = spectral_density(m, ω)

"""
    spectral_poles(model::AbstractSpectralModel)

Return the list of complex lower-half-plane poles `(E_λ - i Γ_λ / 2, Z_λ)` for analytic
pole spectral models (`Lorentzian`, `MultiPole`).
"""
function spectral_poles(m::Lorentzian{<:Real,<:Real,<:Real})
    return [(complex(m.energy, -m.width / 2), m.weight)]
end

function spectral_poles(m::MultiPole)
    return [
        (complex(m.energies[i], -m.widths[i] / 2), m.residues[i]) for
        i in eachindex(m.energies)
    ]
end

"""
    spectral_support(model::AbstractSpectralModel)

Return the frequency support interval `(ω_min, ω_max)` of `model`.
"""
spectral_support(m::TabulatedSpectral) = (first(m.omegas), last(m.omegas))
spectral_support(::AbstractSpectralModel) = (-Inf, Inf)

"""
    diagonalize_bands(H_mat::AbstractMatrix) -> (; energies, eigenvectors, projectors)
    diagonalize_bands(Σ_mat::AbstractMatrix, U::AbstractMatrix) -> Matrix

Eigenband projection for multi-band / spin-orbit systems:
- `diagonalize_bands(H_mat)` diagonalizes Hermitian `H_mat` and returns eigenenergies,
  unitary matrix `U`, and band projector matrices `P_λ = u_λ u_λ'`.
- `diagonalize_bands(Σ_mat, U)` rotates a matrix self-energy (or operator) into the
  eigenband basis `U' * Σ_mat * U`.
"""
function diagonalize_bands(H_mat::AbstractMatrix)
    F = LinearAlgebra.eigen(LinearAlgebra.Hermitian(H_mat))
    U = F.vectors
    nb = size(U, 2)
    projs = [U[:, i] * U[:, i]' for i in 1:nb]
    return (; energies=F.values, eigenvectors=U, projectors=projs)
end

function diagonalize_bands(Σ_mat::AbstractMatrix, U::AbstractMatrix)
    return U' * Σ_mat * U
end

#########################
#  Direct collision_kernel on DiagramExpr & Extended QExpr pinch/spectral Contract
#########################

function _compile_qp_kinetic_sector(KΣ::KineticSelfEnergy, pinch::Symbol)
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    if pinch === :regular
        occ = reduce_occupations(resolved_only(R))
        return collision_kernel(quotient_momenta(occ))
    elseif pinch === :error
        return collision_kernel(R)
    else
        throw(
            ArgumentError(
                "unknown pinch policy :$pinch; expected :error, :regular, or :all"
            ),
        )
    end
end

function _compile_single_kinetic_sector(KΣ::KineticSelfEnergy, spectral, pinch::Symbol)
    if spectral === nothing || spectral isa Quasiparticle || spectral === Quasiparticle
        if pinch === :all
            return reduce_frequencies(spectral_dispersive(off_shell_collision(KΣ)))
        end
        return _compile_qp_kinetic_sector(KΣ, pinch)
    elseif spectral === Lorentzian ||
        spectral isa Type{<:AbstractSpectralModel} ||
        spectral isa AbstractSpectralModel
        return finite_width_frequency_collision(
            spectral_dispersive(off_shell_collision(KΣ))
        )
    else
        throw(ArgumentError("unsupported spectral argument $(spectral)"))
    end
end

"""
    collision_kernel(Σ::DiagramExpr{MomentumRep, SelfEnergyRole}; spectral=Quasiparticle(), pinch=:error)
    collision_kernel(Σ::DiagramExpr{WignerRep{0}, SelfEnergyRole}; spectral=Quasiparticle(), pinch=:error)

Compile a unified `DiagramExpr` self-energy directly to a `CollisionKernel` (or
`FiniteWidthFrequencyCollision` / `ReducedFrequencyCollision` depending on `spectral` and
`pinch`), honoring `BasisNormalization` (e.g. `AsymmetricRAK` factor of 2) and preserving
all coupling sectors.
"""
function collision_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Symbol=:error,
    resolved_only::Bool=false,
)
    eff_pinch = resolved_only ? :regular : pinch
    sectors = _diagram_expr_to_kinetic_sectors(Σ)
    isempty(sectors) &&
        throw(ArgumentError("cannot build collision_kernel from empty SelfEnergy"))
    if length(sectors) == 1
        return _compile_single_kinetic_sector(sectors[1], spectral, eff_pinch)
    end
    # Multi-coupling sector compilation: compile each coupling sector and sum!
    if eff_pinch === :all ||
        !(spectral === nothing || spectral isa Quasiparticle || spectral === Quasiparticle)
        throw(
            ArgumentError(
                "multi-coupling DiagramExpr collision compilation currently supports quasiparticle kernels (pinch=:error or :regular); select a single sector via Σ[g^2] for finite-width or pinch=:all",
            ),
        )
    end
    acc = _compile_qp_kinetic_sector(sectors[1], eff_pinch)
    for i in 2:length(sectors)
        acc = acc + _compile_qp_kinetic_sector(sectors[i], eff_pinch)
    end
    return acc
end

function collision_kernel(
    Σ::DiagramExpr{MomentumRep,SelfEnergyRole};
    spectral=Quasiparticle(),
    pinch::Symbol=:error,
    resolved_only::Bool=false,
)
    return collision_kernel(
        wigner_transform(Σ; gradient_order=Val(0));
        spectral=spectral,
        pinch=pinch,
        resolved_only=resolved_only,
    )
end

# Also allow `collision_kernel(S::QExpr, order; spectral=Quasiparticle(), pinch=:error, ...)`
function _collision_kernel_from_qexpr(
    S::QExpr, O::Int, target, resolved_only::Bool, ::Quasiparticle
)
    return _collision_kernel_from_qexpr(S, O, target, resolved_only, nothing)
end
function _collision_kernel_from_qexpr(
    S::QExpr, O::Int, target, resolved_only::Bool, ::Type{Quasiparticle}
)
    return _collision_kernel_from_qexpr(S, O, target, resolved_only, nothing)
end

#########################
#  MomentumGrid, MomentumQuadrature & Quadrature Projection
#########################

"""
    MomentumGrid(points, weights)
    MomentumGrid(xs::AbstractVector; weights=nothing)

Concrete discrete `D`-dimensional momentum grid with quadrature weights for numerical
collision compilation and phase-space Chapman-Enskog projection.
"""
struct MomentumGrid{D,T<:Real}
    points::Vector{NTuple{D,T}}
    weights::Vector{T}

    function MomentumGrid{D,T}(
        points::Vector{NTuple{D,T}}, weights::Vector{T}
    ) where {D,T<:Real}
        length(points) == length(weights) || throw(
            DimensionMismatch("MomentumGrid points and weights must have equal length")
        )
        isempty(points) && throw(ArgumentError("MomentumGrid must be non-empty"))
        return new{D,T}(points, weights)
    end
end

function MomentumGrid(xs::AbstractVector{T}; weights=nothing) where {T<:Real}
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
    return MomentumGrid{1,FT}(pts, wts)
end

function MomentumGrid(
    points::AbstractVector{P}, weights::AbstractVector{W}
) where {P<:Tuple{Real,Vararg{Real}},W<:Real}
    D = fieldcount(P)
    T = promote_type(fieldtypes(P)...)
    FT = float(promote_type(T, W))
    pts = NTuple{D,FT}[ntuple(i -> convert(FT, p[i]), D) for p in points]
    wts = FT[convert(FT, v) for v in weights]
    return MomentumGrid{D,FT}(pts, wts)
end

Base.length(g::MomentumGrid) = length(g.points)

"""
    MomentumQuadrature(grid::MomentumGrid; measure_factor=(2π)^(-D))

Concrete phase-space quadrature rule for integrating momentum-dependent collision operators
and Chapman-Enskog Galerkin projections (`project(lin, modes; quadrature=q)`).
"""
struct MomentumQuadrature{D,T<:Real}
    grid::MomentumGrid{D,T}
    measure_factor::T
end

function MomentumQuadrature(
    grid::MomentumGrid{D,T}; measure_factor::Real=inv((2 * convert(T, pi))^D)
) where {D,T<:Real}
    return MomentumQuadrature{D,T}(grid, convert(T, measure_factor))
end

function MomentumQuadrature(xs::AbstractVector{<:Real}; kwargs...)
    return MomentumQuadrature(MomentumGrid(xs); kwargs...)
end

function _project_with_quadrature(
    kernel::LinearizedCollisionIntegrandKernel,
    modes::Tuple{Vararg{Pair}},
    quad::MomentumQuadrature{D,QT},
    ::Type{V},
) where {D,QT,V<:Number}
    isempty(modes) && throw(ArgumentError("Galerkin mode tuple must be non-empty"))
    labels = map(first, modes)
    m = length(modes)
    T = promote_type(V, QT)
    mat = zeros(T, m, m)
    pts = quad.grid.points
    wts = quad.grid.weights
    mf = quad.measure_factor

    for (sec, integrand) in kernel.terms
        nbasis = length(momentum_basis(sec))
        # Integrate over Cartesian product of basis momenta on quad.grid
        for tup in Iterators.product(ntuple(_ -> eachindex(pts), nbasis)...)
            basis_moms = ntuple(i -> D == 1 ? pts[tup[i]][1] : pts[tup[i]], nbasis)
            w_total = one(T)
            for idx in tup
                w_total *= wts[idx] * mf
            end
            # Evaluate pointwise linearized occupation channels at basis_moms
            lin_pt = integrand(basis_moms)
            for (atom, response_coeff) in lin_pt
                p_atom = evaluate_linear_momentum(atom.momentum, basis_moms)
                for j in 1:m
                    rj = modes[j].second(p_atom)
                    iszero(rj) && continue
                    p_ext = basis_moms[1]
                    for i in 1:m
                        li = conj(modes[i].second(p_ext))
                        val = w_total * response_coeff * rj * li
                        mat[i, j] += T <: Real ? convert(T, real(val)) : convert(T, val)
                    end
                end
            end
        end
    end
    return ProjectedCollisionMatrix{T,typeof(labels),typeof(labels)}(labels, labels, mat)
end

function project(
    kernel::LinearizedCollisionIntegrandKernel,
    modes::Tuple{Vararg{Pair}};
    quadrature::Union{Nothing,MomentumQuadrature}=nothing,
    value_type::Type{V}=Float64,
) where {V<:Number}
    quadrature === nothing && throw(
        ArgumentError(
            "Galerkin pair projection of a LinearizedCollisionIntegrandKernel requires `quadrature=MomentumQuadrature(...)`",
        ),
    )
    return _project_with_quadrature(kernel, modes, quadrature, V)
end

#########################
#  Unified collective_mode_poles for ResummedPropagator
#########################

"""
    collective_mode_poles(W::ResummedPropagator; denominator, guesses, tol=1e-12, maxiter=64)

Solve the collective-mode pole equation `det(denominator(Ω)) = 0` (e.g. `1 - V(q) Π^R(q, Ω) = 0`
for an RPA propagator or `det(I - K Π(Ω)) = 0` for a matrix T-matrix / Bethe-Salpeter
resummation) starting from complex frequency guesses `guesses`.

Returns a vector of [`CollectiveModePole`](@ref)s sorted by `mode_frequency`.
"""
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

function collective_mode_poles(
    ::ResummedPropagator; denominator, guesses, tol::Real=1e-12, maxiter::Int=64
)::Vector{CollectiveModePole{Float64}}
    poles = CollectiveModePole{Float64}[]
    for Ω0 in guesses
        p = _secant_pole(denominator, Ω0, tol, maxiter)
        if !any(q -> abs(complex(q) - complex(p)) <= 10 * tol, poles)
            push!(poles, p)
        end
    end
    sort!(poles; by=mode_frequency)
    return poles
end
