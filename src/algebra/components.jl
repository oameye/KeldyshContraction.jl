############################################################
#  Typed Component Selectors & Render Format Singletons
############################################################

"""
    AbstractComponent

Open abstract supertype for compile-time component selectors passed to [`component`](@ref),
indexing (`Σ[Retarded]`, `G[Lesser]`), [`render`](@ref), [`compile`](@ref), and analytic
[`substitute`](@ref).

All built-in selectors accept both the type (`Retarded`) and an instance (`Retarded()`).
External packages can subtype `AbstractComponent` and extend [`component`](@ref) for custom
multi-component containers.
"""
abstract type AbstractComponent end

"""Retarded component selector (`R`, causal response `θ(t - t')`)."""
struct Retarded <: AbstractComponent end

"""Advanced component selector (`A`, anti-causal response `θ(t' - t)`)."""
struct Advanced <: AbstractComponent end

"""Keldysh (statistical / fluctuation) component selector (`K`)."""
struct Keldysh <: AbstractComponent end

"""Contour lesser component selector (`<`, `G^{+-}`)."""
struct Lesser <: AbstractComponent end

"""Contour greater component selector (`>`, `G^{-+}`)."""
struct Greater <: AbstractComponent end

"""Time-ordered contour component selector (`T`, `G^{++}`)."""
struct TimeOrdered <: AbstractComponent end

"""Anti-time-ordered contour component selector (`\\tilde{T}`, `G^{--}`)."""
struct AntiTimeOrdered <: AbstractComponent end

"""Internal Matsubara component singleton normalized from the exported [`Matsubara`](@ref) branch."""
struct MatsubaraComponent <: AbstractComponent end

"""Konstantinov-Perel right-mixing component selector (`⌈` / `rm`, real-to-imaginary)."""
struct RightMixing <: AbstractComponent end

"""Konstantinov-Perel left-mixing component selector (`⌉` / `lm`, imaginary-to-real)."""
struct LeftMixing <: AbstractComponent end

"""Formal (`q-q` / identically vanishing on physical states) component selector."""
struct Formal <: AbstractComponent end

"""Wildcard selector requesting all components (default for [`render`](@ref) and [`compile`](@ref))."""
struct AllComponents <: AbstractComponent end

"""
    Wightman(f1::Integer, f2::Integer)

Inter-fold Wightman component selector `W_{f1,f2}` on multi-fold [`OTOCContour`](@ref)
correlators and [`ContourBlock`](@ref)s.
"""
struct Wightman <: AbstractComponent
    fold1::Int16
    fold2::Int16
end
Wightman(f1::Integer, f2::Integer) = Wightman(Int16(f1), Int16(f2))

"""Normal diagonal Nambu block selector (`Σ_{11}`) for [`NambuSelfEnergy`](@ref)."""
struct NormalBlock <: AbstractComponent end

"""Anomalous off-diagonal Nambu block selector (`Δ = Σ_{12}`) for [`NambuSelfEnergy`](@ref)."""
struct AnomalousBlock <: AbstractComponent end

"""Conjugate anomalous Nambu block selector (`Δ̄ = Σ_{21}`) for [`NambuSelfEnergy`](@ref)."""
struct AnomalousBarBlock <: AbstractComponent end

"""Transposed normal Nambu block selector (`Σ_{22}`) for [`NambuSelfEnergy`](@ref)."""
struct NormalTransposeBlock <: AbstractComponent end

"""Affine collision offset component selector for affine collision containers."""
struct OffsetComponent <: AbstractComponent end

"""Affine collision distribution-coefficient component selector for affine collision containers."""
struct DistributionComponent <: AbstractComponent end

"""Total combined response selector for finite-width collision linearizations."""
struct TotalComponent <: AbstractComponent end

"""Fixed-model occupation response selector for finite-width collision linearizations."""
struct OccupationComponent <: AbstractComponent end

"""Spectral-data response selector for finite-width collision linearizations."""
struct SpectralComponent <: AbstractComponent end

const ComponentArg = Union{AbstractComponent,Type{<:AbstractComponent},BranchId}
const NonInstanceComponentArg = Union{Type{<:AbstractComponent},BranchId}

@inline as_component(c::AbstractComponent) = c
@inline as_component(::Type{C}) where {C<:AbstractComponent} = C()
@inline function as_component(b::BranchId)
    b.kind === BranchKind.Imaginary && return MatsubaraComponent()
    return throw(
        ArgumentError(
            "expected an AbstractComponent selector or Matsubara BranchId, got $b"
        ),
    )
end

#########################
#  Render Format Singletons
#########################

"""
    AbstractRenderFormat

Open abstract supertype for output formats passed to [`render`](@ref).

All built-in formats accept both the type (`LaTeX`) and an instance (`LaTeX()`).
"""
abstract type AbstractRenderFormat end

"""Abstract supertype for math text renderers ([`Plain`](@ref), [`LaTeX`](@ref), [`Typst`](@ref))."""
abstract type AbstractMathFormat <: AbstractRenderFormat end

"""Plain-text Unicode rendering format for [`render`](@ref)."""
struct Plain <: AbstractMathFormat end

"""LaTeX math rendering format for [`render`](@ref)."""
struct LaTeX <: AbstractMathFormat end

"""Typst math rendering format for [`render`](@ref)."""
struct Typst <: AbstractMathFormat end

"""Typst CeTZ Feynman diagram rendering format for [`render`](@ref)."""
struct CeTZ <: AbstractRenderFormat end

"""SVG Feynman diagram rendering format for [`render`](@ref)."""
struct SVG <: AbstractRenderFormat end

"""TikZ-Feynman LaTeX diagram rendering format for [`render`](@ref)."""
struct TikZ <: AbstractRenderFormat end

"""Graphviz DOT diagram rendering format for [`render`](@ref)."""
struct DOT <: AbstractRenderFormat end

const RenderFormatArg = Union{AbstractRenderFormat,Type{<:AbstractRenderFormat}}

@inline as_render_format(f::AbstractRenderFormat) = f
@inline as_render_format(::Type{F}) where {F<:AbstractRenderFormat} = F()
