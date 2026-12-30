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

function component end
component(x, which::NonInstanceComponentArg) = component(x, as_component(which))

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

#########################
#  Typed Policies (Closed Enums & Return-Type-Determining Singletons)
#########################

"""
    ChannelKind

Closed 1-byte enum selecting scattering and resummation channels in [`bubble`](@ref),
[`dyson_resum`](@ref), and [`bethe_salpeter_resum`](@ref):
`ChannelKind.Dyson`, `ChannelKind.ParticleHole`, `ChannelKind.ParticleParticle`,
`ChannelKind.Diffuson`, `ChannelKind.Cooperon`.
"""
@enumx ChannelKind::UInt8 begin
    Dyson = 1
    ParticleHole = 2
    ParticleParticle = 3
    Diffuson = 4
    Cooperon = 5
end

"""
    VariationMode

Closed 1-byte enum selecting functional variation mode in [`δ`](@ref), [`vary`](@ref),
and [`one_point_eom`](@ref):
- `VariationMode.Partial`: explicit partial derivative `∂/∂A|_G` acting only on explicit
  background-field factors.
- `VariationMode.Total`: full Dyson chain rule `∂/∂A|_G + (δ/δG) ∘ (G Λ_A G)`.
"""
@enumx VariationMode::UInt8 begin
    Partial = 1
    Total = 2
end

"""
    StochasticCalculus

Closed 1-byte enum selecting the stochastic-integral discretization convention in
[`msr_action`](@ref):
- `StochasticCalculus.Ito`: Ito discretization (zero functional Jacobian).
- `StochasticCalculus.Stratonovich`: Stratonovich midpoint discretization (adds Jacobian
  `+(i/2) ∂F/∂ϕ`).
"""
@enumx StochasticCalculus::UInt8 begin
    Ito = 1
    Stratonovich = 2
end

"""
    MetricSignature

Closed 1-byte enum selecting standard spacetime metric signatures in [`WignerJet`](@ref),
[`moyal_star`](@ref), and [`moyal_star_jet`](@ref):
- `MetricSignature.Canonical`: Euclidean `(+1, +1, ..., +1)`.
- `MetricSignature.Minkowski`: Lorentzian `(+1, -1, ..., -1)`.
"""
@enumx MetricSignature::UInt8 begin
    Canonical = 1
    Minkowski = 2
end

"""
    AbstractPinchPolicy

Open abstract supertype for causal-frequency pinch handling policies passed to
[`collision_kernel`](@ref).

Built-in policies: [`StrictPinch`](@ref) (default, throw on unresolved pinches),
[`RegularPinch`](@ref) (discard blocked pinch sectors), and [`AllPinch`](@ref) (return the
full frequency-reduced expression retaining both branches).
"""
abstract type AbstractPinchPolicy end

"""Strict pinch policy: throw an error if unresolved causal-frequency pinches remain."""
struct StrictPinch <: AbstractPinchPolicy end

"""Regular-branch pinch policy: discard blocked pinch sectors and return regular kinetics."""
struct RegularPinch <: AbstractPinchPolicy end

"""Retain-all pinch policy: return the full frequency reduction including blocked branches."""
struct AllPinch <: AbstractPinchPolicy end

const PinchPolicyArg = Union{AbstractPinchPolicy,Type{<:AbstractPinchPolicy}}

@inline as_pinch_policy(p::AbstractPinchPolicy) = p
@inline as_pinch_policy(::Type{P}) where {P<:AbstractPinchPolicy} = P()

"""
    AbstractConvolutionMode

Open abstract supertype for momentum-convolution modes passed to [`k_convolution`](@ref).
"""
abstract type AbstractConvolutionMode end

"""Self-energy convolution mode: `(1/N_k) ∑_q A[q] B[k - q]`."""
struct SelfEnergyMode <: AbstractConvolutionMode end

"""Polarization bubble cross-correlation mode: `(1/N_k) ∑_k A[k + q] B[k]`."""
struct BubbleMode <: AbstractConvolutionMode end

const ConvolutionModeArg = Union{AbstractConvolutionMode,Type{<:AbstractConvolutionMode}}

@inline as_convolution_mode(m::AbstractConvolutionMode) = m
@inline as_convolution_mode(::Type{M}) where {M<:AbstractConvolutionMode} = M()

# Internal default sentinel for `covariant_partial` fundamental SU(N) generators.
struct FundamentalGenerator end

"""
    BackgroundStyle

Open trait governing how a background occupation distribution is queried during kinetic
evaluation and linearization. Subtypes are [`PointwiseBackground`](@ref) and
[`MomentumBackground`](@ref).

Custom distribution types opt in by implementing two methods:
- `background_style(::Type{MyDist}) = MomentumBackground()` (or `PointwiseBackground()`)
- `background_value(bg::MyDist, family, p)` (or `background_value(bg::MyDist, atom)`)
"""
abstract type BackgroundStyle end

"""
    PointwiseBackground()

Trait tag for backgrounds evaluated directly on an `OccupationAtom` via `background_value(bg, atom)`.
"""
struct PointwiseBackground <: BackgroundStyle end

"""
    MomentumBackground()

Trait tag for momentum-dependent backgrounds queried via `background_value(bg, family, p)`.
"""
struct MomentumBackground <: BackgroundStyle end
