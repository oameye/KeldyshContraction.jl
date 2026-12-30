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

#########################
#  Typed Policy Singletons (Channels, Pinch, Convolution, Variation, Stochastic, Metric, Backend)
#########################

@enumx ChannelKind::UInt8 begin
    Dyson = 1
    ParticleHole = 2
    ParticleParticle = 3
    Diffuson = 4
    Cooperon = 5
end

"""
    AbstractChannel

Open abstract supertype for scattering and resummation channel selectors passed to
[`bubble`](@ref), [`dyson_resum`](@ref), and [`bethe_salpeter_resum`](@ref).

All built-in channels accept both the type (`ParticleHole`) and an instance (`ParticleHole()`).
"""
abstract type AbstractChannel end

"""Particle-hole (RPA / density-response) channel selector."""
struct ParticleHole <: AbstractChannel end

"""Particle-particle (Cooper / T-matrix pairing) channel selector."""
struct ParticleParticle <: AbstractChannel end

"""Disorder diffuson ladder channel selector."""
struct Diffuson <: AbstractChannel end

"""Disorder maximally-crossed Cooperon channel selector."""
struct Cooperon <: AbstractChannel end

"""Default Dyson self-energy resummation channel selector."""
struct DysonChannel <: AbstractChannel end

const ChannelArg = Union{AbstractChannel,Type{<:AbstractChannel}}

@inline as_channel(c::AbstractChannel) = c
@inline as_channel(::Type{C}) where {C<:AbstractChannel} = C()

to_channel_kind(::DysonChannel)::ChannelKind.T = ChannelKind.Dyson
to_channel_kind(::ParticleHole)::ChannelKind.T = ChannelKind.ParticleHole
to_channel_kind(::ParticleParticle)::ChannelKind.T = ChannelKind.ParticleParticle
to_channel_kind(::Diffuson)::ChannelKind.T = ChannelKind.Diffuson
to_channel_kind(::Cooperon)::ChannelKind.T = ChannelKind.Cooperon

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

"""
    AbstractVariationMode

Open abstract supertype for functional variation modes passed to [`δ`](@ref),
[`vary`](@ref), and [`one_point_eom`](@ref).
"""
abstract type AbstractVariationMode end

"""Explicit partial variation `∂/∂A|_G` acting only on explicit background-field factors."""
struct PartialVariation <: AbstractVariationMode end

"""Full Dyson chain-rule variation `∂/∂A|_G + (δ/δG) ∘ (G Λ_A G)`."""
struct TotalVariation <: AbstractVariationMode end

const VariationModeArg = Union{AbstractVariationMode,Type{<:AbstractVariationMode}}

@inline as_variation_mode(m::AbstractVariationMode) = m
@inline as_variation_mode(::Type{M}) where {M<:AbstractVariationMode} = M()

"""
    AbstractStochasticCalculus

Open abstract supertype for stochastic-integral discretization conventions passed to
[`msr_action`](@ref).
"""
abstract type AbstractStochasticCalculus end

"""Ito discretization convention (zero functional Jacobian) for [`msr_action`](@ref)."""
struct Ito <: AbstractStochasticCalculus end

"""Stratonovich discretization convention (midpoint Jacobian `+(i/2) ∂F/∂ϕ`) for [`msr_action`](@ref)."""
struct Stratonovich <: AbstractStochasticCalculus end

const StochasticCalculusArg = Union{
    AbstractStochasticCalculus,Type{<:AbstractStochasticCalculus}
}

@inline as_stochastic_calculus(s::AbstractStochasticCalculus) = s
@inline as_stochastic_calculus(::Type{S}) where {S<:AbstractStochasticCalculus} = S()

"""
    AbstractMetricSignature

Open abstract supertype for spacetime metric signatures passed to [`WignerJet`](@ref).
"""
abstract type AbstractMetricSignature end

"""Canonical / Euclidean signature `(+1, +1, ..., +1)` for [`WignerJet`](@ref)."""
struct CanonicalSignature <: AbstractMetricSignature end

"""Minkowski signature `(+1, -1, ..., -1)` for [`WignerJet`](@ref)."""
struct MinkowskiSignature <: AbstractMetricSignature end

const MetricSignatureArg = Union{AbstractMetricSignature,Type{<:AbstractMetricSignature}}

"""Fundamental `SU(N)` gauge generator policy for [`covariant_partial`](@ref)."""
struct FundamentalGenerator end

"""
    AbstractCompileBackend

Open abstract supertype for compilation backends passed to [`compile`](@ref).
"""
abstract type AbstractCompileBackend end

"""Default concrete AD-safe `CompiledPlan` backend for [`compile`](@ref)."""
struct PlanBackend <: AbstractCompileBackend end

const CompileBackendArg = Union{AbstractCompileBackend,Type{<:AbstractCompileBackend}}

@inline as_compile_backend(b::AbstractCompileBackend) = b
@inline as_compile_backend(::Type{B}) where {B<:AbstractCompileBackend} = B()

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
