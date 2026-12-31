# Orthogonal Holy traits on quantum field kinds and built-in field species:
# - ExchangeStatistics: CommutingExchange (+1) vs GrassmannExchange (-1)
# - KMSStatistics: PeriodicKMS (+1), AntiperiodicKMS (-1), TwistedKMS{T}, ClassicalFDT, NoKMS
# - CausalStructure: DynamicalCausal, StaticDisorderCausal, InstantaneousCausal
# - ConjugationStructure: ComplexConjugation, RealConjugation

# Concrete 1-byte tag for built-in field species carried by FieldFamily and FieldAtom.
@enumx FieldKindTag::UInt8 begin
    Boson = 0
    RealBoson = 1
    Fermion = 2
    Majorana = 3
    Ghost = 4
    QuenchedDisorder = 5
    MSR = 6
    PopovFedotov = 7
end

const CAUSAL_DYNAMICAL = UInt8(0)
const CAUSAL_STATIC_DISORDER = UInt8(1)
const CAUSAL_INSTANTANEOUS = UInt8(2)

const KMS_PERIODIC = UInt8(0)
const KMS_ANTIPERIODIC = UInt8(1)
const KMS_TWISTED = UInt8(2)
const KMS_CLASSICAL_FDT = UInt8(3)
const KMS_NONE = UInt8(4)

"""Concrete `isbits` lossless storage of causal and KMS trait data for `FieldFamily` and `FieldAtom`."""
struct FieldTraitFlags
    causal::UInt8
    kms::UInt8
    kms_phase::Rational{Int64}
end

@inline function Base.isequal(a::FieldTraitFlags, b::FieldTraitFlags)::Bool
    return a.causal == b.causal && a.kms == b.kms && a.kms_phase == b.kms_phase
end
Base.:(==)(a::FieldTraitFlags, b::FieldTraitFlags) = isequal(a, b)
function Base.hash(t::FieldTraitFlags, h::UInt)
    return hash(FieldTraitFlags, hash(t.kms_phase, hash(t.kms, hash(t.causal, h))))
end
function Base.isless(a::FieldTraitFlags, b::FieldTraitFlags)::Bool
    a.causal == b.causal || return a.causal < b.causal
    a.kms == b.kms || return a.kms < b.kms
    return a.kms_phase < b.kms_phase
end

"""
    AbstractFieldKind

Open abstract supertype for declarative field-species markers accepted by `@qfields`.
"""
abstract type AbstractFieldKind end

struct RealBoson <: AbstractFieldKind end
struct Majorana <: AbstractFieldKind end
struct Ghost <: AbstractFieldKind end
struct QuenchedDisorder <: AbstractFieldKind end
struct MSRJField <: AbstractFieldKind end
struct PopovFedotov <: AbstractFieldKind end

# 1. ExchangeStatistics trait
abstract type ExchangeStatistics end
"""
    CommutingExchange()

Exchange-statistics trait indicating commuting (bosonic) fields with exchange sign `+1`.
"""
struct CommutingExchange <: ExchangeStatistics end
"""
    GrassmannExchange()

Exchange-statistics trait indicating anticommuting (Grassmann/fermionic) fields with exchange sign `-1`.
"""
struct GrassmannExchange <: ExchangeStatistics end

# 2. KMSStatistics trait
abstract type KMSStatistics end
"""
    PeriodicKMS()

Thermal KMS boundary trait indicating periodic imaginary-time boundary conditions (`+1`).
"""
struct PeriodicKMS <: KMSStatistics end
"""
    AntiperiodicKMS()

Thermal KMS boundary trait indicating antiperiodic imaginary-time boundary conditions (`-1`).
"""
struct AntiperiodicKMS <: KMSStatistics end
"""
    TwistedKMS(phase)

Thermal KMS boundary trait with twisted imaginary-time boundary phase `exp(2πi * phase)`
(for example `TwistedKMS(1 // 2)` for [`PopovFedotov`](@ref) pseudofermions).
"""
struct TwistedKMS{T<:Real} <: KMSStatistics
    phase::T
end
"""
    ClassicalFDT()

Thermal trait indicating classical fluctuation-dissipation statistics (used by [`MSRJField`](@ref)).
"""
struct ClassicalFDT <: KMSStatistics end
"""
    NoKMS()

Thermal trait indicating non-thermal fields with no KMS boundary condition (such as [`QuenchedDisorder`](@ref)).
"""
struct NoKMS <: KMSStatistics end

# 3. CausalStructure trait
abstract type CausalStructure end
"""
    DynamicalCausal()

Causal-structure trait for propagating dynamical fields with retarded/advanced causality.
"""
struct DynamicalCausal <: CausalStructure end
"""
    StaticDisorderCausal()

Causal-structure trait for static quenched-disorder lines carrying zero frequency.
"""
struct StaticDisorderCausal <: CausalStructure end
"""
    InstantaneousCausal()

Causal-structure trait for instantaneous non-retarded auxiliary or Coulomb fields.
"""
struct InstantaneousCausal <: CausalStructure end

# 4. ConjugationStructure trait
abstract type ConjugationStructure end
"""
    ComplexConjugation()

Conjugation trait for complex fields with distinct barred partner (`bar(ψ) != ψ`).
"""
struct ComplexConjugation <: ConjugationStructure end
"""
    RealConjugation()

Conjugation trait for self-conjugate real or Majorana fields (`bar(ϕ) == ϕ`).
"""
struct RealConjugation <: ConjugationStructure end

@inline function _default_field_kind_tag(
    stats::FieldStatistics.T, self_conjugate::Bool
)::FieldKindTag.T
    if stats === FieldStatistics.Bosonic
        return self_conjugate ? FieldKindTag.RealBoson : FieldKindTag.Boson
    else
        return self_conjugate ? FieldKindTag.Majorana : FieldKindTag.Fermion
    end
end

@inline function _default_field_traits(tag::FieldKindTag.T)::FieldTraitFlags
    if tag === FieldKindTag.Boson ||
        tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Ghost
        return FieldTraitFlags(CAUSAL_DYNAMICAL, KMS_PERIODIC, Int64(0) // Int64(1))
    elseif tag === FieldKindTag.Fermion || tag === FieldKindTag.Majorana
        return FieldTraitFlags(CAUSAL_DYNAMICAL, KMS_ANTIPERIODIC, Int64(0) // Int64(1))
    elseif tag === FieldKindTag.PopovFedotov
        return FieldTraitFlags(CAUSAL_DYNAMICAL, KMS_TWISTED, Int64(1) // Int64(2))
    elseif tag === FieldKindTag.MSR
        return FieldTraitFlags(CAUSAL_DYNAMICAL, KMS_CLASSICAL_FDT, Int64(0) // Int64(1))
    else
        return FieldTraitFlags(CAUSAL_STATIC_DISORDER, KMS_NONE, Int64(0) // Int64(1))
    end
end

@inline _causal_tag(::DynamicalCausal)::UInt8 = CAUSAL_DYNAMICAL
@inline _causal_tag(::StaticDisorderCausal)::UInt8 = CAUSAL_STATIC_DISORDER
@inline _causal_tag(::InstantaneousCausal)::UInt8 = CAUSAL_INSTANTANEOUS

@inline _kms_phase_rational(x::Integer)::Rational{Int64} = Rational{Int64}(x)
@inline _kms_phase_rational(x::Rational)::Rational{Int64} = Rational{Int64}(x)
@inline _kms_phase_rational(x::Real)::Rational{Int64} = rationalize(Int64, float(x))

@inline _kms_tag_phase(::PeriodicKMS) = (KMS_PERIODIC, Int64(0) // Int64(1))
@inline _kms_tag_phase(::AntiperiodicKMS) = (KMS_ANTIPERIODIC, Int64(0) // Int64(1))
@inline _kms_tag_phase(k::TwistedKMS) = (KMS_TWISTED, _kms_phase_rational(k.phase))
@inline _kms_tag_phase(::ClassicalFDT) = (KMS_CLASSICAL_FDT, Int64(0) // Int64(1))
@inline _kms_tag_phase(::NoKMS) = (KMS_NONE, Int64(0) // Int64(1))

@inline function _field_traits_from_kind(
    ::Type{K}
)::FieldTraitFlags where {K<:AbstractFieldKind}
    ctag = _causal_tag(causal_structure(K))
    ktag, kphase = _kms_tag_phase(kms_statistics(K))
    return FieldTraitFlags(ctag, ktag, kphase)
end

exchange_statistics(::Type{Boson}) = CommutingExchange()
exchange_statistics(::Type{RealBoson}) = CommutingExchange()
exchange_statistics(::Type{Fermion}) = GrassmannExchange()
exchange_statistics(::Type{Majorana}) = GrassmannExchange()
exchange_statistics(::Type{Ghost}) = GrassmannExchange()
exchange_statistics(::Type{QuenchedDisorder}) = CommutingExchange()
exchange_statistics(::Type{MSRJField}) = CommutingExchange()
exchange_statistics(::Type{PopovFedotov}) = GrassmannExchange()

kms_statistics(::Type{Boson}) = PeriodicKMS()
kms_statistics(::Type{RealBoson}) = PeriodicKMS()
kms_statistics(::Type{Fermion}) = AntiperiodicKMS()
kms_statistics(::Type{Majorana}) = AntiperiodicKMS()
kms_statistics(::Type{Ghost}) = PeriodicKMS()
kms_statistics(::Type{QuenchedDisorder}) = NoKMS()
kms_statistics(::Type{MSRJField}) = ClassicalFDT()
kms_statistics(::Type{PopovFedotov}) = TwistedKMS(1 // 2)

causal_structure(::Type{QuenchedDisorder}) = StaticDisorderCausal()
causal_structure(::Type{<:Union{Statistics,AbstractFieldKind}}) = DynamicalCausal()

conjugation_structure(::Type{RealBoson}) = RealConjugation()
conjugation_structure(::Type{Majorana}) = RealConjugation()
conjugation_structure(::Type{QuenchedDisorder}) = RealConjugation()
conjugation_structure(::Type{MSRJField}) = RealConjugation()
conjugation_structure(::Type{<:Union{Statistics,AbstractFieldKind}}) = ComplexConjugation()
