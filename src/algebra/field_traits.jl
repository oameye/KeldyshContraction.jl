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

"""Abstract supertype for declarative field-species markers accepted by `@qfields`."""
abstract type AbstractFieldKind end

struct RealBoson <: AbstractFieldKind end
struct Majorana <: AbstractFieldKind end
struct Ghost <: AbstractFieldKind end
struct QuenchedDisorder <: AbstractFieldKind end
struct MSRField <: AbstractFieldKind end
struct PopovFedotov <: AbstractFieldKind end

# 1. ExchangeStatistics trait
abstract type ExchangeStatistics end
"""
    CommutingExchange

Exchange-statistics trait indicating commuting (bosonic) fields with exchange sign `+1`.
"""
struct CommutingExchange <: ExchangeStatistics end
"""
    GrassmannExchange

Exchange-statistics trait indicating anticommuting (Grassmann/fermionic) fields with exchange sign `-1`.
"""
struct GrassmannExchange <: ExchangeStatistics end

# 2. KMSStatistics trait
abstract type KMSStatistics end
"""
    PeriodicKMS

Thermal KMS boundary trait indicating periodic imaginary-time boundary conditions (`+1`).
"""
struct PeriodicKMS <: KMSStatistics end
"""
    AntiperiodicKMS

Thermal KMS boundary trait indicating antiperiodic imaginary-time boundary conditions (`-1`).
"""
struct AntiperiodicKMS <: KMSStatistics end
struct TwistedKMS{T<:Real} <: KMSStatistics
    phase::T
end
struct ClassicalFDT <: KMSStatistics end
struct NoKMS <: KMSStatistics end

# 3. CausalStructure trait
abstract type CausalStructure end
"""
    DynamicalCausal

Causal-structure trait for propagating dynamical fields with retarded/advanced causality.
"""
struct DynamicalCausal <: CausalStructure end
"""
    StaticDisorderCausal

Causal-structure trait for static quenched-disorder lines carrying zero frequency.
"""
struct StaticDisorderCausal <: CausalStructure end
struct InstantaneousCausal <: CausalStructure end

# 4. ConjugationStructure trait
abstract type ConjugationStructure end
"""
    ComplexConjugation

Conjugation trait for complex fields with distinct barred partner (`bar(ψ) != ψ`).
"""
struct ComplexConjugation <: ConjugationStructure end
"""
    RealConjugation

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

@inline function exchange_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Fermion ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.Ghost ||
        tag === FieldKindTag.PopovFedotov
        return GrassmannExchange()
    end
    return CommutingExchange()
end

@inline function causal_structure(tag::FieldKindTag.T)
    tag === FieldKindTag.QuenchedDisorder && return StaticDisorderCausal()
    return DynamicalCausal()
end

@inline function conjugation_structure(tag::FieldKindTag.T)
    if tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.QuenchedDisorder ||
        tag === FieldKindTag.MSR
        return RealConjugation()
    end
    return ComplexConjugation()
end

exchange_statistics(::Type{Boson}) = CommutingExchange()
exchange_statistics(::Type{RealBoson}) = CommutingExchange()
exchange_statistics(::Type{Fermion}) = GrassmannExchange()
exchange_statistics(::Type{Majorana}) = GrassmannExchange()
exchange_statistics(::Type{Ghost}) = GrassmannExchange()
exchange_statistics(::Type{QuenchedDisorder}) = CommutingExchange()
exchange_statistics(::Type{MSRField}) = CommutingExchange()
exchange_statistics(::Type{PopovFedotov}) = GrassmannExchange()

kms_statistics(::Type{Boson}) = PeriodicKMS()
kms_statistics(::Type{RealBoson}) = PeriodicKMS()
kms_statistics(::Type{Fermion}) = AntiperiodicKMS()
kms_statistics(::Type{Majorana}) = AntiperiodicKMS()
kms_statistics(::Type{Ghost}) = PeriodicKMS()
kms_statistics(::Type{QuenchedDisorder}) = NoKMS()
kms_statistics(::Type{MSRField}) = ClassicalFDT()
kms_statistics(::Type{PopovFedotov}) = TwistedKMS(1 // 2)

causal_structure(::Type{QuenchedDisorder}) = StaticDisorderCausal()
causal_structure(::Type{<:Union{Statistics,AbstractFieldKind}}) = DynamicalCausal()

conjugation_structure(::Type{RealBoson}) = RealConjugation()
conjugation_structure(::Type{Majorana}) = RealConjugation()
conjugation_structure(::Type{QuenchedDisorder}) = RealConjugation()
conjugation_structure(::Type{MSRField}) = RealConjugation()
conjugation_structure(::Type{<:Union{Statistics,AbstractFieldKind}}) = ComplexConjugation()
