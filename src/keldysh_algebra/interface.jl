########################
#   Field Types
########################

"""Abstract type representing expressions involving Keldysh fields."""
abstract type QField end

const CSym = SymbolicUtils.BasicSymbolic{
    isdefined(SymbolicUtils, :SymReal) ? SymbolicUtils.SymReal : Number
}

"""Abstract type representing a fundamental Keldysh field."""
abstract type QSym <: QField end

"""Statistics carried by a Keldysh field."""
abstract type Statistics end

"""
    Boson

Bosonic field statistics.
"""
struct Boson <: Statistics end

"""
    Fermion

Fermionic field statistics.
"""
struct Fermion <: Statistics end

# Internal per-family statistics tag used to preserve Boson/Fermion identity inside `Mixed`.
@enumx FieldStatistics::UInt8 begin
    Bosonic = 0
    Fermionic = 1
end

"""Mixed bosonic and fermionic field statistics."""
struct Mixed <: Statistics end

# Internal orientation tag for barred/unbarred path-integral fields.
@enumx Orientation::UInt8 begin
    Unbarred = 0
    Barred = 1
end

# Internal two-valued Keldysh index stored by `Field`.
@enumx KeldyshIndex::UInt8 begin
    First = 0
    Second = 1
end

# User-facing bosonic Keldysh index enum (`Quantum`, `Classical`), distinct from
# fermionic Larkin-Ovchinnikov indices `ψ[1]` / `ψ[2]` so `ψ[Classical]` is caught cleanly.
@enumx BosonIndex::UInt8 begin
    Quantum = 0
    Classical = 1
end

@inline function to_keldysh_index(k::BosonIndex.T)::KeldyshIndex.T
    return k === BosonIndex.Quantum ? KeldyshIndex.First : KeldyshIndex.Second
end

@inline function fermion_lo_keldysh_index(i::Integer)::KeldyshIndex.T
    i == 1 && return KeldyshIndex.First
    i == 2 && return KeldyshIndex.Second
    return throw(ArgumentError("Fermionic Larkin-Ovchinnikov index must be 1 or 2, got $i"))
end

"""
    Quantum

Quantum bosonic Keldysh component (`ϕ[Quantum]`).
"""
const Quantum = BosonIndex.Quantum

"""
    Classical

Classical bosonic Keldysh component (`ϕ[Classical]`).
"""
const Classical = BosonIndex.Classical

# Internal Larkin-Ovchinnikov slot aliases (`First` / `Second`).
const One = KeldyshIndex.First
const Two = KeldyshIndex.Second

# Internal field-index kind used by `FieldIndices`.
@enumx IndexKind::UInt8 begin
    Spin = 0
    Flavor = 1
    Band = 2
    Species = 3
end

const INDEX_KIND_NAMES = (:spin, :flavor, :band, :species)
const MAX_FIELD_INDICES = length(INDEX_KIND_NAMES)
const NO_FIELD_INDEX = typemin(Int16)

"""Internal field index such as spin, flavor, band, or species."""
struct FieldIndex
    kind::IndexKind.T
    value::Int16
end

@inline field_index_slot(kind::IndexKind.T) = Int(kind) + 1

Base.isequal(a::FieldIndex, b::FieldIndex) = a.kind === b.kind && a.value == b.value
Base.hash(x::FieldIndex, h::UInt) = hash(x.kind, hash(x.value, h))
function Base.isless(a::FieldIndex, b::FieldIndex)
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    return a.value < b.value
end

"""Internal indices of a Keldysh field."""
struct FieldIndices
    spin::Int16
    flavor::Int16
    band::Int16
    species::Int16
end

@inline slots(x::FieldIndices) = (x.spin, x.flavor, x.band, x.species)
@inline has_field_index(value::Int16) = value != NO_FIELD_INDEX

FieldIndices() = FieldIndices(ntuple(_ -> NO_FIELD_INDEX, MAX_FIELD_INDICES)...)

function FieldIndices(indices::Vararg{FieldIndex,N}) where {N}
    N <= MAX_FIELD_INDICES ||
        throw(ArgumentError("at most $MAX_FIELD_INDICES field indices are supported"))

    values = ntuple(_ -> NO_FIELD_INDEX, MAX_FIELD_INDICES)
    for idx in indices
        idx.value == NO_FIELD_INDEX && throw(
            ArgumentError("$(NO_FIELD_INDEX) is reserved as the absent-index sentinel")
        )
        slot = field_index_slot(idx.kind)
        has_field_index(values[slot]) &&
            throw(ArgumentError("duplicate $(INDEX_KIND_NAMES[slot]) index"))
        values = Base.setindex(values, idx.value, slot)
    end
    return FieldIndices(values...)
end

Base.length(indices::FieldIndices) = count(has_field_index, slots(indices))

function Base.getindex(indices::FieldIndices, i::Int)
    1 <= i <= length(indices) || throw(BoundsError(indices, i))
    n = 0
    for (slot, value) in enumerate(slots(indices))
        has_field_index(value) || continue
        n += 1
        n == i && return FieldIndex(IndexKind.T(slot - 1), value)
    end
    return throw(BoundsError(indices, i))
end
function Base.iterate(indices::FieldIndices, state::Int=1)
    state > length(indices) && return nothing
    return indices[state], state + 1
end
Base.eltype(::Type{FieldIndices}) = FieldIndex
Base.IteratorSize(::Type{FieldIndices}) = Base.HasLength()

Base.isequal(a::FieldIndices, b::FieldIndices) = slots(a) == slots(b)
Base.hash(indices::FieldIndices, h::UInt) = hash(slots(indices), h)
Base.isless(a::FieldIndices, b::FieldIndices) = slots(a) < slots(b)

################################
# Interface for SymbolicUtils
################################

TermInterface.head(::QField) = :call
SymbolicUtils.iscall(::QSym) = false
TermInterface.metadata(::QSym) = nothing

SymbolicUtils.symtype(x::T) where {T<:QField} = T

Base.isone(::QField) = false
Base.iszero(::QField) = false

#########################
# Field enum properties
#########################

name(ϕ::QSym) = ϕ.name

"""Regularization used for equal-time Keldysh contractions."""
@enumx Regularization::Int8 begin
    Plus = 1
    Zero = 0
    Minus = -1
end

subtraction(x::NTuple{2,Regularization.T}) = -(Int.(x)...)
function subtraction(x::Vector{Regularization.T})
    length(x) == 2 || throw(ArgumentError("regularization subtraction expects two values"))
    return subtraction(Tuple(x))
end

#########################
#       Position
#########################

"""Position of a Keldysh field."""
struct Position
    index::Int8
end

"""Create a bulk position with index `i`."""
function Bulk(i::Integer=1)
    i > 0 || throw(ArgumentError("Bulk index must be positive"))
    return Position(convert(Int8, i))
end

Base.isless(x::Position, y::Position) = x.index < y.index

index(p::Position) = p.index
Base.Int(p::Position) = index(p)
