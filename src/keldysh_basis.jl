############################################################
#  Keldysh Basis Enum & Physical Component Mapping
############################################################

# Concrete 2x2 Keldysh-space basis tag:
# - BosonRAK: bosonic (Classical, Quantum) symmetric RAK layout
# - MajoranaRAK: self-conjugate Majorana (One, Two) symmetric RAK layout
# - LarkinOvchinnikov: complex fermionic (One, Two) triangular layout [[R, K], [0, A]]
@enumx KeldyshBasis::UInt8 begin
    BosonRAK = 0
    MajoranaRAK = 1
    LarkinOvchinnikov = 2
end

# Role of a diagram expression (two-point roles subtype AbstractTwoPointRole <: AbstractDiagramRole).
abstract type AbstractDiagramRole end
abstract type AbstractTwoPointRole <: AbstractDiagramRole end
struct PropagatorRole <: AbstractTwoPointRole end
struct SelfEnergyRole <: AbstractTwoPointRole end
struct CorrelatorRole <: AbstractDiagramRole end
struct EffectiveActionRole <: AbstractDiagramRole end
struct VertexRole <: AbstractDiagramRole end
struct BetheSalpeterRole <: AbstractDiagramRole end

# Physical Keldysh component tag used for 2PI cutting and physical projection.
@enumx PhysicalComponent::UInt8 begin
    Zero = 0
    Retarded = 1
    Advanced = 2
    Keldysh = 3
end

# Normal vs anomalous pairing kind for two-point contractions and diagram export.
@enumx PairingKind::UInt8 begin
    Normal = 0
    Anomalous = 1
    AnomalousBar = 2
    NormalTranspose = 3
end

# Internal propagator tag used by R/A/K/spectral edges.
@enumx PropagatorType begin
    Keldysh
    Advanced
    Retarded
    Spectral
end

@inline keldysh_basis(::Type{Boson})::KeldyshBasis.T = KeldyshBasis.BosonRAK
@inline keldysh_basis(::Type{Fermion})::KeldyshBasis.T = KeldyshBasis.LarkinOvchinnikov
@inline keldysh_basis(::FieldFamily{Boson})::KeldyshBasis.T = KeldyshBasis.BosonRAK
@inline function keldysh_basis(f::FieldFamily{Fermion})::KeldyshBasis.T
    return is_self_conjugate(f) ? KeldyshBasis.MajoranaRAK : KeldyshBasis.LarkinOvchinnikov
end
@inline function keldysh_basis(f::FieldFamily{Mixed})::KeldyshBasis.T
    is_bosonic(f) && return KeldyshBasis.BosonRAK
    return is_self_conjugate(f) ? KeldyshBasis.MajoranaRAK : KeldyshBasis.LarkinOvchinnikov
end
@inline keldysh_basis(f::Field)::KeldyshBasis.T = keldysh_basis(field_family(f))

@inline function is_symmetric_rak(basis::KeldyshBasis.T)::Bool
    return basis !== KeldyshBasis.LarkinOvchinnikov
end

@inline function basis_indices(basis::KeldyshBasis.T)::Tuple{KeldyshIndex.T,KeldyshIndex.T}
    return basis === KeldyshBasis.BosonRAK ? (Classical, Quantum) : (One, Two)
end

@inline function pairing_kind(out::Field, in::Field)::PairingKind.T
    if is_self_conjugate(out) || (is_unbarred(out) && is_barred(in))
        return PairingKind.Normal
    elseif is_barred(out) && is_unbarred(in)
        return PairingKind.NormalTranspose
    elseif is_unbarred(out) && is_unbarred(in)
        return PairingKind.Anomalous
    else
        return PairingKind.AnomalousBar
    end
end

@inline function is_structural_zero(
    basis::KeldyshBasis.T, pairing::PairingKind.T, k1::KeldyshIndex.T, k2::KeldyshIndex.T
)::Bool
    if basis === KeldyshBasis.BosonRAK
        return k1 === Quantum && k2 === Quantum
    elseif basis === KeldyshBasis.MajoranaRAK
        return k1 === Two && k2 === Two
    elseif pairing === PairingKind.Normal
        return k1 === Two && k2 === One
    elseif pairing === PairingKind.NormalTranspose
        return k1 === One && k2 === Two
    elseif pairing === PairingKind.Anomalous
        return k1 === Two && k2 === Two
    else
        return k1 === One && k2 === One
    end
end

@inline function is_structural_zero(out::Field{S}, in::Field{S})::Bool where {S<:Statistics}
    return is_structural_zero(
        keldysh_basis(out), pairing_kind(out, in), keldysh_index(out), keldysh_index(in)
    )
end

@inline function keldysh_propagator_type(
    basis::KeldyshBasis.T, pairing::PairingKind.T, k1::KeldyshIndex.T, k2::KeldyshIndex.T
)::PropagatorType.T
    if basis === KeldyshBasis.BosonRAK
        if k1 === Classical
            return k2 === Classical ? PropagatorType.Keldysh : PropagatorType.Retarded
        elseif k2 === Classical
            return PropagatorType.Advanced
        end
        return throw(ArgumentError("the bosonic (Quantum, Quantum) propagator is zero"))
    elseif basis === KeldyshBasis.MajoranaRAK || pairing === PairingKind.Anomalous
        if k1 === One
            return k2 === One ? PropagatorType.Keldysh : PropagatorType.Retarded
        elseif k2 === One
            return PropagatorType.Advanced
        end
        return throw(ArgumentError("the symmetric (Two, Two) propagator is zero"))
    elseif pairing === PairingKind.Normal
        if k1 === One
            return k2 === One ? PropagatorType.Retarded : PropagatorType.Keldysh
        elseif k2 === Two
            return PropagatorType.Advanced
        end
        return throw(ArgumentError("the fermionic (Two, One) propagator is zero"))
    elseif pairing === PairingKind.NormalTranspose
        if k1 === Two
            return k2 === Two ? PropagatorType.Retarded : PropagatorType.Keldysh
        elseif k2 === One
            return PropagatorType.Advanced
        end
        return throw(ArgumentError("the normal-transpose (One, Two) propagator is zero"))
    else
        if k1 === Two
            return k2 === Two ? PropagatorType.Keldysh : PropagatorType.Retarded
        elseif k2 === Two
            return PropagatorType.Advanced
        end
        return throw(ArgumentError("the anomalous-bar (One, One) propagator is zero"))
    end
end

@inline function self_energy_physical_component(
    basis::KeldyshBasis.T,
    row::KeldyshIndex.T,
    column::KeldyshIndex.T,
    channel::Symbol=:normal,
)::PhysicalComponent.T
    if is_symmetric_rak(basis)
        c_idx, q_idx = basis_indices(basis)
        if row === c_idx && column === c_idx
            return PhysicalComponent.Zero
        elseif row === q_idx && column === c_idx
            return PhysicalComponent.Retarded
        elseif row === c_idx && column === q_idx
            return PhysicalComponent.Advanced
        elseif row === q_idx && column === q_idx
            return PhysicalComponent.Keldysh
        end
        return error("unknown symmetric RAK self-energy component")
    elseif channel === :normal
        if row === Two && column === One
            return PhysicalComponent.Zero
        elseif row === One && column === One
            return PhysicalComponent.Retarded
        elseif row === Two && column === Two
            return PhysicalComponent.Advanced
        elseif row === One && column === Two
            return PhysicalComponent.Keldysh
        end
    elseif channel === :normal_transpose
        if row === One && column === Two
            return PhysicalComponent.Zero
        elseif row === One && column === One
            return PhysicalComponent.Advanced
        elseif row === Two && column === Two
            return PhysicalComponent.Retarded
        elseif row === Two && column === One
            return PhysicalComponent.Keldysh
        end
    elseif channel === :anomalous
        if row === Two && column === Two
            return PhysicalComponent.Zero
        elseif row === One && column === Two
            return PhysicalComponent.Retarded
        elseif row === Two && column === One
            return PhysicalComponent.Advanced
        elseif row === One && column === One
            return PhysicalComponent.Keldysh
        end
    elseif channel === :anomalous_bar
        if row === One && column === One
            return PhysicalComponent.Zero
        elseif row === Two && column === One
            return PhysicalComponent.Retarded
        elseif row === One && column === Two
            return PhysicalComponent.Advanced
        elseif row === Two && column === Two
            return PhysicalComponent.Keldysh
        end
    else
        return throw(
            ArgumentError(
                "unknown 2PI self-energy channel :$channel; expected :normal, :normal_transpose, :anomalous, or :anomalous_bar",
            ),
        )
    end
    return error("unknown Larkin-Ovchinnikov self-energy component")
end

@inline function self_energy_physical_component(
    target::FieldFamily,
    row::KeldyshIndex.T,
    column::KeldyshIndex.T,
    channel::Symbol=:normal,
)::PhysicalComponent.T
    return self_energy_physical_component(keldysh_basis(target), row, column, channel)
end

@inline function self_energy_keldysh_indices(
    basis::KeldyshBasis.T, prop_type::PropagatorType.T
)::Tuple{KeldyshIndex.T,KeldyshIndex.T}
    if is_symmetric_rak(basis)
        c_idx, q_idx = basis_indices(basis)
        if prop_type === PropagatorType.Retarded
            return (q_idx, c_idx)
        elseif prop_type === PropagatorType.Advanced
            return (c_idx, q_idx)
        else
            return (q_idx, q_idx)
        end
    else
        if prop_type === PropagatorType.Retarded
            return (One, One)
        elseif prop_type === PropagatorType.Advanced
            return (Two, Two)
        else
            return (One, Two)
        end
    end
end

function twopi_external_propagator_types(component::PhysicalComponent.T)
    if component === PhysicalComponent.Retarded
        return PropagatorType.Retarded, PropagatorType.Keldysh, PropagatorType.Retarded
    elseif component === PhysicalComponent.Advanced
        return PropagatorType.Keldysh, PropagatorType.Advanced, PropagatorType.Advanced
    elseif component === PhysicalComponent.Keldysh
        return PropagatorType.Retarded, PropagatorType.Advanced, PropagatorType.Keldysh
    end
    return throw(
        ArgumentError("structural zero self-energy component has no physical external legs")
    )
end

"Compute the self-energy component from the external propagator types."
function self_energy_type(
    ::Type{<:Statistics}, out_t::PropagatorType.T, in_t::PropagatorType.T
)
    if out_t === PropagatorType.Keldysh && in_t === PropagatorType.Advanced
        return PropagatorType.Advanced
    elseif out_t === PropagatorType.Retarded && in_t === PropagatorType.Keldysh
        return PropagatorType.Retarded
    elseif out_t === PropagatorType.Retarded && in_t === PropagatorType.Advanced
        return PropagatorType.Keldysh
    end
    return error("external propagator combination for self-energy should be zero.")
end
function self_energy_type(::Type{S}, dict::AbstractDict) where {S<:Statistics}
    return self_energy_type(S, dict[:out], dict[:in])
end

function _external_propagator_types(edges)::Tuple{PropagatorType.T,PropagatorType.T}
    out_t = PropagatorType.Keldysh
    in_t = PropagatorType.Keldysh
    has_out = false
    has_in = false
    for edge in edges
        cat = position_category(edge)
        if cat === :out
            out_t = propagator_type(edge)
            has_out = true
        elseif cat === :in
            in_t = propagator_type(edge)
            has_in = true
        end
    end
    (has_out && has_in) || error("diagram is missing external :out or :in propagator")
    return out_t, in_t
end

function assemble_keldysh_matrix(
    basis::KeldyshBasis.T, ::PropagatorRole, K::T, R::T, A::T, Z::T
)::Matrix{T} where {T}
    result = Matrix{T}(undef, 2, 2)
    if is_symmetric_rak(basis)
        result[1, 1] = K
        result[1, 2] = R
        result[2, 1] = A
        result[2, 2] = Z
    else
        result[1, 1] = R
        result[1, 2] = K
        result[2, 1] = Z
        result[2, 2] = A
    end
    return result
end

function assemble_keldysh_matrix(
    basis::KeldyshBasis.T, ::SelfEnergyRole, K::T, R::T, A::T, Z::T
)::Matrix{T} where {T}
    result = Matrix{T}(undef, 2, 2)
    if is_symmetric_rak(basis)
        result[1, 1] = Z
        result[1, 2] = A
        result[2, 1] = R
        result[2, 2] = K
    else
        result[1, 1] = R
        result[1, 2] = K
        result[2, 1] = Z
        result[2, 2] = A
    end
    return result
end
