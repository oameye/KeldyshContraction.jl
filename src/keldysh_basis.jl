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

# Role of a two-point Keldysh object when assembling its 2x2 matrix.
abstract type AbstractTwoPointRole end
struct PropagatorRole <: AbstractTwoPointRole end
struct SelfEnergyRole <: AbstractTwoPointRole end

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

@inline function self_energy_physical_component(
    basis::KeldyshBasis.T, row::KeldyshIndex.T, column::KeldyshIndex.T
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
    else
        if row === Two && column === One
            return PhysicalComponent.Zero
        elseif row === One && column === One
            return PhysicalComponent.Retarded
        elseif row === Two && column === Two
            return PhysicalComponent.Advanced
        elseif row === One && column === Two
            return PhysicalComponent.Keldysh
        end
        return error("unknown Larkin-Ovchinnikov self-energy component")
    end
end

@inline function self_energy_physical_component(
    target::FieldFamily, row::KeldyshIndex.T, column::KeldyshIndex.T
)::PhysicalComponent.T
    return self_energy_physical_component(keldysh_basis(target), row, column)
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
