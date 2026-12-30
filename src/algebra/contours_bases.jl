# Unified 4-byte `BranchId`, 6-method open `AbstractContour` protocol, exact invertible
# `AbstractContourBasis` with auto-derived `BasisNormalization`, and concrete `ContourMeta`.

#########################
#  BranchKind & BranchId
#########################

# Kind of contour branch tag carried by a 4-byte isbits BranchId.
@enumx BranchKind::UInt8 begin
    Unbranched = 0
    Contour = 1
    Rotated = 2
    Imaginary = 3
end

"""
    BranchId(kind::BranchKind.T, fold::Int16=Int16(1), slot::Int8=Int8(0))

Unified 4-byte `isbits` contour-branch identifier replacing legacy `KeldyshIndex`,
`FieldBranch`, and `ContourBranch` enums.

- `BranchKind.Unbranched`: microscopic operator before contour doubling (`fold=0, slot=0`)
- `BranchKind.Contour`: real-time fold `fold >= 1`, `slot = +1` (`Forward`) or `-1` (`Backward`)
- `BranchKind.Rotated`: rotated component on fold `fold >= 1`, `slot = 1` (`Quantum`/`One`)
  or `slot = 2` (`Classical`/`Two`)
- `BranchKind.Imaginary`: vertical Matsubara branch (`fold=0, slot=0`)
"""
struct BranchId
    kind::BranchKind.T
    fold::Int16
    slot::Int8
end

function BranchId(kind::BranchKind.T, fold::Integer, slot::Integer)
    return BranchId(kind, Int16(fold), Int8(slot))
end
function BranchId(b::BranchId; fold::Integer=Int(b.fold))
    if b.kind === BranchKind.Contour || b.kind === BranchKind.Rotated
        fold >= 1 ||
            throw(ArgumentError("real-time/rotated contour fold must be >= 1, got $fold"))
    else
        fold >= 0 || throw(ArgumentError("contour fold must be non-negative, got $fold"))
    end
    return BranchId(b.kind, Int16(fold), b.slot)
end

const UNBRANCHED_BRANCH = BranchId(BranchKind.Unbranched, Int16(0), Int8(0))
const Forward = BranchId(BranchKind.Contour, Int16(1), Int8(1))
const Backward = BranchId(BranchKind.Contour, Int16(1), Int8(-1))
const Matsubara = BranchId(BranchKind.Imaginary, Int16(0), Int8(0))
const ROTATED_FIRST = BranchId(BranchKind.Rotated, Int16(1), Int8(1))
const ROTATED_SECOND = BranchId(BranchKind.Rotated, Int16(1), Int8(2))

@inline is_unbranched(b::BranchId)::Bool = b.kind === BranchKind.Unbranched
@inline is_contour_branch(b::BranchId)::Bool = b.kind === BranchKind.Contour
@inline is_rotated_branch(b::BranchId)::Bool = b.kind === BranchKind.Rotated
@inline is_imaginary_branch(b::BranchId)::Bool = b.kind === BranchKind.Imaginary

@inline function branch_id(k::KeldyshIndex.T; fold::Integer=1)::BranchId
    fold >= 1 || throw(ArgumentError("rotated contour fold must be >= 1, got $fold"))
    return if k === KeldyshIndex.First
        BranchId(BranchKind.Rotated, Int16(fold), Int8(1))
    else
        BranchId(BranchKind.Rotated, Int16(fold), Int8(2))
    end
end
@inline function branch_id(k::BosonIndex.T; fold::Integer=1)::BranchId
    return branch_id(to_keldysh_index(k); fold=fold)
end
@inline branch_id(b::BranchId)::BranchId = b

function Base.isequal(a::BranchId, b::BranchId)::Bool
    return a.kind === b.kind && a.fold == b.fold && a.slot == b.slot
end
Base.:(==)(a::BranchId, b::BranchId) = isequal(a, b)
function Base.hash(b::BranchId, h::UInt)
    return hash(BranchId, hash(b.slot, hash(b.fold, hash(b.kind, h))))
end
function Base.isless(a::BranchId, b::BranchId)::Bool
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    a.fold == b.fold || return a.fold < b.fold
    return a.slot < b.slot
end

function Base.show(io::IO, b::BranchId)
    if b.kind === BranchKind.Unbranched
        write(io, "Unbranched")
    elseif b.kind === BranchKind.Imaginary
        write(io, "Matsubara")
    elseif b.kind === BranchKind.Contour
        s = b.slot > 0 ? "+" : "-"
        if b.fold == Int16(1)
            write(io, b.slot > 0 ? "Forward" : "Backward")
        else
            write(io, "Branch(", string(Int(b.fold)), s, ")")
        end
    else
        lbl = b.slot == Int8(1) ? "1/q" : "2/cl"
        if b.fold == Int16(1)
            write(io, "Rotated(", lbl, ")")
        else
            write(io, "Rotated(fold=", string(Int(b.fold)), ", ", lbl, ")")
        end
    end
    return nothing
end

#########################
#  Exact 2x2 Matrix over ExactNum
#########################

"""
    Mat2(a11, a12, a21, a22)
    Mat2(M::AbstractMatrix)

Concrete `isbits` 2x2 matrix over `Coeff` for exact contour basis rotations.
"""
struct Mat2{T}
    a11::T
    a12::T
    a21::T
    a22::T
end

function Mat2{T}(M::AbstractMatrix) where {T}
    size(M) == (2, 2) ||
        throw(DimensionMismatch("Mat2 requires a 2x2 matrix, got $(size(M))"))
    return Mat2{T}(
        convert(T, M[1, 1]), convert(T, M[1, 2]), convert(T, M[2, 1]), convert(T, M[2, 2])
    )
end

function Mat2(M::AbstractMatrix)
    size(M) == (2, 2) ||
        throw(DimensionMismatch("Mat2 requires a 2x2 matrix, got $(size(M))"))
    return Mat2{ExactNum}(
        exact_scalar(M[1, 1]),
        exact_scalar(M[1, 2]),
        exact_scalar(M[2, 1]),
        exact_scalar(M[2, 2]),
    )
end

Base.convert(::Type{Mat2{ExactNum}}, M::Mat2{ExactNum}) = M
function Base.convert(::Type{Mat2{ExactNum}}, M::Mat2)
    return Mat2{ExactNum}(
        exact_scalar(M.a11), exact_scalar(M.a12), exact_scalar(M.a21), exact_scalar(M.a22)
    )
end
Base.convert(::Type{Mat2{ExactNum}}, M::AbstractMatrix) = Mat2(M)

@inline _as_mat2(M::Mat2{ExactNum})::Mat2{ExactNum} = M
@inline _as_mat2(M::Mat2)::Mat2{ExactNum} = convert(Mat2{ExactNum}, M)
@inline _as_mat2(M::AbstractMatrix)::Mat2{ExactNum} = Mat2(M)

@inline Base.isequal(x::Mat2, y::Mat2)::Bool =
    isequal(x.a11, y.a11) &&
    isequal(x.a12, y.a12) &&
    isequal(x.a21, y.a21) &&
    isequal(x.a22, y.a22)
Base.:(==)(x::Mat2, y::Mat2) = isequal(x, y)

@noinline exact_mul(a::ExactNum, b::ExactNum)::ExactNum = a * b
@noinline exact_add(a::ExactNum, b::ExactNum)::ExactNum = a + b
@noinline exact_sub(a::ExactNum, b::ExactNum)::ExactNum = a - b

@noinline function Base.:*(x::Mat2{ExactNum}, y::Mat2{ExactNum})::Mat2{ExactNum}
    return Mat2{ExactNum}(
        exact_add(exact_mul(x.a11, y.a11), exact_mul(x.a12, y.a21)),
        exact_add(exact_mul(x.a11, y.a12), exact_mul(x.a12, y.a22)),
        exact_add(exact_mul(x.a21, y.a11), exact_mul(x.a22, y.a21)),
        exact_add(exact_mul(x.a21, y.a12), exact_mul(x.a22, y.a22)),
    )
end

@noinline function Base.:*(x::Mat2{T}, y::Mat2{T})::Mat2{T} where {T}
    return Mat2{T}(
        x.a11 * y.a11 + x.a12 * y.a21,
        x.a11 * y.a12 + x.a12 * y.a22,
        x.a21 * y.a11 + x.a22 * y.a21,
        x.a21 * y.a12 + x.a22 * y.a22,
    )
end

@inline function Base.transpose(x::Mat2{T})::Mat2{T} where {T}
    return Mat2{T}(x.a11, x.a21, x.a12, x.a22)
end

@noinline function Base.inv(x::Mat2{ExactNum})::Mat2{ExactNum}
    det = exact_sub(exact_mul(x.a11, x.a22), exact_mul(x.a12, x.a21))
    iszero(det) && throw(SingularException(2))
    idet = inv(det)
    return Mat2{ExactNum}(
        exact_mul(x.a22, idet),
        exact_mul(-x.a12, idet),
        exact_mul(-x.a21, idet),
        exact_mul(x.a11, idet),
    )
end

const IDENTITY_MAT2 = Mat2{ExactNum}(
    one(ExactNum), zero(ExactNum), zero(ExactNum), one(ExactNum)
)

#########################
#  AbstractContourBasis & Auto-Derived BasisNormalization
#########################

"""
    AbstractContourBasis

Open abstract supertype for exact invertible 2x2 contour field rotation bases mapping
contour `(+, -)` fields into rotated `(slot=1, slot=2)` slots.

Subtypes implement:
- `unbarred_rotation_matrix(contour, basis, is_fermion::Bool, is_real::Bool)`
- `barred_rotation_matrix(contour, basis, is_fermion::Bool, is_real::Bool)`

Row 1 is `+` (Forward) expressed in `(slot=1, slot=2)`; row 2 is `-` (Backward) expressed
in `(slot=1, slot=2)`: `[φ_+; φ_-] = U * [φ_1; φ_2]`.
"""
abstract type AbstractContourBasis end

const ContourBasisArg = Union{AbstractContourBasis,Type{<:AbstractContourBasis}}

@inline as_contour_basis(b::AbstractContourBasis) = b
@inline function as_contour_basis(::Type{B}) where {B<:AbstractContourBasis}
    hasmethod(B, Tuple{}) ||
        throw(ArgumentError("contour basis type $B requires constructor arguments"))
    return B()
end

"""
    DefaultBasis()

Standard per-field Keldysh rotation basis: [`SymmetricRAK`](@ref) for complex and real
bosons, [`LarkinOvchinnikov`](@ref) for complex fermions, and [`MajoranaRAK`](@ref) for
Majorana fermions.
"""
struct DefaultBasis <: AbstractContourBasis end

"""
    SymmetricRAK()

Symmetric bosonic Keldysh rotation:
`ϕ_± = (ϕ_c ± ϕ_q) / √2`, `ϕ̄_± = (ϕ̄_c ± ϕ̄_q) / √2`.
"""
struct SymmetricRAK <: AbstractContourBasis end

"""
    AsymmetricRAK()

Asymmetric bosonic Keldysh rotation (Mikheev et al. SM Eq. 9):
`ϕ_± = ϕ_c ± (1//2) ϕ_q`, `ϕ̄_± = ϕ̄_c ± (1//2) ϕ̄_q`.
"""
struct AsymmetricRAK <: AbstractContourBasis end

"""
    LarkinOvchinnikov()

Fermionic Larkin-Ovchinnikov rotation:
`ψ_± = (ψ_1 ± ψ_2) / √2`, `ψ̄_± = (ψ̄_2 ± ψ̄_1) / √2`.
"""
struct LarkinOvchinnikov <: AbstractContourBasis end

"""
    MajoranaRAK()

Symmetric rotation for self-conjugate Majorana fermions:
`η_± = (η_1 ± η_2) / √2`.
"""
struct MajoranaRAK <: AbstractContourBasis end

"""
    ContourPM()

Unrotated contour `(+, -)` basis (`U = I`).
"""
struct ContourPM <: AbstractContourBasis end

@enumx ContourKind::UInt8 begin
    Keldysh = 1
    KonstantinovPerel = 2
    OTOC = 3
    Custom = 4
end

@enumx BasisKind::UInt8 begin
    Default = 1
    SymmetricRAK = 2
    AsymmetricRAK = 3
    LarkinOvchinnikov = 4
    MajoranaRAK = 5
    ContourPM = 6
    Custom = 7
end

basis_kind(::DefaultBasis)::BasisKind.T = BasisKind.Default
basis_kind(::SymmetricRAK)::BasisKind.T = BasisKind.SymmetricRAK
basis_kind(::AsymmetricRAK)::BasisKind.T = BasisKind.AsymmetricRAK
basis_kind(::LarkinOvchinnikov)::BasisKind.T = BasisKind.LarkinOvchinnikov
basis_kind(::MajoranaRAK)::BasisKind.T = BasisKind.MajoranaRAK
basis_kind(::ContourPM)::BasisKind.T = BasisKind.ContourPM
basis_kind(::AbstractContourBasis)::BasisKind.T = BasisKind.Custom

basis_tag(::DefaultBasis)::Symbol = :DefaultBasis
basis_tag(::SymmetricRAK)::Symbol = :SymmetricRAK
basis_tag(::AsymmetricRAK)::Symbol = :AsymmetricRAK
basis_tag(::LarkinOvchinnikov)::Symbol = :LarkinOvchinnikov
basis_tag(::MajoranaRAK)::Symbol = :MajoranaRAK
basis_tag(::ContourPM)::Symbol = :ContourPM
basis_tag(b::AbstractContourBasis)::Symbol = nameof(typeof(b))

@inline _is_pm_basis(b::AbstractContourBasis)::Bool = basis_kind(b) === BasisKind.ContourPM
@inline _is_majorana_basis(b::AbstractContourBasis)::Bool =
    basis_kind(b) === BasisKind.MajoranaRAK

# Convention:
# Vector order for Rotated slots is ALWAYS [slot=1, slot=2]:
# - For Boson: slot=1 is Quantum (q), slot=2 is Classical (c)
# - For Fermion: slot=1 is One (1), slot=2 is Two (2)
# Matrix U satisfies: [φ_+; φ_-] = U * [φ_slot1; φ_slot2]

function unbarred_rotation_matrix(
    _contour, basis::AbstractContourBasis, is_fermion::Bool, is_real::Bool
)::Mat2{ExactNum}
    if basis isa ContourPM
        return IDENTITY_MAT2
    elseif !is_fermion
        if basis isa AsymmetricRAK
            # φ_+ = (1/2) φ_q + 1 φ_c,  φ_- = (-1/2) φ_q + 1 φ_c
            return Mat2{ExactNum}(
                exact_scalar(1 // 2), one(ExactNum), exact_scalar(-1 // 2), one(ExactNum)
            )
        else
            # SymmetricRAK / DefaultBasis: φ_± = (± φ_q + φ_c) / √2
            return Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, -INV_SQRT2, INV_SQRT2)
        end
    else
        # Fermion (Majorana or Larkin-Ovchinnikov): ψ_± = (ψ_1 ± ψ_2) / √2
        return Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, INV_SQRT2, -INV_SQRT2)
    end
end

function barred_rotation_matrix(
    _contour, basis::AbstractContourBasis, is_fermion::Bool, is_real::Bool
)::Mat2{ExactNum}
    if basis isa ContourPM
        return IDENTITY_MAT2
    elseif !is_fermion
        return unbarred_rotation_matrix(_contour, basis, false, is_real)
    else
        if is_real || basis isa MajoranaRAK
            # η_± = (η_1 ± η_2) / √2
            return Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, INV_SQRT2, -INV_SQRT2)
        else
            # Larkin-Ovchinnikov: ψ̄_+ = (ψ̄_1 + ψ̄_2)/√2, ψ̄_- = (-ψ̄_1 + ψ̄_2)/√2
            return Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, -INV_SQRT2, INV_SQRT2)
        end
    end
end

"""
    BasisNormalization

Exact auto-derived propagator and self-energy normalization factors computed directly from
`(U_B, Ū_B)` of an [`AbstractContourBasis`](@ref).

For `SymmetricRAK`, `LarkinOvchinnikov`, and `MajoranaRAK`: `gk_scale = gr_scale = ga_scale = sigmak_to_phys = 1`.
For `AsymmetricRAK`: `gr_scale = ga_scale = 1`, `gk_scale = 1//2`, `sigmak_to_phys = 2`,
permanently eliminating silent factor-of-2 errors in collision integrals!
"""
struct BasisNormalization
    gk_scale::ExactNum
    gr_scale::ExactNum
    ga_scale::ExactNum
    sigmak_to_phys::ExactNum
end

const UNIT_BASIS_NORMALIZATION = BasisNormalization(
    one(ExactNum), one(ExactNum), one(ExactNum), one(ExactNum)
)
const ASYMMETRIC_RAK_BOSON_NORMALIZATION = BasisNormalization(
    exact_scalar(1 // 2), one(ExactNum), one(ExactNum), exact_scalar(2)
)

@noinline function _basis_normalization_from_matrices(
    U::Mat2{ExactNum},
    Ubar::Mat2{ExactNum},
    is_fermion::Bool,
    is_real::Bool,
    is_majorana_basis::Bool,
)::BasisNormalization
    Uinv = inv(U)
    Ubar_inv_T = transpose(inv(Ubar))
    half = exact_scalar(1 // 2)
    mhalf = exact_scalar(-1 // 2)
    G_K_pm = Mat2{ExactNum}(half, half, half, half)
    G_R_pm = Mat2{ExactNum}(half, mhalf, half, mhalf)
    G_A_pm = Mat2{ExactNum}(half, half, mhalf, mhalf)

    rot_K = Uinv * G_K_pm * Ubar_inv_T
    rot_R = Uinv * G_R_pm * Ubar_inv_T
    rot_A = Uinv * G_A_pm * Ubar_inv_T

    if !is_fermion
        gk = rot_K.a22
        gr = rot_R.a21
        ga = rot_A.a12
    elseif is_real || is_majorana_basis
        gk = rot_K.a11
        gr = rot_R.a12
        ga = rot_A.a21
    else
        gr = rot_R.a11
        gk = rot_K.a12
        ga = rot_A.a22
    end
    if iszero(gk) || iszero(gr) || iszero(ga)
        throw(
            ArgumentError(
                "custom contour basis rotation matrices yield a vanishing RAK propagator projection (gk=$gk, gr=$gr, ga=$ga); ensure unbarred_rotation_matrix and barred_rotation_matrix form a valid non-degenerate RAK basis",
            ),
        )
    end
    sigmak_to_phys = (gr * ga) / gk
    return BasisNormalization(gk, gr, ga, sigmak_to_phys)
end

function basis_normalization(
    contour, basis::ContourBasisArg; is_fermion::Bool=false, is_real::Bool=false
)::BasisNormalization
    b = as_contour_basis(basis)
    c = contour isa Type && contour <: AbstractContour ? as_contour(contour) : contour
    kind = basis_kind(b)
    if kind === BasisKind.ContourPM ||
        kind === BasisKind.Default ||
        kind === BasisKind.SymmetricRAK ||
        kind === BasisKind.LarkinOvchinnikov ||
        kind === BasisKind.MajoranaRAK
        return UNIT_BASIS_NORMALIZATION
    elseif kind === BasisKind.AsymmetricRAK
        return is_fermion ? UNIT_BASIS_NORMALIZATION : ASYMMETRIC_RAK_BOSON_NORMALIZATION
    end
    U = _as_mat2(unbarred_rotation_matrix(c, b, is_fermion, is_real))
    Ubar = _as_mat2(barred_rotation_matrix(c, b, is_fermion, is_real))
    return _basis_normalization_from_matrices(
        U, Ubar, is_fermion, is_real, _is_majorana_basis(b)
    )
end

Base.isequal(a::BasisNormalization, b::BasisNormalization)::Bool =
    isequal(a.gk_scale, b.gk_scale) &&
    isequal(a.gr_scale, b.gr_scale) &&
    isequal(a.ga_scale, b.ga_scale) &&
    isequal(a.sigmak_to_phys, b.sigmak_to_phys)
Base.:(==)(a::BasisNormalization, b::BasisNormalization) = isequal(a, b)
function Base.hash(n::BasisNormalization, h::UInt)
    return hash(
        BasisNormalization,
        hash(n.sigmak_to_phys, hash(n.ga_scale, hash(n.gr_scale, hash(n.gk_scale, h)))),
    )
end

#########################
#  Open 6-Method AbstractContour Protocol
#########################

"""
    AbstractContour

Open abstract supertype for time-contour geometries in non-equilibrium Green's function
algebra.

External contours opt into the full CAS by implementing 5 methods:
1. `branches(c)::Tuple{Vararg{BranchId}}` (ordered along the contour)
2. `branch_sign(c, b::BranchId)` (`+1`, `-1`, `-im`, ...)
3. `is_imaginary(c, b::BranchId)::Bool`
4. `default_basis(c)::AbstractContourBasis`
5. `block_components(c)::Tuple{Vararg{Symbol}}`

Contours with an imaginary-time segment may also expose a `.β` field or property for
automatic `dtau = β / (nτ - 1)` inference.

Built-in contours: [`KeldyshContour`](@ref), [`KonstantinovPerelContour`](@ref), and
[`OTOCContour`](@ref).
"""
abstract type AbstractContour end

const ContourArg = Union{AbstractContour,Type{<:AbstractContour}}

@inline as_contour(c::AbstractContour) = c
@inline function as_contour(::Type{C}) where {C<:AbstractContour}
    hasmethod(C, Tuple{}) || throw(
        ArgumentError(
            "contour type $C requires constructor arguments (for example KonstantinovPerelContour(β))",
        ),
    )
    return C()
end

"""
    KeldyshContour()

Two-branch real-time Schwinger-Keldysh contour (`t_0 -> -∞`, no vertical Matsubara track).
"""
struct KeldyshContour <: AbstractContour end

"""
    KonstantinovPerelContour(β)

Three-branch Konstantinov-Perel (Schwinger-Keldysh-Matsubara) contour with vertical
imaginary-time track `[0, β]` at inverse temperature `β > 0`.
"""
struct KonstantinovPerelContour{T<:Real} <: AbstractContour
    β::T
    function KonstantinovPerelContour{T}(β::T) where {T<:Real}
        β > zero(T) ||
            throw(ArgumentError("inverse temperature β must be positive, got $β"))
        return new{T}(β)
    end
end
KonstantinovPerelContour(β::T) where {T<:Real} = KonstantinovPerelContour{T}(β)

Base.isequal(a::KonstantinovPerelContour, b::KonstantinovPerelContour) = isequal(a.β, b.β)
Base.:(==)(a::KonstantinovPerelContour, b::KonstantinovPerelContour) = isequal(a, b)
function Base.hash(c::KonstantinovPerelContour, h::UInt)
    return hash(KonstantinovPerelContour, hash(c.β, h))
end

"""
    OTOCContour(n_folds::Int=2)

Multi-fold out-of-time-order correlator (OTOC) real-time contour with `n_folds >= 1`
forward/backward time folds (`1+, 1-, 2+, 2-, …, k+, k-`).

Implements the full 6-method [`AbstractContour`](@ref) protocol (`branches`, `branch_sign`,
`contour_order`, `is_imaginary`, `default_basis`, `block_components`) and triggers exact
algebraic inter-fold RAK causal pruning (all inter-fold `q`-containing propagators vanish,
leaving purely classical-classical inter-fold Wightman functions `W_f1_f2`).
"""
struct OTOCContour <: AbstractContour
    n_folds::Int
    function OTOCContour(n_folds::Int=2)
        n_folds >= 1 ||
            throw(ArgumentError("OTOCContour requires n_folds >= 1, got $n_folds"))
        return new(n_folds)
    end
end

Base.isequal(a::OTOCContour, b::OTOCContour) = a.n_folds == b.n_folds
Base.:(==)(a::OTOCContour, b::OTOCContour) = a.n_folds == b.n_folds
Base.hash(c::OTOCContour, h::UInt) = hash(OTOCContour, hash(c.n_folds, h))
Base.show(io::IO, c::OTOCContour) = write(io, "OTOCContour(", string(c.n_folds), ")")

function branches(c::OTOCContour)::Vector{BranchId}
    out = Vector{BranchId}(undef, 2 * c.n_folds)
    for k in 1:(c.n_folds)
        out[2 * k - 1] = BranchId(BranchKind.Contour, Int16(k), Int8(1))
        out[2 * k] = BranchId(BranchKind.Contour, Int16(k), Int8(-1))
    end
    return out
end

default_basis(::OTOCContour) = DefaultBasis()

function block_components(c::OTOCContour)
    c.n_folds == 1 && return (:retarded, :advanced, :lesser, :greater)
    c.n_folds == 2 &&
        return (:retarded, :advanced, :lesser, :greater, :wightman_12, :wightman_21)
    syms = Symbol[:retarded, :advanced, :lesser, :greater]
    for i in 1:(c.n_folds), j in 1:(c.n_folds)
        i == j && continue
        push!(syms, Symbol(:wightman_, i, :_, j))
    end
    return Tuple(syms)
end

Base.show(io::IO, ::KeldyshContour) = write(io, "KeldyshContour()")
function Base.show(io::IO, c::KonstantinovPerelContour)
    return write(io, "KonstantinovPerelContour(β=", string(c.β), ")")
end

# 1. branches(c)
branches(::KeldyshContour) = (Forward, Backward)
branches(::KonstantinovPerelContour) = (Forward, Backward, Matsubara)

# 2. branch_sign(c, b)
function branch_sign(::AbstractContour, b::BranchId)::ExactNum
    if b.kind === BranchKind.Imaginary
        return exact_scalar(ComplexRationals(0, -1))
    elseif b.kind === BranchKind.Contour
        return b.slot > 0 ? one(ExactNum) : -one(ExactNum)
    end
    return one(ExactNum)
end

# 3. contour_order(c, b1, b2): -1 if b1 precedes b2, 0 if same branch, +1 if b1 follows b2
function contour_order(c::AbstractContour, b1::BranchId, b2::BranchId)::Int
    isequal(b1, b2) && return 0
    bs = branches(c)
    i1 = findfirst(b -> isequal(b, b1), bs)
    i2 = findfirst(b -> isequal(b, b2), bs)
    (i1 === nothing || i2 === nothing) && throw(
        ArgumentError("branch not found on contour $(c): $(i1 === nothing ? b1 : b2)")
    )
    return i1 < i2 ? -1 : 1
end

"""
    is_imaginary(c::AbstractContour, b::BranchId) -> Bool

Return `true` if contour branch `b` lies on the imaginary-time (Matsubara) segment of `c`.
"""
is_imaginary(::AbstractContour, b::BranchId)::Bool = is_imaginary_branch(b)

"""
    default_basis(c::AbstractContour) -> AbstractContourBasis

Return the default rotation basis associated with contour `c`.
"""
default_basis(::AbstractContour) = DefaultBasis()
default_basis(::KeldyshContour) = DefaultBasis()
default_basis(::KonstantinovPerelContour) = DefaultBasis()

"""
    block_components(c::AbstractContour) -> Tuple{Vararg{Symbol}}

Return the tuple of Keldysh/Matsubara component names stored in a [`ContourBlock`](@ref)
for contour `c`.
"""
block_components(::KeldyshContour) = (:retarded, :advanced, :lesser, :greater)
function block_components(::KonstantinovPerelContour)
    return (
        :retarded, :advanced, :lesser, :greater, :matsubara, :right_mixing, :left_mixing
    )
end

#########################
#  Concrete ContourMeta
#########################

"""
    StoredContour

Concrete zero-parameter [`AbstractContour`](@ref) storing branch metadata so Wick and
rotation kernels compile once regardless of concrete contour type (`KeldyshContour`,
`KonstantinovPerelContour{Float64}`, or user-defined contours).
"""
struct StoredContour <: AbstractContour
    kind::ContourKind.T
    tag::Symbol
    branch_ids::Vector{BranchId}
    branch_signs::Vector{ExactNum}
    has_imaginary::Bool
    β::Float64
end

contour_kind(::KeldyshContour)::ContourKind.T = ContourKind.Keldysh
contour_kind(::KonstantinovPerelContour)::ContourKind.T = ContourKind.KonstantinovPerel
contour_kind(::OTOCContour)::ContourKind.T = ContourKind.OTOC
contour_kind(::AbstractContour)::ContourKind.T = ContourKind.Custom
contour_kind(c::StoredContour)::ContourKind.T = c.kind

contour_tag(c::AbstractContour)::Symbol = nameof(typeof(c))
contour_tag(c::StoredContour)::Symbol = c.tag

contour_beta(c::AbstractContour)::Float64 =
    hasproperty(c, :β) ? float(getproperty(c, :β)) : 0.0
contour_beta(c::KonstantinovPerelContour)::Float64 = float(c.β)
contour_beta(c::StoredContour)::Float64 = c.β

branches(c::StoredContour)::Vector{BranchId} = c.branch_ids
function branch_sign(c::StoredContour, b::BranchId)::ExactNum
    @inbounds for i in eachindex(c.branch_ids)
        isequal(c.branch_ids[i], b) && return c.branch_signs[i]
    end
    if b.kind === BranchKind.Imaginary
        return exact_scalar(ComplexRationals(0, -1))
    elseif b.kind === BranchKind.Contour
        return b.slot > 0 ? one(ExactNum) : -one(ExactNum)
    end
    return one(ExactNum)
end
default_basis(::StoredContour) = DefaultBasis()

const STORED_KELDYSH_CONTOUR = StoredContour(
    ContourKind.Keldysh,
    :KeldyshContour,
    BranchId[Forward, Backward],
    ExactNum[one(ExactNum), -one(ExactNum)],
    false,
    0.0,
)

@inline as_stored_contour(c::StoredContour)::StoredContour = c
@inline as_stored_contour(::KeldyshContour)::StoredContour = STORED_KELDYSH_CONTOUR
@inline function as_stored_contour(c::KonstantinovPerelContour)::StoredContour
    return StoredContour(
        ContourKind.KonstantinovPerel,
        :KonstantinovPerelContour,
        BranchId[Forward, Backward, Matsubara],
        ExactNum[one(ExactNum), -one(ExactNum), exact_scalar(ComplexRationals(0, -1))],
        true,
        float(c.β),
    )
end
@noinline function as_stored_contour(c::AbstractContour)::StoredContour
    bs = branches(c)
    bids = BranchId[]
    bsigns = ExactNum[]
    has_im = false
    sizehint!(bids, length(bs))
    sizehint!(bsigns, length(bs))
    for b in bs
        is_imaginary(c, b) && (has_im = true)
        push!(bids, b)
        push!(bsigns, exact_scalar(branch_sign(c, b)))
    end
    return StoredContour(
        contour_kind(c), contour_tag(c), bids, bsigns, has_im, contour_beta(c)
    )
end

"""
    StoredContourBasis

Concrete [`AbstractContourBasis`](@ref) reconstructed from the exact 2x2 rotation matrices
stored inside a [`ContourMeta`](@ref).
"""
struct StoredContourBasis <: AbstractContourBasis
    kind::BasisKind.T
    tag::Symbol
    u_boson::Mat2{ExactNum}
    ubar_boson::Mat2{ExactNum}
    u_fermion::Mat2{ExactNum}
    ubar_fermion::Mat2{ExactNum}
    u_majorana::Mat2{ExactNum}
    ubar_majorana::Mat2{ExactNum}
end

basis_kind(b::StoredContourBasis)::BasisKind.T = b.kind
basis_tag(b::StoredContourBasis)::Symbol = b.tag

function unbarred_rotation_matrix(
    _contour, b::StoredContourBasis, is_fermion::Bool, is_real::Bool
)::Mat2{ExactNum}
    if !is_fermion
        return b.u_boson
    elseif is_real
        return b.u_majorana
    else
        return b.u_fermion
    end
end

function barred_rotation_matrix(
    _contour, b::StoredContourBasis, is_fermion::Bool, is_real::Bool
)::Mat2{ExactNum}
    if !is_fermion
        return b.ubar_boson
    elseif is_real
        return b.ubar_majorana
    else
        return b.ubar_fermion
    end
end

"""
    ContourMeta

Concrete, 0-parameter provenance tag carried by [`QExpr`](@ref) and `DiagramExpr`, recording
the contour geometry, active basis, fold count, Matsubara presence, extracted rotation
matrices, branch sequence, and auto-derived [`BasisNormalization`](@ref).
"""
struct ContourMeta
    contour_kind::ContourKind.T
    basis_kind::BasisKind.T
    contour_tag::Symbol
    basis_tag::Symbol
    n_folds::Int16
    has_imaginary::Bool
    norm::BasisNormalization
    contour_β::Float64
    u_boson::Mat2{ExactNum}
    ubar_boson::Mat2{ExactNum}
    u_fermion::Mat2{ExactNum}
    ubar_fermion::Mat2{ExactNum}
    u_majorana::Mat2{ExactNum}
    ubar_majorana::Mat2{ExactNum}
    branch_ids::Vector{BranchId}
    branch_signs::Vector{ExactNum}
end

const _DEFAULT_BOSON_U = Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, -INV_SQRT2, INV_SQRT2)
const _ASYM_BOSON_U = Mat2{ExactNum}(
    exact_scalar(1 // 2), one(ExactNum), exact_scalar(-1 // 2), one(ExactNum)
)
const _DEFAULT_FERMION_U = Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, INV_SQRT2, -INV_SQRT2)
const _DEFAULT_FERMION_UBAR = Mat2{ExactNum}(INV_SQRT2, INV_SQRT2, -INV_SQRT2, INV_SQRT2)
const _DEFAULT_BRANCH_IDS = BranchId[Forward, Backward]
const _DEFAULT_BRANCH_SIGNS = ExactNum[one(ExactNum), -one(ExactNum)]

const STORED_DEFAULT_BASIS = StoredContourBasis(
    BasisKind.Default,
    :DefaultBasis,
    _DEFAULT_BOSON_U,
    _DEFAULT_BOSON_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_UBAR,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
)
const STORED_SYMMETRIC_RAK = StoredContourBasis(
    BasisKind.SymmetricRAK,
    :SymmetricRAK,
    _DEFAULT_BOSON_U,
    _DEFAULT_BOSON_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_UBAR,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
)
const STORED_ASYMMETRIC_RAK = StoredContourBasis(
    BasisKind.AsymmetricRAK,
    :AsymmetricRAK,
    _ASYM_BOSON_U,
    _ASYM_BOSON_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_UBAR,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
)
const STORED_LARKIN_OVCHINNIKOV = StoredContourBasis(
    BasisKind.LarkinOvchinnikov,
    :LarkinOvchinnikov,
    _DEFAULT_BOSON_U,
    _DEFAULT_BOSON_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_UBAR,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
)
const STORED_MAJORANA_RAK = StoredContourBasis(
    BasisKind.MajoranaRAK,
    :MajoranaRAK,
    _DEFAULT_BOSON_U,
    _DEFAULT_BOSON_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
    _DEFAULT_FERMION_U,
)
const STORED_CONTOUR_PM = StoredContourBasis(
    BasisKind.ContourPM,
    :ContourPM,
    IDENTITY_MAT2,
    IDENTITY_MAT2,
    IDENTITY_MAT2,
    IDENTITY_MAT2,
    IDENTITY_MAT2,
    IDENTITY_MAT2,
)

@inline _as_stored_basis(_contour, b::StoredContourBasis)::StoredContourBasis = b
@inline _as_stored_basis(_contour, ::DefaultBasis)::StoredContourBasis =
    STORED_DEFAULT_BASIS
@inline _as_stored_basis(_contour, ::SymmetricRAK)::StoredContourBasis =
    STORED_SYMMETRIC_RAK
@inline _as_stored_basis(_contour, ::AsymmetricRAK)::StoredContourBasis =
    STORED_ASYMMETRIC_RAK
@inline _as_stored_basis(_contour, ::LarkinOvchinnikov)::StoredContourBasis =
    STORED_LARKIN_OVCHINNIKOV
@inline _as_stored_basis(_contour, ::MajoranaRAK)::StoredContourBasis = STORED_MAJORANA_RAK
@inline _as_stored_basis(_contour, ::ContourPM)::StoredContourBasis = STORED_CONTOUR_PM
@noinline function _as_stored_basis(contour, b::AbstractContourBasis)::StoredContourBasis
    return StoredContourBasis(
        basis_kind(b),
        basis_tag(b),
        _as_mat2(unbarred_rotation_matrix(contour, b, false, false)),
        _as_mat2(barred_rotation_matrix(contour, b, false, false)),
        _as_mat2(unbarred_rotation_matrix(contour, b, true, false)),
        _as_mat2(barred_rotation_matrix(contour, b, true, false)),
        _as_mat2(unbarred_rotation_matrix(contour, b, true, true)),
        _as_mat2(barred_rotation_matrix(contour, b, true, true)),
    )
end

function ContourMeta(
    contour_kind::ContourKind.T,
    basis_kind::BasisKind.T,
    contour_tag::Symbol,
    basis_tag::Symbol,
    n_folds::Int16,
    has_imaginary::Bool,
    norm::BasisNormalization,
    contour_β::Float64=0.0,
)
    return ContourMeta(
        contour_kind,
        basis_kind,
        contour_tag,
        basis_tag,
        n_folds,
        has_imaginary,
        norm,
        contour_β,
        _DEFAULT_BOSON_U,
        _DEFAULT_BOSON_U,
        _DEFAULT_FERMION_U,
        _DEFAULT_FERMION_UBAR,
        _DEFAULT_FERMION_U,
        _DEFAULT_FERMION_U,
        _DEFAULT_BRANCH_IDS,
        _DEFAULT_BRANCH_SIGNS,
    )
end

const DEFAULT_CONTOUR_META = ContourMeta(
    ContourKind.Keldysh,
    BasisKind.Default,
    :KeldyshContour,
    :DefaultBasis,
    Int16(1),
    false,
    UNIT_BASIS_NORMALIZATION,
    0.0,
)

function stored_contour(cm::ContourMeta)::StoredContour
    cm.contour_kind === ContourKind.Keldysh &&
        !cm.has_imaginary &&
        length(cm.branch_ids) == 2 &&
        return STORED_KELDYSH_CONTOUR
    return StoredContour(
        cm.contour_kind,
        cm.contour_tag,
        cm.branch_ids,
        cm.branch_signs,
        cm.has_imaginary,
        cm.contour_β,
    )
end

function stored_basis(cm::ContourMeta)::StoredContourBasis
    return StoredContourBasis(
        cm.basis_kind,
        cm.basis_tag,
        cm.u_boson,
        cm.ubar_boson,
        cm.u_fermion,
        cm.ubar_fermion,
        cm.u_majorana,
        cm.ubar_majorana,
    )
end

function contour_meta(
    c::AbstractContour=KeldyshContour(),
    basis::AbstractContourBasis=default_basis(c);
    is_fermion::Bool=false,
    is_real::Bool=false,
)::ContourMeta
    bs = branches(c)
    max_fold = Int16(1)
    has_im = false
    bids = BranchId[]
    bsigns = ExactNum[]
    sizehint!(bids, length(bs))
    sizehint!(bsigns, length(bs))
    for b in bs
        b.fold > max_fold && (max_fold = b.fold)
        is_imaginary(c, b) && (has_im = true)
        push!(bids, b)
        push!(bsigns, exact_scalar(branch_sign(c, b)))
    end
    norm = basis_normalization(c, basis; is_fermion, is_real)
    β_val = contour_beta(c)
    u_b = _as_mat2(unbarred_rotation_matrix(c, basis, false, false))
    ub_b = _as_mat2(barred_rotation_matrix(c, basis, false, false))
    u_f = _as_mat2(unbarred_rotation_matrix(c, basis, true, false))
    ub_f = _as_mat2(barred_rotation_matrix(c, basis, true, false))
    u_m = _as_mat2(unbarred_rotation_matrix(c, basis, true, true))
    ub_m = _as_mat2(barred_rotation_matrix(c, basis, true, true))
    return ContourMeta(
        contour_kind(c),
        basis_kind(basis),
        contour_tag(c),
        basis_tag(basis),
        max_fold,
        has_im,
        norm,
        β_val,
        u_b,
        ub_b,
        u_f,
        ub_f,
        u_m,
        ub_m,
        bids,
        bsigns,
    )
end

Base.isequal(a::ContourMeta, b::ContourMeta)::Bool =
    a.contour_kind === b.contour_kind &&
    a.basis_kind === b.basis_kind &&
    a.contour_tag === b.contour_tag &&
    a.basis_tag === b.basis_tag &&
    a.n_folds == b.n_folds &&
    a.has_imaginary == b.has_imaginary &&
    isequal(a.norm, b.norm) &&
    isequal(a.contour_β, b.contour_β) &&
    isequal(a.u_boson, b.u_boson) &&
    isequal(a.ubar_boson, b.ubar_boson) &&
    isequal(a.u_fermion, b.u_fermion) &&
    isequal(a.ubar_fermion, b.ubar_fermion) &&
    isequal(a.u_majorana, b.u_majorana) &&
    isequal(a.ubar_majorana, b.ubar_majorana) &&
    isequal(a.branch_ids, b.branch_ids) &&
    isequal(a.branch_signs, b.branch_signs)
Base.:(==)(a::ContourMeta, b::ContourMeta) = isequal(a, b)
function Base.hash(m::ContourMeta, h::UInt)
    h = hash(ContourMeta, h)
    h = hash(m.contour_kind, h)
    h = hash(m.basis_kind, h)
    h = hash(m.contour_tag, h)
    h = hash(m.basis_tag, h)
    h = hash(m.n_folds, h)
    h = hash(m.has_imaginary, h)
    h = hash(m.norm, h)
    h = hash(m.contour_β, h)
    h = hash(m.u_boson, h)
    h = hash(m.ubar_boson, h)
    h = hash(m.u_fermion, h)
    h = hash(m.ubar_fermion, h)
    h = hash(m.u_majorana, h)
    h = hash(m.ubar_majorana, h)
    h = hash(m.branch_ids, h)
    return hash(m.branch_signs, h)
end

@inline function _merge_contour_meta(a::ContourMeta, b::ContourMeta)::ContourMeta
    isequal(a, b) && return a
    a === DEFAULT_CONTOUR_META && return b
    b === DEFAULT_CONTOUR_META && return a
    # Allow DefaultBasis to yield to a more specific basis on the same contour
    if a.contour_kind === b.contour_kind &&
        a.contour_tag === b.contour_tag &&
        a.n_folds == b.n_folds &&
        a.has_imaginary == b.has_imaginary
        a.basis_kind === BasisKind.Default && return b
        b.basis_kind === BasisKind.Default && return a
    end
    return throw(
        ArgumentError(
            "cannot combine expressions with incompatible contour/basis metadata: $(a.contour_tag)/$(a.basis_tag) vs $(b.contour_tag)/$(b.basis_tag); call `change_basis` first",
        ),
    )
end
