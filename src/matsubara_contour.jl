############################################################
# 3-Branch Schwinger-Keldysh-Matsubara Contour & Langreth
############################################################

"""
Three-branch Konstantinov-Perel / Schwinger-Keldysh-Matsubara contour branch tag.

Branches:
- `ContourBranch.Forward`: forward real-time branch ``\\mathcal{C}_+``
- `ContourBranch.Backward`: backward real-time branch ``\\mathcal{C}_-``
- `ContourBranch.Matsubara`: vertical imaginary-time branch ``\\mathcal{C}_M`` on ``[0, \\beta]``
"""
@enumx ContourBranch::UInt8 begin
    Forward = 0
    Backward = 1
    Matsubara = 2
end

_validate_block_shapes(r, a, l, g, m, rm, lm) = nothing

function _validate_block_shapes(
    r::AbstractMatrix,
    a::AbstractMatrix,
    l::AbstractMatrix,
    g::AbstractMatrix,
    m::AbstractMatrix,
    rm::AbstractMatrix,
    lm::AbstractMatrix,
)
    sr = size(r)
    if size(a) != sr || size(l) != sr || size(g) != sr
        throw(
            DimensionMismatch(
                "real-time components must have identical matrix sizes; got retarded=$sr, advanced=$(size(a)), lesser=$(size(l)), greater=$(size(g))",
            ),
        )
    end
    sm = size(m)
    expected_rm = (sr[1], sm[2])
    if size(rm) != expected_rm
        throw(
            DimensionMismatch(
                "right_mixing matrix size $(size(rm)) does not match expected size $expected_rm from retarded ($sr) and matsubara ($sm)",
            ),
        )
    end
    expected_lm = (sm[1], sr[2])
    if size(lm) != expected_lm
        throw(
            DimensionMismatch(
                "left_mixing matrix size $(size(lm)) does not match expected size $expected_lm from matsubara ($sm) and retarded ($sr)",
            ),
        )
    end
    return nothing
end

_default_right_mixing(retarded, matsubara) = zero(retarded)
_default_left_mixing(retarded, matsubara) = zero(retarded)

function _default_right_mixing(retarded::AbstractMatrix, matsubara::AbstractMatrix)
    out = similar(retarded, size(retarded, 1), size(matsubara, 2))
    fill!(out, zero(eltype(retarded)))
    return out
end

function _default_left_mixing(retarded::AbstractMatrix, matsubara::AbstractMatrix)
    out = similar(retarded, size(matsubara, 1), size(retarded, 2))
    fill!(out, zero(eltype(retarded)))
    return out
end

function _default_right_mixing(retarded::AbstractArray, matsubara::AbstractArray)
    size(retarded) == size(matsubara) && return zero(retarded)
    return throw(
        ArgumentError(
            "cannot infer default right_mixing shape when retarded ($(size(retarded))) and matsubara ($(size(matsubara))) have different sizes; pass right_mixing explicitly",
        ),
    )
end

function _default_left_mixing(retarded::AbstractArray, matsubara::AbstractArray)
    size(retarded) == size(matsubara) && return zero(retarded)
    return throw(
        ArgumentError(
            "cannot infer default left_mixing shape when retarded ($(size(retarded))) and matsubara ($(size(matsubara))) have different sizes; pass left_mixing explicitly",
        ),
    )
end

"""
$(DocStringExtensions.TYPEDEF)

Two-point contour function on the three-branch Schwinger-Keldysh-Matsubara
(Konstantinov-Perel) contour ``\\mathcal{C} = \\mathcal{C}_+ \\cup \\mathcal{C}_- \\cup \\mathcal{C}_M``.

Stores the retarded (`R`), advanced (`A`), lesser (`<`), greater (`>`), Matsubara (`M`),
right-mixing (`⌉`, real time to imaginary time), and left-mixing (`⌈`, imaginary time to
real time) components with a single concrete element type `T` and field statistics `S`.

Following Stefanucci and van Leeuwen, the Matsubara component uses the convention
``A^M(\\tau, \\tau') = -i A(t_0 - i\\tau, t_0 - i\\tau')`` (purely real for a free
equilibrium mode), so that ``C^M = A^M \\star_M B^M`` has unit prefactor while the
initial-correlation mixing term in ``C^<`` and ``C^>`` carries the explicit factor ``-i``.

The symmetric Keldysh component is obtained via [`component`](@ref) (`component(block, :keldysh)`) as
``A^K = A^> + A^<``.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct MatsubaraKeldyshBlock{S<:Statistics,T}
    "Retarded component ``A^R(t, t')``."
    retarded::T
    "Advanced component ``A^A(t, t')``."
    advanced::T
    "Lesser component ``A^<(t, t')``."
    lesser::T
    "Greater component ``A^>(t, t')``."
    greater::T
    "Matsubara imaginary-time component ``A^M(\\tau, \\tau')``."
    matsubara::T
    "Right-mixing component ``A^\\rceil(t, \\tau)``."
    right_mixing::T
    "Left-mixing component ``A^\\lceil(\\tau, t)``."
    left_mixing::T

    function MatsubaraKeldyshBlock{S,T}(
        retarded, advanced, lesser, greater, matsubara, right_mixing, left_mixing
    ) where {S<:Statistics,T}
        r = convert(T, retarded)
        a = convert(T, advanced)
        l = convert(T, lesser)
        g = convert(T, greater)
        m = convert(T, matsubara)
        rm = convert(T, right_mixing)
        lm = convert(T, left_mixing)
        _validate_block_shapes(r, a, l, g, m, rm, lm)
        return new{S,T}(r, a, l, g, m, rm, lm)
    end
end

function _promote_block_components(r, a, l, g, m, rm, lm)
    T = promote_type(
        typeof(r), typeof(a), typeof(l), typeof(g), typeof(m), typeof(rm), typeof(lm)
    )
    return (
        convert(T, r),
        convert(T, a),
        convert(T, l),
        convert(T, g),
        convert(T, m),
        convert(T, rm),
        convert(T, lm),
    )
end

function MatsubaraKeldyshBlock{S}(
    retarded, advanced, lesser, greater, matsubara, right_mixing, left_mixing
) where {S<:Statistics}
    r, a, l, g, m, rm, lm = _promote_block_components(
        retarded, advanced, lesser, greater, matsubara, right_mixing, left_mixing
    )
    return MatsubaraKeldyshBlock{S,typeof(r)}(r, a, l, g, m, rm, lm)
end

function MatsubaraKeldyshBlock(
    ::Type{S};
    retarded,
    advanced,
    lesser,
    greater=lesser + retarded - advanced,
    matsubara=zero(retarded),
    right_mixing=_default_right_mixing(retarded, matsubara),
    left_mixing=_default_left_mixing(retarded, matsubara),
) where {S<:Statistics}
    return MatsubaraKeldyshBlock{S}(
        retarded, advanced, lesser, greater, matsubara, right_mixing, left_mixing
    )
end

Base.eltype(::Type{MatsubaraKeldyshBlock{S,T}}) where {S<:Statistics,T} = T

function Base.zero(A::MatsubaraKeldyshBlock{S,T}) where {S<:Statistics,T}
    return MatsubaraKeldyshBlock{S,T}(
        zero(A.retarded),
        zero(A.advanced),
        zero(A.lesser),
        zero(A.greater),
        zero(A.matsubara),
        zero(A.right_mixing),
        zero(A.left_mixing),
    )
end

function Base.zero(::Type{MatsubaraKeldyshBlock{S,T}}) where {S<:Statistics,T}
    z = zero(T)
    return MatsubaraKeldyshBlock{S,T}(z, z, z, z, z, z, z)
end

function Base.iszero(A::MatsubaraKeldyshBlock)
    return iszero(A.retarded) &&
           iszero(A.advanced) &&
           iszero(A.lesser) &&
           iszero(A.greater) &&
           iszero(A.matsubara) &&
           iszero(A.right_mixing) &&
           iszero(A.left_mixing)
end

function Base.convert(
    ::Type{MatsubaraKeldyshBlock{S,T}}, A::MatsubaraKeldyshBlock{S,T}
) where {S<:Statistics,T}
    return A
end

function Base.convert(
    ::Type{MatsubaraKeldyshBlock{S,T}}, A::MatsubaraKeldyshBlock{S}
) where {S<:Statistics,T}
    return MatsubaraKeldyshBlock{S,T}(
        convert(T, A.retarded),
        convert(T, A.advanced),
        convert(T, A.lesser),
        convert(T, A.greater),
        convert(T, A.matsubara),
        convert(T, A.right_mixing),
        convert(T, A.left_mixing),
    )
end

statistics(::MatsubaraKeldyshBlock{S}) where {S<:Statistics} = S

retarded_component(A::MatsubaraKeldyshBlock) = A.retarded
advanced_component(A::MatsubaraKeldyshBlock) = A.advanced
keldysh_component(A::MatsubaraKeldyshBlock) = A.greater + A.lesser

"""
    lesser_component(A::MatsubaraKeldyshBlock)

Return the lesser real-time component ``A^<`` of a three-branch contour block.
"""
lesser_component(A::MatsubaraKeldyshBlock) = A.lesser

"""
    greater_component(A::MatsubaraKeldyshBlock)

Return the greater real-time component ``A^>`` of a three-branch contour block.
"""
greater_component(A::MatsubaraKeldyshBlock) = A.greater

"""
    matsubara_component(A::MatsubaraKeldyshBlock)

Return the vertical imaginary-time Matsubara component ``A^M`` of a three-branch contour
block.
"""
matsubara_component(A::MatsubaraKeldyshBlock) = A.matsubara

"""
    right_mixing_component(A::MatsubaraKeldyshBlock)

Return the right-mixing component ``A^\\rceil(t, \\tau)`` connecting the real-time branches
to the vertical Matsubara branch.
"""
right_mixing_component(A::MatsubaraKeldyshBlock) = A.right_mixing

"""
    left_mixing_component(A::MatsubaraKeldyshBlock)

Return the left-mixing component ``A^\\lceil(\\tau, t)`` connecting the vertical Matsubara
branch to the real-time branches.
"""
left_mixing_component(A::MatsubaraKeldyshBlock) = A.left_mixing

"""
    branch_component(block::MatsubaraKeldyshBlock, b1::ContourBranch.T, b2::ContourBranch.T)

Return the contour component of `block` for branch pair `(b1, b2)` on the three-branch
Konstantinov-Perel contour in the Stefanucci and van Leeuwen convention:
- `(Forward, Forward)` -> time-ordered component ``A^{++} = A^< + A^R``
- `(Backward, Backward)` -> anti-time-ordered component ``A^{--} = A^< - A^A``
- `(Forward, Backward)` -> lesser component ``A^<``
- `(Backward, Forward)` -> greater component ``A^>``
- `(Forward, Matsubara)` and `(Backward, Matsubara)` -> right-mixing component ``A^\\rceil``
- `(Matsubara, Forward)` and `(Matsubara, Backward)` -> left-mixing component ``A^\\lceil``
- `(Matsubara, Matsubara)` -> Matsubara component ``A^M``

Also accessible via indexing `block[b1, b2]`.
"""
function branch_component(
    block::MatsubaraKeldyshBlock, b1::ContourBranch.T, b2::ContourBranch.T
)
    if b1 === ContourBranch.Forward
        if b2 === ContourBranch.Forward
            return block.lesser + block.retarded
        elseif b2 === ContourBranch.Backward
            return block.lesser
        else
            return block.right_mixing
        end
    elseif b1 === ContourBranch.Backward
        if b2 === ContourBranch.Forward
            return block.greater
        elseif b2 === ContourBranch.Backward
            return block.lesser - block.advanced
        else
            return block.right_mixing
        end
    else
        if b2 === ContourBranch.Matsubara
            return block.matsubara
        else
            return block.left_mixing
        end
    end
end

function Base.getindex(
    block::MatsubaraKeldyshBlock, b1::ContourBranch.T, b2::ContourBranch.T
)
    return branch_component(block, b1, b2)
end

function matrix(block::MatsubaraKeldyshBlock{S}) where {S<:Statistics}
    K = keldysh_component(block)
    R = block.retarded
    A = block.advanced
    Z = zero(R)
    M = promote_type(typeof(K), typeof(R), typeof(A), typeof(Z))
    return assemble_keldysh_matrix(
        keldysh_basis(S),
        PropagatorRole(),
        convert(M, K),
        convert(M, R),
        convert(M, A),
        convert(M, Z),
    )
end

"""
    keldysh_matrix(block::MatsubaraKeldyshBlock{S})

Return the statistics-specific 2x2 real-time Keldysh matrix of `block`:
- `Boson` (symmetric RAK rotation): `[[A^K, A^R], [A^A, 0]]`
- `Fermion` (Larkin-Ovchinnikov rotation): `[[A^R, A^K], [0, A^A]]`
"""
keldysh_matrix(block::MatsubaraKeldyshBlock) = matrix(block)

function Base.isequal(
    A::MatsubaraKeldyshBlock{S}, B::MatsubaraKeldyshBlock{S}
) where {S<:Statistics}
    return isequal(A.retarded, B.retarded) &&
           isequal(A.advanced, B.advanced) &&
           isequal(A.lesser, B.lesser) &&
           isequal(A.greater, B.greater) &&
           isequal(A.matsubara, B.matsubara) &&
           isequal(A.right_mixing, B.right_mixing) &&
           isequal(A.left_mixing, B.left_mixing)
end

function Base.:(==)(
    A::MatsubaraKeldyshBlock{S}, B::MatsubaraKeldyshBlock{S}
) where {S<:Statistics}
    return A.retarded == B.retarded &&
           A.advanced == B.advanced &&
           A.lesser == B.lesser &&
           A.greater == B.greater &&
           A.matsubara == B.matsubara &&
           A.right_mixing == B.right_mixing &&
           A.left_mixing == B.left_mixing
end

function Base.hash(A::MatsubaraKeldyshBlock{S}, h::UInt) where {S<:Statistics}
    return hash(
        (
            S,
            A.retarded,
            A.advanced,
            A.lesser,
            A.greater,
            A.matsubara,
            A.right_mixing,
            A.left_mixing,
        ),
        h,
    )
end

function Base.isapprox(
    A::MatsubaraKeldyshBlock{S}, B::MatsubaraKeldyshBlock{S}; kwargs...
) where {S<:Statistics}
    return isapprox(A.retarded, B.retarded; kwargs...) &&
           isapprox(A.advanced, B.advanced; kwargs...) &&
           isapprox(A.lesser, B.lesser; kwargs...) &&
           isapprox(A.greater, B.greater; kwargs...) &&
           isapprox(A.matsubara, B.matsubara; kwargs...) &&
           isapprox(A.right_mixing, B.right_mixing; kwargs...) &&
           isapprox(A.left_mixing, B.left_mixing; kwargs...)
end

function Base.:+(
    A::MatsubaraKeldyshBlock{S}, B::MatsubaraKeldyshBlock{S}
) where {S<:Statistics}
    return MatsubaraKeldyshBlock{S}(
        A.retarded + B.retarded,
        A.advanced + B.advanced,
        A.lesser + B.lesser,
        A.greater + B.greater,
        A.matsubara + B.matsubara,
        A.right_mixing + B.right_mixing,
        A.left_mixing + B.left_mixing,
    )
end

function Base.:-(
    A::MatsubaraKeldyshBlock{S}, B::MatsubaraKeldyshBlock{S}
) where {S<:Statistics}
    return MatsubaraKeldyshBlock{S}(
        A.retarded - B.retarded,
        A.advanced - B.advanced,
        A.lesser - B.lesser,
        A.greater - B.greater,
        A.matsubara - B.matsubara,
        A.right_mixing - B.right_mixing,
        A.left_mixing - B.left_mixing,
    )
end

function Base.:-(A::MatsubaraKeldyshBlock{S}) where {S<:Statistics}
    return MatsubaraKeldyshBlock{S}(
        -A.retarded,
        -A.advanced,
        -A.lesser,
        -A.greater,
        -A.matsubara,
        -A.right_mixing,
        -A.left_mixing,
    )
end

function Base.:*(c::Number, A::MatsubaraKeldyshBlock{S}) where {S<:Statistics}
    return MatsubaraKeldyshBlock{S}(
        c * A.retarded,
        c * A.advanced,
        c * A.lesser,
        c * A.greater,
        c * A.matsubara,
        c * A.right_mixing,
        c * A.left_mixing,
    )
end
Base.:*(A::MatsubaraKeldyshBlock, c::Number) = c * A

function Base.show(io::IO, A::MatsubaraKeldyshBlock{S,T}) where {S<:Statistics,T}
    write(io, "MatsubaraKeldyshBlock{", string(nameof(S)), ",", string(T), "}")
    if A.retarded isa AbstractMatrix
        write(
            io,
            "(nt=",
            string(size(A.retarded, 1)),
            ", nτ=",
            string(size(A.matsubara, 1)),
            ")",
        )
    else
        write(io, "(R=", string(A.retarded), ", M=", string(A.matsubara), ")")
    end
    return nothing
end

"""
    asymptotic_keldysh_block(A::MatsubaraKeldyshBlock)

Return a copy of `A` in the ``t_0 \\to -\\infty`` limit where initial correlations on the
vertical Matsubara leg decouple (`right_mixing = 0`, `left_mixing = 0`).

In this limit [`langreth_product`](@ref) reduces identically to the standard two-branch
Schwinger-Keldysh Langreth rules.
"""
function asymptotic_keldysh_block(A::MatsubaraKeldyshBlock{S,T}) where {S<:Statistics,T}
    return MatsubaraKeldyshBlock{S,T}(
        A.retarded,
        A.advanced,
        A.lesser,
        A.greater,
        A.matsubara,
        zero(A.right_mixing),
        zero(A.left_mixing),
    )
end

"""
    langreth_product(A::ContourBlock, B::ContourBlock;
                     real_mul=*, matsubara_mul=*, mixing_prefactor=-im)

Compute the exact generalized Langreth product ``C = A \\circ B`` on the real-time
[`KeldyshContour`](@ref) or three-branch [`KonstantinovPerelContour`](@ref):
```math
\\begin{aligned}
C^R &= A^R \\cdot B^R, \\\\
C^A &= A^A \\cdot B^A, \\\\
C^M &= A^M \\star_M B^M, \\\\
C^\\rceil &= A^R \\cdot B^\\rceil + A^\\rceil \\star_M B^M, \\\\
C^\\lceil &= A^M \\star_M B^\\lceil + A^\\lceil \\cdot B^A, \\\\
C^< &= A^R \\cdot B^< + A^< \\cdot B^A + (-i)\\, A^\\rceil \\star_M B^\\lceil, \\\\
C^> &= A^R \\cdot B^> + A^> \\cdot B^A + (-i)\\, A^\\rceil \\star_M B^\\lceil.
\\end{aligned}
```
Here `real_mul` implements real-time multiplication or convolution (`⋅`), `matsubara_mul`
implements imaginary-time convolution (`⋆_M`) under the Stefanucci and van Leeuwen
normalization ``A^M(\\tau, \\tau') = -i A(t_0 - i\\tau, t_0 - i\\tau')``, and
`mixing_prefactor` (default `-im`) supplies the contour factor ``-i`` from
``dz = -i\\,d\\tau`` on the vertical track.

Works for symbolic expressions (`SymbolicUtils`), scalars, and numerical matrices.
"""
function langreth_product(
    A::MatsubaraKeldyshBlock{S},
    B::MatsubaraKeldyshBlock{S};
    real_mul::F1=*,
    matsubara_mul::F2=*,
    mixing_prefactor=-im,
) where {S<:Statistics,F1,F2}
    c_r = real_mul(A.retarded, B.retarded)
    c_a = real_mul(A.advanced, B.advanced)
    c_m = matsubara_mul(A.matsubara, B.matsubara)
    c_rm = real_mul(A.retarded, B.right_mixing) + matsubara_mul(A.right_mixing, B.matsubara)
    c_lm = matsubara_mul(A.matsubara, B.left_mixing) + real_mul(A.left_mixing, B.advanced)
    mix = mixing_prefactor * matsubara_mul(A.right_mixing, B.left_mixing)
    c_l = real_mul(A.retarded, B.lesser) + real_mul(A.lesser, B.advanced) + mix
    c_g = real_mul(A.retarded, B.greater) + real_mul(A.greater, B.advanced) + mix
    return MatsubaraKeldyshBlock{S}(c_r, c_a, c_l, c_g, c_m, c_rm, c_lm)
end

"""
    langreth_convolution(A::ContourBlock, B::ContourBlock;
                         dt=1, dtau=nothing, mixing_prefactor=-im)

Evaluate the generalized Langreth contour convolution on discretized real-time (step `dt`)
and imaginary-time (step `dtau`) grids using matrix/scalar multiplication. On a
[`KonstantinovPerelContour`](@ref), `dtau` defaults automatically to `β / nτ`.
"""
function langreth_convolution(
    A::MatsubaraKeldyshBlock{S},
    B::MatsubaraKeldyshBlock{S};
    dt=1,
    dtau=1,
    mixing_prefactor=-im,
) where {S<:Statistics}
    real_mul = (x, y) -> dt * (x * y)
    matsubara_mul = (x, y) -> dtau * (x * y)
    return langreth_product(
        A,
        B;
        real_mul=real_mul,
        matsubara_mul=matsubara_mul,
        mixing_prefactor=mixing_prefactor,
    )
end

"""
    kms_statistics_sign(::Type{Boson}) -> 1
    kms_statistics_sign(::Type{Fermion}) -> -1
    kms_statistics_sign(family::FieldFamily) -> Int

Return the Kubo-Martin-Schwinger (KMS) periodicity sign ``\\xi = +1`` for bosons and
``\\xi = -1`` for fermions, including individual field families inside `Mixed` theories.
"""
kms_statistics_sign(::Type{Boson}) = 1
kms_statistics_sign(::Type{Fermion}) = -1
kms_statistics_sign(stats::FieldStatistics.T) = stats === FieldStatistics.Bosonic ? 1 : -1
kms_statistics_sign(family::FieldFamily) = kms_statistics_sign(field_statistics(family))

"""
    check_kms_boundary(::Type{S}, gm_tau, gm_tau_plus_beta; rtol=1e-9, atol=1e-12) -> Bool
    check_kms_boundary(family::FieldFamily, gm_tau, gm_tau_plus_beta; rtol=1e-9, atol=1e-12) -> Bool
    check_kms_boundary(::Type{S}; gm_tau, gm_tau_plus_beta,
                       g_rm_0=nothing, g_lesser_t0=nothing,
                       g_rm_beta=nothing, g_greater_t0=nothing,
                       g_lm_0=nothing, g_greater_t0_left=nothing,
                       g_lm_beta=nothing, g_lesser_t0_left=nothing,
                       rtol=1e-9, atol=1e-12) -> Bool
    check_kms_boundary(family::FieldFamily; ...) -> Bool

Verify Kubo-Martin-Schwinger (KMS) boundary conditions on the three-branch contour for
statistics `S` (`Boson` with ``\\xi = +1`` or `Fermion` with ``\\xi = -1``) or a physical
`FieldFamily` (including `FieldFamily{Mixed}`, whose per-family statistics determine
``\\xi``):

1. Matsubara periodicity: ``G^M(\\tau + \\beta) = \\xi\\, G^M(\\tau)``.
2. Right-mixing boundaries (when supplied): ``G^\\rceil(t, 0) = G^<(t, t_0)`` and
   ``G^\\rceil(t, \\beta) = \\xi\\, G^>(t, t_0)``.
3. Left-mixing boundaries (when supplied): ``G^\\lceil(0, t) = G^>(t_0, t)`` and
   ``G^\\lceil(\\beta, t) = \\xi\\, G^<(t_0, t)``.
"""
function check_kms_boundary(
    ::Type{S}, gm_tau, gm_tau_plus_beta; rtol::Real=1e-9, atol::Real=1e-12
)::Bool where {S<:Union{Boson,Fermion}}
    ξ = kms_statistics_sign(S)
    return isapprox(gm_tau_plus_beta, ξ * gm_tau; rtol=rtol, atol=atol)
end

function check_kms_boundary(
    family::FieldFamily, gm_tau, gm_tau_plus_beta; rtol::Real=1e-9, atol::Real=1e-12
)::Bool
    ξ = kms_statistics_sign(family)
    return isapprox(gm_tau_plus_beta, ξ * gm_tau; rtol=rtol, atol=atol)
end

function _kms_pair_ok(
    lhs, rhs, name_lhs::String, name_rhs::String, rtol::Real, atol::Real
)::Bool
    if (lhs === nothing) != (rhs === nothing)
        throw(ArgumentError("both $name_lhs and $name_rhs must be supplied together"))
    end
    lhs === nothing && return true
    return isapprox(lhs, rhs; rtol=rtol, atol=atol)
end

function _check_kms_boundary_with_sign(
    ξ::Int,
    gm_tau,
    gm_tau_plus_beta,
    g_rm_0,
    g_lesser_t0,
    g_rm_beta,
    g_greater_t0,
    g_lm_0,
    g_greater_t0_left,
    g_lm_beta,
    g_lesser_t0_left,
    rtol::Real,
    atol::Real,
)::Bool
    ok = isapprox(gm_tau_plus_beta, ξ * gm_tau; rtol=rtol, atol=atol)
    ok &= _kms_pair_ok(g_rm_0, g_lesser_t0, "g_rm_0", "g_lesser_t0", rtol, atol)
    ok &= _kms_pair_ok(
        g_rm_beta,
        g_greater_t0 === nothing ? nothing : ξ * g_greater_t0,
        "g_rm_beta",
        "g_greater_t0",
        rtol,
        atol,
    )
    ok &= _kms_pair_ok(g_lm_0, g_greater_t0_left, "g_lm_0", "g_greater_t0_left", rtol, atol)
    ok &= _kms_pair_ok(
        g_lm_beta,
        g_lesser_t0_left === nothing ? nothing : ξ * g_lesser_t0_left,
        "g_lm_beta",
        "g_lesser_t0_left",
        rtol,
        atol,
    )
    return ok
end

function check_kms_boundary(
    ::Type{S};
    gm_tau,
    gm_tau_plus_beta,
    g_rm_0=nothing,
    g_lesser_t0=nothing,
    g_rm_beta=nothing,
    g_greater_t0=nothing,
    g_lm_0=nothing,
    g_greater_t0_left=nothing,
    g_lm_beta=nothing,
    g_lesser_t0_left=nothing,
    rtol::Real=1e-9,
    atol::Real=1e-12,
)::Bool where {S<:Union{Boson,Fermion}}
    return _check_kms_boundary_with_sign(
        kms_statistics_sign(S),
        gm_tau,
        gm_tau_plus_beta,
        g_rm_0,
        g_lesser_t0,
        g_rm_beta,
        g_greater_t0,
        g_lm_0,
        g_greater_t0_left,
        g_lm_beta,
        g_lesser_t0_left,
        rtol,
        atol,
    )
end

function check_kms_boundary(
    family::FieldFamily;
    gm_tau,
    gm_tau_plus_beta,
    g_rm_0=nothing,
    g_lesser_t0=nothing,
    g_rm_beta=nothing,
    g_greater_t0=nothing,
    g_lm_0=nothing,
    g_greater_t0_left=nothing,
    g_lm_beta=nothing,
    g_lesser_t0_left=nothing,
    rtol::Real=1e-9,
    atol::Real=1e-12,
)::Bool
    return _check_kms_boundary_with_sign(
        kms_statistics_sign(family),
        gm_tau,
        gm_tau_plus_beta,
        g_rm_0,
        g_lesser_t0,
        g_rm_beta,
        g_greater_t0,
        g_lm_0,
        g_greater_t0_left,
        g_lm_beta,
        g_lesser_t0_left,
        rtol,
        atol,
    )
end
