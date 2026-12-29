# Contour Core: Contour-Specific Concrete Storage (`KeldyshStorage`, `KPStorage`,
# `OTOCStorage`), `ContourBlock{C, S, Storage}`, `ContourGrid`, `thermal_propagator`,
# and Gregory `langreth_convolution_slice`.

#########################
#  Contour-Specific Concrete Storage (Zero Dummy Allocations)
#########################

"""Four-component concrete real-time storage for `KeldyshContour` (zero Matsubara fields)."""
struct KeldyshStorage{T}
    retarded::T
    advanced::T
    lesser::T
    greater::T
end

"""Seven-component concrete storage for three-branch `KonstantinovPerelContour`."""
struct KPStorage{T}
    retarded::T
    advanced::T
    lesser::T
    greater::T
    matsubara::T
    right_mixing::T
    left_mixing::T
end

"""`(2K x 2K)` concrete fold-block storage for `K`-fold OTOC contours."""
struct OTOCStorage{K,T}
    blocks::Matrix{T}
    function OTOCStorage{K,T}(blocks::Matrix{T}) where {K,T}
        size(blocks) == (2K, 2K) || throw(
            DimensionMismatch(
                "OTOCStorage{$K} requires a $(2K)x$(2K) block matrix, got $(size(blocks))",
            ),
        )
        return new{K,T}(blocks)
    end
end

function OTOCStorage(K::Int, blocks::AbstractMatrix{T}) where {T}
    return OTOCStorage{K,T}(Matrix{T}(blocks))
end

Base.eltype(::Type{KeldyshStorage{T}}) where {T} = T
Base.eltype(::Type{KPStorage{T}}) where {T} = T
Base.eltype(::Type{OTOCStorage{K,T}}) where {K,T} = T

function Base.isequal(a::KeldyshStorage, b::KeldyshStorage)::Bool
    return isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.lesser, b.lesser) &&
           isequal(a.greater, b.greater)
end
Base.:(==)(a::KeldyshStorage, b::KeldyshStorage) = isequal(a, b)
function Base.hash(s::KeldyshStorage, h::UInt)
    return hash(KeldyshStorage, hash((s.retarded, s.advanced, s.lesser, s.greater), h))
end
function Base.zero(s::KeldyshStorage{T}) where {T}
    return KeldyshStorage{T}(
        zero(s.retarded), zero(s.advanced), zero(s.lesser), zero(s.greater)
    )
end
function Base.iszero(s::KeldyshStorage)::Bool
    return iszero(s.retarded) && iszero(s.advanced) && iszero(s.lesser) && iszero(s.greater)
end
function Base.:-(s::KeldyshStorage{T}) where {T}
    return KeldyshStorage{T}(-s.retarded, -s.advanced, -s.lesser, -s.greater)
end
function Base.:+(a::KeldyshStorage, b::KeldyshStorage)
    r = a.retarded + b.retarded
    return KeldyshStorage{typeof(r)}(
        r, a.advanced + b.advanced, a.lesser + b.lesser, a.greater + b.greater
    )
end
function Base.:-(a::KeldyshStorage, b::KeldyshStorage)
    r = a.retarded - b.retarded
    return KeldyshStorage{typeof(r)}(
        r, a.advanced - b.advanced, a.lesser - b.lesser, a.greater - b.greater
    )
end
function Base.:*(c::Number, s::KeldyshStorage)
    r = c * s.retarded
    return KeldyshStorage{typeof(r)}(r, c * s.advanced, c * s.lesser, c * s.greater)
end
function Base.isapprox(a::KeldyshStorage, b::KeldyshStorage; kwargs...)::Bool
    return isapprox(a.retarded, b.retarded; kwargs...) &&
           isapprox(a.advanced, b.advanced; kwargs...) &&
           isapprox(a.lesser, b.lesser; kwargs...) &&
           isapprox(a.greater, b.greater; kwargs...)
end

function Base.isequal(a::KPStorage, b::KPStorage)::Bool
    return isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.lesser, b.lesser) &&
           isequal(a.greater, b.greater) &&
           isequal(a.matsubara, b.matsubara) &&
           isequal(a.right_mixing, b.right_mixing) &&
           isequal(a.left_mixing, b.left_mixing)
end
Base.:(==)(a::KPStorage, b::KPStorage) = isequal(a, b)
function Base.hash(s::KPStorage, h::UInt)
    return hash(
        KPStorage,
        hash(
            (
                s.retarded,
                s.advanced,
                s.lesser,
                s.greater,
                s.matsubara,
                s.right_mixing,
                s.left_mixing,
            ),
            h,
        ),
    )
end
function Base.zero(s::KPStorage{T}) where {T}
    return KPStorage{T}(
        zero(s.retarded),
        zero(s.advanced),
        zero(s.lesser),
        zero(s.greater),
        zero(s.matsubara),
        zero(s.right_mixing),
        zero(s.left_mixing),
    )
end
function Base.iszero(s::KPStorage)::Bool
    return iszero(s.retarded) &&
           iszero(s.advanced) &&
           iszero(s.lesser) &&
           iszero(s.greater) &&
           iszero(s.matsubara) &&
           iszero(s.right_mixing) &&
           iszero(s.left_mixing)
end
function Base.:-(s::KPStorage{T}) where {T}
    return KPStorage{T}(
        -s.retarded,
        -s.advanced,
        -s.lesser,
        -s.greater,
        -s.matsubara,
        -s.right_mixing,
        -s.left_mixing,
    )
end
function Base.:+(a::KPStorage, b::KPStorage)
    r = a.retarded + b.retarded
    return KPStorage{typeof(r)}(
        r,
        a.advanced + b.advanced,
        a.lesser + b.lesser,
        a.greater + b.greater,
        a.matsubara + b.matsubara,
        a.right_mixing + b.right_mixing,
        a.left_mixing + b.left_mixing,
    )
end
function Base.:-(a::KPStorage, b::KPStorage)
    r = a.retarded - b.retarded
    return KPStorage{typeof(r)}(
        r,
        a.advanced - b.advanced,
        a.lesser - b.lesser,
        a.greater - b.greater,
        a.matsubara - b.matsubara,
        a.right_mixing - b.right_mixing,
        a.left_mixing - b.left_mixing,
    )
end
function Base.:*(c::Number, s::KPStorage)
    r = c * s.retarded
    return KPStorage{typeof(r)}(
        r,
        c * s.advanced,
        c * s.lesser,
        c * s.greater,
        c * s.matsubara,
        c * s.right_mixing,
        c * s.left_mixing,
    )
end
function Base.isapprox(a::KPStorage, b::KPStorage; kwargs...)::Bool
    return isapprox(a.retarded, b.retarded; kwargs...) &&
           isapprox(a.advanced, b.advanced; kwargs...) &&
           isapprox(a.lesser, b.lesser; kwargs...) &&
           isapprox(a.greater, b.greater; kwargs...) &&
           isapprox(a.matsubara, b.matsubara; kwargs...) &&
           isapprox(a.right_mixing, b.right_mixing; kwargs...) &&
           isapprox(a.left_mixing, b.left_mixing; kwargs...)
end

function Base.isequal(a::OTOCStorage{K}, b::OTOCStorage{K})::Bool where {K}
    return isequal(a.blocks, b.blocks)
end
Base.:(==)(a::OTOCStorage, b::OTOCStorage) = isequal(a, b)
Base.hash(s::OTOCStorage{K}, h::UInt) where {K} = hash(OTOCStorage, hash((K, s.blocks), h))
Base.zero(s::OTOCStorage{K,T}) where {K,T} = OTOCStorage{K,T}(map(zero, s.blocks))
Base.iszero(s::OTOCStorage) = all(iszero, s.blocks)
Base.:-(s::OTOCStorage{K,T}) where {K,T} = OTOCStorage{K,T}(map(-, s.blocks))
function Base.:+(a::OTOCStorage{K}, b::OTOCStorage{K}) where {K}
    blks = map(+, a.blocks, b.blocks)
    return OTOCStorage{K,eltype(blks)}(blks)
end
function Base.:-(a::OTOCStorage{K}, b::OTOCStorage{K}) where {K}
    blks = map(-, a.blocks, b.blocks)
    return OTOCStorage{K,eltype(blks)}(blks)
end
function Base.:*(c::Number, s::OTOCStorage{K}) where {K}
    blks = map(x -> c * x, s.blocks)
    return OTOCStorage{K,eltype(blks)}(blks)
end
function Base.isapprox(a::OTOCStorage{K}, b::OTOCStorage{K}; kwargs...)::Bool where {K}
    return all(i -> isapprox(a.blocks[i], b.blocks[i]; kwargs...), eachindex(a.blocks))
end

#########################
#  ContourBlock{C, S, Storage}
#########################

"""
    ContourBlock(contour, S; retarded, advanced, lesser, greater[, matsubara, right_mixing, left_mixing])

Concrete contour-dispatched two-point function parameterized by an [`AbstractContour`](@ref)
`C`, statistics `S`, and contour-specific concrete `Storage` (`KeldyshStorage` with 4 blocks
and zero Matsubara allocation on `KeldyshContour`; `KPStorage` with 7 blocks on
`KonstantinovPerelContour`; `OTOCStorage` with `2K × 2K` blocks on `K`-fold contours).
"""
struct ContourBlock{C<:AbstractContour,S<:Statistics,Storage}
    contour::C
    storage::Storage
end

"""Return the [`AbstractContour`](@ref) carried by a [`ContourBlock`](@ref)."""
contour(G::ContourBlock) = G.contour
statistics(::ContourBlock{C,S}) where {C,S} = S
Base.eltype(::Type{ContourBlock{C,S,Storage}}) where {C,S,Storage} = eltype(Storage)

@inline _as_block_storage(x::Matrix) = x
@inline _as_block_storage(x::AbstractMatrix) = Matrix(x)
@inline _as_block_storage(x) = x

function _validate_keldysh_shapes(r, a, l, g)
    if r isa AbstractMatrix
        sr = size(r)
        if size(a) != sr || size(l) != sr || size(g) != sr
            throw(
                DimensionMismatch(
                    "real-time components must have identical matrix sizes; got retarded=$sr, advanced=$(size(a)), lesser=$(size(l)), greater=$(size(g))",
                ),
            )
        end
    end
    return nothing
end

function ContourBlock(
    c::KeldyshContour,
    ::Type{S};
    retarded,
    advanced,
    lesser,
    greater=lesser + (retarded - advanced),
) where {S<:Statistics}
    r0 = _as_block_storage(retarded)
    a0 = _as_block_storage(advanced)
    l0 = _as_block_storage(lesser)
    g0 = _as_block_storage(greater)
    T = promote_type(typeof(r0), typeof(a0), typeof(l0), typeof(g0))
    r, a, l, g = convert(T, r0), convert(T, a0), convert(T, l0), convert(T, g0)
    _validate_keldysh_shapes(r, a, l, g)
    return ContourBlock{KeldyshContour,S,KeldyshStorage{T}}(
        c, KeldyshStorage{T}(r, a, l, g)
    )
end

function ContourBlock(
    c::KonstantinovPerelContour{B},
    ::Type{S};
    retarded,
    advanced,
    lesser,
    greater=lesser + (retarded - advanced),
    matsubara,
    right_mixing=_default_right_mixing(retarded, matsubara),
    left_mixing=_default_left_mixing(retarded, matsubara),
) where {B<:Real,S<:Statistics}
    r0 = _as_block_storage(retarded)
    a0 = _as_block_storage(advanced)
    l0 = _as_block_storage(lesser)
    g0 = _as_block_storage(greater)
    m0 = _as_block_storage(matsubara)
    rm0 = _as_block_storage(right_mixing)
    lm0 = _as_block_storage(left_mixing)
    r, a, l, g, m, rm, lm = _promote_block_components(r0, a0, l0, g0, m0, rm0, lm0)
    _validate_block_shapes(r, a, l, g, m, rm, lm)
    T = typeof(r)
    return ContourBlock{KonstantinovPerelContour{B},S,KPStorage{T}}(
        c, KPStorage{T}(r, a, l, g, m, rm, lm)
    )
end

function Base.isequal(a::ContourBlock, b::ContourBlock)::Bool
    return statistics(a) === statistics(b) &&
           isequal(a.contour, b.contour) &&
           isequal(a.storage, b.storage)
end
function Base.:(==)(a::ContourBlock, b::ContourBlock)::Bool
    return statistics(a) === statistics(b) &&
           a.contour == b.contour &&
           a.storage == b.storage
end
function Base.hash(G::ContourBlock, h::UInt)
    return hash(ContourBlock, hash(G.storage, hash(G.contour, h)))
end

function Base.zero(G::ContourBlock{C,S,Storage}) where {C,S,Storage}
    return ContourBlock{C,S,Storage}(G.contour, zero(G.storage))
end
Base.iszero(G::ContourBlock) = iszero(G.storage)
function Base.:-(G::ContourBlock{C,S,Storage}) where {C,S,Storage}
    return ContourBlock{C,S,Storage}(G.contour, -G.storage)
end
function Base.:*(c::Number, G::ContourBlock{C,S}) where {C,S}
    st = c * G.storage
    return ContourBlock{C,S,typeof(st)}(G.contour, st)
end
Base.:*(G::ContourBlock, c::Number) = c * G

function _promote_same_contour(a::KeldyshContour, ::KeldyshContour)
    return a
end
function _promote_same_contour(
    a::KonstantinovPerelContour{B1}, b::KonstantinovPerelContour{B2}
) where {B1<:Real,B2<:Real}
    a.β == b.β || throw(
        ArgumentError(
            "KonstantinovPerelContour inverse temperatures do not match: $(a.β) != $(b.β)",
        ),
    )
    B = promote_type(B1, B2)
    return KonstantinovPerelContour{B}(convert(B, a.β))
end

function Base.:+(a::ContourBlock{C1,S}, b::ContourBlock{C2,S}) where {C1,C2,S}
    c = _promote_same_contour(a.contour, b.contour)
    st = a.storage + b.storage
    return ContourBlock{typeof(c),S,typeof(st)}(c, st)
end
function Base.:-(a::ContourBlock{C1,S}, b::ContourBlock{C2,S}) where {C1,C2,S}
    c = _promote_same_contour(a.contour, b.contour)
    st = a.storage - b.storage
    return ContourBlock{typeof(c),S,typeof(st)}(c, st)
end
function Base.isapprox(
    a::ContourBlock{C1,S}, b::ContourBlock{C2,S}; kwargs...
)::Bool where {C1,C2,S}
    a.contour == b.contour || return false
    return isapprox(a.storage, b.storage; kwargs...)
end

function component(
    G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, which::Symbol
) where {S}
    s = G.storage
    if which === :retarded || which === :R
        return s.retarded
    elseif which === :advanced || which === :A
        return s.advanced
    elseif which === :keldysh || which === :K
        return s.greater + s.lesser
    elseif which === :lesser
        return s.lesser
    elseif which === :greater
        return s.greater
    elseif which in (:matsubara, :M, :right_mixing, :left_mixing, Symbol("⌉"), Symbol("⌈"))
        throw(
            ArgumentError(
                "component :$which does not exist on KeldyshContour (no vertical Matsubara branch)",
            ),
        )
    end
    return throw(ArgumentError("unknown KeldyshContour component :$which"))
end

function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, which::Symbol
) where {S}
    s = G.storage
    if which === :retarded || which === :R
        return s.retarded
    elseif which === :advanced || which === :A
        return s.advanced
    elseif which === :keldysh || which === :K
        return s.greater + s.lesser
    elseif which === :lesser
        return s.lesser
    elseif which === :greater
        return s.greater
    elseif which === :matsubara || which === :M
        return s.matsubara
    elseif which === :right_mixing || which === Symbol("⌉")
        return s.right_mixing
    elseif which === :left_mixing || which === Symbol("⌈")
        return s.left_mixing
    end
    return throw(ArgumentError("unknown KonstantinovPerelContour component :$which"))
end

function component(
    G::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    b1::ContourBranch.T,
    b2::ContourBranch.T,
) where {S}
    if b1 === ContourBranch.Matsubara || b2 === ContourBranch.Matsubara
        throw(ArgumentError("ContourBranch.Matsubara does not exist on KeldyshContour"))
    end
    s = G.storage
    if b1 === ContourBranch.Forward
        return b2 === ContourBranch.Forward ? (s.lesser + s.retarded) : s.lesser
    else
        return b2 === ContourBranch.Forward ? s.greater : (s.lesser - s.advanced)
    end
end

function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage},
    b1::ContourBranch.T,
    b2::ContourBranch.T,
) where {S}
    s = G.storage
    if b1 === ContourBranch.Forward
        if b2 === ContourBranch.Forward
            return s.lesser + s.retarded
        elseif b2 === ContourBranch.Backward
            return s.lesser
        else
            return s.right_mixing
        end
    elseif b1 === ContourBranch.Backward
        if b2 === ContourBranch.Forward
            return s.greater
        elseif b2 === ContourBranch.Backward
            return s.lesser - s.advanced
        else
            return s.right_mixing
        end
    else
        return b2 === ContourBranch.Matsubara ? s.matsubara : s.left_mixing
    end
end

function Base.getindex(G::ContourBlock, b1::ContourBranch.T, b2::ContourBranch.T)
    return component(G, b1, b2)
end
function Base.getindex(G::ContourBlock, which::Symbol)
    return component(G, which)
end

function matrix(G::ContourBlock{C,S}) where {C,S}
    K = component(G, :keldysh)
    R = component(G, :retarded)
    A = component(G, :advanced)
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
    restrict_contour(G::ContourBlock, ::KeldyshContour)

Restrict a three-branch Konstantinov-Perel [`ContourBlock`](@ref) to the two-branch
real-time [`KeldyshContour`](@ref) (dropping vertical Matsubara and mixing storage).
"""
function restrict_contour(
    G::ContourBlock{C,S}, c::KeldyshContour
) where {C<:AbstractContour,S<:Statistics}
    return ContourBlock(
        c,
        S;
        retarded=G.storage.retarded,
        advanced=G.storage.advanced,
        lesser=G.storage.lesser,
        greater=G.storage.greater,
    )
end

function langreth_product(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage};
    real_mul::F1=*,
    matsubara_mul::F2=*,
    mixing_prefactor=-im,
) where {S<:Statistics,F1,F2}
    sa, sb = A.storage, B.storage
    c_r = real_mul(sa.retarded, sb.retarded)
    c_a = real_mul(sa.advanced, sb.advanced)
    c_l = real_mul(sa.retarded, sb.lesser) + real_mul(sa.lesser, sb.advanced)
    c_g = real_mul(sa.retarded, sb.greater) + real_mul(sa.greater, sb.advanced)
    return ContourBlock(
        KeldyshContour(), S; retarded=c_r, advanced=c_a, lesser=c_l, greater=c_g
    )
end

function langreth_product(
    A::ContourBlock{KonstantinovPerelContour{B1},S,<:KPStorage},
    B::ContourBlock{KonstantinovPerelContour{B2},S,<:KPStorage};
    real_mul::F1=*,
    matsubara_mul::F2=*,
    mixing_prefactor=-im,
) where {B1<:Real,B2<:Real,S<:Statistics,F1,F2}
    c = _promote_same_contour(A.contour, B.contour)
    sa, sb = A.storage, B.storage
    c_r = real_mul(sa.retarded, sb.retarded)
    c_a = real_mul(sa.advanced, sb.advanced)
    c_m = matsubara_mul(sa.matsubara, sb.matsubara)
    c_rm =
        real_mul(sa.retarded, sb.right_mixing) +
        matsubara_mul(sa.right_mixing, sb.matsubara)
    c_lm =
        matsubara_mul(sa.matsubara, sb.left_mixing) + real_mul(sa.left_mixing, sb.advanced)
    mix = mixing_prefactor * matsubara_mul(sa.right_mixing, sb.left_mixing)
    c_l = real_mul(sa.retarded, sb.lesser) + real_mul(sa.lesser, sb.advanced) + mix
    c_g = real_mul(sa.retarded, sb.greater) + real_mul(sa.greater, sb.advanced) + mix
    return ContourBlock(
        c,
        S;
        retarded=c_r,
        advanced=c_a,
        lesser=c_l,
        greater=c_g,
        matsubara=c_m,
        right_mixing=c_rm,
        left_mixing=c_lm,
    )
end

function _infer_contour_dtau(c::KonstantinovPerelContour, m::AbstractMatrix)
    nτ = size(m, 1)
    nτ > 0 ||
        throw(ArgumentError("KonstantinovPerelContour matsubara matrix must be non-empty"))
    return c.β / nτ
end
_infer_contour_dtau(c::KonstantinovPerelContour, _m) = c.β

function langreth_convolution(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage};
    dt=1,
    dtau=nothing,
    mixing_prefactor=-im,
) where {S<:Statistics}
    real_mul = (x, y) -> dt * (x * y)
    return langreth_product(A, B; real_mul, mixing_prefactor)
end

function langreth_convolution(
    A::ContourBlock{KonstantinovPerelContour{B1},S,<:KPStorage},
    B::ContourBlock{KonstantinovPerelContour{B2},S,<:KPStorage};
    dt=1,
    dtau=nothing,
    mixing_prefactor=-im,
) where {B1<:Real,B2<:Real,S<:Statistics}
    c = _promote_same_contour(A.contour, B.contour)
    step_tau = dtau === nothing ? _infer_contour_dtau(c, A.storage.matsubara) : dtau
    real_mul = (x, y) -> dt * (x * y)
    matsubara_mul = (x, y) -> step_tau * (x * y)
    return langreth_product(A, B; real_mul, matsubara_mul, mixing_prefactor)
end

function Base.show(io::IO, G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "}(", string(G.contour), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "} on ", string(G.contour))
    if G.storage.retarded isa AbstractMatrix
        write(io, "\n  real-time grid: ", string(size(G.storage.retarded)))
        if G.contour isa KonstantinovPerelContour
            write(io, "\n  Matsubara grid: ", string(size(G.storage.matsubara)))
        end
    end
    return nothing
end

#########################
#  ContourGrid & Equilibrium Thermal Propagator
#########################

"""
    ContourGrid(contour; nt, dt, nτ=0, t0=0.0)

Discretized real-time (and imaginary-time, on [`KonstantinovPerelContour`](@ref)) grid for
two-time contour Green's functions and Gregory quadrature convolutions.
"""
struct ContourGrid{C<:AbstractContour,T<:Real}
    contour::C
    times::Vector{T}
    taus::Vector{T}
    dt::T
    dtau::T
end

function ContourGrid(c::KeldyshContour; nt::Int, dt::Real, t0::Real=zero(dt))
    nt >= 1 || throw(ArgumentError("nt must be >= 1, got $nt"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    T = float(promote_type(typeof(dt), typeof(t0)))
    h = convert(T, dt)
    t_start = convert(T, t0)
    times = T[t_start + (i - 1) * h for i in 1:nt]
    return ContourGrid{KeldyshContour,T}(c, times, T[], h, zero(T))
end

function ContourGrid(
    c::KonstantinovPerelContour{B}; nt::Int, dt::Real, nτ::Int, t0::Real=zero(dt)
) where {B<:Real}
    nt >= 1 || throw(ArgumentError("nt must be >= 1, got $nt"))
    nτ >= 2 || throw(ArgumentError("nτ must be >= 2 for closed [0, β] grid, got $nτ"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    T = float(promote_type(B, typeof(dt), typeof(t0)))
    h = convert(T, dt)
    t_start = convert(T, t0)
    dtau = convert(T, c.β) / (nτ - 1)
    times = T[t_start + (i - 1) * h for i in 1:nt]
    taus = T[(i - 1) * dtau for i in 1:nτ]
    return ContourGrid{KonstantinovPerelContour{B},T}(c, times, taus, h, dtau)
end

contour(g::ContourGrid) = g.contour

function _equilibrium_occupation(::Type{Fermion}, β::Real, ε::Real)
    return inv(exp(β * ε) + one(ε))
end
function _equilibrium_occupation(::Type{Boson}, β::Real, ε::Real)
    ε > zero(ε) ||
        throw(DomainError(ε, "bosonic equilibrium energy ε - μ must be strictly positive"))
    return inv(exp(β * ε) - one(ε))
end

"""
    thermal_propagator(grid::ContourGrid, ::Type{S}; energy, μ=0, β=nothing) -> ContourBlock

Construct the exact non-interacting equilibrium two-time Green's function on `grid` for
statistics `S` (`Boson` or `Fermion`) and single-particle energy `energy` (relative to
chemical potential `μ`).

On [`KonstantinovPerelContour`](@ref), satisfies all exact KMS boundary conditions
(`check_kms_boundary`) to machine precision:
- `G^M(τ + β) = ξ G^M(τ)`
- `G^⌉(t, 0) = G^<(t, t_0)`, `G^⌉(t, β) = ξ G^>(t, t_0)`
- `G^⌈(0, t) = G^>(t_0, t)`, `G^⌈(β, t) = ξ G^<(t_0, t)`
"""
function thermal_propagator(
    grid::ContourGrid{KeldyshContour,T},
    ::Type{S};
    energy::Real,
    μ::Real=zero(energy),
    β::Real=one(energy),
) where {T<:Real,S<:Union{Boson,Fermion}}
    β > zero(β) || throw(ArgumentError("inverse temperature β must be positive"))
    R = promote_type(T, typeof(energy), typeof(μ), typeof(β))
    C = Complex{R}
    ε = convert(R, energy) - convert(R, μ)
    ξ = kms_statistics_sign(S)
    f = _equilibrium_occupation(S, convert(R, β), ε)
    nt = length(grid.times)
    GR = Matrix{C}(undef, nt, nt)
    GA = Matrix{C}(undef, nt, nt)
    GL = Matrix{C}(undef, nt, nt)
    GG = Matrix{C}(undef, nt, nt)
    @inbounds for j in 1:nt, i in 1:nt
        dt_ij = grid.times[i] - grid.times[j]
        phase = exp(-im * ε * dt_ij)
        θ_fwd = i > j ? one(R) : (i == j ? R(0.5) : zero(R))
        θ_bwd = j > i ? one(R) : (i == j ? R(0.5) : zero(R))
        GR[i, j] = (-im) * θ_fwd * phase
        GA[i, j] = (im) * θ_bwd * phase
        GL[i, j] = (-im * ξ) * f * phase
        GG[i, j] = (-im) * (one(R) + ξ * f) * phase
    end
    return ContourBlock(grid.contour, S; retarded=GR, advanced=GA, lesser=GL, greater=GG)
end

function thermal_propagator(
    grid::ContourGrid{KonstantinovPerelContour{B},T},
    ::Type{S};
    energy::Real,
    μ::Real=zero(energy),
) where {B<:Real,T<:Real,S<:Union{Boson,Fermion}}
    R = promote_type(B, T, typeof(energy), typeof(μ))
    C = Complex{R}
    β = convert(R, grid.contour.β)
    ε = convert(R, energy) - convert(R, μ)
    ξ = kms_statistics_sign(S)
    f = _equilibrium_occupation(S, β, ε)
    nt = length(grid.times)
    nτ = length(grid.taus)
    t0 = grid.times[1]

    GR = Matrix{C}(undef, nt, nt)
    GA = Matrix{C}(undef, nt, nt)
    GL = Matrix{C}(undef, nt, nt)
    GG = Matrix{C}(undef, nt, nt)
    @inbounds for j in 1:nt, i in 1:nt
        dt_ij = grid.times[i] - grid.times[j]
        phase = exp(-im * ε * dt_ij)
        θ_fwd = i > j ? one(R) : (i == j ? R(0.5) : zero(R))
        θ_bwd = j > i ? one(R) : (i == j ? R(0.5) : zero(R))
        GR[i, j] = (-im) * θ_fwd * phase
        GA[i, j] = (im) * θ_bwd * phase
        GL[i, j] = (-im * ξ) * f * phase
        GG[i, j] = (-im) * (one(R) + ξ * f) * phase
    end

    GM = Matrix{C}(undef, nτ, nτ)
    @inbounds for j in 1:nτ, i in 1:nτ
        dτ = grid.taus[i] - grid.taus[j]
        if i >= j
            GM[i, j] = complex(-(one(R) + ξ * f) * exp(-ε * dτ))
        else
            GM[i, j] = complex(-(ξ * f) * exp(-ε * dτ))
        end
    end

    Grm = Matrix{C}(undef, nt, nτ)
    Glm = Matrix{C}(undef, nτ, nt)
    @inbounds for k in 1:nτ, i in 1:nt
        t_rel = grid.times[i] - t0
        τ = grid.taus[k]
        Grm[i, k] = (-im * ξ) * f * exp(-im * ε * t_rel) * exp(ε * τ)
        Glm[k, i] = (-im) * (one(R) + ξ * f) * exp(-ε * τ) * exp(im * ε * t_rel)
    end

    return ContourBlock(
        grid.contour,
        S;
        retarded=GR,
        advanced=GA,
        lesser=GL,
        greater=GG,
        matsubara=GM,
        right_mixing=Grm,
        left_mixing=Glm,
    )
end

#########################
#  Gregory Quadrature Langreth Convolution Slice
#########################

"""
    _gregory_weights(n::Int, order::Int=3) -> Vector{Float64}

Compute Gregory quadrature weights on `n` uniform nodes (`1..n`) with unit spacing `h = 1`.
Exact for polynomials up to degree 3 (`O(h^4)`) when `order >= 3` and `n >= 4`.
"""
function _gregory_weights(n::Int, order::Int=3)::Vector{Float64}
    n <= 1 && return zeros(Float64, n)
    if n == 2 || order <= 1
        w = ones(Float64, n)
        w[1] = 0.5
        w[end] = 0.5
        return w
    elseif n == 3
        return Float64[1 / 3, 4 / 3, 1 / 3]
    elseif n == 4
        return Float64[3 / 8, 9 / 8, 9 / 8, 3 / 8]
    elseif n == 5 || order == 2
        w = ones(Float64, n)
        w[1] = 5 / 12
        w[2] = 13 / 12
        w[end - 1] = 13 / 12
        w[end] = 5 / 12
        return w
    else
        w = ones(Float64, n)
        w[1] = 3 / 8
        w[2] = 7 / 6
        w[3] = 23 / 24
        w[end - 2] = 23 / 24
        w[end - 1] = 7 / 6
        w[end] = 3 / 8
        return w
    end
end

"""
    langreth_convolution_slice(A::ContourBlock, B::ContourBlock, grid::ContourGrid, n::Int; order=3, mixing_prefactor=-im)

Evaluate the time slice `C(t_n, t_j)` (`j = 1..n`) of the generalized Langreth contour
convolution `C = A ∘ B` using Gregory quadrature of order `order` (`O(h^4)` for `order=3`).

Returns a `NamedTuple` containing:
- `retarded`: `∫_{t_j}^{t_n} ds A^R(t_n, s) B^R(s, t_j)` for `j = 1..n`
- `lesser`: `∫_{t_0}^{t_n} ds A^R(t_n, s) B^<(s, t_j) + ∫_{t_0}^{t_j} ds A^<(t_n, s) B^A(s, t_j)`
  plus `(-i) ∫_0^β dτ A^⌉(t_n, τ) B^⌈(τ, t_j)` on `KonstantinovPerelContour`
- `greater`: analogous greater slice
- `right_mixing` (on `KonstantinovPerelContour`): `∫_{t_0}^{t_n} ds A^R(t_n, s) B^⌉(s, τ_k) + ∫_0^β dτ A^⌉(t_n, τ) B^M(τ, τ_k)` for `k = 1..nτ`.
"""
function langreth_convolution_slice(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage{<:AbstractMatrix}},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage{<:AbstractMatrix}},
    grid::ContourGrid{KeldyshContour},
    n::Int;
    order::Int=3,
    mixing_prefactor=-im,
) where {S<:Statistics}
    1 <= n <= length(grid.times) || throw(BoundsError(grid.times, n))
    sa, sb = A.storage, B.storage
    T = promote_type(eltype(sa.retarded), eltype(sb.retarded), typeof(grid.dt))
    dt = grid.dt
    w_n = _gregory_weights(n, order)

    c_r = zeros(T, n)
    c_l = zeros(T, n)
    c_g = zeros(T, n)

    @inbounds for j in 1:n
        # Retarded integral: ∫_{t_j}^{t_n} ds A^R(t_n, s) B^R(s, t_j)
        len_r = n - j + 1
        if len_r >= 2
            w_r = _gregory_weights(len_r, order)
            acc_r = zero(T)
            for idx in 1:len_r
                s = j + idx - 1
                acc_r += w_r[idx] * sa.retarded[n, s] * sb.retarded[s, j]
            end
            c_r[j] = dt * acc_r
        end

        # Lesser & greater integrals: ∫_{t_0}^{t_n} A^R B^{<,>} + ∫_{t_0}^{t_j} A^{<,>} B^A
        acc_l1 = zero(T)
        acc_g1 = zero(T)
        for s in 1:n
            w = w_n[s]
            acc_l1 += w * sa.retarded[n, s] * sb.lesser[s, j]
            acc_g1 += w * sa.retarded[n, s] * sb.greater[s, j]
        end

        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            w_j = _gregory_weights(j, order)
            for s in 1:j
                w = w_j[s]
                acc_l2 += w * sa.lesser[n, s] * sb.advanced[s, j]
                acc_g2 += w * sa.greater[n, s] * sb.advanced[s, j]
            end
        end
        c_l[j] = dt * (acc_l1 + acc_l2)
        c_g[j] = dt * (acc_g1 + acc_g2)
    end
    return (; retarded=c_r, lesser=c_l, greater=c_g)
end

function langreth_convolution_slice(
    A::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage{<:AbstractMatrix}},
    B::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage{<:AbstractMatrix}},
    grid::ContourGrid{<:KonstantinovPerelContour},
    n::Int;
    order::Int=3,
    mixing_prefactor=-im,
) where {S<:Statistics}
    1 <= n <= length(grid.times) || throw(BoundsError(grid.times, n))
    sa, sb = A.storage, B.storage
    T = promote_type(
        eltype(sa.retarded), eltype(sb.retarded), typeof(grid.dt), typeof(mixing_prefactor)
    )
    dt = grid.dt
    dtau = grid.dtau
    nτ = length(grid.taus)
    w_n = _gregory_weights(n, order)
    w_τ = _gregory_weights(nτ, order)

    c_r = zeros(T, n)
    c_l = zeros(T, n)
    c_g = zeros(T, n)
    c_rm = zeros(T, nτ)

    @inbounds for j in 1:n
        len_r = n - j + 1
        if len_r >= 2
            w_r = _gregory_weights(len_r, order)
            acc_r = zero(T)
            for idx in 1:len_r
                s = j + idx - 1
                acc_r += w_r[idx] * sa.retarded[n, s] * sb.retarded[s, j]
            end
            c_r[j] = dt * acc_r
        end

        acc_l1 = zero(T)
        acc_g1 = zero(T)
        for s in 1:n
            w = w_n[s]
            acc_l1 += w * sa.retarded[n, s] * sb.lesser[s, j]
            acc_g1 += w * sa.retarded[n, s] * sb.greater[s, j]
        end

        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            w_j = _gregory_weights(j, order)
            for s in 1:j
                w = w_j[s]
                acc_l2 += w * sa.lesser[n, s] * sb.advanced[s, j]
                acc_g2 += w * sa.greater[n, s] * sb.advanced[s, j]
            end
        end

        acc_mix = zero(T)
        for k in 1:nτ
            acc_mix += w_τ[k] * sa.right_mixing[n, k] * sb.left_mixing[k, j]
        end
        mix = mixing_prefactor * dtau * acc_mix

        c_l[j] = dt * (acc_l1 + acc_l2) + mix
        c_g[j] = dt * (acc_g1 + acc_g2) + mix
    end

    @inbounds for k in 1:nτ
        acc_rt = zero(T)
        for s in 1:n
            acc_rt += w_n[s] * sa.retarded[n, s] * sb.right_mixing[s, k]
        end
        acc_m = zero(T)
        for l in 1:nτ
            acc_m += w_τ[l] * sa.right_mixing[n, l] * sb.matsubara[l, k]
        end
        c_rm[k] = dt * acc_rt + dtau * acc_m
    end

    return (; retarded=c_r, lesser=c_l, greater=c_g, right_mixing=c_rm)
end
