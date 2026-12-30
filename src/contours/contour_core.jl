# Contour Core: Contour-Specific Concrete Storage (`KeldyshStorage`, `KPStorage`),
# `ContourBlock{C, S, Storage}`, `ContourGrid`, `thermal_propagator`, KMS verification,
# and Gregory `langreth_convolution_slice`.

#########################
#  Block Shape Helpers & KMS Statistics Sign
#########################

_validate_block_shapes(r, a, l, g, m, rm, lm) = nothing

function _validate_block_shapes(
    r::AbstractArray{<:Any,N},
    a::AbstractArray{<:Any,N},
    l::AbstractArray{<:Any,N},
    g::AbstractArray{<:Any,N},
    m::AbstractArray{<:Any,N},
    rm::AbstractArray{<:Any,N},
    lm::AbstractArray{<:Any,N},
) where {N}
    N >= 2 || return nothing
    sr = size(r)
    if size(a) != sr || size(l) != sr || size(g) != sr
        throw(
            DimensionMismatch(
                "real-time components must have identical array sizes; got retarded=$sr, advanced=$(size(a)), lesser=$(size(l)), greater=$(size(g))",
            ),
        )
    end
    sm = size(m)
    prefix = sr[1:(N - 2)]
    sm[1:(N - 2)] == prefix || throw(
        DimensionMismatch(
            "matsubara leading dimensions $(sm[1:(N - 2)]) do not match real-time leading dimensions $prefix",
        ),
    )
    expected_rm = (prefix..., sr[N - 1], sm[N])
    if size(rm) != expected_rm
        throw(
            DimensionMismatch(
                "right_mixing array size $(size(rm)) does not match expected size $expected_rm from retarded ($sr) and matsubara ($sm)",
            ),
        )
    end
    expected_lm = (prefix..., sm[N - 1], sr[N])
    if size(lm) != expected_lm
        throw(
            DimensionMismatch(
                "left_mixing array size $(size(lm)) does not match expected size $expected_lm from matsubara ($sm) and retarded ($sr)",
            ),
        )
    end
    return nothing
end

_default_right_mixing(retarded, matsubara) = zero(retarded)
_default_left_mixing(retarded, matsubara) = zero(retarded)

function _default_right_mixing(
    retarded::AbstractArray{<:Any,N}, matsubara::AbstractArray{<:Any,N}
) where {N}
    N >= 2 || return zero(retarded)
    sr, sm = size(retarded), size(matsubara)
    out = similar(retarded, sr[1:(N - 2)]..., sr[N - 1], sm[N])
    fill!(out, zero(eltype(retarded)))
    return out
end

function _default_left_mixing(
    retarded::AbstractArray{<:Any,N}, matsubara::AbstractArray{<:Any,N}
) where {N}
    N >= 2 || return zero(retarded)
    sr, sm = size(retarded), size(matsubara)
    out = similar(retarded, sr[1:(N - 2)]..., sm[N - 1], sr[N])
    fill!(out, zero(eltype(retarded)))
    return out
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

kms_statistics_sign(::Type{Boson}) = 1
kms_statistics_sign(::Type{Fermion}) = -1
function kms_statistics_sign(::Type{K}) where {K<:Union{Statistics,AbstractFieldKind}}
    kms = kms_statistics(K)
    kms isa PeriodicKMS && return 1
    kms isa AntiperiodicKMS && return -1
    return throw(
        ArgumentError(
            "kms_statistics_sign requires PeriodicKMS or AntiperiodicKMS, got $(typeof(kms)) for $K",
        ),
    )
end
function kms_statistics_sign(f::FieldFamily)
    kms = kms_statistics(f)
    kms isa PeriodicKMS && return 1
    kms isa AntiperiodicKMS && return -1
    return throw(
        ArgumentError(
            "kms_statistics_sign requires PeriodicKMS or AntiperiodicKMS, got $(typeof(kms)) for $(name(f))",
        ),
    )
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

function check_kms_boundary(
    ::Type{S}, gm_tau, gm_tau_plus_beta; rtol::Real=1e-9, atol::Real=1e-12
)::Bool where {S<:Union{Statistics,AbstractFieldKind}}
    ξ = kms_statistics_sign(S)
    return isapprox(gm_tau_plus_beta, ξ * gm_tau; rtol=rtol, atol=atol)
end

function check_kms_boundary(
    family::FieldFamily, gm_tau, gm_tau_plus_beta; rtol::Real=1e-9, atol::Real=1e-12
)::Bool
    ξ = kms_statistics_sign(family)
    return isapprox(gm_tau_plus_beta, ξ * gm_tau; rtol=rtol, atol=atol)
end

function _check_kms_boundary_impl(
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
)::Bool where {S<:Union{Statistics,AbstractFieldKind}}
    return _check_kms_boundary_impl(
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
    return _check_kms_boundary_impl(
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

"""Concrete named-component storage for custom `AbstractContour` subtypes via `block_components`."""
struct GenericContourStorage{Names,T,N}
    data::NamedTuple{Names,NTuple{N,T}}
end

Base.eltype(::Type{KeldyshStorage{T}}) where {T} = T
Base.eltype(::Type{KPStorage{T}}) where {T} = T
Base.eltype(::Type{GenericContourStorage{Names,T,N}}) where {Names,T,N} = T

function Base.isequal(a::GenericContourStorage, b::GenericContourStorage)::Bool
    return isequal(a.data, b.data)
end
Base.:(==)(a::GenericContourStorage, b::GenericContourStorage) = isequal(a, b)
function Base.hash(s::GenericContourStorage, h::UInt)
    return hash(GenericContourStorage, hash(s.data, h))
end
function Base.zero(s::GenericContourStorage{Names,T,N}) where {Names,T,N}
    return GenericContourStorage{Names,T,N}(NamedTuple{Names}(map(zero, values(s.data))))
end
function Base.iszero(s::GenericContourStorage)::Bool
    return all(iszero, values(s.data))
end
function Base.:-(s::GenericContourStorage{Names,T,N}) where {Names,T,N}
    return GenericContourStorage{Names,T,N}(NamedTuple{Names}(map(-, values(s.data))))
end
function Base.:+(
    a::GenericContourStorage{Names,T1,N}, b::GenericContourStorage{Names,T2,N}
) where {Names,T1,T2,N}
    vals = map(+, values(a.data), values(b.data))
    T = typeof(vals[1])
    return GenericContourStorage{Names,T,N}(NamedTuple{Names}(vals))
end
function Base.:-(
    a::GenericContourStorage{Names,T1,N}, b::GenericContourStorage{Names,T2,N}
) where {Names,T1,T2,N}
    vals = map(-, values(a.data), values(b.data))
    T = typeof(vals[1])
    return GenericContourStorage{Names,T,N}(NamedTuple{Names}(vals))
end
function Base.:*(c::Number, s::GenericContourStorage{Names,T,N}) where {Names,T,N}
    vals = map(v -> c * v, values(s.data))
    R = typeof(vals[1])
    return GenericContourStorage{Names,R,N}(NamedTuple{Names}(vals))
end
function Base.isapprox(
    a::GenericContourStorage{Names,T1,N}, b::GenericContourStorage{Names,T2,N}; kwargs...
)::Bool where {Names,T1,T2,N}
    return all(i -> isapprox(a.data[i], b.data[i]; kwargs...), 1:N)
end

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

#########################
#  ContourBlock{C, S, Storage}
#########################

"""
    ContourBlock(contour, S; retarded, advanced, lesser, greater[, matsubara, right_mixing, left_mixing])

Concrete contour-dispatched two-point function parameterized by an [`AbstractContour`](@ref)
`C`, statistics `S`, and contour-specific storage.

Uses 4 real-time blocks with zero Matsubara allocation on [`KeldyshContour`](@ref), and 7
blocks on [`KonstantinovPerelContour`](@ref).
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
    if r isa AbstractArray
        sr = size(r)
        if size(a) != sr || size(l) != sr || size(g) != sr
            throw(
                DimensionMismatch(
                    "real-time components must have identical array sizes; got retarded=$sr, advanced=$(size(a)), lesser=$(size(l)), greater=$(size(g))",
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

@inline function _get_block_comp(kw::NamedTuple, ::Val{C}, comps) where {C}
    haskey(kw, C) ||
        throw(ArgumentError("missing required component :$C; expected components $comps"))
    return _as_block_storage(getfield(kw, C))
end

@inline function _extract_comp_tuple(kw::NamedTuple, ::Val{Comps}) where {Comps}
    n = length(Comps)
    n == 0 && return ()
    n == 1 && return (_get_block_comp(kw, Val(Comps[1]), Comps),)
    n == 2 && return (
        _get_block_comp(kw, Val(Comps[1]), Comps),
        _get_block_comp(kw, Val(Comps[2]), Comps),
    )
    n == 3 && return (
        _get_block_comp(kw, Val(Comps[1]), Comps),
        _get_block_comp(kw, Val(Comps[2]), Comps),
        _get_block_comp(kw, Val(Comps[3]), Comps),
    )
    n == 4 && return (
        _get_block_comp(kw, Val(Comps[1]), Comps),
        _get_block_comp(kw, Val(Comps[2]), Comps),
        _get_block_comp(kw, Val(Comps[3]), Comps),
        _get_block_comp(kw, Val(Comps[4]), Comps),
    )
    return ntuple(i -> _get_block_comp(kw, Val(Comps[i]), Comps), Val(n))
end

function ContourBlock(c::C, ::Type{S}; kwargs...) where {C<:AbstractContour,S<:Statistics}
    comps = block_components(c)
    kw = NamedTuple(kwargs)
    for k in keys(kw)
        k in comps || throw(
            ArgumentError(
                "unknown component :$k for contour $(typeof(c)); expected components $comps",
            ),
        )
    end
    raw = _extract_comp_tuple(kw, Val(comps))
    T = promote_type(map(typeof, raw)...)
    vals = map(v -> convert(T, v), raw)
    N = length(comps)
    return ContourBlock{C,S,GenericContourStorage{comps,T,N}}(
        c, GenericContourStorage{comps,T,N}(NamedTuple{comps}(vals))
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
function _promote_same_contour(a::C, b::C) where {C<:AbstractContour}
    a == b || throw(ArgumentError("contours do not match: $a != $b"))
    return a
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

function component(G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, ::Retarded) where {S}
    return G.storage.retarded
end
function component(G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, ::Advanced) where {S}
    return G.storage.advanced
end
function component(G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, ::Keldysh) where {S}
    return G.storage.greater + G.storage.lesser
end
function component(G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, ::Lesser) where {S}
    return G.storage.lesser
end
function component(G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, ::Greater) where {S}
    return G.storage.greater
end
function component(
    ::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    which::Union{MatsubaraComponent,RightMixing,LeftMixing},
) where {S}
    return throw(
        ArgumentError(
            "component $(typeof(which)) does not exist on KeldyshContour (no vertical Matsubara branch)",
        ),
    )
end
function component(
    ::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, which::AbstractComponent
) where {S}
    return throw(ArgumentError("unknown KeldyshContour component $(typeof(which))"))
end

function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::Retarded
) where {S}
    return G.storage.retarded
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::Advanced
) where {S}
    return G.storage.advanced
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::Keldysh
) where {S}
    return G.storage.greater + G.storage.lesser
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::Lesser
) where {S}
    return G.storage.lesser
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::Greater
) where {S}
    return G.storage.greater
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::MatsubaraComponent
) where {S}
    return G.storage.matsubara
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::RightMixing
) where {S}
    return G.storage.right_mixing
end
function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, ::LeftMixing
) where {S}
    return G.storage.left_mixing
end
function component(
    ::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, which::AbstractComponent
) where {S}
    return throw(
        ArgumentError("unknown KonstantinovPerelContour component $(typeof(which))")
    )
end

function _generic_contour_field(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, key::Symbol
)::T where {C<:AbstractContour,S,Names,T,N}
    for k in Names
        k === key && return getfield(G.storage.data, k)
    end
    return throw(
        ArgumentError(
            "unknown $(typeof(G.contour)) component :$key; expected one of $Names"
        ),
    )
end

function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::Retarded
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :retarded)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::Advanced
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :advanced)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::Lesser
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :lesser)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::Greater
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :greater)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::Keldysh
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :greater) + _generic_contour_field(G, :lesser)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::MatsubaraComponent
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :matsubara)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::RightMixing
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :right_mixing)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, ::LeftMixing
) where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, :left_mixing)
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, w::Wightman
) where {C<:AbstractContour,S,Names,T,N}
    f1, f2 = Int(w.fold1), Int(w.fold2)
    s_compact = Symbol(:wightman_, f1, f2)
    for k in Names
        k === s_compact && return getfield(G.storage.data, k)
    end
    return _generic_contour_field(G, Symbol(:wightman_, f1, :_, f2))
end
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, which::AbstractComponent
) where {C<:AbstractContour,S,Names,T,N}
    return throw(
        ArgumentError(
            "unknown $(typeof(G.contour)) component $(typeof(which)); available fields: $Names",
        ),
    )
end
# Custom user-defined AbstractContour field names in GenericContourStorage (e.g. :G11, :G12)
function component(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, field_name::Symbol
)::T where {C<:AbstractContour,S,Names,T,N}
    return _generic_contour_field(G, field_name)
end

function component(
    G::ContourBlock{OTOCContour,S,<:GenericContourStorage}, b1::BranchId, b2::BranchId
) where {S}
    (b1.kind === BranchKind.Contour && b2.kind === BranchKind.Contour) || throw(
        ArgumentError("OTOCContour indexing requires Contour BranchId, got ($b1, $b2)")
    )
    nf = G.contour.n_folds
    (1 <= Int(b1.fold) <= nf && 1 <= Int(b2.fold) <= nf) ||
        throw(BoundsError(G.contour, (Int(b1.fold), Int(b2.fold))))
    if b1.fold == b2.fold
        r = component(G, Retarded())
        a = component(G, Advanced())
        l = component(G, Lesser())
        g = component(G, Greater())
        if b1.slot > 0
            return b2.slot > 0 ? (l + r) : l
        else
            return b2.slot > 0 ? g : (l - a)
        end
    end
    return component(G, Wightman(Int(b1.fold), Int(b2.fold)))
end

function component(
    G::ContourBlock{KeldyshContour,S,<:KeldyshStorage}, b1::BranchId, b2::BranchId
) where {S}
    if b1.kind === BranchKind.Imaginary || b2.kind === BranchKind.Imaginary
        throw(ArgumentError("Matsubara branch does not exist on KeldyshContour"))
    end
    (b1.kind === BranchKind.Contour && b2.kind === BranchKind.Contour) || throw(
        ArgumentError(
            "ContourBlock indexing requires Contour BranchId (Forward, Backward), got ($b1, $b2)",
        ),
    )
    s = G.storage
    if b1.slot > 0
        return b2.slot > 0 ? (s.lesser + s.retarded) : s.lesser
    else
        return b2.slot > 0 ? s.greater : (s.lesser - s.advanced)
    end
end

function component(
    G::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage}, b1::BranchId, b2::BranchId
) where {S}
    valid = b -> (b.kind === BranchKind.Contour || b.kind === BranchKind.Imaginary)
    (valid(b1) && valid(b2)) || throw(
        ArgumentError(
            "ContourBlock indexing requires Forward, Backward, or Matsubara BranchId, got ($b1, $b2)",
        ),
    )
    s = G.storage
    if b1.kind === BranchKind.Imaginary
        return b2.kind === BranchKind.Imaginary ? s.matsubara : s.left_mixing
    elseif b1.slot > 0
        if b2.kind === BranchKind.Imaginary
            return s.right_mixing
        elseif b2.slot > 0
            return s.lesser + s.retarded
        else
            return s.lesser
        end
    else
        if b2.kind === BranchKind.Imaginary
            return s.right_mixing
        elseif b2.slot > 0
            return s.greater
        else
            return s.lesser - s.advanced
        end
    end
end

function Base.getindex(G::ContourBlock, b1::BranchId, b2::BranchId)
    return component(G, b1, b2)
end
function Base.getindex(G::ContourBlock, which::ComponentArg)
    return component(G, which)
end
function Base.getindex(
    G::ContourBlock{C,S,GenericContourStorage{Names,T,N}}, field_name::Symbol
) where {C<:AbstractContour,S,Names,T,N}
    return component(G, field_name)
end
Base.:*(A::ContourBlock, B::ContourBlock) = langreth_product(A, B)

function matrix(G::ContourBlock{C,S}) where {C,S}
    K = component(G, Keldysh())
    R = component(G, Retarded())
    A = component(G, Advanced())
    Z = zero(R)
    M = promote_type(typeof(K), typeof(R), typeof(A), typeof(Z))
    k_m, r_m, a_m, z_m = convert(M, K), convert(M, R), convert(M, A), convert(M, Z)
    ET = M <: AbstractArray ? eltype(M) : M
    if S === Fermion
        return ET[r_m k_m; z_m a_m]
    else
        return ET[k_m r_m; a_m z_m]
    end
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
        retarded=component(G, Retarded()),
        advanced=component(G, Advanced()),
        lesser=component(G, Lesser()),
        greater=component(G, Greater()),
    )
end
function restrict_contour(
    G::ContourBlock{C,S}, ::Type{KeldyshContour}
) where {C<:AbstractContour,S<:Statistics}
    return restrict_contour(G, KeldyshContour())
end

@inline _default_contour_mul(x, y) = x * y
@inline _default_contour_mul(x::AbstractArray{<:Any,3}, y::AbstractArray{<:Any,3}) =
    _contour_block_mul(x, y, true)
@inline _default_contour_mul(x::AbstractArray{<:Any,4}, y::AbstractArray{<:Any,4}) =
    _contour_block_mul(x, y, true)

function langreth_product(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage};
    real_mul::F1=_default_contour_mul,
    matsubara_mul::F2=_default_contour_mul,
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
    real_mul::F1=_default_contour_mul,
    matsubara_mul::F2=_default_contour_mul,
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

function _infer_contour_dtau(
    c::KonstantinovPerelContour, m::AbstractArray{<:Any,N}
) where {N}
    N >= 2 || return c.β
    nτ = size(m, N - 1)
    nτ >= 2 ||
        throw(ArgumentError("KonstantinovPerelContour matsubara array requires nτ >= 2"))
    return c.β / (nτ - 1)
end
_infer_contour_dtau(c::KonstantinovPerelContour, _m) = c.β

# Dimension-aware contour block multiplication supporting:
# - Scalar / 2D two-time Matrix (nt, nt): dt * (x * y)
# - 3D lattice array (nk, nt, nt): pointwise in k, two-time matrix product in (t1, t2)
# - 4D multi-orbital / Nambu array (norb, norb, nt, nt): matrix product over BOTH orbital and time
@inline _contour_block_mul(x, y, step) = step * (x * y)

function _contour_block_mul(
    x::AbstractArray{T1,3}, y::AbstractArray{T2,3}, step
) where {T1,T2}
    nk, nt1, ns = size(x)
    nk2, ns2, nt2 = size(y)
    (nk == nk2 && ns == ns2) || throw(
        DimensionMismatch(
            "lattice 3D contour blocks incompatible: $(size(x)) vs $(size(y))"
        ),
    )
    ET = promote_type(T1, T2, typeof(step))
    out = Array{ET,3}(undef, nk, nt1, nt2)
    h = convert(ET, step)
    @inbounds for k in 1:nk, j in 1:nt2, i in 1:nt1
        acc = zero(ET)
        for s in 1:ns
            acc += x[k, i, s] * y[k, s, j]
        end
        out[k, i, j] = h * acc
    end
    return out
end

function _contour_block_mul(
    x::AbstractArray{T1,4}, y::AbstractArray{T2,4}, step
) where {T1,T2}
    no1, nm1, nt1, ns = size(x)
    nm2, no2, ns2, nt2 = size(y)
    (nm1 == nm2 && ns == ns2) || throw(
        DimensionMismatch(
            "multi-orbital 4D contour blocks incompatible: $(size(x)) vs $(size(y))"
        ),
    )
    ET = promote_type(T1, T2, typeof(step))
    out = Array{ET,4}(undef, no1, no2, nt1, nt2)
    h = convert(ET, step)
    @inbounds for j in 1:nt2, i in 1:nt1, b in 1:no2, a in 1:no1
        acc = zero(ET)
        for s in 1:ns, c in 1:nm1
            acc += x[a, c, i, s] * y[c, b, s, j]
        end
        out[a, b, i, j] = h * acc
    end
    return out
end

function langreth_convolution(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage};
    dt=1,
    dtau=nothing,
    mixing_prefactor=-im,
) where {S<:Statistics}
    real_mul = (x, y) -> _contour_block_mul(x, y, dt)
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
    real_mul = (x, y) -> _contour_block_mul(x, y, dt)
    matsubara_mul = (x, y) -> _contour_block_mul(x, y, step_tau)
    return langreth_product(A, B; real_mul, matsubara_mul, mixing_prefactor)
end

#########################
#  Zero-Dependency Periodic FFT/DFT Lattice k-Convolution
#########################

@inline _is_pow2(n::Int)::Bool = n > 0 && (n & (n - 1)) == 0

function _fft_radix2!(
    buf::Vector{Complex{T}}, inverse::Bool
)::Vector{Complex{T}} where {T<:AbstractFloat}
    n = length(buf)
    n <= 1 && return buf
    # Bit-reversal permutation
    j = 1
    @inbounds for i in 1:n
        if i < j
            buf[i], buf[j] = buf[j], buf[i]
        end
        m = n >> 1
        while m >= 1 && j > m
            j -= m
            m >>= 1
        end
        j += m
    end
    sgn = inverse ? one(T) : -one(T)
    len = 2
    while len <= n
        half = len >> 1
        ang = sgn * T(2π) / T(len)
        wlen = Complex{T}(cos(ang), sin(ang))
        @inbounds for start in 1:len:n
            w = one(Complex{T})
            for k in 0:(half - 1)
                u = buf[start + k]
                v = buf[start + k + half] * w
                buf[start + k] = u + v
                buf[start + k + half] = u - v
                w *= wlen
            end
        end
        len <<= 1
    end
    if inverse
        inv_n = inv(T(n))
        @inbounds for i in 1:n
            buf[i] *= inv_n
        end
    end
    return buf
end

function _dft_1d(x::AbstractVector{<:Number}, inverse::Bool)
    n = length(x)
    T = float(real(eltype(x)))
    CT = Complex{T}
    if _is_pow2(n)
        buf = CT[convert(CT, v) for v in x]
        return _fft_radix2!(buf, inverse)
    end
    out = Vector{CT}(undef, n)
    sgn = inverse ? one(T) : -one(T)
    scale = inverse ? inv(T(n)) : one(T)
    @inbounds for k in 0:(n - 1)
        acc = zero(CT)
        for j in 0:(n - 1)
            ang = sgn * T(2π) * T(k * j) / T(n)
            acc += convert(CT, x[j + 1]) * Complex{T}(cos(ang), sin(ang))
        end
        out[k + 1] = scale * acc
    end
    return out
end

function _periodic_k_convolve_1d_mode(
    a::AbstractVector{T1}, b::AbstractVector{T2}, ::SelfEnergyMode, normalize::Bool
) where {T1<:Number,T2<:Number}
    nk = length(a)
    length(b) == nk || throw(
        DimensionMismatch(
            "k_convolution requires equal lattice sizes: $nk != $(length(b))"
        ),
    )
    nk == 0 && return Complex{float(real(promote_type(T1, T2)))}[]
    fa = _dft_1d(a, false)
    fb = _dft_1d(b, false)
    prod_f = fa .* fb
    res = _dft_1d(prod_f, true)
    if normalize
        inv_nk = inv(float(real(eltype(res)))(nk))
        @inbounds for i in 1:nk
            res[i] *= inv_nk
        end
    end
    return res
end

function _periodic_k_convolve_1d_mode(
    a::AbstractVector{T1}, b::AbstractVector{T2}, ::BubbleMode, normalize::Bool
) where {T1<:Number,T2<:Number}
    nk = length(a)
    length(b) == nk || throw(
        DimensionMismatch(
            "k_convolution requires equal lattice sizes: $nk != $(length(b))"
        ),
    )
    nk == 0 && return Complex{float(real(promote_type(T1, T2)))}[]
    fa = _dft_1d(a, false)
    # Cross-correlation (1/nk) Σ_k a[k + q] b[k]: reverse periodic index b[-k mod nk]
    b_rev = Vector{T2}(undef, nk)
    @inbounds b_rev[1] = b[1]
    @inbounds for i in 2:nk
        b_rev[i] = b[nk - i + 2]
    end
    fb = _dft_1d(b_rev, false)
    prod_f = fa .* fb
    res = _dft_1d(prod_f, true)
    if normalize
        inv_nk = inv(float(real(eltype(res)))(nk))
        @inbounds for i in 1:nk
            res[i] *= inv_nk
        end
    end
    return res
end

function _periodic_k_convolve_1d(
    a::AbstractVector{T1},
    b::AbstractVector{T2};
    mode::ConvolutionModeArg=SelfEnergyMode(),
    normalize::Bool=true,
) where {T1<:Number,T2<:Number}
    return _periodic_k_convolve_1d_mode(a, b, as_convolution_mode(mode), normalize)
end

"""
    k_convolution(A, B; mode=SelfEnergyMode(), normalize=true)

Compute the exact periodic Brillouin-zone momentum convolution via radix-2 FFT (with exact
DFT fallback for non-power-of-two lattice sizes):

- `mode = SelfEnergyMode()` (or `SelfEnergyMode`): `C[k] = (1/N_k) ∑_q A[q] B[k - q]`
  (periodic index arithmetic)
- `mode = BubbleMode()` (or `BubbleMode`): `C[q] = (1/N_k) ∑_k A[k + q] B[k]`

Works on 1D momentum vectors `(N_k,)`, 3D lattice two-time arrays `(N_k, N_t, N_t)`, and
lattice [`ContourBlock`](@ref)s (convolving all contour components in parallel).
"""
function k_convolution(
    a::AbstractVector{<:Number},
    b::AbstractVector{<:Number};
    mode::ConvolutionModeArg=SelfEnergyMode(),
    normalize::Bool=true,
)
    return _periodic_k_convolve_1d_mode(a, b, as_convolution_mode(mode), normalize)
end

function k_convolution(
    A::AbstractArray{T1,3},
    B::AbstractArray{T2,3};
    mode::ConvolutionModeArg=SelfEnergyMode(),
    normalize::Bool=true,
) where {T1<:Number,T2<:Number}
    size(A) == size(B) || throw(
        DimensionMismatch(
            "3D k_convolution array sizes must match: $(size(A)) != $(size(B))"
        ),
    )
    m = as_convolution_mode(mode)
    nk, nt1, nt2 = size(A)
    CT = Complex{float(real(promote_type(T1, T2)))}
    out = Array{CT,3}(undef, nk, nt1, nt2)
    @inbounds for j in 1:nt2, i in 1:nt1
        col = _periodic_k_convolve_1d_mode(view(A, :, i, j), view(B, :, i, j), m, normalize)
        for k in 1:nk
            out[k, i, j] = col[k]
        end
    end
    return out
end

@inline _transpose_time(x::AbstractVector) = x
@inline _transpose_time(x::AbstractArray{<:Any,3}) = permutedims(x, (1, 3, 2))

function _k_convolve_block(
    A::ContourBlock{KeldyshContour,S1,KeldyshStorage{T1}},
    B::ContourBlock{KeldyshContour,S2,KeldyshStorage{T2}},
    ::SelfEnergyMode,
    normalize::Bool,
) where {S1<:Statistics,S2<:Statistics,T1<:AbstractArray,T2<:AbstractArray}
    sa, sb = A.storage, B.storage
    # Sunset / GW self-energy: C(k; t1, t2) = (1/N_k) Σ_q A(q; t1, t2) B(k - q; t1, t2)
    c_l = k_convolution(sa.lesser, sb.lesser; mode=SelfEnergyMode(), normalize=normalize)
    c_g = k_convolution(sa.greater, sb.greater; mode=SelfEnergyMode(), normalize=normalize)
    c_r =
        k_convolution(sa.retarded, sb.greater; mode=SelfEnergyMode(), normalize=normalize) +
        k_convolution(sa.lesser, sb.retarded; mode=SelfEnergyMode(), normalize=normalize)
    c_a =
        k_convolution(sa.advanced, sb.lesser; mode=SelfEnergyMode(), normalize=normalize) +
        k_convolution(sa.greater, sb.advanced; mode=SelfEnergyMode(), normalize=normalize)
    return ContourBlock(
        KeldyshContour(), S1; retarded=c_r, advanced=c_a, lesser=c_l, greater=c_g
    )
end

function _k_convolve_block(
    A::ContourBlock{KeldyshContour,S1,KeldyshStorage{T1}},
    B::ContourBlock{KeldyshContour,S2,KeldyshStorage{T2}},
    ::BubbleMode,
    normalize::Bool,
) where {S1<:Statistics,S2<:Statistics,T1<:AbstractArray,T2<:AbstractArray}
    sa, sb = A.storage, B.storage
    # Particle-hole polarization bubble:
    # Π(q; t1, t2) = (1/N_k) Σ_k A(k + q; t1, t2) B(k; t2, t1)
    # Exact Langreth bubble rules (transposing time arguments on B):
    #   Π^< = A^< * (B^>)^T,  Π^> = A^> * (B^<)^T,
    #   Π^R = A^R * (B^<)^T + A^< * (B^A)^T,
    #   Π^A = A^A * (B^<)^T + A^< * (B^R)^T.
    bl_T = _transpose_time(sb.lesser)
    bg_T = _transpose_time(sb.greater)
    br_T = _transpose_time(sb.retarded)
    ba_T = _transpose_time(sb.advanced)
    c_l = k_convolution(sa.lesser, bg_T; mode=BubbleMode(), normalize=normalize)
    c_g = k_convolution(sa.greater, bl_T; mode=BubbleMode(), normalize=normalize)
    c_r =
        k_convolution(sa.retarded, bl_T; mode=BubbleMode(), normalize=normalize) +
        k_convolution(sa.lesser, ba_T; mode=BubbleMode(), normalize=normalize)
    c_a =
        k_convolution(sa.advanced, bl_T; mode=BubbleMode(), normalize=normalize) +
        k_convolution(sa.lesser, br_T; mode=BubbleMode(), normalize=normalize)
    return ContourBlock(
        KeldyshContour(), Boson; retarded=c_r, advanced=c_a, lesser=c_l, greater=c_g
    )
end

function k_convolution(
    A::ContourBlock{KeldyshContour,S1,KeldyshStorage{T1}},
    B::ContourBlock{KeldyshContour,S2,KeldyshStorage{T2}};
    mode::ConvolutionModeArg=SelfEnergyMode(),
    normalize::Bool=true,
) where {S1<:Statistics,S2<:Statistics,T1<:AbstractArray,T2<:AbstractArray}
    return _k_convolve_block(A, B, as_convolution_mode(mode), normalize)
end

function Base.show(io::IO, G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "}(", string(G.contour), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "} on ", string(G.contour))
    if G.storage isa GenericContourStorage
        write(io, "\n  components: ", string(keys(G.storage.data)))
    elseif G.storage.retarded isa AbstractMatrix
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

function Base.isequal(a::ContourGrid, b::ContourGrid)::Bool
    return isequal(a.contour, b.contour) &&
           isequal(a.times, b.times) &&
           isequal(a.taus, b.taus) &&
           isequal(a.dt, b.dt) &&
           isequal(a.dtau, b.dtau)
end
Base.:(==)(a::ContourGrid, b::ContourGrid) = isequal(a, b)
function Base.hash(g::ContourGrid, h::UInt)
    return hash(
        ContourGrid,
        hash(g.dtau, hash(g.dt, hash(g.taus, hash(g.times, hash(g.contour, h))))),
    )
end

function ContourGrid(::Type{C}; kwargs...) where {C<:AbstractContour}
    return ContourGrid(as_contour(C); kwargs...)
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

function ContourGrid(
    c::C; nt::Int, dt::Real, nτ::Int=0, β::B=nothing, t0::Real=zero(dt)
) where {C<:AbstractContour,B<:Union{Nothing,Real}}
    nt >= 1 || throw(ArgumentError("nt must be >= 1, got $nt"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    T = if B === Nothing
        float(promote_type(typeof(dt), typeof(t0)))
    else
        float(promote_type(B, typeof(dt), typeof(t0)))
    end
    h = convert(T, dt)
    t_start = convert(T, t0)
    times = T[t_start + (i - 1) * h for i in 1:nt]
    has_imag = any(b -> is_imaginary(c, b), branches(c))
    if has_imag
        nτ >= 2 || throw(ArgumentError("nτ must be >= 2 for closed [0, β] grid, got $nτ"))
        β_T = if β !== nothing
            convert(T, β)
        elseif hasproperty(c, :β)
            convert(T, getproperty(c, :β))
        else
            throw(
                ArgumentError(
                    "contour $(typeof(c)) has an imaginary branch; pass `β=...` to ContourGrid",
                ),
            )
        end
        β_T > zero(T) || throw(ArgumentError("inverse temperature β must be positive"))
        dtau = β_T / (nτ - 1)
        taus = T[(i - 1) * dtau for i in 1:nτ]
        return ContourGrid{C,T}(c, times, taus, h, dtau)
    end
    return ContourGrid{C,T}(c, times, T[], h, zero(T))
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
function _equilibrium_occupation(
    ::Type{K}, β::Real, ε::Real
) where {K<:Union{Statistics,AbstractFieldKind}}
    kms = kms_statistics(K)
    if kms isa AntiperiodicKMS
        return _equilibrium_occupation(Fermion, β, ε)
    elseif kms isa PeriodicKMS
        return _equilibrium_occupation(Boson, β, ε)
    end
    return throw(
        ArgumentError(
            "thermal_propagator requires PeriodicKMS or AntiperiodicKMS statistics, got $(typeof(kms)) for $K",
        ),
    )
end

@inline function _contour_stats_type(
    ::Type{K}
) where {K<:Union{Statistics,AbstractFieldKind}}
    kms = kms_statistics(K)
    kms isa AntiperiodicKMS && return Fermion
    kms isa PeriodicKMS && return Boson
    return throw(
        ArgumentError(
            "thermal_propagator requires PeriodicKMS or AntiperiodicKMS statistics, got $(typeof(kms)) for $K",
        ),
    )
end

"""
    thermal_propagator(grid::ContourGrid, ::Type{S}; energy, μ=0, β=nothing) -> ContourBlock

Construct the exact non-interacting equilibrium two-time Green's function on `grid` for
field kind `S` and single-particle energy `energy` (relative to `μ`).

Accepts `Boson`, `RealBoson`, `Fermion`, `Majorana`, `Ghost`, or any
[`AbstractFieldKind`](@ref). On [`KonstantinovPerelContour`](@ref), satisfies all exact KMS
boundary conditions to machine precision:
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
) where {T<:Real,S<:Union{Statistics,AbstractFieldKind}}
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
    return ContourBlock(
        grid.contour,
        _contour_stats_type(S);
        retarded=GR,
        advanced=GA,
        lesser=GL,
        greater=GG,
    )
end

function thermal_propagator(
    grid::ContourGrid{KonstantinovPerelContour{B},T},
    ::Type{S};
    energy::Real,
    μ::Real=zero(energy),
) where {B<:Real,T<:Real,S<:Union{Statistics,AbstractFieldKind}}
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
        _contour_stats_type(S);
        retarded=GR,
        advanced=GA,
        lesser=GL,
        greater=GG,
        matsubara=GM,
        right_mixing=Grm,
        left_mixing=Glm,
    )
end

function thermal_propagator(
    grid::ContourGrid{KeldyshContour,T},
    ::Type{RealBoson};
    energy::Real,
    μ::Real=zero(energy),
    β::Real=one(energy),
) where {T<:Real}
    β > zero(β) || throw(ArgumentError("inverse temperature β must be positive"))
    R = promote_type(T, typeof(energy), typeof(μ), typeof(β))
    C = Complex{R}
    ω = convert(R, energy) - convert(R, μ)
    nB = _equilibrium_occupation(Boson, convert(R, β), ω)
    inv_2ω = inv(2 * ω)
    nt = length(grid.times)
    GR = Matrix{C}(undef, nt, nt)
    GA = Matrix{C}(undef, nt, nt)
    GL = Matrix{C}(undef, nt, nt)
    GG = Matrix{C}(undef, nt, nt)
    @inbounds for j in 1:nt, i in 1:nt
        dt_ij = grid.times[i] - grid.times[j]
        em = exp(-im * ω * dt_ij)
        ep = exp(im * ω * dt_ij)
        g_l = (-im * inv_2ω) * (nB * em + (one(R) + nB) * ep)
        g_g = (-im * inv_2ω) * ((one(R) + nB) * em + nB * ep)
        diff = g_g - g_l
        θ_fwd = i > j ? one(R) : (i == j ? R(0.5) : zero(R))
        θ_bwd = j > i ? one(R) : (i == j ? R(0.5) : zero(R))
        GL[i, j] = g_l
        GG[i, j] = g_g
        GR[i, j] = θ_fwd * diff
        GA[i, j] = -θ_bwd * diff
    end
    return ContourBlock(
        grid.contour, Boson; retarded=GR, advanced=GA, lesser=GL, greater=GG
    )
end

function thermal_propagator(
    grid::ContourGrid{KonstantinovPerelContour{B},T},
    ::Type{RealBoson};
    energy::Real,
    μ::Real=zero(energy),
) where {B<:Real,T<:Real}
    R = promote_type(B, T, typeof(energy), typeof(μ))
    C = Complex{R}
    β = convert(R, grid.contour.β)
    ω = convert(R, energy) - convert(R, μ)
    nB = _equilibrium_occupation(Boson, β, ω)
    inv_2ω = inv(2 * ω)
    nt = length(grid.times)
    nτ = length(grid.taus)
    t0 = grid.times[1]

    GR = Matrix{C}(undef, nt, nt)
    GA = Matrix{C}(undef, nt, nt)
    GL = Matrix{C}(undef, nt, nt)
    GG = Matrix{C}(undef, nt, nt)
    @inbounds for j in 1:nt, i in 1:nt
        dt_ij = grid.times[i] - grid.times[j]
        em = exp(-im * ω * dt_ij)
        ep = exp(im * ω * dt_ij)
        g_l = (-im * inv_2ω) * (nB * em + (one(R) + nB) * ep)
        g_g = (-im * inv_2ω) * ((one(R) + nB) * em + nB * ep)
        diff = g_g - g_l
        θ_fwd = i > j ? one(R) : (i == j ? R(0.5) : zero(R))
        θ_bwd = j > i ? one(R) : (i == j ? R(0.5) : zero(R))
        GL[i, j] = g_l
        GG[i, j] = g_g
        GR[i, j] = θ_fwd * diff
        GA[i, j] = -θ_bwd * diff
    end

    GM = Matrix{C}(undef, nτ, nτ)
    @inbounds for j in 1:nτ, i in 1:nτ
        dτ = grid.taus[i] - grid.taus[j]
        if i >= j
            GM[i, j] = complex(-inv_2ω * ((one(R) + nB) * exp(-ω * dτ) + nB * exp(ω * dτ)))
        else
            GM[i, j] = complex(-inv_2ω * (nB * exp(-ω * dτ) + (one(R) + nB) * exp(ω * dτ)))
        end
    end

    Grm = Matrix{C}(undef, nt, nτ)
    Glm = Matrix{C}(undef, nτ, nt)
    @inbounds for k in 1:nτ, i in 1:nt
        t_rel = grid.times[i] - t0
        τ = grid.taus[k]
        em_t = exp(-im * ω * t_rel)
        ep_t = exp(im * ω * t_rel)
        ep_τ = exp(ω * τ)
        em_τ = exp(-ω * τ)
        Grm[i, k] = (-im * inv_2ω) * (nB * em_t * ep_τ + (one(R) + nB) * ep_t * em_τ)
        Glm[k, i] = (-im * inv_2ω) * ((one(R) + nB) * em_τ * ep_t + nB * ep_τ * em_t)
    end

    return ContourBlock(
        grid.contour,
        Boson;
        retarded=GR,
        advanced=GA,
        lesser=GL,
        greater=GG,
        matsubara=GM,
        right_mixing=Grm,
        left_mixing=Glm,
    )
end

function thermal_propagator(grid::ContourGrid, family::FieldFamily; kwargs...)
    if is_bosonic(family) && is_self_conjugate(family)
        return thermal_propagator(grid, RealBoson; kwargs...)
    end
    S = kms_statistics(family) isa AntiperiodicKMS ? Fermion : Boson
    return thermal_propagator(grid, S; kwargs...)
end

#########################
#  Gregory Quadrature Langreth Convolution Slice
#########################

@inline function _gregory_weight_at(i::Int, n::Int, order::Int)::Float64
    n <= 1 && return 0.0
    if n == 2 || order <= 1
        return (i == 1 || i == n) ? 0.5 : 1.0
    elseif n == 3
        return i == 2 ? (4 / 3) : (1 / 3)
    elseif n == 4
        return (i == 1 || i == 4) ? (3 / 8) : (9 / 8)
    elseif order == 2
        if i == 1 || i == n
            return 5 / 12
        elseif i == 2 || i == n - 1
            return 13 / 12
        else
            return 1.0
        end
    elseif n == 5
        if i == 1 || i == 5
            return 3 / 8
        elseif i == 2 || i == 4
            return 7 / 6
        else
            return 11 / 12
        end
    else
        if i == 1 || i == n
            return 3 / 8
        elseif i == 2 || i == n - 1
            return 7 / 6
        elseif i == 3 || i == n - 2
            return 23 / 24
        else
            return 1.0
        end
    end
end

# One-sided causal limits at equal time t_i = t_i± so θ(0) = 1/2 diagonal storage does not
# degrade O(h^4) Gregory quadrature to O(h):
@inline function _retarded_limit(s, i::Int)
    jump = s.greater[i, i] - s.lesser[i, i]
    if isapprox(s.retarded[i, i], 0.5 * jump; rtol=1e-12, atol=1e-12) && !iszero(jump)
        return jump
    end
    return s.retarded[i, i]
end

@inline function _advanced_limit(s, i::Int)
    jump = s.greater[i, i] - s.lesser[i, i]
    if isapprox(s.advanced[i, i], -0.5 * jump; rtol=1e-12, atol=1e-12) && !iszero(jump)
        return -jump
    end
    return s.advanced[i, i]
end

@inline _retarded_val(s, i::Int, j::Int) = i == j ? _retarded_limit(s, i) : s.retarded[i, j]
@inline _advanced_val(s, i::Int, j::Int) = i == j ? _advanced_limit(s, i) : s.advanced[i, j]

"""
    langreth_convolution_slice(A::ContourBlock, B::ContourBlock, grid::ContourGrid, n::Int; order=3, mixing_prefactor=-im)

Evaluate the time slice `C(t_n, t_j)` (`j = 1..n`) of the generalized Langreth contour
convolution `C = A ∘ B` using Gregory quadrature of order `order` (`O(h^4)` for `order=3`),
properly handling one-sided causal limits at equal times and the Matsubara discontinuity
at `τ = τ_k`.

Returns a `NamedTuple` containing:
- `retarded`: `∫_{t_j}^{t_n} ds A^R(t_n, s) B^R(s, t_j)` for `j = 1..n`
- `lesser`: `∫_{t_0}^{t_n} ds A^R(t_n, s) B^<(s, t_j) + ∫_{t_0}^{t_j} ds A^<(t_n, s) B^A(s, t_j)`
  plus `(-i) ∫_0^β dτ A^⌉(t_n, τ) B^⌈(τ, t_j)` on `KonstantinovPerelContour`
- `greater`: analogous greater slice
- `right_mixing` & `left_mixing` (on `KonstantinovPerelContour`).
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

    c_r = zeros(T, n)
    c_l = zeros(T, n)
    c_g = zeros(T, n)

    @inbounds for j in 1:n
        len_r = n - j + 1
        if len_r >= 2
            acc_r = zero(T)
            for idx in 1:len_r
                s = j + idx - 1
                w = _gregory_weight_at(idx, len_r, order)
                acc_r += w * _retarded_val(sa, n, s) * _retarded_val(sb, s, j)
            end
            c_r[j] = dt * acc_r
        end

        acc_l1 = zero(T)
        acc_g1 = zero(T)
        for s in 1:n
            w = _gregory_weight_at(s, n, order)
            ar = _retarded_val(sa, n, s)
            acc_l1 += w * ar * sb.lesser[s, j]
            acc_g1 += w * ar * sb.greater[s, j]
        end

        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            for s in 1:j
                w = _gregory_weight_at(s, j, order)
                ba = _advanced_val(sb, s, j)
                acc_l2 += w * sa.lesser[n, s] * ba
                acc_g2 += w * sa.greater[n, s] * ba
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
    ξ = kms_statistics_sign(S)

    jump_B = sb.matsubara[1, 1] - ξ * sb.matsubara[nτ, 1]
    jump_A = sa.matsubara[1, 1] - ξ * sa.matsubara[nτ, 1]

    c_r = zeros(T, n)
    c_l = zeros(T, n)
    c_g = zeros(T, n)
    c_rm = zeros(T, nτ)
    c_lm = zeros(T, nτ)

    @inbounds for j in 1:n
        len_r = n - j + 1
        if len_r >= 2
            acc_r = zero(T)
            for idx in 1:len_r
                s = j + idx - 1
                w = _gregory_weight_at(idx, len_r, order)
                acc_r += w * _retarded_val(sa, n, s) * _retarded_val(sb, s, j)
            end
            c_r[j] = dt * acc_r
        end

        acc_l1 = zero(T)
        acc_g1 = zero(T)
        for s in 1:n
            w = _gregory_weight_at(s, n, order)
            ar = _retarded_val(sa, n, s)
            acc_l1 += w * ar * sb.lesser[s, j]
            acc_g1 += w * ar * sb.greater[s, j]
        end

        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            for s in 1:j
                w = _gregory_weight_at(s, j, order)
                ba = _advanced_val(sb, s, j)
                acc_l2 += w * sa.lesser[n, s] * ba
                acc_g2 += w * sa.greater[n, s] * ba
            end
        end

        acc_mix = zero(T)
        for k in 1:nτ
            w = _gregory_weight_at(k, nτ, order)
            acc_mix += w * sa.right_mixing[n, k] * sb.left_mixing[k, j]
        end
        mix = mixing_prefactor * dtau * acc_mix

        c_l[j] = dt * (acc_l1 + acc_l2) + mix
        c_g[j] = dt * (acc_g1 + acc_g2) + mix
    end

    @inbounds for k in 1:nτ
        acc_rt = zero(T)
        for s in 1:n
            w = _gregory_weight_at(s, n, order)
            acc_rt += w * _retarded_val(sa, n, s) * sb.right_mixing[s, k]
        end
        acc_m1 = zero(T)
        if k >= 2
            for l in 1:(k - 1)
                w = _gregory_weight_at(l, k, order)
                acc_m1 += w * sa.right_mixing[n, l] * sb.matsubara[l, k]
            end
            acc_m1 +=
                _gregory_weight_at(k, k, order) *
                sa.right_mixing[n, k] *
                (sb.matsubara[k, k] - jump_B)
        end
        acc_m2 = zero(T)
        len2 = nτ - k + 1
        if len2 >= 2
            for idx in 1:len2
                l = k + idx - 1
                w = _gregory_weight_at(idx, len2, order)
                acc_m2 += w * sa.right_mixing[n, l] * sb.matsubara[l, k]
            end
        end
        c_rm[k] = dt * acc_rt + dtau * (acc_m1 + acc_m2)

        acc_lm_rt = zero(T)
        for s in 1:n
            w = _gregory_weight_at(s, n, order)
            acc_lm_rt += w * sa.left_mixing[k, s] * _advanced_val(sb, s, n)
        end
        acc_lm1 = zero(T)
        if k >= 2
            for l in 1:k
                w = _gregory_weight_at(l, k, order)
                acc_lm1 += w * sa.matsubara[k, l] * sb.left_mixing[l, n]
            end
        end
        acc_lm2 = zero(T)
        if len2 >= 2
            acc_lm2 +=
                _gregory_weight_at(1, len2, order) *
                (sa.matsubara[k, k] - jump_A) *
                sb.left_mixing[k, n]
            for idx in 2:len2
                l = k + idx - 1
                w = _gregory_weight_at(idx, len2, order)
                acc_lm2 += w * sa.matsubara[k, l] * sb.left_mixing[l, n]
            end
        end
        c_lm[k] = dt * acc_lm_rt + dtau * (acc_lm1 + acc_lm2)
    end

    return (; retarded=c_r, lesser=c_l, greater=c_g, right_mixing=c_rm, left_mixing=c_lm)
end

function langreth_convolution_full_gregory(
    A::ContourBlock{KeldyshContour,S,<:KeldyshStorage{<:AbstractMatrix}},
    B::ContourBlock{KeldyshContour,S,<:KeldyshStorage{<:AbstractMatrix}},
    grid::ContourGrid{KeldyshContour},
    order::Int,
) where {S<:Statistics}
    sa, sb = A.storage, B.storage
    nt = length(grid.times)
    dt = grid.dt
    T = promote_type(eltype(sa.retarded), eltype(sb.retarded), typeof(dt))

    c_r = zeros(T, nt, nt)
    c_a = zeros(T, nt, nt)
    c_l = zeros(T, nt, nt)
    c_g = zeros(T, nt, nt)

    @inbounds for i in 1:nt, j in 1:nt
        if i >= j
            len_r = i - j + 1
            if len_r >= 2
                acc_r = zero(T)
                for idx in 1:len_r
                    s = j + idx - 1
                    w = _gregory_weight_at(idx, len_r, order)
                    acc_r += w * _retarded_val(sa, i, s) * _retarded_val(sb, s, j)
                end
                c_r[i, j] = dt * acc_r
            end
        end
        if j >= i
            len_a = j - i + 1
            if len_a >= 2
                acc_a = zero(T)
                for idx in 1:len_a
                    s = i + idx - 1
                    w = _gregory_weight_at(idx, len_a, order)
                    acc_a += w * _advanced_val(sa, i, s) * _advanced_val(sb, s, j)
                end
                c_a[i, j] = dt * acc_a
            end
        end

        acc_l1 = zero(T)
        acc_g1 = zero(T)
        if i >= 2
            for s in 1:i
                w = _gregory_weight_at(s, i, order)
                ar = _retarded_val(sa, i, s)
                acc_l1 += w * ar * sb.lesser[s, j]
                acc_g1 += w * ar * sb.greater[s, j]
            end
        end
        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            for s in 1:j
                w = _gregory_weight_at(s, j, order)
                ba = _advanced_val(sb, s, j)
                acc_l2 += w * sa.lesser[i, s] * ba
                acc_g2 += w * sa.greater[i, s] * ba
            end
        end
        c_l[i, j] = dt * (acc_l1 + acc_l2)
        c_g[i, j] = dt * (acc_g1 + acc_g2)
    end

    return ContourBlock(
        KeldyshContour(), S; retarded=c_r, advanced=c_a, lesser=c_l, greater=c_g
    )
end

@inline function matsubara_val_side(m::AbstractMatrix, i::Int, j::Int, jump, i_gt_j::Bool)
    i != j && return @inbounds m[i, j]
    return i_gt_j ? (@inbounds m[i, i]) : (@inbounds m[i, i] - jump)
end

function langreth_convolution_full_gregory(
    A::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage{<:AbstractMatrix}},
    B::ContourBlock{<:KonstantinovPerelContour,S,<:KPStorage{<:AbstractMatrix}},
    grid::ContourGrid{<:KonstantinovPerelContour},
    order::Int,
    mixing_prefactor,
) where {S<:Statistics}
    c = _promote_same_contour(A.contour, B.contour)
    sa, sb = A.storage, B.storage
    nt = length(grid.times)
    nτ = length(grid.taus)
    dt = grid.dt
    dtau = grid.dtau
    ξ = kms_statistics_sign(S)
    T = promote_type(
        eltype(sa.retarded), eltype(sb.retarded), typeof(dt), typeof(mixing_prefactor)
    )

    jump_A = sa.matsubara[1, 1] - ξ * sa.matsubara[nτ, 1]
    jump_B = sb.matsubara[1, 1] - ξ * sb.matsubara[nτ, 1]

    c_r = zeros(T, nt, nt)
    c_a = zeros(T, nt, nt)
    c_l = zeros(T, nt, nt)
    c_g = zeros(T, nt, nt)
    c_m = zeros(T, nτ, nτ)
    c_rm = zeros(T, nt, nτ)
    c_lm = zeros(T, nτ, nt)

    @inbounds for i in 1:nt, j in 1:nt
        if i >= j
            len_r = i - j + 1
            if len_r >= 2
                acc_r = zero(T)
                for idx in 1:len_r
                    s = j + idx - 1
                    w = _gregory_weight_at(idx, len_r, order)
                    acc_r += w * _retarded_val(sa, i, s) * _retarded_val(sb, s, j)
                end
                c_r[i, j] = dt * acc_r
            end
        end
        if j >= i
            len_a = j - i + 1
            if len_a >= 2
                acc_a = zero(T)
                for idx in 1:len_a
                    s = i + idx - 1
                    w = _gregory_weight_at(idx, len_a, order)
                    acc_a += w * _advanced_val(sa, i, s) * _advanced_val(sb, s, j)
                end
                c_a[i, j] = dt * acc_a
            end
        end

        acc_l1 = zero(T)
        acc_g1 = zero(T)
        if i >= 2
            for s in 1:i
                w = _gregory_weight_at(s, i, order)
                ar = _retarded_val(sa, i, s)
                acc_l1 += w * ar * sb.lesser[s, j]
                acc_g1 += w * ar * sb.greater[s, j]
            end
        end
        acc_l2 = zero(T)
        acc_g2 = zero(T)
        if j >= 2
            for s in 1:j
                w = _gregory_weight_at(s, j, order)
                ba = _advanced_val(sb, s, j)
                acc_l2 += w * sa.lesser[i, s] * ba
                acc_g2 += w * sa.greater[i, s] * ba
            end
        end
        acc_mix = zero(T)
        for k in 1:nτ
            w = _gregory_weight_at(k, nτ, order)
            acc_mix += w * sa.right_mixing[i, k] * sb.left_mixing[k, j]
        end
        mix = mixing_prefactor * dtau * acc_mix
        c_l[i, j] = dt * (acc_l1 + acc_l2) + mix
        c_g[i, j] = dt * (acc_g1 + acc_g2) + mix
    end

    @inbounds for i in 1:nt, k in 1:nτ
        acc_rt = zero(T)
        if i >= 2
            for s in 1:i
                w = _gregory_weight_at(s, i, order)
                acc_rt += w * _retarded_val(sa, i, s) * sb.right_mixing[s, k]
            end
        end
        acc_m1 = zero(T)
        if k >= 2
            for l in 1:(k - 1)
                w = _gregory_weight_at(l, k, order)
                acc_m1 += w * sa.right_mixing[i, l] * sb.matsubara[l, k]
            end
            acc_m1 +=
                _gregory_weight_at(k, k, order) *
                sa.right_mixing[i, k] *
                (sb.matsubara[k, k] - jump_B)
        end
        acc_m2 = zero(T)
        len2 = nτ - k + 1
        if len2 >= 2
            for idx in 1:len2
                l = k + idx - 1
                w = _gregory_weight_at(idx, len2, order)
                acc_m2 += w * sa.right_mixing[i, l] * sb.matsubara[l, k]
            end
        end
        c_rm[i, k] = dt * acc_rt + dtau * (acc_m1 + acc_m2)

        acc_lm_rt = zero(T)
        if i >= 2
            for s in 1:i
                w = _gregory_weight_at(s, i, order)
                acc_lm_rt += w * sa.left_mixing[k, s] * _advanced_val(sb, s, i)
            end
        end
        acc_lm1 = zero(T)
        if k >= 2
            for l in 1:k
                w = _gregory_weight_at(l, k, order)
                acc_lm1 += w * sa.matsubara[k, l] * sb.left_mixing[l, i]
            end
        end
        acc_lm2 = zero(T)
        if len2 >= 2
            acc_lm2 +=
                _gregory_weight_at(1, len2, order) *
                (sa.matsubara[k, k] - jump_A) *
                sb.left_mixing[k, i]
            for idx in 2:len2
                l = k + idx - 1
                w = _gregory_weight_at(idx, len2, order)
                acc_lm2 += w * sa.matsubara[k, l] * sb.left_mixing[l, i]
            end
        end
        c_lm[k, i] = dt * acc_lm_rt + dtau * (acc_lm1 + acc_lm2)
    end

    # Matsubara convolution C^M(τ_i, τ_j) = ∫_0^β dτ' A^M(τ_i, τ') B^M(τ', τ_j),
    # split at the discontinuity points min(i, j) and max(i, j) for O(h^4) Gregory accuracy.
    @inbounds for i in 1:nτ, j in 1:nτ
        lo = min(i, j)
        hi = max(i, j)
        acc = zero(T)
        # Segment [1, lo]: l <= i and l <= j => i >= l (A+) and l <= j (B-)
        if lo >= 2
            for idx in 1:lo
                l = idx
                w = _gregory_weight_at(idx, lo, order)
                av = matsubara_val_side(sa.matsubara, i, l, jump_A, true)
                bv = matsubara_val_side(sb.matsubara, l, j, jump_B, false)
                acc += w * av * bv
            end
        end
        # Segment [lo, hi]: between min(i,j) and max(i,j)
        len_mid = hi - lo + 1
        if len_mid >= 2
            a_gt = i >= j
            b_gt = i >= j
            for idx in 1:len_mid
                l = lo + idx - 1
                w = _gregory_weight_at(idx, len_mid, order)
                av = matsubara_val_side(sa.matsubara, i, l, jump_A, a_gt)
                bv = matsubara_val_side(sb.matsubara, l, j, jump_B, b_gt)
                acc += w * av * bv
            end
        end
        # Segment [hi, nτ]: l >= i and l >= j => i <= l (A-) and l >= j (B+)
        len_top = nτ - hi + 1
        if len_top >= 2
            for idx in 1:len_top
                l = hi + idx - 1
                w = _gregory_weight_at(idx, len_top, order)
                av = matsubara_val_side(sa.matsubara, i, l, jump_A, false)
                bv = matsubara_val_side(sb.matsubara, l, j, jump_B, true)
                acc += w * av * bv
            end
        end
        c_m[i, j] = dtau * acc
    end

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

"""
    langreth_convolution(A::ContourBlock, B::ContourBlock; dt, dtau=nothing, mixing_prefactor=-im)
    langreth_convolution(A::ContourBlock, B::ContourBlock, grid::ContourGrid; slice=nothing, order=4, mixing_prefactor=-im)

Compute the generalized Langreth contour convolution ``(A \\circ_{\\mathcal{C}} B)(z, z')``
for two [`ContourBlock`](@ref) Green's functions.

Supports both [`KeldyshContour`](@ref) and [`KonstantinovPerelContour`](@ref). When
`slice::Int` is provided with a [`ContourGrid`](@ref), evaluates only the time slice `n`
using high-order Gregory quadrature (`order` up to 4). Otherwise computes the full contour
block convolution.

See also [`ContourGrid`](@ref), [`ContourBlock`](@ref), [`restrict_contour`](@ref).
"""
function langreth_convolution(
    A::ContourBlock,
    B::ContourBlock,
    grid::ContourGrid;
    slice::Union{Nothing,Int}=nothing,
    order::Int=4,
    mixing_prefactor=-im,
)
    if slice === nothing
        if grid.contour isa KeldyshContour &&
            A.storage isa KeldyshStorage{<:AbstractMatrix} &&
            B.storage isa KeldyshStorage{<:AbstractMatrix}
            return langreth_convolution_full_gregory(A, B, grid, order)
        elseif grid.contour isa KonstantinovPerelContour &&
            A.storage isa KPStorage{<:AbstractMatrix} &&
            B.storage isa KPStorage{<:AbstractMatrix}
            return langreth_convolution_full_gregory(A, B, grid, order, mixing_prefactor)
        end
        return langreth_convolution(
            A, B; dt=grid.dt, dtau=grid.dtau, mixing_prefactor=mixing_prefactor
        )
    end
    return langreth_convolution_slice(
        A, B, grid, slice; order=order, mixing_prefactor=mixing_prefactor
    )
end
