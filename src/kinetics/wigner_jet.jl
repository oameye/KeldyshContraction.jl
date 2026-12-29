# Scalar and Matrix Wigner Phase-Space Jets (`WignerJet{O, V, G, H, Sig}`),
# Minkowski/Euclidean Poisson brackets, Moyal star products (orders 0, 1, 2),
# `hermitian_part`, `keldysh_ansatz`, and scalar/matrix `kadanoff_baym_lhs`.

"""
    WignerJet(value, dX, dp; signature=nothing)
    WignerJet(value; order=Val(0))
    WignerJet(value, dX, dp, d2XX, d2Xp, d2pp; signature=nothing)

Phase-space jet of order `O ∈ {0, 1, 2}` for a scalar or matrix Wigner function `A(X, p)`.

Supports:
- Scalar (`Float64`, `ComplexF64`, `BigFloat`, `ForwardDiff.Dual`, ...) and matrix
  (`Matrix`, `SMatrix`, spin-orbit / multi-band) values with non-commutative `*` and
  `inv(A)` (`inv(A).dX = -A⁻¹ * A.dX * A⁻¹`).
- Optional explicit metric `signature` (`nothing` for canonical Euclidean `(r, p)` / `(t, -ω)`
  pairing, `:minkowski` for `(+1, -1, ..., -1)` on `(T, R...)` vs `(ω, p...)`, or an explicit
  tuple of `±1` signs).
- Orders `O = 0`, `O = 1`, and `O = 2` (with second-order Moyal star product).
"""
struct WignerJet{O,V,G,H,Sig}
    value::V
    dX::G
    dp::G
    d2XX::H
    d2Xp::H
    d2pp::H
    signature::Sig
end

@inline _normalize_signature(::Nothing, ::Val{N}) where {N} = nothing
@inline function _normalize_signature(sig::Symbol, ::Val{N})::NTuple{N,Int8} where {N}
    if sig === :minkowski
        N >= 1 || throw(ArgumentError("Minkowski signature requires dimension >= 1"))
        return ntuple(i -> i == 1 ? Int8(1) : Int8(-1), Val(N))
    elseif sig === :euclidean || sig === :canonical
        return ntuple(_ -> Int8(1), Val(N))
    end
    return throw(
        ArgumentError(
            "unknown WignerJet signature :$sig; expected :minkowski, :euclidean, or a tuple of ±1",
        ),
    )
end
@inline function _normalize_signature(
    sig::NTuple{N,Integer}, ::Val{N}
)::NTuple{N,Int8} where {N}
    out = map(Int8, sig)
    all(s -> s == Int8(1) || s == Int8(-1), out) ||
        throw(ArgumentError("WignerJet signature entries must be ±1"))
    return out
end
@inline function _normalize_signature(sig::Tuple{Vararg{Integer}}, ::Val{N}) where {N}
    throw(
        DimensionMismatch(
            "WignerJet signature length $(length(sig)) does not match gradient dimension $N"
        ),
    )
end
@inline function _normalize_signature(
    sig::AbstractVector{<:Integer}, ::Val{N}
)::NTuple{N,Int8} where {N}
    length(sig) == N || throw(
        DimensionMismatch(
            "WignerJet signature length $(length(sig)) does not match gradient dimension $N",
        ),
    )
    out = ntuple(i -> Int8(sig[i]), Val(N))
    all(s -> s == Int8(1) || s == Int8(-1), out) ||
        throw(ArgumentError("WignerJet signature entries must be ±1"))
    return out
end
@inline _normalize_signature_vec(::Nothing, ::Int) = nothing
@inline function _normalize_signature_vec(sig::Symbol, dim::Int)::Vector{Int8}
    if sig === :minkowski
        dim >= 1 || throw(ArgumentError("Minkowski signature requires dimension >= 1"))
        return Int8[i == 1 ? Int8(1) : Int8(-1) for i in 1:dim]
    elseif sig === :euclidean || sig === :canonical
        return fill(Int8(1), dim)
    end
    return throw(
        ArgumentError(
            "unknown WignerJet signature :$sig; expected :minkowski, :euclidean, or a tuple of ±1",
        ),
    )
end
@inline function _normalize_signature_vec(
    sig::Tuple{Vararg{Integer}}, dim::Int
)::Vector{Int8}
    length(sig) == dim || throw(
        DimensionMismatch(
            "WignerJet signature length $(length(sig)) does not match gradient dimension $dim",
        ),
    )
    out = Int8[Int8(s) for s in sig]
    all(s -> s == Int8(1) || s == Int8(-1), out) ||
        throw(ArgumentError("WignerJet signature entries must be ±1"))
    return out
end
@inline function _normalize_signature_vec(
    sig::AbstractVector{<:Integer}, dim::Int
)::Vector{Int8}
    length(sig) == dim || throw(
        DimensionMismatch(
            "WignerJet signature length $(length(sig)) does not match gradient dimension $dim",
        ),
    )
    out = Int8[Int8(s) for s in sig]
    all(s -> s == Int8(1) || s == Int8(-1), out) ||
        throw(ArgumentError("WignerJet signature entries must be ±1"))
    return out
end
@inline _jet_dim_val(::Number) = Val(1)
@inline _jet_dim_val(::AbstractMatrix) = Val(1)
@inline _jet_dim_val(::NTuple{N,Any}) where {N} = Val(N)

function WignerJet(value::V; order::Val{0}=Val(0)) where {V}
    return WignerJet{0,V,Nothing,Nothing,Nothing}(
        value, nothing, nothing, nothing, nothing, nothing, nothing
    )
end

function WignerJet(
    value::V, dX::G1, dp::G2; signature=nothing
) where {V<:Number,G1<:Number,G2<:Number}
    G = promote_type(G1, G2)
    sig = _normalize_signature(signature, Val(1))
    return WignerJet{1,V,G,Nothing,typeof(sig)}(
        value, convert(G, dX), convert(G, dp), nothing, nothing, nothing, sig
    )
end

function WignerJet(
    value::V, dX::G1, dp::G2; signature=nothing
) where {V<:AbstractMatrix,G1<:AbstractMatrix,G2<:AbstractMatrix}
    size(value) == size(dX) == size(dp) ||
        throw(DimensionMismatch("matrix WignerJet value and derivative sizes must match"))
    T = promote_type(eltype(G1), eltype(G2))
    G = Matrix{T}
    sig = _normalize_signature(signature, Val(1))
    return WignerJet{1,V,G,Nothing,typeof(sig)}(
        value, G(dX), G(dp), nothing, nothing, nothing, sig
    )
end

@inline tuple_promoted_eltype(::Tuple{}) = Union{}
@inline tuple_promoted_eltype(::Tuple{T}) where {T} = T
@inline function tuple_promoted_eltype(t::Tuple)
    return promote_type(typeof(first(t)), tuple_promoted_eltype(Base.tail(t)))
end

@inline tuple_promoted_matrix_eltype(::Tuple{}) = Union{}
@inline tuple_promoted_matrix_eltype(t::Tuple{AbstractMatrix}) = eltype(first(t))
@inline function tuple_promoted_matrix_eltype(t::Tuple)
    return promote_type(eltype(first(t)), tuple_promoted_matrix_eltype(Base.tail(t)))
end

function WignerJet(
    value::V, dX::NTuple{N,Number}, dp::NTuple{N,Number}; signature=nothing
) where {V<:Number,N}
    N == 0 && throw(ArgumentError("phase-space gradient tuple must be non-empty"))
    T = promote_type(tuple_promoted_eltype(dX), tuple_promoted_eltype(dp))
    sig = _normalize_signature(signature, Val(N))
    return WignerJet{1,V,NTuple{N,T},Nothing,typeof(sig)}(
        value,
        ntuple(i -> convert(T, dX[i]), Val(N)),
        ntuple(i -> convert(T, dp[i]), Val(N)),
        nothing,
        nothing,
        nothing,
        sig,
    )
end
function WignerJet(
    value::V, dX::Tuple{Vararg{Number}}, dp::Tuple{Vararg{Number}}; signature=nothing
) where {V<:Number}
    return throw(
        DimensionMismatch(
            "phase-space gradient tuple lengths must match: $(length(dX)) != $(length(dp))"
        ),
    )
end

function WignerJet(
    value::V, dX::NTuple{N,AbstractMatrix}, dp::NTuple{N,AbstractMatrix}; signature=nothing
) where {V<:AbstractMatrix,N}
    N == 0 && throw(ArgumentError("phase-space gradient tuple must be non-empty"))
    T = promote_type(tuple_promoted_matrix_eltype(dX), tuple_promoted_matrix_eltype(dp))
    sig = _normalize_signature(signature, Val(N))
    return WignerJet{1,V,NTuple{N,Matrix{T}},Nothing,typeof(sig)}(
        value,
        ntuple(i -> Matrix{T}(dX[i]), Val(N)),
        ntuple(i -> Matrix{T}(dp[i]), Val(N)),
        nothing,
        nothing,
        nothing,
        sig,
    )
end
function WignerJet(
    value::V,
    dX::Tuple{Vararg{AbstractMatrix}},
    dp::Tuple{Vararg{AbstractMatrix}};
    signature=nothing,
) where {V<:AbstractMatrix}
    return throw(
        DimensionMismatch(
            "phase-space gradient tuple lengths must match: $(length(dX)) != $(length(dp))"
        ),
    )
end

function WignerJet(
    value::V, dX::AbstractVector{T1}, dp::AbstractVector{T2}; signature=nothing
) where {V,T1,T2}
    length(dX) == length(dp) || throw(
        DimensionMismatch(
            "phase-space gradient lengths must match: $(length(dX)) != $(length(dp))"
        ),
    )
    isempty(dX) && throw(ArgumentError("phase-space gradient vector must be non-empty"))
    T = promote_type(T1, T2)
    sig = _normalize_signature_vec(signature, length(dX))
    return WignerJet{1,V,Vector{T},Nothing,typeof(sig)}(
        value, Vector{T}(dX), Vector{T}(dp), nothing, nothing, nothing, sig
    )
end

function WignerJet(
    value::V, dX::G1, dp::G2, d2XX::H1, d2Xp::H2, d2pp::H3; signature=nothing
) where {V,G1,G2,H1,H2,H3}
    G = promote_type(G1, G2)
    H = promote_type(H1, H2, H3)
    sig = if dX isa AbstractVector
        _normalize_signature_vec(signature, length(dX))
    else
        _normalize_signature(signature, _jet_dim_val(dX))
    end
    return WignerJet{2,V,G,H,typeof(sig)}(
        value,
        convert(G, dX),
        convert(G, dp),
        convert(H, d2XX),
        convert(H, d2Xp),
        convert(H, d2pp),
        sig,
    )
end

function Base.isequal(a::WignerJet{O1}, b::WignerJet{O2})::Bool where {O1,O2}
    return O1 == O2 &&
           isequal(a.value, b.value) &&
           isequal(a.dX, b.dX) &&
           isequal(a.dp, b.dp) &&
           isequal(a.d2XX, b.d2XX) &&
           isequal(a.d2Xp, b.d2Xp) &&
           isequal(a.d2pp, b.d2pp) &&
           isequal(a.signature, b.signature)
end
Base.:(==)(a::WignerJet, b::WignerJet) = isequal(a, b)
function Base.hash(j::WignerJet{O}, h::UInt) where {O}
    return hash(
        WignerJet, hash((O, j.value, j.dX, j.dp, j.d2XX, j.d2Xp, j.d2pp, j.signature), h)
    )
end

#########################
#  Internal Elementwise & Matrix-Safe Helpers
#########################

@inline _jet_neg(::Nothing) = nothing
@inline _jet_neg(x::Number) = -x
@inline _jet_neg(x::AbstractMatrix{<:Number}) = -x
@inline _jet_neg(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_neg, x)
@inline _jet_neg(x::Tuple) = map(_jet_neg, x)
@inline _jet_neg(x::AbstractVector) = map(_jet_neg, x)

@inline _jet_add(::Nothing, ::Nothing) = nothing
@inline _jet_add(a::Number, b::Number) = a + b
@inline _jet_add(a::AbstractMatrix{<:Number}, b::AbstractMatrix{<:Number}) = a + b
@inline _jet_add(a::AbstractMatrix{<:AbstractMatrix}, b::AbstractMatrix{<:AbstractMatrix}) =
    map(_jet_add, a, b)
@inline _jet_add(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N} = map(_jet_add, a, b)
@inline function _jet_add(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
end
@inline function _jet_add(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
    return map(_jet_add, a, b)
end

@inline _jet_sub(::Nothing, ::Nothing) = nothing
@inline _jet_sub(a::Number, b::Number) = a - b
@inline _jet_sub(a::AbstractMatrix{<:Number}, b::AbstractMatrix{<:Number}) = a - b
@inline _jet_sub(a::AbstractMatrix{<:AbstractMatrix}, b::AbstractMatrix{<:AbstractMatrix}) =
    map(_jet_sub, a, b)
@inline _jet_sub(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N} = map(_jet_sub, a, b)
@inline function _jet_sub(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
end
@inline function _jet_sub(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
    return map(_jet_sub, a, b)
end

@inline _jet_lmul(_c, ::Nothing) = nothing
@inline _jet_lmul(c, x::Number) = c * x
@inline _jet_lmul(c, x::AbstractMatrix{<:Number}) = c * x
@inline _jet_lmul(c, x::AbstractMatrix{<:AbstractMatrix}) = map(v -> _jet_lmul(c, v), x)
@inline _jet_lmul(c, x::Tuple) = map(v -> _jet_lmul(c, v), x)
@inline _jet_lmul(c, x::AbstractVector) = map(v -> _jet_lmul(c, v), x)

@inline _jet_rmul(::Nothing, _c) = nothing
@inline _jet_rmul(x::Number, c) = x * c
@inline _jet_rmul(x::AbstractMatrix{<:Number}, c) = x * c
@inline _jet_rmul(x::AbstractMatrix{<:AbstractMatrix}, c) = map(v -> _jet_rmul(v, c), x)
@inline _jet_rmul(x::Tuple, c) = map(v -> _jet_rmul(v, c), x)
@inline _jet_rmul(x::AbstractVector, c) = map(v -> _jet_rmul(v, c), x)

@inline _jet_sandwich(_L, ::Nothing, _R) = nothing
@inline _jet_sandwich(L, x::Number, R) = L * x * R
@inline _jet_sandwich(L, x::AbstractMatrix{<:Number}, R) = L * x * R
@inline _jet_sandwich(L, x::AbstractMatrix{<:AbstractMatrix}, R) =
    map(v -> _jet_sandwich(L, v, R), x)
@inline _jet_sandwich(L, x::Tuple, R) = map(v -> _jet_sandwich(L, v, R), x)
@inline _jet_sandwich(L, x::AbstractVector, R) = map(v -> _jet_sandwich(L, v, R), x)

@inline _jet_div(::Nothing, _c) = nothing
@inline _jet_div(x::Number, c::Number) = x / c
@inline _jet_div(x::AbstractMatrix{<:Number}, c::Number) = x / c
@inline _jet_div(x::AbstractMatrix{<:AbstractMatrix}, c::Number) =
    map(v -> _jet_div(v, c), x)
@inline _jet_div(x::Tuple, c::Number) = map(v -> _jet_div(v, c), x)
@inline _jet_div(x::AbstractVector, c::Number) = map(v -> _jet_div(v, c), x)

@inline _jet_zero(::Nothing) = nothing
@inline _jet_zero(x::Number) = zero(x)
@inline _jet_zero(x::AbstractMatrix{<:Number}) = zero(x)
@inline _jet_zero(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_zero, x)
@inline _jet_zero(x::Tuple) = map(_jet_zero, x)
@inline _jet_zero(x::AbstractVector) = map(_jet_zero, x)

@inline _jet_real(::Nothing) = nothing
@inline _jet_real(x::Number) = real(x)
@inline _jet_real(x::AbstractMatrix{<:Number}) = real(x)
@inline _jet_real(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_real, x)
@inline _jet_real(x::Tuple) = map(_jet_real, x)
@inline _jet_real(x::AbstractVector) = map(_jet_real, x)

@inline _jet_imag(::Nothing) = nothing
@inline _jet_imag(x::Number) = imag(x)
@inline _jet_imag(x::AbstractMatrix{<:Number}) = imag(x)
@inline _jet_imag(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_imag, x)
@inline _jet_imag(x::Tuple) = map(_jet_imag, x)
@inline _jet_imag(x::AbstractVector) = map(_jet_imag, x)

@inline _jet_conj(::Nothing) = nothing
@inline _jet_conj(x::Number) = conj(x)
@inline _jet_conj(x::AbstractMatrix{<:Number}) = conj(x)
@inline _jet_conj(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_conj, x)
@inline _jet_conj(x::Tuple) = map(_jet_conj, x)
@inline _jet_conj(x::AbstractVector) = map(_jet_conj, x)

@inline _jet_adjoint(::Nothing) = nothing
@inline _jet_adjoint(x::Number) = conj(x)
@inline _jet_adjoint(x::AbstractMatrix{<:Number}) = Matrix(x')
@inline _jet_adjoint(x::AbstractMatrix{<:AbstractMatrix}) = map(_jet_adjoint, x)
@inline _jet_adjoint(x::Tuple) = map(_jet_adjoint, x)
@inline _jet_adjoint(x::AbstractVector) = map(_jet_adjoint, x)

@inline _jet_isapprox(::Nothing, ::Nothing; kwargs...) = true
@inline _jet_isapprox(a::Number, b::Number; kwargs...) = isapprox(a, b; kwargs...)
@inline function _jet_isapprox(
    a::AbstractMatrix{<:Number}, b::AbstractMatrix{<:Number}; kwargs...
)
    return isapprox(a, b; kwargs...)
end
@inline function _jet_isapprox(
    a::AbstractMatrix{<:AbstractMatrix}, b::AbstractMatrix{<:AbstractMatrix}; kwargs...
)
    size(a) == size(b) || return false
    return all(i -> _jet_isapprox(a[i], b[i]; kwargs...), eachindex(a))
end
@inline function _jet_isapprox(a::Tuple, b::Tuple; kwargs...)
    length(a) == length(b) || return false
    return all(i -> _jet_isapprox(a[i], b[i]; kwargs...), eachindex(a))
end
@inline function _jet_isapprox(a::AbstractVector, b::AbstractVector; kwargs...)
    length(a) == length(b) || return false
    return all(i -> _jet_isapprox(a[i], b[i]; kwargs...), eachindex(a))
end

@inline function _merge_signatures(::Nothing, ::Nothing)
    return nothing
end
@inline _merge_signatures(::Nothing, b) = b
@inline _merge_signatures(a, ::Nothing) = a
@inline function _merge_signatures(a::NTuple{N,Int8}, b::NTuple{N,Int8}) where {N}
    a == b || throw(ArgumentError("WignerJet signatures do not match: $a != $b"))
    return a
end
@inline function _merge_signatures(a::AbstractVector{Int8}, b::AbstractVector{Int8})
    a == b || throw(ArgumentError("WignerJet signatures do not match: $a != $b"))
    return a
end
@inline function _merge_signatures(a, b)
    a == b && return a
    throw(ArgumentError("WignerJet signatures do not match: $a != $b"))
end

@inline function _rebuild_jet(::Val{O}, val, dX, dp, d2XX, d2Xp, d2pp, sig) where {O}
    return WignerJet{O,typeof(val),typeof(dX),typeof(d2XX),typeof(sig)}(
        val, dX, dp, d2XX, d2Xp, d2pp, sig
    )
end

#########################
#  Full Scalar & Matrix Jet Arithmetic
#########################

function _truncate_jet(j::WignerJet{O}, ::Val{M}) where {O,M}
    O == M && return j
    M == 0 && return WignerJet{0,typeof(j.value),Nothing,Nothing,typeof(j.signature)}(
        j.value, nothing, nothing, nothing, nothing, nothing, j.signature
    )
    M == 1 && return WignerJet{1,typeof(j.value),typeof(j.dX),Nothing,typeof(j.signature)}(
        j.value, j.dX, j.dp, nothing, nothing, nothing, j.signature
    )
    return throw(ArgumentError("cannot truncate WignerJet{$O} to order $M"))
end

function Base.:+(a::WignerJet{O1}, b::WignerJet{O2}) where {O1,O2}
    M = min(O1, O2)
    return _truncate_jet(a, Val(M)) + _truncate_jet(b, Val(M))
end
function Base.:-(a::WignerJet{O1}, b::WignerJet{O2}) where {O1,O2}
    M = min(O1, O2)
    return _truncate_jet(a, Val(M)) - _truncate_jet(b, Val(M))
end
function Base.:*(a::WignerJet{O1}, b::WignerJet{O2}) where {O1,O2}
    M = min(O1, O2)
    return _truncate_jet(a, Val(M)) * _truncate_jet(b, Val(M))
end

Base.:+(j::WignerJet) = j
function Base.:-(j::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        -j.value,
        _jet_neg(j.dX),
        _jet_neg(j.dp),
        _jet_neg(j.d2XX),
        _jet_neg(j.d2Xp),
        _jet_neg(j.d2pp),
        j.signature,
    )
end
function Base.zero(j::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        zero(j.value),
        _jet_zero(j.dX),
        _jet_zero(j.dp),
        _jet_zero(j.d2XX),
        _jet_zero(j.d2Xp),
        _jet_zero(j.d2pp),
        j.signature,
    )
end
function Base.one(j::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        one(j.value),
        _jet_zero(j.dX),
        _jet_zero(j.dp),
        _jet_zero(j.d2XX),
        _jet_zero(j.d2Xp),
        _jet_zero(j.d2pp),
        j.signature,
    )
end

function Base.isapprox(a::WignerJet{O}, b::WignerJet{O}; kwargs...) where {O}
    a.signature == b.signature || return false
    return isapprox(a.value, b.value; kwargs...) &&
           _jet_isapprox(a.dX, b.dX; kwargs...) &&
           _jet_isapprox(a.dp, b.dp; kwargs...) &&
           _jet_isapprox(a.d2XX, b.d2XX; kwargs...) &&
           _jet_isapprox(a.d2Xp, b.d2Xp; kwargs...) &&
           _jet_isapprox(a.d2pp, b.d2pp; kwargs...)
end

function Base.:+(a::WignerJet{O}, b::WignerJet{O}) where {O}
    sig = _merge_signatures(a.signature, b.signature)
    return _rebuild_jet(
        Val(O),
        a.value + b.value,
        _jet_add(a.dX, b.dX),
        _jet_add(a.dp, b.dp),
        _jet_add(a.d2XX, b.d2XX),
        _jet_add(a.d2Xp, b.d2Xp),
        _jet_add(a.d2pp, b.d2pp),
        sig,
    )
end

function Base.:-(a::WignerJet{O}, b::WignerJet{O}) where {O}
    sig = _merge_signatures(a.signature, b.signature)
    return _rebuild_jet(
        Val(O),
        a.value - b.value,
        _jet_sub(a.dX, b.dX),
        _jet_sub(a.dp, b.dp),
        _jet_sub(a.d2XX, b.d2XX),
        _jet_sub(a.d2Xp, b.d2Xp),
        _jet_sub(a.d2pp, b.d2pp),
        sig,
    )
end

@inline _add_scalar_val(v::Number, c::Number) = v + c
@inline _add_scalar_val(v::AbstractMatrix, c::Number) = v + c * LinearAlgebra.I
@inline _sub_scalar_val(v::Number, c::Number) = v - c
@inline _sub_scalar_val(v::AbstractMatrix, c::Number) = v - c * LinearAlgebra.I
@inline _rsub_scalar_val(c::Number, v::Number) = c - v
@inline _rsub_scalar_val(c::Number, v::AbstractMatrix) = c * LinearAlgebra.I - v

function Base.:+(a::WignerJet{O}, c::Number) where {O}
    return _rebuild_jet(
        Val(O), _add_scalar_val(a.value, c), a.dX, a.dp, a.d2XX, a.d2Xp, a.d2pp, a.signature
    )
end
Base.:+(c::Number, a::WignerJet) = a + c
function Base.:-(a::WignerJet{O}, c::Number) where {O}
    return _rebuild_jet(
        Val(O), _sub_scalar_val(a.value, c), a.dX, a.dp, a.d2XX, a.d2Xp, a.d2pp, a.signature
    )
end
function Base.:-(c::Number, a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        _rsub_scalar_val(c, a.value),
        _jet_neg(a.dX),
        _jet_neg(a.dp),
        _jet_neg(a.d2XX),
        _jet_neg(a.d2Xp),
        _jet_neg(a.d2pp),
        a.signature,
    )
end

# Non-commutative scalar & matrix product: d(A*B) = A * dB + dA * B
function Base.:*(a::WignerJet{0}, b::WignerJet{0})
    return WignerJet(a.value * b.value; order=Val(0))
end
function Base.:*(a::WignerJet{1}, b::WignerJet{1})
    sig = _merge_signatures(a.signature, b.signature)
    return _rebuild_jet(
        Val(1),
        a.value * b.value,
        _jet_add(_jet_lmul(a.value, b.dX), _jet_rmul(a.dX, b.value)),
        _jet_add(_jet_lmul(a.value, b.dp), _jet_rmul(a.dp, b.value)),
        nothing,
        nothing,
        nothing,
        sig,
    )
end
@inline _jet_outer_prod(a::Union{Number,AbstractMatrix}, b::Union{Number,AbstractMatrix}) =
    a * b
function _jet_outer_prod(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N}
    return [a[i] * b[j] for i in 1:N, j in 1:N]
end
function _jet_outer_prod(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || throw(DimensionMismatch("gradient lengths must match"))
    return [a[i] * b[j] for i in eachindex(a), j in eachindex(b)]
end

# Transposed outer product: entry (μ, ν) is a[ν] * b[μ] (needed for mixed ∂_{X_μ} ∂_{p_ν} product rule).
@inline _jet_outer_prod_T(
    a::Union{Number,AbstractMatrix}, b::Union{Number,AbstractMatrix}
) = a * b
function _jet_outer_prod_T(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N}
    return [a[j] * b[i] for i in 1:N, j in 1:N]
end
function _jet_outer_prod_T(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || throw(DimensionMismatch("gradient lengths must match"))
    return [a[j] * b[i] for i in eachindex(a), j in eachindex(b)]
end

@inline function _hess_prod_sym(
    av, bH::AbstractMatrix, aH::AbstractMatrix, bv, ad::NTuple{N,Any}, bd::NTuple{N,Any}
) where {N}
    return [
        av * bH[i, j] + aH[i, j] * bv + ad[i] * bd[j] + ad[j] * bd[i] for i in 1:N, j in 1:N
    ]
end
@inline function _hess_prod_sym(
    av, bH::AbstractMatrix, aH::AbstractMatrix, bv, ad::AbstractVector, bd::AbstractVector
)
    n = length(ad)
    n == length(bd) || throw(DimensionMismatch("gradient lengths must match"))
    return [
        av * bH[i, j] + aH[i, j] * bv + ad[i] * bd[j] + ad[j] * bd[i] for i in 1:n, j in 1:n
    ]
end
@inline function _hess_prod_sym(av, bH, aH, bv, ad, bd)
    op = _jet_outer_prod(ad, bd)
    op_sym = if op isa AbstractMatrix && !(ad isa AbstractMatrix)
        _jet_add(op, permutedims(op))
    else
        _jet_lmul(2, op)
    end
    return _jet_add(_jet_add(_jet_lmul(av, bH), _jet_rmul(aH, bv)), op_sym)
end

@inline function _hess_prod_mixed(
    av,
    bH::AbstractMatrix,
    aH::AbstractMatrix,
    bv,
    adX::NTuple{N,Any},
    bdp::NTuple{N,Any},
    adp::NTuple{N,Any},
    bdX::NTuple{N,Any},
) where {N}
    return [
        av * bH[i, j] + aH[i, j] * bv + adX[i] * bdp[j] + adp[j] * bdX[i] for
        i in 1:N, j in 1:N
    ]
end
@inline function _hess_prod_mixed(
    av,
    bH::AbstractMatrix,
    aH::AbstractMatrix,
    bv,
    adX::AbstractVector,
    bdp::AbstractVector,
    adp::AbstractVector,
    bdX::AbstractVector,
)
    n = length(adX)
    n == length(bdp) && n == length(adp) && n == length(bdX) ||
        throw(DimensionMismatch("gradient lengths must match"))
    return [
        av * bH[i, j] + aH[i, j] * bv + adX[i] * bdp[j] + adp[j] * bdX[i] for
        i in 1:n, j in 1:n
    ]
end
@inline function _hess_prod_mixed(av, bH, aH, bv, adX, bdp, adp, bdX)
    return _jet_add(
        _jet_add(_jet_lmul(av, bH), _jet_rmul(aH, bv)),
        _jet_add(_jet_outer_prod(adX, bdp), _jet_outer_prod_T(adp, bdX)),
    )
end

function Base.:*(a::WignerJet{2}, b::WignerJet{2})
    sig = _merge_signatures(a.signature, b.signature)
    dX = _jet_add(_jet_lmul(a.value, b.dX), _jet_rmul(a.dX, b.value))
    dp = _jet_add(_jet_lmul(a.value, b.dp), _jet_rmul(a.dp, b.value))
    # Exact 2nd-order product rule for 1D and multi-D scalar/matrix jets:
    # ∂_μ ∂_ν (A B) = A (∂_μ ∂_ν B) + (∂_μ ∂_ν A) B + (∂_μ A)(∂_ν B) + (∂_ν A)(∂_μ B)
    d2XX = _hess_prod_sym(a.value, b.d2XX, a.d2XX, b.value, a.dX, b.dX)
    d2Xp = _hess_prod_mixed(a.value, b.d2Xp, a.d2Xp, b.value, a.dX, b.dp, a.dp, b.dX)
    d2pp = _hess_prod_sym(a.value, b.d2pp, a.d2pp, b.value, a.dp, b.dp)
    return _rebuild_jet(Val(2), a.value * b.value, dX, dp, d2XX, d2Xp, d2pp, sig)
end

function Base.:*(c::Number, a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        c * a.value,
        _jet_lmul(c, a.dX),
        _jet_lmul(c, a.dp),
        _jet_lmul(c, a.d2XX),
        _jet_lmul(c, a.d2Xp),
        _jet_lmul(c, a.d2pp),
        a.signature,
    )
end
function Base.:*(a::WignerJet{O}, c::Number) where {O}
    return _rebuild_jet(
        Val(O),
        a.value * c,
        _jet_rmul(a.dX, c),
        _jet_rmul(a.dp, c),
        _jet_rmul(a.d2XX, c),
        _jet_rmul(a.d2Xp, c),
        _jet_rmul(a.d2pp, c),
        a.signature,
    )
end

# Non-commutative matrix-safe inverse: d(A⁻¹) = -A⁻¹ * dA * A⁻¹
function Base.inv(a::WignerJet{0})
    return WignerJet(inv(a.value); order=Val(0))
end
function Base.inv(a::WignerJet{1})
    iv = inv(a.value)
    neg_iv = -iv
    return _rebuild_jet(
        Val(1),
        iv,
        _jet_sandwich(neg_iv, a.dX, iv),
        _jet_sandwich(neg_iv, a.dp, iv),
        nothing,
        nothing,
        nothing,
        a.signature,
    )
end
@inline function _hess_inv_sym(
    neg_iv, aH::AbstractMatrix, iv, d_inv::NTuple{N,Any}, a_d_iv::NTuple{N,Any}
) where {N}
    return [
        neg_iv * aH[i, j] * iv - (d_inv[i] * a_d_iv[j] + d_inv[j] * a_d_iv[i]) for
        i in 1:N, j in 1:N
    ]
end
@inline function _hess_inv_sym(
    neg_iv, aH::AbstractMatrix, iv, d_inv::AbstractVector, a_d_iv::AbstractVector
)
    n = length(d_inv)
    return [
        neg_iv * aH[i, j] * iv - (d_inv[i] * a_d_iv[j] + d_inv[j] * a_d_iv[i]) for
        i in 1:n, j in 1:n
    ]
end
@inline function _hess_inv_sym(neg_iv, aH, iv, d_inv, a_d_iv)
    t = _jet_outer_prod(d_inv, a_d_iv)
    t_sym = if t isa AbstractMatrix && !(d_inv isa AbstractMatrix)
        _jet_add(t, permutedims(t))
    else
        _jet_lmul(2, t)
    end
    return _jet_sub(_jet_sandwich(neg_iv, aH, iv), t_sym)
end

@inline function _hess_inv_mixed(
    neg_iv,
    aH::AbstractMatrix,
    iv,
    dX_inv::NTuple{N,Any},
    a_dp_iv::NTuple{N,Any},
    dp_inv::NTuple{N,Any},
    a_dX_iv::NTuple{N,Any},
) where {N}
    return [
        neg_iv * aH[i, j] * iv - (dX_inv[i] * a_dp_iv[j] + dp_inv[j] * a_dX_iv[i]) for
        i in 1:N, j in 1:N
    ]
end
@inline function _hess_inv_mixed(
    neg_iv,
    aH::AbstractMatrix,
    iv,
    dX_inv::AbstractVector,
    a_dp_iv::AbstractVector,
    dp_inv::AbstractVector,
    a_dX_iv::AbstractVector,
)
    n = length(dX_inv)
    return [
        neg_iv * aH[i, j] * iv - (dX_inv[i] * a_dp_iv[j] + dp_inv[j] * a_dX_iv[i]) for
        i in 1:n, j in 1:n
    ]
end
@inline function _hess_inv_mixed(neg_iv, aH, iv, dX_inv, a_dp_iv, dp_inv, a_dX_iv)
    return _jet_sub(
        _jet_sandwich(neg_iv, aH, iv),
        _jet_add(_jet_outer_prod(dX_inv, a_dp_iv), _jet_outer_prod_T(dp_inv, a_dX_iv)),
    )
end

function Base.inv(a::WignerJet{2})
    iv = inv(a.value)
    neg_iv = -iv
    dX_inv = _jet_sandwich(neg_iv, a.dX, iv)
    dp_inv = _jet_sandwich(neg_iv, a.dp, iv)
    # Exact 2nd derivative of A⁻¹ (matrix-safe):
    # ∂_μ ∂_ν (A⁻¹) = -A⁻¹ (∂_μ ∂_ν A) A⁻¹ - (∂_μ A⁻¹)(∂_ν A) A⁻¹ - (∂_ν A⁻¹)(∂_μ A) A⁻¹
    a_dX_iv = _jet_rmul(a.dX, iv)
    a_dp_iv = _jet_rmul(a.dp, iv)
    d2XX = _hess_inv_sym(neg_iv, a.d2XX, iv, dX_inv, a_dX_iv)
    d2Xp = _hess_inv_mixed(neg_iv, a.d2Xp, iv, dX_inv, a_dp_iv, dp_inv, a_dX_iv)
    d2pp = _hess_inv_sym(neg_iv, a.d2pp, iv, dp_inv, a_dp_iv)
    return _rebuild_jet(Val(2), iv, dX_inv, dp_inv, d2XX, d2Xp, d2pp, a.signature)
end

function Base.:/(a::WignerJet{O}, c::Number) where {O}
    return _rebuild_jet(
        Val(O),
        a.value / c,
        _jet_div(a.dX, c),
        _jet_div(a.dp, c),
        _jet_div(a.d2XX, c),
        _jet_div(a.d2Xp, c),
        _jet_div(a.d2pp, c),
        a.signature,
    )
end
Base.:/(c::Number, a::WignerJet) = c * inv(a)
Base.:/(a::WignerJet, b::WignerJet) = a * inv(b)
function Base.abs2(a::WignerJet)
    return a.value isa AbstractMatrix ? hermitian_part(a * a') : real(a * conj(a))
end
function Base.:^(a::WignerJet, n::Integer)
    n < 0 && return inv(a)^(-n)
    # Promote to the product type (`one(a) * a`) so n == 0, n == 1, and n >= 2 all
    # share one concrete WignerJet return type.
    acc = one(a) * one(a)
    n == 0 && return acc
    base = one(a) * a
    acc = base
    for _ in 2:n
        acc = acc * base
    end
    return acc
end

function Base.real(a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        real(a.value),
        _jet_real(a.dX),
        _jet_real(a.dp),
        _jet_real(a.d2XX),
        _jet_real(a.d2Xp),
        _jet_real(a.d2pp),
        a.signature,
    )
end
function Base.imag(a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        imag(a.value),
        _jet_imag(a.dX),
        _jet_imag(a.dp),
        _jet_imag(a.d2XX),
        _jet_imag(a.d2Xp),
        _jet_imag(a.d2pp),
        a.signature,
    )
end
function Base.conj(a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        conj(a.value),
        _jet_conj(a.dX),
        _jet_conj(a.dp),
        _jet_conj(a.d2XX),
        _jet_conj(a.d2Xp),
        _jet_conj(a.d2pp),
        a.signature,
    )
end
function Base.adjoint(a::WignerJet{O}) where {O}
    return _rebuild_jet(
        Val(O),
        _jet_adjoint(a.value),
        _jet_adjoint(a.dX),
        _jet_adjoint(a.dp),
        _jet_adjoint(a.d2XX),
        _jet_adjoint(a.d2Xp),
        _jet_adjoint(a.d2pp),
        a.signature,
    )
end

"""
    hermitian_part(X)

Return the Hermitian part `(X + X') / 2` of a scalar, matrix, or [`WignerJet`](@ref).

For scalars this equals `real(X)`; for matrices (such as spin-orbit or multi-band Green's
functions and self-energies) it preserves complex off-diagonal Hermitian structure (e.g.
`σ_y`) where `real(X)` would silently drop imaginary entries.
"""
hermitian_part(X::Number) = real(X)
hermitian_part(X::AbstractMatrix) = (X + X') / 2
hermitian_part(X::WignerJet) = (X + X') / 2

"""
    keldysh_ansatz(G_R, F; order=Val(0), signature=nothing)

Construct the matrix-safe Keldysh Green's function ansatz `G^K = G^R * F - F * (G^R)'`
(or `G^R ⋆ F - F ⋆ (G^R)'` at `order=Val(1)` for `WignerJet`s).

For scalars with real distribution `F` and spectral function `A = -2 Im G^R = i(G^R - G^A)`,
this reduces identically to `G^K = -i F A`.
"""
keldysh_ansatz(G_R, F) = G_R * F - F * G_R'
function keldysh_ansatz(G_R::WignerJet, F::WignerJet; order::Val=Val(0), signature=nothing)
    if order === Val(0)
        return G_R * F - F * G_R'
    end
    return moyal_star(G_R, F; order=order, signature=signature) -
           moyal_star(F, G_R'; order=order, signature=signature)
end

#########################
#  Poisson Bracket, Moyal Star (Orders 0, 1, 2) & Kadanoff-Baym LHS
#########################

@inline _wigner_dot(a::Number, b::Number) = a * b
@inline _wigner_dot(a::AbstractMatrix, b::AbstractMatrix) = a * b
@inline function _wigner_dot(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N}
    N > 0 || throw(ArgumentError("phase-space gradient tuple must be non-empty"))
    acc = a[1] * b[1]
    for i in 2:N
        acc = acc + a[i] * b[i]
    end
    return acc
end
@inline function _wigner_dot(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "phase-space gradient tuple lengths must match: $(length(a)) != $(length(b))"
        ),
    )
end
@inline function _wigner_dot(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) ||
        throw(DimensionMismatch("phase-space gradient lengths must match"))
    isempty(a) && throw(ArgumentError("phase-space gradient vector must be non-empty"))
    acc = a[firstindex(a)] * b[firstindex(b)]
    for k in 1:(length(a) - 1)
        acc = acc + a[firstindex(a) + k] * b[firstindex(b) + k]
    end
    return acc
end

# Signature-weighted bracket:
# - When sig === nothing (canonical Euclidean / `(t, -ω)` pairing):
#     `∂_X A ⋅ ∂_p B - ∂_p A ⋅ ∂_X B`
# - When sig::NTuple{N, Int8} (e.g. Minkowski `(+1, -1, ..., -1)` on `(T, R)` vs `(ω, p)`):
#     `Σ_μ sig[μ] * (∂_{p_μ} A * ∂_{X_μ} B - ∂_{X_μ} A * ∂_{p_μ} B)`
#   Notice that for spatial components `sig[i] == -1`, `-1 * (∂_p A ∂_X B - ∂_X A ∂_p B) =
#   +(∂_X A ∂_p B - ∂_p A ∂_X B)` matches Euclidean, while time `sig[1] == +1` yields
#   `∂_ω A ∂_T B - ∂_T A ∂_ω B`, so `{ω - H0, F}_minkowski = ∂_T F + {F, H0}_spatial`!
@inline function _signed_bracket(A_dX, A_dp, B_dX, B_dp, ::Nothing)
    return _wigner_dot(A_dX, B_dp) - _wigner_dot(A_dp, B_dX)
end

@inline function _signed_bracket(
    A_dX::Union{Number,AbstractMatrix},
    A_dp::Union{Number,AbstractMatrix},
    B_dX::Union{Number,AbstractMatrix},
    B_dp::Union{Number,AbstractMatrix},
    sig::NTuple{1,Int8},
)
    return Int(sig[1]) * (A_dp * B_dX - A_dX * B_dp)
end

@inline function _signed_bracket(
    A_dX::NTuple{N,Any},
    A_dp::NTuple{N,Any},
    B_dX::NTuple{N,Any},
    B_dp::NTuple{N,Any},
    sig::NTuple{N,Int8},
) where {N}
    acc = Int(sig[1]) * (A_dp[1] * B_dX[1] - A_dX[1] * B_dp[1])
    for i in 2:N
        acc = acc + Int(sig[i]) * (A_dp[i] * B_dX[i] - A_dX[i] * B_dp[i])
    end
    return acc
end

@inline function _signed_bracket(
    A_dX::AbstractVector,
    A_dp::AbstractVector,
    B_dX::AbstractVector,
    B_dp::AbstractVector,
    sig::NTuple{N,Int8},
) where {N}
    length(A_dX) == N && length(B_dX) == N ||
        throw(DimensionMismatch("phase-space gradient lengths must match signature"))
    @inbounds acc = Int(sig[1]) * (A_dp[1] * B_dX[1] - A_dX[1] * B_dp[1])
    @inbounds for i in 2:N
        acc = acc + Int(sig[i]) * (A_dp[i] * B_dX[i] - A_dX[i] * B_dp[i])
    end
    return acc
end

@inline function _signed_bracket(
    A_dX::AbstractVector,
    A_dp::AbstractVector,
    B_dX::AbstractVector,
    B_dp::AbstractVector,
    sig::AbstractVector{Int8},
)
    n = length(sig)
    (length(A_dX) == n && length(A_dp) == n && length(B_dX) == n && length(B_dp) == n) ||
        throw(DimensionMismatch("phase-space gradient lengths must match signature"))
    n > 0 || throw(ArgumentError("phase-space gradient vector must be non-empty"))
    @inbounds acc = Int(sig[1]) * (A_dp[1] * B_dX[1] - A_dX[1] * B_dp[1])
    @inbounds for i in 2:n
        acc = acc + Int(sig[i]) * (A_dp[i] * B_dX[i] - A_dX[i] * B_dp[i])
    end
    return acc
end

@inline _bracket_sign(::Nothing, ::Int) = -1
@inline _bracket_sign(sig::NTuple{N,Int8}, μ::Int) where {N} = @inbounds Int(sig[μ])
@inline _bracket_sign(sig::AbstractVector{Int8}, μ::Int) = @inbounds Int(sig[μ])

@inline _hess_at(H::AbstractMatrix, i::Int, j::Int) = @inbounds H[i, j]
@inline _hess_at(H::Tuple, i::Int, j::Int) = @inbounds H[i][j]

# Exact 1st-order jet of `(i/2) {A, B}_PB` computed from 2nd-order jets A, B.
# Preserves non-commutative matrix order and enables exact order-2 Moyal associativity
# `(A ⋆ B) ⋆ C == A ⋆ (B ⋆ C)` (including the nested bracket `-(1/4) {{A, B}, C}`).
function _moyal_bracket_jet1(A::WignerJet{2}, B::WignerJet{2}, sig)
    c = im // 2
    val = c * _signed_bracket(A.dX, A.dp, B.dX, B.dp, sig)
    if A.dX isa Union{Number,AbstractMatrix}
        s = _bracket_sign(sig, 1)
        dX = (c * s) * (A.d2Xp * B.dX + A.dp * B.d2XX - A.d2XX * B.dp - A.dX * B.d2Xp)
        dp = (c * s) * (A.d2pp * B.dX + A.dp * B.d2Xp - A.d2Xp * B.dp - A.dX * B.d2pp)
        return _rebuild_jet(Val(1), val, dX, dp, nothing, nothing, nothing, sig)
    elseif A.dX isa Tuple
        return _moyal_bracket_jet1_tuple(A, B, sig, val, Val(length(A.dX)))
    else
        D = length(A.dX)
        dX_vec = [
            let
                s1 = _bracket_sign(sig, 1)
                acc =
                    s1 * (
                        _hess_at(A.d2Xp, α, 1) * B.dX[1] +
                        A.dp[1] * _hess_at(B.d2XX, α, 1) -
                        _hess_at(A.d2XX, α, 1) * B.dp[1] - A.dX[1] * _hess_at(B.d2Xp, α, 1)
                    )
                for μ in 2:D
                    sμ = _bracket_sign(sig, μ)
                    acc =
                        acc +
                        sμ * (
                            _hess_at(A.d2Xp, α, μ) * B.dX[μ] +
                            A.dp[μ] * _hess_at(B.d2XX, α, μ) -
                            _hess_at(A.d2XX, α, μ) * B.dp[μ] -
                            A.dX[μ] * _hess_at(B.d2Xp, α, μ)
                        )
                end
                c * acc
            end for α in 1:D
        ]
        dp_vec = [
            let
                s1 = _bracket_sign(sig, 1)
                acc =
                    s1 * (
                        _hess_at(A.d2pp, α, 1) * B.dX[1] +
                        A.dp[1] * _hess_at(B.d2Xp, 1, α) -
                        _hess_at(A.d2Xp, 1, α) * B.dp[1] - A.dX[1] * _hess_at(B.d2pp, α, 1)
                    )
                for μ in 2:D
                    sμ = _bracket_sign(sig, μ)
                    acc =
                        acc +
                        sμ * (
                            _hess_at(A.d2pp, α, μ) * B.dX[μ] +
                            A.dp[μ] * _hess_at(B.d2Xp, μ, α) -
                            _hess_at(A.d2Xp, μ, α) * B.dp[μ] -
                            A.dX[μ] * _hess_at(B.d2pp, α, μ)
                        )
                end
                c * acc
            end for α in 1:D
        ]
        return _rebuild_jet(Val(1), val, dX_vec, dp_vec, nothing, nothing, nothing, sig)
    end
end

function _moyal_bracket_jet1_tuple(
    A::WignerJet{2}, B::WignerJet{2}, sig, val, ::Val{N}
) where {N}
    c = im // 2
    dX_tup = ntuple(Val(N)) do α
        s1 = _bracket_sign(sig, 1)
        acc =
            s1 * (
                _hess_at(A.d2Xp, α, 1) * B.dX[1] + A.dp[1] * _hess_at(B.d2XX, α, 1) -
                _hess_at(A.d2XX, α, 1) * B.dp[1] - A.dX[1] * _hess_at(B.d2Xp, α, 1)
            )
        for μ in 2:N
            sμ = _bracket_sign(sig, μ)
            acc =
                acc +
                sμ * (
                    _hess_at(A.d2Xp, α, μ) * B.dX[μ] + A.dp[μ] * _hess_at(B.d2XX, α, μ) -
                    _hess_at(A.d2XX, α, μ) * B.dp[μ] - A.dX[μ] * _hess_at(B.d2Xp, α, μ)
                )
        end
        return c * acc
    end
    dp_tup = ntuple(Val(N)) do α
        s1 = _bracket_sign(sig, 1)
        acc =
            s1 * (
                _hess_at(A.d2pp, α, 1) * B.dX[1] + A.dp[1] * _hess_at(B.d2Xp, 1, α) -
                _hess_at(A.d2Xp, 1, α) * B.dp[1] - A.dX[1] * _hess_at(B.d2pp, α, 1)
            )
        for μ in 2:N
            sμ = _bracket_sign(sig, μ)
            acc =
                acc +
                sμ * (
                    _hess_at(A.d2pp, α, μ) * B.dX[μ] + A.dp[μ] * _hess_at(B.d2Xp, μ, α) -
                    _hess_at(A.d2Xp, μ, α) * B.dp[μ] - A.dX[μ] * _hess_at(B.d2pp, α, μ)
                )
        end
        return c * acc
    end
    return _rebuild_jet(Val(1), val, dX_tup, dp_tup, nothing, nothing, nothing, sig)
end

function _resolve_effective_signature(A::WignerJet, B::WignerJet, signature)
    if signature === nothing
        return _merge_signatures(A.signature, B.signature)
    end
    if A.dX isa AbstractVector
        return _normalize_signature_vec(signature, length(A.dX))
    end
    return _normalize_signature(signature, _jet_dim_val(A.dX))
end

"""
    moyal_poisson_bracket(A::WignerJet, B::WignerJet; signature=nothing)
    poisson_bracket(A::WignerJet, B::WignerJet; signature=nothing)

Evaluate the Wigner Poisson bracket `{A, B}_PB` for scalar or matrix [`WignerJet`](@ref)s.

- Default (`signature=nothing`, canonical `(r, p)` / `(t, -ω)` pairing):
  `∂_X A ⋅ ∂_p B - ∂_p A ⋅ ∂_X B`.
- Minkowski (`signature=:minkowski` or `(+1, -1, ..., -1)` on `(T, R...)` vs `(ω, p...)`):
  `Σ_μ η_μ (∂_{p_μ} A ∂_{X_μ} B - ∂_{X_μ} A ∂_{p_μ} B)`.
"""
function moyal_poisson_bracket(A::WignerJet, B::WignerJet; signature=nothing)
    sig = _resolve_effective_signature(A, B, signature)
    return _signed_bracket(A.dX, A.dp, B.dX, B.dp, sig)
end

function poisson_bracket(A::WignerJet, B::WignerJet; signature=nothing)
    return moyal_poisson_bracket(A, B; signature=signature)
end

function _moyal_second_order(A::WignerJet{2}, B::WignerJet{2}, sig)
    # Exact 2nd-order Moyal term:
    # (-1/8) * Σ_{μ,ν} η_μ η_ν [ (∂_{X^μ} ∂_{X^ν} A)(∂_{p^μ} ∂_{p^ν} B)
    #                          - 2 (∂_{X^μ} ∂_{p^ν} A)(∂_{p^μ} ∂_{X^ν} B)
    #                          + (∂_{p^μ} ∂_{p^ν} A)(∂_{X^μ} ∂_{X^ν} B) ]
    # Note: for multi-D Hessians represented as D×D matrices (or nested tuples), `d2Xp[μ, ν]`
    # is ∂_{X^μ} ∂_{p^ν}, so the cross contraction pairs `A.d2Xp[μ, ν] * B.d2Xp[ν, μ]`!
    if A.dX isa Union{Number,AbstractMatrix}
        # 1D scalar or matrix-valued jet: η_1^2 == 1
        return (-1 // 8) * (A.d2XX * B.d2pp - 2 * A.d2Xp * B.d2Xp + A.d2pp * B.d2XX)
    end
    D = length(A.dX)
    η(i) = sig === nothing ? 1 : Int(sig[i])
    _hess(H::AbstractMatrix, i, j) = H[i, j]
    _hess(H::Tuple, i, j) = H[i][j]
    acc = zero(A.value * B.value)
    for μ in 1:D, ν in 1:D
        s = η(μ) * η(ν)
        acc =
            acc +
            s * (
                _hess(A.d2XX, μ, ν) * _hess(B.d2pp, μ, ν) -
                2 * _hess(A.d2Xp, μ, ν) * _hess(B.d2Xp, ν, μ) +
                _hess(A.d2pp, μ, ν) * _hess(B.d2XX, μ, ν)
            )
    end
    return (-1 // 8) * acc
end

function _moyal_star_product(A::WignerJet, B::WignerJet, ::Val{0}, _sig)
    return A.value * B.value
end
function _moyal_star_product(
    A::WignerJet{O1}, B::WignerJet{O2}, ::Val{1}, sig
) where {O1,O2}
    (O1 >= 1 && O2 >= 1) || throw(
        ArgumentError(
            "moyal_star at order Val(1) requires at least 1st-order WignerJets; got WignerJet{$O1} and WignerJet{$O2}",
        ),
    )
    return A.value * B.value + (im // 2) * moyal_poisson_bracket(A, B; signature=sig)
end
function _moyal_star_product(A::WignerJet{2}, B::WignerJet{2}, ::Val{2}, sig)
    eff_sig = _resolve_effective_signature(A, B, sig)
    return A.value * B.value +
           (im // 2) * _signed_bracket(A.dX, A.dp, B.dX, B.dp, eff_sig) +
           _moyal_second_order(A, B, eff_sig)
end
function _moyal_star_product(
    ::WignerJet, ::WignerJet, gradient_order::Val{G}, _sig
) where {G}
    return throw(
        ArgumentError(
            "unsupported Moyal star order $G for given WignerJet order (supported: Val(0), Val(1), and Val(2) on 2nd-order jets)",
        ),
    )
end

"""
    moyal_star(A::WignerJet, B::WignerJet; order=Val(1), signature=nothing)

Evaluate the non-commutative Moyal star product ``(A \\star B)(X, p)`` of two
[`WignerJet`](@ref) phase-space jets up to gradient order `Val(1)` or `Val(2)`.

Pass `signature` (for example `(1, -1, -1, -1)`) for Minkowski metric contractions.

See also [`WignerJet`](@ref), [`kadanoff_baym_lhs`](@ref).
"""
function moyal_star(
    A::WignerJet, B::WignerJet; order::Union{Val,Integer}=Val(1), signature=nothing
)
    ord = order isa Val ? order : Val(Int(order))
    return _moyal_star_product(A, B, ord, signature)
end

"""
    moyal_star_jet(A::WignerJet{2}, B::WignerJet{2}; signature=nothing) -> WignerJet{1}

Composable Moyal star product returning a [`WignerJet{1}`](@ref) carrying BOTH the
first-order star product value ``(A \\star B) = A B + \\frac{i}{2}\\{A, B\\}_P`` AND its
exact first phase-space derivatives ``\\partial_X (A \\star B)`` and
``\\partial_p (A \\star B)`` computed from the 2nd-order jets `A`, `B`.

Enables direct composition `moyal_star(moyal_star_jet(A, B), C)` for associative
multi-factor Wigner-Moyal calculations.
"""
function moyal_star_jet(
    A::WignerJet{2,V1,G1,H1,Sig1}, B::WignerJet{2,V2,G2,H2,Sig2}; signature=nothing
) where {V1,G1,H1,Sig1,V2,G2,H2,Sig2}
    sig = if signature !== nothing
        signature
    else
        (A.signature !== nothing ? A.signature : B.signature)
    end
    # 0th + 1st order value: A * B + (i/2) * {A, B}_P
    val = _moyal_star_product(A, B, Val(1), sig)
    # Exact derivatives of (A * B + (i/2) * (dX_A * dp_B - dp_A * dX_B)) for scalar/matrix 1D jets:
    if !(A.dX isa Tuple || A.dX isa AbstractVector)
        sgn = sig === nothing ? 1 : sig[1]
        dX_0 = A.dX * B.value + A.value * B.dX
        dp_0 = A.dp * B.value + A.value * B.dp
        dX_pb = (A.d2XX * B.dp + A.dX * B.d2Xp) - (A.d2Xp * B.dX + A.dp * B.d2XX)
        dp_pb = (A.d2Xp * B.dp + A.dX * B.d2pp) - (A.d2pp * B.dX + A.dp * B.d2Xp)
        dX_tot = dX_0 + (0.5im * sgn) * dX_pb
        dp_tot = dp_0 + (0.5im * sgn) * dp_pb
        return WignerJet(val, dX_tot, dp_tot; signature=sig)
    end
    # Multi-dimensional NTuple / Vector phase space (dX, dp are N-tuples/vectors, d2XX/d2Xp/d2pp are N x N matrices)
    n = length(A.dX)
    dX_out = [
        begin
            t0 = A.dX[k] * B.value + A.value * B.dX[k]
            pb_k = zero(t0)
            for j in 1:n
                sj = sig === nothing ? 1 : sig[j]
                pb_k =
                    pb_k +
                    sj * (
                        (A.d2XX[k, j] * B.dp[j] + A.dX[j] * B.d2Xp[k, j]) -
                        (A.d2Xp[j, k] * B.dX[j] + A.dp[j] * B.d2XX[k, j])
                    )
            end
            t0 + 0.5im * pb_k
        end for k in 1:n
    ]
    dp_out = [
        begin
            t0 = A.dp[k] * B.value + A.value * B.dp[k]
            pb_k = zero(t0)
            for j in 1:n
                sj = sig === nothing ? 1 : sig[j]
                pb_k =
                    pb_k +
                    sj * (
                        (A.d2Xp[j, k] * B.dp[j] + A.dX[j] * B.d2pp[k, j]) -
                        (A.d2pp[k, j] * B.dX[j] + A.dp[j] * B.d2Xp[j, k])
                    )
            end
            t0 + 0.5im * pb_k
        end for k in 1:n
    ]
    if A.dX isa Tuple
        return WignerJet(val, Tuple(dX_out), Tuple(dp_out); signature=sig)
    end
    return WignerJet(val, dX_out, dp_out; signature=sig)
end

"""
    kadanoff_baym_gradient_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re; signature=nothing)

Legacy 5-argument scalar Kadanoff-Baym Wigner gradient left-hand side:
`{G0_inv - Σ_re, G_K}_PB - {Σ_K, G_re}_PB`.
"""
function kadanoff_baym_gradient_lhs(
    G0_inv::WignerJet,
    Σ_re::WignerJet,
    G_K::WignerJet,
    Σ_K::WignerJet,
    G_re::WignerJet;
    signature=nothing,
)
    return moyal_poisson_bracket(G0_inv, G_K; signature=signature) -
           moyal_poisson_bracket(Σ_re, G_K; signature=signature) -
           moyal_poisson_bracket(Σ_K, G_re; signature=signature)
end

"""
    kadanoff_baym_lhs(; G0_inv, G_R, G_K, Σ_R, Σ_K, order=Val(1), signature=nothing)
    kadanoff_baym_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re; signature=nothing)

Evaluate the Kadanoff-Baym Wigner left-hand side for scalar OR matrix [`WignerJet`](@ref)s:

```math
-i \\bigl( [G_0^{-1} - \\mathrm{herm}(Σ^R), G^K]_\\star - [Σ^K, \\mathrm{herm}(G^R)]_\\star \\bigr),
```

using `hermitian_part` (`(X + X') / 2`) so non-commuting matrix structures such as
Rashba spin-orbit coupling (`σ_y`) are preserved exactly.

For scalars at `order=Val(1)`, this reduces identically to the Botermans-Malfliet form
`{G0_inv - Re Σ^R, G^K}_PB - {Σ^K, Re G^R}_PB`.
"""
function kadanoff_baym_lhs(;
    G0_inv::WignerJet,
    G_R::WignerJet,
    G_K::WignerJet,
    Σ_R::WignerJet,
    Σ_K::WignerJet,
    order::Val=Val(1),
    signature=nothing,
)
    M = G0_inv - hermitian_part(Σ_R)
    G_h = hermitian_part(G_R)
    comm_M =
        moyal_star(M, G_K; order=order, signature=signature) -
        moyal_star(G_K, M; order=order, signature=signature)
    comm_Σ =
        moyal_star(Σ_K, G_h; order=order, signature=signature) -
        moyal_star(G_h, Σ_K; order=order, signature=signature)
    return (-im) * (comm_M - comm_Σ)
end

function kadanoff_baym_lhs(
    G0_inv::WignerJet,
    Σ_re::WignerJet,
    G_K::WignerJet,
    Σ_K::WignerJet,
    G_re::WignerJet;
    signature=nothing,
)
    return kadanoff_baym_gradient_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re; signature=signature)
end
