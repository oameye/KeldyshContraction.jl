function _vec_isless(a::AbstractVector, b::AbstractVector)::Bool
    na, nb = length(a), length(b)
    na == nb || return na < nb
    @inbounds for i in 1:na
        isequal(a[i], b[i]) || return isless(a[i], b[i])
    end
    return false
end

# Numeric coefficients are part of the canonical symbolic representation.  In
# particular, IEEE signed zero must not leak into `isequal`/`hash` semantics:
# `-0.0` and `0.0` are algebraically identical even though `isequal` distinguishes
# their bit patterns.  Normalize zero components while preserving the concrete
# coefficient type.
_simplify(x::Number) = x
_simplify(x::T) where {T<:AbstractFloat} = iszero(x) ? zero(T) : x
function _simplify(x::Complex{T}) where {T}
    re = iszero(x.re) ? zero(x.re) : x.re
    im = iszero(x.im) ? zero(x.im) : x.im
    return complex(re, im)
end
