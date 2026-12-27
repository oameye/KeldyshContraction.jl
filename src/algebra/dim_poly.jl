# Multivariate exact Laurent polynomials in symbolic index-space dimensions (DimPoly).
#
# Supports arbitrary simultaneous symbolic dimensions (N, Nc, Nf, ...) with exact
# Rational{Int8} exponents so expressions such as `λ / N`, `g / sqrt(N)`, and `N^2 - 1`
# stay 100% exact through contraction, 2PI differentiation, and large-N filtering.

const DimExp = Rational{Int32}

"""Product of symbolic dimension variables raised to exact rational powers."""
struct DimMonomial
    powers::Vector{Pair{Symbol,DimExp}}
end

function _normalize_dim_monomial(raw::Vector{Pair{Symbol,DimExp}})::DimMonomial
    isempty(raw) && return DimMonomial(Pair{Symbol,DimExp}[])
    sorted = sort(raw; by=first)
    out = Pair{Symbol,DimExp}[]
    sizehint!(out, length(sorted))
    cur_sym = sorted[1].first
    cur_exp = sorted[1].second
    @inbounds for i in 2:length(sorted)
        s, e = sorted[i]
        if s === cur_sym
            cur_exp += e
        else
            !iszero(cur_exp) && push!(out, cur_sym => cur_exp)
            cur_sym = s
            cur_exp = e
        end
    end
    !iszero(cur_exp) && push!(out, cur_sym => cur_exp)
    return DimMonomial(out)
end

const ONE_DIM_MONOMIAL = DimMonomial(Pair{Symbol,DimExp}[])

Base.isone(m::DimMonomial) = isempty(m.powers)
function Base.isequal(a::DimMonomial, b::DimMonomial)::Bool
    return isequal(a.powers, b.powers)
end
Base.:(==)(a::DimMonomial, b::DimMonomial) = isequal(a, b)
function Base.hash(m::DimMonomial, h::UInt)
    return hash(DimMonomial, hash(m.powers, h))
end

function Base.isless(a::DimMonomial, b::DimMonomial)::Bool
    na, nb = length(a.powers), length(b.powers)
    n = min(na, nb)
    @inbounds for i in 1:n
        sa, ea = a.powers[i]
        sb, eb = b.powers[i]
        sa === sb || return isless(sa, sb)
        ea == eb || return ea < eb
    end
    return na < nb
end

function _mul_dim_monomial(a::DimMonomial, b::DimMonomial)::DimMonomial
    isempty(a.powers) && return b
    isempty(b.powers) && return a
    raw = Vector{Pair{Symbol,DimExp}}(undef, length(a.powers) + length(b.powers))
    copyto!(raw, 1, a.powers, 1, length(a.powers))
    copyto!(raw, length(a.powers) + 1, b.powers, 1, length(b.powers))
    return _normalize_dim_monomial(raw)
end

function _pow_dim_monomial(m::DimMonomial, e::Rational)::DimMonomial
    (isempty(m.powers) || iszero(e)) && return ONE_DIM_MONOMIAL
    out = Pair{Symbol,DimExp}[s => DimExp(p * e) for (s, p) in m.powers]
    return DimMonomial(out)
end

function _dim_monomial_power(m::DimMonomial, sym::Symbol)::DimExp
    @inbounds for (s, e) in m.powers
        s === sym && return e
    end
    return zero(DimExp)
end

function _normalize_dim_poly_terms(
    raw::Vector{Pair{DimMonomial,ComplexRationals}}
)::Vector{Pair{DimMonomial,ComplexRationals}}
    isempty(raw) && return Pair{DimMonomial,ComplexRationals}[]
    sorted = sort(raw; by=first)
    out = Pair{DimMonomial,ComplexRationals}[]
    sizehint!(out, length(sorted))
    cur_m = sorted[1].first
    cur_c = sorted[1].second
    @inbounds for i in 2:length(sorted)
        m, c = sorted[i]
        if isequal(m, cur_m)
            cur_c += c
        else
            !iszero(cur_c) && push!(out, cur_m => cur_c)
            cur_m = m
            cur_c = c
        end
    end
    !iszero(cur_c) && push!(out, cur_m => cur_c)
    return out
end

"""
    DimPoly

Exact multivariate Laurent polynomial in symbolic internal dimensions (`N`, `Nc`, `Nf`, ...)
with exact `Rational{Int8}` exponents and `Complex{Rational{Int64}}` coefficients.
"""
struct DimPoly
    terms::Vector{Pair{DimMonomial,ComplexRationals}}

    function DimPoly(terms::Vector{Pair{DimMonomial,ComplexRationals}})
        return new(_normalize_dim_poly_terms(terms))
    end
end

function DimPoly(c::Number)
    cr = _to_complex_rational(c)
    iszero(cr) && return DimPoly(Pair{DimMonomial,ComplexRationals}[])
    return DimPoly(Pair{DimMonomial,ComplexRationals}[ONE_DIM_MONOMIAL => cr])
end

function dim_var(name::Symbol)::DimPoly
    m = DimMonomial(Pair{Symbol,DimExp}[name => one(DimExp)])
    return DimPoly(Pair{DimMonomial,ComplexRationals}[m => one(ComplexRationals)])
end

"""
    @dims N Nc ...

Declare symbolic index-space dimension variables as [`DimPoly`](@ref) bindings.
"""
macro dims(syms...)
    defs = map(syms) do s
        s isa Symbol || throw(ArgumentError("@dims expects bare variable symbols, got $s"))
        return :($(esc(s)) = dim_var($(QuoteNode(s))))
    end
    names = map(esc, syms)
    return Expr(:block, defs..., :(tuple($(names...))))
end

Base.zero(::Type{DimPoly}) = DimPoly(Pair{DimMonomial,ComplexRationals}[])
Base.zero(::DimPoly) = zero(DimPoly)
Base.one(::Type{DimPoly}) = DimPoly(1)
Base.one(::DimPoly) = one(DimPoly)
Base.iszero(p::DimPoly) = isempty(p.terms)
function Base.isone(p::DimPoly)
    return length(p.terms) == 1 &&
           isone(p.terms[1].first) &&
           p.terms[1].second == one(ComplexRationals)
end

function is_constant_dim(p::DimPoly)::Bool
    return isempty(p.terms) || (length(p.terms) == 1 && isone(p.terms[1].first))
end

function constant_dim_value(p::DimPoly)::ComplexRationals
    isempty(p.terms) && return zero(ComplexRationals)
    is_constant_dim(p) || throw(ArgumentError("DimPoly $(p) is not constant"))
    return p.terms[1].second
end

function dim_variables(p::DimPoly)::Vector{Symbol}
    vars = Symbol[]
    for (m, _) in p.terms
        for (s, _) in m.powers
            s in vars || push!(vars, s)
        end
    end
    return sort!(vars)
end

Base.isequal(a::DimPoly, b::DimPoly) = isequal(a.terms, b.terms)
Base.isequal(::DimPoly, ::Number) = false
Base.isequal(::Number, ::DimPoly) = false
Base.:(==)(a::DimPoly, b::DimPoly) = isequal(a, b)
function Base.:(==)(a::DimPoly, b::Number)
    isfinite(b) || return false
    return isequal(a, DimPoly(b))
end
Base.:(==)(a::Number, b::DimPoly) = b == a
Base.hash(p::DimPoly, h::UInt) = hash(DimPoly, hash(p.terms, h))
function Base.isless(a::DimPoly, b::DimPoly)::Bool
    na, nb = length(a.terms), length(b.terms)
    n = min(na, nb)
    @inbounds for i in 1:n
        ma, ca = a.terms[i]
        mb, cb = b.terms[i]
        isequal(ma, mb) || return isless(ma, mb)
        isequal(ca, cb) || return (real(ca), imag(ca)) < (real(cb), imag(cb))
    end
    return na < nb
end

function Base.conj(p::DimPoly)
    return DimPoly(Pair{DimMonomial,ComplexRationals}[m => conj(c) for (m, c) in p.terms])
end
Base.adjoint(p::DimPoly) = conj(p)
function Base.:-(p::DimPoly)
    return DimPoly(Pair{DimMonomial,ComplexRationals}[m => -c for (m, c) in p.terms])
end

function Base.:+(a::DimPoly, b::DimPoly)::DimPoly
    isempty(a.terms) && return b
    isempty(b.terms) && return a
    raw = Vector{Pair{DimMonomial,ComplexRationals}}(
        undef, length(a.terms) + length(b.terms)
    )
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return DimPoly(raw)
end
Base.:-(a::DimPoly, b::DimPoly) = a + (-b)

function Base.:*(a::DimPoly, b::DimPoly)::DimPoly
    (iszero(a) || iszero(b)) && return zero(DimPoly)
    isone(a) && return b
    isone(b) && return a
    raw = Pair{DimMonomial,ComplexRationals}[]
    sizehint!(raw, length(a.terms) * length(b.terms))
    for (ma, ca) in a.terms
        for (mb, cb) in b.terms
            push!(raw, _mul_dim_monomial(ma, mb) => (ca * cb))
        end
    end
    return DimPoly(raw)
end

Base.:+(a::DimPoly, b::Number) = a + DimPoly(b)
Base.:+(a::Number, b::DimPoly) = DimPoly(a) + b
Base.:-(a::DimPoly, b::Number) = a - DimPoly(b)
Base.:-(a::Number, b::DimPoly) = DimPoly(a) - b
Base.:*(a::DimPoly, b::Number) = a * DimPoly(b)
Base.:*(a::Number, b::DimPoly) = DimPoly(a) * b

function Base.inv(p::DimPoly)::DimPoly
    length(p.terms) == 1 ||
        throw(ArgumentError("inv is only supported for single-term DimPoly values, got $p"))
    m, c = p.terms[1]
    iszero(c) && throw(DivideError())
    return DimPoly(
        Pair{DimMonomial,ComplexRationals}[_pow_dim_monomial(m, -1 // 1) => inv(c)]
    )
end

Base.:/(a::DimPoly, b::DimPoly) = a * inv(b)
Base.:/(a::DimPoly, b::Number) = a * inv(DimPoly(b))
Base.:/(a::Number, b::DimPoly) = DimPoly(a) * inv(b)
Base.://(a::DimPoly, b::Number) = a / b
Base.://(a::Number, b::DimPoly) = a / b

function Base.:^(p::DimPoly, e::Integer)::DimPoly
    k = Int(e)
    k == 0 && return one(DimPoly)
    if k < 0
        return inv(p)^(-k)
    end
    acc = one(DimPoly)
    base = p
    n = k
    while n > 0
        isodd(n) && (acc = acc * base)
        n >>= 1
        n > 0 && (base = base * base)
    end
    return acc
end

function _exact_rational_sqrt(r::Rational{Int64})::Rational{Int64}
    r >= 0 || throw(DomainError(r, "cannot take real rational sqrt of negative number"))
    nr = isqrt(numerator(r))
    dr = isqrt(denominator(r))
    (nr * nr == numerator(r) && dr * dr == denominator(r)) ||
        throw(ArgumentError("coefficient $r is not a perfect rational square"))
    return nr // dr
end

function Base.sqrt(p::DimPoly)::DimPoly
    iszero(p) && return zero(DimPoly)
    length(p.terms) == 1 || throw(
        ArgumentError("sqrt is only supported for single-term DimPoly values, got $p")
    )
    m, c = p.terms[1]
    iszero(imag(c)) ||
        throw(ArgumentError("sqrt is only supported for real single-term DimPoly values"))
    rc = _exact_rational_sqrt(real(c))
    return DimPoly(
        Pair{DimMonomial,ComplexRationals}[_pow_dim_monomial(m, 1 // 2) => ComplexRationals(
            rc, 0
        )],
    )
end

function Base.:^(p::DimPoly, e::Rational)::DimPoly
    isone(denominator(e)) && return p^Int(numerator(e))
    if iszero(p)
        e > 0 && return zero(DimPoly)
        throw(DivideError())
    end
    length(p.terms) == 1 || throw(
        ArgumentError(
            "fractional powers are only supported for single-term DimPoly values, got $p",
        ),
    )
    m, c = p.terms[1]
    if !isone(c)
        if denominator(e) == 2
            return sqrt(p)^Int(numerator(e))
        else
            throw(
                ArgumentError(
                    "fractional power $e of non-unit coefficient $c is not supported"
                ),
            )
        end
    end
    return DimPoly(Pair{DimMonomial,ComplexRationals}[_pow_dim_monomial(m, e) => c])
end

function _bare_dim_variable(d::DimPoly, context::String)::Symbol
    if length(d.terms) == 1
        m, c = d.terms[1]
        if isone(c) && length(m.powers) == 1 && isone(m.powers[1].second)
            return m.powers[1].first
        end
    end
    return throw(ArgumentError("$context must be a single bare dimension variable, got $d"))
end

function _resolve_large_n_dim(p::DimPoly, dim::Union{Nothing,Symbol,DimPoly})::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa DimPoly
        return _bare_dim_variable(dim, "dim argument")
    end
    vars = dim_variables(p)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate DimPoly with dimensions $vars requires an explicit `dim` keyword",
        ),
    )
    return only(vars)
end

function large_n_order(
    p::DimPoly; dim::Union{Nothing,Symbol,DimPoly}=nothing
)::Rational{Int}
    isempty(p.terms) && return Rational{Int}(typemin(Int32))
    sym = _resolve_large_n_dim(p, dim)
    best = Rational{Int}(typemin(Int32))
    for (m, _) in p.terms
        e = Rational{Int}(_dim_monomial_power(m, sym))
        e > best && (best = e)
    end
    return best
end

function truncate_large_n(
    p::DimPoly,
    min_power::Union{Integer,Rational};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
)::DimPoly
    isempty(p.terms) && return p
    sym = _resolve_large_n_dim(p, dim)
    mp = Rational{Int}(min_power)
    kept = Pair{DimMonomial,ComplexRationals}[
        (m => c) for (m, c) in p.terms if Rational{Int}(_dim_monomial_power(m, sym)) >= mp
    ]
    return DimPoly(kept)
end

function _dim_sub_key(k::Symbol)::Symbol
    return k
end
function _dim_sub_key(k::DimPoly)::Symbol
    return _bare_dim_variable(k, "substitution key")
end

function evaluate_dim(p::DimPoly, subs::Dict{Symbol,Float64})::ComplexF64
    acc = zero(ComplexF64)
    for (m, c) in p.terms
        term_val = ComplexF64(c)
        for (s, e) in m.powers
            haskey(subs, s) ||
                throw(ArgumentError("missing numeric value for dimension variable :$s"))
            term_val *= subs[s]^Float64(e)
        end
        acc += term_val
    end
    return acc
end

function evaluate_dim_exact(p::DimPoly, subs::Dict{Symbol,DimPoly})::DimPoly
    acc = zero(DimPoly)
    for (m, c) in p.terms
        term = DimPoly(c)
        for (s, e) in m.powers
            if haskey(subs, s)
                term = term * (subs[s]^Rational{Int}(e))
            else
                term =
                    term * DimPoly(
                        Pair{DimMonomial,ComplexRationals}[DimMonomial(Pair{Symbol,DimExp}[s => e]) => one(
                            ComplexRationals
                        )],
                    )
            end
        end
        acc = acc + term
    end
    return acc
end

function evaluate(p::DimPoly, subs::Pair...)::DimPoly
    d = Dict{Symbol,DimPoly}()
    for (k, v) in subs
        sym = _dim_sub_key(k)
        d[sym] = v isa DimPoly ? v : DimPoly(v)
    end
    return evaluate_dim_exact(p, d)
end

function _format_dim_monomial(m::DimMonomial)::String
    isempty(m.powers) && return ""
    parts = String[]
    for (s, e) in m.powers
        if e == one(DimExp)
            push!(parts, string(s))
        elseif isone(denominator(e))
            push!(parts, string(s, "^", Int(numerator(e))))
        else
            push!(parts, string(s, "^(", Int(numerator(e)), "//", Int(denominator(e)), ")"))
        end
    end
    return join(parts, "*")
end

function Base.show(io::IO, p::DimPoly)
    if isempty(p.terms)
        write(io, "0")
        return nothing
    end
    for (idx, (m, c)) in enumerate(Iterators.reverse(p.terms))
        idx > 1 && write(io, " + ")
        if isone(m)
            write(io, _format_complex_rational(c))
        else
            if c == -one(ComplexRationals)
                write(io, "-")
            elseif c != one(ComplexRationals)
                write(io, _format_complex_rational(c), "*")
            end
            write(io, _format_dim_monomial(m))
        end
    end
    return nothing
end
