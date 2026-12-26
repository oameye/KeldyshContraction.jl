#########################
#   Background Fields
#########################

"""
$(DocStringExtensions.TYPEDEF)

Spacetime-uniform classical c-number background (condensate) field atom on the
Schwinger--Keldysh contour.

A `BackgroundField` commutes with all quantum fluctuation fields and is not contracted by
Wick's theorem. Complex backgrounds distinguish unbarred (`φ`) and barred (`bar(φ)`)
orientations, while real backgrounds (`is_real=true`) are invariant under `bar` and `conj`.
Because the background is uniform, fields carrying coordinate derivatives (`partial`) are
not shifted.

In `KeldyshContraction.jl`'s classical/quantum Keldysh rotation
`ψ_c = (ψ_+ + ψ_-)/√2`, `ψ_q = (ψ_+ - ψ_-)/√2`, a physical condensate `⟨ψ_+⟩ = ⟨ψ_-⟩ = φ_0`
corresponds to `φ_c = √2 φ_0` and `φ_q = 0`.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct BackgroundField
    "Symbolic name of the background field."
    name::Symbol
    "Keldysh contour component (`Classical` or `Quantum`)."
    keldysh::KeldyshIndex.T
    "Path-integral orientation (`Unbarred` or `Barred`)."
    orientation::Orientation.T
    "Whether the background field is real (`bar(φ) == φ`)."
    is_real::Bool

    function BackgroundField(
        name::Symbol, keldysh::KeldyshIndex.T, orientation::Orientation.T, is_real::Bool
    )
        canon_orientation = is_real ? Orientation.Unbarred : orientation
        return new(name, keldysh, canon_orientation, is_real)
    end
end

function BackgroundField(
    name::Symbol,
    keldysh::KeldyshIndex.T=Classical;
    orientation::Orientation.T=Orientation.Unbarred,
    is_real::Bool=false,
)
    return BackgroundField(name, keldysh, orientation, is_real)
end

function BackgroundField(
    sym::CSym,
    keldysh::KeldyshIndex.T=Classical;
    orientation::Orientation.T=Orientation.Unbarred,
    is_real::Bool=false,
)
    SymbolicUtils.iscall(sym) &&
        throw(ArgumentError("background field symbol must be an atomic symbol"))
    return BackgroundField(Symbol(string(sym)), keldysh, orientation, is_real)
end

name(b::BackgroundField) = b.name
keldysh_index(b::BackgroundField) = b.keldysh
orientation(b::BackgroundField) = b.orientation
is_barred(b::BackgroundField) = b.orientation === Orientation.Barred
is_unbarred(b::BackgroundField) = b.orientation === Orientation.Unbarred
is_real_background(b::BackgroundField) = b.is_real

function bar(b::BackgroundField)
    b.is_real && return b
    new_orientation = is_unbarred(b) ? Orientation.Barred : Orientation.Unbarred
    return BackgroundField(b.name, b.keldysh, new_orientation, false)
end

Base.conj(b::BackgroundField) = bar(b)
Base.adjoint(b::BackgroundField) = conj(b)

function Base.isequal(a::BackgroundField, b::BackgroundField)
    return a.name === b.name &&
           a.keldysh === b.keldysh &&
           a.orientation === b.orientation &&
           a.is_real == b.is_real
end
Base.:(==)(a::BackgroundField, b::BackgroundField) = isequal(a, b)

function Base.hash(b::BackgroundField, h::UInt)
    return hash(
        BackgroundField,
        hash(b.is_real, hash(b.orientation, hash(b.keldysh, hash(b.name, h)))),
    )
end

function Base.isless(a::BackgroundField, b::BackgroundField)
    a.name === b.name || return isless(a.name, b.name)
    a.keldysh === b.keldysh || return Int(a.keldysh) < Int(b.keldysh)
    a.orientation === b.orientation || return Int(a.orientation) < Int(b.orientation)
    return a.is_real < b.is_real
end

function Base.show(io::IO, b::BackgroundField)
    is_barred(b) && write(io, "bar(")
    write(io, string(b.name), "_")
    write(io, b.keldysh === Classical ? "c" : "q")
    is_barred(b) && write(io, ")")
    return nothing
end

#########################
#  Background Monomial
#########################

"""Canonical sorted commutative product of `BackgroundField` atoms."""
struct BackgroundMonomial
    factors::Vector{BackgroundField}

    function BackgroundMonomial(factors::Vector{BackgroundField}, ::Val{:raw})
        return new(factors)
    end
end

BackgroundMonomial() = BackgroundMonomial(BackgroundField[], Val(:raw))
BackgroundMonomial(b::BackgroundField) = BackgroundMonomial(BackgroundField[b], Val(:raw))
function BackgroundMonomial(factors::AbstractVector{BackgroundField})
    canonical = collect(factors)
    sort!(canonical)
    return BackgroundMonomial(canonical, Val(:raw))
end

Base.length(m::BackgroundMonomial) = length(m.factors)
Base.isempty(m::BackgroundMonomial) = isempty(m.factors)
Base.isone(m::BackgroundMonomial) = isempty(m.factors)
Base.iterate(m::BackgroundMonomial) = iterate(m.factors)
Base.iterate(m::BackgroundMonomial, state) = iterate(m.factors, state)
Base.eltype(::Type{BackgroundMonomial}) = BackgroundField
Base.IteratorSize(::Type{BackgroundMonomial}) = Base.HasLength()

Base.isequal(a::BackgroundMonomial, b::BackgroundMonomial) = isequal(a.factors, b.factors)
Base.:(==)(a::BackgroundMonomial, b::BackgroundMonomial) = isequal(a, b)
Base.hash(m::BackgroundMonomial, h::UInt) = hash(BackgroundMonomial, hash(m.factors, h))

function Base.isless(a::BackgroundMonomial, b::BackgroundMonomial)
    n = min(length(a), length(b))
    @inbounds for i in 1:n
        ai = a.factors[i]
        bi = b.factors[i]
        isequal(ai, bi) || return isless(ai, bi)
    end
    return length(a) < length(b)
end

function Base.:*(a::BackgroundMonomial, b::BackgroundMonomial)
    isempty(a) && return b
    isempty(b) && return a
    return BackgroundMonomial(vcat(a.factors, b.factors))
end

function Base.conj(m::BackgroundMonomial)
    isempty(m) && return m
    return BackgroundMonomial(BackgroundField[conj(f) for f in m.factors])
end

function Base.show(io::IO, m::BackgroundMonomial)
    if isempty(m)
        write(io, "1")
        return nothing
    end
    for (i, f) in enumerate(m.factors)
        i > 1 && write(io, "*")
        show(io, f)
    end
    return nothing
end

#########################
# Background Polynomial
#########################

"""
$(DocStringExtensions.TYPEDEF)

Canonical finite polynomial in [`BackgroundField`](@ref) atoms with numeric coefficients `C`.

`BackgroundPolynomial{C} <: Number`, so shifted condensate coefficients flow directly through
`QMul`, `QAdd`, `ShiftedInteractionLagrangian`, `TwoPIEffectiveAction`, `twopi_self_energy`,
and `one_point_eom` while remaining concretely typed and exact.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct BackgroundPolynomial{C<:Number} <: Number
    "Sorted canonical `monomial => coefficient` pairs with nonzero coefficients."
    terms::Vector{Pair{BackgroundMonomial,C}}

    function BackgroundPolynomial{C}(
        terms::Vector{Pair{BackgroundMonomial,C}}, ::Val{:raw}
    ) where {C<:Number}
        C <: BackgroundPolynomial && throw(
            ArgumentError(
                "nested BackgroundPolynomial coefficient types are not supported"
            ),
        )
        return new{C}(terms)
    end
end

function BackgroundPolynomial{C}() where {C<:Number}
    return BackgroundPolynomial{C}(Pair{BackgroundMonomial,C}[], Val(:raw))
end

function _canonical_background_polynomial(
    terms::Vector{Pair{BackgroundMonomial,C}}
) where {C<:Number}
    isempty(terms) && return BackgroundPolynomial{C}()
    sort!(terms; by=first)

    out = Pair{BackgroundMonomial,C}[]
    sizehint!(out, length(terms))
    for (monomial, raw_coeff) in terms
        coeff = _simplify(raw_coeff)
        iszero(coeff) && continue
        if !isempty(out) && isequal(first(out[end]), monomial)
            combined = _simplify(last(out[end]) + coeff)
            pop!(out)
            iszero(combined) || push!(out, monomial => combined)
        else
            push!(out, monomial => coeff)
        end
    end
    return BackgroundPolynomial{C}(out, Val(:raw))
end

function BackgroundPolynomial(b::BackgroundField)
    return BackgroundPolynomial{Int}(
        Pair{BackgroundMonomial,Int}[BackgroundMonomial(b) => 1], Val(:raw)
    )
end

function BackgroundPolynomial{C}(x::Number) where {C<:Number}
    val = _simplify(convert(C, x))
    iszero(val) && return BackgroundPolynomial{C}()
    return BackgroundPolynomial{C}(
        Pair{BackgroundMonomial,C}[BackgroundMonomial() => val], Val(:raw)
    )
end

function Base.promote_rule(
    ::Type{BackgroundPolynomial{C1}}, ::Type{BackgroundPolynomial{C2}}
) where {C1<:Number,C2<:Number}
    return BackgroundPolynomial{promote_type(C1, C2)}
end

function Base.promote_rule(
    ::Type{BackgroundPolynomial{C}}, ::Type{D}
) where {C<:Number,D<:Number}
    return BackgroundPolynomial{promote_type(C, D)}
end

function Base.convert(
    ::Type{BackgroundPolynomial{C}}, p::BackgroundPolynomial{C}
) where {C<:Number}
    return p
end

function Base.convert(
    ::Type{BackgroundPolynomial{C}}, p::BackgroundPolynomial{D}
) where {C<:Number,D<:Number}
    terms = Pair{BackgroundMonomial,C}[
        monomial => _simplify(convert(C, coeff)) for (monomial, coeff) in p.terms
    ]
    return _canonical_background_polynomial(terms)
end

function Base.convert(::Type{BackgroundPolynomial{C}}, x::Number) where {C<:Number}
    return BackgroundPolynomial{C}(x)
end

Base.zero(::Type{BackgroundPolynomial{C}}) where {C<:Number} = BackgroundPolynomial{C}()
Base.zero(::BackgroundPolynomial{C}) where {C<:Number} = BackgroundPolynomial{C}()
function Base.one(::Type{BackgroundPolynomial{C}}) where {C<:Number}
    return BackgroundPolynomial{C}(one(C))
end
Base.one(::BackgroundPolynomial{C}) where {C<:Number} = BackgroundPolynomial{C}(one(C))

Base.iszero(p::BackgroundPolynomial) = isempty(p.terms)
function Base.isone(p::BackgroundPolynomial)
    return length(p.terms) == 1 && isone(first(p.terms[1])) && isone(last(p.terms[1]))
end

function _simplify(p::BackgroundPolynomial{C}) where {C<:Number}
    iszero(p) && return p
    terms = Pair{BackgroundMonomial,C}[]
    sizehint!(terms, length(p.terms))
    for (monomial, coeff) in p.terms
        sc = _simplify(coeff)
        iszero(sc) || push!(terms, monomial => sc)
    end
    return BackgroundPolynomial{C}(terms, Val(:raw))
end

function Base.isequal(a::BackgroundPolynomial, b::BackgroundPolynomial)::Bool
    length(a.terms) == length(b.terms) || return false
    @inbounds for i in eachindex(a.terms)
        isequal(first(a.terms[i]), first(b.terms[i])) || return false
        isequal(last(a.terms[i]), last(b.terms[i])) || return false
    end
    return true
end

function Base.:(==)(
    a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}
) where {C<:Number}
    return isequal(a, b)
end

function Base.hash(p::BackgroundPolynomial, h::UInt)
    if isempty(p.terms)
        return hash(0, h)
    elseif length(p.terms) == 1 && isone(first(p.terms[1]))
        return hash(last(p.terms[1]), h)
    end
    return hash(BackgroundPolynomial, hash(p.terms, h))
end

function Base.:-(p::BackgroundPolynomial{C}) where {C<:Number}
    terms = Pair{BackgroundMonomial,C}[
        monomial => _simplify(-coeff) for (monomial, coeff) in p.terms
    ]
    return BackgroundPolynomial{C}(terms, Val(:raw))
end

function Base.:+(a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}) where {C<:Number}
    iszero(a) && return b
    iszero(b) && return a
    terms = Vector{Pair{BackgroundMonomial,C}}(undef, length(a.terms) + length(b.terms))
    copyto!(terms, 1, a.terms, 1, length(a.terms))
    copyto!(terms, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return _canonical_background_polynomial(terms)
end

function Base.:-(a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}) where {C<:Number}
    return a + (-b)
end

function Base.:*(a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}) where {C<:Number}
    (iszero(a) || iszero(b)) && return BackgroundPolynomial{C}()
    terms = Pair{BackgroundMonomial,C}[]
    sizehint!(terms, length(a.terms) * length(b.terms))
    for (ma, ca) in a.terms, (mb, cb) in b.terms
        push!(terms, (ma * mb) => (ca * cb))
    end
    return _canonical_background_polynomial(terms)
end

function _constant_scalar(p::BackgroundPolynomial{C}) where {C<:Number}
    iszero(p) && return zero(C)
    if length(p.terms) == 1 && isone(first(p.terms[1]))
        return last(p.terms[1])
    end
    return throw(
        ArgumentError("division by a non-constant BackgroundPolynomial is not supported")
    )
end

function Base.:/(a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}) where {C<:Number}
    denom = _constant_scalar(b)
    iszero(denom) && throw(DivideError())
    R = typeof(zero(C) / one(C))
    terms = Pair{BackgroundMonomial,R}[
        monomial => _simplify(coeff / denom) for (monomial, coeff) in a.terms
    ]
    return _canonical_background_polynomial(terms)
end

function Base.://(a::BackgroundPolynomial{C}, b::BackgroundPolynomial{C}) where {C<:Number}
    denom = _constant_scalar(b)
    iszero(denom) && throw(DivideError())
    R = typeof(zero(C) // one(C))
    terms = Pair{BackgroundMonomial,R}[
        monomial => _simplify(coeff // denom) for (monomial, coeff) in a.terms
    ]
    return _canonical_background_polynomial(terms)
end

function Base.inv(p::BackgroundPolynomial{C}) where {C<:Number}
    c = _constant_scalar(p)
    iszero(c) && throw(DivideError())
    v = inv(c)
    return BackgroundPolynomial{typeof(v)}(v)
end

function Base.conj(p::BackgroundPolynomial{C}) where {C<:Number}
    iszero(p) && return p
    terms = Pair{BackgroundMonomial,C}[
        conj(monomial) => _simplify(conj(coeff)) for (monomial, coeff) in p.terms
    ]
    return _canonical_background_polynomial(terms)
end

Base.adjoint(p::BackgroundPolynomial) = conj(p)
bar(p::BackgroundPolynomial) = conj(p)

Base.isreal(p::BackgroundPolynomial) = isequal(p, conj(p))

function Base.real(::Type{BackgroundPolynomial{C}}) where {C<:Number}
    return BackgroundPolynomial{promote_type(C, Rational{Int})}
end

function Base.real(p::BackgroundPolynomial{C}) where {C<:Number}
    R = promote_type(C, Rational{Int})
    iszero(p) && return BackgroundPolynomial{R}()
    half = convert(R, 1 // 2)
    terms = Vector{Pair{BackgroundMonomial,R}}(undef, 2 * length(p.terms))
    @inbounds for i in eachindex(p.terms)
        monomial, coeff = p.terms[i]
        terms[2 * i - 1] = monomial => (convert(R, coeff) * half)
        terms[2 * i] = conj(monomial) => (convert(R, conj(coeff)) * half)
    end
    return _canonical_background_polynomial(terms)
end

function Base.imag(p::BackgroundPolynomial{C}) where {C<:Number}
    R = promote_type(C, ComplexRationals)
    iszero(p) && return BackgroundPolynomial{R}()
    neg_half_im = convert(R, -im // 2)
    terms = Vector{Pair{BackgroundMonomial,R}}(undef, 2 * length(p.terms))
    @inbounds for i in eachindex(p.terms)
        monomial, coeff = p.terms[i]
        terms[2 * i - 1] = monomial => (convert(R, coeff) * neg_half_im)
        terms[2 * i] = conj(monomial) => -(convert(R, conj(coeff)) * neg_half_im)
    end
    return _canonical_background_polynomial(terms)
end

function Base.show(io::IO, p::BackgroundPolynomial)
    if iszero(p)
        write(io, "0")
        return nothing
    end
    for (i, (monomial, coeff)) in enumerate(p.terms)
        i > 1 && write(io, " + ")
        if isone(monomial)
            show(io, coeff)
        elseif isone(coeff)
            show(io, monomial)
        else
            write(io, "(")
            show(io, coeff)
            write(io, ")*")
            show(io, monomial)
        end
    end
    return nothing
end

# Ergonomic arithmetic directly on `BackgroundField` atoms (not `<: Number`, so ambiguity-free).
Base.:-(b::BackgroundField) = -BackgroundPolynomial(b)
function Base.:+(a::BackgroundField, b::BackgroundField)
    return BackgroundPolynomial(a) + BackgroundPolynomial(b)
end
function Base.:-(a::BackgroundField, b::BackgroundField)
    return BackgroundPolynomial(a) - BackgroundPolynomial(b)
end
function Base.:*(a::BackgroundField, b::BackgroundField)
    return BackgroundPolynomial(a) * BackgroundPolynomial(b)
end
Base.:^(a::BackgroundField, n::Integer) = BackgroundPolynomial(a)^n

Base.:+(a::BackgroundField, b::Number) = BackgroundPolynomial(a) + b
Base.:+(a::Number, b::BackgroundField) = a + BackgroundPolynomial(b)
Base.:-(a::BackgroundField, b::Number) = BackgroundPolynomial(a) - b
Base.:-(a::Number, b::BackgroundField) = a - BackgroundPolynomial(b)
Base.:*(a::BackgroundField, b::Number) = BackgroundPolynomial(a) * b
Base.:*(a::Number, b::BackgroundField) = a * BackgroundPolynomial(b)
Base.:/(a::BackgroundField, b::Number) = BackgroundPolynomial(a) / b
Base.://(a::BackgroundField, b::Number) = BackgroundPolynomial(a) // b

Base.:+(a::BackgroundField, b::QField) = BackgroundPolynomial(a) + b
Base.:+(a::QField, b::BackgroundField) = a + BackgroundPolynomial(b)
Base.:-(a::BackgroundField, b::QField) = BackgroundPolynomial(a) - b
Base.:-(a::QField, b::BackgroundField) = a - BackgroundPolynomial(b)
Base.:*(a::BackgroundField, b::QField) = BackgroundPolynomial(a) * b
Base.:*(a::QField, b::BackgroundField) = a * BackgroundPolynomial(b)

#########################
# Background Calculus
#########################

function _as_background_polynomial(x::BackgroundPolynomial)
    return x
end
function _as_background_polynomial(x::BackgroundField)
    return BackgroundPolynomial(x)
end
function _as_background_polynomial(x::C) where {C<:Number}
    return BackgroundPolynomial{C}(x)
end

"""
    differentiate_background(x, var::BackgroundField)

Compute the exact partial derivative of `x` with respect to the classical background atom
`var`. Works on [`BackgroundField`](@ref), [`BackgroundPolynomial`](@ref), field expressions
(`QMul`, `QAdd`), [`ShiftedInteractionLagrangian`](@ref), and [`TwoPIEffectiveAction`](@ref).
"""
function differentiate_background(b::BackgroundField, var::BackgroundField)
    return BackgroundPolynomial{Int}(isequal(b, var) ? 1 : 0)
end

function differentiate_background(
    p::BackgroundPolynomial{C}, var::BackgroundField
) where {C<:Number}
    iszero(p) && return p
    terms = Pair{BackgroundMonomial,C}[]
    for (monomial, coeff) in p.terms
        multiplicity = count(==(var), monomial.factors)
        iszero(multiplicity) && continue
        reduced = BackgroundField[]
        sizehint!(reduced, length(monomial.factors) - 1)
        removed = false
        for f in monomial.factors
            if !removed && isequal(f, var)
                removed = true
            else
                push!(reduced, f)
            end
        end
        push!(
            terms, BackgroundMonomial(reduced, Val(:raw)) => _simplify(coeff * multiplicity)
        )
    end
    return _canonical_background_polynomial(terms)
end

function differentiate_background(
    q::QMul{BackgroundPolynomial{C},S}, var::BackgroundField
) where {C<:Number,S<:Statistics}
    return presorted_qmul(differentiate_background(q.arg_c, var), copy(q.args_nc))
end

function differentiate_background(
    q::QAdd{BackgroundPolynomial{C},S}, var::BackgroundField
) where {C<:Number,S<:Statistics}
    out = QMul{BackgroundPolynomial{C},S}[
        differentiate_background(term, var) for term in q.arguments
    ]
    return collect_qadd_terms(normalized_add(out))
end

function differentiate_background(
    Γ::TwoPIEffectiveAction{BackgroundPolynomial{C},S,O,E,E2}, var::BackgroundField
) where {C<:Number,S<:Statistics,O,E,E2}
    diagrams = Dict{TwoPIDiagram{S,E,E2},BackgroundPolynomial{C}}()
    for (diagram, coeff) in Γ.diagrams
        dcoeff = differentiate_background(coeff, var)
        iszero(dcoeff) || (diagrams[diagram] = dcoeff)
    end
    return TwoPIEffectiveAction{BackgroundPolynomial{C},S,O,E,E2}(
        diagrams, Γ.parameter, copy(Γ.families)
    )
end

"""
    set_quantum_background_zero(x)

Set every `Quantum` Keldysh background component (`keldysh_index(b) === Quantum`) to zero.
Works on background polynomials, field expressions, shifted interaction Lagrangians,
[`TwoPIEffectiveAction`](@ref), and [`SelfEnergy`](@ref).

See also [`shift_field`](@ref), [`one_point_eom`](@ref).
"""
function set_quantum_background_zero(p::BackgroundPolynomial{C}) where {C<:Number}
    iszero(p) && return p
    terms = Pair{BackgroundMonomial,C}[]
    sizehint!(terms, length(p.terms))
    for (monomial, coeff) in p.terms
        any(f -> keldysh_index(f) === Quantum, monomial.factors) && continue
        push!(terms, monomial => coeff)
    end
    return BackgroundPolynomial{C}(terms, Val(:raw))
end

function set_quantum_background_zero(
    q::QMul{BackgroundPolynomial{C},S}
) where {C<:Number,S<:Statistics}
    return presorted_qmul(set_quantum_background_zero(q.arg_c), copy(q.args_nc))
end

function set_quantum_background_zero(
    q::QAdd{BackgroundPolynomial{C},S}
) where {C<:Number,S<:Statistics}
    out = QMul{BackgroundPolynomial{C},S}[
        set_quantum_background_zero(term) for term in q.arguments
    ]
    return collect_qadd_terms(normalized_add(out))
end

function set_quantum_background_zero(
    d::Diagrams{BackgroundPolynomial{C},S,E1,E2}
) where {C<:Number,S<:Statistics,E1,E2}
    out = Diagrams{BackgroundPolynomial{C},S,E1,E2}()
    for (diagram, coeff) in d
        reduced = set_quantum_background_zero(coeff)
        iszero(reduced) || push!(out, diagram, reduced)
    end
    return out
end

function set_quantum_background_zero(
    Γ::TwoPIEffectiveAction{BackgroundPolynomial{C},S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    diagrams = Dict{TwoPIDiagram{S,E,E2},BackgroundPolynomial{C}}()
    for (diagram, coeff) in Γ.diagrams
        reduced = set_quantum_background_zero(coeff)
        iszero(reduced) || (diagrams[diagram] = reduced)
    end
    return TwoPIEffectiveAction{BackgroundPolynomial{C},S,O,E,E2}(
        diagrams, Γ.parameter, copy(Γ.families)
    )
end

function set_quantum_background_zero(
    Σ::CoordinateSelfEnergy{BackgroundPolynomial{C},S,O,E1,E2}
) where {C<:Number,S<:Statistics,O,E1,E2}
    return SelfEnergy(
        set_quantum_background_zero(Σ.keldysh),
        set_quantum_background_zero(Σ.retarded),
        set_quantum_background_zero(Σ.advanced),
        Val(O),
        Σ.parameter,
        Σ.target,
    )
end

function _substitute_factor(
    ::Type{R}, factor::BackgroundField, ::Tuple{}
) where {R<:BackgroundPolynomial}
    return convert(R, BackgroundPolynomial(factor))
end

function _substitute_factor(
    ::Type{R}, factor::BackgroundField, rules::Tuple{Pair,Vararg{Pair}}
) where {R<:BackgroundPolynomial}
    lhs, rhs = first(rules)
    if isequal(factor, lhs)
        return convert(R, _as_background_polynomial(rhs))
    end
    return _substitute_factor(R, factor, Base.tail(rules))
end

"""
    substitute_background(p::BackgroundPolynomial, rules::Pair...)

Substitute [`BackgroundField`](@ref) atoms in `p` by numeric or polynomial values.
"""
function substitute_background(
    p::BackgroundPolynomial{C}, rules::Vararg{Pair}
) where {C<:Number}
    isempty(rules) && return p
    R = promote_type(
        BackgroundPolynomial{C}, BackgroundPolynomial{_rules_coeff_type(rules)}
    )
    iszero(p) && return zero(R)
    result = zero(R)
    for (monomial, coeff) in p.terms
        term_val = convert(R, coeff)
        for factor in monomial.factors
            term_val = term_val * _substitute_factor(R, factor, rules)
            iszero(term_val) && break
        end
        result = result + term_val
    end
    return result
end

#########################
#   Term Collection
#########################

"""Combine `QMul` terms with identical canonical field vectors inside a `QAdd`."""
function collect_qadd_terms(q::QAdd{C,S}) where {C<:Number,S<:Statistics}
    acc = Dict{Vector{Field{S}},C}()
    order_keys = Vector{Field{S}}[]
    for term in q.arguments
        iszero(term) && continue
        key = term.args_nc
        if haskey(acc, key)
            acc[key] = _simplify(acc[key] + term.arg_c)
        else
            push!(order_keys, key)
            acc[key] = _simplify(term.arg_c)
        end
    end
    out = QMul{C,S}[]
    for key in order_keys
        coeff = acc[key]
        iszero(coeff) && continue
        push!(out, presorted_qmul(coeff, copy(key)))
    end
    return normalized_add(out)
end

#########################
# Shifted Interactions
#########################

"""
$(DocStringExtensions.TYPEDEF)

Interaction Lagrangian obtained after shifting one or more fields by a classical condensate
background (`ψ → φ + δψ`).

Unlike [`InteractionLagrangian`](@ref), individual fluctuation monomials need not carry equal
numbers of barred and unbarred quantum fields because the missing U(1) charge is carried by
the background field polynomial in the coefficient. `ShiftedInteractionLagrangian` is accepted
directly by [`TwoPIEffectiveAction`](@ref) when all monomials share a common fluctuation degree
(for example the Beliaev--Landau cubic sector `L₃`).

# Fields
$(DocStringExtensions.FIELDS)
"""
struct ShiftedInteractionLagrangian{C<:Number,S<:Statistics} <:
       AbstractSingleInteraction{C,S}
    "Expanded shifted Lagrangian expression."
    lagrangian::QAdd{C,S}
    "Physical field families appearing in the fluctuation fields."
    families::Vector{FieldFamily{S}}
    "Bulk position of the interaction."
    position::Position
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
end

function ShiftedInteractionLagrangian(
    expr::Union{QMul{C,S},QAdd{C,S}}, parameter=DEFAULT_PARAMETER
) where {C<:Number,S<:Statistics}
    expression = collect_qadd_terms(normalize_interaction(expr))
    is_bulk(expression) ||
        throw(ArgumentError("a shifted interaction Lagrangian only accepts bulk terms"))
    is_physical(expression) ||
        throw(ArgumentError("a shifted interaction Lagrangian only accepts physical terms"))
    fluct_fields = allfields(expression)
    pos = isempty(fluct_fields) ? Bulk(1) : position(first(fluct_fields))
    return ShiftedInteractionLagrangian{C,S}(
        expression, interaction_families(expression), pos, parameter_monomial(parameter)
    )
end

position(L::ShiftedInteractionLagrangian) = L.position
parameters(L::ShiftedInteractionLagrangian) = L.parameter

function Base.isequal(
    a::ShiftedInteractionLagrangian{C1,S}, b::ShiftedInteractionLagrangian{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a.lagrangian, b.lagrangian) &&
           isequal(a.families, b.families) &&
           isequal(a.position, b.position) &&
           isequal(a.parameter, b.parameter)
end
function Base.:(==)(
    a::ShiftedInteractionLagrangian{C1,S}, b::ShiftedInteractionLagrangian{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(L::ShiftedInteractionLagrangian, h::UInt)
    return hash(
        ShiftedInteractionLagrangian,
        hash(L.parameter, hash(L.position, hash(L.families, hash(L.lagrangian, h)))),
    )
end
field_families(L::ShiftedInteractionLagrangian) = copy(L.families)
statistics(::ShiftedInteractionLagrangian{C,S}) where {C,S} = S

function target_family(L::ShiftedInteractionLagrangian)
    length(L.families) == 1 || throw(
        ArgumentError(
            "a shifted interaction with multiple field families requires an explicit target",
        ),
    )
    return only(L.families)
end

function target_family(
    L::ShiftedInteractionLagrangian{C,S}, target::FieldFamily{S}
) where {C,S}
    target in L.families ||
        throw(ArgumentError("target field family is not in the shifted interaction"))
    return target
end

function target_family(
    L::ShiftedInteractionLagrangian{C,Mixed}, target::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion}}
    return target_family(L, promote_family(Mixed, target))
end

function (L::ShiftedInteractionLagrangian)(i::Int)
    new_lagrangian = set_position(L.lagrangian, Bulk(i))
    return ShiftedInteractionLagrangian(new_lagrangian, parameters(L))
end

function differentiate_background(
    L::ShiftedInteractionLagrangian{BackgroundPolynomial{C},S}, var::BackgroundField
) where {C<:Number,S<:Statistics}
    return ShiftedInteractionLagrangian(
        differentiate_background(L.lagrangian, var), parameters(L)
    )
end

function set_quantum_background_zero(
    L::ShiftedInteractionLagrangian{BackgroundPolynomial{C},S}
) where {C<:Number,S<:Statistics}
    return ShiftedInteractionLagrangian(
        set_quantum_background_zero(L.lagrangian), parameters(L)
    )
end

#########################
#     shift_field
#########################

struct _FieldShiftRule{C<:Number,S<:Statistics}
    family::FieldFamily{S}
    keldysh::KeldyshIndex.T
    unbarred_bg::BackgroundPolynomial{C}
end

@inline _bg_coeff_type(::Type{BackgroundField}) = Int
@inline _bg_coeff_type(::Type{Symbol}) = Int
@inline _bg_coeff_type(::Type{<:CSym}) = Int
@inline _bg_coeff_type(::Type{BackgroundPolynomial{C}}) where {C<:Number} = C
@inline _bg_coeff_type(::Type{C}) where {C<:Number} = C
@inline function _bg_coeff_type(::Type{Tuple{A,B}}) where {A,B}
    return promote_type(_bg_coeff_type(A), _bg_coeff_type(B))
end

@inline _rules_coeff_type(::Tuple{}) = Int
@inline function _rules_coeff_type(rules::Tuple{Pair{L,R},Vararg{Pair}}) where {L,R}
    return promote_type(_bg_coeff_type(R), _rules_coeff_type(Base.tail(rules)))
end

function _normalize_shift_bg(
    ::Type{C}, val::BackgroundField, ::KeldyshIndex.T, ::Bool
) where {C<:Number}
    return convert(BackgroundPolynomial{C}, BackgroundPolynomial(val))
end
function _normalize_shift_bg(
    ::Type{C}, val::BackgroundPolynomial, ::KeldyshIndex.T, ::Bool
) where {C<:Number}
    return convert(BackgroundPolynomial{C}, val)
end
function _normalize_shift_bg(
    ::Type{C}, val::Number, ::KeldyshIndex.T, ::Bool
) where {C<:Number}
    return BackgroundPolynomial{C}(val)
end
function _normalize_shift_bg(
    ::Type{C}, val::Symbol, keldysh::KeldyshIndex.T, is_real::Bool
) where {C<:Number}
    return convert(
        BackgroundPolynomial{C},
        BackgroundPolynomial(BackgroundField(val, keldysh; is_real)),
    )
end
function _normalize_shift_bg(
    ::Type{C}, val::CSym, keldysh::KeldyshIndex.T, is_real::Bool
) where {C<:Number}
    return convert(
        BackgroundPolynomial{C},
        BackgroundPolynomial(BackgroundField(val, keldysh; is_real)),
    )
end

function _push_shift_rule!(
    out::Vector{_FieldShiftRule{C,S}}, rule::_FieldShiftRule{C,S}
) where {C<:Number,S<:Statistics}
    for existing in out
        if isequal(existing.family, rule.family) && existing.keldysh === rule.keldysh
            throw(
                ArgumentError(
                    "duplicate shift rule for field family $(name(rule.family)) with Keldysh index $(rule.keldysh)",
                ),
            )
        end
    end
    push!(out, rule)
    return out
end

function _append_shift_rule!(
    out::Vector{_FieldShiftRule{C,S}}, rule::Pair{Field{SF},R}, ::Bool, is_real::Bool
) where {C<:Number,S<:Statistics,SF<:Statistics,R}
    lhs, rhs = rule
    fam = if S === Mixed
        promote_family(Mixed, field_family(lhs))
    elseif SF === S
        field_family(lhs)
    else
        throw(ArgumentError("shift rule statistics do not match the expression"))
    end
    is_fermionic(fam) && throw(
        ArgumentError(
            "cannot shift fermionic field family $(name(fam)) by a commuting classical background",
        ),
    )
    eff_real = is_real || is_self_conjugate(fam)
    bg = _normalize_shift_bg(C, rhs, keldysh_index(lhs), eff_real)
    unbarred_bg = is_unbarred(lhs) ? bg : conj(bg)
    return _push_shift_rule!(
        out, _FieldShiftRule{C,S}(fam, keldysh_index(lhs), unbarred_bg)
    )
end

function _append_shift_rule!(
    out::Vector{_FieldShiftRule{C,S}},
    rule::Pair{FieldFamily{SF},Tuple{A,B}},
    ::Bool,
    is_real::Bool,
) where {C<:Number,S<:Statistics,SF<:Statistics,A,B}
    lhs, rhs = rule
    fam = if S === Mixed
        promote_family(Mixed, lhs)
    elseif SF === S
        lhs
    else
        throw(ArgumentError("shift rule statistics do not match the expression"))
    end
    is_fermionic(fam) && throw(
        ArgumentError(
            "cannot shift fermionic field family $(name(fam)) by a commuting classical background",
        ),
    )
    eff_real = is_real || is_self_conjugate(fam)
    bg_c = _normalize_shift_bg(C, rhs[1], Classical, eff_real)
    bg_q = _normalize_shift_bg(C, rhs[2], Quantum, eff_real)
    _push_shift_rule!(out, _FieldShiftRule{C,S}(fam, Classical, bg_c))
    _push_shift_rule!(out, _FieldShiftRule{C,S}(fam, Quantum, bg_q))
    return out
end

function _append_shift_rule!(
    out::Vector{_FieldShiftRule{C,S}},
    rule::Pair{FieldFamily{SF},R},
    quantum::Bool,
    is_real::Bool,
) where {C<:Number,S<:Statistics,SF<:Statistics,R}
    lhs, rhs = rule
    fam = if S === Mixed
        promote_family(Mixed, lhs)
    elseif SF === S
        lhs
    else
        throw(ArgumentError("shift rule statistics do not match the expression"))
    end
    is_fermionic(fam) && throw(
        ArgumentError(
            "cannot shift fermionic field family $(name(fam)) by a commuting classical background",
        ),
    )
    eff_real = is_real || is_self_conjugate(fam)
    bg_c = _normalize_shift_bg(C, rhs, Classical, eff_real)
    _push_shift_rule!(out, _FieldShiftRule{C,S}(fam, Classical, bg_c))
    if quantum && (rhs isa Symbol || rhs isa CSym)
        bg_q = _normalize_shift_bg(C, rhs, Quantum, eff_real)
        _push_shift_rule!(out, _FieldShiftRule{C,S}(fam, Quantum, bg_q))
    end
    return out
end

function _append_shift_rules!(
    out::Vector{_FieldShiftRule{C,S}}, ::Tuple{}, ::Bool, ::Bool
) where {C<:Number,S<:Statistics}
    return out
end

function _append_shift_rules!(
    out::Vector{_FieldShiftRule{C,S}},
    rules::Tuple{Pair,Vararg{Pair}},
    quantum::Bool,
    is_real::Bool,
) where {C<:Number,S<:Statistics}
    _append_shift_rule!(out, first(rules), quantum, is_real)
    return _append_shift_rules!(out, Base.tail(rules), quantum, is_real)
end

function _parse_shift_rules(
    ::Type{S}, rules::Tuple; quantum::Bool=true, is_real::Bool=false
) where {S<:Statistics}
    isempty(rules) && throw(ArgumentError("shift_field requires at least one shift rule"))
    C = _rules_coeff_type(rules)
    out = _FieldShiftRule{C,S}[]
    return _append_shift_rules!(out, rules, quantum, is_real)
end

function _shift_single_field(
    f::Field{S}, rules::Vector{_FieldShiftRule{C,S}}
)::QAdd{BackgroundPolynomial{C},S} where {C<:Number,S<:Statistics}
    # A spatially/temporally uniform background has vanishing derivatives.
    if isempty(derivative_multiindex(f))
        for rule in rules
            if isequal(field_family(f), rule.family) && keldysh_index(f) === rule.keldysh
                bg = is_unbarred(f) ? rule.unbarred_bg : conj(rule.unbarred_bg)
                return if iszero(bg)
                    normalized_add(
                        QMul{BackgroundPolynomial{C},S}[canonical_qmul(
                            one(BackgroundPolynomial{C}), Field{S}[f]
                        )],
                    )
                else
                    (bg + f)
                end
            end
        end
    end
    return normalized_add(
        QMul{BackgroundPolynomial{C},S}[canonical_qmul(
            one(BackgroundPolynomial{C}), Field{S}[f]
        )],
    )
end

function _shift_qmul(
    term::QMul{C1,S}, rules::Vector{_FieldShiftRule{C2,S}}
) where {C1<:Number,C2<:Number,S<:Statistics}
    P = promote_type(C1, BackgroundPolynomial{C2})
    acc = normalized_add(QMul{P,S}[canonical_qmul(convert(P, term.arg_c), Field{S}[])])
    for f in term.args_nc
        factor = _shift_single_field(f, rules)
        acc = acc * factor
    end
    return acc
end

"""
    shift_field(expr, rules...; quantum=true, is_real=false)

Substitute one or more bosonic quantum fields by a spacetime-uniform classical background
condensate plus fluctuations, `ψ → φ + δψ`, expanding the expression and collecting like
fluctuation monomials. Shifting a fermionic field by a commuting c-number background throws
`ArgumentError`.

Rules can be specified as:
- `family => :φ` (or `@syms φ`): shifts `family[Classical] → φ_c + δψ_c` and, when
  `quantum=true`, `family[Quantum] → φ_q + δψ_q`; barred fields automatically receive `conj(φ)`.
- `family => (φ_c, φ_q)`: explicit classical and quantum background values.
- `family => val` (where `val` is a `Number`, `BackgroundField`, or `BackgroundPolynomial`):
  shifts only `family[Classical] → val + δψ_c` (leaving `family[Quantum]` unshifted).
- `field => bg`: shifts a specific Keldysh component `field` and its `bar` partner.

Set `is_real=true` for a real scalar background (`bar(φ) == φ`). When applied to an
[`InteractionLagrangian`](@ref) or [`ChargedInteractionLagrangian`](@ref), returns a
shifted interaction Lagrangian that can be decomposed with [`classical_lagrangian`](@ref)
and [`fluctuation_sector`](@ref) or passed to [`TwoPIEffectiveAction`](@ref) and
[`one_point_eom`](@ref).

See also [`BackgroundField`](@ref), [`set_quantum_background_zero`](@ref).
"""
function shift_field(
    f::Field{S}, rules::Vararg{Pair}; quantum::Bool=true, is_real::Bool=false
) where {S<:Statistics}
    parsed = _parse_shift_rules(S, rules; quantum, is_real)
    return collect_qadd_terms(_shift_single_field(f, parsed))
end

function shift_field(
    q::QMul{C,S}, rules::Vararg{Pair}; quantum::Bool=true, is_real::Bool=false
) where {C<:Number,S<:Statistics}
    parsed = _parse_shift_rules(S, rules; quantum, is_real)
    return collect_qadd_terms(_shift_qmul(q, parsed))
end

function _shift_qadd(
    q::QAdd{C1,S}, parsed::Vector{_FieldShiftRule{C2,S}}
) where {C1<:Number,C2<:Number,S<:Statistics}
    P = promote_type(C1, BackgroundPolynomial{C2})
    out = QMul{P,S}[]
    for term in q.arguments
        shifted = _shift_qmul(term, parsed)
        for st in shifted.arguments
            push!(out, convert_mul(P, st))
        end
    end
    return collect_qadd_terms(normalized_add(out))
end

function shift_field(
    q::QAdd{C,S}, rules::Vararg{Pair}; quantum::Bool=true, is_real::Bool=false
) where {C<:Number,S<:Statistics}
    parsed = _parse_shift_rules(S, rules; quantum, is_real)
    return _shift_qadd(q, parsed)
end

function shift_field(
    L::Union{
        InteractionLagrangian{C,S},
        ChargedInteractionLagrangian{C,S},
        ShiftedInteractionLagrangian{C,S},
    },
    rules::Vararg{Pair};
    quantum::Bool=true,
    is_real::Bool=false,
) where {C<:Number,S<:Statistics}
    shifted = shift_field(L.lagrangian, rules...; quantum, is_real)
    return ShiftedInteractionLagrangian(shifted, parameters(L))
end

#########################
#  Fluctuation Sectors
#########################

"""
    classical_lagrangian(expr)

Extract the zero-fluctuation (pure background) part ``L_0(\\varphi)`` of a shifted field
expression or shifted interaction Lagrangian.

See also [`shift_field`](@ref), [`fluctuation_sector`](@ref).
"""
function classical_lagrangian(q::QAdd{C,S}) where {C<:Number,S<:Statistics}
    acc = zero(C)
    for term in q.arguments
        isempty(term.args_nc) && (acc = _simplify(acc + term.arg_c))
    end
    return acc
end

function classical_lagrangian(L::ShiftedInteractionLagrangian)
    return classical_lagrangian(L.lagrangian)
end

"""
    fluctuation_sector(expr, degree::Int; physical_background=false)

Extract the homogeneous sector of `expr` containing exactly `degree` fluctuation fields.
When `physical_background=true`, quantum background components are set to zero first.
On a shifted interaction Lagrangian with `degree >= 1`, returns a shifted interaction
suitable for [`TwoPIEffectiveAction`](@ref).

See also [`shift_field`](@ref), [`classical_lagrangian`](@ref).
"""
function fluctuation_sector(
    q::QAdd{C,S}, degree::Int; physical_background::Bool=false
) where {C<:Number,S<:Statistics}
    degree >= 0 || throw(ArgumentError("fluctuation degree must be non-negative"))
    source = if physical_background && C <: BackgroundPolynomial
        set_quantum_background_zero(q)
    else
        q
    end
    selected = QMul{C,S}[
        term for term in source.arguments if length(term.args_nc) == degree
    ]
    return collect_qadd_terms(normalized_add(selected))
end

function fluctuation_sector(
    L::ShiftedInteractionLagrangian{C,S}, degree::Int; physical_background::Bool=false
) where {C<:Number,S<:Statistics}
    degree >= 1 || throw(
        ArgumentError(
            "fluctuation_sector on a ShiftedInteractionLagrangian requires degree >= 1; use classical_lagrangian for degree 0",
        ),
    )
    sector = fluctuation_sector(L.lagrangian, degree; physical_background)
    return ShiftedInteractionLagrangian(sector, parameters(L))
end

#########################
#   1-Point EOM / HFP
#########################

# Classification of an equal-time two-field tadpole contraction.
@enumx TadpoleKind::UInt8 begin
    Normal = 0
    Anomalous = 1
    AnomalousBar = 2
end

"""
$(DocStringExtensions.TYPEDEF)

Single equal-time two-field tadpole contraction appearing in the one-loop condensate equation
of motion (for example normal density `G^K(x,x)` or anomalous pairing `F^K(x,x)`).

# Fields
$(DocStringExtensions.FIELDS)
"""
struct TadpoleTerm{S<:Statistics}
    "Contracted pair of fluctuation fields."
    contraction::Contraction{S}
    "Whether the pairing is normal (`ψ bar(ψ)`), anomalous (`ψ ψ`), or conjugate anomalous (`bar(ψ) bar(ψ)`)."
    kind::TadpoleKind.T
    "Keldysh propagator channel (`Keldysh`, `Retarded`, or `Advanced`)."
    edgetype::PropagatorType.T
end

function Base.isequal(a::TadpoleTerm{S}, b::TadpoleTerm{S}) where {S<:Statistics}
    return a.kind === b.kind &&
           a.edgetype === b.edgetype &&
           isequal(a.contraction, b.contraction)
end
Base.:(==)(a::TadpoleTerm{S}, b::TadpoleTerm{S}) where {S<:Statistics} = isequal(a, b)
function Base.hash(t::TadpoleTerm, h::UInt)
    return hash(TadpoleTerm, hash(t.edgetype, hash(t.kind, hash(t.contraction, h))))
end

function Base.show(io::IO, t::TadpoleTerm)
    prefix = if t.kind === TadpoleKind.Normal
        "G"
    elseif t.kind === TadpoleKind.Anomalous
        "F"
    else
        "F̄"
    end
    chan = if t.edgetype === PropagatorType.Keldysh
        "K"
    elseif t.edgetype === PropagatorType.Retarded
        "R"
    elseif t.edgetype === PropagatorType.Advanced
        "A"
    else
        "S"
    end
    write(io, prefix, "^", chan, "(", string(name(t.contraction.out)), ")")
    return nothing
end

function _tadpole_orientation_and_pair(a::Field{S}, b::Field{S}) where {S<:Statistics}
    if is_self_conjugate(a)
        if is_bosonic(a)
            if keldysh_index(a) === Quantum && keldysh_index(b) === Classical
                return TadpoleKind.Normal, b, a
            elseif keldysh_index(a) === keldysh_index(b) && isless(b, a)
                return TadpoleKind.Normal, b, a
            end
            return TadpoleKind.Normal, a, b
        else
            if keldysh_index(a) === Two && keldysh_index(b) === One
                return TadpoleKind.Normal, b, a
            elseif keldysh_index(a) === keldysh_index(b) && isless(b, a)
                return TadpoleKind.Normal, b, a
            end
            return TadpoleKind.Normal, a, b
        end
    elseif is_unbarred(a) && is_barred(b)
        return TadpoleKind.Normal, a, b
    elseif is_barred(a) && is_unbarred(b)
        return TadpoleKind.Normal, b, a
    elseif is_unbarred(a) && is_unbarred(b)
        return isless(a, b) ? (TadpoleKind.Anomalous, a, b) : (TadpoleKind.Anomalous, b, a)
    else
        return if isless(a, b)
            (TadpoleKind.AnomalousBar, a, b)
        else
            (TadpoleKind.AnomalousBar, b, a)
        end
    end
end

function _is_valid_tadpole(
    a::Field{S}, b::Field{S}, physical::Bool
)::Bool where {S<:Statistics}
    same_field_family(a, b) || return false
    kind, out_f, in_f = _tadpole_orientation_and_pair(a, b)
    reg_diff = Int(regularisation(out_f)) - Int(regularisation(in_f))
    if is_bosonic(out_f)
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === Quantum && k2 === Quantum
            return false
        elseif k1 === Classical && k2 === Classical
            return true
        elseif k1 === Classical && k2 === Quantum
            # Equal-time G^R(t + ε_out, t + ε_in) vanishes on the physical manifold unless ε_out > ε_in.
            return !physical || reg_diff > 0
        else
            # Equal-time G^A(t + ε_out, t + ε_in) vanishes on the physical manifold unless ε_out < ε_in.
            return !physical || reg_diff < 0
        end
    elseif is_self_conjugate(out_f)
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === Two && k2 === Two
            return false
        elseif k1 === One && k2 === One
            return true
        elseif k1 === One && k2 === Two
            return !physical || reg_diff > 0
        else
            return !physical || reg_diff < 0
        end
    else
        kind === TadpoleKind.Normal || return false
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === Two && k2 === One
            return false
        elseif k1 === One && k2 === Two
            return true
        elseif k1 === One && k2 === One
            return !physical || reg_diff > 0
        else
            return !physical || reg_diff < 0
        end
    end
end

function _build_tadpole_term(a::Field{S}, b::Field{S})::TadpoleTerm{S} where {S<:Statistics}
    kind, out_f, in_f = _tadpole_orientation_and_pair(a, b)
    edgetype = if is_bosonic(out_f)
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === Classical && k2 === Classical
            PropagatorType.Keldysh
        elseif k1 === Classical && k2 === Quantum
            PropagatorType.Retarded
        else
            PropagatorType.Advanced
        end
    elseif is_self_conjugate(out_f)
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === One && k2 === One
            PropagatorType.Keldysh
        elseif k1 === One && k2 === Two
            PropagatorType.Retarded
        else
            PropagatorType.Advanced
        end
    else
        k1, k2 = keldysh_index(out_f), keldysh_index(in_f)
        if k1 === One && k2 === Two
            PropagatorType.Keldysh
        elseif k1 === One && k2 === One
            PropagatorType.Retarded
        else
            PropagatorType.Advanced
        end
    end
    return TadpoleTerm{S}(Contraction(out_f, in_f), kind, edgetype)
end

"""
$(DocStringExtensions.TYPEDEF)

One-point condensate equation of motion ``\\langle \\delta S / \\delta \\varphi_q \\rangle|_{\\varphi_q = 0}``
decomposed into its tree-level classical part (e.g. Gross--Pitaevskii) and one-loop equal-time
fluctuation tadpoles (e.g. Hartree--Fock--Popov normal and anomalous densities).

# Fields
$(DocStringExtensions.FIELDS)
"""
struct OnePointEOM{C<:Number,S<:Statistics}
    "Tree-level classical contribution at `φ_q = 0`."
    tree::BackgroundPolynomial{C}
    "One-loop equal-time tadpole contractions with exact background polynomial coefficients."
    tadpoles::Dict{TadpoleTerm{S},BackgroundPolynomial{C}}
    "Quantum background variable with respect to which the action was differentiated."
    variable::BackgroundField
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
end

"""Return the tree-level classical contribution of a [`OnePointEOM`](@ref)."""
tree_level_eom(eom::OnePointEOM) = eom.tree

"""Return a copy of the one-loop equal-time tadpole map of a [`OnePointEOM`](@ref)."""
tadpole_terms(eom::OnePointEOM) = copy(eom.tadpoles)

parameters(eom::OnePointEOM) = eom.parameter
statistics(::OnePointEOM{C,S}) where {C,S} = S
Base.pairs(eom::OnePointEOM) = pairs(eom.tadpoles)

function Base.isequal(
    a::OnePointEOM{C1,S}, b::OnePointEOM{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a.tree, b.tree) &&
           isequal(a.tadpoles, b.tadpoles) &&
           isequal(a.variable, b.variable) &&
           isequal(a.parameter, b.parameter)
end
function Base.:(==)(
    a::OnePointEOM{C1,S}, b::OnePointEOM{C2,S}
) where {C1<:Number,C2<:Number,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(eom::OnePointEOM, h::UInt)
    return hash(
        OnePointEOM,
        hash(eom.parameter, hash(eom.variable, hash(eom.tadpoles, hash(eom.tree, h)))),
    )
end

"""
$(DocStringExtensions.TYPEDEF)

Two-particle-irreducible condensate equation of motion contribution
``\\delta \\Gamma_2[\\varphi, G] / \\delta \\varphi_q |_{\\varphi_q = 0}`` obtained by
differentiating a [`TwoPIEffectiveAction`](@ref) with respect to a quantum background field.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct TwoPIOnePointEOM{C<:Number,S<:Statistics,O,E,E2}
    "2PI vacuum diagrams with coefficients differentiated with respect to `variable` at `φ_q = 0`."
    diagrams::Dict{TwoPIDiagram{S,E,E2},BackgroundPolynomial{C}}
    "Quantum background variable with respect to which Γ₂ was differentiated."
    variable::BackgroundField
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "Physical field families appearing in Γ₂."
    families::Vector{FieldFamily{S}}
end

"""Return a copy of the differentiated 2PI condensate EOM diagram map."""
twopi_eom_terms(eom::TwoPIOnePointEOM) = copy(eom.diagrams)

order(::TwoPIOnePointEOM{C,S,O}) where {C,S,O} = O
statistics(::TwoPIOnePointEOM{C,S}) where {C,S} = S
parameters(eom::TwoPIOnePointEOM) = eom.parameter
field_families(eom::TwoPIOnePointEOM) = copy(eom.families)
Base.length(eom::TwoPIOnePointEOM) = length(eom.diagrams)
Base.iszero(eom::TwoPIOnePointEOM) = isempty(eom.diagrams)
Base.pairs(eom::TwoPIOnePointEOM) = pairs(eom.diagrams)

function Base.isequal(
    a::TwoPIOnePointEOM{C1,S,O1,E,E2}, b::TwoPIOnePointEOM{C2,S,O2,E,E2}
) where {C1<:Number,C2<:Number,S<:Statistics,O1,O2,E,E2}
    return O1 == O2 &&
           isequal(a.diagrams, b.diagrams) &&
           isequal(a.variable, b.variable) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.families, b.families)
end
function Base.:(==)(
    a::TwoPIOnePointEOM{C1,S,O1,E,E2}, b::TwoPIOnePointEOM{C2,S,O2,E,E2}
) where {C1<:Number,C2<:Number,S<:Statistics,O1,O2,E,E2}
    return isequal(a, b)
end
function Base.hash(eom::TwoPIOnePointEOM{C,S,O}, h::UInt) where {C,S,O}
    return hash(
        TwoPIOnePointEOM,
        hash(
            O,
            hash(
                eom.families, hash(eom.parameter, hash(eom.variable, hash(eom.diagrams, h)))
            ),
        ),
    )
end

"""
    one_point_eom(L_shifted, var::BackgroundField; physical=true)
    one_point_eom(Γ2::TwoPIEffectiveAction, var::BackgroundField; physical=true)

Compute the one-point condensate equation of motion at vanishing quantum background.

Differentiates with respect to the quantum background field `var` (for example `bar(φ_q)`
for a complex boson or `φ_q` for a real scalar) and evaluates at `φ_q = 0`.

- On a shifted interaction Lagrangian (or field expression), returns the tree-level
  classical term (`L_0`) together with one-loop Wick-contracted fluctuation tadpoles
  (`⟨L_2⟩`, carrying the propagator factor `i` from `⟨ψ bar(ψ)⟩ = i G`).
- On a [`TwoPIEffectiveAction`](@ref), returns the differentiated 2PI vacuum diagrams
  evaluated at `φ_q = 0`, projected onto the physical Keldysh propagator manifold when
  `physical=true`.

See also [`shift_field`](@ref), [`BackgroundField`](@ref), [`TwoPIEffectiveAction`](@ref).
"""
function one_point_eom(
    q::QAdd{BackgroundPolynomial{C},S},
    var::BackgroundField;
    parameter=DEFAULT_PARAMETER,
    physical::Bool=true,
) where {C<:Number,S<:Statistics}
    diff_expr = set_quantum_background_zero(differentiate_background(q, var))
    D = promote_type(C, ComplexRationals)
    tree = convert(BackgroundPolynomial{D}, classical_lagrangian(diff_expr))
    tadpoles = Dict{TadpoleTerm{S},BackgroundPolynomial{D}}()

    for term in diff_expr.arguments
        length(term.args_nc) == 2 || continue
        a, b = term.args_nc[1], term.args_nc[2]
        _is_valid_tadpole(a, b, physical) || continue
        tadpole = _build_tadpole_term(a, b)
        # Each two-field expectation value ⟨ψ_a ψ_b⟩ carries a factor of `i` in KC's convention.
        coeff = _simplify(
            convert(BackgroundPolynomial{D}, im) *
            convert(BackgroundPolynomial{D}, term.arg_c),
        )
        iszero(coeff) && continue
        combined = _simplify(get(tadpoles, tadpole, zero(BackgroundPolynomial{D})) + coeff)
        if iszero(combined)
            delete!(tadpoles, tadpole)
        else
            tadpoles[tadpole] = combined
        end
    end

    return OnePointEOM{D,S}(tree, tadpoles, var, parameter_monomial(parameter))
end

function one_point_eom(
    L::ShiftedInteractionLagrangian{BackgroundPolynomial{C},S},
    var::BackgroundField;
    physical::Bool=true,
) where {C<:Number,S<:Statistics}
    return one_point_eom(L.lagrangian, var; parameter=parameters(L), physical)
end

function one_point_eom(
    Γ::TwoPIEffectiveAction{BackgroundPolynomial{C},S,O,E,E2},
    var::BackgroundField;
    physical::Bool=true,
) where {C<:Number,S<:Statistics,O,E,E2}
    diagrams = Dict{TwoPIDiagram{S,E,E2},BackgroundPolynomial{C}}()
    for (diagram, coeff) in Γ.diagrams
        dcoeff = set_quantum_background_zero(differentiate_background(coeff, var))
        iszero(dcoeff) && continue
        if physical && !_twopi_nambu_internal_is_physical(twopi_contractions(diagram))
            continue
        end
        diagrams[diagram] = dcoeff
    end
    return TwoPIOnePointEOM{C,S,O,E,E2}(diagrams, var, Γ.parameter, copy(Γ.families))
end
