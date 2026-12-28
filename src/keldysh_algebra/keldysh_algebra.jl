#########################
#      FieldFamily
#########################

"""
    FieldFamily{S}

Physical field identity shared by all Keldysh components.
"""
struct FieldFamily{S<:Statistics}
    name::Symbol
    indices::FieldIndices
    stats::FieldStatistics.T
    self_conjugate::Bool
    charge::Int
    kind::FieldKindTag.T
    traits::FieldTraitFlags

    function FieldFamily{S}(
        name::Symbol,
        indices::FieldIndices,
        stats::FieldStatistics.T,
        self_conjugate::Bool,
        charge::Int,
        kind::FieldKindTag.T=_default_field_kind_tag(stats, self_conjugate),
        traits::FieldTraitFlags=_default_field_traits(kind),
    ) where {S<:Statistics}
        self_conjugate &&
            charge != 0 &&
            throw(
                ArgumentError("real/self-conjugate fields must have charge 0, got $charge")
            )
        return new{S}(name, indices, stats, self_conjugate, charge, kind, traits)
    end
end

default_field_statistics(::Type{Boson}) = FieldStatistics.Bosonic
default_field_statistics(::Type{Fermion}) = FieldStatistics.Fermionic
function default_field_statistics(::Type{Mixed})
    return throw(
        ArgumentError(
            "individual field families must be declared as Boson or Fermion; Mixed is produced automatically by algebra promotion",
        ),
    )
end

promote_statistics(::Type{S}, ::Type{S}) where {S<:Statistics} = S
promote_statistics(::Type{<:Statistics}, ::Type{<:Statistics}) = Mixed

promote_family(::Type{S}, f::FieldFamily{S}) where {S<:Statistics} = f
function promote_family(::Type{Mixed}, f::FieldFamily{S}) where {S<:Statistics}
    return FieldFamily{Mixed}(
        f.name, f.indices, f.stats, f.self_conjugate, f.charge, f.kind, f.traits
    )
end

function FieldFamily{S}(
    name::Symbol, indices::FieldIndices, stats::FieldStatistics.T, self_conjugate::Bool
) where {S<:Statistics}
    return FieldFamily{S}(name, indices, stats, self_conjugate, self_conjugate ? 0 : 1)
end
function FieldFamily{S}(
    name::Symbol, indices::FieldIndices, stats::FieldStatistics.T
) where {S<:Statistics}
    return FieldFamily{S}(name, indices, stats, false, 1)
end
function FieldFamily{S}(
    name::Symbol,
    indices::FieldIndices;
    self_conjugate::Bool=false,
    real::Bool=self_conjugate,
    charge::Int=(real ? 0 : 1),
    kind::FieldKindTag.T=_default_field_kind_tag(default_field_statistics(S), real),
    traits::FieldTraitFlags=_default_field_traits(kind),
) where {S<:Statistics}
    return FieldFamily{S}(
        name, indices, default_field_statistics(S), real, charge, kind, traits
    )
end
function FieldFamily{S}(
    name::Symbol;
    self_conjugate::Bool=false,
    real::Bool=self_conjugate,
    charge::Int=(real ? 0 : 1),
    kind::FieldKindTag.T=_default_field_kind_tag(default_field_statistics(S), real),
    traits::FieldTraitFlags=_default_field_traits(kind),
) where {S<:Statistics}
    return FieldFamily{S}(
        name, FieldIndices(), default_field_statistics(S), real, charge, kind, traits
    )
end
function FieldFamily(
    name::Symbol,
    ::Type{S};
    indices::FieldIndices=FieldIndices(),
    self_conjugate::Bool=false,
    real::Bool=self_conjugate,
    charge::Int=(real ? 0 : 1),
    kind::FieldKindTag.T=_default_field_kind_tag(default_field_statistics(S), real),
    traits::FieldTraitFlags=_default_field_traits(kind),
) where {S<:Statistics}
    return FieldFamily{S}(
        name, indices, default_field_statistics(S), real, charge, kind, traits
    )
end

field_kind_tag(f::FieldFamily) = f.kind

function make_field_family(
    name::Symbol,
    ::Type{K};
    indices::FieldIndices=FieldIndices(),
    charge::Union{Nothing,Int}=nothing,
) where {K<:AbstractFieldKind}
    is_ferm = exchange_statistics(K) isa GrassmannExchange
    is_real = conjugation_structure(K) isa RealConjugation
    S = is_ferm ? Fermion : Boson
    ch = charge === nothing ? (is_real ? 0 : 1) : charge
    traits = _field_traits_from_kind(K)
    ktag = if traits.causal == CAUSAL_STATIC_DISORDER
        FieldKindTag.QuenchedDisorder
    elseif is_ferm && traits.kms == KMS_PERIODIC
        FieldKindTag.Ghost
    elseif is_ferm && traits.kms == KMS_TWISTED
        FieldKindTag.PopovFedotov
    elseif !is_ferm && traits.kms == KMS_CLASSICAL_FDT
        FieldKindTag.MSR
    elseif is_ferm
        is_real ? FieldKindTag.Majorana : FieldKindTag.Fermion
    else
        is_real ? FieldKindTag.RealBoson : FieldKindTag.Boson
    end
    return FieldFamily{S}(name, indices; real=is_real, charge=ch, kind=ktag, traits=traits)
end

function make_field_family(
    name::Symbol,
    ::Type{S};
    self_conjugate::Bool=false,
    real::Bool=self_conjugate,
    charge::Int=(real ? 0 : 1),
    indices::FieldIndices=FieldIndices(),
) where {S<:Statistics}
    return FieldFamily{S}(name, indices; real, charge)
end
function make_field_family(
    name::Symbol, ::Type{RealBoson}; indices::FieldIndices=FieldIndices()
)
    return FieldFamily{Boson}(
        name, indices; real=true, charge=0, kind=FieldKindTag.RealBoson
    )
end
function make_field_family(
    name::Symbol, ::Type{Majorana}; indices::FieldIndices=FieldIndices()
)
    return FieldFamily{Fermion}(
        name, indices; real=true, charge=0, kind=FieldKindTag.Majorana
    )
end
function make_field_family(
    name::Symbol, ::Type{Ghost}; charge::Int=1, indices::FieldIndices=FieldIndices()
)
    return FieldFamily{Fermion}(name, indices; real=false, charge, kind=FieldKindTag.Ghost)
end
function make_field_family(
    name::Symbol,
    ::Type{QuenchedDisorder};
    variance=nothing,
    indices::FieldIndices=FieldIndices(),
)
    return FieldFamily{Boson}(
        name, indices; real=true, charge=0, kind=FieldKindTag.QuenchedDisorder
    )
end
function make_field_family(
    name::Symbol, ::Type{MSRField}; indices::FieldIndices=FieldIndices()
)
    return FieldFamily{Boson}(name, indices; real=true, charge=0, kind=FieldKindTag.MSR)
end
function make_field_family(
    name::Symbol, ::Type{PopovFedotov}; charge::Int=1, indices::FieldIndices=FieldIndices()
)
    return FieldFamily{Fermion}(
        name, indices; real=false, charge, kind=FieldKindTag.PopovFedotov
    )
end

"""
    real_field(name::Symbol, ::Type{S}=Boson; indices=FieldIndices())

Construct a self-conjugate `FieldFamily` with `bar(φ) == φ` (real scalar or phonon
for [`Boson`](@ref), Majorana fermion for [`Fermion`](@ref)).

# Examples

```jldoctest
julia> φ = KeldyshContraction.real_field(:φ);

julia> bar(φ[Classical]) == φ[Classical]
true
```

See also [`bar`](@ref).
"""
function real_field(
    name::Symbol, ::Type{S}=Boson; indices::FieldIndices=FieldIndices()
) where {S<:Statistics}
    return FieldFamily{S}(name, indices, default_field_statistics(S), true)
end

name(f::FieldFamily) = f.name
statistics(::FieldFamily{S}) where {S<:Statistics} = S
field_indices(f::FieldFamily) = f.indices
field_statistics(f::FieldFamily) = f.stats
is_bosonic(f::FieldFamily) = field_statistics(f) === FieldStatistics.Bosonic
is_fermionic(f::FieldFamily) = field_statistics(f) === FieldStatistics.Fermionic
"""Return whether a field family or field is self-conjugate (`bar(φ) == φ`)."""
is_self_conjugate(f::FieldFamily) = f.self_conjugate
"""Return the U(1) charge carried by a field family (`0` for real/self-conjugate fields)."""
field_charge(f::FieldFamily) = f.charge

@inline function exchange_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Fermion ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.Ghost ||
        tag === FieldKindTag.PopovFedotov
        return GrassmannExchange()
    end
    return CommutingExchange()
end

@inline function exchange_statistics(f::FieldFamily)
    return f.stats === FieldStatistics.Fermionic ? GrassmannExchange() : CommutingExchange()
end

@inline function causal_structure(tag::FieldKindTag.T)
    tag === FieldKindTag.QuenchedDisorder && return StaticDisorderCausal()
    return DynamicalCausal()
end

@inline function causal_structure(t::FieldTraitFlags)
    if t.causal == CAUSAL_STATIC_DISORDER
        return StaticDisorderCausal()
    elseif t.causal == CAUSAL_INSTANTANEOUS
        return InstantaneousCausal()
    end
    return DynamicalCausal()
end

@inline causal_structure(f::FieldFamily) = causal_structure(f.traits)

@inline function conjugation_structure(tag::FieldKindTag.T)
    if tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Majorana ||
        tag === FieldKindTag.QuenchedDisorder ||
        tag === FieldKindTag.MSR
        return RealConjugation()
    end
    return ComplexConjugation()
end

@inline function conjugation_structure(f::FieldFamily)
    return f.self_conjugate ? RealConjugation() : ComplexConjugation()
end

@inline function kms_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Boson ||
        tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Ghost
        return PeriodicKMS()
    elseif tag === FieldKindTag.Fermion || tag === FieldKindTag.Majorana
        return AntiperiodicKMS()
    elseif tag === FieldKindTag.PopovFedotov
        return TwistedKMS(1 // 2)
    elseif tag === FieldKindTag.MSR
        return ClassicalFDT()
    else
        return NoKMS()
    end
end

@inline function kms_statistics(t::FieldTraitFlags)
    if t.kms == KMS_PERIODIC
        return PeriodicKMS()
    elseif t.kms == KMS_ANTIPERIODIC
        return AntiperiodicKMS()
    elseif t.kms == KMS_TWISTED
        return TwistedKMS(t.kms_phase)
    elseif t.kms == KMS_CLASSICAL_FDT
        return ClassicalFDT()
    else
        return NoKMS()
    end
end

@inline kms_statistics(f::FieldFamily) = kms_statistics(f.traits)

function Base.isequal(a::FieldFamily{S}, b::FieldFamily{S}) where {S<:Statistics}
    return isequal(name(a), name(b)) &&
           isequal(field_indices(a), field_indices(b)) &&
           field_statistics(a) === field_statistics(b) &&
           is_self_conjugate(a) == is_self_conjugate(b) &&
           field_charge(a) == field_charge(b) &&
           a.kind === b.kind &&
           isequal(a.traits, b.traits)
end
Base.:(==)(a::FieldFamily{S}, b::FieldFamily{S}) where {S<:Statistics} = isequal(a, b)
function Base.isless(a::FieldFamily{S}, b::FieldFamily{S}) where {S<:Statistics}
    name(a) == name(b) || return isless(name(a), name(b))
    isequal(field_indices(a), field_indices(b)) ||
        return isless(field_indices(a), field_indices(b))
    field_statistics(a) === field_statistics(b) ||
        return Int(field_statistics(a)) < Int(field_statistics(b))
    is_self_conjugate(a) == is_self_conjugate(b) ||
        return is_self_conjugate(a) < is_self_conjugate(b)
    field_charge(a) == field_charge(b) || return field_charge(a) < field_charge(b)
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    return isless(a.traits, b.traits)
end

#########################
#       Field{S}
#########################

"""
    Field{S}

Fundamental Keldysh path-integral field with statistics `S`.
"""
struct Field{S<:Statistics} <: QSym
    family::FieldFamily{S}
    orientation::Orientation.T
    keldysh::KeldyshIndex.T
    position::Position
    regularization::Regularization.T
    derivative::DerivativeMultiIndex
end

"""Construct a Keldysh component of a field family."""
function Field(
    family::FieldFamily{S},
    keldysh::KeldyshIndex.T,
    orientation::Orientation.T=Orientation.Unbarred,
    reg::Regularization.T=Regularization.Zero,
    pos::Position=Bulk(),
    derivative::DerivativeMultiIndex=DerivativeMultiIndex(),
) where {S<:Statistics}
    canon_orientation = is_self_conjugate(family) ? Orientation.Unbarred : orientation
    return Field{S}(family, canon_orientation, keldysh, pos, reg, derivative)
end

Base.getindex(family::FieldFamily, keldysh::KeldyshIndex.T) = Field(family, keldysh)

FieldFamily(f::Field) = f.family

promote_field(::Type{S}, f::Field{S}) where {S<:Statistics} = f
function promote_field(::Type{Mixed}, f::Field{S}) where {S<:Statistics}
    return Field{Mixed}(
        promote_family(Mixed, field_family(f)),
        orientation(f),
        keldysh_index(f),
        position(f),
        regularization(f),
        derivative_multiindex(f),
    )
end

"""Return the physical `FieldFamily` shared by a field's Keldysh components."""
function field_family(f::Field{S})::FieldFamily{S} where {S<:Statistics}
    return f.family
end

name(f::Field) = name(field_family(f))
field_indices(f::Field) = field_indices(field_family(f))

"""Copy a field, replacing the specified properties."""
function reconstruct(
    f::Field{S};
    family::FieldFamily{S}=field_family(f),
    orientation::Orientation.T=orientation(f),
    keldysh::KeldyshIndex.T=keldysh_index(f),
    position::Position=position(f),
    regularization::Regularization.T=regularization(f),
    derivative::DerivativeMultiIndex=derivative_multiindex(f),
) where {S<:Statistics}
    return Field(family, keldysh, orientation, regularization, position, derivative)
end

statistics(::Field{S}) where {S<:Statistics} = S
field_statistics(f::Field) = field_statistics(field_family(f))
is_bosonic(f::Field) = is_bosonic(field_family(f))
is_fermionic(f::Field) = is_fermionic(field_family(f))
is_self_conjugate(f::Field) = is_self_conjugate(field_family(f))
orientation(f::Field) = f.orientation
keldysh_index(f::Field) = f.keldysh
regularization(f::Field) = f.regularization
position(f::Field) = f.position
derivative_multiindex(f::Field) = f.derivative
index(f::Field) = index(position(f))

"""
    derivatives(f::Field)

Return an owned canonical list of coordinate-derivative axes on a field.
"""
derivatives(f::Field) = derivative_axes(derivative_multiindex(f))

"""
    partial(f::Field, axis::Symbol[, n::Integer=1])
    partial(expr, axis::Symbol[, n::Integer=1])

Return a field or field expression differentiated along coordinate `axis` (`:t`, `:x`, `:y`,
or `:z`).

On products and sums, `partial` applies the Leibniz product rule and linearity while
preserving Grassmann ordering.

# Examples

```jldoctest
julia> @qfields ϕ::Boson;

julia> KeldyshContraction.derivatives(partial(partial(ϕ[Classical], :x), :y))
2-element Vector{Symbol}:
 :x
 :y
```

See also [`fourier_transform`](@ref).
"""
function partial(f::Field, axis::Symbol)
    derivative = append_derivative(derivative_multiindex(f), axis)
    return reconstruct(f; derivative)
end

function partial(f::Field, axis::Symbol, n::Integer)
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    derivative_axis_slot(axis)
    out = f
    for _ in 1:n
        out = partial(out, axis)
    end
    return out
end

is_unbarred(f::Field) = orientation(f) === Orientation.Unbarred
is_barred(f::Field) = orientation(f) === Orientation.Barred
ladder(f::Field) = Int(is_barred(f))

is_quantum(f::Field{Boson}) = keldysh_index(f) === Quantum
is_classical(f::Field{Boson}) = keldysh_index(f) === Classical

is_bulk(f::Field) = is_bulk(position(f))
is_in(f::Field) = is_in(position(f))
is_out(f::Field) = is_out(position(f))

(f::Field)(pos::Position) = reconstruct(f; position=pos)
(f::Field)(reg::Regularization.T) = reconstruct(f; regularization=reg)

set_reg_to_zero(f::Field) = reconstruct(f; regularization=Regularization.Zero)
function set_reg_to_zero!(v::Vector{Field{S}}) where {S}
    for i in eachindex(v)
        v[i] = set_reg_to_zero(v[i])
    end
    return v
end

contour_integers(v::Vector{Field{S}}) where {S} = Int[Int(keldysh_index(x)) for x in v]

"""
    bar(x)

Toggle the path-integral orientation of a field, product, or sum.

For [`Fermion`](@ref) fields this produces the independent barred Grassmann variable, not an
operator adjoint. Self-conjugate fields satisfy `bar(φ) == φ`.

# Examples

```jldoctest
julia> @qfields ϕ::Boson;

julia> bar(bar(ϕ[Classical])) == ϕ[Classical]
true
```

See also [`RealBoson`](@ref).
"""
function bar(f::Field)
    is_self_conjugate(f) && return f
    o = is_unbarred(f) ? Orientation.Barred : Orientation.Unbarred
    return reconstruct(f; orientation=o)
end

function Base.isequal(a::Field{S}, b::Field{S}) where {S}
    return isequal(field_family(a), field_family(b)) &&
           isequal(orientation(a), orientation(b)) &&
           isequal(keldysh_index(a), keldysh_index(b)) &&
           isequal(position(a), position(b)) &&
           isequal(regularization(a), regularization(b)) &&
           isequal(derivative_multiindex(a), derivative_multiindex(b))
end
Base.:(==)(a::Field{S}, b::Field{S}) where {S} = isequal(a, b)

function Base.isless(a::Field{S}, b::Field{S}) where {S}
    oa, ob = Int(orientation(a)), Int(orientation(b))
    oa == ob || return oa < ob
    pa, pb = index(a), index(b)
    pa == pb || return pa < pb
    ka, kb = Int(keldysh_index(a)), Int(keldysh_index(b))
    ka == kb || return ka < kb
    name(a) == name(b) || return isless(name(a), name(b))
    ra, rb = Int(regularization(a)), Int(regularization(b))
    ra == rb || return ra < rb
    ia, ib = field_indices(a), field_indices(b)
    isequal(ia, ib) || return isless(ia, ib)
    da, db = derivative_multiindex(a), derivative_multiindex(b)
    isequal(da, db) || return isless(da, db)
    field_statistics(a) === field_statistics(b) ||
        return Int(field_statistics(a)) < Int(field_statistics(b))
    is_self_conjugate(a) == is_self_conjugate(b) ||
        return is_self_conjugate(a) < is_self_conjugate(b)
    field_family(a).charge == field_family(b).charge ||
        return field_family(a).charge < field_family(b).charge
    return Int(field_kind_tag(field_family(a))) < Int(field_kind_tag(field_family(b)))
end

"""Exchange sign for statistics `S`."""
exchange_sign(::Type{Boson}) = Int8(1)

"""Exchange sign for two fields with statistics `S`."""
function exchange_sign(::Type{S}, ::Field{S}, ::Field{S}) where {S<:Statistics}
    return exchange_sign(S)
end

"""Return whether all field exchanges have sign `+1`."""
is_exchange_sign_free(::Type{S}) where {S<:Statistics} = isone(exchange_sign(S))

"""Sort fields in place and return the accumulated exchange sign."""
function canonicalize_fields!(args::Vector{Field{S}}) where {S<:Statistics}
    if is_exchange_sign_free(S)
        stable_sort!(args)
        return exchange_sign(S)
    end
    sign = Int8(1)
    @inbounds for i in 2:length(args)
        j = i
        while j > 1 && isless(args[j], args[j - 1])
            sign *= exchange_sign(S, args[j - 1], args[j])
            args[j - 1], args[j] = args[j], args[j - 1]
            j -= 1
        end
    end
    return sign
end

Base.one(::Field) = one(QExpr)
Base.zero(::Field) = zero(QExpr)
Base.one(::Type{Field{S}}) where {S<:Statistics} = one(QExpr)
Base.zero(::Type{Field{S}}) where {S<:Statistics} = zero(QExpr)

"""
    @qfields name::Statistics ...
    @qfields name::Boson(real=true) name2::Boson(charge=2) ...

Declare physical `FieldFamily` bindings for bosonic or fermionic fields, with
optional `real=true` (self-conjugate) and `charge=k` attributes.
"""
macro qfields(qs...)
    raw_qs = if length(qs) == 1 && qs[1] isa Expr && qs[1].head === :block
        filter(x -> !(x isa LineNumberNode), qs[1].args)
    else
        collect(Any, qs)
    end
    defs = map(raw_qs) do q
        q isa Expr && q.head == :(::) && length(q.args) == 2 ||
            throw(ArgumentError("expected field declaration of the form name::Statistics"))

        fname, spec = q.args
        fname isa Symbol || throw(ArgumentError("field family name must be a symbol"))
        if spec isa Symbol || (spec isa Expr && spec.head === :.)
            return :($(esc(fname)) = make_field_family($(QuoteNode(fname)), $(esc(spec))))
        elseif spec isa Expr && spec.head === :call
            stat_sym = spec.args[1]
            (stat_sym isa Symbol || (stat_sym isa Expr && stat_sym.head === :.)) || throw(
                ArgumentError(
                    "expected statistics or field-kind type in @qfields, got $stat_sym"
                ),
            )
            kwargs = Expr[]
            for arg in spec.args[2:end]
                if arg isa Expr && arg.head === :parameters
                    for kw in arg.args
                        kw isa Expr && kw.head === :kw ||
                            throw(ArgumentError("invalid keyword option $kw in @qfields"))
                        push!(kwargs, Expr(:kw, kw.args[1], esc(kw.args[2])))
                    end
                elseif arg isa Expr && arg.head === :kw
                    push!(kwargs, Expr(:kw, arg.args[1], esc(arg.args[2])))
                elseif arg isa Expr && arg.head === :(=)
                    push!(kwargs, Expr(:kw, arg.args[1], esc(arg.args[2])))
                else
                    throw(
                        ArgumentError(
                            "@qfields options must be keyword assignments like `(real=true)` or `(charge=2)`, got $arg",
                        ),
                    )
                end
            end
            call = Expr(
                :call,
                :make_field_family,
                Expr(:parameters, kwargs...),
                QuoteNode(fname),
                esc(stat_sym),
            )
            return :($(esc(fname)) = $call)
        else
            throw(
                ArgumentError(
                    "@qfields declares families only; construct components with family[Classical] or family[Quantum]",
                ),
            )
        end
    end

    names = map(q -> esc(q.args[1]), raw_qs)
    return Expr(:block, defs..., :(tuple($(names...))))
end
