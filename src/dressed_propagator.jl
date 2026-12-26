##########################################
#    Two-Point Functions & Propagators
##########################################

"""Abstract supertype for Keldysh two-point functions (propagators and self-energies)."""
abstract type AbstractTwoPointFunction{S<:Statistics} end

"""
$(DocStringExtensions.TYPEDEF)

A dressed propagator in the statistics-specific Keldysh basis. Its component representation
type `R` (coordinate, Fourier, Wigner, non-local, or indexed), statistics `S`, perturbation
order `O`, and optional stage metadata `M` are encoded in the type.

# Fields
$(DocStringExtensions.FIELDS)

# Examples

```jldoctest
julia> @qfields ϕ::Boson; c, q = ϕ[Classical], ϕ[Quantum];

julia> L = InteractionLagrangian(-((1//2) * (c^2 + q^2) * bar(c) * bar(q) + (1//2) * c * q * (bar(c)^2 + bar(q)^2)), :g);

julia> G = DressedPropagator(L, Val(1), Val(3));

julia> KeldyshContraction.order(G), KeldyshContraction.statistics(G)
(1, Boson)
```

See also [`SelfEnergy`](@ref), [`fourier_transform`](@ref), [Perturbation theory and 2PI](@ref perturbation-theory).
"""
struct DressedPropagator{R,S<:Statistics,O,M} <: AbstractTwoPointFunction{S}
    "The Keldysh component of the propagator"
    keldysh::R
    "The retarded component of the propagator"
    retarded::R
    "The advanced component of the propagator"
    advanced::R
    "Canonical perturbation-parameter monomial"
    parameter::ParameterMonomial
    "Physical field family selected for the external two-point function"
    target::FieldFamily{S}
    "Stage-specific metadata (`nothing`, Wigner context, or non-local vertex kernel)"
    meta::M
end

"""
$(DocStringExtensions.TYPEDEF)

Fixed-order two-point self-energy in the statistics-specific Keldysh basis. Its component
representation type `R` (coordinate, Fourier, Wigner, kinetic, non-local, or indexed),
statistics `S`, perturbation order `O`, and optional stage metadata `M` are encoded in the
type.

# Fields
$(DocStringExtensions.FIELDS)

# Examples

```jldoctest
julia> @qfields ϕ::Boson; c, q = ϕ[Classical], ϕ[Quantum];

julia> L = InteractionLagrangian(-((1//2) * (c^2 + q^2) * bar(c) * bar(q) + (1//2) * c * q * (bar(c)^2 + bar(q)^2)), :g);

julia> Σ = SelfEnergy(L, Val(1), Val(3));

julia> length(KeldyshContraction.component(Σ, :retarded))
1
```

See also [`DressedPropagator`](@ref), [`TwoPIEffectiveAction`](@ref), [Perturbation theory and 2PI](@ref perturbation-theory).
"""
struct SelfEnergy{R,S<:Statistics,O,M} <: AbstractTwoPointFunction{S}
    "The Keldysh component of the self-energy."
    keldysh::R
    "The retarded component of the self-energy."
    retarded::R
    "The advanced component of the self-energy."
    advanced::R
    "Canonical perturbation-parameter monomial"
    parameter::ParameterMonomial
    "Physical field family of the amputated external two-point function"
    target::FieldFamily{S}
    "Stage-specific metadata (`nothing`, Wigner context, or non-local vertex kernel)"
    meta::M
end

const CoordinateDressedPropagator{C,S,O,E1,E2} = DressedPropagator{
    Diagrams{C,S,E1,E2},S,O,Nothing
}
const CoordinateSelfEnergy{C,S,O,E1,E2} = SelfEnergy{Diagrams{C,S,E1,E2},S,O,Nothing}

function DressedPropagator(
    keldysh::R,
    retarded::R,
    advanced::R,
    ::Val{O},
    parameter::ParameterMonomial,
    target::FieldFamily{S},
    meta::M=nothing,
) where {R,S<:Statistics,O,M}
    return DressedPropagator{R,S,O,M}(keldysh, retarded, advanced, parameter, target, meta)
end

function SelfEnergy(
    keldysh::R,
    retarded::R,
    advanced::R,
    ::Val{O},
    parameter::ParameterMonomial,
    target::FieldFamily{S},
    meta::M=nothing,
) where {R,S<:Statistics,O,M}
    return SelfEnergy{R,S,O,M}(keldysh, retarded, advanced, parameter, target, meta)
end

two_point_role(::DressedPropagator) = PropagatorRole()
two_point_role(::SelfEnergy) = SelfEnergyRole()

order(::DressedPropagator{R,S,O}) where {R,S,O} = O
order(::SelfEnergy{R,S,O}) where {R,S,O} = O
statistics(::AbstractTwoPointFunction{S}) where {S<:Statistics} = S
parameters(x::Union{DressedPropagator,SelfEnergy}) = x.parameter
target_family(x::AbstractTwoPointFunction) = x.target
keldysh_component(x::AbstractTwoPointFunction) = x.keldysh
retarded_component(x::AbstractTwoPointFunction) = x.retarded
advanced_component(x::AbstractTwoPointFunction) = x.advanced

function Base.isequal(
    a::DressedPropagator{R1,S,O1,M1}, b::DressedPropagator{R2,S,O2,M2}
) where {R1,R2,S<:Statistics,O1,O2,M1,M2}
    return O1 == O2 &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target) &&
           isequal(a.meta, b.meta)
end
function Base.:(==)(
    a::DressedPropagator{R1,S}, b::DressedPropagator{R2,S}
) where {R1,R2,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(d::DressedPropagator{R,S,O}, h::UInt) where {R,S,O}
    return hash(
        DressedPropagator,
        hash((O, d.keldysh, d.retarded, d.advanced, d.parameter, d.target, d.meta), h),
    )
end

function Base.isequal(
    a::SelfEnergy{R1,S,O1,M1}, b::SelfEnergy{R2,S,O2,M2}
) where {R1,R2,S<:Statistics,O1,O2,M1,M2}
    return O1 == O2 &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target) &&
           isequal(a.meta, b.meta)
end
function Base.:(==)(a::SelfEnergy{R1,S}, b::SelfEnergy{R2,S}) where {R1,R2,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(Σ::SelfEnergy{R,S,O}, h::UInt) where {R,S,O}
    return hash(
        SelfEnergy,
        hash((O, Σ.keldysh, Σ.retarded, Σ.advanced, Σ.parameter, Σ.target, Σ.meta), h),
    )
end

_empty_two_point_component(::Type{R}, ::Any) where {R} = R()

"""
    matrix(x::Union{DressedPropagator,SelfEnergy})

Return the statistics-specific 2x2 Keldysh matrix of a propagator or self-energy:
- Bosonic and self-conjugate Majorana targets: `[[G^K, G^R], [G^A, 0]]` / `[[0, Σ^A], [Σ^R, Σ^K]]`
- Complex Dirac fermionic targets (Larkin-Ovchinnikov): `[[G^R, G^K], [0, G^A]]` / `[[Σ^R, Σ^K], [0, Σ^A]]`
"""
function matrix(x::Union{DressedPropagator{R},SelfEnergy{R}}) where {R}
    return assemble_keldysh_matrix(
        keldysh_basis(target_family(x)),
        two_point_role(x),
        x.keldysh,
        x.retarded,
        x.advanced,
        _empty_two_point_component(R, x.meta),
    )
end
function matrix(
    ::Type{S}, x::Union{DressedPropagator{R,S},SelfEnergy{R,S}}
) where {R,S<:Statistics}
    return matrix(x)
end

function propagator_fields(L::InteractionLagrangian{C,Boson}, ::Nothing) where {C<:Number}
    family = target_family(L)
    return family[Quantum], family[Classical]
end
function propagator_fields(
    L::InteractionLagrangian{C,Boson}, target::FieldFamily{Boson}
) where {C<:Number}
    family = target_family(L, target)
    return family[Quantum], family[Classical]
end

function propagator_external_products(
    ::Type{Boson}, qfield::Field{Boson}, cfield::Field{Boson}
)
    return (
        cfield(Out()) * bar(cfield)(In()),
        cfield(Out()) * bar(qfield)(In()),
        qfield(Out()) * bar(cfield)(In()),
    )
end

function _dressed_propagator(
    L::InteractionLagrangian{C,S},
    external_products::Tuple{QMul{P1,S},QMul{P2,S},QMul{P3,S}},
    target::FieldFamily{S},
    ::Val{O},
    ::Val{E};
    simplify=true,
    _set_reg_to_zero=true,
    kwargs...,
) where {C<:Number,S<:Statistics,P1<:Number,P2<:Number,P3<:Number,O,E}
    _valid_propagator_edges(L, Val(O), Val(E)) || throw(
        ArgumentError(
            "The supplied Val{edges} must satisfy 2*edges == order*fields_per_vertex + 2",
        ),
    )
    keldysh_inout, retarded_inout, advanced_inout = external_products

    keldysh = wick_contraction(
        keldysh_inout, L, Val(O), Val(E); simplify, _set_reg_to_zero, kwargs...
    )
    retarded = wick_contraction(
        retarded_inout, L, Val(O), Val(E); simplify, _set_reg_to_zero, kwargs...
    )
    advanced = wick_contraction(
        advanced_inout, L, Val(O), Val(E); simplify, _set_reg_to_zero, kwargs...
    )

    for component in (keldysh, retarded, advanced)
        filter_nonzero!(component)
    end

    return DressedPropagator(keldysh, retarded, advanced, Val(O), parameters(L)^O, target)
end

"""
    DressedPropagator(L::InteractionLagrangian, ::Val{order}, ::Val{edges};
        target=nothing, simplify=true, preserve_regularisation=true, kwargs...)

For a single field family, the target propagator is inferred. Multi-family interactions
require `target` to select the physical field family. The selected family is retained in the
returned propagator. Statistics dispatch selects the external K/R/A field products; diagram
generation then shares one implementation.

All same-coordinate advanced propagators are converted to retarded propagators when
`simplify=true`. Equal-time/Trotter regularisation shifts are preserved by default
(`preserve_regularisation=true`); pass `preserve_regularisation=false` to strip them after
the Wick contraction.
"""
function DressedPropagator(
    L::InteractionLagrangian{C,Boson},
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number,O,E}
    fields = propagator_fields(L, target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Boson, fields...)
    return _dressed_propagator(
        L,
        external_products,
        selected_target,
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end

"""Collection of dressed propagators with distinct perturbation-parameter monomials."""
struct DressedPropagatorSum{GS,O}
    arguments::Dict{ParameterMonomial,GS}
end

SymbolicUtils.arguments(d::DressedPropagatorSum) = d.arguments
function Base.getindex(d::DressedPropagatorSum, parameter)
    return d.arguments[parameter_monomial(parameter)]
end
order(::DressedPropagatorSum{GS,O}) where {GS,O} = O
parameters(d::DressedPropagatorSum) = collect(keys(d.arguments))

function Base.isequal(
    a::DressedPropagatorSum{GS1,O1}, b::DressedPropagatorSum{GS2,O2}
) where {GS1,GS2,O1,O2}
    return O1 == O2 && isequal(a.arguments, b.arguments)
end
Base.:(==)(a::DressedPropagatorSum, b::DressedPropagatorSum) = isequal(a, b)
function Base.hash(d::DressedPropagatorSum{GS,O}, h::UInt) where {GS,O}
    return hash(DressedPropagatorSum, hash(O, hash(d.arguments, h)))
end

function _dressed_propagator_sum(
    Ls::LagrangianSum{C,S},
    external_products::Tuple{QMul{P1,S},QMul{P2,S},QMul{P3,S}},
    target::FieldFamily{S},
    ::Val{O},
    ::Val{E};
    simplify=true,
    _set_reg_to_zero=true,
    kwargs...,
) where {C<:Number,S<:Statistics,P1<:Number,P2<:Number,P3<:Number,O,E}
    all(L -> _valid_propagator_edges(L, Val(O), Val(E)), arguments(Ls)) || throw(
        ArgumentError(
            "All LagrangianSum terms must produce the supplied number of propagator edges",
        ),
    )
    keldysh_inout, retarded_inout, advanced_inout = external_products
    simplify_flags = isa(simplify, Bool) ? fill(simplify, length(Ls)) : simplify

    keldysh_pairs = wick_contraction(
        keldysh_inout,
        Ls,
        Val(O),
        Val(E);
        simplify=simplify_flags,
        _set_reg_to_zero,
        kwargs...,
    )
    retarded_pairs = wick_contraction(
        retarded_inout,
        Ls,
        Val(O),
        Val(E);
        simplify=simplify_flags,
        _set_reg_to_zero,
        kwargs...,
    )
    advanced_pairs = wick_contraction(
        advanced_inout,
        Ls,
        Val(O),
        Val(E);
        simplify=simplify_flags,
        _set_reg_to_zero,
        kwargs...,
    )

    D = diagram_coefficient_type(C)
    GS = CoordinateDressedPropagator{D,S,O,E,max_edges(O)}
    dict = Dict{ParameterMonomial,GS}()
    for idx in eachindex(keldysh_pairs)
        components = last.((keldysh_pairs[idx], retarded_pairs[idx], advanced_pairs[idx]))
        for component in components
            filter_nonzero!(component)
            _simplify_prefactors!(component)
        end
        parameter = first(keldysh_pairs[idx])
        dict[parameter] = DressedPropagator(components..., Val(O), parameter, target)
    end

    return DressedPropagatorSum{GS,O}(dict)
end

"""
    DressedPropagator(Ls::LagrangianSum, ::Val{order}, ::Val{edges};
        target=nothing, simplify=true, preserve_regularisation=true, kwargs...)

Construct a perturbative propagator for a sum of interactions with common field families.
Statistics dispatch selects the R/A/K external products while diagram generation and
parameter-monomial accumulation share one implementation. The selected external family is
retained by every propagator in the sum. Equal-time/Trotter shifts are preserved by default
(`preserve_regularisation=true`).
"""
function DressedPropagator(
    Ls::LagrangianSum{C,Boson},
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number,O,E}
    fields = propagator_fields(first(arguments(Ls)), target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Boson, fields...)
    return _dressed_propagator_sum(
        Ls,
        external_products,
        selected_target,
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end

# Fermionic high-level entry points stay statistics-specific so inference preserves the
# relation between the external Grassmann products and the interaction statistics. The
# diagram-generation implementations themselves are shared with the bosonic path.
function DressedPropagator(
    L::InteractionLagrangian{C,Fermion},
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number,O,E}
    fields = propagator_fields(L, target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Fermion, fields...)
    return _dressed_propagator(
        L,
        external_products,
        selected_target,
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end

function DressedPropagator(
    Ls::LagrangianSum{C,Fermion},
    order::Val{O},
    edges::Val{E};
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
    kwargs...,
) where {C<:Number,O,E}
    fields = propagator_fields(first(arguments(Ls)), target)
    selected_target = field_family(first(fields))
    external_products = propagator_external_products(Fermion, fields...)
    return _dressed_propagator_sum(
        Ls,
        external_products,
        selected_target,
        order,
        edges;
        simplify,
        _set_reg_to_zero=(!preserve_regularisation),
        kwargs...,
    )
end
