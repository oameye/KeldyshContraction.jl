"""Causal/spectral character of one line in the post-Wigner kinetic IR."""
@enum KineticLineKind::UInt8 begin
    KineticRetarded = 0
    KineticAdvanced = 1
    KineticSpectral = 2
end

"""Whether a spectral line carries the statistical distribution factor `F`."""
@enum StatisticalWeight::UInt8 begin
    NoStatisticalWeight = 0
    DistributionWeight = 1
end

"""
One physical propagator line after exact R/A/K-to-spectral/statistical lowering.

The line no longer stores a Keldysh matrix index. It retains the physical field family,
endpoint positions, the canonical relative equal-time regularization shift, exact routed
momentum, causal/spectral kind, and whether the line carries the statistical factor `F`.
"""
struct KineticLine{S<:Statistics}
    family::FieldFamily{S}
    out_position::Position
    in_position::Position
    regularization_shift::Int8
    momentum::LinearMomentum
    kind::KineticLineKind
    statistical::StatisticalWeight
end

statistics(::KineticLine{S}) where {S} = S
kinetic_line_kind(line::KineticLine) = line.kind
statistical_weight(line::KineticLine) = line.statistical
regularization_shift(line::KineticLine) = line.regularization_shift
field_family(line::KineticLine) = line.family
momentum(line::KineticLine) = line.momentum

function Base.isequal(a::KineticLine{S}, b::KineticLine{S}) where {S<:Statistics}
    return isequal(a.family, b.family) &&
           isequal(a.out_position, b.out_position) &&
           isequal(a.in_position, b.in_position) &&
           a.regularization_shift == b.regularization_shift &&
           isequal(a.momentum, b.momentum) &&
           a.kind === b.kind &&
           a.statistical === b.statistical
end
Base.:(==)(a::KineticLine{S}, b::KineticLine{S}) where {S<:Statistics} = isequal(a, b)
function Base.hash(line::KineticLine, h::UInt)
    h = hash(KineticLine, h)
    h = hash(line.family, h)
    h = hash(line.out_position, h)
    h = hash(line.in_position, h)
    h = hash(line.regularization_shift, h)
    h = hash(line.momentum, h)
    h = hash(line.kind, h)
    return hash(line.statistical, h)
end

function Base.isless(a::KineticLine{S}, b::KineticLine{S}) where {S<:Statistics}
    isequal(a.family, b.family) || return isless(a.family, b.family)
    isequal(a.out_position, b.out_position) || return isless(a.out_position, b.out_position)
    isequal(a.in_position, b.in_position) || return isless(a.in_position, b.in_position)
    a.regularization_shift == b.regularization_shift ||
        return a.regularization_shift < b.regularization_shift
    isequal(a.momentum, b.momentum) ||
        return _linear_momentum_isless(a.momentum, b.momentum)
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    return Int(a.statistical) < Int(b.statistical)
end

"""Canonical commutative product of physical kinetic lines."""
struct KineticMonomial{S<:Statistics}
    lines::Vector{KineticLine{S}}

    function KineticMonomial{S}(lines::AbstractVector{KineticLine{S}}) where {S<:Statistics}
        canonical = collect(lines)
        stable_sort!(canonical)
        return new{S}(canonical)
    end
end

function KineticMonomial(lines::AbstractVector{KineticLine{S}}) where {S<:Statistics}
    return KineticMonomial{S}(lines)
end

function KineticMonomial(lines::Vector{KineticLine{S}}, ::Val{E}) where {S<:Statistics,E}
    length(lines) == E ||
        throw(ArgumentError("kinetic monomial line count does not match Val{$E}"))
    return KineticMonomial(lines)
end

kinetic_lines(monomial::KineticMonomial) = monomial.lines
Base.length(monomial::KineticMonomial) = length(monomial.lines)
Base.iterate(monomial::KineticMonomial) = iterate(monomial.lines)
Base.iterate(monomial::KineticMonomial, state) = iterate(monomial.lines, state)
Base.eltype(::Type{KineticMonomial{S}}) where {S} = KineticLine{S}
Base.IteratorSize(::Type{<:KineticMonomial}) = Base.HasLength()
function Base.isequal(a::KineticMonomial{S}, b::KineticMonomial{S}) where {S}
    return isequal(a.lines, b.lines)
end
Base.:(==)(a::KineticMonomial{S}, b::KineticMonomial{S}) where {S} = isequal(a, b)
function Base.hash(monomial::KineticMonomial, h::UInt)
    return hash(KineticMonomial, hash(monomial.lines, h))
end

function Base.:*(a::KineticLine{S}, b::KineticLine{S}) where {S<:Statistics}
    return KineticMonomial(KineticLine{S}[a, b])
end

function Base.:*(a::KineticMonomial{S}, b::KineticMonomial{S}) where {S<:Statistics}
    lines = KineticLine{S}[]
    sizehint!(lines, length(a.lines) + length(b.lines))
    append!(lines, a.lines)
    append!(lines, b.lines)
    return KineticMonomial(lines)
end

function Base.:*(monomial::KineticMonomial{S}, line::KineticLine{S}) where {S<:Statistics}
    lines = KineticLine{S}[]
    sizehint!(lines, length(monomial.lines) + 1)
    append!(lines, monomial.lines)
    push!(lines, line)
    return KineticMonomial(lines)
end
function Base.:*(line::KineticLine{S}, monomial::KineticMonomial{S}) where {S<:Statistics}
    return monomial * line
end

"""
Canonical kinetic term for one routed graph contribution.

The propagator product is stored as a canonical `KineticMonomial`. `basis` and
`external_momentum` preserve the exact meaning of every `LinearMomentum`. The derivative
vertex factor remains a separate exact `MomentumPolynomial`.
"""
struct KineticTerm{S<:Statistics}
    monomial::KineticMonomial{S}
    topology::Vector{Int}
    basis::MomentumBasis
    external_momentum::MomentumVariable
    kinematic::MomentumPolynomial{ComplexRationals}
end

statistics(::KineticTerm{S}) where {S} = S
kinetic_lines(term::KineticTerm) = kinetic_lines(term.monomial)
kinematic_factor(term::KineticTerm) = term.kinematic
momentum_basis(term::KineticTerm) = term.basis
external_wigner_momentum(term::KineticTerm) = term.external_momentum

function Base.isequal(a::KineticTerm{S}, b::KineticTerm{S}) where {S<:Statistics}
    return isequal(a.monomial, b.monomial) &&
           a.topology == b.topology &&
           isequal(a.basis, b.basis) &&
           isequal(a.external_momentum, b.external_momentum) &&
           isequal(a.kinematic, b.kinematic)
end
Base.:(==)(a::KineticTerm{S}, b::KineticTerm{S}) where {S} = isequal(a, b)
function Base.hash(term::KineticTerm{S}, h::UInt) where {S}
    h = hash(KineticTerm, h)
    h = hash(term.monomial, h)
    h = hash(term.topology, h)
    h = hash(term.basis, h)
    h = hash(term.external_momentum, h)
    return hash(term.kinematic, h)
end

"""Concrete spectral/statistical polynomial at fixed statistics and Wigner order."""
const KineticExpression{C,S,G,Ctx} = ContextExpression{KineticTerm{S},C,S,G,Ctx,:kinetic}

kinetic_coefficient_type(::Type{C}) where {C<:Number} = promote_type(C, ComplexRationals)

"""Exact post-Wigner self-energy with semantic R/A/K components in one kinetic IR."""
struct KineticSelfEnergy{C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    keldysh::KineticExpression{C,S,G,Ctx}
    retarded::KineticExpression{C,S,G,Ctx}
    advanced::KineticExpression{C,S,G,Ctx}
    order::Int
    parameter::ParameterMonomial
    target::FieldFamily{S}
    meta::Ctx
end

order(Σ::KineticSelfEnergy) = Σ.order
parameters(Σ::KineticSelfEnergy) = Σ.parameter
target_family(Σ::KineticSelfEnergy) = Σ.target
statistics(::KineticSelfEnergy{C,S}) where {C,S} = S
gradient_order(::KineticSelfEnergy{C,S,G}) where {C,S,G} = Val(G)
wigner_context(Σ::KineticSelfEnergy) = Σ.meta

component(Σ::KineticSelfEnergy, ::Keldysh) = Σ.keldysh
component(Σ::KineticSelfEnergy, ::Retarded) = Σ.retarded
component(Σ::KineticSelfEnergy, ::Advanced) = Σ.advanced
function component(Σ::KineticSelfEnergy, which::AbstractComponent)
    return throw(
        ArgumentError(
            "unknown KineticSelfEnergy component $(typeof(which)); expected Retarded, Advanced, or Keldysh",
        ),
    )
end
function component(Σ::KineticSelfEnergy, which::NonInstanceComponentArg)
    return component(Σ, as_component(which))
end
Base.getindex(Σ::KineticSelfEnergy, which::ComponentArg) = component(Σ, which)

function Base.isequal(a::KineticSelfEnergy, b::KineticSelfEnergy)::Bool
    return a.order == b.order &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target) &&
           isequal(a.meta, b.meta) &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced)
end
Base.:(==)(a::KineticSelfEnergy, b::KineticSelfEnergy) = isequal(a, b)
function Base.hash(Σ::KineticSelfEnergy, h::UInt)
    return hash(
        KineticSelfEnergy,
        hash(
            (Σ.order, Σ.parameter, Σ.target, Σ.meta, Σ.keldysh, Σ.retarded, Σ.advanced), h
        ),
    )
end

"""Form the complete self-energy discontinuity `Σᴿ - Σᴬ` before any on-shell reduction."""
function retarded_minus_advanced(Σ::KineticSelfEnergy)
    return Σ.retarded - Σ.advanced
end

"""Spectral self-energy in the package convention `A_Σ = im * (Σᴿ - Σᴬ)`."""
function spectral_self_energy(Σ::KineticSelfEnergy)
    return im * retarded_minus_advanced(Σ)
end

"""Affine coefficients `(offset, slope)` in `F = offset + slope*n`."""
statistical_occupation_coefficients(::Type{Boson}) = (Int8(1), Int8(2))
statistical_occupation_coefficients(::Type{Fermion}) = (Int8(1), Int8(-2))
function statistical_occupation_coefficients(family::FieldFamily)
    return if kms_statistics(family) isa AntiperiodicKMS
        (Int8(1), Int8(-2))
    else
        (Int8(1), Int8(2))
    end
end

function statistical_from_occupation(::Type{S}, n::N) where {S<:Statistics,N<:Number}
    offset, slope = statistical_occupation_coefficients(S)
    return convert(N, offset) + convert(N, slope) * n
end
