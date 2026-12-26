"""
Exact zeroth-gradient Kadanoff--Baym collision expression before quasiparticle projection.

The collision identity is stored affinely in the external statistical distribution,
`I_coll = I₀ + F_target(k) I₁`, with `I₀ = iΣᴷ` and `I₁ = -A_Σ`.
Here `A_Σ = im * (Σᴿ - Σᴬ)`.

The external distribution is deliberately not represented as an internal `KineticLine`: it
belongs to the external leg and is applied only at the later occupation/on-shell reduction
stage. The physical target family is inherited from `KineticSelfEnergy` rather than repeated
at the collision boundary.
"""
const OffShellCollisionExpression{C,S,O,E1,E2,G,Ctx} = AffineCollision{
    KineticExpression{C,S,E1,E2,G,Ctx},C,S,O,G,Ctx,:off_shell
}

"""
    off_shell_collision(Σ::KineticSelfEnergy)

Form the exact homogeneous zeroth-gradient Kadanoff-Baym collision identity
`I_coll = iΣᴷ - i F_target(k) (Σᴿ - Σᴬ) = iΣᴷ - F_target(k) A_Σ`.

The complete retarded-minus-advanced self-energy is formed before the external statistical
factor is introduced. No quasiparticle shell, energy delta function, occupation substitution,
or principal-value reduction is performed here.

The physical target family is the one already selected by `DressedPropagator` and preserved
through amputation, Fourier transformation, Wigner transformation, and kinetic lowering.
"""
function off_shell_collision(
    Σ::KineticSelfEnergy{C,S,O,E1,E2,0,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,Ctx<:AbstractWignerContext}
    D = kinetic_coefficient_type(C)
    offset = convert(D, im) * Σ.keldysh
    distribution_coefficient = -spectral_self_energy(Σ)
    return OffShellCollisionExpression{D,S,O,E1,E2,0,Ctx}(
        offset, distribution_coefficient, target_family(Σ), Σ.parameter, wigner_context(Σ)
    )
end

function off_shell_collision(
    ::KineticSelfEnergy{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    return throw(
        ArgumentError(
            "off-shell collision construction supports only Wigner gradient order zero; got $G",
        ),
    )
end

"""Exact causal decomposition kind carried by one internal collision factor."""
@enum SpectralDispersiveKind::UInt8 begin
    CollisionDispersive = 0
    CollisionSpectral = 1
end

"""
One graph contribution after exact retarded/advanced decomposition.

`carrier` reuses the exact `KineticTerm` routing, topology, field-family, regularisation,
and momentum-polynomial storage. Its line kinds are normalized to `KineticSpectral` so the
original R/A spelling cannot obstruct duplicate merging. `kinds` records the physical factor
basis: `CollisionDispersive` for `D=(Gᴿ+Gᴬ)/2` and `CollisionSpectral` for
`A=im*(Gᴿ-Gᴬ)`.
"""
struct SpectralDispersiveTerm{S<:Statistics,E1,E2}
    carrier::KineticTerm{S,E1,E2}
    kinds::FixedVector{E1,SpectralDispersiveKind}
end

statistics(::SpectralDispersiveTerm{S}) where {S} = S
"""Return the canonical spectral/dispersive kind vector for one collision term."""
spectral_dispersive_kinds(term::SpectralDispersiveTerm) = term.kinds
kinematic_factor(term::SpectralDispersiveTerm) = kinematic_factor(term.carrier)
momentum_basis(term::SpectralDispersiveTerm) = momentum_basis(term.carrier)
function external_wigner_momentum(term::SpectralDispersiveTerm)
    return external_wigner_momentum(term.carrier)
end
topology(term::SpectralDispersiveTerm) = term.carrier.topology

function Base.isequal(
    a::SpectralDispersiveTerm{S1,E1a,E2a}, b::SpectralDispersiveTerm{S2,E1b,E2b}
) where {S1<:Statistics,S2<:Statistics,E1a,E2a,E1b,E2b}
    return S1 === S2 &&
           E1a == E1b &&
           E2a == E2b &&
           isequal(a.carrier, b.carrier) &&
           isequal(a.kinds, b.kinds)
end
Base.:(==)(a::SpectralDispersiveTerm, b::SpectralDispersiveTerm) = isequal(a, b)
function Base.hash(term::SpectralDispersiveTerm, h::UInt)
    return hash(term.kinds, hash(term.carrier, hash(SpectralDispersiveTerm, h)))
end

"""Concrete exact polynomial in spectral/dispersive graph terms."""
const SpectralDispersiveExpression{C,S,E1,E2,G,Ctx} = ContextExpression{
    SpectralDispersiveTerm{S,E1,E2},C,S,G,Ctx,:spectral_dispersive
}

"""
Exact off-shell collision expression in the dispersive/spectral line basis.

No shell delta function, principal-value denominator, or occupation approximation is encoded
by this type.
"""
const SpectralDispersiveCollision{C,S,O,E1,E2,G,Ctx} = AffineCollision{
    SpectralDispersiveExpression{C,S,E1,E2,G,Ctx},C,S,O,G,Ctx,:spectral_dispersive
}

@inline function _spectral_dispersive_components(
    line::KineticLine{S}, ::Type{C}
) where {C<:Number,S<:Statistics}
    kind = kinetic_line_kind(line)
    if kind === KineticSpectral
        return Pair{SpectralDispersiveKind,C}[CollisionSpectral => one(C)]
    end

    statistical_weight(line) === NoStatisticalWeight ||
        error("causal kinetic line unexpectedly carries a statistical distribution weight")
    half_i = convert(C, (1 // 2) * im)
    spectral_coefficient = if kind === KineticRetarded
        -half_i
    elseif kind === KineticAdvanced
        half_i
    else
        error("unsupported kinetic line kind in causal decomposition")
    end
    return Pair{SpectralDispersiveKind,C}[
        CollisionDispersive => one(C), CollisionSpectral => spectral_coefficient
    ]
end

@inline function _normalized_collision_line(line::KineticLine{S}) where {S<:Statistics}
    return KineticLine{S}(
        line.family,
        line.out_position,
        line.in_position,
        line.regularisation_shift,
        momentum(line),
        KineticSpectral,
        statistical_weight(line),
    )
end

@inline function _spectral_dispersive_pair_isless(a, b)
    line_a, kind_a = a
    line_b, kind_b = b
    isequal(line_a, line_b) || return isless(line_a, line_b)
    return Int(kind_a) < Int(kind_b)
end

function _spectral_dispersive_term(
    source::KineticTerm{S,E1,E2}, kinds::Vector{SpectralDispersiveKind}
) where {S<:Statistics,E1,E2}
    length(kinds) == E1 || error("causal decomposition changed kinetic line count")
    pairs = Tuple{KineticLine{S},SpectralDispersiveKind}[
        (_normalized_collision_line(line), kind) for
        (line, kind) in zip(kinetic_lines(source), kinds)
    ]
    sort!(pairs; lt=_spectral_dispersive_pair_isless)
    lines = KineticLine{S}[first(pair) for pair in pairs]
    canonical_kinds = SpectralDispersiveKind[last(pair) for pair in pairs]
    carrier = KineticTerm{S,E1,E2}(
        KineticMonomial(lines, Val(E1)),
        source.topology,
        source.basis,
        source.external_momentum,
        source.kinematic,
    )
    return SpectralDispersiveTerm{S,E1,E2}(
        carrier, FixedVector{E1,SpectralDispersiveKind}(canonical_kinds)
    )
end

function _spectral_dispersive_expression(
    expression::KineticExpression{C,S,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,E1,E2,G,Ctx<:AbstractWignerContext}
    out = SpectralDispersiveExpression{C,S,E1,E2,G,Ctx}(wigner_context(expression))
    for (source_term, source_coefficient) in expression
        partials = Pair{Vector{SpectralDispersiveKind},C}[SpectralDispersiveKind[] => source_coefficient]
        for line in kinetic_lines(source_term)
            components = _spectral_dispersive_components(line, C)
            next = Pair{Vector{SpectralDispersiveKind},C}[]
            sizehint!(next, length(partials) * length(components))
            for (partial_kinds, partial_coefficient) in partials
                for (kind, component_coefficient) in components
                    coefficient = partial_coefficient * component_coefficient
                    iszero(coefficient) && continue
                    kinds = copy(partial_kinds)
                    push!(kinds, kind)
                    push!(next, kinds => coefficient)
                end
            end
            partials = next
        end
        for (kinds, coefficient) in partials
            push!(out, _spectral_dispersive_term(source_term, kinds), coefficient)
        end
    end
    return out
end

"""
    spectral_dispersive(collision::OffShellCollisionExpression)

Apply the exact identities `Gᴿ = D - im*A/2` and `Gᴬ = D + im*A/2` to the complete off-shell
collision expression. Keldysh-derived spectral factors remain spectral and retain their
statistical weight.

This transformation performs no quasiparticle, shell, delta-function, principal-value, or
occupation approximation. Exact routing, equal-time regularisation shifts, derivative
kinematics, parameter provenance, and the external target family are preserved.
"""
function spectral_dispersive(
    collision::OffShellCollisionExpression{C,S,O,E1,E2,G,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    return SpectralDispersiveCollision{C,S,O,E1,E2,G,Ctx}(
        _spectral_dispersive_expression(collision.offset),
        _spectral_dispersive_expression(collision.distribution_coefficient),
        collision.target,
        collision.parameter,
        collision.context,
    )
end
