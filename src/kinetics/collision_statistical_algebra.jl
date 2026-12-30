"""One exact statistical distribution factor `F_family(momentum)` carried through frequency reduction."""
const StatisticalAtom{S} = ModeAtom{S,:statistical}
function StatisticalAtom(family::FieldFamily{S}, p::LinearMomentum) where {S<:Statistics}
    return StatisticalAtom{S}(family, p)
end
statistical_family(atom::StatisticalAtom) = atom.family

"""Canonical commutative product of exact statistical distribution factors."""
const StatisticalMonomial{S} = ModeMonomial{S,:statistical}
function StatisticalMonomial(
    factors::AbstractVector{StatisticalAtom{S}}
) where {S<:Statistics}
    return _canonical_mode_monomial(factors)
end

"""Canonical finite polynomial in exact statistical factors."""
const StatisticalPolynomial{C,S} = ModePolynomial{C,S,:statistical}
function StatisticalPolynomial(
    atom::StatisticalAtom{S}, coefficient::C
) where {C<:Number,S<:Statistics}
    return _singleton_mode_polynomial(atom, coefficient)
end

"""One exact occupation factor `n_family(momentum)`."""
const OccupationAtom{S} = ModeAtom{S,:occupation}
function OccupationAtom(family::FieldFamily{S}, p::LinearMomentum) where {S<:Statistics}
    return OccupationAtom{S}(family, p)
end
occupation_family(atom::OccupationAtom) = atom.family

"""Canonical commutative monomial in occupation atoms."""
const OccupationMonomial{S} = ModeMonomial{S,:occupation}
function OccupationMonomial(
    factors::AbstractVector{OccupationAtom{S}}
) where {S<:Statistics}
    return _canonical_mode_monomial(factors)
end

"""Canonical finite polynomial in exact occupation factors."""
const OccupationPolynomial{C,S} = ModePolynomial{C,S,:occupation}
function OccupationPolynomial(
    atom::OccupationAtom{S}, coefficient::C
) where {C<:Number,S<:Statistics}
    return _singleton_mode_polynomial(atom, coefficient)
end

"""Statistics sign `σ` in the unified relation `F = 1 + 2σ n`."""
occupation_statistics_sign(::Type{Boson}) = Int8(1)
occupation_statistics_sign(::Type{Fermion}) = Int8(-1)
function occupation_statistics_sign(family::FieldFamily)
    kms = kms_statistics(family)
    kms isa PeriodicKMS && return Int8(1)
    kms isa AntiperiodicKMS && return Int8(-1)
    return throw(
        ArgumentError(
            "occupation_statistics_sign requires PeriodicKMS or AntiperiodicKMS, got $(typeof(kms)) for $(name(family))",
        ),
    )
end

"""Exact collision normalization `σ/2` relating `I_package` to `C_n`."""
function occupation_collision_factor(::Type{S}) where {S<:Statistics}
    return Int(occupation_statistics_sign(S)) // 2
end
function occupation_collision_factor(family::FieldFamily)
    return Int(occupation_statistics_sign(family)) // 2
end

"""Substitute every statistical atom according to `F = 1 + 2σ n`."""
function occupation_substitute(
    polynomial::StatisticalPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    D = promote_type(C, Rational{Int})
    out = zero(OccupationPolynomial{D,S})
    for (monomial, coefficient) in polynomial
        partial = one(OccupationPolynomial{D,S})
        for atom in monomial
            _, slope = statistical_occupation_coefficients(atom.family)
            occupation_atom = OccupationAtom{S}(atom.family, atom.momentum)
            affine =
                one(OccupationPolynomial{D,S}) +
                OccupationPolynomial(occupation_atom, convert(D, slope))
            partial = partial * affine
        end
        out = out + convert(D, coefficient) * partial
    end
    return out
end

"""
Convert a package collision statistical polynomial to the occupation convention.

This performs both the atomwise substitution `F = 1 + 2σ n` and the complete collision
normalization `C_n = σ I_package / 2`.
"""
function occupation_collision_polynomial(
    polynomial::StatisticalPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    expanded = occupation_substitute(polynomial)
    D = promote_type(C, Rational{Int})
    factor = convert(D, occupation_collision_factor(S))
    return factor * expanded
end

function occupation_collision_polynomial(
    polynomial::StatisticalPolynomial{C,S}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics}
    expanded = occupation_substitute(polynomial)
    D = promote_type(C, Rational{Int})
    factor = convert(D, occupation_collision_factor(target))
    return factor * expanded
end
