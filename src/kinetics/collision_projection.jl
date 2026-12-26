"""
Explicit finite-dimensional projection basis for a background-linearized collision operator.

The left tuple stores observable/test-function descriptors and the right tuple stores perturbation
basis descriptors. Tuples keep heterogeneous user descriptors concrete and inspectable without
assuming that the two bases coincide.
"""
struct CollisionProjectionBasis{L<:Tuple,R<:Tuple}
    left::L
    right::R
end

"""Return the explicit left test-function basis."""
left_projection_basis(basis::CollisionProjectionBasis) = basis.left

"""Return the explicit right perturbation basis."""
right_perturbation_basis(basis::CollisionProjectionBasis) = basis.right

"""
Typed map from one right-basis descriptor and occupation variation channel to its amplitude.

The evaluator is deliberately user supplied: the collision compiler does not assume a trap model,
phase-space closure, equilibrium ansatz, or numerical quadrature.
"""
struct CollisionPerturbationClosure{V<:Number,F}
    evaluator::F
end

function CollisionPerturbationClosure(evaluator::F, ::Type{V}) where {V<:Number,F}
    return CollisionPerturbationClosure{V,F}(evaluator)
end

"""Evaluate one right-basis perturbation on an exact occupation variation channel."""
function perturbation_amplitude(
    closure::CollisionPerturbationClosure{V}, right, atom::OccupationAtom
)::V where {V<:Number}
    return convert(V, closure.evaluator(right, atom))
end

"""
Typed left projection functional for one already-closed collision-response channel.

Its evaluator receives `(left, sector, atom, response)`, where `sector` is the inspectable sector
key of the supplied response representation and `response` is the exact background response
coefficient multiplied by the right-basis amplitude. The functional may then perform a moment
closure or another explicit downstream projection. No such rule is hidden in this type.

!!! warning "Scope"
    The coefficient `c_{s,a}` was evaluated at a supplied `OccupationBackground`, which replaces
    every occupation atom by one scalar. An analytic phase-space integral inside the functional
    is therefore exact only for a momentum-independent background; otherwise the functional acts
    pointwise at one fixed phase-space point. For momentum-dependent backgrounds integrated
    over loop momenta, use [`MomentumOccupationBackground`](@ref) and
    [`MomentumProjectionFunctional`](@ref).
"""
struct CollisionProjectionFunctional{V<:Number,F}
    evaluator::F
end

function CollisionProjectionFunctional(evaluator::F, ::Type{V}) where {V<:Number,F}
    return CollisionProjectionFunctional{V,F}(evaluator)
end

"""Apply the explicit left projection functional to one closed response channel."""
function project_collision_channel(
    functional::CollisionProjectionFunctional{V},
    left,
    sector,
    atom::OccupationAtom,
    response,
)::V where {V<:Number}
    return convert(V, functional.evaluator(left, sector, atom, response))
end

"""
Finite-dimensional projected collision matrix with explicit left and right bases.

Rows correspond to `left_projection_basis`, columns to `right_perturbation_basis`. The matrix may
contain numerical or symbolic scalar values. This representation makes no assumption that a later
finite-width projected operator is frequency independent.
"""
struct ProjectedCollisionMatrix{V<:Number,L<:Tuple,R<:Tuple}
    left::L
    right::R
    values::Matrix{V}
end

left_projection_basis(projected::ProjectedCollisionMatrix) = projected.left
right_perturbation_basis(projected::ProjectedCollisionMatrix) = projected.right
"""
    matrix(projected::ProjectedCollisionMatrix)

Return the values `K_ij` of a projected collision matrix. Rows are indexed by
`left_projection_basis(projected)` and columns by `right_perturbation_basis(projected)`.
"""
matrix(projected::ProjectedCollisionMatrix) = projected.values

function Base.isequal(a::ProjectedCollisionMatrix, b::ProjectedCollisionMatrix)
    return isequal(a.left, b.left) &&
           isequal(a.right, b.right) &&
           isequal(a.values, b.values)
end
Base.:(==)(a::ProjectedCollisionMatrix, b::ProjectedCollisionMatrix) = isequal(a, b)
function Base.hash(p::ProjectedCollisionMatrix, h::UInt)
    return hash(ProjectedCollisionMatrix, hash((p.left, p.right, p.values), h))
end

function _assemble_projected_matrix(
    entry_fn::F, basis::CollisionProjectionBasis{L,R}, ::Type{V}
)::ProjectedCollisionMatrix{V,L,R} where {F,L<:Tuple,R<:Tuple,V<:Number}
    left = left_projection_basis(basis)
    right = right_perturbation_basis(basis)
    rows = map(l -> map(r -> entry_fn(l, r), right), left)
    values = Matrix{V}(undef, length(left), length(right))
    for i in eachindex(rows), j in eachindex(right)
        values[i, j] = rows[i][j]
    end
    return ProjectedCollisionMatrix{V,L,R}(left, right, values)
end

function _projected_channel_entry(
    terms,
    left,
    right,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
)::V where {V<:Number}
    entry = zero(V)
    for (sector, linearization) in terms
        for (atom, coefficient) in linearization
            amplitude = perturbation_amplitude(closure, right, atom)
            iszero(amplitude) && continue
            entry += project_collision_channel(
                functional, left, sector, atom, coefficient * amplitude
            )
        end
    end
    return entry
end

function _require_finite_width_projection_resolved(response::FiniteWidthLinearization)
    isempty(finite_width_unsupported_offset_terms(response)) || throw(
        ArgumentError(
            "cannot project finite-width response with unresolved offset sectors"
        ),
    )
    isempty(finite_width_unsupported_distribution_terms(response)) || throw(
        ArgumentError(
            "cannot project finite-width response with unresolved distribution sectors"
        ),
    )
    return response.terms
end

"""
    projected_collision_matrix(kernel_or_response, basis, closure, functional)

Assemble the finite-dimensional projection `K_ij` of a background-linearized collision operator
onto an explicit [`CollisionProjectionBasis`](@ref).

Supports:
- strict-QP `BackgroundLinearizedCollisionKernel` with `CollisionPerturbationClosure` and
  `CollisionProjectionFunctional` (pointwise or momentum-independent background);
- momentum-dependent `LinearizedCollisionIntegrandKernel` with `MomentumPerturbationClosure`
  and `MomentumProjectionFunctional` (phase-space integration after pointwise evaluation);
- finite-width `FiniteWidthCollisionLinearization` and `ExternalSpectralCollisionLinearization`
  (rejected if unresolved finite-width offset or distribution sectors remain).

The phase-space projection, trap model, and quadrature rule remain explicit and user supplied.
"""
function projected_collision_matrix(
    kernel::BackgroundLinearizedCollisionKernel,
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
) where {V<:Number}
    terms = background_linearized_collision_terms(kernel)
    return _assemble_projected_matrix(
        (left, right) -> _projected_channel_entry(terms, left, right, closure, functional),
        basis,
        V,
    )
end

function projected_collision_matrix(
    response::FiniteWidthLinearization,
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
) where {V<:Number}
    terms = _require_finite_width_projection_resolved(response)
    return _assemble_projected_matrix(
        (left, right) -> _projected_channel_entry(terms, left, right, closure, functional),
        basis,
        V,
    )
end
