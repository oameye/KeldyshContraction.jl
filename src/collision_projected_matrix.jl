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
