function _projected_collision_entry(
    kernel::BackgroundLinearizedCollisionKernel,
    left,
    right,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
)::V where {V<:Number}
    entry = zero(V)
    for (sector, linearization) in background_linearized_collision_terms(kernel)
        for (atom, coefficient) in linearization
            amplitude = perturbation_amplitude(closure, right, atom)
            iszero(amplitude) && continue
            response = coefficient * amplitude
            entry += project_collision_channel(functional, left, sector, atom, response)
        end
    end
    return entry
end

function _projected_collision_row(
    kernel::BackgroundLinearizedCollisionKernel,
    left,
    right::Tuple,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional,
)
    return map(
        descriptor ->
            _projected_collision_entry(kernel, left, descriptor, closure, functional),
        right,
    )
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
    kernel::BackgroundLinearizedCollisionKernel{C,S},
    basis::CollisionProjectionBasis{L,R},
    closure::CollisionPerturbationClosure{A},
    functional::CollisionProjectionFunctional{V},
) where {C<:Number,S<:Statistics,L<:Tuple,R<:Tuple,A<:Number,V<:Number}
    left = left_projection_basis(basis)
    right = right_perturbation_basis(basis)
    rows = map(
        descriptor ->
            _projected_collision_row(kernel, descriptor, right, closure, functional),
        left,
    )
    values = Matrix{V}(undef, length(left), length(right))
    for i in eachindex(rows), j in eachindex(right)
        values[i, j] = rows[i][j]
    end
    return ProjectedCollisionMatrix{V,L,R}(left, right, values)
end
