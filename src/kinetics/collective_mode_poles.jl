"""
Complex collective-mode pole `Ω = ω - iΓ` separated into oscillation frequency `ω`,
damping rate `Γ = -Im(Ω)`, and solver residual.

A mode is dynamically stable when `Γ ≥ 0` (`is_stable_mode(pole)`).
"""
struct CollectiveModePole{T<:Real}
    frequency::T
    damping::T
    residual::T
end

function CollectiveModePole(Ω::Complex{T}, residual::T) where {T<:Real}
    return CollectiveModePole{T}(real(Ω), -imag(Ω), residual)
end

"""Return the oscillation frequency `ω = Re(Ω)` of a collective-mode pole."""
mode_frequency(pole::CollectiveModePole) = pole.frequency

"""Return the damping rate `Γ = -Im(Ω)` of a collective-mode pole."""
mode_damping(pole::CollectiveModePole) = pole.damping

"""Return the complex pole `Ω = ω - iΓ`."""
complex_pole(pole::CollectiveModePole) = complex(pole.frequency, -pole.damping)

"""Return the pole residual `σ_min(-iΩ G - M(Ω))` (smallest singular value)."""
pole_residual(pole::CollectiveModePole) = pole.residual

"""Return `true` when the collective mode is non-growing (`Γ ≥ 0`)."""
is_stable_mode(pole::CollectiveModePole) = pole.damping >= zero(pole.damping)

Base.complex(pole::CollectiveModePole) = complex(pole.frequency, -pole.damping)
Base.real(pole::CollectiveModePole) = pole.frequency
Base.imag(pole::CollectiveModePole) = -pole.damping

function Base.isequal(a::CollectiveModePole, b::CollectiveModePole)
    return isequal(a.frequency, b.frequency) &&
           isequal(a.damping, b.damping) &&
           isequal(a.residual, b.residual)
end
Base.:(==)(a::CollectiveModePole, b::CollectiveModePole) = isequal(a, b)
function Base.hash(pole::CollectiveModePole, h::UInt)
    return hash(CollectiveModePole, hash((pole.frequency, pole.damping, pole.residual), h))
end

"""
    FrequencyDependentProjectedOperator(evaluator, basis)

Frequency-dependent projected kinetic operator `M(Ω)` retaining explicit left and right
projection bases.

`evaluator(Ω)` receives a complex collective frequency `Ω` and must return either a
[`ProjectedCollisionMatrix`](@ref) or a square matrix matching the basis dimensions. This
preserves genuine frequency dependence for the implicit pole condition
`det[-iΩ G - M(Ω)] = 0`.
"""
struct FrequencyDependentProjectedOperator{L<:Tuple,R<:Tuple,F}
    left::L
    right::R
    evaluator::F
end

function FrequencyDependentProjectedOperator(
    evaluator::F, basis::CollisionProjectionBasis{L,R}
) where {L<:Tuple,R<:Tuple,F}
    return FrequencyDependentProjectedOperator{L,R,F}(
        left_projection_basis(basis), right_perturbation_basis(basis), evaluator
    )
end

left_projection_basis(op::FrequencyDependentProjectedOperator) = op.left
right_perturbation_basis(op::FrequencyDependentProjectedOperator) = op.right

@inline _projected_operator_matrix(m::ProjectedCollisionMatrix) = matrix(m)
@inline _projected_operator_matrix(m::AbstractMatrix) = m

function _evaluate_projected_operator(
    op::FrequencyDependentProjectedOperator, Ω::ComplexF64
)::Matrix{ComplexF64}
    raw = _projected_operator_matrix(op.evaluator(Ω))
    nrows, ncols = length(op.left), length(op.right)
    size(raw) == (nrows, ncols) || throw(
        DimensionMismatch(
            "frequency-dependent operator returned $(size(raw)), expected ($nrows, $ncols)",
        ),
    )
    return Matrix{ComplexF64}(raw)
end

function (op::FrequencyDependentProjectedOperator)(Ω::Number)
    return _evaluate_projected_operator(op, convert(ComplexF64, Ω))
end

"""
    collective_mode_poles(M, G=I)

Compute all collective-mode poles `Ω = ω - iΓ` of the static projected problem
`-iΩ G v = M v` (i.e. `det[-iΩ G - M] = 0`), sorted by `mode_frequency`.

`M` may be a `ProjectedCollisionMatrix` or a square matrix; `G` is the Gram matrix
(defaulting to the identity).
"""
function collective_mode_poles(
    M::AbstractMatrix{A}, G::AbstractMatrix{B}
) where {A<:Number,B<:Number}
    T = float(real(promote_type(A, B)))
    CT = Complex{T}
    M_c = Matrix{CT}(M)
    G_c = Matrix{CT}(G)
    size(M_c, 1) == size(M_c, 2) ||
        throw(DimensionMismatch("projected operator must be square"))
    size(G_c) == size(M_c) ||
        throw(DimensionMismatch("Gram matrix size must match projected operator"))
    evals = LinearAlgebra.eigvals(G_c \ M_c)
    poles = CollectiveModePole{T}[]
    sizehint!(poles, length(evals))
    for λ in evals
        Ω = complex(zero(T), one(T)) * convert(CT, λ)
        res = convert(T, minimum(LinearAlgebra.svdvals(-im * Ω * G_c - M_c)))
        push!(poles, CollectiveModePole{T}(real(Ω), -imag(Ω), res))
    end
    stable_sort_by!(poles, mode_frequency)
    return poles
end

function collective_mode_poles(M::AbstractMatrix{A}) where {A<:Number}
    T = float(real(A))
    n = size(M, 1)
    return collective_mode_poles(M, Matrix{T}(LinearAlgebra.I, n, n))
end

function collective_mode_poles(
    projected::ProjectedCollisionMatrix, G::AbstractMatrix{<:Number}
)
    return collective_mode_poles(matrix(projected), G)
end

function collective_mode_poles(projected::ProjectedCollisionMatrix)
    return collective_mode_poles(matrix(projected))
end

function _closest_branch_residual(
    op::FrequencyDependentProjectedOperator,
    G_lu::LinearAlgebra.LU{ComplexF64,Matrix{ComplexF64},Vector{Int}},
    Ω::ComplexF64,
)::ComplexF64
    M_c = _evaluate_projected_operator(op, Ω)
    evals = LinearAlgebra.eigvals(G_lu \ M_c)
    target = -im * Ω
    best = convert(ComplexF64, evals[1])
    best_dist = abs(target - best)
    for i in 2:length(evals)
        λ = convert(ComplexF64, evals[i])
        d = abs(target - λ)
        if d < best_dist
            best = λ
            best_dist = d
        end
    end
    return target - best
end

"""
    solve_collective_mode_pole(operator::FrequencyDependentProjectedOperator, G, Ω0; tol=1e-12, maxiter=64)
    solve_collective_mode_pole(operator::FrequencyDependentProjectedOperator, Ω0; tol=1e-12, maxiter=64)

Solve the nonlinear implicit collective-mode pole condition `det[-iΩ G - M(Ω)] = 0` starting
from an initial guess `Ω0`, without discarding the frequency dependence of `M(Ω)`.

Uses complex secant iteration on the nearest generalized-eigenvalue branch `λ_*(Ω) + iΩ = 0`
and returns a [`CollectiveModePole`](@ref) whose residual is the smallest singular value of
`-iΩ G - M(Ω)`.
"""
function solve_collective_mode_pole(
    operator::FrequencyDependentProjectedOperator,
    G::AbstractMatrix{<:Number},
    Ω0::Number;
    tol::Real=1e-12,
    maxiter::Int=64,
)::CollectiveModePole{Float64}
    tol > 0 || throw(ArgumentError("tolerance tol must be positive"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be non-negative"))
    n = length(left_projection_basis(operator))
    n > 0 || throw(ArgumentError("projected operator must be non-empty"))
    n == length(right_perturbation_basis(operator)) ||
        throw(DimensionMismatch("frequency-dependent operator must be square"))
    G_c = Matrix{ComplexF64}(G)
    size(G_c) == (n, n) ||
        throw(DimensionMismatch("Gram matrix size must match projected operator"))
    G_lu = LinearAlgebra.lu(G_c)

    Ω_prev = convert(ComplexF64, Ω0)
    f_prev = _closest_branch_residual(operator, G_lu, Ω_prev)
    if abs(f_prev) <= tol
        M_c = _evaluate_projected_operator(operator, Ω_prev)
        res = minimum(LinearAlgebra.svdvals(-im * Ω_prev * G_c - M_c))
        return CollectiveModePole(Ω_prev, res)
    end

    step = max(1e-6, 1e-6 * abs(Ω_prev))
    Ω_curr = Ω_prev + complex(step, -0.5 * step)
    f_curr = _closest_branch_residual(operator, G_lu, Ω_curr)

    stalled = false
    for _ in 1:maxiter
        isfinite(f_curr) || error(
            "collective-mode pole solver diverged to a non-finite residual at Ω = $Ω_curr",
        )
        if abs(f_curr) <= tol
            M_c = _evaluate_projected_operator(operator, Ω_curr)
            res = minimum(LinearAlgebra.svdvals(-im * Ω_curr * G_c - M_c))
            return CollectiveModePole(Ω_curr, res)
        end
        denom = f_curr - f_prev
        if iszero(denom)
            stalled = true
            break
        end
        Ω_next = Ω_curr - f_curr * (Ω_curr - Ω_prev) / denom
        isfinite(Ω_next) || error(
            "collective-mode pole solver diverged to a non-finite frequency from Ω = $Ω_curr",
        )
        Ω_prev, f_prev = Ω_curr, f_curr
        Ω_curr = Ω_next
        f_curr = _closest_branch_residual(operator, G_lu, Ω_curr)
    end

    if !isfinite(f_curr) || abs(f_curr) > tol
        if stalled
            error("collective-mode pole solver stalled (|f| = $(abs(f_curr)))")
        end
        error(
            "collective-mode pole solver did not converge within $maxiter iterations (|f| = $(abs(f_curr)))",
        )
    end
    M_c = _evaluate_projected_operator(operator, Ω_curr)
    res = minimum(LinearAlgebra.svdvals(-im * Ω_curr * G_c - M_c))
    return CollectiveModePole(Ω_curr, res)
end

function solve_collective_mode_pole(
    operator::FrequencyDependentProjectedOperator,
    Ω0::Number;
    tol::Real=1e-12,
    maxiter::Int=64,
)
    n = length(left_projection_basis(operator))
    return solve_collective_mode_pole(
        operator, Matrix{Float64}(LinearAlgebra.I, n, n), Ω0; tol=tol, maxiter=maxiter
    )
end
