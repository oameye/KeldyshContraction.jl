using KeldyshContraction, Test
import KeldyshContraction as KC

@testset "static collective-mode poles and stability (#342)" begin
    # 2D trapped harmonic breathing-mode Gram and streaming matrices (m = ω_0 = T = 1).
    N = 0.6
    M0 = N / (2.0 * pi)
    G = N .* [8.0 0.0 4.0; 0.0 2.0 0.0; 4.0 0.0 8.0]
    S_G = N .* [0.0 4.0 0.0; -4.0 0.0 4.0; 0.0 -4.0 0.0]
    K1 = pi * M0^2 .* [-16.0 0.0 -16.0; 0.0 -4.0 0.0; -16.0 0.0 -48.0]

    # Collisionless spectrum: {-2, 0, +2}, zero damping, all stable.
    poles_free = @inferred KC.collective_mode_poles(S_G, G)
    @test length(poles_free) == 3
    @test KC.mode_frequency.(poles_free) ≈ [-2.0, 0.0, 2.0] atol = 1e-12
    @test all(p -> abs(KC.mode_damping(p)) < 1e-12, poles_free)
    @test all(p -> KC.pole_residual(p) < 1e-12, poles_free)

    # First-order loss: positive breathing pole has Γ_B = (3/2) γ M_0, δω_B = O(γ²), stable.
    γ = 1e-3
    basis = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))
    projected = KC.ProjectedCollisionMatrix(
        KC.left_projection_basis(basis), KC.right_perturbation_basis(basis), S_G + γ .* K1
    )
    poles_1 = @inferred KC.collective_mode_poles(projected, G)
    breathing = poles_1[end]
    @test KC.mode_frequency(breathing) - 2.0 ≈ 0.0 atol = 1e-6
    @test KC.mode_damping(breathing) ≈ 1.5 * γ * M0 rtol = 1e-5
    @test KC.is_stable_mode(breathing)
    @test KC.complex_pole(breathing) ==
        complex(KC.mode_frequency(breathing), -KC.mode_damping(breathing))
end

@testset "implicit frequency-dependent pole det[-iΩ G - M(Ω)] = 0 (#342)" begin
    # Harmonic oscillator with a frequency-dependent retarded memory kernel:
    # M(Ω) = S_G + K_mem / (1 - i Ω τ), where τ > 0 is a finite memory time.
    N = 1.0
    G = N .* [8.0 0.0 4.0; 0.0 2.0 0.0; 4.0 0.0 8.0]
    S_G = N .* [0.0 4.0 0.0; -4.0 0.0 4.0; 0.0 -4.0 0.0]
    K_mem = [-0.4 0.0 -0.2; 0.0 -0.3 0.0; -0.2 0.0 -0.6]
    basis = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))

    # Zero memory time τ = 0 reproduces the static projected pole exactly.
    op_static = KC.FrequencyDependentProjectedOperator(basis) do _
        S_G + K_mem
    end
    pole_from_solver = @inferred KC.solve_collective_mode_pole(op_static, G, 2.0 + 0.0im)
    pole_direct = KC.collective_mode_poles(S_G + K_mem, G)[end]
    @test KC.complex_pole(pole_from_solver) ≈ KC.complex_pole(pole_direct) rtol = 1e-11
    @test KC.pole_residual(pole_from_solver) < 1e-12

    # Finite memory time τ > 0 produces a genuine dispersive frequency shift δω_B != 0
    # and satisfies det[-iΩ G - M(Ω)] = 0 to machine precision.
    τ = 0.35
    op_mem = KC.FrequencyDependentProjectedOperator(basis) do Ω
        KC.ProjectedCollisionMatrix(
            KC.left_projection_basis(basis),
            KC.right_perturbation_basis(basis),
            S_G + K_mem ./ (1.0 - im * Ω * τ),
        )
    end
    @test KC.left_projection_basis(op_mem) == (:r2, :rp, :p2)
    @test KC.right_perturbation_basis(op_mem) == (:r2, :rp, :p2)

    pole_mem = @inferred KC.solve_collective_mode_pole(op_mem, G, 2.0 - 0.1im)
    Ω_B = KC.complex_pole(pole_mem)
    @test KC.pole_residual(pole_mem) < 1e-12
    @test abs(KC.LinearAlgebra.det(-im * Ω_B * G - op_mem(Ω_B))) < 1e-11
    @test KC.is_stable_mode(pole_mem)
    # Finite memory induces a genuine dispersive shift relative to the τ = 0 static pole.
    @test abs(KC.mode_frequency(pole_mem) - KC.mode_frequency(pole_direct)) > 1e-3

    # Stability tracking across a sign-flipping coupling parameter α:
    # α > 0 is stable (Γ_B > 0), α < 0 is unstable (Γ_B < 0).
    op_unstable = KC.FrequencyDependentProjectedOperator(basis) do Ω
        S_G - K_mem ./ (1.0 - im * Ω * τ)
    end
    pole_unstable = @inferred KC.solve_collective_mode_pole(op_unstable, G, 2.0 + 0.1im)
    @test KC.pole_residual(pole_unstable) < 1e-12
    @test !KC.is_stable_mode(pole_unstable)
    @test KC.mode_damping(pole_unstable) < 0.0
end

@testset "collective-mode pole overloads and error guards" begin
    # Identity-Gram overloads for raw matrix, ProjectedCollisionMatrix, and nonlinear solver.
    M_id = [-0.25 1.5; -1.5 -0.25]
    poles_id = @inferred KC.collective_mode_poles(M_id)
    @test length(poles_id) == 2
    @test KC.mode_frequency(poles_id[2]) ≈ 1.5 atol = 1e-12
    @test KC.mode_damping(poles_id[2]) ≈ 0.25 atol = 1e-12

    basis2 = KC.CollisionProjectionBasis((:a, :b), (:a, :b))
    proj_id = KC.ProjectedCollisionMatrix((:a, :b), (:a, :b), M_id)
    @test KC.collective_mode_poles(proj_id) == poles_id

    op_id = KC.FrequencyDependentProjectedOperator(basis2) do _
        M_id
    end
    pole_id = @inferred KC.solve_collective_mode_pole(op_id, 1.4 - 0.2im)
    @test KC.complex_pole(pole_id) ≈ KC.complex_pole(poles_id[2]) atol = 1e-12

    # Exact initial guess hits early-return path.
    pole_exact = KC.solve_collective_mode_pole(op_id, KC.complex_pole(poles_id[2]))
    @test KC.pole_residual(pole_exact) < 1e-12

    # Validation and error guards.
    @test_throws DimensionMismatch KC.collective_mode_poles(ones(2, 3))
    @test_throws DimensionMismatch KC.collective_mode_poles(M_id, ones(3, 3))
    @test_throws ArgumentError KC.solve_collective_mode_pole(op_id, 1.0; tol=0.0)
    @test_throws ArgumentError KC.solve_collective_mode_pole(op_id, 1.0; maxiter=-1)
    @test_throws ErrorException KC.solve_collective_mode_pole(op_id, 0.0; maxiter=0)
    @test_throws KC.LinearAlgebra.SingularException KC.solve_collective_mode_pole(
        op_id, zeros(2, 2), 1.0
    )

    empty_basis = KC.CollisionProjectionBasis((), ())
    op_empty = KC.FrequencyDependentProjectedOperator(empty_basis) do _
        zeros(0, 0)
    end
    @test_throws ArgumentError KC.solve_collective_mode_pole(op_empty, 1.0)

    rect_basis = KC.CollisionProjectionBasis((:a,), (:a, :b))
    op_rect = KC.FrequencyDependentProjectedOperator(rect_basis) do _
        zeros(1, 2)
    end
    @test_throws DimensionMismatch KC.solve_collective_mode_pole(op_rect, 1.0)

    op_bad_size = KC.FrequencyDependentProjectedOperator(basis2) do _
        zeros(3, 3)
    end
    @test_throws DimensionMismatch op_bad_size(1.0)
end
