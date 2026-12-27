using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
import KeldyshContraction as KC

@qfields strict_qp_breathing_ϕ::Boson

function strict_qp_breathing_loss_collision(order::Val{O}, edges::Val{E}) where {O,E}
    c = strict_qp_breathing_ϕ[Classical]
    q = strict_qp_breathing_ϕ[Quantum]
    plus = KC.Regularisation.Plus
    minus = KC.Regularisation.Minus
    loss =
        (1 // 2) *
        im *
        (
            bar(c) * bar(q) * (c(minus)^2 + q(minus)^2) -
            c(plus) * q(plus) * (bar(c)^2 + bar(q)^2) +
            2 * bar(c) * bar(q) * (c(plus) * q(plus) + c(minus) * q(minus))
        )

    L = InteractionLagrangian(loss, :γ)
    G = DressedPropagator(L, order, edges; simplify=true, _set_reg_to_zero=false)
    GF = fourier_transform(G)
    ΣW = wigner_transform(SelfEnergy(GF); gradient_order=Val(0))
    spectral = spectral_dispersive(off_shell_collision(kinetic_expression(ΣW)))
    return @inferred reduce_frequencies(spectral)
end

@testset "generated first-order loss kernel" begin
    reduced = strict_qp_breathing_loss_collision(Val(1), Val(3))
    @test isempty(KC.reduced_blocked_terms(reduced))
    @test isempty(KC.reduced_trotter_terms(reduced))

    occupation = @inferred KC.reduce_occupations(reduced)
    quotient = @inferred KC.quotient_momenta(occupation)
    kernel = @inferred collision_kernel(quotient)
    sector, polynomial = only(collision_kernel_terms(kernel))
    @test parameters(sector) == KC.ParameterMonomial(:γ)

    basis = KC.momentum_basis(sector)
    external = KC.external_wigner_momentum(sector)
    external_index = only(i for (i, variable) in enumerate(basis) if variable == external)
    loop_index = only(i for i in eachindex(basis.variables) if i != external_index)
    k = KC.basis_momentum(basis, external_index)
    q = KC.basis_momentum(basis, loop_index)
    C = KC.ComplexRationals
    n(momentum) =
        OccupationPolynomial(OccupationAtom(strict_qp_breathing_ϕ, momentum), one(C))
    @test polynomial == -4 * n(k) * n(q)
end

@testset "generated strict-QP γ² regular loss kernel" begin
    reduced = strict_qp_breathing_loss_collision(Val(2), Val(5))

    # The repeated-line/equal-time sector is deliberately not forced through strict QP.
    @test !isempty(KC.reduced_blocked_terms(reduced))
    @test isempty(KC.reduced_trotter_terms(reduced))

    occupation = @inferred KC.reduce_occupations(reduced)
    occupation_sector, _ = only(KC.occupation_reduced_terms(occupation))
    @test parameters(occupation_sector) == KC.ParameterMonomial(:γ)^2

    # Build the independent 2𝒩 oracle on the same pre-quotient momentum basis. Both the
    # generated expression and the oracle then pass through KC's exact loop quotient.
    basis = KC.momentum_basis(occupation_sector)
    external = KC.external_wigner_momentum(occupation_sector)
    external_index = only(i for (i, variable) in enumerate(basis) if variable == external)
    loop_indices = [i for i in eachindex(basis.variables) if i != external_index]
    @test length(loop_indices) == 2

    k = KC.basis_momentum(basis, external_index)
    q1 = KC.basis_momentum(basis, loop_indices[1])
    q2 = KC.basis_momentum(basis, loop_indices[2])
    q = -k + q1 + q2
    C = KC.ComplexRationals
    n(momentum) =
        OccupationPolynomial(OccupationAtom(strict_qp_breathing_ϕ, momentum), one(C))
    nk, nq, nq1, nq2 = n(k), n(q), n(q1), n(q2)

    carleman_oracle =
        2 * (
            nq1 * nq2 +
            nq1 * nq2 * nq +
            nq1 * nq2 * nk +
            nq * nk +
            nq1 * nq * nk +
            nq2 * nq * nk
        )
    oracle_expression = typeof(occupation)(
        Dict(occupation_sector => carleman_oracle),
        KC.order(occupation),
        target_family(occupation),
        parameters(occupation),
        wigner_context(occupation),
    )

    quotient = @inferred KC.quotient_momenta(occupation)
    kernel = @inferred collision_kernel(quotient)
    expected_kernel = @inferred collision_kernel(oracle_expression)
    @test collision_kernel_terms(kernel) == collision_kernel_terms(expected_kernel)
    @test length(collision_kernel_terms(kernel)) == 1

    sector, polynomial = only(collision_kernel_terms(kernel))
    @test parameters(sector) == KC.ParameterMonomial(:γ)^2
    @test length(frequency_support(sector).shells) == 1
    @test isempty(frequency_support(sector).principal_values)

    degrees = sort(collect(length(monomial) for (monomial, _) in polynomial))
    @test degrees == [2, 2, 3, 3, 3]
end
