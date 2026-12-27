using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
import KeldyshContraction as KC

@qfields spectral_width_ϕ::Boson

function generated_first_order_loss_self_energy()
    c = spectral_width_ϕ[Classical]
    q = spectral_width_ϕ[Quantum]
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
    G = DressedPropagator(L, Val(1), Val(3); simplify=true, _set_reg_to_zero=false)
    ΣF = SelfEnergy(fourier_transform(G))
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    return @inferred kinetic_expression(ΣW)
end

@testset "generated first-order loss spectral self-energy" begin
    Σ = generated_first_order_loss_self_energy()
    kernel = @inferred KC.spectral_self_energy_kernel(Σ)

    @test KC.order(kernel) == 1
    @test KC.statistics(kernel) === Boson
    @test KC.parameters(kernel) == KC.ParameterMonomial(:γ)
    @test KC.target_family(kernel) === spectral_width_ϕ
    @test KC.gradient_order(kernel) == Val(0)
    @test isempty(KC.spectral_self_energy_blocked_terms(kernel))
    @test isempty(KC.spectral_self_energy_trotter_terms(kernel))
    @test length(KC.spectral_self_energy_terms(kernel)) == 1

    sector, polynomial = only(KC.spectral_self_energy_terms(kernel))
    @test KC.parameters(sector) == KC.ParameterMonomial(:γ)
    @test isempty(KC.frequency_support(sector).shells)
    @test isempty(KC.frequency_support(sector).principal_values)

    basis = KC.momentum_basis(sector)
    external = KC.external_wigner_momentum(sector)
    external_index = only(i for (i, variable) in enumerate(basis) if variable == external)
    loop_index = only(i for i in eachindex(basis.variables) if i != external_index)
    q = KC.basis_momentum(basis, loop_index)
    C = KC.ComplexRationals
    nq = KC.OccupationPolynomial(KC.OccupationAtom(spectral_width_ϕ, q), one(C))

    # A_Σ = im(Σᴿ-Σᴬ) = Γ.  Equal-time regularisation cancels the vacuum piece,
    # leaving Γ(k) = 4γ ∫_q n_q for bosonic two-body loss.
    @test polynomial == 4 * nq
end

@testset "generated loss collision is -Γ n_k from the same self-energy" begin
    Σ = generated_first_order_loss_self_energy()
    Γsector, Γ = only(KC.spectral_self_energy_terms(KC.spectral_self_energy_kernel(Σ)))

    reduced = reduce_frequencies(spectral_dispersive(off_shell_collision(Σ)))
    occupation = KC.reduce_occupations(reduced)
    collision = collision_kernel(KC.quotient_momenta(occupation))
    sector, Cn = only(KC.collision_kernel_terms(collision))
    @test KC.momentum_basis(sector) == KC.momentum_basis(Γsector)
    @test KC.external_wigner_momentum(sector) == KC.external_wigner_momentum(Γsector)

    basis = KC.momentum_basis(sector)
    external = KC.external_wigner_momentum(sector)
    external_index = only(i for (i, variable) in enumerate(basis) if variable == external)
    k = KC.basis_momentum(basis, external_index)
    nk = KC.OccupationPolynomial(
        KC.OccupationAtom(spectral_width_ϕ, k), one(KC.ComplexRationals)
    )

    # Strict-QP loss: C_n = -Γ n_k, with the same Γ and without an extra σ/2 factor.
    @test Cn == -1 * Γ * nk
end

@testset "spectral self-energy evaluates occupation background before momentum integration" begin
    kernel = @inferred KC.spectral_self_energy_kernel(
        generated_first_order_loss_self_energy()
    )
    source_sector, _ = only(KC.spectral_self_energy_terms(kernel))
    background = KC.OccupationBackground(_ -> 3 // 1, Rational{Int64})

    evaluated = @inferred KC.evaluate_spectral_self_energy_background(kernel, background)
    @test evaluated isa KC.BackgroundSpectralSelfEnergyKernel
    @test KC.order(evaluated) == KC.order(kernel)
    @test KC.statistics(evaluated) === KC.statistics(kernel)
    @test KC.target_family(evaluated) === KC.target_family(kernel)
    @test KC.parameters(evaluated) == KC.parameters(kernel)
    @test KC.gradient_order(evaluated) == KC.gradient_order(kernel)
    @test KC.wigner_context(evaluated) == KC.wigner_context(kernel)
    @test isempty(KC.spectral_self_energy_blocked_terms(evaluated))
    @test isempty(KC.spectral_self_energy_trotter_terms(evaluated))

    sector, coefficient = only(KC.background_spectral_self_energy_terms(evaluated))
    @test sector == source_sector
    @test coefficient == 12 // 1

    zero_background = KC.OccupationBackground(_ -> 0 // 1, Rational{Int64})
    zero_evaluated = @inferred KC.evaluate_spectral_self_energy_background(
        kernel, zero_background
    )
    @test isempty(KC.background_spectral_self_energy_terms(zero_evaluated))
end

@testset "collision_kernel rejects unnormalized occupation expressions" begin
    Σ = generated_first_order_loss_self_energy()
    reduced = reduce_frequencies(KC._spectral_self_energy_frequency_problem(Σ))
    unnormalized = KC._occupation_reduced_expression(
        reduced, KC.occupation_substitute; collision_normalized=false
    )
    quotient = KC.quotient_momenta(unnormalized)
    @test !unnormalized.collision_normalized
    @test !quotient.collision_normalized
    @test_throws ArgumentError collision_kernel(unnormalized)
    @test_throws ArgumentError collision_kernel(quotient)
end
