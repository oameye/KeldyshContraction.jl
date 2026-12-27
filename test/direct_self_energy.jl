using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
import KeldyshContraction as KC

function test_direct_self_energy_equal(direct, reference)
    @test direct.keldysh == reference.keldysh
    @test direct.retarded == reference.retarded
    @test direct.advanced == reference.advanced
    @test KC.parameters(direct) == KC.parameters(reference)
    @test KC.target_family(direct) == KC.target_family(reference)
    @test KC.order(direct) == KC.order(reference)
end

function test_direct_self_energy_sum_equal(direct, reference)
    @test direct isa typeof(reference)
    @test Set(KC.parameters(direct)) == Set(KC.parameters(reference))
    for p in KC.parameters(reference)
        test_direct_self_energy_equal(direct[p], reference[p])
    end
    @test KC.order(direct) == KC.order(reference)
end

@testset "Direct self-energy generation" begin
    @qfields direct_Σ_ϕ::Boson
    c, q = direct_Σ_ϕ[Classical], direct_Σ_ϕ[Quantum]
    elastic = -(0.5 * (c^2 + q^2) * bar(c) * bar(q) + 0.5 * c * q * (bar(c)^2 + bar(q)^2))
    L = InteractionLagrangian(elastic, :g)

    for (order, edges) in ((Val(2), Val(5)), (Val(3), Val(7)))
        reference = SelfEnergy(DressedPropagator(L, order, edges))
        direct = SelfEnergy(L, order, edges)
        test_direct_self_energy_equal(direct, reference)
    end

    loss =
        0.5 *
        bar(c) *
        bar(q) *
        (
            c(KC.Regularisation.Minus) * c(KC.Regularisation.Minus) +
            q(KC.Regularisation.Minus) * q(KC.Regularisation.Minus)
        ) -
        0.5 *
        c(KC.Regularisation.Plus) *
        q(KC.Regularisation.Plus) *
        (bar(c) * bar(c) + bar(q) * bar(q)) +
        bar(c) *
        bar(q) *
        (
            c(KC.Regularisation.Plus) * q(KC.Regularisation.Plus) +
            c(KC.Regularisation.Minus) * q(KC.Regularisation.Minus)
        )
    L_loss = InteractionLagrangian(loss, :γ)
    reference_loss = SelfEnergy(
        DressedPropagator(L_loss, Val(2), Val(5); preserve_regularisation=true)
    )
    direct_loss = SelfEnergy(L_loss, Val(2), Val(5); preserve_regularisation=true)
    test_direct_self_energy_equal(direct_loss, reference_loss)

    @testset "bosonic LagrangianSum" begin
        L_g = InteractionLagrangian(elastic, :g)
        L_h = InteractionLagrangian(elastic, :h)
        Ls = L_g + L_h
        for (order, edges) in ((Val(2), Val(5)), (Val(3), Val(7)))
            reference = SelfEnergy(DressedPropagator(Ls, order, edges))
            direct = SelfEnergy(Ls, order, edges)
            test_direct_self_energy_sum_equal(direct, reference)
        end

        # Mixed regularised terms, per-term simplify flags, and a non-default target.
        Ls_loss = L_loss + L_g
        for kwargs in (
            (; preserve_regularisation=true), (; simplify=[true, false], target=direct_Σ_ϕ)
        )
            reference = SelfEnergy(DressedPropagator(Ls_loss, Val(2), Val(5); kwargs...))
            direct = SelfEnergy(Ls_loss, Val(2), Val(5); kwargs...)
            test_direct_self_energy_sum_equal(direct, reference)
        end
    end

    @testset "fermionic" begin
        @qfields direct_ψ::Fermion direct_χ::Fermion
        ψ₁, ψ₂ = direct_ψ[One], direct_ψ[Two]
        vertex = ψ₁ * ψ₂ * bar(ψ₁) * bar(ψ₂)
        L_u = InteractionLagrangian(vertex, :u)
        L_v = InteractionLagrangian(vertex, :v)

        for (order, edges) in ((Val(2), Val(5)), (Val(3), Val(7)))
            reference = SelfEnergy(DressedPropagator(L_u, order, edges))
            test_direct_self_energy_equal(SelfEnergy(L_u, order, edges), reference)

            Ls = L_u + L_v
            reference = SelfEnergy(DressedPropagator(Ls, order, edges))
            test_direct_self_energy_sum_equal(SelfEnergy(Ls, order, edges), reference)
        end

        for kwargs in
            ((; preserve_regularisation=true), (; simplify=false), (; target=direct_ψ))
            reference = SelfEnergy(DressedPropagator(L_u, Val(2), Val(5); kwargs...))
            test_direct_self_energy_equal(
                SelfEnergy(L_u, Val(2), Val(5); kwargs...), reference
            )
        end

        # A multi-family interaction requires an explicit target.
        χ₂ = direct_χ[Two]
        L_mixed = InteractionLagrangian(ψ₁ * χ₂ * bar(ψ₁) * bar(χ₂), :u)
        @test_throws ArgumentError SelfEnergy(L_mixed, Val(1), Val(3))
        reference = SelfEnergy(DressedPropagator(L_mixed, Val(1), Val(3); target=direct_ψ))
        test_direct_self_energy_equal(
            SelfEnergy(L_mixed, Val(1), Val(3); target=direct_ψ), reference
        )

        Ls_mixed = L_mixed + InteractionLagrangian(ψ₁ * χ₂ * bar(ψ₁) * bar(χ₂), :v)
        reference = SelfEnergy(DressedPropagator(Ls_mixed, Val(2), Val(5); target=direct_ψ))
        test_direct_self_energy_sum_equal(
            SelfEnergy(Ls_mixed, Val(2), Val(5); target=direct_ψ), reference
        )
    end
end
