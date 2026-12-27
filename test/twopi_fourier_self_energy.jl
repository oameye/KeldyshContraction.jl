using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian, ChargedInteractionLagrangian
import KeldyshContraction as KC

@qfields twopi_fourier_ψ::Boson twopi_fourier_χ::Boson twopi_fourier_φ::Boson

function twopi_fourier_hs_interaction()
    ψc = twopi_fourier_ψ[Classical]
    ψq = twopi_fourier_ψ[Quantum]
    χc = twopi_fourier_χ[Classical]
    χq = twopi_fourier_χ[Quantum]
    forward = ψc^2 * bar(χq) + 2 * ψc * ψq * bar(χc) + (1 // 4) * ψq^2 * bar(χq)
    return ChargedInteractionLagrangian(
        -im * (forward + bar(forward)),
        twopi_fourier_ψ => 1,
        twopi_fourier_χ => 2;
        parameter=:h,
    )
end

function certify_twopi_fourier_component(coordinate, fourier)
    @test length(coordinate) == length(fourier)
    for (graph, _) in fourier
        @test graph.external_count == 1
        @test graph.loop_count == 1
    end
end

@testset "pre-amputation 2PI Fourier lowering" begin
    L = twopi_fourier_hs_interaction()
    Γ2 = @inferred TwoPIEffectiveAction(L, Val(2), Val(3))

    for target in (twopi_fourier_ψ, twopi_fourier_χ)
        coordinate = @inferred SelfEnergy(Γ2, target)
        fourier = @inferred KC.twopi_fourier_self_energy(Γ2, target)

        @test KC.parameters(fourier) == KC.parameters(Γ2)
        @test KC.target_family(fourier) == target
        @test KC.order(fourier) == KC.order(Γ2)
        @test KC.statistics(fourier) === Boson

        certify_twopi_fourier_component(
            KC.keldysh_component(coordinate), KC.keldysh_component(fourier)
        )
        certify_twopi_fourier_component(
            KC.retarded_component(coordinate), KC.retarded_component(fourier)
        )
        certify_twopi_fourier_component(
            KC.advanced_component(coordinate), KC.advanced_component(fourier)
        )

        @test_throws ArgumentError fourier_transform(coordinate)
        @test wigner_transform(fourier; gradient_order=Val(0)) !== nothing
    end
end

# Single-family quartic vertices with the derivative on ψ, on ψ̄, or on both. At second order the
# skeleton is the sunset graph, whose lines join distinct vertices, so the 2PI lowering must
# reproduce the ordinary Fourier skeleton exactly, contribution set by contribution set.
function twopi_fourier_derivative_vertex(placement::Symbol)
    c = twopi_fourier_φ[Classical]
    q = twopi_fourier_φ[Quantum]
    on_ψ = placement in (:ψ, :both)
    on_ψbar = placement in (:ψbar, :both)
    derivative(field, apply) = apply ? partial(field, :x) : field
    first_term = (derivative(c, on_ψ)^2 + q^2) * derivative(bar(c), on_ψbar) * bar(q)
    second_term = c * derivative(q, on_ψ) * (bar(c)^2 + derivative(bar(q), on_ψbar)^2)
    return InteractionLagrangian(-(1 // 2) * (first_term + second_term), :g)
end

for placement in (:ψ, :ψbar, :both)
    @testset "2PI Fourier lowering reproduces the derivative skeleton ($placement)" begin
        L = twopi_fourier_derivative_vertex(placement)
        Γ2 = @inferred TwoPIEffectiveAction(L, Val(2), Val(4))
        fourier = @inferred KC.twopi_fourier_self_energy(Γ2, twopi_fourier_φ)
        reference = KC.skeleton_self_energy(
            fourier_transform(DressedPropagator(L, Val(2), Val(5)))
        )

        for component in
            (KC.keldysh_component, KC.retarded_component, KC.advanced_component)
            actual = component(fourier)
            expected = component(reference)
            @test !isempty(actual)
            @test Set(first(entry) for entry in actual) ==
                Set(first(entry) for entry in expected)
            for (graph, contributions) in actual
                @test isequal(contributions, expected.diagrams[graph])
            end
        end
    end
end
