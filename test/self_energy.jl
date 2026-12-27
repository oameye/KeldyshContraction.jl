using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian

@testset "self_energy_type" begin
    using KeldyshContraction: self_energy_type, SmallCollections
    using KeldyshContraction: PropagatorType.Keldysh as Keldysh
    dict = SmallCollections.SmallDict{2}(:in => Keldysh, :out => Keldysh)
    @test_throws "should be zero" self_energy_type(Boson, dict)
end

@testset "first-order self-energy of a quadratic interaction" begin
    @qfields ϕ::Boson
    c, q = ϕ[Classical], ϕ[Quantum]
    L = InteractionLagrangian(-(c * bar(q) + q * bar(c)))

    # One vertex and no internal propagator: the self-energy is a local constant.
    Σ = SelfEnergy(DressedPropagator(L, Val(1), Val(2)))
    @test isempty(Σ.keldysh)
    @test only(values(Σ.retarded.diagrams)) == 1
    @test only(values(Σ.advanced.diagrams)) == 1
    @test repr(Σ.retarded) == "1"
    @test sprint(KeldyshContraction.write_latex, Σ.retarded) == "1"

    Σ_direct = SelfEnergy(L, Val(1), Val(2))
    @test isempty(Σ_direct.keldysh)
    @test only(values(Σ_direct.retarded.diagrams)) == 1
end
