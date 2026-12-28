using KeldyshContraction, Test
using KeldyshContraction: kinetic_expression

@testset "spectral/statistical lowering rejects nonzero Wigner gradient order" begin
    @qfields ϕ::Boson
    @params g
    Σ = self_energy(keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2), 1)
    Σ_w1 = wigner_transform(Σ; gradient_order=Val(1))
    @test_throws MethodError kinetic_expression(Σ_w1)
end
