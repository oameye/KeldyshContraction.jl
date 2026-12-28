using KeldyshContraction
import KeldyshContraction as KC
using Test
using JET

function cas_wigner_jet_workload()
    a = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1))
    b = WignerJet(1.5 - 0.2im, (-0.1, 0.5), (0.2, -0.3))
    c = a * inv(b)
    return KC.moyal_star(a, c; order=Val(1))
end

function cas_contour_workload()
    grid = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    G_f = KC.thermal_propagator(grid, Fermion; energy=0.8)
    return KC.langreth_convolution_slice(G_f, G_f, grid, 6; order=4)
end

function cas_qexpr_workload()
    @qfields ψ::Boson
    @params g::Real
    S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    return change_basis(S, AsymmetricRAK())
end

function cas_self_energy_workload()
    @qfields ϕ::RealBoson
    @params λ::Real
    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ = self_energy(S, 1)
    return matrix(Σ)
end

@static if isempty(VERSION.prerelease)
    @testset "JET report_package" begin
        rep = JET.report_package(KeldyshContraction; target_modules=(KeldyshContraction,))
        @show rep
        @test isempty(JET.get_reports(rep))
    end

    @testset "JET WignerJet workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_wigner_jet_workload()
    end

    @testset "JET ContourGrid & Gregory workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_contour_workload()
    end
end
