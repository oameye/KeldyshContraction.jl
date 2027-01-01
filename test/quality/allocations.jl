# Steady-state warmed allocation contracts on hot numerical kernels.

using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: ContourGrid, KeldyshContour, WignerJet

function measure_alloc(f::F) where {F}
    f()
    f()
    return @allocated f()
end

function check_compiled_plan_allocations()
    @qfields ϕ::RealBoson
    @params λ::Real
    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ = self_energy(S, 1)

    gf1 = (comp, _fam, p) -> ComplexF64(inv(p[1]^2 + 1.0))
    plan1 = KC.compile_callbacks(Σ; G=gf1, component=Retarded)
    u1 = [0.1]
    p1_vec = [0.2, 1.0]
    p1_nt = (q=0.2, λ=1.0)
    @test measure_alloc(() -> plan1(u1, p1_vec)) == 0
    @test measure_alloc(() -> plan1(u1, p1_nt)) == 0

    gf2 = (comp, _fam, p) -> ComplexF64(inv(p[1]^2 + p[2]^2 + 1.0 + 0.1im))
    plan2 = KC.compile_callbacks(Σ; G=gf2, component=Retarded, spatial_dim=2)
    u2 = [0.1, -0.3]
    p2_nt = (q=(0.2, -0.1), λ=0.5)
    @test measure_alloc(() -> plan2(u2, p2_nt)) == 0
end

function check_wigner_jet_allocations()
    a1 = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1))
    b1 = WignerJet(1.5 - 0.2im, (-0.1, 0.5), (0.2, -0.3))
    @test measure_alloc(() -> KC.moyal_star(a1, b1; order=Val(1))) == 0

    a2 = WignerJet(2.0 + 0.1im, 0.5, 0.3, 0.4, 0.2, 0.6)
    b2 = WignerJet(1.5 - 0.2im, -0.2, 0.7, 0.8, -0.3, 0.5)
    @test measure_alloc(() -> KC.moyal_star(a2, b2; order=Val(2))) == 0
end

function check_contour_self_energy_allocations()
    @qfields b::Boson
    @params g::Real
    S_b = keldysh_action(-(g / 2) * bar(b)^2 * b^2)
    Σ_b = self_energy(S_b, 1:2; skeleton=true)

    grid_kel = ContourGrid(KeldyshContour(); nt=6, dt=0.1)
    grid_kp = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)

    # Keldysh single-species in-place
    fn_kel = compile(Σ_b, grid_kel)
    G_kp = KC.thermal_propagator(grid_kp, Boson; energy=1.1)
    G_kel = KC.restrict_contour(G_kp, KeldyshContour())
    out_kel = fn_kel(G_kel; params=(g=0.4,))
    hf_kel = zero(out_kel.hf)
    corr_kel = zero(out_kel.corr)
    @test measure_alloc(() -> fn_kel(hf_kel, corr_kel, G_kel; params=(g=0.4,))) == 0

    # KP single-species in-place
    fn_kp = compile(Σ_b, grid_kp)
    out_kp = fn_kp(G_kp; params=(g=0.4,))
    hf_kp = zero(out_kp.hf)
    corr_kp = zero(out_kp.corr)
    @test measure_alloc(() -> fn_kp(hf_kp, corr_kp, G_kp; params=(g=0.4,))) == 0

    # KP multi-species Hubbard in-place
    @qfields cu::Fermion cd::Fermion
    @params U::Real
    S_hub = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd)
    Σ_hub = self_energy(S_hub, 1:2; target=cu, skeleton=true)
    fn_hub = compile(Σ_hub, grid_kp)
    G_up = KC.thermal_propagator(grid_kp, Fermion; energy=0.5)
    G_dn = KC.thermal_propagator(grid_kp, Fermion; energy=1.2)
    Gs_hub = (cu=G_up, cd=G_dn)
    out_hub = fn_hub(Gs_hub; params=(U=0.4,))
    hf_hub = zero(out_hub.hf)
    corr_hub = zero(out_hub.corr)
    @test measure_alloc(() -> fn_hub(hf_hub, corr_hub, Gs_hub; params=(U=0.4,))) == 0
end

function check_langreth_convolution_allocations()
    grid_kel = ContourGrid(KeldyshContour(); nt=6, dt=0.1)
    grid_kp = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)

    G_f_kp = KC.thermal_propagator(grid_kp, Fermion; energy=0.8)
    G_f_kel = KC.restrict_contour(G_f_kp, KeldyshContour())

    @test measure_alloc(
        () -> KC.langreth_convolution_slice(G_f_kel, G_f_kel, grid_kel, 6; order=4)
    ) <= 1600
    @test measure_alloc(
        () -> KC.langreth_convolution_slice(G_f_kp, G_f_kp, grid_kp, 6; order=4)
    ) <= 1600
end

@testset "Steady-state warmed allocations" begin
    @testset "CompiledPlan (1D & 2D)" begin
        check_compiled_plan_allocations()
    end

    @testset "WignerJet scalar moyal_star (order 1 & 2)" begin
        check_wigner_jet_allocations()
    end

    @testset "CompiledContourSelfEnergy in-place (Keldysh, KP, Hubbard)" begin
        check_contour_self_energy_allocations()
    end

    @testset "langreth_convolution_slice (Keldysh & KP)" begin
        check_langreth_convolution_allocations()
    end
end
