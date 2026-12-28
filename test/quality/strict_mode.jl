# StrictModeTest compiler-verified proofs for KeldyshContraction's numerical tier:
# type stability (`@test_typestable`), zero boxing/dynamic dispatch (`@test_noboxing`),
# zero allocation (`@test_strict`, `@test_allocated_zero`), `--trim=safe` compatibility
# (`@test_trim_compatible`), and compiled-table verification (`test_compiled`).

using Test
using ForwardDiff
using KeldyshContraction
import KeldyshContraction as KC
using StrictMode: nfailures
using StrictModeTest:
    @test_allocated_zero,
    @test_noboxing,
    @test_strict,
    @test_trim_compatible,
    @test_typestable,
    test_compiled

@testset "StrictMode: WignerJet Moyal algebra" begin
    j1a = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1))
    j1b = WignerJet(1.5 - 0.2im, (-0.1, 0.5), (0.2, -0.3))
    @test_strict KC.moyal_star(j1a, j1b; order=Val(1))
    @test_trim_compatible KC.moyal_star(j1a, j1b; order=Val(1))

    j1m_a = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1); signature=:minkowski)
    j1m_b = WignerJet(1.5 - 0.2im, (-0.1, 0.5), (0.2, -0.3); signature=:minkowski)
    @test_strict KC.moyal_star(j1m_a, j1m_b; order=Val(1))

    j2a = WignerJet(2.0 + 0.1im, 0.5, 0.3, 0.4, 0.2, 0.6)
    j2b = WignerJet(1.5 - 0.2im, -0.2, 0.7, 0.8, -0.3, 0.5)
    @test_strict KC.moyal_star(j2a, j2b; order=Val(2))
    @test_trim_compatible KC.moyal_star(j2a, j2b; order=Val(2))

    # ForwardDiff through order-1 Moyal star
    d_a = WignerJet(
        ForwardDiff.Dual(2.0, 1.0) + 0.1im,
        (ForwardDiff.Dual(0.3, 0.0), ForwardDiff.Dual(-0.2, 0.0)),
        (ForwardDiff.Dual(0.4, 0.0), ForwardDiff.Dual(0.1, 0.0)),
    )
    d_b = WignerJet(
        ForwardDiff.Dual(1.5, 0.0) - 0.2im,
        (ForwardDiff.Dual(-0.1, 0.0), ForwardDiff.Dual(0.5, 0.0)),
        (ForwardDiff.Dual(0.2, 0.0), ForwardDiff.Dual(-0.3, 0.0)),
    )
    @test_strict KC.moyal_star(d_a, d_b; order=Val(1))
    @test true
end

@testset "StrictMode: ContourGrid, thermal_propagator, Langreth" begin
    grid_kp = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    G_f = KC.thermal_propagator(grid_kp, Fermion; energy=0.8)
    G_b = KC.thermal_propagator(grid_kp, Boson; energy=1.1)
    G_rb = KC.thermal_propagator(grid_kp, RealBoson; energy=1.1)

    @test_typestable KC.thermal_propagator(grid_kp, Fermion; energy=0.8)
    @test_typestable KC.thermal_propagator(grid_kp, RealBoson; energy=1.1)
    @test_noboxing KC.thermal_propagator(grid_kp, Boson; energy=1.1)

    @test_typestable KC.langreth_convolution_slice(G_f, G_f, grid_kp, 6; order=4)
    @test_noboxing KC.langreth_convolution_slice(G_f, G_f, grid_kp, 6; order=4)
    @test_trim_compatible KC.langreth_convolution_slice(G_f, G_f, grid_kp, 6; order=4)

    grid_kel = ContourGrid(KeldyshContour(); nt=6, dt=0.1)
    G_kel = KC.restrict_contour(G_b, KeldyshContour())
    @test_typestable KC.langreth_convolution_slice(G_kel, G_kel, grid_kel, 6; order=4)
    @test_noboxing KC.langreth_convolution_slice(G_kel, G_kel, grid_kel, 6; order=4)
    @test_trim_compatible KC.langreth_convolution_slice(G_kel, G_kel, grid_kel, 6; order=4)

    @test_strict KC.check_kms_boundary(Fermion, G_f[:matsubara][1], G_f[:matsubara][end])
    @test_strict KC.check_kms_boundary(
        RealBoson, G_rb[:matsubara][1], G_rb[:matsubara][end]
    )
    @test true
end

@testset "StrictMode: CompiledPlan, CompiledCollision, CompiledContourSelfEnergy" begin
    @qfields ϕ::RealBoson ψ::Boson cu::Fermion cd::Fermion
    @params λ::Real g::Real U::Real

    # 1D & 2D CompiledPlan
    S_phi4 = keldysh_action(-(λ / 24) * ϕ^4)
    Σ1 = self_energy(S_phi4, 1)
    gf1 = (comp, _fam, p) -> ComplexF64(inv(p[1]^2 + 1.0))
    plan1 = compile(Σ1; G=gf1, component=:R)
    u1, p1 = [0.1], [0.2, 1.0]
    @test (@inferred plan1(u1, p1)) isa ComplexF64
    @test_allocated_zero plan1(u1, p1)

    gf2 = (comp, _fam, p) -> inv(p[1]^2 + p[2]^2 + 1.0 + 0.1im)
    plan2 = compile(Σ1; G=gf2, component=:R, spatial_dim=2)
    u2, p2 = [0.1, -0.3], (q=(0.2, -0.1), λ=0.5)
    @test (@inferred plan2(u2, p2)) isa ComplexF64
    @test_allocated_zero plan2(u2, p2)

    # CompiledCollision in-place
    S_b = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    C_el = collision_kernel(S_b, 2)
    kgrid = KC.MomentumGrid(collect(range(-1.5, 1.5; length=5)))
    rhs! = compile(C_el; grid=kgrid, dispersion=k -> 0.5 * k^2, params=(g=0.5,), width=0.25)
    u_occ = [1.0 / (exp(k[1]^2 + 0.5) - 1.0) for k in kgrid.points]
    du_occ = similar(u_occ)
    @test (@inferred rhs!(du_occ, u_occ, (g=0.5,), 0.0)) === du_occ

    # CompiledContourSelfEnergy in-place (Keldysh, KP single, KP multi Hubbard)
    Σ_b = self_energy(S_b, 1:2)
    grid_kel = ContourGrid(KeldyshContour(); nt=6, dt=0.1)
    grid_kp = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    G_b = KC.thermal_propagator(grid_kp, Boson; energy=1.1)
    G_b_kel = KC.restrict_contour(G_b, KeldyshContour())

    fn_kel = compile(Σ_b, grid_kel)
    out_kel = fn_kel(G_b_kel; params=(g=0.4,))
    hf_kel, corr_kel = zero(out_kel.hf), zero(out_kel.corr)
    @test (@inferred fn_kel(hf_kel, corr_kel, G_b_kel; params=(g=0.4,))) isa NamedTuple
    @test_allocated_zero fn_kel(hf_kel, corr_kel, G_b_kel; params=(g=0.4,))

    fn_kp = compile(Σ_b, grid_kp)
    out_kp = fn_kp(G_b; params=(g=0.4,))
    hf_kp, corr_kp = zero(out_kp.hf), zero(out_kp.corr)
    @test (@inferred fn_kp(hf_kp, corr_kp, G_b; params=(g=0.4,))) isa NamedTuple
    @test_allocated_zero fn_kp(hf_kp, corr_kp, G_b; params=(g=0.4,))

    S_hub = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd)
    Σ_hub = self_energy(S_hub, 1:2; target=cu)
    fn_hub = compile(Σ_hub, grid_kp)
    Gs_hub = (
        cu=KC.thermal_propagator(grid_kp, Fermion; energy=0.5),
        cd=KC.thermal_propagator(grid_kp, Fermion; energy=1.2),
    )
    out_hub = fn_hub(Gs_hub; params=(U=0.4,))
    hf_hub, corr_hub = zero(out_hub.hf), zero(out_hub.corr)
    @test (@inferred fn_hub(hf_hub, corr_hub, Gs_hub; params=(U=0.4,))) isa NamedTuple
    @test_allocated_zero fn_hub(hf_hub, corr_hub, Gs_hub; params=(U=0.4,))
end

@testset "StrictMode: compiled numerical API table" begin
    numerical_api = (
        KC.moyal_star,
        KC.moyal_poisson_bracket,
        KC.thermal_propagator,
        KC.langreth_convolution_slice,
        KC.restrict_contour,
        KC.check_kms_boundary,
    )
    res = test_compiled(KeldyshContraction; guarantees=(:typestable,), only=numerical_api)
    nfailures(res) == 0 || display(res)
    @test nfailures(res) == 0
end
