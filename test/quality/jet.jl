using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: ContourGrid, KeldyshContour, WignerJet
using ForwardDiff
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

const _JET_PLAN = let
    @qfields ϕ::RealBoson
    @params λ::Real
    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ = self_energy(S, 1)
    gf = (comp, fam, p) -> ComplexF64(1.0 / (p[1]^2 + 1.0))
    KC.compile_callbacks(Σ; G=gf, component=Retarded)
end

function cas_compiled_plan_workload()
    return _JET_PLAN([0.1], [0.2, 1.0])
end

const _JET_COLLISION, _JET_COLLISION_U, _JET_COLLISION_P = let
    @qfields ψ::Boson
    @params g::Real
    S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    C = KC.kinetic_kernel(S, 2)
    grid = KC.MomentumGrid(collect(range(-2.0, 2.0; length=7)))
    cc = KC.compile_kernel(C; grid=grid, dispersion=k -> k^2, params=(g=0.5,), width=0.2)
    u = [1.0 / (exp(k[1]^2 + 0.5) - 1.0) for k in grid.points]
    (cc, u, (g=0.5,))
end

function cas_compiled_collision_workload()
    return _JET_COLLISION(_JET_COLLISION_U, _JET_COLLISION_P)
end

# CompiledContourSelfEnergy in-place fixtures (Keldysh single, KP single, KP multi Hubbard)
const _JET_CSE_KEL, _JET_CSE_KEL_G, _JET_CSE_KEL_HF, _JET_CSE_KEL_CORR = let
    @qfields b::Boson
    @params g::Real
    S = keldysh_action(-(g / 2) * bar(b)^2 * b^2)
    Σ = self_energy(S, 1:2; skeleton=true)
    grid = ContourGrid(KeldyshContour(); nt=6, dt=0.1)
    fn = compile(Σ, grid)
    grid_kp = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    G_kel = KC.restrict_contour(
        KC.thermal_propagator(grid_kp, Boson; energy=1.1), KeldyshContour()
    )
    out = fn(G_kel; params=(g=0.4,))
    (fn, G_kel, zero(out.hf), zero(out.corr))
end

const _JET_CSE_KP, _JET_CSE_KP_G, _JET_CSE_KP_HF, _JET_CSE_KP_CORR = let
    @qfields b::Boson
    @params g::Real
    S = keldysh_action(-(g / 2) * bar(b)^2 * b^2)
    Σ = self_energy(S, 1:2; skeleton=true)
    grid = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    fn = compile(Σ, grid)
    G_kp = KC.thermal_propagator(grid, Boson; energy=1.1)
    out = fn(G_kp; params=(g=0.4,))
    (fn, G_kp, zero(out.hf), zero(out.corr))
end

const _JET_CSE_HUB, _JET_CSE_HUB_G, _JET_CSE_HUB_HF, _JET_CSE_HUB_CORR = let
    @qfields cu::Fermion cd::Fermion
    @params U::Real
    S = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd)
    Σ = self_energy(S, 1:2; target=cu, skeleton=true)
    grid = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    fn = compile(Σ, grid)
    G_up = KC.thermal_propagator(grid, Fermion; energy=0.5)
    G_dn = KC.thermal_propagator(grid, Fermion; energy=1.2)
    Gs = (cu=G_up, cd=G_dn)
    out = fn(Gs; params=(U=0.4,))
    (fn, Gs, zero(out.hf), zero(out.corr))
end

function cas_cse_keldysh_inplace_workload()
    return _JET_CSE_KEL(_JET_CSE_KEL_HF, _JET_CSE_KEL_CORR, _JET_CSE_KEL_G; params=(g=0.4,))
end

function cas_cse_kp_inplace_workload()
    return _JET_CSE_KP(_JET_CSE_KP_HF, _JET_CSE_KP_CORR, _JET_CSE_KP_G; params=(g=0.4,))
end

function cas_cse_hubbard_inplace_workload()
    return _JET_CSE_HUB(_JET_CSE_HUB_HF, _JET_CSE_HUB_CORR, _JET_CSE_HUB_G; params=(U=0.4,))
end

# 2D CompiledPlan + ForwardDiff.gradient fixture
const _JET_PLAN_2D = let
    @qfields ϕ::RealBoson
    @params λ::Real
    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ = self_energy(S, 1)
    gf2 = (comp, _fam, p) -> inv(p[1]^2 + p[2]^2 + 1.0 + 0.1im)
    KC.compile_callbacks(Σ; G=gf2, component=Retarded, spatial_dim=2)
end
_jet_2d_plan_obj(u) = real(_JET_PLAN_2D(u, (q=(0.2, -0.1), λ=0.5)))
const _JET_PLAN_2D_X = [0.1, -0.3]
const _JET_PLAN_2D_CFG = ForwardDiff.GradientConfig(
    _jet_2d_plan_obj, _JET_PLAN_2D_X, ForwardDiff.Chunk{2}()
)

function cas_2d_plan_ad_workload()
    return ForwardDiff.gradient(_jet_2d_plan_obj, _JET_PLAN_2D_X, _JET_PLAN_2D_CFG)
end

# WignerRep{1} CompiledPlan (:K and :all) fixtures
const _JET_PLAN_W1_K, _JET_PLAN_W1_ALL = let
    @qfields ϕ::RealBoson
    @params λ::Real
    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ_w1 = wigner_transform(self_energy(S, 2; skeleton=true); gradient_order=Val(1))
    gf_w1 =
        (comp, _fam, p) -> begin
            ω = p[1]
            if comp isa Retarded
                v = inv(ω + 0.5im)
                return WignerJet(v, (0.2 * v,), (-v^2,))
            elseif comp isa Advanced
                v = inv(ω - 0.5im)
                return WignerJet(v, (0.2 * v,), (-v^2,))
            else
                d = ω^2 + 0.25
                v = -1.0im / d
                return WignerJet(v, (0.2 * v,), (2.0im * ω / d^2,))
            end
        end
    (
        KC.compile_callbacks(Σ_w1; G=gf_w1, component=Keldysh),
        KC.compile_callbacks(Σ_w1; G=gf_w1, component=KC.AllComponents),
    )
end

function cas_w1_plan_k_workload()
    return _JET_PLAN_W1_K([0.2, -0.3], [0.7, 1.0])
end

function cas_w1_plan_all_workload()
    return _JET_PLAN_W1_ALL([0.2, -0.3], [0.7, 1.0])
end

# Multi-species CompiledCollision with mixed-Dual NamedTuple ((cu=u_dual, cd=u_float))
const _JET_HUB_COLLISION, _JET_HUB_U_DUAL, _JET_HUB_U_FLOAT, _JET_HUB_P = let
    @qfields cu::Fermion cd::Fermion
    @params U::Real
    S = keldysh_action(-U * bar(cu) * bar(cd) * cd * cu)
    C = KC.kinetic_kernel(S, 2; target=cu)
    grid = KC.MomentumGrid(collect(range(-1.5, 1.5; length=5)))
    cc = KC.compile_kernel(
        C;
        grid=grid,
        dispersion=(cu=k -> 0.5 * k^2, cd=k -> 0.5 * k^2),
        width=0.25,
        params=(U=0.8,),
    )
    u_float = [0.6 / (1.0 + exp(k[1]^2)) for k in grid.points]
    u_dual = [
        ForwardDiff.Dual{Nothing,Float64,2}(
            0.5 / (1.0 + exp(k[1]^2)), ForwardDiff.Partials((1.0, 0.0))
        ) for k in grid.points
    ]
    (cc, u_dual, u_float, (U=0.8,))
end

function cas_hubbard_collision_mixed_dual_workload()
    return _JET_HUB_COLLISION((cu=_JET_HUB_U_DUAL, cd=_JET_HUB_U_FLOAT), _JET_HUB_P)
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

    @testset "JET CompiledPlan hot-loop workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_compiled_plan_workload()
    end

    @testset "JET CompiledCollision hot-loop workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_compiled_collision_workload()
    end

    @testset "JET CompiledContourSelfEnergy in-place workloads" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_cse_keldysh_inplace_workload()
        JET.@test_opt target_modules = (KeldyshContraction,) cas_cse_kp_inplace_workload()
        JET.@test_opt target_modules = (KeldyshContraction,) cas_cse_hubbard_inplace_workload()
    end

    @testset "JET 2D CompiledPlan + ForwardDiff.gradient workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_2d_plan_ad_workload()
    end

    @testset "JET WignerRep{1} CompiledPlan (:K and :all) workloads" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_w1_plan_k_workload()
        JET.@test_opt target_modules = (KeldyshContraction,) cas_w1_plan_all_workload()
    end

    @testset "JET Multi-species CompiledCollision mixed-Dual workload" begin
        JET.@test_opt target_modules = (KeldyshContraction,) cas_hubbard_collision_mixed_dual_workload()
    end
end
