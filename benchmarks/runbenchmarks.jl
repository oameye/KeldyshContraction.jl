using BenchmarkTools
using KeldyshContraction
using KeldyshContraction: fourier_transform
using KeldyshContraction:
    ContourGrid,
    CoordinateRep,
    KonstantinovPerelContour,
    MomentumGrid,
    Orthogonal,
    WignerJet,
    contract_tensors,
    expand_skeleton,
    langreth_convolution,
    thermal_propagator

const SUITE = BenchmarkGroup()

# 1. Bosonic contact interaction: 1- & 2-loop self-energy, Fourier routing, collision kernel
let
    @qfields ψ::Boson
    @params g::Real γ::Real
    S_scat = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    S_loss = lindblad_action(ψ * ψ => γ)
    Σ2_coord = self_energy(S_scat, 2; representation=CoordinateRep)
    Σ2_mom = fourier_transform(Σ2_coord)
    C2 = KeldyshContraction.kinetic_kernel(Σ2_mom)

    SUITE["boson"]["self_energy_O1"] = @benchmarkable self_energy($S_scat, 1)
    SUITE["boson"]["self_energy_O2"] = @benchmarkable self_energy($S_scat, 2)
    SUITE["boson"]["fourier_transform_O2"] = @benchmarkable fourier_transform($Σ2_coord)
    SUITE["boson"]["collision_kernel_O2"] = @benchmarkable KeldyshContraction.kinetic_kernel(
        $Σ2_mom
    )
    SUITE["boson"]["two_body_loss_O1"] = @benchmarkable KeldyshContraction.kinetic_kernel(
        $S_loss, 1
    )

    # Compiled numerical hot loops
    G_fn = (R=p -> inv(p + 0.3im), A=p -> inv(p - 0.3im), K=p -> -0.6im / (p^2 + 0.09))
    plan2 = KeldyshContraction.compile_callbacks(Σ2_mom; G=G_fn, component=Retarded)
    u2 = [0.2, -0.1]
    p2 = (q=0.5, g=1.0)
    SUITE["compile"]["plan_O2_R"] = @benchmarkable $plan2($u2, $p2)

    kgrid = MomentumGrid(collect(range(-2.0, 2.0; length=11)))
    rhs! = KeldyshContraction.compile_kernel(
        C2; grid=kgrid, dispersion=p -> 0.5 * p^2, params=(g=0.5,), width=0.25
    )
    u_occ = [exp(-0.5 * p[1]^2) for p in kgrid.points]
    du_occ = similar(u_occ)
    SUITE["compile"]["boltzmann_rhs_N11"] = @benchmarkable $rhs!(
        $du_occ, $u_occ, (g=0.5,), 0.0
    )
end

# 2. Real phi^4 & O(N) scaling + 2PI + order-3 expand_skeleton
let
    @qfields ϕ::RealBoson
    @params λ::Real
    S_phi4 = keldysh_action(-(λ / 24) * ϕ^4)
    Σ_skel_13 = self_energy(S_phi4, 1:3; skeleton=true)
    SUITE["phi4"]["self_energy_O3"] = @benchmarkable self_energy($S_phi4, 3)
    SUITE["phi4"]["twopi_action_O3"] = @benchmarkable twopi_action($S_phi4, 3)
    SUITE["phi4"]["expand_skeleton_O3"] = @benchmarkable expand_skeleton(
        $Σ_skel_13; max_order=3
    )

    @dims N
    @indices a b::Orthogonal(N)
    S_ON = keldysh_action(-(λ / 24) * ϕ[a] * ϕ[a] * ϕ[b] * ϕ[b])
    Σ2_ON = self_energy(S_ON, 2; skeleton=true)
    SUITE["phi4"]["ON_contract_tensors_O2"] = @benchmarkable contract_tensors($Σ2_ON)
end

# 3. Fermionic Hubbard: 2-loop sunset, 2PI, and single-sector Pauli-blocked collision kernel
let
    @qfields cu::Fermion cd::Fermion
    @params U::Real
    S_hub = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd)
    Σ2_h = self_energy(S_hub, 2; target=cu)
    SUITE["hubbard"]["self_energy_O2"] = @benchmarkable self_energy($S_hub, 2; target=$cu)
    SUITE["hubbard"]["twopi_action_O2"] = @benchmarkable twopi_action($S_hub, 2)
    SUITE["hubbard"]["collision_kernel_O2"] = @benchmarkable KeldyshContraction.kinetic_kernel(
        $Σ2_h
    )
end

# 4. Two-time Konstantinov-Perel contour Langreth convolution & compiled second-Born self-energy
let
    @qfields ψ::Boson
    @params g::Real
    S_b = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    Σ_12 = self_energy(S_b, 1:2; skeleton=true)
    grid_kp = ContourGrid(KonstantinovPerelContour(1.5); nt=16, dt=0.1, nτ=17)
    G_b = thermal_propagator(grid_kp, Boson; energy=1.0)
    fn_kp = compile(Σ_12, grid_kp; params=(g=0.5,))
    out0 = fn_kp(G_b)
    hf_buf = similar(out0.hf)
    corr_buf = deepcopy(out0.corr)

    SUITE["contour"]["langreth_slice_KP16"] = @benchmarkable langreth_convolution(
        $G_b, $G_b, $grid_kp; slice=16
    )
    SUITE["contour"]["compile_second_born_KP16_inplace"] = @benchmarkable $fn_kp(
        $hf_buf, $corr_buf, $G_b
    )
end

# 5. WignerJet order-2 Moyal star product
let
    j1 = WignerJet(
        1.2 + 0.3im,
        (0.4, -0.2),
        (0.1, 0.5),
        [0.2 0.1; 0.1 -0.3],
        [0.05 0.0; 0.0 0.05],
        [0.1 0.0; 0.0 0.2],
    )
    j2 = WignerJet(
        0.8 - 0.1im,
        (-0.3, 0.2),
        (0.2, -0.4),
        [0.1 0.0; 0.0 0.1],
        [0.0 0.02; 0.02 0.0],
        [0.3 0.1; 0.1 0.2],
    )
    SUITE["wigner"]["moyal_star_O2_2D"] = @benchmarkable moyal_star($j1, $j2; order=Val(2))
end

BenchmarkTools.tune!(SUITE)
results = BenchmarkTools.run(SUITE; verbose=true)
display(median(results))

BenchmarkTools.save("benchmarks_output.json", median(results))
