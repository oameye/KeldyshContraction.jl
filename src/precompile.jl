using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    @qfields _pc_ϕ::RealBoson _pc_ψ::Boson _pc_cu::Fermion _pc_cd::Fermion
    @params _pc_λ::Real _pc_g::Real _pc_γ::Real _pc_U::Real
    @compile_workload begin
        # 1. Core action construction, RAK rotation, and self-energy (O=1, 2)
        S_phi4 = keldysh_action(-(_pc_λ / 24) * _pc_ϕ^4)
        Σ1 = self_energy(S_phi4, 1)
        Σ2 = self_energy(S_phi4, 2; skeleton=true)
        Γ2 = twopi_action(S_phi4, 1)
        _ = physical_project(δ(Γ2, G(_pc_ϕ)))

        # 2. Complex boson action, Lindblad loss, and collision kernels
        S_b = keldysh_action(-(_pc_g / 2) * bar(_pc_ψ)^2 * _pc_ψ^2)
        _ = change_basis(S_b, AsymmetricRAK())
        C_b = collision_kernel(S_b, 2)
        S_loss = lindblad_action(_pc_ψ^2 => _pc_γ)
        C_loss = collision_kernel(S_loss, 1)
        _ = linearize(C_loss, 0.5)

        # 3. Multi-species Hubbard self-energy (O=1:2)
        S_hub = keldysh_action(-_pc_U * bar(_pc_cu) * _pc_cu * bar(_pc_cd) * _pc_cd)
        Σ_hub = self_energy(S_hub, 1:2; target=_pc_cu, skeleton=true)

        # 4. Display emitters
        _ = render(Σ1, :latex)
        _ = render(Σ1, :svg)

        # 5. Shared concrete numerical workloads (no private closures!)
        _ = MomentumGrid(collect(range(-1.0, 1.0; length=5)))

        wj = WignerJet(1.0 + 0.1im, (0.2,), (-0.1,))
        _ = moyal_star(wj, wj; order=Val(1))

        cgrid = ContourGrid(KonstantinovPerelContour(1.0); nt=4, dt=0.1, nτ=5)
        G_pc = thermal_propagator(cgrid, Fermion; energy=0.5)
        _ = langreth_convolution_slice(G_pc, G_pc, cgrid, 4; order=4)
        fn_hub = compile(Σ_hub, cgrid; params=(_pc_U=0.5,))
        _ = fn_hub((_pc_cu=G_pc, _pc_cd=G_pc))
    end
end
