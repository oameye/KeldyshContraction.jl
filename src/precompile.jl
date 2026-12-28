using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    @qfields _pc_ϕ::RealBoson _pc_ψ::Boson
    @params _pc_λ::Real _pc_g::Real _pc_γ::Real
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

        # 3. Display emitters
        _ = render(Σ1, :latex)
        _ = render(Σ1, :svg)

        # 4. Compiled numerical kernels, WignerJet, and ContourGrid
        grid1d = MomentumGrid(collect(range(-1.0, 1.0; length=5)))
        cc = compile(
            C_loss; grid=grid1d, dispersion=k -> k^2, params=(_pc_γ=0.1,), width=0.1
        )
        cc(fill(0.5, 5), (_pc_γ=0.1,))

        gf_pc = (comp, fam, p) -> ComplexF64(1.0 / (p[1]^2 + 1.0))
        cp = compile(Σ1; G=gf_pc, component=:R)
        cp([0.1], [0.2, 1.0])

        wj = WignerJet(1.0 + 0.1im, (0.2,), (-0.1,))
        _ = moyal_star(wj, wj; order=Val(1))

        cgrid = ContourGrid(KonstantinovPerelContour(1.0); nt=4, dt=0.1, nτ=5)
        G_pc = thermal_propagator(cgrid, Fermion; energy=0.5)
        _ = langreth_convolution_slice(G_pc, G_pc, cgrid, 4; order=4)
    end
end
