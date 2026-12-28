using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    @qfields _pc_ϕ::RealBoson _pc_ψ::Boson _pc_cu::Fermion _pc_cd::Fermion
    @params _pc_λ::Real _pc_g::Real _pc_γ::Real _pc_U::Real
    @compile_workload begin
        # 1. Core action construction, RAK rotation, self-energy, 2PI, and BS (O=1, 2)
        S_phi4 = keldysh_action(-(_pc_λ / 24) * _pc_ϕ^4)
        Σ1 = self_energy(S_phi4, 1)
        _ = self_energy(S_phi4, 2; skeleton=true)
        Γ2 = twopi_action(S_phi4, 1)
        _ = physical_project(δ(Γ2, G(_pc_ϕ)))
        _ = bethe_salpeter(Γ2, _pc_ϕ)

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
        _ = render(Σ1, :typst)
        _ = render(Σ1, :svg)

        # 5. Closure-independent compiler IR builders and shared evaluation kernels
        plan_ir = _build_plan_ir(Σ1, Val(0), :R, :plan, 1)
        t1 = plan_ir[1][1]
        _ = _eval_coeff_terms(t1.coeff_terms, (1.0,), ComplexF64)
        _ = _eval_term_kinematic(t1, (0.2,), [0.1], 1, ComplexF64)
        _ = _eval_linear_combo_split(t1.edges[1].mom_coeffs, (0.2,), [0.1], 1, Float64)

        kgrid = MomentumGrid(collect(range(-1.0, 1.0; length=5)))
        c_terms, _, _, _, c_bounds, c_lookup = _build_collision_ir(C_b, kgrid)
        u_pc = fill(0.5, length(kgrid))
        _ = _all_compiled_momenta_in_grid(c_bounds, c_terms[1], (0.0, 0.0, 0.0))
        _ = _eval_occ_monomials(
            kgrid, c_lookup, c_terms[1].monomials, (u_pc,), (0.0, 0.0, 0.0), Float64
        )
        _ = _eval_collision_kinematic(c_terms[1].kinematic, (0.0, 0.0, 0.0), Float64)
        if !isempty(c_terms[1].support.shells)
            _ = evaluate_linear_momentum(
                c_terms[1].support.shells[1][1].momentum, (0.0, 0.0, 0.0)
            )
        end

        # 6. Shared concrete numerical workloads (WignerJet, KP Langreth, ContourSelfEnergy)
        wj = WignerJet(1.0 + 0.1im, (0.2,), (-0.1,))
        _ = moyal_star(wj, wj; order=Val(1))
        wj2 = WignerJet(1.0 + 0.1im, 0.2, 0.3, 0.1, 0.2, 0.3)
        _ = moyal_star(wj2, wj2; order=Val(2))

        cgrid = ContourGrid(KonstantinovPerelContour(1.0); nt=4, dt=0.1, nτ=5)
        G_pc = thermal_propagator(cgrid, Fermion; energy=0.5)
        _ = langreth_convolution_slice(G_pc, G_pc, cgrid, 4; order=4)
        fn_hub = compile(Σ_hub, cgrid)
        hf_pc = Vector{ComplexF64}(undef, length(cgrid.times))
        out_pc = _alloc_out_corr(
            cgrid.contour, Fermion, ComplexF64, length(cgrid.times), length(cgrid.taus)
        )
        _ = _eval_contour_self_energy_kernel!(
            hf_pc,
            out_pc,
            length(cgrid.times),
            length(cgrid.taus),
            fn_hub.hf_diagrams,
            fn_hub.corr_diagrams,
            (G_pc.storage, G_pc.storage),
            (true, true),
            (1, 2, 1, 1, 1, 1, 1, 1),
            (ComplexF64(0.5), ntuple(_ -> zero(ComplexF64), Val(7))...),
        )
        _ = _eval_contour_self_energy_kernel!(
            hf_pc,
            out_pc,
            length(cgrid.times),
            length(cgrid.taus),
            fn_hub.hf_diagrams,
            fn_hub.corr_diagrams,
            (G_pc.storage,),
            (true,),
            nothing,
            (ComplexF64(0.5), ntuple(_ -> zero(ComplexF64), Val(7))...),
        )
    end
end
