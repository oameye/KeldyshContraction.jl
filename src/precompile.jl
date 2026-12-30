using PrecompileTools: @compile_workload

@compile_workload begin
    let
        phi4_and_2pi_route =
            () -> begin
                @qfields ϕ::RealBoson
                @params λ::Real
                S = keldysh_action(-(λ / 24) * ϕ^4)
                Σ1 = self_energy(S, 1)
                self_energy(S, 1:2; skeleton=true)
                Γ = twopi_action(S, 1)
                physical_project(δ(Γ, G(ϕ)))
                bethe_salpeter(Γ, ϕ)
                render(Σ1, LaTeX)
                render(Σ1, Typst)
                render(Σ1, SVG)
                plan_ir = _build_plan_ir(Σ1, Val(0), Retarded(), PlanBackend(), 1)
                t1 = plan_ir[1][1]
                _eval_coeff_terms(t1.coeff_terms, (1.0,), ComplexF64)
                _eval_term_kinematic(t1, (0.2,), [0.1], 1, ComplexF64)
                _eval_linear_combo_split(
                    t1.edges[1].mom_coeffs_f64, (0.2,), [0.1], 1, Float64
                )
                return nothing
            end

        boson_and_kinetics_route =
            () -> begin
                @qfields ψ::Boson
                @params g::Real γ::Real
                S_b = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
                change_basis(S_b, AsymmetricRAK())
                C_b = collision_kernel(S_b, 2)
                S_loss = lindblad_action(ψ^2 => γ)
                lindblad_action(ψ^2, γ)
                C_loss = collision_kernel(S_loss, 1)
                linearize(C_loss, 0.5)
                kgrid = MomentumGrid(collect(range(-1.0, 1.0; length=5)))
                c_terms, _, _, _, c_bounds, c_lookup = _build_collision_ir(C_b, kgrid)
                u_pc = fill(0.5, length(kgrid))
                _all_compiled_momenta_in_grid(c_bounds, c_terms[1], (0.0, 0.0, 0.0))
                _eval_occ_monomials(
                    kgrid,
                    c_lookup,
                    c_terms[1].monomials,
                    (u_pc,),
                    (0.0, 0.0, 0.0),
                    Float64,
                )
                eval_occ_monomials_extra1(
                    kgrid,
                    c_lookup,
                    c_terms[1].monomials,
                    c_terms[1].extra1_only_fam,
                    (u_pc,),
                    (1, 1, 1),
                    0.0,
                    Float64,
                )
                eval_occ_monomials_general(
                    kgrid,
                    c_lookup,
                    c_terms[1].monomials,
                    c_terms[1].extra_momenta,
                    c_terms[1].extra_coeffs_f64,
                    (u_pc,),
                    (0.0, 0.0, 0.0),
                    (1, 1, 1),
                    Float64,
                )
                _eval_collision_kinematic(c_terms[1].kinematic, (0.0, 0.0, 0.0), Float64)
                if !isempty(c_terms[1].support.shells)
                    evaluate_linear_momentum(
                        c_terms[1].support.shells[1][1].momentum, (0.0, 0.0, 0.0)
                    )
                end
                return nothing
            end

        hubbard_and_contour_route =
            () -> begin
                @qfields cu::Fermion cd::Fermion
                @params U::Real
                S_hub = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd)
                Σ_hub = self_energy(S_hub, 1:2; target=cu, skeleton=true)
                cgrid = ContourGrid(KonstantinovPerelContour(1.0); nt=4, dt=0.1, nτ=5)
                G_pc = thermal_propagator(cgrid, Fermion; energy=0.5)
                langreth_convolution_slice(G_pc, G_pc, cgrid, 4; order=4)
                fn_hub = compile(Σ_hub, cgrid)
                hf_pc = Vector{ComplexF64}(undef, length(cgrid.times))
                out_kp = alloc_kp_storage(
                    ComplexF64, length(cgrid.times), length(cgrid.taus)
                )
                out_kel = alloc_keldysh_storage(ComplexF64, length(cgrid.times))
                pvals = (ComplexF64(0.5), ntuple(_ -> zero(ComplexF64), Val(7))...)
                _eval_contour_self_energy_kernel!(
                    hf_pc,
                    out_kp,
                    length(cgrid.times),
                    length(cgrid.taus),
                    fn_hub.hf_diagrams,
                    fn_hub.corr_diagrams,
                    (G_pc.storage, G_pc.storage),
                    (true, true),
                    (1, 2, 1, 1, 1, 1, 1, 1),
                    pvals,
                )
                _eval_contour_self_energy_kernel!(
                    hf_pc,
                    out_kp,
                    length(cgrid.times),
                    length(cgrid.taus),
                    fn_hub.hf_diagrams,
                    fn_hub.corr_diagrams,
                    (G_pc.storage,),
                    (true,),
                    nothing,
                    pvals,
                )
                _eval_contour_self_energy_kernel!(
                    hf_pc,
                    out_kel,
                    length(cgrid.times),
                    0,
                    fn_hub.hf_diagrams,
                    fn_hub.corr_diagrams,
                    (out_kel,),
                    (false,),
                    nothing,
                    pvals,
                )
                return nothing
            end

        wigner_route = () -> begin
            wj = WignerJet(1.0 + 0.1im, (0.2,), (-0.1,))
            moyal_star(wj, wj; order=Val(1))
            wj_2d = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1))
            moyal_star(wj_2d, wj_2d; order=Val(1))
            wj2 = WignerJet(1.0 + 0.1im, 0.2, 0.3, 0.1, 0.2, 0.3)
            moyal_star(wj2, wj2; order=Val(2))
            return nothing
        end

        for route in (
            phi4_and_2pi_route,
            boson_and_kinetics_route,
            hubbard_and_contour_route,
            wigner_route,
        )
            precompile(route, ()) || @warn "cannot precompile $route"
        end

        # Thin public entry-point wrappers that inline into the routes above
        precompile(keldysh_action, (QExpr,))
        precompile(lindblad_action, (QExpr, Coeff))
        precompile(twopi_action, (QExpr, Int))
        precompile(
            differentiate, (DiagramExpr{MomentumRep,EffectiveActionRole}, PropagatorHandle)
        )
        precompile(render, (DiagramExpr{MomentumRep,SelfEnergyRole}, Symbol))
        precompile(Base.:(*), (Coeff, QExpr))
        precompile(Base.literal_pow, (typeof(^), FieldFamily{Boson}, Val{2}))
        precompile(Base.literal_pow, (typeof(^), FieldFamily{Boson}, Val{4}))
        precompile(bar, (FieldFamily{Boson},))
        precompile(bar, (FieldFamily{Fermion},))
        precompile(
            Core.kwcall,
            (
                NamedTuple{(:skeleton,),Tuple{Bool}},
                typeof(self_energy),
                QExpr,
                UnitRange{Int},
            ),
        )
        precompile(
            Core.kwcall,
            (
                NamedTuple{(:target, :skeleton),Tuple{FieldFamily{Fermion},Bool}},
                typeof(self_energy),
                QExpr,
                UnitRange{Int},
            ),
        )
    end
end
