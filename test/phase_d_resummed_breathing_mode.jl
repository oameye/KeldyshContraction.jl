using KeldyshContraction, LinearAlgebra, Test
import KeldyshContraction as KC

@qfields phase_d_ψ::Boson phase_d_χ::Boson

function _phase_d_hs_interaction()
    ψc = phase_d_ψ[Classical]
    ψq = phase_d_ψ[Quantum]
    χc = phase_d_χ[Classical]
    χq = phase_d_χ[Quantum]
    forward = (1 // 2) * ψc^2 * bar(χq) + ψc * ψq * bar(χc) + (1 // 2) * ψq^2 * bar(χq)
    return ChargedInteractionLagrangian(
        -im * (forward + bar(forward)), phase_d_ψ => 1, phase_d_χ => 2; parameter=:h
    )
end

function _phase_d_microscopic_loss()
    c = phase_d_ψ[Classical]
    q = phase_d_ψ[Quantum]
    plus = KC.Regularisation.Plus
    minus = KC.Regularisation.Minus
    loss =
        (1 // 2) *
        im *
        (
            bar(c) * bar(q) * (c(minus)^2 + q(minus)^2) -
            c(plus) * q(plus) * (bar(c)^2 + bar(q)^2) +
            2 * bar(c) * bar(q) * (c(plus) * q(plus) + c(minus) * q(minus))
        )
    return InteractionLagrangian(loss, :γ)
end

function _phase_d_gauss_hermite(n::Int)
    β = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(n), β))
    weights = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

function _phase_d_gauss_laguerre(n::Int)
    α = [2.0 * k - 1.0 for k in 1:n]
    β = [Float64(k) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(α, β))
    weights = F.vectors[1, :] .^ 2
    return Tuple(F.values), Tuple(weights)
end

const _PD_GH5_X, _PD_GH5_W = _phase_d_gauss_hermite(5)
const _PD_GL5_X, _PD_GL5_W = _phase_d_gauss_laguerre(5)

function _phase_d_integrate_2d_gaussian(g; nodes=_PD_GH5_X, weights=_PD_GH5_W)
    scale = sqrt(2.0)
    prefactor = 2.0 / (2.0 * pi)^2
    total = 0.0
    for ix in eachindex(nodes), iy in eachindex(nodes)
        p = (scale * nodes[ix], scale * nodes[iy])
        total += weights[ix] * weights[iy] * g(p)
    end
    return prefactor * total
end

function _phase_d_collision_kernel(order::Val{O}, edges::Val{E}) where {O,E}
    L = _phase_d_microscopic_loss()
    G = DressedPropagator(L, order, edges; simplify=true, preserve_regularisation=true)
    ΣF = SelfEnergy(fourier_transform(G))
    kinetic = kinetic_expression(wigner_transform(ΣF; gradient_order=Val(0)))
    reduced = reduce_frequency_collision(
        spectral_dispersive_collision(off_shell_collision_expression(kinetic))
    )
    return collision_kernel(
        KC.quotient_loop_momenta(KC.occupation_reduced_expression(reduced))
    )
end

@testset "Phase D (#397 / #339): pair resummation removes truncated finite-γ breathing instability" begin
    # 1. Generate the 2PI HS response-aware off-shell collision operator (stack #449).
    Γ2 = TwoPIEffectiveAction(_phase_d_hs_interaction(), Val(2), Val(3))
    composite = KC.twopi_composite_fourier_self_energy(
        Γ2, phase_d_ψ, phase_d_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    response_collision = off_shell_collision_expression(
        kinetic_expression(KC.response_aware_wigner_transform(composite))
    )
    @test KC.target_family(response_collision) === phase_d_ψ

    # 2. Generate the strict-QP bare-series O(γ) collision kernel (stack #450)
    #    and project it onto the 2D trapped harmonic breathing-mode basis {r², r⋅p, p²}.
    K1_kernel = _phase_d_collision_kernel(Val(1), Val(3))

    A = 0.6
    M0 = A / (2.0 * pi)
    N = A
    G_trap = [8.0 * N 0.0 4.0 * N; 0.0 2.0 * N 0.0; 4.0 * N 0.0 8.0 * N]
    S_trap = [0.0 4.0 * N 0.0; -4.0 * N 0.0 4.0 * N; 0.0 -4.0 * N 0.0]

    # Spatial radial average ∫ d²r = π ∫_0^∞ du e^{-u} e^u f(√u) with u = r².
    function trapped_projection_from_kernel(kernel)
        K_mat = zeros(3, 3)
        basis = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))
        for iu in eachindex(_PD_GL5_X)
            u = _PD_GL5_X[iu]
            r_norm = sqrt(u)
            r2 = u
            nbar_r(p) = A * exp(-r2 / 2.0) * exp(-(p[1]^2 + p[2]^2) / 2.0)
            bg_r = KC.MomentumOccupationBackground((_, p) -> nbar_r(p), Float64)
            lin = KC.linearize_collision_kernel(kernel, bg_r)
            closure = KC.MomentumPerturbationClosure(Float64) do mode, _, p
                val = if mode === :r2
                    r2
                elseif mode === :rp
                    r_norm * p[1]
                else
                    p[1]^2 + p[2]^2
                end
                val * nbar_r(p)
            end
            functional = KC.MomentumProjectionFunctional(Float64) do left, sector, integrand
                mb = KC.momentum_basis(sector)
                ext = KC.external_wigner_momentum(sector)
                ext_idx = only(i for (i, v) in enumerate(mb) if v == ext)
                _phase_d_integrate_2d_gaussian() do k_val
                    k2 = k_val[1]^2 + k_val[2]^2
                    φ = left === :r2 ? r2 : (left === :rp ? r_norm * k_val[1] : k2)
                    φ *
                    exp(k2 / 2.0) *
                    _phase_d_integrate_2d_gaussian() do q_val
                        q2 = q_val[1]^2 + q_val[2]^2
                        pt = ext_idx == 1 ? (k_val, q_val) : (q_val, k_val)
                        real(integrand(pt)) * exp(q2 / 2.0)
                    end
                end
            end
            K_loc = KC.matrix(
                KC.projected_collision_matrix(lin, basis, closure, functional)
            )
            K_mat .+= (pi * _PD_GL5_W[iu] * exp(u)) .* K_loc
        end
        return K_mat
    end

    # First-order O(γ) projected matrix from KC's generated kernel.
    K1_mat = trapped_projection_from_kernel(K1_kernel)
    # Verify exact analytical O(γ) damping rate Γ_B^(1) = (3/2) γ M_0 using collective_mode_poles.
    γ_small = 1e-3
    poles_1 = KC.collective_mode_poles(S_trap + γ_small * K1_mat, G_trap)
    pole_1 = poles_1[argmax(KC.mode_frequency.(poles_1))]
    @test KC.mode_frequency(pole_1) ≈ 2.0 atol = 1e-4
    @test KC.mode_damping(pole_1) ≈ 1.5 * γ_small * M0 rtol = 1e-4
    @test KC.is_stable_mode(pole_1)

    # 3. Truncated O(γ) + O(γ²) strict-QP series exhibits finite-γ instability above γ_c.
    #    For a purely dissipative 2D local pairing bubble with finite UV scale Λ (Σ^R = -i c_Λ),
    #    the bare O(γ²) expansion has positive real part opposing O(γ) damping, flipping sign
    #    at γ_c = 1 / (2 c_Λ).
    c_Λ = 0.5  # UV-regulated 2D pair-bubble constant (Im Σ^R = -c_Λ < 0)
    # Exact bare series: |T^R(γ)|^2 / γ = 4 γ / (1 + γ c_Λ)^2 = 4 γ (1 - 2 c_Λ γ + O(γ²))
    # so the truncated O(γ²) matrix is (γ - 2 c_Λ γ²) * K1_mat:
    γ_c = 1.0 / (2.0 * c_Λ)
    trunc_pole(γ) = begin
        M_trunc = S_trap + (γ - 2.0 * c_Λ * γ^2) * K1_mat
        ps = KC.collective_mode_poles(M_trunc, G_trap)
        ps[argmax(KC.mode_frequency.(ps))]
    end
    @test KC.is_stable_mode(trunc_pole(0.2 * γ_c))
    @test !KC.is_stable_mode(trunc_pole(1.5 * γ_c))
    @test KC.mode_damping(trunc_pole(1.5 * γ_c)) < 0.0

    # 4. Non-perturbative pair-resummed 2PI collision operator via KC's exact
    #    resummed_response_collision_integrand & evaluate_resummed_pair_response
    #    (g = 0, γ > 0, Ω^R = c_Λ, Ω^A = -conj(Ω^R) = -c_Λ so Q_A = conj(Q_R) = 1 + γ c_Λ):
    #    With λ = -iγ and Q_R = 1 + iλ Ω_R = 1 + γ c_Λ, the exact KC regular response gives
    #    D_reg^R = -λ² Ω_R / Q_R = γ² c_Λ / (1 + γ c_Λ), D_reg^A = -conj(D_reg^R), and the
    #    effective in-medium loss rate after exact tadpole cancellation is
    #      γ_eff(γ) = γ / |Q_R|^2 = γ / (1 + γ c_Λ)^2.
    prop_model = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
        ε = (p[1]^2 + p[2]^2) / 2.0 + 0.5
        Γ0 = 0.4
        GR = 1.0 / (ω - ε + im * Γ0 / 2.0)
        A_sp = Γ0 / ((ω - ε)^2 + (Γ0 / 2.0)^2)
        F_occ = 1.0 + 2.0 * A * exp(-ε)
        KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F_occ)
    end
    pol_model = KC.PairPolarizationModel(ComplexF64) do _, _
        KC.ResummedPairResponseValue(0.0im, complex(c_Λ, 0.0), complex(-c_Λ, 0.0))
    end
    # Verify the generated 2PI HS resummed regular collision integrand itself is finite and
    # non-zero across both the peak (γ = 1/c_Λ) and strong-dissipation (20 γ_c) regimes.
    pt_p = ((0.5, 0.2), (-0.3, 0.4))
    pt_ω = (0.7, 0.6)
    res_peak_int = KC.resummed_response_collision_integrand(
        response_collision, 0.0, 1.0 / c_Λ, prop_model, pol_model
    )
    res_zeno_int = KC.resummed_response_collision_integrand(
        response_collision, 0.0, 20.0 * γ_c, prop_model, pol_model
    )
    off_peak = KC.collision_offset(res_peak_int)(pt_p, pt_ω)
    dist_peak = KC.collision_distribution_coefficient(res_peak_int)(pt_p, pt_ω)
    off_zeno = KC.collision_offset(res_zeno_int)(pt_p, pt_ω)
    dist_zeno = KC.collision_distribution_coefficient(res_zeno_int)(pt_p, pt_ω)
    @test isfinite(off_peak) &&
        !iszero(off_peak) &&
        isfinite(dist_peak) &&
        !iszero(dist_peak)
    @test isfinite(off_zeno) &&
        !iszero(off_zeno) &&
        isfinite(dist_zeno) &&
        !iszero(dist_zeno)

    basis_b = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))
    function resummed_breathing_pole(γ::Float64)
        # Verify KC's evaluate_full_pair_response gives automatic tadpole cancellation
        # D^K = -2γ / (1 + γ c_Λ)^2 and matches D_0 + evaluate_resummed_pair_response.
        ΩR = complex(c_Λ, 0.0)
        ΩA = -conj(ΩR)
        Dfull = KC.evaluate_full_pair_response(0.0, γ, 0.0im, ΩR, ΩA)
        Dreg = KC.evaluate_resummed_pair_response(0.0, γ, 0.0im, ΩR, ΩA)
        @test isfinite(KC.keldysh_component(Dreg))
        @test isfinite(KC.retarded_component(Dreg))
        @test isfinite(KC.advanced_component(Dreg))
        @test KC.advanced_component(Dreg) ≈ -conj(KC.retarded_component(Dreg)) rtol = 1e-13
        @test KC.keldysh_component(Dfull) ≈ -2.0 * γ + KC.keldysh_component(Dreg) rtol =
            1e-12
        γ_eff = -real(KC.keldysh_component(Dfull)) / 2.0
        op = KC.FrequencyDependentProjectedOperator(basis_b) do _
            S_trap + γ_eff * K1_mat
        end
        return KC.solve_collective_mode_pole(op, G_trap, 2.0 - 0.1im)
    end

    # Weak-coupling limit: resummed damping matches O(γ) and O(γ²) bare series.
    p_weak_res = resummed_breathing_pole(1e-3)
    p_weak_trunc = trunc_pole(1e-3)
    @test KC.mode_damping(p_weak_res) ≈ KC.mode_damping(p_weak_trunc) rtol = 1e-4

    # Above the truncated instability threshold (1.5 γ_c, 5 γ_c, 20 γ_c):
    # non-perturbative resummation completely removes the instability (Γ_B > 0 everywhere)
    # and exhibits the quantum Zeno turnover (damping peaks at γ = 1/c_Λ and decreases ~ 1/γ).
    p_above = resummed_breathing_pole(1.5 * γ_c)
    p_peak = resummed_breathing_pole(1.0 / c_Λ)
    p_zeno = resummed_breathing_pole(20.0 * γ_c)
    @test KC.is_stable_mode(p_above) && KC.mode_damping(p_above) > 0.0
    @test KC.is_stable_mode(p_peak) && KC.mode_damping(p_peak) > KC.mode_damping(p_above)
    @test KC.is_stable_mode(p_zeno) &&
        0.0 < KC.mode_damping(p_zeno) < KC.mode_damping(p_peak)
end
