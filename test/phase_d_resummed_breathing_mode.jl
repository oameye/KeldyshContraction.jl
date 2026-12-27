using KeldyshContraction, LinearAlgebra, Test
using KeldyshContraction: InteractionLagrangian, ChargedInteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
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

const _PD_GH4_X, _PD_GH4_W = _phase_d_gauss_hermite(4)
const _PD_GH5_X, _PD_GH5_W = _phase_d_gauss_hermite(5)
const _PD_GH7_X, _PD_GH7_W = _phase_d_gauss_hermite(7)
const _PD_GL3_X, _PD_GL3_W = _phase_d_gauss_laguerre(3)
const _PD_GL5_X, _PD_GL5_W = _phase_d_gauss_laguerre(5)

function _phase_d_integrate_2d_gaussian(
    g, σ::Float64=1.0; nodes=_PD_GH5_X, weights=_PD_GH5_W
)
    scale = sqrt(2.0) * σ
    prefactor = (2.0 * σ^2) / (2.0 * pi)^2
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
    reduced = reduce_frequencies(spectral_dispersive(off_shell_collision(kinetic)))
    return collision_kernel(KC.quotient_momenta(KC.reduce_occupations(reduced)))
end

# Smooth positive-energy Boltzmann factor equal to exp(-E) for E >= 1 (accurate to < 7e-5
# at the smallest GH4 pair energy E >= 1.1) and decaying exponentially as E -> -Inf so the
# off-shell frequency integral stays bounded everywhere without overflow.
function _phase_d_smooth_boltz(E::Float64)::Float64
    if E >= 0.0
        return exp(-E) / (1.0 + exp(-6.0 * (E + 0.5)))
    end
    z = 6.0 * (E + 0.5)
    return exp(5.0 * E + 3.0) / (exp(z) + 1.0)
end

# Group response-aware off-shell collision terms by the routed momentum of their single
# physical ψ line so each group can be evaluated at the same physical (q, ω_q) during
# frequency quadrature regardless of canonical loop-variable choice.
function _phase_d_group_by_physical_momentum(
    collision::KC.ResponseAwareOffShellCollisionExpression
)
    E_off = typeof(KC.collision_offset(collision))
    E_dist = typeof(KC.collision_distribution_coefficient(collision))
    ctx = KC.wigner_context(collision)
    groups = Dict{KC.LinearMomentum,Tuple{E_off,E_dist}}()
    for (term, coeff) in KC.collision_offset(collision)
        m_ψ = KC.momentum(only(KC.kinetic_lines(term)))
        off_g, _ = get!(groups, m_ψ) do
            return (E_off(ctx), E_dist(ctx))
        end
        push!(off_g, term, coeff)
    end
    for (term, coeff) in KC.collision_distribution_coefficient(collision)
        m_ψ = KC.momentum(only(KC.kinetic_lines(term)))
        _, dist_g = get!(groups, m_ψ) do
            return (E_off(ctx), E_dist(ctx))
        end
        push!(dist_g, term, coeff)
    end
    return [
        (
            m_ψ,
            typeof(collision)(
                off_g,
                dist_g,
                KC.order(collision),
                collision.response,
                collision.polarization,
                KC.target_family(collision),
                ctx,
            ),
        ) for (m_ψ, (off_g, dist_g)) in groups
    ]
end

# Integrate KC's resummed_response_collision_integrand over (r, k, q, ω_q) in the 2D
# harmonic trap to obtain both the regular resummed collision contribution to
# (d⟨N⟩/dt, d⟨r²⟩/dt, d⟨p²⟩/dt) and the linearized 3x3 breathing-mode matrix.
#
# Physical closure and quadrature approximations (distinct from KC's exact symbolic IR):
# - Lorentzian single-particle propagator with narrow width Γ0 = 1e-3 and ε_p = p²/2.
# - Causal UV-regulated 2D on-shell contact pair-bubble model
#   Ω_R(Ω_pair) = c_Λ / (1 - i Ω_pair / Λ) with exact 2D constant c_Λ = 1/4, Λ = 500,
#   Ω_A = -conj(Ω_R), and dilute Maxwell-Boltzmann pair occupation
#   Ω_K = (Ω_R - Ω_A) + 4 c_Λ n1n2 / (1 + (Ω_pair / Λ)²).
# - Radial GL3, momentum GH4xGH4, and sinh-trapezoidal frequency quadrature.
function _phase_d_integrate_kc_resummed_moments(
    grouped_collision,
    γ::Float64,
    A_bg::Float64,
    c_Λ::Float64,
    mode::Symbol,
    η::Float64;
    Γ0::Float64=1e-3,
    Λ::Float64=500.0,
)
    half_Γ = 0.5 * Γ0
    h_u = 0.25
    u_grid = -50.0:h_u:50.0
    t_nodes = Float64[half_Γ * sinh(u) for u in u_grid]
    w_nodes = Float64[(h_u / (2.0 * pi)) * half_Γ * cosh(u) for u in u_grid]

    # Accumulate (d⟨N⟩/dt, d⟨r²⟩/dt, d⟨r⋅p⟩/dt, d⟨p²⟩/dt) and verify real part vanishes.
    rate_N = 0.0
    rate_r2 = 0.0
    rate_rp = 0.0
    rate_p2 = 0.0
    max_real_leak = 0.0
    max_imag_mag = 0.0

    for iu in eachindex(_PD_GL3_X)
        u_r = _PD_GL3_X[iu]
        r_norm = sqrt(u_r)
        r2 = u_r
        w_r = pi * _PD_GL3_W[iu] * exp(u_r)
        exp_neg_r2_half = exp(-0.5 * r2)
        exp_neg_r2 = exp(-r2)

        n_of_p(p) = begin
            p2 = p[1]^2 + p[2]^2
            n0 = A_bg * exp_neg_r2_half * exp(-0.5 * p2)
            if mode === :bg
                return n0
            elseif mode === :r2
                return n0 * (1.0 + η * r2)
            elseif mode === :rp
                return n0 * (1.0 + η * r_norm * p[1])
            else
                return n0 * (1.0 + η * p2)
            end
        end

        prop_model = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
            ε = 0.5 * (p[1]^2 + p[2]^2)
            GR = 1.0 / (ω - ε + im * half_Γ)
            A_sp = Γ0 / ((ω - ε)^2 + half_Γ^2)
            F_occ = 1.0 + 2.0 * n_of_p(p)
            return KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F_occ)
        end

        pol_model = KC.PairPolarizationModel(ComplexF64) do P, Ω_pair
            w_uv = Ω_pair / Λ
            ΩR = c_Λ / (1.0 - im * w_uv)
            ΩA = -conj(ΩR)
            base_pair = A_bg^2 * exp_neg_r2 * _phase_d_smooth_boltz(Ω_pair)
            n1n2 = if mode === :bg
                base_pair
            elseif mode === :r2
                base_pair * (1.0 + η * 2.0 * r2)
            elseif mode === :rp
                base_pair * (1.0 + η * r_norm * P[1])
            else
                base_pair * (1.0 + η * 2.0 * Ω_pair)
            end
            ΩK = (ΩR - ΩA) + (4.0 * c_Λ * n1n2) / (1.0 + w_uv^2)
            return KC.ResummedPairResponseValue(ΩK, ΩR, ΩA)
        end

        resummed_groups = [
            (
                Float64(m_ψ[1]),
                Float64(m_ψ[2]),
                KC.resummed_response_collision_integrand(
                    sub_col, 0.0, γ, prop_model, pol_model
                ),
            ) for (m_ψ, sub_col) in grouped_collision
        ]

        loc_N = 0.0
        loc_r2 = 0.0
        loc_rp = 0.0
        loc_p2 = 0.0
        scale = sqrt(2.0)
        pref_2d = 2.0 / (2.0 * pi)^2

        for ikx in eachindex(_PD_GH4_X), iky in eachindex(_PD_GH4_X)
            k = (scale * _PD_GH4_X[ikx], scale * _PD_GH4_X[iky])
            k2 = k[1]^2 + k[2]^2
            ω_k = 0.5 * k2
            F_k = 1.0 + 2.0 * n_of_p(k)
            wk = pref_2d * _PD_GH4_W[ikx] * _PD_GH4_W[iky] * exp(0.5 * k2)

            k_acc = zero(ComplexF64)
            for iqx in eachindex(_PD_GH4_X), iqy in eachindex(_PD_GH4_X)
                q = (scale * _PD_GH4_X[iqx], scale * _PD_GH4_X[iqy])
                q2 = q[1]^2 + q[2]^2
                ε_q = 0.5 * q2
                wq = pref_2d * _PD_GH4_W[iqx] * _PD_GH4_W[iqy] * exp(0.5 * q2)

                ω_acc = zero(ComplexF64)
                for j in eachindex(t_nodes)
                    ω_q = ε_q + t_nodes[j]
                    val = zero(ComplexF64)
                    for (c1, c2, res) in resummed_groups
                        l = ((q[1] - c1 * k[1]) / c2, (q[2] - c1 * k[2]) / c2)
                        ω_l = (ω_q - c1 * ω_k) / c2
                        pt_p = (k, l)
                        pt_ω = (ω_k, ω_l)
                        val +=
                            KC.collision_offset(res)(pt_p, pt_ω) +
                            F_k * KC.collision_distribution_coefficient(res)(pt_p, pt_ω)
                    end
                    ω_acc += w_nodes[j] * val
                end
                k_acc += wq * ω_acc
            end

            max_real_leak = max(max_real_leak, abs(real(k_acc)))
            max_imag_mag = max(max_imag_mag, abs(imag(k_acc)))
            # Bosonic occupation rate:
            # ∂_t n_k^reg = -(1/2) Im ∫ (dω_q / 2π) (offset + F_k dist).
            dn_reg = -0.5 * imag(k_acc)
            loc_N += wk * dn_reg
            loc_r2 += wk * r2 * dn_reg
            loc_rp += wk * (r_norm * k[1]) * dn_reg
            loc_p2 += wk * k2 * dn_reg
        end

        rate_N += w_r * loc_N
        rate_r2 += w_r * loc_r2
        rate_rp += w_r * loc_rp
        rate_p2 += w_r * loc_p2
    end

    return (; rate_N, rate_r2, rate_rp, rate_p2, max_real_leak, max_imag_mag)
end

@testset "Phase D (#397/#339): KC strict-QP instability vs KC pair-resummed stability" begin
    # Step 1 (KC symbolic derivation): 2PI HS response-aware off-shell collision operator.
    Γ2 = TwoPIEffectiveAction(_phase_d_hs_interaction(), Val(2), Val(3))
    composite = KC.twopi_composite_fourier_self_energy(
        Γ2, phase_d_ψ, phase_d_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    response_collision = off_shell_collision(
        kinetic_expression(KC.response_aware_wigner_transform(composite))
    )
    @test KC.target_family(response_collision) === phase_d_ψ
    @test KC.response_family(response_collision) === phase_d_χ

    # Verify conservation m_χ == k + m_ψ on every generated response-aware collision term.
    for expr in (
        KC.collision_offset(response_collision),
        KC.collision_distribution_coefficient(response_collision),
    )
        for (term, _) in expr
            mb = KC.momentum_basis(term)
            k_basis = KC.basis_momentum(mb, 1)
            m_ψ = KC.momentum(only(KC.kinetic_lines(term)))
            m_χ = KC.response_momentum(term)
            @test m_χ == k_basis + m_ψ
            @test abs(m_ψ[2]) == 1 // 1
        end
    end

    # Step 2 (KC strict-QP O(γ) kernel + trapped 2D breathing-mode projection):
    # Exact 2D harmonic trap (m = ω_0 = T = 1) with Maxwell-Boltzmann background
    # n̄(r, p) = A exp(-(r² + p²)/2), M_0 = A / (2π), N = A.
    K1_kernel = _phase_d_collision_kernel(Val(1), Val(3))
    K2_kernel = _phase_d_collision_kernel(Val(2), Val(5))

    A = 0.6
    M0 = A / (2.0 * pi)
    N = A
    G_trap = [8.0 * N 0.0 4.0 * N; 0.0 2.0 * N 0.0; 4.0 * N 0.0 8.0 * N]
    S_trap = [0.0 4.0 * N 0.0; -4.0 * N 0.0 4.0 * N; 0.0 -4.0 * N 0.0]
    basis = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))

    function project_K1_trapped(A_amp::Float64)
        K_mat = zeros(3, 3)
        for iu in eachindex(_PD_GL5_X)
            u = _PD_GL5_X[iu]
            r_norm = sqrt(u)
            r2 = u
            nbar_r(p) = A_amp * exp(-r2 / 2.0) * exp(-(p[1]^2 + p[2]^2) / 2.0)
            bg_r = KC.MomentumOccupationBackground((_, p) -> nbar_r(p), Float64)
            lin = KC.linearize_collision_kernel(K1_kernel, bg_r)
            closure = KC.MomentumPerturbationClosure(Float64) do mode, _, p
                val = if mode === :r2
                    r2
                elseif mode === :rp
                    r_norm * p[1]
                else
                    p[1]^2 + p[2]^2
                end
                return val * nbar_r(p)
            end
            functional = KC.MomentumProjectionFunctional(Float64) do left, sector, integrand
                mb = KC.momentum_basis(sector)
                ext = KC.external_wigner_momentum(sector)
                ext_idx = only(i for (i, v) in enumerate(mb) if v == ext)
                return _phase_d_integrate_2d_gaussian() do k_val
                    k2 = k_val[1]^2 + k_val[2]^2
                    φ = left === :r2 ? r2 : (left === :rp ? r_norm * k_val[1] : k2)
                    return φ *
                           exp(k2 / 2.0) *
                           _phase_d_integrate_2d_gaussian() do q_val
                               q2 = q_val[1]^2 + q_val[2]^2
                               pt = ext_idx == 1 ? (k_val, q_val) : (q_val, k_val)
                               return real(integrand(pt)) * exp(q2 / 2.0)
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

    K1_mat = project_K1_trapped(A)
    K1_exact = pi * M0^2 .* [-16.0 0.0 -16.0; 0.0 -4.0 0.0; -16.0 0.0 -48.0]
    @test K1_mat ≈ K1_exact rtol = 1e-12

    γ_small = 1e-3
    poles_1 = KC.collective_mode_poles(S_trap + γ_small * K1_mat, G_trap)
    pole_1 = poles_1[argmax(KC.mode_frequency.(poles_1))]
    @test KC.mode_frequency(pole_1) ≈ 2.0 atol = 1e-4
    @test KC.mode_damping(pole_1) ≈ 1.5 * γ_small * M0 rtol = 1e-4
    @test KC.is_stable_mode(pole_1)

    # Step 3 (KC strict-QP O(γ²) kernel projected into {r², r⋅p, p²}):
    # Use KC's genuinely generated O(γ²) regular kernel rather than a hand-scaled K1 proxy.
    nθ = 8
    dθ = 2.0 * pi / nθ
    function project_K2_trapped(A_amp::Float64)
        K_mat = zeros(3, 3)
        for iu in eachindex(_PD_GL5_X)
            u = _PD_GL5_X[iu]
            r_norm = sqrt(u)
            r2 = u
            nbar_r(p) = A_amp * exp(-r2 / 2.0) * exp(-(p[1]^2 + p[2]^2) / 2.0)
            bg_r = KC.MomentumOccupationBackground((_, p) -> nbar_r(p), Float64)
            lin = KC.linearize_collision_kernel(K2_kernel, bg_r)
            closure = KC.MomentumPerturbationClosure(Float64) do mode, _, p
                val = if mode === :r2
                    r2
                elseif mode === :rp
                    r_norm * p[1]
                else
                    p[1]^2 + p[2]^2
                end
                return val * nbar_r(p)
            end
            functional = KC.MomentumProjectionFunctional(Float64) do left, sector, integrand
                mb = KC.momentum_basis(sector)
                ext = KC.external_wigner_momentum(sector)
                ext_idx = only(i for (i, v) in enumerate(mb) if v == ext)
                loop_idxs = [i for i in 1:length(mb) if i != ext_idx]
                shell = only(KC.frequency_support(sector).shells).energy
                k_unit = KC.basis_momentum(mb, ext_idx)
                s_k = only(c for (atom, c) in shell if KC.momentum(atom) == k_unit)

                roles = Dict{Int,Tuple{Symbol,Int}}()
                opp_count = 0
                for idx in loop_idxs
                    u_vec = KC.basis_momentum(mb, idx)
                    for (atom, c) in shell
                        m = KC.momentum(atom)
                        if m == u_vec || m == -u_vec
                            flip = m == u_vec ? 1 : -1
                            if c == s_k
                                roles[idx] = (:q, flip)
                            else
                                opp_count += 1
                                roles[idx] = (opp_count == 1 ? :q1 : :q2, flip)
                            end
                            break
                        end
                    end
                end
                l1, l2 = loop_idxs[1], loop_idxs[2]
                r1, f1 = roles[l1]
                r2_role, f2 = roles[l2]

                σ_Pu = 1.0 / sqrt(2.0)
                pref = 4.0 / (4.0 * pi)
                return pref * _phase_d_integrate_2d_gaussian(
                    σ_Pu; nodes=_PD_GH7_X, weights=_PD_GH7_W
                ) do P
                    P2 = P[1]^2 + P[2]^2
                    return _phase_d_integrate_2d_gaussian(
                        σ_Pu; nodes=_PD_GH7_X, weights=_PD_GH7_W
                    ) do u_rel
                        u2 = u_rel[1]^2 + u_rel[2]^2
                        k_val = (P[1] + u_rel[1], P[2] + u_rel[2])
                        q_val = (P[1] - u_rel[1], P[2] - u_rel[2])
                        k2 = k_val[1]^2 + k_val[2]^2
                        φ = left === :r2 ? r2 : (left === :rp ? r_norm * k_val[1] : k2)
                        u_norm = sqrt(u2)
                        ang_sum = 0.0
                        for m in 0:(nθ - 1)
                            θ = m * dθ
                            up = (u_norm * cos(θ), u_norm * sin(θ))
                            q1_val = (P[1] + up[1], P[2] + up[2])
                            q2_val = (P[1] - up[1], P[2] - up[2])
                            v1 = r1 === :q ? q_val : (r1 === :q1 ? q1_val : q2_val)
                            v2 = if r2_role === :q
                                q_val
                            elseif r2_role === :q1
                                q1_val
                            else
                                q2_val
                            end
                            m1 = f1 == 1 ? v1 : (-v1[1], -v1[2])
                            m2 = f2 == 1 ? v2 : (-v2[1], -v2[2])
                            pt = if ext_idx == 1
                                l1 == 2 ? (k_val, m1, m2) : (k_val, m2, m1)
                            elseif ext_idx == 2
                                l1 == 1 ? (m1, k_val, m2) : (m2, k_val, m1)
                            else
                                l1 == 1 ? (m1, m2, k_val) : (m2, m1, k_val)
                            end
                            ang_sum += real(integrand(pt))
                        end
                        return φ * exp(P2 + u2) * (ang_sum * dθ)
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

    K2_mat = project_K2_trapped(A)
    @test abs(K2_mat[1, 2]) < 1e-11
    @test abs(K2_mat[2, 1]) < 1e-11
    @test abs(K2_mat[2, 3]) < 1e-11
    @test abs(K2_mat[3, 2]) < 1e-11
    @test K2_mat[1, 1] > 0.0
    @test K2_mat[3, 3] > 0.0

    # KC-generated truncated strict-QP series S + γ K1 + γ² K2 is stable at weak coupling
    # (γ = 0.05) and unstable (Im(Ω) > 0, Γ_B < 0) at finite coupling (γ = 5.0).
    function trunc_pole(γ::Float64)
        M_trunc = S_trap + γ * K1_mat + (γ^2) * K2_mat
        ps = KC.collective_mode_poles(M_trunc, G_trap)
        return ps[argmax(KC.mode_frequency.(ps))]
    end
    p_trunc_weak = trunc_pole(0.05)
    p_trunc_strong = trunc_pole(5.0)
    @test KC.is_stable_mode(p_trunc_weak)
    @test KC.mode_damping(p_trunc_weak) > 0.0
    @test !KC.is_stable_mode(p_trunc_strong)
    @test KC.mode_damping(p_trunc_strong) < 0.0
    @test imag(KC.complex_pole(p_trunc_strong)) > 0.0

    # Step 4 (KC non-perturbative resummed_response_collision_integrand integrated and
    # projected in the dilute 2D trap closure):
    # The exact 2D on-shell vacuum pair-bubble constant (m = 1) is c_Λ = 1/4, matching KC's
    # dilute strict-QP O(γ²) ratio K2_dilute = -(1/2) K1 = -2 c_Λ K1.
    c_Λ = 0.25
    A_dil = 5e-4
    M0_dil = A_dil / (2.0 * pi)
    N_dil = A_dil
    G_dil = (N_dil / N) .* G_trap
    S_dil = (N_dil / N) .* S_trap
    K1_dil = ((A_dil / A)^2) .* K1_mat

    # Pointwise zero-allocation sanity check on the unsplit KC resummed integrand.
    probe_prop = KC.PhysicalPropagatorModel(ComplexF64, Float64) do _, p, ω
        ε = 0.5 * (p[1]^2 + p[2]^2) + 0.5
        Γ_p = 0.4
        GR = 1.0 / (ω - ε + im * 0.5 * Γ_p)
        A_sp = Γ_p / ((ω - ε)^2 + (0.5 * Γ_p)^2)
        F_occ = 1.0 + 2.0 * A_dil * exp(-ε)
        return KC.PhysicalPropagatorData(GR, conj(GR), A_sp, F_occ)
    end
    probe_pol = KC.PairPolarizationModel(ComplexF64) do _, Ω_pair
        ΩR = c_Λ / (1.0 - im * Ω_pair / 500.0)
        ΩA = -conj(ΩR)
        return KC.ResummedPairResponseValue(ΩR - ΩA, ΩR, ΩA)
    end
    probe_res = @inferred KC.resummed_response_collision_integrand(
        response_collision, 0.0, 4.0, probe_prop, probe_pol
    )
    pt_p = ((0.5, 0.2), (-0.3, 0.4))
    pt_ω = (0.7, 0.6)
    @test isfinite(@inferred KC.collision_offset(probe_res)(pt_p, pt_ω))
    @test isfinite(@inferred KC.collision_distribution_coefficient(probe_res)(pt_p, pt_ω))
    @test (@allocated KC.collision_offset(probe_res)(pt_p, pt_ω)) == 0
    @test (@allocated KC.collision_distribution_coefficient(probe_res)(pt_p, pt_ω)) == 0

    grouped_collision = _phase_d_group_by_physical_momentum(response_collision)
    η_fd = 2e-2

    # Integrate KC's resummed_response_collision_integrand directly across weak (γ = 0.1),
    # peak (γ = 1/c_Λ = 4.0), and quantum Zeno (γ = 3/c_Λ = 12.0) regimes.
    function project_kc_resummed_breathing_matrix(γ::Float64)
        # Background moment rates (bare O(γ) + KC integrated regular pair-resummed rate).
        bg_reg = _phase_d_integrate_kc_resummed_moments(
            grouped_collision, γ, A_dil, c_Λ, :bg, 0.0
        )
        @test bg_reg.max_real_leak < 1e-5 * bg_reg.max_imag_mag

        # Linearized 3x3 regular matrix via central finite differences of KC's integrated
        # resummed_response_collision_integrand.
        K_reg = zeros(3, 3)
        for (j, mode) in enumerate((:r2, :rp, :p2))
            plus = _phase_d_integrate_kc_resummed_moments(
                grouped_collision, γ, A_dil, c_Λ, mode, η_fd
            )
            minus = _phase_d_integrate_kc_resummed_moments(
                grouped_collision, γ, A_dil, c_Λ, mode, -η_fd
            )
            K_reg[1, j] = (plus.rate_r2 - minus.rate_r2) / (2.0 * η_fd)
            K_reg[2, j] = (plus.rate_rp - minus.rate_rp) / (2.0 * η_fd)
            K_reg[3, j] = (plus.rate_p2 - minus.rate_p2) / (2.0 * η_fd)
        end

        K_total = γ * K1_dil + K_reg
        bg_rates = (
            dN=-4.0 * γ * pi * M0_dil^2 + bg_reg.rate_N,
            dr2=-4.0 * γ * pi * M0_dil^2 + bg_reg.rate_r2,
            dp2=-8.0 * γ * pi * M0_dil^2 + bg_reg.rate_p2,
        )
        return K_total, bg_rates
    end

    function effective_loss_from_kc(γ::Float64)
        ΩR = complex(c_Λ, 0.0)
        ΩA = -conj(ΩR)
        Dfull = KC.evaluate_full_pair_response(0.0, γ, 0.0im, ΩR, ΩA)
        Dreg = KC.evaluate_resummed_pair_response(0.0, γ, 0.0im, ΩR, ΩA)
        @test KC.advanced_component(Dreg) ≈ -conj(KC.retarded_component(Dreg)) rtol = 1e-13
        @test KC.keldysh_component(Dfull) ≈ -2.0 * γ + KC.keldysh_component(Dreg) rtol =
            1e-12
        return -real(KC.keldysh_component(Dfull)) / 2.0
    end

    poles_resummed = Dict{Float64,KC.CollectiveModePole{Float64}}()
    for γ_val in (0.1, 4.0, 12.0)
        γ_eff = effective_loss_from_kc(γ_val)
        @test γ_eff ≈ γ_val / (1.0 + γ_val * c_Λ)^2 rtol = 1e-13

        K_res_kc, bg_rates = project_kc_resummed_breathing_matrix(γ_val)

        # Integrated KC background moment rates match the effective-coupling rescaled rates.
        @test bg_rates.dN ≈ -4.0 * γ_eff * pi * M0_dil^2 rtol = 2.5e-2
        @test bg_rates.dr2 ≈ -4.0 * γ_eff * pi * M0_dil^2 rtol = 2.5e-2
        @test bg_rates.dp2 ≈ -8.0 * γ_eff * pi * M0_dil^2 rtol = 2.5e-2

        # Full 3x3 KC-integrated linearized matrix matches γ_eff * K1_dil.
        @test K_res_kc ≈ γ_eff * K1_dil rtol = 3e-2

        # Compute breathing pole directly from the KC-integrated matrix.
        ps = KC.collective_mode_poles(S_dil + K_res_kc, G_dil)
        pole = ps[argmax(KC.mode_frequency.(ps))]
        @test KC.is_stable_mode(pole)
        @test imag(KC.complex_pole(pole)) < 0.0
        @test KC.mode_frequency(pole) ≈ 2.0 atol = 1e-4
        @test KC.mode_damping(pole) ≈ 1.5 * γ_eff * M0_dil rtol = 3e-2
        poles_resummed[γ_val] = pole
    end

    # Quantum Zeno turnover directly from KC's integrated resummed collision operator:
    # damping peaks at γ = 1/c_Λ = 4.0 and decreases at γ = 12.0 while remaining > 0.
    @test KC.mode_damping(poles_resummed[4.0]) > KC.mode_damping(poles_resummed[0.1]) > 0.0
    @test 0.0 < KC.mode_damping(poles_resummed[12.0]) < KC.mode_damping(poles_resummed[4.0])

    # Deep-Zeno 1/γ asymptotic stability via KC's evaluate_full_pair_response +
    # FrequencyDependentProjectedOperator + solve_collective_mode_pole (avoiding D0 + Dreg
    # cancellation at γ = 100.0).
    γ_deep = 100.0
    γ_eff_deep = effective_loss_from_kc(γ_deep)
    @test γ_eff_deep ≈ 1.0 / (c_Λ^2 * γ_deep) rtol = 0.1
    op_deep = KC.FrequencyDependentProjectedOperator(basis) do _
        return S_dil + γ_eff_deep * K1_dil
    end
    pole_deep = KC.solve_collective_mode_pole(op_deep, G_dil, 2.0 - 1e-6im)
    @test KC.is_stable_mode(pole_deep)
    @test imag(KC.complex_pole(pole_deep)) < 0.0
    @test 0.0 < KC.mode_damping(pole_deep) < KC.mode_damping(poles_resummed[12.0])
end
