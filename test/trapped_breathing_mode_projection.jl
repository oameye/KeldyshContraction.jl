using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
import KeldyshContraction as KC

@qfields trapped_breathing_ϕ::Boson

# Golub-Welsch Gauss-Hermite nodes/weights for ∫_{-∞}^{∞} exp(-x^2) f(x) dx.
function _breathing_gauss_hermite(n::Int)
    β = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = KC.LinearAlgebra.eigen(KC.LinearAlgebra.SymTridiagonal(zeros(n), β))
    weights = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

# Golub-Welsch Gauss-Laguerre nodes/weights for ∫_0^{∞} exp(-x) f(x) dx.
function _breathing_gauss_laguerre(n::Int)
    α = [2.0 * k - 1.0 for k in 1:n]
    β = [Float64(k) for k in 1:(n - 1)]
    F = KC.LinearAlgebra.eigen(KC.LinearAlgebra.SymTridiagonal(α, β))
    weights = F.vectors[1, :] .^ 2
    return Tuple(F.values), Tuple(weights)
end

const _B_GH5_X, _B_GH5_W = _breathing_gauss_hermite(5)
const _B_GH7_X, _B_GH7_W = _breathing_gauss_hermite(7)
const _B_GL5_X, _B_GL5_W = _breathing_gauss_laguerre(5)

function _breathing_integrate_2d_gaussian(g, σ::Float64; nodes=_B_GH5_X, weights=_B_GH5_W)
    scale = sqrt(2.0) * σ
    prefactor = (2.0 * σ^2) / (2.0 * pi)^2
    total = 0.0
    for ix in eachindex(nodes), iy in eachindex(nodes)
        px = scale * nodes[ix]
        py = scale * nodes[iy]
        total += weights[ix] * weights[iy] * g((px, py))
    end
    return prefactor * total
end

function _breathing_loss_lagrangian()
    c = trapped_breathing_ϕ[Classical]
    q = trapped_breathing_ϕ[Quantum]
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

function _breathing_kinetic(order::Val{O}, edges::Val{E}; skeleton::Bool=false) where {O,E}
    L = _breathing_loss_lagrangian()
    G = DressedPropagator(L, order, edges; simplify=true, preserve_regularisation=true)
    GF = fourier_transform(G)
    ΣF = skeleton ? KC.skeleton_self_energy(GF) : SelfEnergy(GF)
    return kinetic_expression(wigner_transform(ΣF; gradient_order=Val(0)))
end

function _breathing_collision_kernel(order::Val{O}, edges::Val{E}) where {O,E}
    kinetic = _breathing_kinetic(order, edges)
    reduced = reduce_frequencies(spectral_dispersive(off_shell_collision(kinetic)))
    occupation = KC.reduce_occupations(reduced)
    return collision_kernel(KC.quotient_momenta(occupation))
end

# Extract the positive-frequency breathing pole Ω_B = ω_B - i Γ_B from -i Ω v = M v
# (so eigenvalues λ of M satisfy λ = -i Ω_B = -Γ_B - i ω_B, hence Ω_B = im * λ).
function _breathing_pole(M::AbstractMatrix{Float64})
    evals = KC.LinearAlgebra.eigen(M).values
    poles = [im * λ for λ in evals]
    idx = argmax(real.(poles))
    return poles[idx]
end

@testset "trapped 2D strict-QP breathing-mode projection from generated kernels (#342)" begin
    K1_kernel = _breathing_collision_kernel(Val(1), Val(3))
    K2_kernel = _breathing_collision_kernel(Val(2), Val(5))

    # 2D isotropic harmonic trap (m = ω_0 = T = 1):
    # n̄(r, p) = A exp(-(r² + p²)/2), local density M(r) = M_0 exp(-r²/2), M_0 = A/(2π),
    # total number N = ∫ d²r M(r) = 2π M_0 = A.
    A = 0.6
    M0 = A / (2.0 * pi)
    N = A

    # Exact Gram matrix G_ij = ∫ d²r d²p/(2π)² n̄ φ_i ψ_j and harmonic streaming matrix S_G
    # in the breathing basis B = (r², r⋅p, p²).
    G = N .* [8.0 0.0 4.0; 0.0 2.0 0.0; 4.0 0.0 8.0]
    S_G = N .* [0.0 4.0 0.0; -4.0 0.0 4.0; 0.0 -4.0 0.0]

    # Collisionless pole: Ω_B = 2 ω_0 = 2.0, Γ_B = 0.
    Ω_free = _breathing_pole(G \ S_G)
    @test real(Ω_free) ≈ 2.0 rtol = 1e-13
    @test abs(imag(Ω_free)) < 1e-13

    basis = KC.CollisionProjectionBasis((:r2, :rp, :p2), (:r2, :rp, :p2))

    # Project local first-order collision at a given radius r = (r_norm, 0) via KC's
    # MomentumOccupationBackground + projected_collision_matrix.
    function project_K1_at_radius(r_norm::Float64)
        r2 = r_norm^2
        nbar_r(p) = A * exp(-r2 / 2.0) * exp(-(p[1]^2 + p[2]^2) / 2.0)
        bg = KC.MomentumOccupationBackground((_, p) -> nbar_r(p), Float64)
        lin = KC.linearize_collision_kernel(K1_kernel, bg)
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
            _breathing_integrate_2d_gaussian(1.0) do k_val
                k2 = k_val[1]^2 + k_val[2]^2
                φ = left === :r2 ? r2 : (left === :rp ? r_norm * k_val[1] : k2)
                φ * exp(k2 / 2.0) * _breathing_integrate_2d_gaussian(1.0) do q_val
                    q2 = q_val[1]^2 + q_val[2]^2
                    pt = ext_idx == 1 ? (k_val, q_val) : (q_val, k_val)
                    real(integrand(pt)) * exp(q2 / 2.0)
                end
            end
        end
        return KC.matrix(KC.projected_collision_matrix(lin, basis, closure, functional))
    end

    # Integrate over 2D trap position r using u = r² (∫ d²r e^{-r²} f(r²) = π ∫_0^∞ du e^{-u} f(u)).
    K1 = zeros(3, 3)
    for ir in eachindex(_B_GL5_X)
        u = _B_GL5_X[ir]
        K1 .+= (pi * _B_GL5_W[ir] * exp(u)) .* project_K1_at_radius(sqrt(u))
    end

    # Exact closed-form trapped 2D first-order loss matrix:
    # K1 = π M_0² * [-16 0 -16; 0 -4 0; -16 0 -48].
    K1_exact = pi * M0^2 .* [-16.0 0.0 -16.0; 0.0 -4.0 0.0; -16.0 0.0 -48.0]
    @test K1 ≈ K1_exact rtol = 1e-12

    # First-order breathing pole: perturbative damping Γ_B^(1) = (3/2) γ M_0 and δω_B = O(γ²).
    γ_small = 1e-3
    Ω_1 = _breathing_pole(G \ (S_G + γ_small .* K1))
    Γ_B_1 = -imag(Ω_1)
    δω_B_1 = real(Ω_1) - 2.0
    @test Γ_B_1 ≈ 1.5 * γ_small * M0 rtol = 1e-5
    @test abs(δω_B_1) < 1e-6

    # Project local strict-QP regular γ² collision at radius r via KC's projected_collision_matrix.
    nθ = 8
    dθ = 2.0 * pi / nθ
    function project_K2_at_radius(r_norm::Float64)
        r2 = r_norm^2
        nbar_r(p) = A * exp(-r2 / 2.0) * exp(-(p[1]^2 + p[2]^2) / 2.0)
        bg = KC.MomentumOccupationBackground((_, p) -> nbar_r(p), Float64)
        lin = KC.linearize_collision_kernel(K2_kernel, bg)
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
            pref *
            _breathing_integrate_2d_gaussian(σ_Pu; nodes=_B_GH7_X, weights=_B_GH7_W) do P
                P2 = P[1]^2 + P[2]^2
                _breathing_integrate_2d_gaussian(
                    σ_Pu; nodes=_B_GH7_X, weights=_B_GH7_W
                ) do u
                    u2 = u[1]^2 + u[2]^2
                    k_val = (P[1] + u[1], P[2] + u[2])
                    q_val = (P[1] - u[1], P[2] - u[2])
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
                        v2 = r2_role === :q ? q_val : (r2_role === :q1 ? q1_val : q2_val)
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
                    φ * exp(P2 + u2) * (ang_sum * dθ)
                end
            end
        end
        return KC.matrix(KC.projected_collision_matrix(lin, basis, closure, functional))
    end

    # Integrate K2 over 2D trap position r (quadratic terms ~ e^{-r²}, cubic ~ e^{-3r²/2}).
    K2 = zeros(3, 3)
    for ir in eachindex(_B_GL5_X)
        u = _B_GL5_X[ir]
        K2 .+= (pi * _B_GL5_W[ir] * exp(u)) .* project_K2_at_radius(sqrt(u))
    end

    # Parity decouples r⋅p from {r², p²} in K2 as well.
    @test abs(K2[1, 2]) < 1e-11
    @test abs(K2[2, 1]) < 1e-11
    @test abs(K2[2, 3]) < 1e-11
    @test abs(K2[3, 2]) < 1e-11
    @test K2[1, 1] > 0.0
    @test K2[3, 3] > 0.0

    # Track breathing-mode stability vs coupling γ in the truncated strict-QP theory:
    # small γ gives physical damping (Γ_B > 0), while large γ drives Γ_B < 0 (instability).
    Ω_weak = _breathing_pole(G \ (S_G + 0.05 .* K1 + (0.05^2) .* K2))
    Ω_strong = _breathing_pole(G \ (S_G + 5.0 .* K1 + (5.0^2) .* K2))
    @test -imag(Ω_weak) > 0.0
    @test -imag(Ω_strong) < 0.0
end

@testset "dispersion-aware skeleton finite-width linewidth closure vs frozen data (#342)" begin
    # Generate first-order linewidth kernel Γ[n] = 4γ ∫_q n_q and second-order 2PI skeleton
    # four-line finite-width collision.
    Γ_kernel = KC.spectral_self_energy_kernel(_breathing_kinetic(Val(1), Val(3)))
    skel_collision = KC.finite_width_frequency_collision(
        spectral_dispersive(
            off_shell_collision(_breathing_kinetic(Val(2), Val(5); skeleton=true))
        ),
    )

    # Local 2D Maxwell-Boltzmann background at trap center (r = 0): n̄(p) = A exp(-p²/2).
    A = 1.0
    M0 = A / (2.0 * pi)
    γ_val = 0.25
    nbar(p) = A * exp(-(p[1]^2 + p[2]^2) / 2.0)

    # Generate Γ(0) = 4γ ∫_q n̄(q) = 4γ M_0 through MomentumOccupationBackground.
    bg = KC.MomentumOccupationBackground((_, p) -> nbar(p), Float64)
    Γ_eval = KC.evaluate_spectral_self_energy_background(Γ_kernel, bg)
    Γ_sec, Γ_integrand = only(KC.background_spectral_self_energy_terms(Γ_eval))
    Γ_mb = KC.momentum_basis(Γ_sec)
    Γ_ext_idx = only(
        i for (i, v) in enumerate(Γ_mb) if v == KC.external_wigner_momentum(Γ_sec)
    )
    Γ0 = γ_val * _breathing_integrate_2d_gaussian(1.0) do q_val
        q2 = q_val[1]^2 + q_val[2]^2
        pt = Γ_ext_idx == 1 ? ((0.0, 0.0), q_val) : (q_val, (0.0, 0.0))
        real(Γ_integrand(pt)) * exp(q2 / 2.0)
    end
    @test Γ0 ≈ 4.0 * γ_val * M0 rtol = 1e-13

    # Find the four-line convolution term and evaluate its external spectral projection
    # pointwise at a representative off-resonance phase-space point (k, q1, q2) with
    # quadratic dispersion E_p = p²/2 and self-consistent linewidth Γ0 vs δΓ = 4γ δM.
    conv_term = nothing
    for expr in (
        KC.collision_offset(skel_collision),
        KC.collision_distribution_coefficient(skel_collision),
    )
        for (term, coeff) in expr
            iszero(coeff) && continue
            KC.finite_width_reduction_kind(term) === KC.FiniteWidthConvolution || continue
            conv_term = term
            break
        end
        conv_term === nothing || break
    end
    @test conv_term !== nothing

    reduction = KC.finite_width_convolution_reduction(conv_term)
    lines = unique(
        vcat(
            KC.convolution_pivot_lines(reduction),
            [
                KC.convolution_dependent_line(reduction),
                KC.convolution_external_line(reduction),
            ],
        ),
    )
    @test length(lines) == 4

    pt = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    energy_of(line) = begin
        p = KC.evaluate_linear_momentum(KC.spectral_line_momentum(line), pt)
        (p[1]^2 + p[2]^2) / 2.0
    end

    model = KC.LorentzianSpectralModel(
        Dict(line => KC.LorentzianSpectralData(energy_of(line), Γ0, 1.0) for line in lines)
    )
    # Self-consistent linewidth variation δΓ = 4γ δM for a density perturbation δM = M0.
    δΓ = Γ0
    frozen_var = KC.LorentzianSpectralModelVariation(
        Dict(line => KC.LorentzianSpectralDataVariation(0.0, 0.0, 0.0) for line in lines)
    )
    self_consistent_var = KC.LorentzianSpectralModelVariation(
        Dict(line => KC.LorentzianSpectralDataVariation(0.0, δΓ, 0.0) for line in lines)
    )

    w_base = KC.evaluate_external_spectral_projection(reduction, model)
    dw_frozen = KC.evaluate_external_spectral_projection_variation(
        reduction, model, frozen_var
    )
    dw_sc = KC.evaluate_external_spectral_projection_variation(
        reduction, model, self_consistent_var
    )

    @test w_base > 0.0
    @test dw_frozen == 0.0
    # Off resonance (|ΔE| = 1 > 4 Γ0), increasing Γ increases spectral overlap (dw_sc > 0).
    @test dw_sc > 0.0
end
