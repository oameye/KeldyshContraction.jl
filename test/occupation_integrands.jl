using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
import KeldyshContraction as KC

@qfields integrand_test_ϕ::Boson

# Golub-Welsch Gauss-Hermite nodes and weights for ∫_{-∞}^{∞} exp(-x^2) f(x) dx.
function _gauss_hermite(n::Int)
    β = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = KC.LinearAlgebra.eigen(KC.LinearAlgebra.SymTridiagonal(zeros(n), β))
    weights = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

const _GH5_NODES, _GH5_WEIGHTS = _gauss_hermite(5)
const _GH9_NODES, _GH9_WEIGHTS = _gauss_hermite(9)

# Exact 2D Gaussian integral ∫ d²p/(2π)² exp(-p²/(2σ²)) g(p).
function _integrate_2d_gaussian(g, σ::Float64; nodes=_GH5_NODES, weights=_GH5_WEIGHTS)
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

function _integrand_loss_kinetic(order::Val{O}, edges::Val{E}) where {O,E}
    c = integrand_test_ϕ[Classical]
    q = integrand_test_ϕ[Quantum]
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
    L = InteractionLagrangian(loss, :γ)
    G = DressedPropagator(L, order, edges; simplify=true, _set_reg_to_zero=false)
    ΣF = SelfEnergy(fourier_transform(G))
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    return kinetic_expression(ΣW)
end

function _integrand_loss_collision(order::Val{O}, edges::Val{E}) where {O,E}
    kinetic = _integrand_loss_kinetic(order, edges)
    reduced = reduce_frequencies(spectral_dispersive(off_shell_collision(kinetic)))
    occupation = KC.reduce_occupations(reduced)
    return collision_kernel(KC.quotient_momenta(occupation))
end

@testset "evaluate_linear_momentum" begin
    basis = KC.MomentumBasis(3)
    k = KC.basis_momentum(basis, 1)
    q1 = KC.basis_momentum(basis, 2)
    q2 = KC.basis_momentum(basis, 3)
    q = -k + q1 + q2

    @test @inferred(KC.evaluate_linear_momentum(q, (1.5, 2.0, -0.5))) == 0.0
    @test @inferred(KC.evaluate_linear_momentum(q, (1 // 2, 1 // 1, 3 // 2))) == 2 // 1
    @test @inferred(
        KC.evaluate_linear_momentum(q, ((1.0, 2.0), (3.0, -1.0), (0.5, 4.0)))
    ) == (2.5, 1.0)
    @test @inferred(
        KC.evaluate_linear_momentum(q, ([1.0, 2.0], [3.0, -1.0], [0.5, 4.0]))
    ) == [2.5, 1.0]

    @test_throws DimensionMismatch KC.evaluate_linear_momentum(q, (1.0, 2.0))
    @test_throws ArgumentError KC.evaluate_linear_momentum(
        KC.LinearMomentum(KC.MomentumCoefficient[]), ()
    )
end

@testset "momentum-dependent linewidth target Γ(r) = 4γ ∫_q n(r, q) (#353, #447)" begin
    Σ = _integrand_loss_kinetic(Val(1), Val(3))
    kernel = @inferred KC.spectral_self_energy_kernel(Σ)
    source_sector, _ = only(KC.spectral_self_energy_terms(kernel))

    # Non-trivial 2D momentum distribution: n̄(p) = A (1 + α p²) exp(-p² / (2σ²)).
    # Its exact 2D density is M = ∫ d²p/(2π)² n̄(p) = A σ² (1 + 2α σ²) / (2π).
    A = 1.7
    α = 0.35
    σ = 1.2
    γ_val = 0.25
    M_exact = A * σ^2 * (1.0 + 2.0 * α * σ^2) / (2.0 * pi)

    background = KC.MomentumOccupationBackground(Float64) do _, p
        p2 = p[1]^2 + p[2]^2
        A * (1.0 + α * p2) * exp(-p2 / (2.0 * σ^2))
    end
    # Verify constructor order (evaluator, V)
    @test background isa KC.MomentumOccupationBackground{Float64}

    evaluated = @inferred KC.evaluate_spectral_self_energy_background(kernel, background)
    @test evaluated isa KC.SpectralSelfEnergyIntegrandKernel
    @test KC.order(evaluated) == KC.order(kernel)
    @test KC.statistics(evaluated) === KC.statistics(kernel)
    @test KC.target_family(evaluated) === KC.target_family(kernel)
    @test KC.parameters(evaluated) == KC.parameters(kernel)
    @test KC.gradient_order(evaluated) == KC.gradient_order(kernel)
    @test KC.wigner_context(evaluated) == KC.wigner_context(kernel)
    @test isempty(KC.spectral_self_energy_blocked_terms(evaluated))
    @test isempty(KC.spectral_self_energy_trotter_terms(evaluated))
    @test !isempty(evaluated)

    sector, integrand = only(KC.background_spectral_self_energy_terms(evaluated))
    @test sector == source_sector
    @test integrand isa KC.OccupationPolynomialIntegrand

    basis = KC.momentum_basis(sector)
    external = KC.external_wigner_momentum(sector)
    external_index = only(i for (i, v) in enumerate(basis) if v == external)
    loop_index = only(i for i in 1:length(basis) if i != external_index)

    function _make_2point(k_val, q_val)
        return external_index == 1 ? (k_val, q_val) : (q_val, k_val)
    end

    # Pointwise check and zero-allocation check on tuple momenta.
    sample_point = _make_2point((0.7, -0.3), (0.5, 1.1))
    val = @inferred integrand(sample_point)
    @test real(val) ≈
        4.0 * A * (1.0 + α * (0.5^2 + 1.1^2)) * exp(-(0.5^2 + 1.1^2) / (2.0 * σ^2))
    @test imag(val) == 0.0
    @test (@allocated integrand(sample_point)) == 0

    # Integrate over q with exp(-q²/(2σ²)) factored into Gauss-Hermite weight.
    for k_probe in ((0.0, 0.0), (1.3, -0.8))
        Γ_val =
            γ_val * _integrate_2d_gaussian(σ) do q_val
                q2 = q_val[1]^2 + q_val[2]^2
                real(integrand(_make_2point(k_probe, q_val))) * exp(q2 / (2.0 * σ^2))
            end
        @test Γ_val ≈ 4.0 * γ_val * M_exact rtol = 1e-13

        # Hand off directly to LorentzianSpectralData.
        E_k = (k_probe[1]^2 + k_probe[2]^2) / 2.0
        data = @inferred KC.LorentzianSpectralData(E_k, Γ_val, 1.0)
        @test KC.spectral_linewidth(data) ≈ 4.0 * γ_val * M_exact rtol = 1e-13
    end
end

@testset "projected first-order loss matrix on Maxwell-Boltzmann background (#351, #447)" begin
    kernel = _integrand_loss_collision(Val(1), Val(3))

    # 2D Maxwell-Boltzmann background n̄(p) = A exp(-p² / 2), density M = A / (2π).
    A = 1.4
    M = A / (2.0 * pi)
    nbar(p) = A * exp(-(p[1]^2 + p[2]^2) / 2.0)

    background = KC.MomentumOccupationBackground((_, p) -> nbar(p), Float64)
    linearized = @inferred KC.linearize_collision_kernel(kernel, background)
    @test linearized isa KC.LinearizedCollisionIntegrandKernel
    @test KC.order(linearized) == 1
    @test KC.statistics(linearized) === Boson
    @test KC.target_family(linearized) === integrand_test_ϕ
    @test KC.parameters(linearized) == KC.ParameterMonomial(:γ)
    @test length(linearized) == 1

    # Perturbation modes δn(p) = n̄(p) ψ_j(p) for ψ ∈ {1, p²}; left moments φ ∈ {1, k²}.
    basis = KC.CollisionProjectionBasis((:number, :k2), (:number, :k2))
    closure = KC.MomentumPerturbationClosure(Float64) do mode, _, p
        p2 = p[1]^2 + p[2]^2
        mode === :number ? nbar(p) : p2 * nbar(p)
    end

    functional = KC.MomentumProjectionFunctional(Float64) do left, sector, integrand
        mb = KC.momentum_basis(sector)
        ext = KC.external_wigner_momentum(sector)
        ext_idx = only(i for (i, v) in enumerate(mb) if v == ext)

        # Since both n̄(k) and n̄(q) carry exp(-p²/2), factor both into the 2D Gaussian weight.
        _integrate_2d_gaussian(1.0) do k_val
            k2 = k_val[1]^2 + k_val[2]^2
            φ = left === :number ? 1.0 : k2
            φ * exp(k2 / 2.0) * _integrate_2d_gaussian(1.0) do q_val
                q2 = q_val[1]^2 + q_val[2]^2
                pt = ext_idx == 1 ? (k_val, q_val) : (q_val, k_val)
                real(integrand(pt)) * exp(q2 / 2.0)
            end
        end
    end

    projected = @inferred KC.projected_collision_matrix(
        linearized, basis, closure, functional
    )
    @test projected isa KC.ProjectedCollisionMatrix{Float64}
    K = KC.matrix(projected)

    # Exact analytic values for C^(γ)(k) = -4 ∫_q n_k n_q on 2D Maxwell-Boltzmann:
    # K_{1,1} = -8 M², K_{1,k²} = K_{k²,1} = -16 M², K_{k²,k²} = -48 M².
    @test K[1, 1] ≈ -8.0 * M^2 rtol = 1e-13
    @test K[1, 2] ≈ -16.0 * M^2 rtol = 1e-13
    @test K[2, 1] ≈ -16.0 * M^2 rtol = 1e-13
    @test K[2, 2] ≈ -48.0 * M^2 rtol = 1e-13

    # Verify zero allocations on the closed response integrand hot path and direct
    # evaluation of OccupationLinearizationIntegrand / moment projections.
    _, lin_integrand = only(KC.background_linearized_collision_terms(linearized))
    closed = KC.ClosedCollisionResponseIntegrand(
        lin_integrand.linearization, lin_integrand.background, :k2, closure
    )
    pt = ((0.5, -0.4), (0.3, 0.8))
    @inferred closed(pt)
    @test (@allocated closed(pt)) == 0

    pointwise = @inferred lin_integrand(pt)
    @test pointwise isa KC.BackgroundOccupationLinearization
    @test length(pointwise) == 2

    num_proj = @inferred KC.number_moment_projection(linearized)
    @test KC.projected_collision(num_proj) === linearized
    lin_from_num = @inferred KC.linearize_collision_moment(
        KC.number_moment_projection(kernel), background
    )
    @test KC.projected_collision(lin_from_num) isa KC.LinearizedCollisionIntegrandKernel
    lin_from_sym = @inferred KC.linearize_collision_moment(
        KC.number_moment_projection(KC.linearize_collision_kernel(kernel)), background
    )
    @test KC.projected_collision(lin_from_sym) isa KC.LinearizedCollisionIntegrandKernel
end

@testset "projected strict-QP γ² kernel on Maxwell-Boltzmann energy shell (#351, #447)" begin
    kernel = _integrand_loss_collision(Val(2), Val(5))

    A = 0.8
    M = A / (2.0 * pi)
    nbar(p) = A * exp(-(p[1]^2 + p[2]^2) / 2.0)

    background = KC.MomentumOccupationBackground((_, p) -> nbar(p), Float64)
    linearized = @inferred KC.linearize_collision_kernel(kernel, background)
    @test linearized isa KC.LinearizedCollisionIntegrandKernel
    @test length(linearized) == 1

    basis = KC.CollisionProjectionBasis((:number, :k2), (:number, :k2))
    closure = KC.MomentumPerturbationClosure(Float64) do mode, _, p
        p2 = p[1]^2 + p[2]^2
        mode === :number ? nbar(p) : p2 * nbar(p)
    end

    # On the 2D energy shell k + q = q1 + q2, k² + q² = q1² + q2², set
    # k = P + u, q = P - u, q1 = P + u', q2 = P - u' with |u'| = |u|.
    # Identify which routed loop variables correspond to q, q1, q2 from the sector's shell.
    nθ = 12
    dθ = 2.0 * pi / nθ

    functional = KC.MomentumProjectionFunctional(Float64) do left, sector, integrand
        mb = KC.momentum_basis(sector)
        ext = KC.external_wigner_momentum(sector)
        ext_idx = only(i for (i, v) in enumerate(mb) if v == ext)
        loop_idxs = [i for i in 1:length(mb) if i != ext_idx]
        @assert length(loop_idxs) == 2

        shell = only(KC.frequency_support(sector).shells).energy
        k_unit = KC.basis_momentum(mb, ext_idx)
        s_k = only(c for (atom, c) in shell if KC.momentum(atom) == k_unit)

        # Classify each loop basis variable as :q (same shell sign as k) or :q1 / :q2
        # (opposite shell sign to k), tracking sign flips if -e_i appears in the shell.
        roles = Dict{Int,Tuple{Symbol,Int}}()
        opp_count = 0
        for idx in loop_idxs
            u_vec = KC.basis_momentum(mb, idx)
            matched = false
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
                    matched = true
                    break
                end
            end
            @assert matched
        end

        l1, l2 = loop_idxs[1], loop_idxs[2]
        r1, f1 = roles[l1]
        r2, f2 = roles[l2]

        σ_Pu = 1.0 / sqrt(2.0)
        pref = 4.0 / (4.0 * pi)

        pref * _integrate_2d_gaussian(σ_Pu; nodes=_GH9_NODES, weights=_GH9_WEIGHTS) do P
            P2 = P[1]^2 + P[2]^2
            _integrate_2d_gaussian(σ_Pu; nodes=_GH9_NODES, weights=_GH9_WEIGHTS) do u
                u2 = u[1]^2 + u[2]^2
                k_val = (P[1] + u[1], P[2] + u[2])
                q_val = (P[1] - u[1], P[2] - u[2])
                k2 = k_val[1]^2 + k_val[2]^2
                φ = left === :number ? 1.0 : k2
                u_norm = sqrt(u2)
                ang_sum = 0.0
                for m in 0:(nθ - 1)
                    θ = m * dθ
                    up = (u_norm * cos(θ), u_norm * sin(θ))
                    q1_val = (P[1] + up[1], P[2] + up[2])
                    q2_val = (P[1] - up[1], P[2] - up[2])
                    v1 = r1 === :q ? q_val : (r1 === :q1 ? q1_val : q2_val)
                    v2 = r2 === :q ? q_val : (r2 === :q1 ? q1_val : q2_val)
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

    projected = @inferred KC.projected_collision_matrix(
        linearized, basis, closure, functional
    )
    K2 = KC.matrix(projected)

    # Exact analytic values on 2D Maxwell-Boltzmann n̄(p) = A exp(-p²/2), M = A/(2π):
    # K2[1, 1] = 4 M² + 12 π M³, K2[1, 2] = 8 M² + 16 π M³, K2[2, 1] = 8 M² + 18 π M³.
    @test K2[1, 1] ≈ 4.0 * M^2 + 12.0 * pi * M^3 rtol = 1e-6
    @test K2[1, 2] ≈ 8.0 * M^2 + 16.0 * pi * M^3 rtol = 1e-6
    @test K2[2, 1] ≈ 8.0 * M^2 + 18.0 * pi * M^3 rtol = 1e-6
    @test K2[2, 2] > 0.0
end
