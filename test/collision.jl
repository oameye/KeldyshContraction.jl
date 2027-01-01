using KeldyshContraction
using KeldyshContraction:
    EnergyMoment, MomentumGrid, NumberMoment, linearize, project, regular_branch, shift
using LinearAlgebra: Diagonal, norm
using Test

@testset "Collision integrals" begin
    @testset "Electrons and a real phonon" begin
        @qfields c::Fermion φ::RealBoson
        @params λ
        C = collision_kernel(keldysh_action(-λ * φ * bar(c) * c), 2; target=c)
        grid = MomentumGrid(range(-4, 4; length=41))
        ks = first.(grid.points)
        D = Domain(grid, OnShell(0.1))
        ε(k) = k^2 / 2
        ω(k) = 0.6abs(k) + 0.05
        lines = (c => Quasiparticle(ε), φ => Quasiparticle(ω))
        n = [1 / (exp(2(ε(k) - 1)) + 1) for k in ks]
        bose(k) = 3 / expm1(2ω(k))
        rate = compile(C, D; lines, params=(λ=1.0,))((c=n, φ=bose.(ks)))

        # Golden rule by hand, emission plus absorption, at one momentum.
        i = 23
        shell(ΔE) = 2 * 0.1 / (ΔE^2 + 0.1^2)
        golden_rule = sum(eachindex(ks)) do j
            q = ks[i] - ks[j]
            abs(q) > 4 + 1e-9 && return 0.0
            gain, loss = n[j] * (1 - n[i]), n[i] * (1 - n[j])
            N, ΔE = bose(q), ε(ks[j]) - ε(ks[i])
            return grid.weights[j] / 2π * (
                (gain * (1 + N) - loss * N) * shell(ΔE - ω(q)) +
                (gain * N - loss * (1 + N)) * shell(ΔE + ω(q))
            )
        end
        @test rate[i] ≈ golden_rule rtol = 1e-12
        @test abs(integrate(rate, D)) < 1e-14

        # The half widths of the lines of a process add up.
        broad = (c => Quasiparticle(ε; width=0.03), φ => Quasiparticle(ω; width=0.04))
        @test compile(C, Domain(grid); lines=broad, params=(λ=1.0,))((c=n, φ=bose.(ks))) ≈
            rate rtol = 1e-12
        @test_throws "conserves energy" compile(C, Domain(grid); lines, params=(λ=1.0,))

        # Onsager symmetry of the Jacobian is exact up to the broadening of the shell.
        bath = (c=n, φ=[1 / expm1(2ω(k)) for k in ks])
        J = matrix(linearize(C, bath), D; lines, params=(λ=1.0,))
        @test maximum(abs, grid.weights' * J) < 1e-14
        A = J * Diagonal(n .* (1 .- n))
        @test norm(A - A') / norm(A) < 0.05
    end

    @testset "Lines from S₀" begin
        @qfields c::Fermion φ::RealBoson
        @params λ M
        L =
            (1//2) * partial(φ, :t)^2 - (1//2) * partial(φ, :x)^2 - (M^2//2) * φ^2 +
            im * bar(c) * partial(c, :t) - (1//2) * bar(partial(c, :x)) * partial(c, :x) -
            λ * φ * bar(c) * c
        C = collision_kernel(keldysh_action(L), 2; target=c)
        grid = MomentumGrid(range(-4, 4; length=21))
        D = Domain(grid, OnShell(0.2))
        params = (λ=1.0, M=0.5)
        E(k) = sqrt(k^2 + 0.25)
        n = (
            c=[exp(-k[1]^2) for k in grid.points], φ=[0.2exp(-k[1]^2) for k in grid.points]
        )
        lines = (
            c => Quasiparticle(k -> k^2 / 2), φ => Quasiparticle(E; weight=k -> 1 / 2E(k))
        )
        @test compile(C, D; params)(n) ≈ compile(C, D; lines, params)(n) rtol = 1e-12
    end

    @testset "One-body terms and linear response" begin
        @qfields ψ::Boson
        @params g γp γl
        L =
            im * bar(ψ) * partial(ψ, :t) - (1//2) * bar(partial(ψ, :x)) * partial(ψ, :x) -
            (g//2) * bar(ψ)^2 * ψ^2
        C = collision_kernel(keldysh_action(L; jump_ops=[bar(ψ) => γp, ψ => γl]), 2)
        grid = MomentumGrid(range(-5, 5; length=21))
        D = Domain(grid, OnShell(0.3))
        params = (g=1.0, γp=0.2, γl=0.5)
        rhs = compile(C, D; params)
        @test maximum(abs, rhs(fill(0.2 / 0.3, 21))) < 1e-14
        response = project(linearize(C, 2//3), (NumberMoment(),))
        @test only(matrix(response)) == KeldyshContraction.Coeff(γp - γl)

        n = [0.3exp(-k[1]^2) for k in grid.points]
        J = matrix(linearize(C, n), D; params)
        h = 1e-5 .* (1:21 .== 9)
        @test J[:, 9] ≈ (rhs(n + h) - rhs(n - h)) ./ 2e-5 rtol = 1e-7
        modes = project(linearize(C, n), (NumberMoment(), EnergyMoment()))
        w = grid.weights ./ 2π
        ε = [k[1]^2 / 2 for k in grid.points]
        @test matrix(modes, D; params) ≈ [w'; (w .* ε)'] * J * [ones(21) ε] rtol = 1e-10
    end

    @testset "Loss" begin
        @qfields ϕ::Boson cu::Fermion cd::Fermion
        @params γ
        C = collision_kernel(lindblad_action(ϕ^2 => γ), 1)
        D = Domain(MomentumGrid(range(-6, 6; length=61)))
        n = [0.8exp(-0.7k[1]^2) for k in D.grid.points]
        rate = compile(C, D; params=(γ=0.13,))(n)
        @test integrate(rate, D) ≈ -4 * 0.13 * integrate(n, D)^2
        response = project(linearize(C, 1.0), (NumberMoment(),))
        @test only(matrix(response)) == KeldyshContraction.Coeff(-8γ)
        @test iszero(collision_kernel(lindblad_action(cu^2 => γ), 1; target=cu))

        # A p-wave loss rate of a Maxwell gas is -2γ T N², also along x in two dimensions.
        Cp = collision_kernel(lindblad_action(cu * partial(cu, :x) => γ), 1; target=cu)
        xs = range(-7, 7; length=29)
        points = [(x, y) for x in xs for y in xs]
        plane = Domain(MomentumGrid(points; weights=fill(0.25, length(points))))
        n = [1e-3exp(-x^2 / 3 - y^2) for (x, y) in points]
        loss = integrate(compile(Cp, plane; params=(γ=0.2,))(n), plane)
        @test loss ≈ -2 * 0.2 * 1.5 * integrate(n, plane)^2 rtol = 1e-6
    end

    @testset "Three-body loss next to a condensate" begin
        @qfields ψ::Boson
        @params γ
        @cfields Φ
        S = keldysh_action(im * bar(ψ) * partial(ψ, :t); jump_ops=[ψ^3 => γ])
        C = collision_kernel(shift(S, ψ => Φ), 1)
        D = Domain(MomentumGrid(range(-6, 6; length=21)))
        n = [0.8exp(-0.7k[1]^2) for k in D.grid.points]
        N = integrate(n, D)
        rate = compile(C, D; params=(γ=0.1, Φ=0.9))(n)
        @test rate ≈ -0.1 .* (9 * 0.9^4 + 36 * 0.9^2 * N + 18N^2) .* n
    end

    @testset "A pinched sector is never dropped silently" begin
        @qfields ϕ::Boson
        @params γ g
        C = collision_kernel(lindblad_action(ϕ^2 => γ), 2)
        @test occursin("pinched sector", sprint(show, MIME("text/plain"), C))
        pinched = KeldyshContraction.pinch_branch(C)
        @test !iszero(pinched) && iszero(pinched - pinched)
        @test regular_branch(C) + pinched == C != regular_branch(C)
        @test iszero(KeldyshContraction.pinch_branch(regular_branch(C)))
        @test C[γ] + C[γ ^ 2] == C && coeff(pinched, γ^2) != pinched
        @test substitute(substitute(C, γ => g), g => γ) == C != substitute(C, γ => g)
        D = Domain(MomentumGrid(range(-1, 1; length=5)), OnShell(0.1))
        lines = (ϕ => Quasiparticle(k -> k^2),)
        @test_throws "regular_branch" compile(C, D; lines, params=(γ=1.0,))
        @test length(compile(regular_branch(C), D; lines, params=(γ=1.0,))(ones(5))) == 5
    end

    @testset "A grid iterates over its points" begin
        @test [k^2 for k in MomentumGrid([0.0, 1.0, 2.0])] == [0.0, 1.0, 4.0]
        @test collect(MomentumGrid([(0.0, 1.0)], [1.0])) == [(0.0, 1.0)]
    end

    @testset "Scattering of a real field" begin
        @qfields φ::RealBoson
        @params λ M
        L = (1//2) * partial(φ, :t)^2 - (1//2) * partial(φ, :x)^2 - (M^2//2) * φ^2
        C = collision_kernel(keldysh_action(L - (λ//24) * φ^4), 2)
        # 1 → 3, 3 → 1 and 2 → 2; the vacuum does not decay.
        @test length(C) == 3
        @test any(values(C.kernel.terms)) do polynomial
            sort([abs(real(c)) for (_, c) in polynomial]) == [1//6, 1//6, 1//2, 1//2]
        end
    end
end
