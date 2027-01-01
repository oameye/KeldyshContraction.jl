using KadanoffBaym: kbsolve!
using KeldyshContraction
using LinearAlgebra: Diagonal, I, diag
using Test

@testset "Time evolution with KadanoffBaym.jl" begin
    @testset "Damped and pumped mode" begin
        @qfields a::Boson c::Fermion
        @params ε κ P
        params = (ε=1.3, κ=0.9, P=0.4)
        for (ψ, rate) in ((a, 0.9 - 0.4), (c, 0.9 + 0.4))
            S = keldysh_action(
                im * bar(ψ) * partial(ψ, :t) - ε * bar(ψ) * ψ;
                jump_ops=[ψ => κ, bar(ψ) => P],
            )
            t, w, G = kbsolve!(
                S, (), (ψ => 0.2,), (0.0, 4.0); params, atol=1e-10, rtol=1e-8
            )
            n(s) = 0.4 / rate + (0.2 - 0.4 / rate) * exp(-rate * s)
            sign = ψ === a ? 1 : -1
            exact = [
                -im *
                sign *
                n(min(s, r)) *
                cis(-1.3 * (s - r)) *
                exp(-rate * abs(s - r) / 2) for s in t, r in t
            ]
            @test G[Propagator(ψ)][Lesser] ≈ exact rtol = 1e-6
            @test last(t) == 4.0
        end
    end

    @testset "Two-body loss in mean field" begin
        @qfields a::Boson
        @params γ
        S = keldysh_action(im * bar(a) * partial(a, :t)) + lindblad_action(a^2 => γ)
        t, w, G = kbsolve!(
            S,
            self_energy(S, 1),
            (a => 0.8,),
            (0.0, 3.0);
            params=(γ=0.5,),
            atol=1e-10,
            rtol=1e-8,
        )
        n = -imag.(diag(G[Propagator(a)][Lesser]))
        @test n ≈ @.(0.8 / (1 + 4 * 0.5 * 0.8 * t)) rtol = 1e-6
    end

    @testset "Hubbard dimer in second Born" begin
        @qfields u₁::Fermion u₂::Fermion d₁::Fermion d₂::Fermion
        @params J U
        fields = (u₁, u₂, d₁, d₂)
        S = keldysh_action(
            sum(im * bar(ψ) * partial(ψ, :t) for ψ in fields) +
            J * (bar(u₁) * u₂ + bar(u₂) * u₁ + bar(d₁) * d₂ + bar(d₂) * d₁) -
            U * (bar(u₁) * u₁ * bar(d₁) * d₁ + bar(u₂) * u₂ * bar(d₂) * d₂),
        )
        Γ₂ = twopi_action(S, 1:2)
        occupations = (u₁ => 1.0, u₂ => 0.0, d₁ => 0.6, d₂ => 0.1)
        u = 0.8
        t, w, G = kbsolve!(
            S, Γ₂, occupations, (0.0, 3.0); params=(J=1.0, U=u), atol=1e-9, rtol=1e-7
        )
        less(a, b) = G[Propagator(a, bar(b))][Lesser]
        great(a, b) =
            less(a, b) + G[Propagator(a, bar(b))][Retarded] -
            G[Propagator(a, bar(b))][Advanced]
        n(ψ) = imag.(diag(less(ψ, ψ)))
        @test all(x -> isapprox(x, 1.0; atol=1e-6), n(u₁) + n(u₂))
        @test all(x -> isapprox(x, 0.7; atol=1e-6), n(d₁) + n(d₂))

        # The energy, with Σ(i, j) = U² G(i, j) G′(i, j) G′(j, i) written by hand:
        # ⟨H_U⟩ = U n n′ - (i/2) ∑ ∫ds [(Σ^> - Σ^<) G^< - Σ^< (G^> - G^<)](t, s; s, t)
        sites = ((u₁, d₁), (u₂, d₂))
        energy = map(eachindex(t)) do k
            hopping = -2 * sum(imag(less(a, b)[k, k]) for (a, b) in ((u₁, u₂), (d₁, d₂)))
            hartree = u * sum(n(a)[k] * n(b)[k] for (a, b) in sites)
            memory = zero(ComplexF64)
            for (a, ā) in sites, (b, b̄) in sites, s in 1:k
                Σ_less = u^2 * less(a, b)[k, s] * less(ā, b̄)[k, s] * great(b̄, ā)[s, k]
                Σ_great = u^2 * great(a, b)[k, s] * great(ā, b̄)[k, s] * less(b̄, ā)[s, k]
                memory +=
                    w[k][s] * (Σ_great * less(b, a)[s, k] - Σ_less * great(b, a)[s, k])
            end
            return hopping + hartree + imag(memory)
        end
        @test maximum(abs, energy .- first(energy)) < 1e-5
        @test maximum(abs, n(u₁) .- first(n(u₁))) > 0.5

        # Against exact diagonalisation: mean field errs at order U², second Born beyond it.
        u = 0.1
        filled = (u₁ => 1.0, u₂ => 0.0, d₁ => 1.0, d₂ => 0.0)
        hop = [0 -1; -1 0]
        H = kron(hop, I(2)) + kron(I(2), hop) + Diagonal([u, 0, 0, u])
        state = exp(-2im * H) * [1, 0, 0, 0]
        for (order, error) in ((1:1, 2e-3), (1:2, 1e-5))
            solution = kbsolve!(
                S,
                twopi_action(S, order),
                filled,
                (0.0, 2.0);
                params=(J=1.0, U=u),
                atol=1e-9,
                rtol=1e-7,
            )
            n₁ = imag(solution.G[Propagator(u₁)][Lesser][end, end])
            @test n₁ ≈ abs2(state[1]) + abs2(state[2]) atol = error
        end
    end

    @testset "Refusals" begin
        @qfields a::Boson φ::RealBoson
        @params g m
        S = keldysh_action(im * bar(a) * partial(a, :t) - (g // 2) * bar(a)^2 * a^2)
        @test_throws "skeleton=true" kbsolve!(
            S, self_energy(S, 2), (a => 1.0,), (0.0, 1.0); params=(g=0.1,)
        )
        @test_throws "initial occupation" kbsolve!(S, (), (), (0.0, 1.0))
        S_real = keldysh_action((1//2) * partial(φ, :t)^2 - (m^2//2) * φ^2)
        @test_throws "first order" kbsolve!(
            S_real, (), (φ => 0.0,), (0.0, 1.0); params=(m=1.0,)
        )
    end
end
