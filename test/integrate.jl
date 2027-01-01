using Test
using LinearAlgebra
using KeldyshContraction
using KeldyshContraction: MomentumGrid, sector, shift

const KC = KeldyshContraction

# Hand formulas: n = P/(κ-P) for a pumped lossy mode, 2n+1 = coth(βε/2) in equilibrium.
@testset "Numbers from diagrams" begin
    @qfields a::Boson b::Boson c::Fermion φ::RealBoson x::KC.MSRJField V::KC.QuenchedDisorder
    @params ε U κ P γ g m β r T u
    single_mode = Domain(Residues())
    kinetic(f) = im * bar(f) * partial(f, :t) - ε * bar(f) * f
    self_energy_value(S, component, params; q=0.2, kwargs...) =
        integrate(self_energy(S, 1)[component], single_mode; at=(q=q,), params, kwargs...)

    @testset "One loop in both bases" for basis in (KC.SymmetricRAK(), KC.AsymmetricRAK())
        values = (ε=1.0, κ=1.0, P=0.3, γ=0.4)
        n = 0.3 / 0.7
        jump_ops = [a => κ, bar(a) => P]
        dephasing = keldysh_action(kinetic(a); basis, jump_ops=[jump_ops; bar(a) * a => γ])
        @test self_energy_value(dephasing, Retarded, values) ≈ -0.2im
        loss = keldysh_action(kinetic(a); basis, jump_ops=[jump_ops; a^2 => γ])
        @test self_energy_value(loss, Retarded, values) ≈ -2im * 0.4 * n
        @test abs(self_energy_value(loss, Retarded, merge(values, (P=0.0,)))) < 1e-14
        interaction = -(U // 2) * bar(a)^2 * a^2
        kerr = keldysh_action(kinetic(a) + interaction; basis, jump_ops)
        values = (ε=1.0, κ=1.0, P=0.3, U=0.3)
        @test self_energy_value(kerr, Retarded, values) ≈ 0.3 * (2n + 1)
        second_order = integrate(
            self_energy(kerr, 2)[Retarded],
            Domain(Quadrature(range(-20, 20; length=161)));
            at=(q=0.2,),
            params=values,
        )
        symmetric = integrate(
            self_energy(change_basis(kerr, KC.SymmetricRAK()), 2)[Retarded],
            Domain(Quadrature(range(-20, 20; length=161)));
            at=(q=0.2,),
            params=values,
        )
        @test second_order ≈ symmetric
    end

    @testset "Equal-time values" begin
        vacuum = free_propagator(keldysh_action(kinetic(a); jump_ops=[a => κ]))
        G_K = vacuum[Propagator(a, bar(a))][Keldysh()]
        for (energy, loss) in ((1.0, 1e-8), (1e9, 10.0), (1.0, 1e-2))
            @test integrate(G_K, single_mode; params=(ε=energy, κ=loss)) ≈ -im
        end
        S = keldysh_action(partial(φ, :t)^2 / 2 - m^2 * φ^2 / 2)
        G_K = free_propagator(S; distribution=thermal(β; μ=0))[Propagator(φ, φ)][Keldysh()]
        @test integrate(G_K, single_mode; params=(m=1.2, β=1.5)) ≈ -im * coth(0.9) / 1.2
    end

    @testset "Poles" begin
        S = keldysh_action(
            kinetic(a) - (U // 2) * bar(a)^2 * a^2; jump_ops=[a => κ, bar(a) => P]
        )
        @cfields α
        fluctuations = free_propagator(sector(shift(S, a => α), 2))
        density = abs2(0.8 + 0.3im)
        energy = sqrt((1 + 0.6density)^2 - (0.3density)^2)
        @test poles(fluctuations; params=(ε=1.0, κ=0.6, P=0.2, U=0.3, α=0.8 + 0.3im)) ≈
            [-energy, energy] .- 0.2im
        S_x = keldysh_action(kinetic(a) - bar(partial(a, :x)) * partial(a, :x))
        @test_throws ArgumentError poles(free_propagator(S_x); params=(ε=1.0,))
        @test poles(free_propagator(S_x); k=2.0, params=(ε=1.0,)) ≈ [5.0]
        # Two coupled oscillators: a quartic in ω
        @qfields y::RealBoson
        oscillator(f, ω₀) = partial(f, :t)^2 / 2 - ω₀^2 * f^2 / 2
        S_xy = keldysh_action(oscillator(φ, m) + oscillator(y, ε) - g * φ * y)
        frequencies = sqrt.(eigvals([1.0 0.3; 0.3 2.25]))
        @test poles(free_propagator(S_xy); params=(m=1.0, ε=1.5, g=0.3)) ≈
            [-reverse(frequencies); frequencies]
    end

    @testset "Undamped lines need a complex frequency" begin
        S = keldysh_action(
            kinetic(c) + im * bar(b) * partial(b, :t) - m * bar(b) * b -
            g * (b + bar(b)) * bar(c) * c,
        )
        Σ = self_energy(S, 2; target=c)[Retarded]
        lines = (c => thermal(2.0; μ=0), b => thermal(2.0; μ=0))
        params = (ε=0.4, m=0.7, g=0.5)
        n_f, n_b = 1 / (exp(0.8) + 1), 1 / (exp(1.4) - 1)
        ω = 0.3 + 0.05im
        fock = (1 + n_b - n_f) / (ω - 1.1) + (n_b + n_f) / (ω + 0.3)
        hartree = -2 / 0.7 * (n_f - 1 / 2)
        @test integrate(Σ, single_mode; at=(q=ω,), lines, params) ≈ 0.25 * (fock + hartree)
        @test_throws ArgumentError integrate(Σ, single_mode; at=(q=0.3,), lines, params)
    end

    @testset "Disorder line" begin
        S = keldysh_action(kinetic(c) - g * V * bar(c) * c; jump_ops=[c => κ])
        Σ = self_energy(S, 2; target=c)[Retarded]
        params = (ε=1.0, κ=0.6, g=0.7)
        value = integrate(Σ, single_mode; at=(q=0.3,), lines=(V => 0.5), params)
        @test value ≈ 0.49 * 0.5 / (0.3 - 1 + 0.3im)
        @test_throws ArgumentError integrate(Σ, single_mode; at=(q=0.3,), params)
        @test_throws ArgumentError integrate(
            Σ, single_mode; at=(q=0.3,), lines=(V => 0.5, φ => 1.0), params
        )
    end

    @testset "Model A at one loop" begin
        S = KC.msrj_action(partial(x, :x, 2) - r * x - (u // 6) * x^3, 2T; field=x)
        off_diagonal = [i / sqrt(4i^2 - 1) for i in 1:47]
        nodes = eigen(SymTridiagonal(zeros(48), off_diagonal))     # Gauss-Legendre
        k = tan.(π / 2 .* nodes.values)
        weights = π .* nodes.vectors[1, :] .^ 2 .* (1 .+ k .^ 2)
        D = Domain(MomentumGrid(k; weights), Residues())
        params, zero_momentum = (r=1.0, u=0.3, T=0.7), (0.0, 0.0)
        # ∫dk/2π T/(k² + r) = T/(2√r)
        shift_r = integrate(self_energy(S, 1)[Retarded], D; at=(q=zero_momentum,), params)
        @test shift_r ≈ -0.3 / 2 * 0.7 / 2
        legs = (x[Quantum], x[Classical], x[Classical], x[Classical])
        at = (q1=zero_momentum, q2=zero_momentum, q3=zero_momentum)
        vertex = integrate(effective_vertex(S, legs, 2), D; at, params)
        @test vertex ≈ -1.5 * 0.3^2 * 0.7 / 4 rtol = 1e-7
    end

    @testset "A user model as a line" begin
        S = keldysh_action(kinetic(a) - (U // 2) * bar(a)^2 * a^2)
        Σ = self_energy(S, 1)[Retarded]
        table = (R=(ω, k) -> 0.0im, A=(ω, k) -> 0.0im, K=(ω, k) -> -2im * exp(-ω^2))
        nodes = Quadrature(range(-6, 6; length=201))
        value = integrate(
            Σ, Domain(nodes); at=(q=0.0,), lines=(a => table), params=(U=0.3,)
        )
        @test value ≈ 0.3 * 2 * sqrt(π) / 2π
        @test_throws ArgumentError integrate(
            Σ, single_mode; at=(q=0.0,), lines=(a => table), params=(U=0.3,)
        )
    end
end
