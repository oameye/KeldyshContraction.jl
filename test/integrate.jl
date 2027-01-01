using Test
using LinearAlgebra
using FFTW: FFTW
using FastInterpolations: cubic_interp
using QuadGK: quadgk
using KeldyshContraction
using KeldyshContraction: change_basis
using KeldyshContraction: ContourGrid, KeldyshContour, MomentumGrid, sector, shift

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

    @testset "Gap equation" begin
        @qfields c_up::Fermion c_dn::Fermion
        @params Δ μ
        S = keldysh_action(g * bar(c_up) * bar(c_dn) * c_dn * c_up; pairing=[(c_up, c_dn)])
        Σ = self_energy(twopi_action(S, 1))
        normal(f) = im * bar(f) * partial(f, :t) - bar(partial(f, :x)) * partial(f, :x) / 2
        mean_field = keldysh_action(
            normal(c_up) + normal(c_dn) + μ * (bar(c_up) * c_up + bar(c_dn) * c_dn) -
            Δ * (bar(c_up) * bar(c_dn) + c_dn * c_up),
        )
        ξ = range(-1, 1; length=201)
        shell = MomentumGrid(sqrt.(2 .* (50 .+ ξ)); weights=fill(step(ξ), 201), measure=1)
        lines = free_propagator(mean_field; distribution=thermal(1 / 0.03; μ=0))
        gap = integrate(
            Σ[1, 2][Retarded],
            Domain(shell, Residues());
            at=(q=(0.0, 0.0),),
            lines,
            params=(g=0.3, μ=50.0, Δ=0.06),
        )
        energies = sqrt.(ξ .^ 2 .+ 0.06^2)
        @test gap ≈ 0.06 * 0.3 / 2 * step(ξ) * sum(tanh.(energies ./ 0.06) ./ energies)
    end

    @testset "A dressed line equals the same coupling in S₀" for basis in (
        KC.SymmetricRAK(), KC.AsymmetricRAK()
    )
        free = kinetic(a) + im * bar(b) * partial(b, :t)
        coupling = -g * (bar(a) * b + bar(b) * a)
        jump_ops = [a => κ, b => γ, bar(b) => P]
        exact = free_propagator(keldysh_action(free + coupling; basis, jump_ops))
        S = keldysh_action(free; interaction=coupling, basis, jump_ops)
        W = dyson_resum(a, self_energy(S, 2; target=a), single_mode)
        params = (ε=1.0, κ=0.6, γ=0.5, P=0.2, g=0.3)
        line = Propagator(a, bar(a))
        for component in (Retarded(), Advanced(), Keldysh())
            @test KC.line_value(W, line, component, 0.4, 0.0, params) ≈
                KC.line_value(exact, line, component, 0.4, 0.0, params)
        end
        slow, fast = poles(exact; params)
        @test poles(W; near=1.0, params) ≈ fast
        @test poles(W; near=-0.1, params) ≈ slow
    end

    @testset "O(N) self-energy with a dressed auxiliary line" begin
        @dims N
        @indices i::SU(N)
        @qfields ψ::Boson χ::RealBoson
        ψψ = bar(ψ[i]) * ψ[i]
        S = keldysh_action(
            im * bar(ψ[i]) * partial(ψ[i], :t) - ε * ψψ - (g / sqrt(N)) * χ * ψψ + χ^2 / 2;
            jump_ops=[ψ[i] => κ, bar(ψ[i]) => P],
        )
        Γ = twopi_action(S, 2)
        W = dyson_resum(χ, self_energy(Γ, χ), single_mode)
        Σ = substitute(self_energy(Γ, ψ), χ => W)[Retarded]
        params = (ε=1.0, κ=1.0, P=0.3, g=0.8, N=10)
        ωs = range(-20, 20; length=801)
        value = integrate(Σ, Domain(Quadrature(ωs)); at=(q=0.4,), params)
        # Π by hand: Πᴿ = 0 for one level, and Πᴷ is a Lorentzian of half width κ - P
        F = 1.3 / 0.7
        G_R(ω) = 1 / (ω - 1 + 0.35im)
        Π_K(ω) = 0.8^2 * im / 2 * (1 - F^2) * 2 * 0.7 / (ω^2 + 0.7^2)
        @test value ≈
            im / 2 * 0.8^2 / 10 * step(ωs) / 2π *
              sum(G_R(0.4 - ω) * Π_K(ω) + F * 2im * imag(G_R(0.4 - ω)) for ω in ωs) rtol =
            1e-4
        unresolved = substitute(self_energy(Γ, ψ), χ => dyson_resum(χ, self_energy(Γ, χ)))
        @test_throws ArgumentError integrate(
            unresolved[Retarded], Domain(Quadrature(ωs)); at=(q=0.4,), params
        )
    end

    @testset "A grid of external points" begin
        @qfields χ::RealBoson
        S = keldysh_action(
            kinetic(a) + χ^2 / 2 - bar(partial(a, :x)) * partial(a, :x) / 2 -
            g * χ * bar(a) * a;
            jump_ops=[a => κ, bar(a) => P],
        )
        params = (ε=1.0, κ=0.9, P=0.2, g=0.8)
        ks, ωs = range(-2, 2; length=21), range(-6, 6; length=61)
        D = Domain(MomentumGrid(ks), Quadrature(ωs))
        external = (range(-1, 1; length=11), range(-0.4, 0.4; length=5))
        for target in (χ, a), component in (Retarded, Keldysh)
            Σ = self_energy(S, 2; target)[component]
            pointwise = [
                integrate(Σ, D; at=(q=(ω, k),), params) for
                ω in external[1], k in external[2]
            ]
            @test integrate(Σ, D; at=(q=external,), params) ≈ pointwise
        end
        # Above the size where the FFTW extension takes over from the direct sum
        x, y = rand(ComplexF64, 40, 7), rand(ComplexF64, 90, 19)
        direct = invoke(KC.valid_convolution, NTuple{2,AbstractMatrix{ComplexF64}}, x, y)
        @test KC.valid_convolution(x, y) ≈ direct
    end

    @testset "A self-energy insertion has no two-time block" begin
        S = keldysh_action(-(g / 24) * φ^4)
        grid = ContourGrid(KeldyshContour(); nt=4, dt=0.3)
        @test_throws ArgumentError compile(self_energy(S, 2), grid)
        @test compile(self_energy(S, 2; skeleton=true), grid) isa
            KC.CompiledContourSelfEnergy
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

    @testset "Loop momenta of derivative vertices" begin
        @qfields ψ::Boson χ::RealBoson
        @params g κ P
        current = (im // 2) * (bar(partial(ψ, :x)) * ψ - bar(ψ) * partial(ψ, :x))
        S = keldysh_action(
            im * bar(ψ) * partial(ψ, :t) - (1//2) * bar(partial(ψ, :x)) * partial(ψ, :x) +
            (1//2) * χ^2 +
            g * χ * current;
            jump_ops=[ψ => κ, bar(ψ) => P, partial(ψ, :x) => κ],
        )
        params = (g=1e-4, κ=1.0, P=0.4)
        at = (q=(0.5, 0.7),)
        D = Domain(
            MomentumGrid(range(-6, 6; length=25)), Quadrature(range(-20, 20; length=101))
        )
        Σ = self_energy(S, 2; target=ψ)
        value = integrate(Σ[Retarded], D; at, params)
        @test !iszero(value)

        # Each way to the same diagrams keeps the momentum factors on the right lines.
        Γ = twopi_action(S, 2)
        @test integrate(self_energy(Γ, ψ)[Retarded], D; at, params) ≈ value
        inner = Domain(MomentumGrid(range(-6, 6; length=7)), Residues())
        W = dyson_resum(χ, self_energy(S, 2; target=χ), inner)
        resummed = substitute(Σ, χ => W)
        @test integrate(resummed[Retarded], D; at, params) ≈ value rtol = 1e-6
        @test KC.change_basis(KC.change_basis(Σ, KC.ContourPM()), KC.SymmetricRAK()) == Σ

        # G = G₀ + G₀ Σ G₀
        G = KC.dyson_expand(dyson_resum(ψ, Σ); max_order=1)[Retarded]
        line = Propagator(ψ, bar(ψ))
        G₀ = KC.line_value(free_propagator(S), line, Retarded(), at.q..., params)
        lines = (ψ => free_propagator(S), χ => free_propagator(S))
        @test integrate(G, D; at, lines, params) - G₀ ≈ G₀^2 * value rtol = 1e-4

        @test_throws "derivatives" KC.expand_skeleton(
            self_energy(S, 2; target=ψ, skeleton=true), Σ; max_order=4
        )
        @test_throws "derivatives" KC.vary(Σ, ψ)
    end

    @testset "A resummed line keeps the printed loop momenta" begin
        @dims N
        @params g m μ κ P Γd
        @indices i::SU(N)
        @qfields ψ::Boson χ::RealBoson
        L =
            im * bar(ψ[i]) * partial(ψ[i], :t) -
            (1 / (2m)) * bar(partial(ψ[i], :x)) * partial(ψ[i], :x) + μ * bar(ψ[i]) * ψ[i]
        S = keldysh_action(
            L - (g / sqrt(N)) * χ * bar(ψ[i]) * ψ[i] + (1//2) * χ^2;
            jump_ops=[ψ[i] => κ, bar(ψ[i]) => P, partial(ψ[i], :x) => Γd],
        )
        Γ = twopi_action(S, 2)
        grid = MomentumGrid(range(-4, 4; length=5))
        W = dyson_resum(χ, self_energy(Γ, χ), Domain(grid, Residues()))
        Σ = substitute(self_energy(Γ, ψ), χ => W)
        value = integrate(
            Σ[Retarded],
            Domain(grid, Quadrature(range(-10, 10; length=21)));
            at=(q=(0.5, 1.0),),
            params=(g=1.0, m=1.0, N=10, μ=-1.0, κ=1.0, P=0.7, Γd=1.0),
        )
        # Printed formula summed by hand on this grid, which is too coarse to be converged
        @test value ≈ 0.12372719674 - 0.08969388556im rtol = 1e-9
    end

    @testset "Adaptive momentum integral and interpolated line" begin
        @qfields ψ::Boson χ::RealBoson
        @params g κ P
        S = keldysh_action(
            im * bar(ψ) * partial(ψ, :t) - (1//2) * bar(partial(ψ, :x)) * partial(ψ, :x) -
            g * χ * bar(ψ) * ψ + (1//2) * χ^2;
            jump_ops=[ψ => κ, bar(ψ) => P, partial(ψ, :x) => κ],
        )
        Π = self_energy(S, 2; target=χ)[Retarded]
        at, params = (q=(0.5, 1.0),), (g=1.0, κ=1.0, P=0.4)
        at_momentum(k) = Domain(MomentumGrid([(k,)], [1.0]), Residues())
        f = compile(Π, at_momentum(0.0); params)
        adaptive, _ = quadgk(k -> integrate(f, at_momentum(k); at), -Inf, Inf; rtol=1e-8)
        fine = Domain(MomentumGrid(range(-40, 40; length=1601)), Residues())
        @test adaptive ≈ integrate(Π, fine; at, params) rtol = 1e-5

        Σ = self_energy(keldysh_action(kinetic(a) - (U // 2) * bar(a)^2 * a^2), 1)[Retarded]
        ωs = range(-6, 6; length=61)
        G_K = cubic_interp(ωs, -2im .* exp.(-ωs .^ 2))
        zero_line(ω, k) = 0.0im
        table = (R=zero_line, A=zero_line, K=G_K)
        nodes = Quadrature(range(-6, 6; length=201))
        value = integrate(
            Σ, Domain(nodes); at=(q=0.0,), lines=(a => table), params=(U=0.3,)
        )
        @test value ≈ 0.3 / sqrt(π) rtol = 1e-5
        ks = range(-1, 1; length=5)
        G_K = cubic_interp((ωs, ks), [-2im * exp(-ω^2) for ω in ωs, _ in ks])
        table = (R=zero_line, A=zero_line, K=G_K)
        plane = Domain(MomentumGrid(ks), nodes)
        value = integrate(Σ, plane; at=(q=(0.0, 0.0),), lines=(a => table), params=(U=0.3,))
        @test value ≈ 0.3 / sqrt(π) * 2 / 2π rtol = 1e-5
        @test_throws "complex frequency" KC.table_value(G_K, 0.1im, 0.0)
    end
end
