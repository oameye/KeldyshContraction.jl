using Test
using KeldyshContraction
using KeldyshContraction: ExactScalar, PropagatorMatrix, coeff, sector, shift, terms

const KC = KeldyshContraction

@testset "Free propagator" begin
    @qfields a::Boson b::Boson c::Fermion φ::RealBoson h::KC.MSRJField
    @params ε::Real U::Real κ::Real P::Real γ::Real J::Real β::Real m::Real r::Real T::Real
    @params ω::Real k::Real η::Real
    @cfields α
    kinetic(f) = im * bar(f) * partial(f, :t)
    entry(G, x, y, component) = ExactScalar(G[Propagator(x, y)][component])

    @testset "R, A and K entries follow from S₀" begin
        S = keldysh_action(kinetic(a) - ε * bar(a) * a; jump_ops=[a => κ, bar(a) => P])
        G₀ = free_propagator(S)
        damping = im * (κ - P) / 2
        @test entry(G₀, a, bar(a), Retarded()) == 1 / (ω - ε + damping)
        @test entry(G₀, a, bar(a), Advanced()) == 1 / (ω - ε - damping)
        @test entry(G₀, a, bar(a), Keldysh()) ==
            -im * (κ + P) / ((ω - ε + damping) * (ω - ε - damping))
        # Gᴷ in AsymmetricRAK is half of Gᴷ in SymmetricRAK
        G_asym = free_propagator(change_basis(S, KC.AsymmetricRAK()))
        @test 2 * entry(G_asym, a, bar(a), Keldysh()) == entry(G₀, a, bar(a), Keldysh())

        S_f = keldysh_action(kinetic(c) - ε * bar(c) * c; jump_ops=[c => κ, bar(c) => P])
        G_f = free_propagator(S_f)
        damping = im * (κ + P) / 2
        @test entry(G_f, c, bar(c), Retarded()) == 1 / (ω - ε + damping)
        @test entry(G_f, c, bar(c), Keldysh()) ==
            -im * (κ - P) / ((ω - ε + damping) * (ω - ε - damping))

        # MSRJ: Gᴷ = -iC with C = 2T / (ω² + r²)
        G_h = free_propagator(KC.msrj_action(-r * h, 2T; field=h))
        @test entry(G_h, h, h, Retarded()) == 1 / (r - im * ω)
        @test entry(G_h, h, h, Keldysh()) == -2im * T / (ω^2 + r^2)
    end

    @testset "Equilibrium distribution" begin
        S = keldysh_action(partial(φ, :t)^2 / 2 - partial(φ, :x)^2 / 2 - m^2 * φ^2 / 2)
        @test_throws ArgumentError entry(free_propagator(S), φ, φ, Keldysh())
        G₀ = free_propagator(S; distribution=thermal(β; μ=0))
        @test entry(G₀, φ, φ, Retarded()) == 1 / (ω^2 - k^2 - m^2)
        # The undamped line keeps the i0⁺ of its δ function
        @test KC.ExactScalars.depends_on(entry(G₀, φ, φ, Keldysh()), η)

        lossy = keldysh_action(kinetic(a); jump_ops=[a => κ])
        G_lossy = free_propagator(lossy; distribution=thermal(β; μ=0))
        @test_throws ArgumentError entry(G_lossy, a, bar(a), Keldysh())
    end

    @testset "Bogoliubov matrix around a condensate" begin
        H = ε * bar(a) * a + (U // 2) * bar(a)^2 * a^2
        S = keldysh_action(kinetic(a) - H; jump_ops=[a^2 => γ])
        inverse = matrix(free_propagator(sector(shift(S, a => α), 2)), Retarded())
        α₀ = KC.param_var(:α)
        ᾱ₀ = KC.param_var(KC.background_name(α, KC.Orientation.Barred))
        @test inverse[1, 1] == ω - ε - 2U * α₀ * ᾱ₀ + 2im * γ * α₀ * ᾱ₀
        @test inverse[1, 2] == -(U - im * γ) * α₀^2
        @test inverse[2, 1] == -(U + im * γ) * ᾱ₀^2
        @test inverse[2, 2] == -ω - ε - 2U * α₀ * ᾱ₀ - 2im * γ * α₀ * ᾱ₀
    end

    @testset "A coupling as a vertex equals the same coupling in S₀" begin
        hopping = -J * (bar(a) * b + bar(b) * a)
        jump_ops = [b => κ]
        S_vertex = keldysh_action(kinetic(a) + kinetic(b); interaction=hopping, jump_ops)
        exact = free_propagator(keldysh_action(kinetic(a) + kinetic(b) + hopping; jump_ops))
        G₀ = free_propagator(S_vertex)
        Σ = self_energy(S_vertex, 2; target=a)
        Σ_R = substitute(Σ[Retarded], G₀)
        @test Σ_R == J^2 / (ω + im * κ / 2)
        G_R = entry(exact, a, bar(a), Retarded())
        G_A = entry(exact, a, bar(a), Advanced())
        @test G_R == 1 / (ω - Σ_R)
        @test entry(exact, a, bar(a), Keldysh()) == G_R * substitute(Σ[Keldysh], G₀) * G_A
        @test_throws ArgumentError substitute(Σ, G₀)
    end
end

@testset "Equal-time lines are exact" begin
    @qfields a::Boson
    @params U::Real γ::Real
    S = keldysh_action(
        im * bar(a) * partial(a, :t) - (U // 2) * bar(a)^2 * a^2; jump_ops=[a^2 => γ]
    )
    Σ = self_energy(S, 1)[Retarded]
    # Σᴿ = iγ + (γ + iU) G₀ᴷ: zero loss rate in vacuum, where ∫Gᴷ = -i
    @test Set(t.weight for t in terms(Σ)) ==
        Set(KC.WeightExpr.(KC.Coeff[im * γ, γ + im * U]))
    @test substitute(Σ, U => 0) == coeff(Σ, γ) * γ
    @test iszero(substitute(Σ, U => 0, γ => 0))
    @test occursin("im*γ\n", KC.render(Σ, KC.Plain) * "\n")

    # The commutator at one point is δ(0) = ∫_l 1 for a field with a position
    Σ_x = self_energy(lindblad_action(a^2 => γ), 1)[Retarded]
    @test occursin("im*γ * 1(l1)", KC.render(Σ_x, KC.Plain))

    # The exact lines survive a change of basis
    S_loss = lindblad_action(a^2 => γ)
    asymmetric = KC.AsymmetricRAK()
    for order in 1:2
        @test change_basis(self_energy(S_loss, order), asymmetric) ==
            self_energy(change_basis(S_loss, asymmetric), order)
    end
    line(::Keldysh, _, _) = -1.6im
    line(::Retarded, _, _) = -0.5im
    line(::Advanced, _, _) = 0.5im
    value(Σ) = KC.evaluate(Σ, [0.0, 0.0]; G=line, params=(γ=1.0,))
    rotated_back = change_basis(
        change_basis(self_energy(S_loss, 1), KC.ContourPM()), KC.SymmetricRAK()
    )
    @test value(rotated_back[Retarded]).R ≈ value(Σ_x).R ≈ -0.6im
end
