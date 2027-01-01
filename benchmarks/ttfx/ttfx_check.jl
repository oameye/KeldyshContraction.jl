# First-use workload for the TTFX pull-request check (`julia-actions/julia-ttfx-check`).
# Runs after `using KeldyshContraction` and covers the core public user paths:
# field/parameter declarations, Keldysh and Lindblad actions, 1- and 2-loop skeleton
# self-energy, 2PI effective action and functional derivative, collision kernel,
# WignerJet Moyal star product, Konstantinov-Perel contour Langreth convolution,
# and LaTeX/SVG rendering.

using KeldyshContraction
using KeldyshContraction:
    G, KonstantinovPerelContour, langreth_convolution_slice, moyal_star, thermal_propagator

let
    @qfields ϕ::RealBoson ψ::Boson
    @params λ::Real γ::Real

    S = keldysh_action(-(λ / 24) * ϕ^4)
    Σ = self_energy(S, 1:2; skeleton=true)
    Γ = twopi_action(S, 2)
    δ(Γ, G(ϕ))

    S_loss = lindblad_action(ψ^2 => γ)
    KeldyshContraction.kinetic_kernel(S_loss, 1)

    j1 = WignerJet(2.0 + 0.1im, (0.3, -0.2), (0.4, 0.1))
    j2 = WignerJet(1.5 - 0.2im, (-0.1, 0.5), (0.2, -0.3))
    moyal_star(j1, j2; order=Val(1))

    grid = ContourGrid(KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=7)
    G_f = thermal_propagator(grid, Fermion; energy=0.8)
    langreth_convolution_slice(G_f, G_f, grid, 6; order=4)

    render(Σ, LaTeX)
    render(Σ, SVG)
end
