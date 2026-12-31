# # [2PI effective action and BEC condensate](@id twopi-and-condensate-example)
#
# Conserving approximations for interacting quantum gases derive self-energies, four-point
# scattering kernels, and condensate equations of motion from a single generating
# functional, the two-particle-irreducible (2PI) effective action ``\Gamma_2[\varphi, G]``
# [Baym1962, Cornwall1974, Berges2004](@cite).
#
# In this example we follow a complex bosonic ``|\psi|^4`` gas from the symmetric normal
# phase into a Bose–Einstein condensate (BEC). Starting from the normal-phase 2PI
# self-energy and Bethe–Salpeter vertex, we turn on anomalous pairing for
# Hartree–Fock–Bogoliubov theory, shift the field around a condensate to obtain the
# Gross–Pitaevskii equation and Beliaev–Landau cubic fluctuation sector, and finish with a
# charge-2 auxiliary pair field.

using KeldyshContraction
using KeldyshContraction: AnomalousBlock, NormalBlock, component, sector, shift

# ## Normal-phase 2PI self-energy and Bethe–Salpeter kernel
#
# Start with a complex bosonic field ``\psi`` and its coherent contact action:

@qfields ψ::Boson
@params g

S = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2)

# At one-loop (`order = 1`, figure-eight) and two-loop (`order = 2`, basketball) orders,
# `twopi_action` constructs the closed vacuum functional ``\Gamma_2[G]``. Differentiating
# with `self_energy` and `bethe_salpeter` generates the conserving self-energy and
# four-point Bethe–Salpeter kernel directly:

Γ2_1 = twopi_action(S, 1)
Γ2_2 = twopi_action(S, 2)
Σ_2pi_1 = self_energy(Γ2_1, Propagator(ψ))
Λ_bs_1 = bethe_salpeter(Γ2_1, Propagator(ψ), Propagator(ψ))
(Σ_2pi_1, Λ_bs_1, length(Γ2_2))

# ## Anomalous pairing and Nambu–Gor'kov self-energy
#
# Below the condensation temperature, ``U(1)`` symmetry breaks spontaneously and anomalous
# pairings ``F = -i\langle\psi\psi\rangle`` and ``\bar F = -i\langle\bar\psi\bar\psi\rangle``
# become nonzero alongside the normal propagator ``G``. Passing `pairing=[(ψ, ψ)]` to
# `keldysh_action` allows those anomalous lines, and passing `(ψ, ψ)` to
# `self_energy` organizes the resulting functional derivatives into the ``2 \times 2``
# Hartree–Fock–Bogoliubov Nambu block:

S_paired = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2; pairing=[(ψ, ψ)])
Γ2_anom = twopi_action(S_paired, 1)
Σ_nambu = self_energy(Γ2_anom, (ψ, ψ))
Σ_nambu

# Inspecting the normal and anomalous channels via `component`:

(
    normal_diagrams=length(component(Σ_nambu, NormalBlock)),
    anomalous_diagrams=length(component(Σ_nambu, AnomalousBlock)),
    block_size=size(matrix(Σ_nambu)),
)

# ## Condensate shift, Gross–Pitaevskii equation, and Beliaev–Landau vertex
#
# To couple the macroscopic condensate ``\varphi`` explicitly to thermal and quantum
# fluctuations ``\delta\psi``, declare a uniform background `@cfields φ` and apply
# `shift(S, ψ => φ)`. Varying with respect to ``\bar\varphi_q`` at ``\varphi_q = 0`` via
# `one_point_eom` yields the tree-level Gross–Pitaevskii interaction term
# ``-\frac{g}{2}|\varphi_c|^2 \varphi_c``:

@cfields φ
S_shifted = shift(S_paired, ψ => φ)
eom = one_point_eom(S_shifted, φ)
eom

# Extracting the cubic fluctuation sector with `sector(S_shifted, 3)` isolates the
# condensate-induced Beliaev–Landau three-boson vertex ``\propto \varphi_c \delta\bar\psi^2 \delta\psi + \mathrm{h.c.}``.
# Fixing a real condensate gauge (``\varphi_q = 0``, ``\varphi_c = \bar\varphi_c = 1`` in
# units of ``\sqrt{n_0}``) lowers directly into the second-order 2PI Beliaev–Landau
# self-energy:

S_beliaev = substitute(
    sector(S_shifted, 3), φ[Quantum] => 0, φ[Classical] => 1, bar(φ[Classical]) => 1
)
Γ2_beliaev = twopi_action(S_beliaev, 2)
self_energy(Γ2_beliaev, Propagator(ψ))

# ## Auxiliary charge-2 pair fields
#
# When strong pairing correlations require resumming particle–particle ladders directly,
# declare a charge-2 Hubbard–Stratonovich field `χ::Boson(charge=2)` and differentiate the
# resulting ``G^2 D`` 2PI functional with respect to both ``\psi`` and ``\chi``:

@qfields ψ_p::Boson(charge=1) χ::Boson(charge=2)
@params h

S_cubic = keldysh_action(-im * h * (ψ_p^2 * bar(χ) + adjoint(ψ_p^2 * bar(χ))))
Γ2_cubic = twopi_action(S_cubic, 2)
(Σ_ψ=self_energy(Γ2_cubic, Propagator(ψ_p)), Σ_χ=self_energy(Γ2_cubic, Propagator(χ)))

# For a full worked application of this Hubbard–Stratonovich 2PI construction to
# dissipative hydrodynamics, see
# [Viscous hydrodynamics from correlated losses](@ref viscous-lossy-fluid-example).
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
