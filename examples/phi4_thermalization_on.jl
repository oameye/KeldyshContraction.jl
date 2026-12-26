# # [Real ϕ⁴ sunset kinetics and O(N) thermalization](@id phi4-thermalization-example)
#
# Real scalar ``\phi^4`` theory and its ``O(N)`` vector generalization are the classic
# testing ground for nonequilibrium 2PI quantum field theory and thermalization
# [Berges2004, Kamenev2011](@cite). A central result of the large-``N`` expansion is that
# leading order (``\mathcal{O}(N^0)``) retains only the local Hartree tadpole, which shifts
# the effective mass without scattering particles and therefore cannot thermalize an
# out-of-equilibrium state. Genuine scattering and relaxation enter only at next-to-leading
# order (``\mathcal{O}(N^{-1})``) through the two-loop sunset diagram.
#
# In this example we construct the self-conjugate real scalar action on the
# Schwinger–Keldysh contour, derive the one-loop tadpole and two-loop sunset from
# `TwoPIEffectiveAction`, compile the sunset collision kernel, and reproduce the exact
# ``O(N)`` power counting that separates collisionless LO dynamics from thermalizing NLO
# dynamics.

using KeldyshContraction
import KeldyshContraction as KC

# ## Self-conjugate real ϕ⁴ Keldysh action
#
# Unlike a complex Schrödinger field, a real scalar obeys ``\bar\phi = \phi``, so every
# Wick pairing between two ``\phi`` fields is allowed. We declare a self-conjugate bosonic
# field with `real_field`:

ϕ = KC.real_field(:ϕ, Boson)
c, q = ϕ[Classical], ϕ[Quantum]
(bar(c) == c, bar(q) == q)

# Rotating the contour interaction ``-\frac{\lambda}{4!}(\phi_+^4 - \phi_-^4)`` via
# ``\phi_\pm = (\phi_c \pm \phi_q)/\sqrt{2}`` yields
# ``-\frac{\lambda}{12}(\phi_c^3 \phi_q + \phi_c \phi_q^3)``:

L = InteractionLagrangian(-(1 // 12) * (c^3 * q + c * q^3), :λ)

# ## One-loop tadpole and two-loop sunset from 2PI
#
# At first order (`O = 1` vertex, `E = 2` full propagator lines), the 2PI vacuum functional
# ``\Gamma_2[G]`` is the figure-eight diagram. Functional differentiation yields the local
# one-loop tadpole self-energy:

Γ2_1 = TwoPIEffectiveAction(L, Val(1), Val(2))
Σ1_2pi = SelfEnergy(Γ2_1)
Σ1_2pi

# Because the retarded component ``\Sigma_1^R \propto i\,G^K(y_1, y_1)`` is purely local in
# space-time, its Fourier transform is momentum- and frequency-independent: it renormalizes
# the mass squared without generating any collisional damping. Its retarded component
# matches the 1PI skeleton self-energy identically:

Σ1_1pi = KC.skeleton_self_energy(DressedPropagator(L, Val(1), Val(3)))
KC.component(Σ1_2pi, :retarded) == KC.component(Σ1_1pi, :retarded)

# Moving to two loops (`O = 2` vertices, `E = 4` lines), the 2PI vacuum functional is the
# basketball diagram. Cutting any internal line produces the nonlocal two-loop sunset
# self-energy:

Γ2_2 = TwoPIEffectiveAction(L, Val(2), Val(4))
Σ2_2pi = SelfEnergy(Γ2_2)
Σ2_2pi

# Across all Keldysh components, the 2PI functional derivative matches the 1PI skeleton
# self-energy diagram by diagram:

G2 = DressedPropagator(L, Val(2), Val(5))
Σ2_1pi = KC.skeleton_self_energy(G2)
Σ2_2pi == Σ2_1pi

# ## Two-loop sunset collision kernel
#
# Because the sunset self-energy is nonlocal in time, it acquires a nonzero spectral width
# and drives equilibration. Compiling `G2` directly with `collision_kernel` produces the
# canonical strict-quasiparticle sunset collision integral:

C2 = collision_kernel(G2)
C2

# Notice two physical features in the displayed kernel. First, alongside the on-shell
# energy-conserving ``\delta(\Delta E)`` sectors (including ``2 \leftrightarrow 2`` elastic
# scattering and the off-number ``1 \leftrightarrow 3`` channels permitted because a real
# scalar has no conserved U(1) charge), the compiler keeps the off-shell principal-value
# dispersive shifts explicitly. Second, conservation laws can be checked directly by
# projecting `C2` onto `NumberMoment()` or `EnergyMoment()` with `project`.
#
# ## O(N) large-N expansion: collisionless LO vs thermalizing NLO
#
# Now promote ``\phi`` to an ``N``-component ``O(N)`` vector with the standard ``\lambda/N``
# coupling normalization (`coupling_power = -1`) and contract internal flavor indices on
# both the one-loop tadpole and the two-loop sunset:

on_model = KC.ONModel(:N; coupling_power=-1)
iΣ1 = KC.contract_indices(SelfEnergy(L, Val(1), Val(3)), on_model)
iΣ2 = KC.contract_indices(Σ2_2pi, on_model);

# Inspect the retarded one-loop tadpole before and after `filter_large_n`:

KC.component(iΣ1, :retarded)

# The full one-loop tadpole carries the flavor factor ``(\frac{1}{3} + \frac{2}{3N})\delta_{ab}``:
# the ``\mathcal{O}(N^0)`` piece comes from the closed Hartree flavor loop (``N / N = 1``),
# while the ``\mathcal{O}(N^{-1})`` piece comes from the two Fock contractions where the
# loop index is tied to the external index. Filtering to leading order (`max_subleading = 0`)
# drops the ``1/N`` Fock correction and leaves the pure ``\mathcal{O}(N^0)`` Hartree mass
# shift:

lo_Σ1 = KC.filter_large_n(iΣ1; max_subleading=0)
KC.component(lo_Σ1, :retarded)

# Now compare the two-loop sunset `iΣ2`:

KC.component(iΣ2, :retarded)

# Every sunset diagram carries the flavor factor
# ``(\frac{1}{3N} + \frac{2}{3N^2})\delta_{ab}``: even its leading planar contraction has
# only one closed flavor loop against two ``\lambda/N`` vertices, placing it at
# ``\mathcal{O}(N^{-1})``. Applying `filter_large_n(iΣ2; max_subleading = 0)` keeps this
# NLO ``\mathcal{O}(N^{-1})`` sunset while discarding the ``\mathcal{O}(N^{-2})``
# non-planar piece:

nlo_sunset = KC.filter_large_n(iΣ2; max_subleading=0)
KC.component(nlo_sunset, :retarded)

# Together, `lo_Σ1` and `nlo_sunset` reproduce the hierarchy of [Berges2004](@cite): at
# ``\mathcal{O}(N^0)`` only the local Hartree tadpole survives, so the theory is
# collisionless; scattering and thermalization turn on at ``\mathcal{O}(N^{-1})`` with the
# planar sunset.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
