# # [Real ϕ⁴ sunset kinetics and O(N) thermalization](@id phi4-thermalization-example)
#
# Real scalar ``\phi^4`` theory and its ``O(N)`` generalization are the canonical
# benchmark for nonequilibrium 2PI field theory and thermalization
# [Berges2004, Kamenev2011](@cite). At leading order in ``1/N``, only the local Hartree
# tadpole survives and the system cannot thermalize; genuine ``2 \leftrightarrow 2``
# scattering enters at next-to-leading order via the two-loop sunset diagram.
#
# Here we construct the self-conjugate real scalar action on the Schwinger–Keldysh
# contour, verify two-loop 2PI skeleton parity, compile the sunset collision kernel, and
# reproduce the ``O(N)`` leading-order vs next-to-leading-order separation.

using KeldyshContraction
import KeldyshContraction as KC

# ## Real scalar ϕ⁴ Keldysh action
#
# Declare a self-conjugate real bosonic field (``\bar\phi = \phi``) with `real_field`.
# Rotating ``-\frac{\lambda}{4!}(\phi_+^4 - \phi_-^4)`` using
# ``\phi_\pm = (\phi_c \pm \phi_q)/\sqrt{2}`` yields
# ``-\frac{\lambda}{12}(\phi_c^3 \phi_q + \phi_c \phi_q^3)``:

ϕ = KC.real_field(:ϕ, Boson)
c, q = ϕ[Classical], ϕ[Quantum]
@assert bar(c) == c && bar(q) == q

L = InteractionLagrangian(-(1 // 12) * (c^3 * q + c * q^3), :λ)

# ## 1-loop tadpole and 2-loop sunset from 2PI
#
# At first order (`O = 1, E = 2`) the 2PI vacuum diagram is the figure-eight; its
# functional derivative yields the real-scalar tadpole mass shift:

Γ2_1 = TwoPIEffectiveAction(L, Val(1), Val(2))
Σ1_2pi = SelfEnergy(Γ2_1)
Σ1_1pi = KC.skeleton_self_energy(DressedPropagator(L, Val(1), Val(3)))
(
    retarded_match=KC.component(Σ1_2pi, :retarded) == KC.component(Σ1_1pi, :retarded),
    retarded=KC.component(Σ1_2pi, :retarded),
)

# At second order (`O = 2, E = 4`) the 2PI vacuum diagram is the basketball; cutting one
# propagator line produces the two-loop sunset self-energy, matching the 1PI skeleton
# diagram by diagram across all Keldysh components:

Γ2_2 = TwoPIEffectiveAction(L, Val(2), Val(4))
Σ2_2pi = SelfEnergy(Γ2_2)
G2 = DressedPropagator(L, Val(2), Val(5))
Σ2_1pi = KC.skeleton_self_energy(G2)
Σ2_2pi == Σ2_1pi

# ## Sunset collision kernel and moment projections
#
# Compiling the two-loop propagator directly produces the canonical strict-quasiparticle
# collision kernel (retaining both on-shell energy-conserving ``2 \leftrightarrow 2``
# scattering and off-shell principal-value sectors):

C2 = collision_kernel(G2)
num_proj = KC.project(C2, KC.NumberMoment())
eng_proj = KC.project(C2, KC.EnergyMoment())
(kernel_sectors=length(C2), number_moment=typeof(num_proj), energy_moment=typeof(eng_proj))

# ## O(N) large-N expansion: LO tadpole vs NLO thermalization
#
# In the ``O(N)`` model with standard ``\lambda / N`` coupling normalization
# (`coupling_power = -1`), contracting internal indices with `ONModel` and filtering by
# powers of ``1/N`` reproduces the foundational result of [Berges2004](@cite):
#
# - At leading order (``\mathcal{O}(N^0)``, `max_subleading = 0`), the one-loop Hartree
#   tadpole survives while the two-loop sunset is suppressed.
# - The two-loop sunset responsible for scattering and thermalization enters at
#   next-to-leading order (``\mathcal{O}(N^{-1})``, `max_subleading = 1`).

on_model = KC.ONModel(:N; coupling_power=-1)
iΣ1 = KC.contract_indices(SelfEnergy(L, Val(1), Val(3)), on_model)
iΣ2 = KC.contract_indices(Σ2_2pi, on_model)

lo_Σ1 = KC.filter_large_n(iΣ1; max_subleading=0)
nlo_Σ2 = KC.filter_large_n(iΣ2; max_subleading=1)
(
    one_loop_LO_retarded=length(KC.component(lo_Σ1, :retarded)),
    two_loop_NLO_retarded=length(KC.component(nlo_Σ2, :retarded)),
    two_loop_NLO_keldysh=length(KC.component(nlo_Σ2, :keldysh)),
)
