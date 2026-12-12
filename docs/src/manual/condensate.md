# Symmetry breaking and condensates

Symmetry-broken phases with a non-zero spacetime-uniform classical condensate
``\langle \psi \rangle = \varphi_0 \neq 0`` are handled by shifting one or more bosonic
quantum fields around a classical c-number background on the Schwinger--Keldysh contour:

```math
\psi_c(x) \to \varphi_c + \delta\psi_c(x), \qquad
\psi_q(x) \to \varphi_q + \delta\psi_q(x).
```

In `KeldyshContraction.jl`'s classical/quantum Keldysh rotation
``\psi_c = (\psi_+ + \psi_-)/\sqrt{2}``, ``\psi_q = (\psi_+ - \psi_-)/\sqrt{2}``, a
physical condensate ``\langle \psi_+ \rangle = \langle \psi_- \rangle = \varphi_0``
corresponds to ``\varphi_c = \sqrt{2}\,\varphi_0`` and ``\varphi_q = 0``. Retaining
``\varphi_q`` symbolically before setting ``\varphi_q = 0`` enables exact functional
differentiation ``\delta / \delta \varphi_q`` for the one-point condensate equation of motion.

Classical background fields are represented by [`KeldyshContraction.BackgroundField`](@ref) atoms
and exact polynomials [`KeldyshContraction.BackgroundPolynomial`](@ref) (`<: Number`). Because
background polynomials are spacetime-uniform and commute with all fluctuation fields, they are
not contracted by Wick's theorem, leave derivative fields (`partial`) unshifted, and flow
directly through `QMul`, `QAdd`, `InteractionLagrangian`,
[`KeldyshContraction.ShiftedInteractionLagrangian`](@ref), `TwoPIEffectiveAction`, and
`SelfEnergy`. Shifting a fermionic field by a commuting c-number background is rejected with an
`ArgumentError`.

## Background fields and calculus

```@docs
KeldyshContraction.BackgroundField
KeldyshContraction.BackgroundPolynomial
KeldyshContraction.differentiate_background
KeldyshContraction.set_quantum_background_zero
KeldyshContraction.substitute_background
```

## Field shifting and fluctuation sectors

`shift_field` substitutes `ψ → φ + δψ` into a field expression or interaction Lagrangian and
collects like fluctuation monomials into ``L_0(\varphi) + L_1(\varphi, \delta\psi) +
L_2(\varphi, \delta\psi) + L_3(\varphi, \delta\psi) + \cdots``.

For a complex bosonic ``|\psi|^4`` interaction on the Keldysh contour:

- `classical_lagrangian` extracts ``L_0(\varphi)``, whose variation gives the Gross--Pitaevskii
  tree-level term.
- `fluctuation_sector(L_shifted, 2; physical_background=true)` extracts the Bogoliubov normal
  and anomalous quadratic terms.
- `fluctuation_sector(L_shifted, 3; physical_background=true)` extracts the Beliaev--Landau
  cubic interaction ``L_3``, which can be passed directly to `TwoPIEffectiveAction` and
  `SelfEnergy` to obtain the ``|\varphi|^2``-dependent 2-loop Beliaev--Landau self-energy.
- `fluctuation_sector(L_shifted, 4; physical_background=true)` recovers the quartic fluctuation
  interaction generating the standard 2-loop sunset self-energy.

Note that `TwoPIEffectiveAction` on a `ShiftedInteractionLagrangian` uses the package's
oriented normal-propagator (`ψ bar(ψ)`) contraction space (Popov / normal-propagator 2PI
approximation), while `one_point_eom(L_shifted, var)` retains both normal ``G^K(x,x)`` and
anomalous ``F^K(x,x)`` equal-time tadpoles.

```@docs
KeldyshContraction.ShiftedInteractionLagrangian
KeldyshContraction.shift_field
KeldyshContraction.classical_lagrangian
KeldyshContraction.fluctuation_sector
```

## One-point condensate equations of motion

Retaining the quantum background component ``\varphi_q`` during `shift_field` allows exact
functional differentiation ``\delta / \delta \varphi_q`` (or ``\delta / \delta \bar\varphi_q``)
at ``\varphi_q = 0``:

- On a shifted Lagrangian, `one_point_eom` yields both the tree-level classical equation of
  motion (Gross--Pitaevskii / ``\lambda \varphi^3 / 6``) and the one-loop Wick-contracted
  equal-time tadpoles (Hartree--Fock--Popov normal density ``G^K(x,x)`` and anomalous pairing
  ``F^K(x,x)``, or the fermionic scalar condensate ``\langle \bar\psi \psi \rangle`` in a
  Yukawa theory).
- On a `TwoPIEffectiveAction`, `one_point_eom` differentiates the 2PI vacuum functional
  ``\delta \Gamma_2[\varphi, G] / \delta \varphi_q |_{\varphi_q = 0}`` and projects internal
  propagator lines onto the physical Keldysh manifold, producing the higher-loop condensate
  damping and collision source terms coupled to `SelfEnergy(Γ2, target)`.

```@docs
KeldyshContraction.TadpoleKind
KeldyshContraction.TadpoleTerm
KeldyshContraction.OnePointEOM
KeldyshContraction.TwoPIOnePointEOM
KeldyshContraction.one_point_eom
KeldyshContraction.tree_level_eom
KeldyshContraction.tadpole_terms
KeldyshContraction.twopi_eom_terms
```
