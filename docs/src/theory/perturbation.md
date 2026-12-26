```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Perturbation theory and 2PI](@id perturbation-theory)

Split the contour action into a Gaussian quadratic part and an interaction,
``S = S_0 + S_{\mathrm{int}}``. Expanding ``\exp(iS_{\mathrm{int}})`` and applying Wick's
theorem expresses correlators as sums of connected diagrams weighted by combinatorial symmetry
factors and fermionic permutation parity [Kamenev2011](@cite).

## Dyson equation and 1PI self-energy

Resumming one-particle-irreducible (1PI) two-point insertions yields the Dyson series

```math
\hat G = \hat G_0 + \hat G_0 \circ \hat\Sigma \circ \hat G_0 + \cdots,
\qquad
\hat G^{-1} = \hat G_0^{-1} - \hat\Sigma.
```

At fixed perturbative order ``O``, ``\hat\Sigma = \sum_{m=1}^{O}\hat\Sigma^{(m)}[G_0]`` is
obtained by amputating external propagator legs and discarding reducible two-point diagrams.
More generally, amputating all ``N \ge 2`` external legs of connected 1PI diagrams yields the
``N``-point effective vertex ``\Gamma^{(N)}`` (with ``\Gamma^{(2)} = -\Sigma`` at ``N = 2``).

When an interaction combines multiple physical processes, ``S_{\mathrm{int}} = g S_g + \gamma S_\gamma``,
each perturbative monomial (``g^2``, ``g\gamma``, ``\gamma^2``) defines an independent sector.

## Two-particle-irreducible (2PI) effective action

A conserving self-consistent approximation evaluates self-energy skeletons on the full propagator
``G`` by deriving ``\Sigma[G]`` from a common generating functional [Baym1962, Cornwall1974, Berges2004](@cite).
The 2PI effective action ``\Gamma[\varphi, G]`` has an interaction part ``\Gamma_2[\varphi, G]``
equal to the sum of all closed, connected, two-particle-irreducible vacuum skeleton diagrams
constructed from full propagators ``G``.

Crucially, ``\Gamma_2[G]`` is a functional of the **formal** full propagator matrix before
imposing physical causality identities (such as ``G_{qq} = 0``). Functional differentiation with
respect to the oriented propagator gives the self-energy,

```math
\Sigma_{ab}(x, x') = \eta_a\,\frac{\delta \Gamma_2[G]}{\delta G_{ba}(x', x)},
```

with ``\eta_B = +i`` for bosons and ``\eta_F = -i`` for fermions. Only after differentiation are
internal and external lines restricted to the physical Keldysh manifold: cutting a formal
``G_{qq}`` line is what generates the physical Keldysh self-energy ``\Sigma^K``.

A second functional derivative produces the 2PI Bethe–Salpeter four-point kernel,

```math
\Lambda^{(a,b)}_{r_1 c_1; r_2 c_2}(x_1, x_1'; x_2, x_2')
= \frac{\delta \Sigma^{(a)}_{r_1 c_1}(x_1, x_1')}{\delta G^{(b)}_{c_2 r_2}(x_2', x_2)}
= \eta_a \frac{\delta^2 \Gamma_2}{\delta G^{(b)}_{c_2 r_2}(x_2', x_2)\,\delta G^{(a)}_{c_1 r_1}(x_1', x_1)}.
```

## Nambu–Gor'kov anomalous propagators and symmetry breaking

When ``U(1)`` symmetry is broken, both a classical condensate ``\varphi`` and anomalous
pairings ``F = -i\langle \psi\psi\rangle``, ``\bar F = -i\langle \bar\psi\bar\psi\rangle`` can
appear [Berges2004](@cite).

Shifting a bosonic field around a uniform background on the Keldysh contour,

```math
\psi_c(x) \to \varphi_c + \delta\psi_c(x),
\qquad
\psi_q(x) \to \varphi_q + \delta\psi_q(x),
```

splits the interaction into classical (``L_0``), linear (``L_1``), quadratic Bogoliubov
(``L_2``), cubic Beliaev–Landau (``L_3``), and higher fluctuation sectors. Keeping ``\varphi_q``
symbolic until after differentiation yields the one-point condensate equation of motion,

```math
\left.\frac{\delta \Gamma[\varphi, G]}{\delta \bar\varphi_q}\right|_{\varphi_q = 0} = 0,
```

combining the Gross–Pitaevskii tree-level term, one-loop equal-time tadpoles, and higher-loop
2PI damping terms. In the doubled Nambu–Gor'kov basis ``(\psi, \bar\psi)^T``, differentiating
``\Gamma_2`` with respect to the normal and anomalous propagator blocks yields the ``2 \times 2``
Nambu self-energy matrix.

## Internal symmetries and large-N expansion

For fields carrying ``N`` internal flavor or spin components with diagonal propagators, each
diagram acquires an exact polynomial factor in ``N`` from contracting Kronecker deltas,
Levi–Civita tensors, or Pauli matrices. Rescaling the coupling as ``g \sim 1/N`` (or
``g \sim 1/\sqrt{N}`` for cubic mediator couplings) organizes diagrams by powers of ``1/N``,
separating leading-order (LO) bubbles and Hartree tadpoles from next-to-leading-order (NLO)
exchange and sunset contributions [Berges2004](@cite).

For the corresponding user workflows, see [Propagators and self-energy](@ref propagators-manual),
[2PI effective action and condensates](@ref twopi-and-condensates-manual), and
[Internal symmetries and large-N](@ref internal-indices-manual).
