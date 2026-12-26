# Matsubara contour and diagram visualization

## Three-branch Schwinger-Keldysh-Matsubara contour

When initial correlations at finite initial time ``t_0`` are retained, the two-branch
Schwinger-Keldysh contour is extended by a vertical imaginary-time Matsubara leg
``[t_0, t_0 - i\beta]`` to form the three-branch Konstantinov-Perel contour
``\mathcal{C} = \mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``.

`KeldyshContraction.ContourBranch` enumerates the three branches, and
`KeldyshContraction.MatsubaraKeldyshBlock` stores the retarded (`R`), advanced (`A`),
lesser (`<`), greater (`>`), Matsubara (`M`), right-mixing (`⌉`), and left-mixing (`⌈`)
components of a two-point contour function. Following Stefanucci and van Leeuwen, the
Matsubara component is normalized as ``A^M(\tau, \tau') = -i A(t_0 - i\tau, t_0 - i\tau')``
(purely real for a free equilibrium mode), so that ``C^M = A^M \star_M B^M`` carries unit
prefactor while the initial-correlation vertical-leg contribution in ``C^<`` and ``C^>``
carries the explicit factor ``-i``.

```@docs
KeldyshContraction.ContourBranch
KeldyshContraction.MatsubaraKeldyshBlock
KeldyshContraction.lesser_component
KeldyshContraction.greater_component
KeldyshContraction.matsubara_component
KeldyshContraction.right_mixing_component
KeldyshContraction.left_mixing_component
KeldyshContraction.branch_component
KeldyshContraction.keldysh_matrix
```

### Generalized Langreth rules and KMS boundary conditions

`KeldyshContraction.langreth_product` and `KeldyshContraction.langreth_convolution`
evaluate the exact three-branch Langreth rules for symbolic expressions, scalars, or
discretized matrices, including the vertical-leg initial-correlation contribution
``-i \int_0^\beta d\tau\, A^\rceil(t, \tau) B^\lceil(\tau, t')``. Taking the
``t_0 \to -\infty`` limit with `KeldyshContraction.asymptotic_keldysh_block` sets the
mixing components to zero and recovers the standard two-branch Keldysh Langreth rules.

`KeldyshContraction.kms_statistics_sign` and `KeldyshContraction.check_kms_boundary`
verify the Kubo-Martin-Schwinger periodicity and mixing boundary conditions for both
bosonic (``\xi = +1``) and fermionic (``\xi = -1``) propagators.

```@docs
KeldyshContraction.langreth_product
KeldyshContraction.langreth_convolution
KeldyshContraction.asymptotic_keldysh_block
KeldyshContraction.kms_statistics_sign
KeldyshContraction.check_kms_boundary
```

## Feynman diagram visualization

`KeldyshContraction.to_tikz`, `KeldyshContraction.to_dot`, and `KeldyshContraction.to_svg`
export contractions, edges, diagrams, topology groups, dressed propagators, self-energies,
and 2PI effective actions to `tikz-feynman` LaTeX, Graphviz DOT, and zero-dependency
standalone SVG strings.

```@docs
KeldyshContraction.to_tikz
KeldyshContraction.to_dot
KeldyshContraction.to_svg
```
