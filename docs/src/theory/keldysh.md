```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Schwinger–Keldysh field theory](@id keldysh-theory)

Nonequilibrium expectation values are generated on the closed real-time contour by doubling every
physical field into forward (``+``) and backward (``-``) branches,
``\psi_+(x)`` and ``\psi_-(x)`` [Schwinger1961, Keldysh1965, Kamenev2011](@cite). Unitary
Hamiltonian evolution enters as the difference ``S_+ - S_-``, while Markovian Lindblad jump
operators couple the two branches through dissipative vertices [Sieberer2016, Thompson2023](@cite).
Throughout this documentation, equations use ``\hbar = 1``.

## Bosonic RAK rotation

For bosons, rotating the contour fields to classical (``c``) and quantum (``q``) components gives

```math
\psi_c = \frac{\psi_+ + \psi_-}{\sqrt{2}},
\qquad
\psi_q = \frac{\psi_+ - \psi_-}{\sqrt{2}},
```

with the identical transformation for barred fields ``\bar\psi_c, \bar\psi_q``. The two-point
Green function ``\hat G_B(x_1, x_2) = -i\langle \Psi(x_1)\bar\Psi(x_2)\rangle`` and self-energy
``\hat\Sigma_B`` take the Retarded–Advanced–Keldysh (RAK) block form [Kamenev2011](@cite)

```math
\hat G_B =
\begin{pmatrix}
G^K & G^R \\
G^A & 0
\end{pmatrix},
\qquad
\hat\Sigma_B =
\begin{pmatrix}
0 & \Sigma^A \\
\Sigma^R & \Sigma^K
\end{pmatrix}.
```

Normalization of the partition function (``Z = 1``) enforces the vanishing quantum–quantum entry
``G_{qq} = 0`` and the causality condition ``\Sigma_{cc} = 0`` on the physical manifold.

## Fermionic Larkin–Ovchinnikov rotation

For fermions, unbarred and barred Grassmann fields are independent variables and use the
asymmetric Larkin–Ovchinnikov rotation [LarkinOvchinnikov1975, Kamenev2011](@cite)

```math
\psi_1 = \frac{\psi_+ + \psi_-}{\sqrt{2}},
\qquad
\psi_2 = \frac{\psi_+ - \psi_-}{\sqrt{2}},
\qquad
\bar\psi_1 = \frac{\bar\psi_+ - \bar\psi_-}{\sqrt{2}},
\qquad
\bar\psi_2 = \frac{\bar\psi_+ + \bar\psi_-}{\sqrt{2}}.
```

With the unbarred index on the row and the barred index on the column, both the Green function
and the self-energy are upper triangular,

```math
\hat G_F =
\begin{pmatrix}
G^R & G^K \\
0 & G^A
\end{pmatrix},
\qquad
\hat\Sigma_F =
\begin{pmatrix}
\Sigma^R & \Sigma^K \\
0 & \Sigma^A
\end{pmatrix}.
```

Triangularity is preserved under the Dyson product ``\hat G_0 \circ \hat\Sigma \circ \hat G_0``.
Fermionic products obey Grassmann antisymmetry ``AB = -BA`` and nilpotency ``A^2 = 0``, so every
Wick pairing carries the permutation parity of the Grassmann contraction sequence.

## Self-conjugate fields

Real bosonic scalars (such as phonons or order-parameter fluctuations) and Majorana fermions are
self-conjugate, satisfying ``\bar\phi = \phi``. They use the same RAK or Larkin–Ovchinnikov
rotations, except any two fields of the same self-conjugate family can contract directly with
standard real-field symmetry factors and Grassmann exchange signs.

## Spectral and statistical parametrization

The retarded and advanced components determine the spectral function independently of particle
statistics,

```math
A = i\left(G^R - G^A\right).
```

The Keldysh component is parametrized in terms of the Hermitian distribution function ``F`` by

```math
G^K = G^R \circ F - F \circ G^A,
```

where ``\circ`` denotes space-time convolution. In the spatially homogeneous, zeroth-gradient
limit this reduces to ``G^K = -iFA``. Particle statistics enters the occupation map through the
sign ``\sigma_B = +1`` for bosons and ``\sigma_F = -1`` for fermions:

```math
F_B = 1 + 2n_B,
\qquad
F_F = 1 - 2n_F.
```

For building fields, interactions, and propagators in code, see
[Fields and interactions](@ref fields-and-actions-manual) and
[Propagators and self-energy](@ref propagators-manual).
