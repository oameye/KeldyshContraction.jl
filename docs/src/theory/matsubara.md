```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Matsubara–Keldysh contour](@id matsubara-theory)

When a system starts at a finite initial time ``t_0`` in a correlated thermal state
``\rho(t_0) \propto e^{-\beta H_M}``, initial correlations are encoded by appending a vertical
imaginary-time Matsubara track ``[t_0, t_0 - i\beta]`` to the two real-time branches
[Stefanucci2013](@cite):

```math
\mathcal{C} = \mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M.
```

## Seven-component contour block

Any two-point function ``A(z, z')`` on the three-branch Konstantinov–Perel contour is determined
by seven physical Keldysh–Matsubara components: retarded (``A^R``), advanced (``A^A``), lesser
(``A^<``), greater (``A^>``), Matsubara (``A^M``), right-mixing (``A^\rceil(t, \tau)``), and
left-mixing (``A^\lceil(\tau, t')``).

Following [Stefanucci2013](@cite), the Matsubara component is normalized as

```math
A^M(\tau, \tau') = -i\,A(t_0 - i\tau, t_0 - i\tau'),
```

so that a free equilibrium Matsubara propagator is purely real.

## Generalized Langreth rules

For a contour convolution ``C(z, z') = \int_{\mathcal{C}} d\bar z\, A(z, \bar z)\,B(\bar z, z')``,
deforming the contour separates real-time convolutions (``\cdot``) from imaginary-time
convolutions (``\star`` on ``[0, \beta]``) [Stefanucci2013](@cite):

```math
\begin{aligned}
C^R &= A^R \cdot B^R,
\qquad
C^A = A^A \cdot B^A,
\qquad
C^M = A^M \star B^M, \\
C^\rceil &= A^R \cdot B^\rceil + A^\rceil \star B^M,
\qquad
C^\lceil = A^M \star B^\lceil + A^\lceil \cdot B^A, \\
C^\lessgtr &= A^R \cdot B^\lessgtr + A^\lessgtr \cdot B^A - i\, A^\rceil \star B^\lceil.
\end{aligned}
```

The factor ``-i`` on the vertical-leg initial-correlation term ``-i\,A^\rceil \star B^\lceil``
is fixed by the normalization of ``A^M``. Sending ``t_0 \to -\infty`` (Bogoliubov's weakening
of initial correlations) sets ``A^\rceil = A^\lceil = 0`` and recovers the standard two-branch
Keldysh Langreth rules.

## Kubo–Martin–Schwinger boundary conditions

Thermal equilibrium enforces periodicity (``\xi = +1`` for bosons) or antiperiodicity
(``\xi = -1`` for fermions) along the imaginary-time interval ``[0, \beta]``:

```math
A^M(0, \tau) = \xi\,A^M(\beta, \tau),
\qquad
A^\rceil(t, 0) = \xi\,A^\rceil(t, \beta),
\qquad
A^\lceil(0, t) = \xi\,A^\lceil(\beta, t).
```

For constructing contour blocks and evaluating generalized Langreth products and convolutions in
code, see [Matsubara contour](@ref matsubara-manual).
