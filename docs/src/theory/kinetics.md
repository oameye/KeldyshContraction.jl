```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Quantum kinetic theory](@id kinetics-theory)

Quantum kinetic equations follow from the Keldysh Dyson equation after separating spectral
dynamics from the distribution function [KadanoffBaym1962, Kamenev2011, Gerbino2025](@cite).

## Kadanoff–Baym equation

Substituting the exact parametrization ``G^K = G^R \circ F - F \circ G^A`` into the left and
right Dyson equations eliminates the bare inverse propagator on the right-hand side and gives
the off-shell kinetic identity

```math
\left[F, G_0^{-1} - \operatorname{Re}\Sigma^R\right]_\circ
= \Sigma^K - \Sigma^R \circ F + F \circ \Sigma^A.
```

The left-hand side generates free streaming and mean-field drift; the right-hand side is the
collision functional. No quasiparticle or gradient approximation has been made at this stage.

## Wigner transformation and Moyal expansion

Introducing centre and relative coordinates for any two-point function ``A(x_1, x_2)``,

```math
X = \frac{x_1 + x_2}{2},
\qquad
s = x_1 - x_2,
```

and Fourier transforming in ``s`` maps space-time convolutions ``A \circ B`` to the Moyal star
product,

```math
(A \star B)(X, p) = A(X, p)\,B(X, p) + \frac{i}{2}\{A, B\}_{\mathrm{PB}} + \mathcal{O}(\partial_X^2),
```

where ``\{A, B\}_{\mathrm{PB}} = \partial_X A \cdot \partial_p B - \partial_p A \cdot \partial_X B``
is the phase-space Poisson bracket. Retaining first-order gradients on the left-hand side yields
the Vlasov drift term, while the homogeneous zeroth-gradient limit on the right-hand side
reduces convolutions to ordinary products:

```math
I_{\mathrm{coll}}(k)
= i\Sigma^K(k) - F(k)\,A_\Sigma(k),
\qquad
A_\Sigma = i\left(\Sigma^R - \Sigma^A\right).
```

Forming ``I_{\mathrm{coll}}`` from the complete retarded, advanced, and Keldysh self-energies
before taking any on-shell limit is essential so that causal cancellations occur at the level of
the field theory.

## Spectral–dispersive decomposition and strict quasiparticle reduction

Splitting retarded and advanced propagators into spectral and dispersive parts,

```math
G^R = D - \frac{i}{2}A,
\qquad
G^A = D + \frac{i}{2}A,
```

and substituting ``G^K = -iFA`` expresses ``I_{\mathrm{coll}}`` as a sum of routed products of
``A``, ``D``, and ``F`` factors. In the strict quasiparticle limit, ``A(\omega, k) = 2\pi\delta(\omega - \varepsilon_k)``
and ``D(\omega, k) = \operatorname{PV}(1 / (\omega - \varepsilon_k))``. Exact frequency
integration produces on-shell energy-conserving deltas ``\delta(\Delta E)`` alongside off-shell
principal-value sectors ``\operatorname{PV}(1/\Delta E)``.

Converting ``F_S = 1 + 2\sigma_S n_S`` with the collision normalization
``C_n = \frac{\sigma_S}{2} I_{\mathrm{coll}}`` and quotienting equivalent dummy-loop momentum
relabelings gives the canonical Boltzmann-type collision kernel,

```math
C[n](k) = \int_{\boldsymbol{q}\ldots}
\mathcal{K}(k, \boldsymbol{q}, \ldots)\,\mathcal{N}[n]\,\delta(\Delta E)
+ (\text{principal-value sectors}).
```

When degenerate retarded and advanced poles coalesce in a frequency integral, the strict
quasiparticle limit produces a genuine pinch singularity. Such terms have no finite sharp-shell
value and require either explicit finite-width broadening or Dyson resummation; see
[Finite-width spectral models](@ref finite-width-theory).

## Linearization, moment projection, and collective modes

Linearizing ``C[n]`` around a background occupation state ``\bar n`` gives the exact first
Fréchet derivative,

```math
\delta C\big|_{\bar n}
= \sum_{s,a} c_{s,a}(\bar n)\,\delta n_a.
```

Given a left basis of test observables ``\{\phi_i\}`` (such as particle number ``\phi = 1`` or
quasiparticle energy ``\phi = \varepsilon_k``) and a right basis of perturbation amplitudes
``\{\psi_j\}``, projecting the linearized operator produces the finite-dimensional collision
matrix ``K_{ij}``. Combined with the streaming matrix ``M_{\mathrm{stream}}``, the secular
equation ``\det(-i\Omega\,S + M(\Omega)) = 0`` determines the complex collective-mode poles
``\Omega = \omega - i\gamma``.

For the step-by-step compiler and linear-response API, see
[Fourier and Wigner transforms](@ref transforms-manual) and
[Kinetic reduction and linear response](@ref kinetics-manual).
