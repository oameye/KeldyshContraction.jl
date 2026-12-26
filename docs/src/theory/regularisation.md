```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Equal-time regularisation](@id regularisation-theory)

Coincident-time propagators are ambiguous in continuum path-integral notation because their
value depends on the discrete-time operator ordering inherited from the Trotter construction of
the coherent-state path integral [Kamenev2011, Sieberer2016, Thompson2023](@cite).

## Trotter origin of infinitesimal shifts

In a normally ordered discrete-time action, creation and annihilation fields at the same
continuum time ``t`` live on neighbouring time slices separated by an infinitesimal step
``0^+``:

```math
t^+ = t + 0^+,
\qquad
t^- = t - 0^+.
```

For unitary Hamiltonian vertices these shifts often cancel once retarded and advanced pieces are
combined. For Markovian Lindblad dissipators, however, dropping the shifts before Wick
contraction and frequency integration changes equal-time tadpoles, relative prefactors, and
vacuum-diagram cancellations [Thompson2023, Gerbino2025](@cite).

## Relative equal-time shift

Every contraction depends only on the relative ordering of its two endpoints,

```math
\delta r = r_{\mathrm{out}} - r_{\mathrm{in}},
```

where ``r \in \{-1, 0, +1\}`` labels ``t^-``, ``t``, and ``t^+``. Thus ``G^R(y^+, y)`` and
``G^R(y, y^-)`` represent the same regulated equal-time limit (``\delta r = +1``) and combine
canonically before frequency integration. In particular, the retarded step function satisfies

```math
\theta(0^+) = 1,
\qquad
\theta(0^-) = 0,
```

so the regulator selects which causal propagators survive or vanish at coincident times without
introducing ad hoc subtraction rules.

For attaching regularisation labels to fields and preserving them through Wick contraction and
kinetic reduction, see [Fields and interactions](@ref fields-and-actions-manual) and
[Propagators and self-energy](@ref propagators-manual).
