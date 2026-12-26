```@meta
CurrentModule = KeldyshContraction
CollapsedDocStrings = true
```

# [Finite-width spectral models](@id finite-width-theory)

When quasiparticles acquire a finite decay rate ``\Gamma`` (for instance from dissipative loss
or scattering), replacing the sharp delta shell by a broadened spectral line resolves frequency
integrals analytically without introducing an arbitrary cutoff [Kamenev2011, Stefanucci2013](@cite).

## Normalized Lorentzian line

A dressed Lorentzian (Breit–Wigner) spectral function is specified by its line center ``E``,
full width at half maximum ``\Gamma > 0``, and quasiparticle residue ``Z``:

```math
A(\omega) = \frac{Z\,\Gamma}{(\omega - E)^2 + \Gamma^2 / 4}.
```

From an on-shell retarded self-energy, ``E_k = \varepsilon_k + \operatorname{Re}\Sigma^R_k`` and
``\Gamma_k = -2\operatorname{Im}\Sigma^R_k = A_\Sigma(k)``.

## Exact frequency integrals

Two all-spectral frequency structures integrate in closed form for Lorentzian lines:

1. **Factorized lines (including multiplicity ``m``):**
   ```math
   B_m(Z, \Gamma)
   = \int \frac{d\omega}{2\pi}\, A(\omega)^m
   = \binom{2m - 2}{m - 1}\frac{Z^m}{\Gamma^{m - 1}}.
   ```
   In particular, ``B_1 = Z`` and ``B_2 = 2Z^2 / \Gamma``.

2. **Regular ``L``-loop / ``(L + 1)``-line Cauchy convolution:**
   Eliminating the dependent line ``\omega_d = \beta\,\omega_{\mathrm{ext}} + \sum_j c_j \omega_j``
   preserves the Lorentzian form by Cauchy stability,
   ```math
   W_{\mathrm{int}}(\omega_{\mathrm{ext}})
   = J\,Z_{\mathrm{int}}\,\frac{\Gamma_{\mathrm{int}}}{(\beta\omega_{\mathrm{ext}} + \Delta_0)^2 + \Gamma_{\mathrm{int}}^2 / 4},
   \qquad
   \Gamma_{\mathrm{int}} = \Gamma_d + \sum_j |c_j|\,\Gamma_j.
   ```
   In the zero-width limit ``\Gamma_j \to 0^+``, this reproduces the strict quasiparticle energy
   shell ``\delta(\Delta E)`` with the exact same Jacobian and normalization.

Integrating the remaining external frequency against the normalized external spectral line
``A_{\mathrm{ext}}(\omega)`` again closes analytically by Cauchy stability, yielding effective
width ``\Gamma_{\mathrm{full}} = \Gamma_{\mathrm{int}} + |\beta|\,\Gamma_{\mathrm{ext}}``
and mismatch ``\Delta E = \beta E_{\mathrm{ext}} + \Delta_0``.

## Self-consistent linear response

When the spectral parameters depend on the kinetic state, ``(E, \Gamma, Z) = (E[n], \Gamma[n], Z[n])``,
linearizing a resolved finite-width collision term ``W P`` obeys the full product rule

```math
\delta(W P) = \bar W\,\delta P + \bar P\,\delta W.
```

The first term differentiates the statistical occupation polynomial at fixed spectral data; the
second propagates line-resolved variations ``(\delta E, \delta\Gamma, \delta Z)`` through
``B_m(Z, \Gamma)`` and the Cauchy convolution.

## Repeated-line double-counting caveat

At second order, a bare expansion can contain a multiplicity-two line ``A_q^2`` whose weight
``B_2 = 2Z^2/\Gamma`` scales as ``1/\Gamma`` (a bare Dyson self-energy insertion on line ``q``).
When lines are already dressed Lorentzians whose width ``\Gamma`` resums those self-energy
insertions, such bare Dyson iterates must not be added on top of the dressed lines, or the
insertion would be double-counted.

For building Lorentzian models, evaluating finite-width collisions, and projecting self-consistent
linear responses, see [Finite-width kinetics](@ref finite-width-manual).
