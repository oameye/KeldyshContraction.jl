<p align="center">
  <img src="docs/src/assets/logo.svg" alt="KeldyshContraction.jl logo" width="160"/>
</p>

# KeldyshContraction.jl

[![docs](https://img.shields.io/badge/docs-online-blue.svg)](https://oameye.github.io/KeldyshContraction.jl/)
[![codecov](https://codecov.io/gh/oameye/KeldyshContraction.jl/branch/main/graph/badge.svg)](https://app.codecov.io/gh/oameye/KeldyshContraction.jl)
[![Benchmarks](https://github.com/oameye/KeldyshContraction.jl/actions/workflows/Benchmarks.yaml/badge.svg?branch=main)](https://oameye.github.io/KeldyshContraction.jl/benchmarks/)

[![Code Style: Blue](https://img.shields.io/badge/blue%20style%20-%20blue-4495d1.svg)](https://github.com/JuliaDiff/BlueStyle)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![jet](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

**KeldyshContraction.jl** is a general-purpose computer algebra system (CAS) for non-equilibrium Schwinger-Keldysh, Konstantinov-Perel (Matsubara + real-time), and 2PI quantum field theory in Julia.

Write standard second-quantized Hamiltonians, Lindblad dissipators, nonlocal influence actions, and internal-symmetry interactions directly as symbolic expressions (`QExpr` / `Action`), and derive:

- Connected N-point correlators, dressed propagators, 1PI self-energies, and 1PI effective vertices (`correlator`, `propagator`, `self_energy`, `effective_vertex`)
- 2PI Luttinger-Ward effective actions, exact commuting functional derivatives, Nambu BEC/BCS equations, and Bethe-Salpeter kernels (`twopi_action`, `δ`, `bethe_salpeter`, `dyson_resum`)
- Exact symbolic internal-index contractions (`O(N)`, `SU(N)`, Lorentz, spinor/Pauli) and Ward identities (`contract_tensors`, `ward_reduce`)
- Momentum routing, Wigner/Moyal gradient expansions (`WignerJet`, `moyal_star`), strict-quasiparticle and finite-width Boltzmann collision kernels (`collision_kernel`, `linearize`, `project`)
- AD-safe numerical compilation for momentum quadrature, SciML ODE kinetic time-stepping, and two-time Kadanoff-Baym contour self-energies (`compile`, `ContourGrid`, `langreth_convolution`)
- Publication-ready Plain, LaTeX, Typst, SVG, TikZ, and Graphviz rendering (`render`)

## Installation

The package is currently under active development (`v0.1.0-DEV`). Until `ExactScalars.jl` is registered in General, add both in a Julia environment:

```julia
import Pkg
Pkg.add(url="https://github.com/qojulia/SecondQuantizedAlgebra.jl", rev="feat/lib-exact-coefficients", subdir="lib/ExactScalars")
Pkg.add(url="https://github.com/oameye/KeldyshContraction.jl")
```

## Quickstart

```julia
using KeldyshContraction

# 1. Declare quantum fields and coupling parameters
@qfields ψ::Boson
@params g::Real γ::Real

# 2. Build a coherent contact + Markovian two-body loss Keldysh action
S_coh = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
S_loss = lindblad_action(ψ^2 => γ)
S = S_coh + S_loss

# 3. Derive the 1- and 2-loop 1PI self-energy (DiagramExpr)
Σ = self_energy(S, 1:2)

# 4. Extract canonical Boltzmann collision kernels (2->2 scattering and 2-body loss)
C_scat = collision_kernel(S_coh, 2)
C_loss = collision_kernel(S_loss, 1)

# 5. Render to LaTeX, Typst, or SVG
render(Σ[:R], :latex)
render(C_scat, :typst)
```

## Documentation

The documentation is organized into a concise [theory introduction](https://oameye.github.io/KeldyshContraction.jl/dev/theory/keldysh/), a task-oriented [manual](https://oameye.github.io/KeldyshContraction.jl/dev/manual/fields_and_actions/), and eight worked literature examples covering bosonic and fermionic transport, viscous lossy fluids, O(N) $\phi^4$ thermalization, Yukawa/Migdal-Eliashberg RPA, 2PI BEC condensates, large-N nonlocal interactions, and Konstantinov-Perel Matsubara contours.

The core Keldysh conventions build on [`SciPost Phys. Core 8, 014 (2025)`](https://doi.org/10.21468/SciPostPhysCore.8.1.014).
