# Automated Physics Invariant Verification Suite:
#   `check_causality`, `check_fdt`, `check_kms`, `check_detailed_balance`,
#   `check_conservation`, and unified `check_invariants`.

#########################
#  Concrete Result & Report Types
#########################

"""
    InvariantKind

Closed 1-byte enum classifying automated physics invariant checks in
[`InvariantCheckResult`](@ref) and [`InvariantReport`](@ref):
`Causality`, `FDT`, `KMS`, `DetailedBalance`, `Conservation`.
"""
@enumx InvariantKind::UInt8 begin
    Causality
    FDT
    KMS
    DetailedBalance
    Conservation
end

"""
    InvariantCheckResult(kind, passed, max_error, details)

Concrete outcome of a single automated physics invariant check.
"""
struct InvariantCheckResult
    kind::InvariantKind.T
    passed::Bool
    max_error::Float64
    details::String
end

Base.Bool(r::InvariantCheckResult) = r.passed

function Base.isequal(a::InvariantCheckResult, b::InvariantCheckResult)::Bool
    return a.kind === b.kind &&
           a.passed == b.passed &&
           isequal(a.max_error, b.max_error) &&
           a.details == b.details
end
Base.:(==)(a::InvariantCheckResult, b::InvariantCheckResult) = isequal(a, b)
function Base.hash(r::InvariantCheckResult, h::UInt)
    return hash(
        InvariantCheckResult,
        hash(r.details, hash(r.max_error, hash(r.passed, hash(r.kind, h)))),
    )
end

function Base.show(io::IO, r::InvariantCheckResult)
    tag = r.passed ? "PASS" : "FAIL"
    print(io, "InvariantCheckResult(", r.kind, " => ", tag)
    if !(r.max_error == 0.0)
        print(
            io,
            ", max_error=",
            isfinite(r.max_error) ? round(r.max_error; sigdigits=4) : r.max_error,
        )
    end
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::InvariantCheckResult)
    tag = r.passed ? "PASS" : "FAIL"
    print(io, "[", tag, "] ", r.kind, ": ", r.details)
    if !(r.max_error == 0.0)
        print(io, " (max_error = ", r.max_error, ")")
    end
    return nothing
end

"""
    InvariantReport(passed, checks)

Aggregated report returned by [`check_invariants`](@ref).
Supports `Bool(report)`, `report.passed`, indexing `report[InvariantKind.Causality]` or
`report[i]`, and iteration over [`InvariantCheckResult`](@ref) entries.
"""
struct InvariantReport
    passed::Bool
    checks::Vector{InvariantCheckResult}
end

function InvariantReport(checks::Vector{InvariantCheckResult})
    return InvariantReport(all(c -> c.passed, checks), checks)
end

Base.Bool(r::InvariantReport) = r.passed
function Base.isequal(a::InvariantReport, b::InvariantReport)::Bool
    return a.passed == b.passed && isequal(a.checks, b.checks)
end
Base.:(==)(a::InvariantReport, b::InvariantReport) = isequal(a, b)
function Base.hash(r::InvariantReport, h::UInt)
    return hash(InvariantReport, hash(r.checks, hash(r.passed, h)))
end
Base.length(r::InvariantReport) = length(r.checks)
Base.isempty(r::InvariantReport) = isempty(r.checks)
Base.iterate(r::InvariantReport) = iterate(r.checks)
Base.iterate(r::InvariantReport, state) = iterate(r.checks, state)
Base.getindex(r::InvariantReport, i::Int) = r.checks[i]
function Base.getindex(r::InvariantReport, kind::InvariantKind.T)::InvariantCheckResult
    for c in r.checks
        c.kind === kind && return c
    end
    return throw(KeyError(kind))
end

function Base.show(io::IO, r::InvariantReport)
    n_pass = count(c -> c.passed, r.checks)
    tag = r.passed ? "PASS" : "FAIL"
    print(io, "InvariantReport(", tag, ", ", n_pass, "/", length(r.checks), " passed)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::InvariantReport)
    n_pass = count(c -> c.passed, r.checks)
    tag = r.passed ? "PASS" : "FAIL"
    print(
        io,
        "InvariantReport [",
        tag,
        "] (",
        n_pass,
        "/",
        length(r.checks),
        " checks passed)",
    )
    for c in r.checks
        print(io, "\n  ")
        show(io, MIME"text/plain"(), c)
    end
    return nothing
end

#########################
#  1. Causality (`check_causality`)
#########################

"""
    check_causality(x; atol=1e-10) -> InvariantCheckResult

Verify Keldysh causality invariants:
- On a two-point [`DiagramExpr`](@ref) or [`NambuSelfEnergy`](@ref): checks that the
  unphysical [`Formal`](@ref) (`c-c` self-energy / `q-q` propagator) sector vanishes and no
  diagram contains a closed causal `R`/`A` loop.
- On a numeric [`ContourBlock`](@ref): checks triangular support (`G^R(t1, t2) == 0` for
  `t1 < t2`, `G^A(t1, t2) == 0` for `t1 > t2`), Hermitian adjointness `G^A == (G^R)'`, and
  the Keldysh identity `G^R - G^A == G^> - G^<`.
"""
function check_causality(d::DiagramExpr)::InvariantCheckResult
    formal = component(d, Formal())
    n_formal = length(formal)
    n_unphys_edges = 0
    n_cycles = 0
    for (k, _) in d.terms
        g = k.graph
        any(e -> !_is_edge_physical(e.spec), g.edges) && (n_unphys_edges += 1)
        _has_causal_cycle(Int(g.n_sites), g.edges) && (n_cycles += 1)
    end
    total_formal = max(n_formal, n_unphys_edges)
    passed = (total_formal == 0) && (n_cycles == 0)
    err = Float64(total_formal + n_cycles)
    details = if passed
        "zero formal (c-c / q-q) terms and zero closed causal R/A loops across $(length(d)) diagram(s)"
    else
        "found $total_formal formal/unphysical term(s) and $n_cycles closed causal loop(s)"
    end
    return InvariantCheckResult(InvariantKind.Causality, passed, err, details)
end

function check_causality(Σ::NambuSelfEnergy)::InvariantCheckResult
    results = (
        check_causality(Σ.normal),
        check_causality(Σ.anomalous),
        check_causality(Σ.anomalous_bar),
        check_causality(Σ.normal_transpose),
    )
    passed = all(r -> r.passed, results)
    err = maximum(r -> r.max_error, results)
    details = if passed
        "all 4 Nambu blocks satisfy vanishing formal sector and causal loop absence"
    else
        bad = [
            lbl for (lbl, r) in
            zip((:normal, :anomalous, :anomalous_bar, :normal_transpose), results) if
            !r.passed
        ]
        "causality violation in Nambu block(s): $(join(bad, ", "))"
    end
    return InvariantCheckResult(InvariantKind.Causality, passed, err, details)
end

function check_causality(G::ContourBlock; atol::Real=1e-10)::InvariantCheckResult
    GR = component(G, Retarded())
    GA = component(G, Advanced())
    GL = component(G, Lesser())
    GG = component(G, Greater())
    if !(GR isa AbstractMatrix && GA isa AbstractMatrix)
        diff_id = abs((GR - GA) - (GG - GL))
        err = Float64(diff_id)
        passed = err <= atol
        return InvariantCheckResult(
            InvariantKind.Causality,
            passed,
            err,
            if passed
                "scalar Keldysh identity G^R - G^A == G^> - G^< holds"
            else
                "scalar Keldysh identity violated"
            end,
        )
    end
    nt1, nt2 = size(GR)
    nt1 == nt2 ||
        throw(DimensionMismatch("expected square real-time matrix, got $(size(GR))"))
    err_upper = 0.0
    err_lower = 0.0
    err_adj = 0.0
    err_id = 0.0
    @inbounds for j in 1:nt2, i in 1:nt1
        if i < j
            err_upper = max(err_upper, Float64(abs(GR[i, j])))
        elseif i > j
            err_lower = max(err_lower, Float64(abs(GA[i, j])))
        end
        err_adj = max(err_adj, Float64(abs(GA[i, j] - conj(GR[j, i]))))
        err_id = max(err_id, Float64(abs((GR[i, j] - GA[i, j]) - (GG[i, j] - GL[i, j]))))
    end
    max_err = max(err_upper, err_lower, err_adj, err_id)
    passed = max_err <= atol
    details = if passed
        "triangular support, G^A = (G^R)', and G^R - G^A = G^> - G^< hold within atol=$atol"
    else
        "errors: upper(G^R)=$err_upper, lower(G^A)=$err_lower, |G^A-(G^R)'|=$err_adj, |(G^R-G^A)-(G^>-G^<)|=$err_id"
    end
    return InvariantCheckResult(InvariantKind.Causality, passed, max_err, details)
end

#########################
#  2. KMS Boundary Conditions (`check_kms`)
#########################

"""
    check_kms(G::ContourBlock{<:KonstantinovPerelContour}; atol=1e-10) -> InvariantCheckResult

Verify exact Kubo-Martin-Schwinger (KMS) boundary conditions on a Konstantinov-Perel
[`ContourBlock`](@ref):
- Matsubara boundary periodicity: `G^M(0 - β) == ξ G^M(0^+)`
- Equal-time canonical jump: `G^M(0^+) - ξ G^M(β^-) == -1`
- Real-to-imaginary continuity: `G^<(t, 0) == G^rm(t, 0)`, `G^>(t, 0) == ξ G^rm(t, β)`
- Imaginary-to-real continuity: `G^>(0, t) == G^lm(0, t)`, `G^<(0, t) == ξ G^lm(β, t)`
where `ξ = +1` for bosons and `ξ = -1` for fermions.
"""
function check_kms(
    G::ContourBlock{<:KonstantinovPerelContour,S}; atol::Real=1e-10
)::InvariantCheckResult where {S<:Statistics}
    ξ = S === Fermion ? -1.0 : 1.0
    GM = component(G, Matsubara)
    GL = component(G, Lesser())
    GG = component(G, Greater())
    Grm = component(G, RightMixing())
    Glm = component(G, LeftMixing())
    if !(GM isa AbstractMatrix)
        return InvariantCheckResult(
            InvariantKind.KMS,
            false,
            Inf,
            "check_kms requires matrix-valued Konstantinov-Perel storage",
        )
    end
    nτ = size(GM, 1)
    err_per = Float64(abs(GM[1, end] - ξ * GM[1, 1]))
    for k in 2:(nτ - 1)
        err_per = max(
            err_per,
            Float64(abs(GM[end, k] - ξ * GM[1, k])),
            Float64(abs(GM[k, end] - ξ * GM[k, 1])),
        )
    end
    jump_val = GM[1, 1] - ξ * GM[end, 1]
    # First-order Schrodinger/Dirac propagators satisfy G^M(0^+) - ξ G^M(β^-) = -1;
    # second-order Klein-Gordon RealBoson propagators are continuous at τ = 0 (jump == 0).
    err_jump = if S === Boson
        min(Float64(abs(jump_val + 1.0)), Float64(abs(jump_val)))
    else
        Float64(abs(jump_val + 1.0))
    end
    err_rm0 = maximum(i -> Float64(abs(GL[i, 1] - Grm[i, 1])), axes(GL, 1))
    err_rmβ = maximum(i -> Float64(abs(GG[i, 1] - ξ * Grm[i, end])), axes(GG, 1))
    err_lm0 = maximum(j -> Float64(abs(GG[1, j] - Glm[1, j])), axes(GG, 2))
    err_lmβ = maximum(j -> Float64(abs(GL[1, j] - ξ * Glm[end, j])), axes(GL, 2))
    max_err = max(err_per, err_jump, err_rm0, err_rmβ, err_lm0, err_lmβ)
    passed = max_err <= atol
    details = if passed
        "KMS Matsubara periodicity, canonical jump, and real/imaginary branch continuity hold within atol=$atol"
    else
        "KMS errors: per=$err_per, jump=$err_jump, rm(0)=$err_rm0, rm(β)=$err_rmβ, lm(0)=$err_lm0, lm(β)=$err_lmβ"
    end
    return InvariantCheckResult(InvariantKind.KMS, passed, max_err, details)
end

#########################
#  3. Fluctuation-Dissipation Theorem (`check_fdt`)
#########################

"""
    check_fdt(G::ContourBlock; β=nothing, μ=0.0, energy=nothing, dt=nothing, atol=1e-8) -> InvariantCheckResult
    check_fdt(C::CollisionKernel; kwargs...) -> InvariantCheckResult

Verify the equilibrium Fluctuation-Dissipation Theorem (FDT):
- For a single-mode [`ContourBlock`](@ref) with explicit `energy` (and `β`, inferred from
  `G.contour.β` on [`KonstantinovPerelContour`](@ref)), checks the exact pointwise identity
  `G^K(t1, t2) == F_eq(energy - μ) * (G^R(t1, t2) - G^A(t1, t2))` where
  `F_eq(ε) = coth(β ε / 2)` (bosons) or `tanh(β ε / 2)` (fermions).
- When `energy === nothing` on a `KonstantinovPerelContour` block, checks `check_kms` and
  `G^K == G^> + G^<`.
- When `energy === nothing` on a `KeldyshContour` block with `dt` and `β`, checks spectral
  FDT `G^K(ω) == F_eq(ω - μ) * (G^R(ω) - G^A(ω))` on dominant frequency modes via DFT.
- On a [`CollisionKernel`](@ref), verifies thermal equilibrium detailed balance `C[n_eq] == 0`.
"""
function check_fdt(
    G::ContourBlock{C,S};
    β::Union{Nothing,Real}=nothing,
    μ::Real=0.0,
    energy::Union{Nothing,Real}=nothing,
    dt::Union{Nothing,Real}=nothing,
    atol::Real=1e-8,
)::InvariantCheckResult where {C<:AbstractContour,S<:Statistics}
    beta_val = if β !== nothing
        Float64(β)
    elseif G.contour isa KonstantinovPerelContour
        Float64(G.contour.β)
    else
        NaN
    end
    GR = component(G, Retarded())
    GA = component(G, Advanced())
    GK = component(G, Keldysh())

    if energy !== nothing
        isfinite(beta_val) && beta_val > 0 || throw(
            ArgumentError(
                "check_fdt requires positive inverse temperature `β` (pass `β=...` for KeldyshContour)",
            ),
        )
        ε = Float64(energy) - Float64(μ)
        if S !== Fermion && abs(ε) < 1e-12
            return InvariantCheckResult(
                InvariantKind.FDT,
                false,
                Inf,
                "bosonic FDT coth(β(energy - μ)/2) has a pole at energy == μ ($energy)",
            )
        end
        x = 0.5 * beta_val * ε
        F_eq = S === Fermion ? tanh(x) : coth(x)
        err = if GK isa AbstractArray
            maximum(abs.(GK .- F_eq .* (GR .- GA)))
        else
            Float64(abs(GK - F_eq * (GR - GA)))
        end
        passed = isfinite(err) && err <= atol
        details = if passed
            "exact pointwise FDT G^K = F_eq(ε)(G^R - G^A) holds within atol=$atol"
        else
            "pointwise FDT mismatch max|G^K - F_eq*(G^R - G^A)| = $err"
        end
        return InvariantCheckResult(InvariantKind.FDT, passed, Float64(err), details)
    end

    if G.contour isa KonstantinovPerelContour
        kms_res = check_kms(G; atol=atol)
        GL = component(G, Lesser())
        GG = component(G, Greater())
        err_k = Float64(maximum(abs.(GK .- (GG .+ GL))))
        max_err = max(kms_res.max_error, err_k)
        passed = isfinite(max_err) && max_err <= atol
        details = if passed
            "KP contour KMS + Keldysh FDT consistency holds within atol=$atol"
        else
            "KP FDT/KMS violation: $(kms_res.details), |G^K-(G^>+G^<)|=$err_k"
        end
        return InvariantCheckResult(InvariantKind.FDT, passed, max_err, details)
    end

    # Frequency-space DFT check for stationary KeldyshContour blocks when dt & β are provided
    if dt !== nothing && isfinite(beta_val) && beta_val > 0 && GR isa AbstractMatrix
        nt = size(GR, 1)
        h = Float64(dt)
        n_lags = 2 * nt - 1
        dω = 2π / (n_lags * h)
        s_ra_bins = Vector{ComplexF64}(undef, n_lags)
        s_k_bins = Vector{ComplexF64}(undef, n_lags)
        omegas = Vector{Float64}(undef, n_lags)
        max_spec = 0.0
        for m in 0:(n_lags - 1)
            ω = (m <= n_lags ÷ 2 ? m : m - n_lags) * dω
            omegas[m + 1] = ω
            s_ra = zero(ComplexF64)
            s_k = zero(ComplexF64)
            for lag in (-(nt - 1)):(nt - 1)
                val_ra = if lag >= 0
                    GR[lag + 1, 1] - GA[lag + 1, 1]
                else
                    GR[1, -lag + 1] - GA[1, -lag + 1]
                end
                val_k = lag >= 0 ? GK[lag + 1, 1] : GK[1, -lag + 1]
                w_ph = exp(im * ω * lag * h) * h
                s_ra += val_ra * w_ph
                s_k += val_k * w_ph
            end
            s_ra_bins[m + 1] = s_ra
            s_k_bins[m + 1] = s_k
            mag = abs(s_ra)
            mag > max_spec && (max_spec = mag)
        end
        max_err = 0.0
        n_checked = 0
        for idx in 1:n_lags
            mag = abs(s_ra_bins[idx])
            mag >= 0.25 * max_spec || continue
            ε = omegas[idx] - Float64(μ)
            abs(ε) < 1e-8 && continue
            x = 0.5 * beta_val * ε
            F_eq = S === Fermion ? tanh(x) : coth(x)
            bin_err = abs(s_k_bins[idx] - F_eq * s_ra_bins[idx]) / max(mag, 1e-15)
            bin_err > max_err && (max_err = bin_err)
            n_checked += 1
        end
        passed = n_checked > 0 && isfinite(max_err) && max_err <= atol
        return InvariantCheckResult(
            InvariantKind.FDT,
            passed,
            max_err,
            if passed
                "spectral DFT FDT holds across $n_checked dominant frequency bin(s) within atol=$atol"
            else
                "spectral DFT FDT relative error = $max_err (pass `energy=...` for exact finite-grid check)"
            end,
        )
    end

    return throw(
        ArgumentError(
            "check_fdt(::ContourBlock{KeldyshContour}) requires `β` and either `energy` (exact single-mode FDT) or `dt` (spectral DFT FDT)",
        ),
    )
end

function check_fdt(C::CollisionKernel; kwargs...)::InvariantCheckResult
    res = check_detailed_balance(C; kwargs...)
    return InvariantCheckResult(InvariantKind.FDT, res.passed, res.max_error, res.details)
end

#########################
#  4. Detailed Balance (`check_detailed_balance`)
#########################

function _solve_shell_energies(
    atoms::Vector{OccupationAtom{S}}, shells::Vector{EnergyShell{S}}
)::Vector{Float64} where {S<:Statistics}
    # Map each unique DispersionAtom (family, canonical momentum) to an energy variable.
    disp_keys = DispersionAtom{S}[]
    key_index = Dict{DispersionAtom{S},Int}()
    for a in atoms
        da = DispersionAtom{S}(a.family, a.momentum)
        if !haskey(key_index, da)
            push!(disp_keys, da)
            key_index[da] = length(disp_keys)
        end
    end
    for sh in shells
        for (da, _) in sh.energy.terms
            if !haskey(key_index, da)
                push!(disp_keys, da)
                key_index[da] = length(disp_keys)
            end
        end
    end
    nvars = length(disp_keys)
    nvars == 0 && return Float64[]

    # Build exact rational constraint matrix A * E = 0 from EnergyShells
    nrows = length(shells)
    if nrows == 0
        # Deterministic distinct positive energies when no shell constraint exists
        return Float64[1.7 + 0.37 * i for i in 1:nvars]
    end
    A = zeros(Rational{Int}, nrows, nvars)
    for (r, sh) in enumerate(shells)
        for (da, c) in sh.energy.terms
            A[r, key_index[da]] += c
        end
    end

    # Fast exact positive solution for single-shell energy conservation (covers 1<->2, 2<->2,
    # 1<->3, 3<->3, etc.): guarantees E_k > 0 for every mode so μ = 0 thermal equilibrium works.
    if nrows == 1
        pos_cols = Int[j for j in 1:nvars if A[1, j] > 0]
        neg_cols = Int[j for j in 1:nvars if A[1, j] < 0]
        if !isempty(pos_cols) && !isempty(neg_cols)
            E = Float64[1.7 + 0.37 * j for j in 1:nvars]
            s_pos = 0.0
            for (k, j) in enumerate(pos_cols)
                E[j] = 1.5 + 0.43 * k
                s_pos += Float64(A[1, j]) * E[j]
            end
            raw_neg = Float64[1.3 + 0.29 * k for k in 1:length(neg_cols)]
            s_neg = 0.0
            for (k, j) in enumerate(neg_cols)
                s_neg += Float64(-A[1, j]) * raw_neg[k]
            end
            scale = s_pos / s_neg
            for (k, j) in enumerate(neg_cols)
                E[j] = raw_neg[k] * scale
            end
            return E
        end
    end

    # Exact rational Gauss-Jordan RREF to express pivot energies in terms of free energies
    pivots = Int[]
    row = 1
    for col in 1:nvars
        row > nrows && break
        piv = 0
        for r in row:nrows
            if !iszero(A[r, col])
                piv = r
                break
            end
        end
        piv == 0 && continue
        if piv != row
            for c in col:nvars
                A[row, c], A[piv, c] = A[piv, c], A[row, c]
            end
        end
        pv = A[row, col]
        for c in col:nvars
            A[row, c] //= pv
        end
        for r in 1:nrows
            r == row && continue
            fac = A[r, col]
            iszero(fac) && continue
            for c in col:nvars
                A[r, c] -= fac * A[row, c]
            end
        end
        push!(pivots, col)
        row += 1
    end

    pivot_set = Set(pivots)
    free_cols = Int[j for j in 1:nvars if !(j in pivot_set)]
    # Deterministic linearly independent free-variable assignments (positive, well-separated)
    E = zeros(Float64, nvars)
    for (k, fc) in enumerate(free_cols)
        E[fc] = 1.5 + 0.43 * k + 0.11 * (k * k % 5)
    end
    for (r, pc) in enumerate(pivots)
        val = 0.0
        for fc in free_cols
            val -= Float64(A[r, fc]) * E[fc]
        end
        E[pc] = val
    end
    return E
end

function _symmetrize_sector_poly(
    sec::CollisionKernelSector{S}, poly::OccupationPolynomial{T,S}
)::OccupationPolynomial{ComplexF64,S} where {T<:Number,S<:Statistics}
    basis = momentum_basis(sec)
    ext = external_wigner_momentum(sec)
    supp = frequency_support(sec)
    transforms = _display_loop_transforms(basis, ext)
    stabilizer = Tuple{LoopMomentumTransform,MomentumCoefficient}[]
    for tr in transforms
        t_supp, fac = _transform_frequency_support(supp, tr)
        if isequal(t_supp, supp)
            push!(stabilizer, (tr, fac))
        end
    end
    if length(stabilizer) <= 1
        return OccupationPolynomial{ComplexF64,S}(
            Pair{OccupationMonomial{S},ComplexF64}[m => ComplexF64(c) for (m, c) in poly]
        )
    end
    w_inv = inv(Float64(length(stabilizer)))
    acc = Dict{OccupationMonomial{S},ComplexF64}()
    for (tr, fac) in stabilizer
        sf = Float64(fac) * w_inv
        for (m, c) in poly
            tm = transform_loop_momenta(m, tr)
            acc[tm] = get(acc, tm, zero(ComplexF64)) + ComplexF64(c) * sf
        end
    end
    pairs_out = Pair{OccupationMonomial{S},ComplexF64}[
        m => c for (m, c) in acc if abs(c) > 1e-15
    ]
    return OccupationPolynomial{ComplexF64,S}(pairs_out)
end

"""
    check_detailed_balance(C::CollisionKernel; β=1.0, μ=nothing, atol=1e-10) -> InvariantCheckResult

Verify exact thermal detailed balance `C[n_eq] == 0` on every sector of a
[`CollisionKernel`](@ref).

Solves each sector's exact `δ(Δε)` energy-conservation shells in rational arithmetic to
obtain on-shell mode energies, evaluates the thermal Bose-Einstein / Fermi-Dirac equilibrium
distribution `n_eq(E) = 1 / (exp(β * (E - μ)) - σ)`, and checks that every sector vanishes.
"""
function check_detailed_balance(
    C::CollisionKernel{T,S}; β::Real=1.0, μ::Union{Nothing,Real}=nothing, atol::Real=1e-10
)::InvariantCheckResult where {T<:Number,S<:Statistics}
    beta_val = Float64(β)
    beta_val > 0 || throw(ArgumentError("inverse temperature β must be positive"))
    max_err = 0.0
    n_sectors = 0
    for (sec, poly_raw) in C.terms
        isempty(poly_raw) && continue
        n_sectors += 1
        poly = _symmetrize_sector_poly(sec, poly_raw)
        isempty(poly) && continue
        atoms = _collect_polynomial_atoms(poly)
        supp = frequency_support(sec)
        E_disp = _solve_shell_energies(atoms, supp.shells)
        # Map DispersionAtom -> energy
        disp_keys = DispersionAtom{S}[]
        key_index = Dict{DispersionAtom{S},Int}()
        for a in atoms
            da = DispersionAtom{S}(a.family, a.momentum)
            if !haskey(key_index, da)
                push!(disp_keys, da)
                key_index[da] = length(disp_keys)
            end
        end
        # Precompute a single consistent chemical potential μ across all atoms in the sector
        # (never mutating μ mid-loop!). Default μ = 0.0 when all bosonic on-shell energies
        # are strictly positive; otherwise shift μ below min_E before evaluating any atom.
        min_E = isempty(E_disp) ? 0.0 : minimum(E_disp)
        mu_val = if μ !== nothing
            Float64(μ)
        elseif min_E > 0.1
            0.0
        else
            min_E - 1.25
        end
        atom_occ = Dict{OccupationAtom{S},Float64}()
        for a in atoms
            da = DispersionAtom{S}(a.family, a.momentum)
            ea = E_disp[key_index[da]]
            σ = Float64(occupation_statistics_sign(a.family))
            x = beta_val * (ea - mu_val)
            if σ > 0 && x <= 1e-12
                throw(
                    ArgumentError(
                        "bosonic chemical potential μ=$mu_val exceeds on-shell mode energy E=$ea in check_detailed_balance",
                    ),
                )
            end
            atom_occ[a] = inv(exp(x) - σ)
        end
        val = zero(ComplexF64)
        for (mono, c) in poly
            prod_n = 1.0
            for a in mono
                prod_n *= atom_occ[a]
            end
            val += ComplexF64(c) * prod_n
        end
        max_err = max(max_err, abs(val))
    end
    passed = max_err <= atol
    details = if passed
        "thermal detailed balance C[n_eq] == 0 holds across $n_sectors sector(s) within atol=$atol"
    else
        "detailed balance violated across $n_sectors sector(s) (dissipative/non-thermal channel present)"
    end
    return InvariantCheckResult(InvariantKind.DetailedBalance, passed, max_err, details)
end

#########################
#  5. Moment Conservation (`check_conservation`)
#########################

"""
    check_conservation(C::CollisionKernel; moments=(NumberMoment(), EnergyMoment())) -> InvariantCheckResult

Verify exact symbolic moment conservation (`dN/dt == 0`, `dE/dt == 0`) for a
[`CollisionKernel`](@ref) via `iszero(project(C, NumberMoment()))` and
`iszero(project(C, EnergyMoment()))`.
"""
function check_conservation(
    C::CollisionKernel; moments=(NumberMoment(), EnergyMoment())
)::InvariantCheckResult
    violated = String[]
    checked = String[]
    m_iter =
        if moments isa NumberMoment ||
            moments === NumberMoment ||
            moments isa EnergyMoment ||
            moments === EnergyMoment
            (moments,)
        else
            moments
        end
    for m in m_iter
        if m isa NumberMoment || m === NumberMoment
            push!(checked, "NumberMoment")
            iszero(project(C, NumberMoment())) || push!(violated, "NumberMoment")
        elseif m isa EnergyMoment || m === EnergyMoment
            push!(checked, "EnergyMoment")
            iszero(project(C, EnergyMoment())) || push!(violated, "EnergyMoment")
        else
            throw(
                ArgumentError(
                    "unknown conservation moment $m; expected NumberMoment() or EnergyMoment()",
                ),
            )
        end
    end
    passed = isempty(violated)
    err = Float64(length(violated))
    details = if passed
        "exact conservation holds for moment(s): $(join(checked, ", "))"
    else
        "conservation violated for moment(s): $(join(violated, ", "))"
    end
    return InvariantCheckResult(InvariantKind.Conservation, passed, err, details)
end

#########################
#  6. Unified `check_invariants`
#########################

"""
    check_invariants(x; kwargs...) -> InvariantReport

Run all applicable automated physics invariant checks on `x`:
- [`DiagramExpr`](@ref) / [`NambuSelfEnergy`](@ref): [`check_causality`](@ref)
- [`CollisionKernel`](@ref): [`check_conservation`](@ref), [`check_detailed_balance`](@ref)
- [`ContourBlock`](@ref): [`check_causality`](@ref), [`check_kms`](@ref) (on KP contour),
  and [`check_fdt`](@ref)
"""
function check_invariants(d::DiagramExpr)::InvariantReport
    return InvariantReport(InvariantCheckResult[check_causality(d)])
end

function check_invariants(Σ::NambuSelfEnergy)::InvariantReport
    return InvariantReport(InvariantCheckResult[check_causality(Σ)])
end

function check_invariants(
    C::CollisionKernel;
    moments=(NumberMoment(), EnergyMoment()),
    β::Real=1.0,
    μ::Union{Nothing,Real}=nothing,
    atol::Real=1e-10,
)::InvariantReport
    checks = InvariantCheckResult[
        check_conservation(C; moments), check_detailed_balance(C; β, μ, atol)
    ]
    return InvariantReport(checks)
end

function check_invariants(
    G::ContourBlock;
    β::Union{Nothing,Real}=nothing,
    μ::Real=0.0,
    energy::Union{Nothing,Real}=nothing,
    dt::Union{Nothing,Real}=nothing,
    atol::Real=1e-8,
)::InvariantReport
    checks = InvariantCheckResult[check_causality(G; atol)]
    if G.contour isa KonstantinovPerelContour
        push!(checks, check_kms(G; atol))
    end
    if energy !== nothing ||
        G.contour isa KonstantinovPerelContour ||
        (dt !== nothing && β !== nothing)
        push!(checks, check_fdt(G; β, μ, energy, dt, atol))
    end
    return InvariantReport(checks)
end
