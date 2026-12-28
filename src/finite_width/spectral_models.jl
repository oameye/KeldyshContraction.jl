"""Canonical physical identity of one spectral line for finite-width analysis."""
const SpectralLineIdentity{S} = ModeAtom{S,:spectral_line}
function SpectralLineIdentity(
    family::FieldFamily{S}, p::LinearMomentum
) where {S<:Statistics}
    return SpectralLineIdentity{S}(family, p)
end
spectral_line_family(line::SpectralLineIdentity) = line.family
spectral_line_momentum(line::SpectralLineIdentity) = line.momentum

@inline function _spectral_line_identity(line::KineticLine{S}) where {S<:Statistics}
    return SpectralLineIdentity{S}(line.family, momentum(line))
end

"""
    LorentzianSpectralData(energy, linewidth[, residue=1])

Parameters of one normalized Lorentzian/Breit-Wigner spectral line
``A(\\omega) = Z\\Gamma / ((\\omega - E)^2 + \\Gamma^2/4)``.

`energy`, `linewidth`, and `residue` are explicit so the spectral prescription can be
inspected. The linewidth must be strictly positive. `Z = 1` is the unit-residue convention.
"""
struct LorentzianSpectralData{C<:Real}
    energy::C
    linewidth::C
    residue::C

    function LorentzianSpectralData{C}(energy::C, linewidth::C, residue::C) where {C<:Real}
        linewidth > zero(C) ||
            throw(DomainError(linewidth, "spectral linewidth must be positive"))
        return new{C}(energy, linewidth, residue)
    end
end

function LorentzianSpectralData(
    energy::A, linewidth::B, residue::D
) where {A<:Real,B<:Real,D<:Real}
    C = promote_type(A, B, D)
    return LorentzianSpectralData{C}(
        convert(C, energy), convert(C, linewidth), convert(C, residue)
    )
end
function LorentzianSpectralData(energy::A, linewidth::B) where {A<:Real,B<:Real}
    C = promote_type(A, B)
    return LorentzianSpectralData{C}(convert(C, energy), convert(C, linewidth), one(C))
end

"""
    lorentzian_spectral_data_from_retarded_self_energy(ε, Σᴿ; residue=1)

Construct Lorentzian line data from an on-shell retarded self-energy using

    E = ε + Re Σᴿ,
    Γ = -2 Im Σᴿ.

`Σᴿ` is the retarded self-energy evaluated at the chosen on-shell frequency. The optional
`residue` stores an independently supplied quasiparticle residue `Z`; the default is `Z = 1`.
Frequency-dependent self-consistency and the derivative correction to `Z` are deliberately
outside this algebraic map. A nonpositive `Γ` is rejected by `LorentzianSpectralData`.
"""
function lorentzian_spectral_data_from_retarded_self_energy(
    bare_energy::A, retarded_self_energy::Complex{B}; residue=one(promote_type(A, B))
) where {A<:Real,B<:Real}
    energy = bare_energy + real(retarded_self_energy)
    linewidth = -2 * imag(retarded_self_energy)
    return LorentzianSpectralData(energy, linewidth, residue)
end

spectral_energy(data::LorentzianSpectralData) = data.energy
spectral_linewidth(data::LorentzianSpectralData) = data.linewidth
spectral_residue(data::LorentzianSpectralData) = data.residue

function Base.convert(
    ::Type{LorentzianSpectralData{C}}, d::LorentzianSpectralData{C}
) where {C<:Real}
    return d
end
function Base.convert(
    ::Type{LorentzianSpectralData{C}}, d::LorentzianSpectralData
) where {C<:Real}
    return LorentzianSpectralData{C}(
        convert(C, d.energy), convert(C, d.linewidth), convert(C, d.residue)
    )
end
function Base.promote_rule(
    ::Type{LorentzianSpectralData{A}}, ::Type{LorentzianSpectralData{B}}
) where {A<:Real,B<:Real}
    return LorentzianSpectralData{promote_type(A, B)}
end

function Base.isequal(a::LorentzianSpectralData, b::LorentzianSpectralData)
    return isequal(a.energy, b.energy) &&
           isequal(a.linewidth, b.linewidth) &&
           isequal(a.residue, b.residue)
end
Base.:(==)(a::LorentzianSpectralData, b::LorentzianSpectralData) = isequal(a, b)
function Base.hash(data::LorentzianSpectralData, h::UInt)
    return hash(
        LorentzianSpectralData, hash((data.energy, data.linewidth, data.residue), h)
    )
end

"""
    LorentzianSpectralModel

Explicit line-by-line Lorentzian spectral prescription.
"""
struct LorentzianSpectralModel{C<:Real,S<:Statistics}
    data::Dict{SpectralLineIdentity{S},LorentzianSpectralData{C}}
end

function LorentzianSpectralModel(
    data::AbstractDict{SpectralLineIdentity{S},LorentzianSpectralData{C}}
) where {C<:Real,S<:Statistics}
    return LorentzianSpectralModel{C,S}(Dict(data))
end

function Base.isequal(
    a::LorentzianSpectralModel{C1,S}, b::LorentzianSpectralModel{C2,S}
) where {C1<:Real,C2<:Real,S<:Statistics}
    return isequal(a.data, b.data)
end
function Base.:(==)(
    a::LorentzianSpectralModel{C1,S}, b::LorentzianSpectralModel{C2,S}
) where {C1<:Real,C2<:Real,S<:Statistics}
    return isequal(a, b)
end
function Base.hash(model::LorentzianSpectralModel, h::UInt)
    return hash(LorentzianSpectralModel, hash(model.data, h))
end

function spectral_data(
    model::LorentzianSpectralModel{C,S}, line::SpectralLineIdentity{S}
) where {C<:Real,S<:Statistics}
    haskey(model.data, line) || throw(
        ArgumentError(
            "finite-width reduction requires Lorentzian spectral data for every resolved line",
        ),
    )
    return model.data[line]
end
function spectral_energy(model::LorentzianSpectralModel, line::SpectralLineIdentity)
    return spectral_energy(spectral_data(model, line))
end
function spectral_linewidth(model::LorentzianSpectralModel, line::SpectralLineIdentity)
    return spectral_linewidth(spectral_data(model, line))
end
function spectral_residue(model::LorentzianSpectralModel, line::SpectralLineIdentity)
    return spectral_residue(spectral_data(model, line))
end

"""
    lorentzian_spectral_value(data, ω)

Evaluate the explicit Lorentzian spectral density `A(ω)` of `data` at frequency `ω`.
"""
function lorentzian_spectral_value(data::LorentzianSpectralData, ω::Real)
    Γ = spectral_linewidth(data)
    δ = ω - spectral_energy(data)
    return spectral_residue(data) * Γ / (δ^2 + Γ^2 / 4)
end

"""
    lorentzian_integrated_power(data, multiplicity)

Exact integrated `m`th power of one Lorentzian line,

    ∫ dω/(2π) A(ω)^m
      = binomial(2m-2,m-1) Z^m / Γ^(m-1).

For `m=1` this is the spectral normalization `Z`; for `m=2` it is `2Z²/Γ`.

!!! warning
    For `m ≥ 2` the result is the exact integral of a power of one given line. The repeated-line
    weight `2Z²/Γ` is a Dyson iterate of that line, so it must not be added on top of dressed
    Lorentzian lines: the self-energy insertions are already resummed in `Γ`, and the extra
    term would count them twice.
"""
function lorentzian_integrated_power(data::LorentzianSpectralData, multiplicity::Integer)
    multiplicity >= 1 || throw(ArgumentError("spectral multiplicity must be positive"))
    m = Int(multiplicity)
    coefficient = binomial(2m - 2, m - 1)
    return coefficient * spectral_residue(data)^m / spectral_linewidth(data)^(m - 1)
end

spectral_normalization(data::LorentzianSpectralData) = lorentzian_integrated_power(data, 1)
spectral_squared_weight(data::LorentzianSpectralData) = lorentzian_integrated_power(data, 2)

"""One repeated spectral-line factor in an analytic Lorentzian frequency integral."""
struct LorentzianSpectralFactor{S<:Statistics}
    line::SpectralLineIdentity{S}
    multiplicity::Int

    function LorentzianSpectralFactor(
        line::SpectralLineIdentity{S}, multiplicity::Integer
    ) where {S<:Statistics}
        multiplicity >= 1 || throw(ArgumentError("spectral multiplicity must be positive"))
        return new{S}(line, Int(multiplicity))
    end
end

spectral_line(factor::LorentzianSpectralFactor) = factor.line
spectral_multiplicity(factor::LorentzianSpectralFactor) = factor.multiplicity
linewidth_exponent(factor::LorentzianSpectralFactor) = 1 - factor.multiplicity

"""
Exact analytic weight for a factorized product of Lorentzian spectral lines.

`jacobian` is `1/|det M|` for the independent affine loop-frequency transformation. Each factor
carries one physical line identity and its multiplicity. The linewidth scaling is therefore
explicit: a factor of multiplicity `m` contributes `Γ^(1-m)`.
"""
struct LorentzianSpectralWeight{S<:Statistics}
    jacobian::EnergyCoefficient
    factors::Vector{LorentzianSpectralFactor{S}}
end

function LorentzianSpectralWeight(
    jacobian::Rational, factors::AbstractVector{LorentzianSpectralFactor{S}}
) where {S<:Statistics}
    jacobian > 0 || throw(ArgumentError("spectral-frequency Jacobian must be positive"))
    canonical = collect(factors)
    stable_sort_by!(canonical, spectral_line)
    for index in 2:length(canonical)
        spectral_line(canonical[index - 1]) == spectral_line(canonical[index]) && throw(
            ArgumentError("Lorentzian spectral factors must have unique line identities"),
        )
    end
    return LorentzianSpectralWeight{S}(convert(EnergyCoefficient, jacobian), canonical)
end

spectral_jacobian(weight::LorentzianSpectralWeight) = weight.jacobian
spectral_factors(weight::LorentzianSpectralWeight) = weight.factors

"""
    LorentzianSpectralReductionKind

Structural outcome of an analytic Lorentzian finite-width reduction attempt. The values are
[`LorentzianResolved`](@ref) and [`LorentzianUnsupported`](@ref).
"""
@enum LorentzianSpectralReductionKind::UInt8 begin
    LorentzianResolved = 0
    LorentzianUnsupported = 1
end

@doc """
    LorentzianResolved

[`LorentzianSpectralReductionKind`](@ref) of a reduction that defines an exact analytic spectral
weight: a positive Jacobian and canonical repeated-line factors.
""" LorentzianResolved

@doc """
    LorentzianUnsupported

[`LorentzianSpectralReductionKind`](@ref) of a term outside the analytic backend. The original
kinetic term is untouched, no numerical regulator is introduced, and the accessors of the
reduction throw an `ArgumentError`.
""" LorentzianUnsupported

"""
Concrete result of attempting the factorized Lorentzian frequency reduction.

`LorentzianResolved` means `jacobian` and `factors` define an exact analytic spectral weight.
`LorentzianUnsupported` means the term lies outside this analytic backend; the original kinetic
term remains untouched and no numerical regulator has been introduced.
"""
struct LorentzianSpectralReduction{S<:Statistics}
    kind::LorentzianSpectralReductionKind
    jacobian::EnergyCoefficient
    factors::Vector{LorentzianSpectralFactor{S}}
end

spectral_reduction_kind(reduction::LorentzianSpectralReduction) = reduction.kind
function spectral_reduction_resolved(reduction::LorentzianSpectralReduction)
    return reduction.kind === LorentzianResolved
end

function _unsupported_lorentzian_reduction(::Type{S}) where {S<:Statistics}
    return LorentzianSpectralReduction{S}(
        LorentzianUnsupported, zero(EnergyCoefficient), LorentzianSpectralFactor{S}[]
    )
end

function _resolved_lorentzian_reduction(
    weight::LorentzianSpectralWeight{S}
) where {S<:Statistics}
    return LorentzianSpectralReduction{S}(
        LorentzianResolved, weight.jacobian, weight.factors
    )
end

function _require_resolved(reduction::LorentzianSpectralReduction)
    spectral_reduction_resolved(reduction) || throw(
        ArgumentError(
            "Lorentzian spectral reduction is unsupported for this frequency structure"
        ),
    )
    return nothing
end

function spectral_jacobian(reduction::LorentzianSpectralReduction)
    _require_resolved(reduction)
    return reduction.jacobian
end
function spectral_factors(reduction::LorentzianSpectralReduction)
    _require_resolved(reduction)
    return reduction.factors
end

"""One explicit linewidth exponent in width-aware perturbative power counting."""
struct LinewidthPower{S<:Statistics}
    line::SpectralLineIdentity{S}
    exponent::Int
end

spectral_line(power::LinewidthPower) = power.line
linewidth_exponent(power::LinewidthPower) = power.exponent

"""
Coupling order together with the linewidth powers induced by the spectral integral.

The linewidth powers are deliberately not folded into the perturbative parameter monomial. For
example, a nominal `γ²` contribution with one repeated Lorentzian line is represented as `γ²`
together with `Γ(q)^(-1)` until a separate linewidth scaling law is supplied.
"""
struct WidthAwarePowerCounting{S<:Statistics}
    parameter::ParameterMonomial
    linewidths::Vector{LinewidthPower{S}}
end

parameters(counting::WidthAwarePowerCounting) = counting.parameter
linewidth_powers(counting::WidthAwarePowerCounting) = counting.linewidths

"""
    width_aware_power_counting(parameter, weight_or_reduction)

Combine an exact perturbative `ParameterMonomial` with the linewidth powers implied by a
resolved Lorentzian spectral weight. The linewidth scaling is not collapsed into coupling order.
"""
function width_aware_power_counting(
    parameter::ParameterMonomial,
    weight::Union{LorentzianSpectralWeight{S},LorentzianSpectralReduction{S}},
) where {S<:Statistics}
    linewidths = LinewidthPower{S}[]
    for factor in spectral_factors(weight)
        exponent = linewidth_exponent(factor)
        iszero(exponent) ||
            push!(linewidths, LinewidthPower(spectral_line(factor), exponent))
    end
    return WidthAwarePowerCounting{S}(parameter, linewidths)
end

"""
    evaluate_spectral_weight(weight_or_reduction, model)

Evaluate a resolved factorized Lorentzian spectral weight, given as a
`LorentzianSpectralWeight` or a resolved `LorentzianSpectralReduction`, with explicit
line-resolved data: the affine Jacobian times the product of the integrated line powers.

Every line must be present in `model`; missing width data is an error rather than an implicit
sharp-shell or cutoff prescription. An unsupported reduction is rejected. The repeated-line
powers are Dyson iterates and must not be added on top of dressed lines (see
[`lorentzian_integrated_power`](@ref)).
"""
function evaluate_spectral_weight(
    weight::Union{LorentzianSpectralWeight{S},LorentzianSpectralReduction{S}},
    model::LorentzianSpectralModel{C,S},
) where {C<:Real,S<:Statistics}
    factors = spectral_factors(weight)
    isempty(factors) && return convert(C, spectral_jacobian(weight))

    first_factor = first(factors)
    first_value = lorentzian_integrated_power(
        spectral_data(model, spectral_line(first_factor)),
        spectral_multiplicity(first_factor),
    )
    D = typeof(first_value)
    value = convert(D, spectral_jacobian(weight)) * first_value
    for factor in Iterators.drop(factors, 1)
        contribution = lorentzian_integrated_power(
            spectral_data(model, spectral_line(factor)), spectral_multiplicity(factor)
        )
        value *= convert(D, contribution)
    end
    return value
end

"""
    lorentzian_spectral_reduction(term)

Attempt the exact analytic Lorentzian frequency reduction for an all-spectral term. Repeated
physical lines are detected from exact `(field family, routed momentum)` identity, not topology
or perturbative order.

The resolved analytic case has one independent spectral-line identity per loop frequency and a
full-rank exact frequency-routing matrix. Terms containing dispersive factors, finite Trotter
shifts, convolutions with more spectral identities than loop frequencies, or rank-deficient
routing return a concrete `LorentzianUnsupported` result. No numerical regularization is
attempted and the original kinetic term is not modified.
"""
function lorentzian_spectral_reduction(
    term::SpectralDispersiveTerm{S}
) where {S<:Statistics}
    unsupported = _unsupported_lorentzian_reduction(S)
    lines = kinetic_lines(term.carrier)
    kinds = spectral_dispersive_kinds(term)
    all(kind -> kind === CollisionSpectral, kinds) || return unsupported
    any(line -> !iszero(regularization_shift(line)), lines) && return unsupported

    counts = Dict{SpectralLineIdentity{S},Int}()
    for line in lines
        identity = _spectral_line_identity(line)
        counts[identity] = get(counts, identity, 0) + 1
    end
    identities = collect(keys(counts))
    stable_sort!(identities)

    loop_indices = _loop_frequency_basis_indices(term)
    nloops = length(loop_indices)
    length(identities) == nloops || return unsupported
    if iszero(nloops)
        weight = LorentzianSpectralWeight(
            one(EnergyCoefficient), LorentzianSpectralFactor{S}[]
        )
        return _resolved_lorentzian_reduction(weight)
    end

    matrix = Matrix{EnergyCoefficient}(undef, nloops, nloops)
    for (row, identity) in pairs(identities)
        routed = spectral_line_momentum(identity)
        for (column, basis_index) in pairs(loop_indices)
            matrix[row, column] = convert(EnergyCoefficient, routed[basis_index])
        end
    end
    _exact_frequency_rank(matrix) == nloops || return unsupported
    _, determinant = _exact_inverse_and_determinant(matrix)

    factors = LorentzianSpectralFactor{S}[
        LorentzianSpectralFactor(identity, counts[identity]) for identity in identities
    ]
    weight = LorentzianSpectralWeight(abs(inv(determinant)), factors)
    return _resolved_lorentzian_reduction(weight)
end

"""
    LorentzianConvolutionReductionKind

Structural outcome of a one-residual-shell Lorentzian convolution reduction. The values are
[`LorentzianConvolutionResolved`](@ref) and [`LorentzianConvolutionUnsupported`](@ref).
"""
@enum LorentzianConvolutionReductionKind::UInt8 begin
    LorentzianConvolutionResolved = 0
    LorentzianConvolutionUnsupported = 1
end

@doc """
    LorentzianConvolutionResolved

[`LorentzianConvolutionReductionKind`](@ref) of a term with exactly one residual spectral line,
reduced to one Lorentzian in the residual energy mismatch.
""" LorentzianConvolutionResolved

@doc """
    LorentzianConvolutionUnsupported

[`LorentzianConvolutionReductionKind`](@ref) of a term outside the one-residual-shell backend
(repeated lines, dispersive factors, Trotter shifts, other codimension, or rank deficiency). The
accessors of the reduction throw an `ArgumentError`.
""" LorentzianConvolutionUnsupported

"""
Concrete analytic reduction of `L + 1` distinct spectral lines over `L` loop frequencies.

For a resolved reduction, `pivot_lines` define the independent Lorentzian frequency coordinates,
`dependent_lines` contains the single residual line, and `coefficients` gives the exact affine
relation between the dependent frequency and the pivot frequencies. `external_coefficient`
multiplies the projected external frequency. `mismatch` is exactly the residual quasiparticle
energy mismatch used by the strict frequency reducer. `external_lines` contains the single
physical external line, the target family at the external basis momentum.
"""
struct LorentzianConvolutionReduction{S<:Statistics}
    kind::LorentzianConvolutionReductionKind
    jacobian::EnergyCoefficient
    pivot_lines::Vector{SpectralLineIdentity{S}}
    dependent_lines::Vector{SpectralLineIdentity{S}}
    coefficients::Vector{EnergyCoefficient}
    external_coefficient::EnergyCoefficient
    mismatch::EnergyForm{S}
    external_lines::Vector{SpectralLineIdentity{S}}
end

convolution_reduction_kind(reduction::LorentzianConvolutionReduction) = reduction.kind
function convolution_reduction_resolved(reduction::LorentzianConvolutionReduction)
    return reduction.kind === LorentzianConvolutionResolved
end

function _unsupported_lorentzian_convolution(
    ::Type{S}, basis_size::Integer
) where {S<:Statistics}
    return LorentzianConvolutionReduction{S}(
        LorentzianConvolutionUnsupported,
        zero(EnergyCoefficient),
        SpectralLineIdentity{S}[],
        SpectralLineIdentity{S}[],
        EnergyCoefficient[],
        zero(EnergyCoefficient),
        EnergyForm{S}(basis_size),
        SpectralLineIdentity{S}[],
    )
end

function _require_convolution_resolved(reduction::LorentzianConvolutionReduction)
    convolution_reduction_resolved(reduction) || throw(
        ArgumentError(
            "Lorentzian convolution reduction is unsupported for this frequency structure",
        ),
    )
    return nothing
end

function convolution_jacobian(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return reduction.jacobian
end
function convolution_pivot_lines(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return reduction.pivot_lines
end
function convolution_dependent_line(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return only(reduction.dependent_lines)
end
function convolution_coefficients(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return reduction.coefficients
end
function convolution_external_coefficient(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return reduction.external_coefficient
end
function convolution_energy_mismatch(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return reduction.mismatch
end

"""
    convolution_external_line(reduction)

Return the physical external spectral-line identity of a resolved Lorentzian convolution: the
target family at the external basis momentum of the reduced term. It is the line whose energy
enters the convolution energy mismatch as the projected external frequency and the line
integrated by [`evaluate_external_spectral_projection`](@ref).
"""
function convolution_external_line(reduction::LorentzianConvolutionReduction)
    _require_convolution_resolved(reduction)
    return only(reduction.external_lines)
end

"""
    lorentzian_convolution_reduction(term, target)

Resolve the analytic Lorentzian convolution when an all-spectral term has exactly one more
distinct spectral-line identity than independent loop frequencies. The line frequencies are
reduced with the same exact routing matrix used by the strict quasiparticle reducer.

The operation is structural and deterministic. Repeated lines, dispersive factors, finite
Trotter shifts, higher-codimension residual shells, and rank-deficient systems return a concrete
`LorentzianConvolutionUnsupported` result. No numerical integration or regulator is introduced.

A residual energy mismatch that vanishes identically is also tagged unsupported. Its
finite-width value `4 Z / Γ_eff` would be finite, but its zero-width limit `δ(0)` has no strict
energy-shell counterpart, so the backend does not assign it.
"""
function lorentzian_convolution_reduction(
    term::SpectralDispersiveTerm{S}, target::FieldFamily{S}
) where {S<:Statistics}
    basis = momentum_basis(term)
    unsupported = _unsupported_lorentzian_convolution(S, length(basis))
    lines = kinetic_lines(term.carrier)
    kinds = spectral_dispersive_kinds(term)
    all(kind -> kind === CollisionSpectral, kinds) || return unsupported
    any(line -> !iszero(regularization_shift(line)), lines) && return unsupported

    identities = SpectralLineIdentity{S}[_spectral_line_identity(line) for line in lines]
    length(unique(identities)) == length(identities) || return unsupported

    matrix, spectral_lines = _spectral_loop_matrix(term)
    loop_indices = _loop_frequency_basis_indices(term)
    nloops = length(loop_indices)
    length(spectral_lines) == nloops + 1 || return unsupported
    _exact_frequency_rank(matrix) == nloops || return unsupported

    pivot_rows = _first_full_rank_rows(matrix, nloops)
    pivot_mask = falses(length(spectral_lines))
    for row in pivot_rows
        pivot_mask[row] = true
    end
    dependent_rows = Int[row for row in eachindex(spectral_lines) if !pivot_mask[row]]
    length(dependent_rows) == 1 || return unsupported
    dependent_row = only(dependent_rows)

    pivot_matrix = matrix[pivot_rows, :]
    inverse, determinant = _exact_inverse_and_determinant(pivot_matrix)
    coefficients = Vector{EnergyCoefficient}(undef, nloops)
    for pivot in 1:nloops
        coefficient = zero(EnergyCoefficient)
        for loop in 1:nloops
            coefficient += matrix[dependent_row, loop] * inverse[loop, pivot]
        end
        coefficients[pivot] = coefficient
    end

    external_index = _external_frequency_basis_index(term)
    pivot_lines = Int[spectral_lines[row] for row in pivot_rows]
    dependent_line = spectral_lines[dependent_row]
    external_coefficient = momentum(lines[dependent_line])[external_index]
    for pivot in eachindex(pivot_lines)
        external_coefficient -=
            coefficients[pivot] * momentum(lines[pivot_lines[pivot]])[external_index]
    end

    target_momentum = basis_momentum(basis, external_index)
    target_energy = EnergyForm(DispersionAtom(target, target_momentum))
    pivot_rhs = EnergyForm{S}[
        _line_frequency_rhs(lines[line_index], target_energy, external_index) for
        line_index in pivot_lines
    ]
    loop_energies = Vector{EnergyForm{S}}(undef, nloops)
    for loop in 1:nloops
        loop_energies[loop] = _combine_frequency_energies(
            view(inverse, loop, :), pivot_rhs, length(basis)
        )
    end
    mismatch = _frequency_mismatch(
        lines[dependent_line], loop_indices, loop_energies, target_energy, external_index
    )
    iszero(mismatch) && return unsupported

    return LorentzianConvolutionReduction{S}(
        LorentzianConvolutionResolved,
        inv(abs(determinant)),
        SpectralLineIdentity{S}[_spectral_line_identity(lines[i]) for i in pivot_lines],
        SpectralLineIdentity{S}[_spectral_line_identity(lines[dependent_line])],
        coefficients,
        external_coefficient,
        mismatch,
        SpectralLineIdentity{S}[SpectralLineIdentity{S}(target, target_momentum)],
    )
end

"""
    convolution_effective_linewidth(reduction, model)

Return the exact effective linewidth of a resolved Lorentzian convolution.

If the dependent frequency is `ω_d = βω_ext + Σ c_j ω_j`, Cauchy stability gives
`Γ_eff = Γ_d + Σ |c_j| Γ_j`.
"""
function convolution_effective_linewidth(
    reduction::LorentzianConvolutionReduction{S}, model::LorentzianSpectralModel{C,S}
) where {C<:Real,S<:Statistics}
    _require_convolution_resolved(reduction)
    width = spectral_linewidth(model, only(reduction.dependent_lines))
    for i in eachindex(reduction.pivot_lines, reduction.coefficients)
        coefficient = abs(reduction.coefficients[i])
        width +=
            convert(C, coefficient) * spectral_linewidth(model, reduction.pivot_lines[i])
    end
    return width
end

"""
    evaluate_spectral_convolution(reduction, model, ω_external)

Evaluate a resolved one-residual-shell Lorentzian convolution at external energy `ω_external`.

The exact result is the affine frequency Jacobian times one Lorentzian in the residual energy
mismatch, with linewidth `Γ_eff = Γ_d + Σ |c_j|Γ_j` and residue equal to the product of the line
residues. Missing spectral data or an unsupported reduction is an error.
"""
function evaluate_spectral_convolution(
    reduction::LorentzianConvolutionReduction{S},
    model::LorentzianSpectralModel{C,S},
    ω_external::A,
) where {A<:Real,C<:Real,S<:Statistics}
    _require_convolution_resolved(reduction)
    D = promote_type(A, C)
    dependent = only(reduction.dependent_lines)
    dependent_data = spectral_data(model, dependent)

    mismatch =
        convert(D, reduction.external_coefficient) * convert(D, ω_external) -
        convert(D, spectral_energy(dependent_data))
    width = convert(D, spectral_linewidth(dependent_data))
    residue = convert(D, spectral_residue(dependent_data))
    for i in eachindex(reduction.pivot_lines, reduction.coefficients)
        data = spectral_data(model, reduction.pivot_lines[i])
        coefficient = reduction.coefficients[i]
        mismatch += convert(D, coefficient) * convert(D, spectral_energy(data))
        width += convert(D, abs(coefficient)) * convert(D, spectral_linewidth(data))
        residue *= convert(D, spectral_residue(data))
    end

    return convert(D, reduction.jacobian) * residue * width /
           (mismatch^2 + width^2 / convert(D, 4))
end

"""First variation of one Lorentzian spectral line's physical data."""
struct LorentzianSpectralDataVariation{C<:Real}
    energy::C
    linewidth::C
    residue::C
end

function LorentzianSpectralDataVariation(
    energy::A, linewidth::B, residue::D
) where {A<:Real,B<:Real,D<:Real}
    C = promote_type(A, B, D)
    return LorentzianSpectralDataVariation{C}(
        convert(C, energy), convert(C, linewidth), convert(C, residue)
    )
end

"""
    spectral_energy_variation(variation)

Return the first variation `δE` of the Lorentzian line center carried by a
`LorentzianSpectralDataVariation`.
"""
spectral_energy_variation(variation::LorentzianSpectralDataVariation) = variation.energy

"""
    spectral_linewidth_variation(variation)

Return the first variation `δΓ` of the Lorentzian linewidth carried by a
`LorentzianSpectralDataVariation`.
"""
function spectral_linewidth_variation(variation::LorentzianSpectralDataVariation)
    return variation.linewidth
end

"""
    spectral_residue_variation(variation)

Return the first variation `δZ` of the Lorentzian residue carried by a
`LorentzianSpectralDataVariation`.
"""
spectral_residue_variation(variation::LorentzianSpectralDataVariation) = variation.residue

"""Explicit line-by-line first variation of a Lorentzian spectral model."""
struct LorentzianSpectralModelVariation{C<:Real,S<:Statistics}
    data::Dict{SpectralLineIdentity{S},LorentzianSpectralDataVariation{C}}
end

function LorentzianSpectralModelVariation(
    data::AbstractDict{SpectralLineIdentity{S},LorentzianSpectralDataVariation{C}}
) where {C<:Real,S<:Statistics}
    return LorentzianSpectralModelVariation{C,S}(Dict(data))
end

"""
    spectral_data_variation(variation, line)

Return the explicit `LorentzianSpectralDataVariation` assigned to `line` by a
`LorentzianSpectralModelVariation`. A missing line is an `ArgumentError`, never an implicit zero.
"""
function spectral_data_variation(
    variation::LorentzianSpectralModelVariation{C,S}, line::SpectralLineIdentity{S}
) where {C<:Real,S<:Statistics}
    haskey(variation.data, line) || throw(
        ArgumentError(
            "finite-width response requires an explicit spectral-data variation for every resolved line",
        ),
    )
    return variation.data[line]
end

"""
Exact first variation of the integrated `m`th power of one Lorentzian line.

For

    B_m = binomial(2m-2,m-1) Z^m / Γ^(m-1),

the derivative is evaluated directly, without dividing by `Z`. The integrated factor is
independent of the line center `E`, so the energy variation does not contribute.
"""
function lorentzian_integrated_power_variation(
    data::LorentzianSpectralData{C},
    variation::LorentzianSpectralDataVariation{V},
    multiplicity::Integer,
) where {C<:Real,V<:Real}
    multiplicity >= 1 || throw(ArgumentError("spectral multiplicity must be positive"))
    m = Int(multiplicity)
    D = promote_type(C, V)
    Z = convert(D, spectral_residue(data))
    Γ = convert(D, spectral_linewidth(data))
    δZ = convert(D, spectral_residue_variation(variation))
    δΓ = convert(D, spectral_linewidth_variation(variation))
    coefficient = convert(D, binomial(2m - 2, m - 1))

    residue_term = coefficient * convert(D, m) * Z^(m - 1) * δZ / Γ^(m - 1)
    m == 1 && return residue_term
    linewidth_term = -coefficient * convert(D, m - 1) * Z^m * δΓ / Γ^m
    return residue_term + linewidth_term
end

function _factorized_spectral_factor_values(
    reduction::LorentzianSpectralReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
) where {C<:Real,V<:Real,S<:Statistics}
    _require_resolved(reduction)
    factors = spectral_factors(reduction)
    D = promote_type(C, V)
    values = Vector{D}(undef, length(factors))
    derivatives = Vector{D}(undef, length(factors))
    for index in eachindex(factors)
        factor = factors[index]
        line = spectral_line(factor)
        data = spectral_data(model, line)
        δdata = spectral_data_variation(variation, line)
        multiplicity = spectral_multiplicity(factor)
        values[index] = convert(D, lorentzian_integrated_power(data, multiplicity))
        derivatives[index] = convert(
            D, lorentzian_integrated_power_variation(data, δdata, multiplicity)
        )
    end
    return values, derivatives
end

"""Exact directional derivative of a resolved factorized Lorentzian spectral weight."""
function evaluate_spectral_weight_variation(
    reduction::LorentzianSpectralReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
) where {C<:Real,V<:Real,S<:Statistics}
    values, derivatives = _factorized_spectral_factor_values(reduction, model, variation)
    D = promote_type(C, V)
    jacobian = convert(D, spectral_jacobian(reduction))
    isempty(values) && return zero(D)

    derivative = zero(D)
    for varied in eachindex(values)
        contribution = derivatives[varied]
        for index in eachindex(values)
            index == varied && continue
            contribution *= values[index]
        end
        derivative += contribution
    end
    return jacobian * derivative
end

function _accumulate_convolution_pivots_variation(
    reduction::LorentzianConvolutionReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
    mismatch::D,
    δmismatch::D,
    width::D,
    δwidth::D,
    residue::D,
    δresidue::D,
) where {C<:Real,V<:Real,S<:Statistics,D<:Real}
    coefficients = convolution_coefficients(reduction)
    pivot_lines = convolution_pivot_lines(reduction)
    for index in eachindex(pivot_lines, coefficients)
        line = pivot_lines[index]
        coefficient = coefficients[index]
        data = spectral_data(model, line)
        δdata = spectral_data_variation(variation, line)
        coefficientD = convert(D, coefficient)
        abscoefficientD = convert(D, abs(coefficient))
        mismatch += coefficientD * convert(D, spectral_energy(data))
        δmismatch += coefficientD * convert(D, spectral_energy_variation(δdata))
        width += abscoefficientD * convert(D, spectral_linewidth(data))
        δwidth += abscoefficientD * convert(D, spectral_linewidth_variation(δdata))

        factor = convert(D, spectral_residue(data))
        δfactor = convert(D, spectral_residue_variation(δdata))
        δresidue = δresidue * factor + residue * δfactor
        residue *= factor
    end
    return mismatch, δmismatch, width, δwidth, residue, δresidue
end

function _lorentzian_convolution_variation_quotient(
    jacobian::D, mismatch::D, δmismatch::D, width::D, δwidth::D, residue::D, δresidue::D
) where {D<:Real}
    denominator = mismatch^2 + width^2 / convert(D, 4)
    δdenominator = convert(D, 2) * mismatch * δmismatch + width * δwidth / convert(D, 2)
    numerator = residue * width
    δnumerator = δresidue * width + residue * δwidth
    return jacobian * (δnumerator * denominator - numerator * δdenominator) / denominator^2
end

"""
Exact directional derivative of a resolved one-residual-shell Lorentzian convolution.

The external microscopic spectral frequency is held fixed. Variations of line energies,
linewidths and residues are propagated through the residual mismatch, rebuilt from the model line
energies with the exact stored frequency coefficients, the effective linewidth and the residue
product. This operation does not introduce a center-time response frequency.
"""
function evaluate_spectral_convolution_variation(
    reduction::LorentzianConvolutionReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
    ω_external::A,
) where {A<:Real,C<:Real,V<:Real,S<:Statistics}
    _require_convolution_resolved(reduction)
    D = promote_type(A, C, V)
    dependent = convolution_dependent_line(reduction)
    dependent_data = spectral_data(model, dependent)
    dependent_variation = spectral_data_variation(variation, dependent)

    mismatch =
        convert(D, convolution_external_coefficient(reduction)) * convert(D, ω_external) -
        convert(D, spectral_energy(dependent_data))
    δmismatch = -convert(D, spectral_energy_variation(dependent_variation))
    width = convert(D, spectral_linewidth(dependent_data))
    δwidth = convert(D, spectral_linewidth_variation(dependent_variation))
    residue = convert(D, spectral_residue(dependent_data))
    δresidue = convert(D, spectral_residue_variation(dependent_variation))

    mismatch, δmismatch, width, δwidth, residue, δresidue = _accumulate_convolution_pivots_variation(
        reduction, model, variation, mismatch, δmismatch, width, δwidth, residue, δresidue
    )
    jacobian = convert(D, convolution_jacobian(reduction))
    return _lorentzian_convolution_variation_quotient(
        jacobian, mismatch, δmismatch, width, δwidth, residue, δresidue
    )
end

function _external_spectral_projection_geometry(
    reduction::LorentzianConvolutionReduction{S}, model::LorentzianSpectralModel{C,S}
) where {C<:Real,S<:Statistics}
    _require_convolution_resolved(reduction)
    external_line = convolution_external_line(reduction)
    external_data = spectral_data(model, external_line)
    dependent = convolution_dependent_line(reduction)
    dependent_data = spectral_data(model, dependent)
    β = convolution_external_coefficient(reduction)

    mismatch =
        convert(C, β) * spectral_energy(external_data) - spectral_energy(dependent_data)
    width =
        convert(C, abs(β)) * spectral_linewidth(external_data) +
        spectral_linewidth(dependent_data)
    residue = spectral_residue(external_data) * spectral_residue(dependent_data)

    coefficients = convolution_coefficients(reduction)
    pivot_lines = convolution_pivot_lines(reduction)
    for index in eachindex(pivot_lines, coefficients)
        data = spectral_data(model, pivot_lines[index])
        coefficient = coefficients[index]
        mismatch += convert(C, coefficient) * spectral_energy(data)
        width += convert(C, abs(coefficient)) * spectral_linewidth(data)
        residue *= spectral_residue(data)
    end
    return mismatch, width, residue
end

"""
    external_spectral_projection_mismatch(reduction, model)

Return the residual energy mismatch after analytically projecting the remaining microscopic
external frequency against the stored external line [`convolution_external_line`](@ref).
"""
function external_spectral_projection_mismatch(
    reduction::LorentzianConvolutionReduction, model::LorentzianSpectralModel
)
    mismatch, _, _ = _external_spectral_projection_geometry(reduction, model)
    return mismatch
end

"""
    external_spectral_projection_linewidth(reduction, model)

Return the full Cauchy linewidth after the external spectral projection. If the internal residual
frequency is `βω_ext + Δ₀`, the result is

    Γ_full = Γ_int + |β| Γ_ext.
"""
function external_spectral_projection_linewidth(
    reduction::LorentzianConvolutionReduction, model::LorentzianSpectralModel
)
    _, width, _ = _external_spectral_projection_geometry(reduction, model)
    return width
end

"""
    evaluate_external_spectral_projection(reduction, model)

Analytically integrate a resolved internal Lorentzian convolution against the remaining external
spectral line [`convolution_external_line`](@ref),

    ∫ dω/(2π) A_ext(ω) W_int(ω).

Cauchy stability gives one Lorentzian with the full linewidth
`Γ_int + |β|Γ_ext`, the full energy mismatch, and the product of all line residues. This is a
microscopic spectral projection; it does not introduce a collective center-time response
frequency or any trap/moment closure.
"""
function evaluate_external_spectral_projection(
    reduction::LorentzianConvolutionReduction{S}, model::LorentzianSpectralModel{C,S}
) where {C<:Real,S<:Statistics}
    mismatch, width, residue = _external_spectral_projection_geometry(reduction, model)
    denominator = mismatch^2 + width^2 / convert(C, 4)
    return convert(C, convolution_jacobian(reduction)) * residue * width / denominator
end

function _external_spectral_projection_geometry_variation(
    reduction::LorentzianConvolutionReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
) where {C<:Real,V<:Real,S<:Statistics}
    _require_convolution_resolved(reduction)
    external_line = convolution_external_line(reduction)
    D = promote_type(C, V)
    external_data = spectral_data(model, external_line)
    external_variation = spectral_data_variation(variation, external_line)
    dependent = convolution_dependent_line(reduction)
    dependent_data = spectral_data(model, dependent)
    dependent_variation = spectral_data_variation(variation, dependent)
    β = convolution_external_coefficient(reduction)
    βD = convert(D, β)
    absβD = convert(D, abs(β))

    mismatch =
        βD * convert(D, spectral_energy(external_data)) -
        convert(D, spectral_energy(dependent_data))
    δmismatch =
        βD * convert(D, spectral_energy_variation(external_variation)) -
        convert(D, spectral_energy_variation(dependent_variation))
    width =
        absβD * convert(D, spectral_linewidth(external_data)) +
        convert(D, spectral_linewidth(dependent_data))
    δwidth =
        absβD * convert(D, spectral_linewidth_variation(external_variation)) +
        convert(D, spectral_linewidth_variation(dependent_variation))

    external_residue = convert(D, spectral_residue(external_data))
    dependent_residue = convert(D, spectral_residue(dependent_data))
    δexternal_residue = convert(D, spectral_residue_variation(external_variation))
    δdependent_residue = convert(D, spectral_residue_variation(dependent_variation))
    residue = external_residue * dependent_residue
    δresidue = δexternal_residue * dependent_residue + external_residue * δdependent_residue

    return _accumulate_convolution_pivots_variation(
        reduction, model, variation, mismatch, δmismatch, width, δwidth, residue, δresidue
    )
end

"""
    evaluate_external_spectral_projection_variation(reduction, model, variation)

Exact directional derivative of the full external spectral projection. Variations of line
centers, linewidths, and residues are propagated through the full four-line mismatch, linewidth,
and residue product. The microscopic external frequency has already been integrated out.
"""
function evaluate_external_spectral_projection_variation(
    reduction::LorentzianConvolutionReduction{S},
    model::LorentzianSpectralModel{C,S},
    variation::LorentzianSpectralModelVariation{V,S},
) where {C<:Real,V<:Real,S<:Statistics}
    mismatch, δmismatch, width, δwidth, residue, δresidue = _external_spectral_projection_geometry_variation(
        reduction, model, variation
    )
    D = promote_type(C, V)
    jacobian = convert(D, convolution_jacobian(reduction))
    return _lorentzian_convolution_variation_quotient(
        jacobian, mismatch, δmismatch, width, δwidth, residue, δresidue
    )
end
