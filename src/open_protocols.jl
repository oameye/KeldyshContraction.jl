# Open v0.2 physics protocols:
# 1. BackgroundStyle trait (PointwiseBackground, MomentumBackground, background_style, background_value)
# 2. AbstractSpectralModel + Lorentzian(E, Γ, Z=1) + ω=nothing finite-width evaluation/linearization
# 3. AbstractContour (KeldyshContour, KonstantinovPerelContour) + ContourBlock + restrict_contour
# 4. WignerJet full jet arithmetic + poisson_bracket + moyal_star + kadanoff_baym_lhs

############################################################
# 1. Open BackgroundStyle Trait
############################################################

"""
    BackgroundStyle

Open trait governing how a background occupation distribution is queried during kinetic
evaluation and linearization. Subtypes are [`PointwiseBackground`](@ref) and
[`MomentumBackground`](@ref).

Custom distribution types opt in by implementing two methods:
- `background_style(::Type{MyDist}) = MomentumBackground()` (or `PointwiseBackground()`)
- `background_value(bg::MyDist, family, p)` (or `background_value(bg::MyDist, atom)`)
"""
abstract type BackgroundStyle end

"""Trait tag for backgrounds evaluated directly on an `OccupationAtom` (`background_value(bg, atom)`)."""
struct PointwiseBackground <: BackgroundStyle end

"""Trait tag for momentum-dependent backgrounds (`background_value(bg, family, p)`)."""
struct MomentumBackground <: BackgroundStyle end

"""
    background_style(x)
    background_style(::Type{T})

Return the [`BackgroundStyle`](@ref) trait (`PointwiseBackground()` or
`MomentumBackground()`) for a background distribution `x` or type `T`.
"""
background_style(x) = background_style(typeof(x))
background_style(::Type) = PointwiseBackground()
background_style(::Type{<:Number}) = PointwiseBackground()
background_style(::Type{<:AbstractDict}) = PointwiseBackground()
background_style(::Type{<:Function}) = MomentumBackground()
background_style(::Type{<:PointwiseOccupationBackground}) = PointwiseBackground()
background_style(::Type{<:MomentumOccupationBackground}) = MomentumBackground()

function _dict_family_lookup(bg::AbstractDict, fam::FieldFamily)
    haskey(bg, fam) && return bg[fam]
    if fam isa FieldFamily{Mixed}
        S_pure = is_bosonic(fam) ? Boson : Fermion
        pure = FieldFamily{S_pure}(
            name(fam),
            field_indices(fam),
            field_statistics(fam),
            is_self_conjugate(fam),
            Int(field_charge(fam)),
        )
        haskey(bg, pure) && return bg[pure]
    else
        mixed = promote_family(Mixed, fam)
        haskey(bg, mixed) && return bg[mixed]
    end
    return throw(KeyError(fam))
end

"""
    background_value(bg, atom)
    background_value(bg, family, momentum)

Query the occupation value of a background distribution `bg` for either an `OccupationAtom`
(under `PointwiseBackground`) or a `(family, momentum)` pair (under `MomentumBackground`).
"""
background_value(bg::Number, _atom) = bg
background_value(bg::Number, _family, _p) = bg
function background_value(bg::AbstractDict, atom)
    return haskey(bg, atom) ? bg[atom] : _dict_family_lookup(bg, field_family(atom))
end
background_value(bg::AbstractDict, family, _p) = _dict_family_lookup(bg, family)
background_value(bg::Function, _family, p) = bg(p)
function background_value(bg::PointwiseOccupationBackground, atom)
    return occupation_background_value(bg, atom)
end
function background_value(bg::MomentumOccupationBackground, family, p)
    return occupation_background_value(bg, family, p)
end

# AD-safe element type inference for custom BackgroundStyle structs (zero Float64 casts!)
_background_eltype(::Type{T}) where {T<:Number} = T
_background_eltype(::Type{<:AbstractDict{K,V}}) where {K,V<:Number} = V
_background_eltype(::Type{<:PointwiseOccupationBackground{V}}) where {V} = V
_background_eltype(::Type{<:MomentumOccupationBackground{V}}) where {V} = V
function _background_eltype(::Type{T}) where {T}
    ft = fieldtypes(T)
    acc = Union{}
    for f in ft
        if f <: Number
            acc = acc === Union{} ? f : promote_type(acc, f)
        end
    end
    return acc === Union{} ? Float64 : acc
end
_background_eltype(bg) = _background_eltype(typeof(bg))

function _pointwise_bg_adapter(bg::PointwiseOccupationBackground)
    return bg
end
function _pointwise_bg_adapter(bg::Number)
    return OccupationBackground(bg)
end
function _pointwise_bg_adapter(bg::AbstractDict{K,V}) where {K,V<:Number}
    return OccupationBackground(atom -> background_value(bg, atom), V)
end
function _pointwise_bg_adapter(bg)
    V = _background_eltype(bg)
    return OccupationBackground(atom -> convert(V, background_value(bg, atom)), V)
end

function _momentum_bg_adapter(bg::MomentumOccupationBackground)
    return bg
end
function _momentum_bg_adapter(bg)
    V = _background_eltype(bg)
    return OccupationBackground(
        (family, p) -> convert(V, background_value(bg, family, p)), V, Val(:momentum)
    )
end

function _evaluate_occupation_poly_by_style(
    ::PointwiseBackground, poly::OccupationPolynomial{C}, bg
) where {C<:Number}
    isempty(poly) && return zero(promote_type(C, _background_eltype(bg)))
    first_val = true
    acc = zero(promote_type(C, _background_eltype(bg)))
    for (monomial, coefficient) in poly
        term = coefficient
        for atom in monomial
            term = term * background_value(bg, atom)
        end
        if first_val
            acc = term
            first_val = false
        else
            acc = acc + term
        end
    end
    return acc
end
function _evaluate_occupation_poly_by_style(
    ::PointwiseBackground, poly::OccupationPolynomial, bg, _basis_momenta
)
    return _evaluate_occupation_poly_by_style(PointwiseBackground(), poly, bg)
end
function _evaluate_occupation_poly_by_style(
    ::MomentumBackground, poly::OccupationPolynomial, bg
)
    return OccupationPolynomialIntegrand(poly, _momentum_bg_adapter(bg))
end
function _evaluate_occupation_poly_by_style(
    ::MomentumBackground, poly::OccupationPolynomial{C}, bg, basis_momenta
) where {C<:Number}
    isempty(poly) && return zero(promote_type(C, _background_eltype(bg)))
    first_val = true
    acc = zero(promote_type(C, _background_eltype(bg)))
    for (monomial, coefficient) in poly
        term = coefficient
        for atom in monomial
            p = evaluate_linear_momentum(atom.momentum, basis_momenta)
            term = term * background_value(bg, atom.family, p)
        end
        if first_val
            acc = term
            first_val = false
        else
            acc = acc + term
        end
    end
    return acc
end

function _evaluate_occupation_lin_by_style(
    ::PointwiseBackground, lin::OccupationLinearization, bg
)
    return evaluate_occupation_linearization(lin, _pointwise_bg_adapter(bg))
end
function _evaluate_occupation_lin_by_style(
    ::PointwiseBackground, lin::OccupationLinearization, bg, _basis_momenta
)
    return evaluate_occupation_linearization(lin, _pointwise_bg_adapter(bg))
end
function _evaluate_occupation_lin_by_style(
    ::MomentumBackground, lin::OccupationLinearization, bg
)
    return OccupationLinearizationIntegrand(lin, _momentum_bg_adapter(bg))
end
function _evaluate_occupation_lin_by_style(
    ::MomentumBackground, lin::OccupationLinearization, bg, basis_momenta
)
    return evaluate_occupation_linearization(lin, _momentum_bg_adapter(bg), basis_momenta)
end

function evaluate(poly::OccupationPolynomial, bg)
    return _evaluate_occupation_poly_by_style(background_style(bg), poly, bg)
end
function evaluate(poly::OccupationPolynomial, bg, basis_momenta)
    return _evaluate_occupation_poly_by_style(background_style(bg), poly, bg, basis_momenta)
end
function evaluate(lin::OccupationLinearization, bg)
    return _evaluate_occupation_lin_by_style(background_style(bg), lin, bg)
end
function evaluate(lin::OccupationLinearization, bg, basis_momenta)
    return _evaluate_occupation_lin_by_style(background_style(bg), lin, bg, basis_momenta)
end

function _eval_collision_bg_by_style(
    ::PointwiseBackground, kernel::LinearizedCollisionKernel, bg
)
    return evaluate_collision_background(kernel, _pointwise_bg_adapter(bg))
end
function _eval_collision_bg_by_style(
    ::MomentumBackground, kernel::LinearizedCollisionKernel, bg
)
    return evaluate_collision_background(kernel, _momentum_bg_adapter(bg))
end
function evaluate(kernel::LinearizedCollisionKernel, bg)
    return _eval_collision_bg_by_style(background_style(bg), kernel, bg)
end

function _eval_spectral_se_by_style(
    ::PointwiseBackground, kernel::SpectralSelfEnergyKernel, bg
)
    return evaluate_spectral_self_energy_background(kernel, _pointwise_bg_adapter(bg))
end
function _eval_spectral_se_by_style(
    ::MomentumBackground, kernel::SpectralSelfEnergyKernel, bg
)
    return evaluate_spectral_self_energy_background(kernel, _momentum_bg_adapter(bg))
end
function evaluate(kernel::SpectralSelfEnergyKernel, bg)
    return _eval_spectral_se_by_style(background_style(bg), kernel, bg)
end

function _linearize_kernel_by_style(::PointwiseBackground, kernel::CollisionKernel, bg)
    return linearize_collision_kernel(kernel, _pointwise_bg_adapter(bg))
end
function _linearize_kernel_by_style(::MomentumBackground, kernel::CollisionKernel, bg)
    return linearize_collision_kernel(kernel, _momentum_bg_adapter(bg))
end
function linearize(kernel::CollisionKernel, bg)
    return _linearize_kernel_by_style(background_style(bg), kernel, bg)
end

function _linearize_proj_by_style(
    ::PointwiseBackground, projection::CollisionMomentProjection, bg
)
    return linearize_collision_moment(projection, _pointwise_bg_adapter(bg))
end
function _linearize_proj_by_style(
    ::MomentumBackground, projection::CollisionMomentProjection, bg
)
    return linearize_collision_moment(projection, _momentum_bg_adapter(bg))
end
function linearize(projection::CollisionMomentProjection, bg)
    return _linearize_proj_by_style(background_style(bg), projection, bg)
end

# Concise Galerkin projection shorthand: `project(lin, (:n => Returns(1.0), :E => atom -> ...))`
@inline function _eval_pair_callable(::Tuple{}, mode, _atom, ::Type{T})::T where {T<:Number}
    throw(KeyError(mode))
end
@inline function _eval_pair_callable(
    pairs_tuple::Tuple{Pair,Vararg{Pair}}, mode, atom, ::Type{T}
)::T where {T<:Number}
    p = first(pairs_tuple)
    p.first === mode && return convert(T, p.second(atom))
    return _eval_pair_callable(Base.tail(pairs_tuple), mode, atom, T)
end

function _project_galerkin_pairs(
    kernel_or_response, modes::Tuple{Vararg{Pair}}, ::Type{V}
) where {V<:Number}
    isempty(modes) && throw(ArgumentError("Galerkin mode tuple must be non-empty"))
    labels = map(first, modes)
    closure_fn = (mode, atom) -> _eval_pair_callable(modes, mode, atom, V)
    functional_fn =
        (mode, _sector, atom, response) -> begin
            val = response * conj(_eval_pair_callable(modes, mode, atom, V))
            V <: Real ? convert(V, real(val)) : convert(V, val)
        end
    return project(kernel_or_response, labels, labels, closure_fn, functional_fn, V, V)
end

function project(
    kernel::BackgroundLinearizedCollisionKernel,
    modes::Tuple{Vararg{Pair}};
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(kernel, modes, V)
end

function project(
    response::FiniteWidthLinearization,
    modes::Tuple{Vararg{Pair}};
    value_type::Type{V}=Float64,
) where {V<:Number}
    return _project_galerkin_pairs(response, modes, V)
end

# Note: `project(::LinearizedCollisionIntegrandKernel, ::Tuple{Vararg{Pair}}; quadrature=...)`
# is defined in `src/kinetics/cas_kinetics.jl`.

############################################################
# 2. Open AbstractSpectralModel & Lorentzian
############################################################

"""
    AbstractSpectralModel

Open abstract supertype for quasiparticle spectral function models used in finite-width
collision evaluation and self-consistent linearization.

Custom subtypes `MyModel <: AbstractSpectralModel` extend:
- `evaluate(model::MyModel, ω::Real)` (or `evaluate(model::MyModel, line, ω::Real)`)
- `evaluate(fw::FiniteWidthFrequencyCollision, model::MyModel; ω=nothing)`
- `linearize(fw::FiniteWidthFrequencyCollision, model::MyModel, bg; response=nothing, ω=nothing)`
"""
abstract type AbstractSpectralModel end

"""
    Lorentzian(energy, width, weight=1)

Concrete [`AbstractSpectralModel`](@ref) representing a Lorentzian spectral function
following the package's `2π A(ω)` Keldysh normalization:

```math
\\rho(\\omega) = Z \\frac{\\Gamma}{(\\omega - E)^2 + (\\Gamma / 2)^2}.
```

`energy`, `width`, and `weight` may be constant real numbers (`Lorentzian(1.0, 0.25)`) or
callables evaluated on each `SpectralLineIdentity` (`Lorentzian(line -> ..., line -> ...)`).
"""
struct Lorentzian{E,G,Z} <: AbstractSpectralModel
    energy::E
    width::G
    weight::Z

    function Lorentzian{E,G,Z}(energy::E, width::G, weight::Z) where {E,G,Z}
        if width isa Real
            (isfinite(width) && width > zero(width)) || throw(
                ArgumentError(
                    "Lorentzian width must be finite and strictly positive, got $width"
                ),
            )
        end
        return new{E,G,Z}(energy, width, weight)
    end
end

function Lorentzian(energy::Real, width::Real, weight::Real=1)
    T = promote_type(typeof(energy), typeof(width), typeof(weight))
    return Lorentzian{T,T,T}(T(energy), T(width), T(weight))
end

Lorentzian(energy, width) = Lorentzian(energy, width, 1)

function Base.isequal(a::Lorentzian, b::Lorentzian)::Bool
    return isequal(a.energy, b.energy) &&
           isequal(a.width, b.width) &&
           isequal(a.weight, b.weight)
end
Base.:(==)(a::Lorentzian, b::Lorentzian) = isequal(a, b)
function Base.hash(m::Lorentzian, h::UInt)
    return hash(Lorentzian, hash(m.weight, hash(m.width, hash(m.energy, h))))
end

function Base.show(io::IO, m::Lorentzian)
    write(
        io,
        "Lorentzian(E=",
        string(m.energy),
        ", Γ=",
        string(m.width),
        ", Z=",
        string(m.weight),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::Lorentzian)
    write(
        io,
        "Lorentzian spectral model\n  energy: ",
        string(m.energy),
        "\n  width:  ",
        string(m.width),
        "\n  weight: ",
        string(m.weight),
    )
    return nothing
end

function _lorentzian_line_data(
    m::Lorentzian{T,T,T}, _line
)::LorentzianSpectralData{T} where {T<:Real}
    return LorentzianSpectralData{T}(m.energy, m.width, m.weight)
end
function _lorentzian_line_data(m::Lorentzian, line)
    e = m.energy isa Number ? m.energy : m.energy(line)
    g = m.width isa Number ? m.width : m.width(line)
    z = m.weight isa Number ? m.weight : m.weight(line)
    return LorentzianSpectralData(e, g, z)
end

function _to_lorentzian_spectral_model(
    m::Lorentzian{T,T,T}, fw::FiniteWidthFrequencyCollision
) where {T<:Real}
    return LorentzianSpectralModel(
        LorentzianSpectralData{T}(m.energy, m.width, m.weight), fw
    )
end
function _to_lorentzian_spectral_model(m::Lorentzian, fw::FiniteWidthFrequencyCollision)
    # Probe first line if available to preserve AD Dual / BigFloat element types
    probe = _lorentzian_line_data(m, first(keys(fw.terms)))
    return LorentzianSpectralModel(
        line -> _lorentzian_line_data(m, line), fw, typeof(probe.energy)
    )
end

function evaluate(m::Lorentzian{<:Real,<:Real,<:Real}, ω::Real)
    T = promote_type(typeof(m.energy), typeof(m.width), typeof(m.weight))
    return lorentzian_spectral_value(
        LorentzianSpectralData{T}(T(m.energy), T(m.width), T(m.weight)), ω
    )
end
function evaluate(m::Lorentzian, line, ω::Real)
    return lorentzian_spectral_value(_lorentzian_line_data(m, line), ω)
end

function _evaluate_fw_lorentzian(
    fw::FiniteWidthFrequencyCollision, model::Lorentzian, ::Nothing
)
    return evaluate_external_finite_width_collision(
        fw, _to_lorentzian_spectral_model(model, fw)
    )
end
function _evaluate_fw_lorentzian(
    fw::FiniteWidthFrequencyCollision, model::Lorentzian, ω::Real
)
    return evaluate_finite_width_collision(fw, _to_lorentzian_spectral_model(model, fw), ω)
end

function evaluate(
    fw::FiniteWidthFrequencyCollision, model::Lorentzian; ω::Union{Nothing,Real}=nothing
)
    return _evaluate_fw_lorentzian(fw, model, ω)
end

function _linearize_fw_lorentzian_by_style(
    ::PointwiseBackground,
    fw::FiniteWidthFrequencyCollision,
    model::Lorentzian,
    bg,
    ::Nothing,
    ::Nothing,
)
    m = _to_lorentzian_spectral_model(model, fw)
    return linearize(fw, m, _pointwise_bg_adapter(bg), IntegrateExternal())
end
function _linearize_fw_lorentzian_by_style(
    ::PointwiseBackground,
    fw::FiniteWidthFrequencyCollision,
    model::Lorentzian,
    bg,
    ::Nothing,
    ω::Real,
)
    m = _to_lorentzian_spectral_model(model, fw)
    return linearize(fw, m, _pointwise_bg_adapter(bg), ω)
end
function _linearize_fw_lorentzian_by_style(
    ::PointwiseBackground,
    fw::FiniteWidthFrequencyCollision,
    model::Lorentzian,
    bg,
    response_fn,
    ::Nothing,
)
    m = _to_lorentzian_spectral_model(model, fw)
    return linearize(fw, m, _pointwise_bg_adapter(bg), response_fn, IntegrateExternal())
end
function _linearize_fw_lorentzian_by_style(
    ::PointwiseBackground,
    fw::FiniteWidthFrequencyCollision,
    model::Lorentzian,
    bg,
    response_fn,
    ω::Real,
)
    m = _to_lorentzian_spectral_model(model, fw)
    return linearize(fw, m, _pointwise_bg_adapter(bg), response_fn, ω)
end
function _linearize_fw_lorentzian_by_style(
    ::MomentumBackground,
    ::FiniteWidthFrequencyCollision,
    ::Lorentzian,
    bg,
    _response_fn,
    _ω,
)
    return throw(
        ArgumentError(
            "finite-width Lorentzian linearization requires a PointwiseBackground (got MomentumBackground of type $(typeof(bg)))",
        ),
    )
end

function linearize(
    fw::FiniteWidthFrequencyCollision,
    model::Lorentzian,
    bg;
    response=nothing,
    ω::Union{Nothing,Real}=nothing,
)
    return _linearize_fw_lorentzian_by_style(
        background_style(bg), fw, model, bg, response, ω
    )
end

# Extend `collision_kernel(S::QExpr, order; spectral=...)` cleanly with zero type instability
function _collision_kernel_from_qexpr(
    S::QExpr, O::Int, target, resolved_only::Bool, ::Nothing
)
    G = _lower_to_coordinate_propagator(S, O; target)
    GF = fourier_transform(G)
    ΣF = SelfEnergy(GF)
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    KΣ = kinetic_expression(ΣW)
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    R = reduce_frequencies(SD)
    if resolved_only
        occ = reduce_occupations(R)
        q = quotient_momenta(occ)
        return collision_kernel(q)
    end
    return collision_kernel(R)
end

function _collision_kernel_from_qexpr(
    S::QExpr, O::Int, target, resolved_only::Bool, ::Type{<:AbstractSpectralModel}
)
    resolved_only && throw(
        ArgumentError(
            "resolved_only=true is only supported for quasiparticle collision_kernel (spectral=nothing)",
        ),
    )
    G = _lower_to_coordinate_propagator(S, O; target)
    GF = fourier_transform(G)
    ΣF = SelfEnergy(GF)
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    KΣ = kinetic_expression(ΣW)
    I = off_shell_collision(KΣ)
    SD = spectral_dispersive(I)
    return finite_width_frequency_collision(SD)
end

# Note: ContourBlock (with contour-specific KeldyshStorage/KPStorage/OTOCStorage) is in
# `src/contours/contour_core.jl`, and scalar/matrix WignerJet is in `src/kinetics/wigner_jet.jl`.
