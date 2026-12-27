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
    return OccupationBackground(atom -> Float64(background_value(bg, atom)), Float64)
end

function _momentum_bg_adapter(bg::MomentumOccupationBackground)
    return bg
end
function _momentum_bg_adapter(bg)
    return OccupationBackground(
        (family, p) -> Float64(background_value(bg, family, p)), Float64, Val(:momentum)
    )
end

function _evaluate_occupation_poly_by_style(
    ::PointwiseBackground, poly::OccupationPolynomial, bg
)
    return evaluate_occupation_polynomial(poly, _pointwise_bg_adapter(bg))
end
function _evaluate_occupation_poly_by_style(
    ::PointwiseBackground, poly::OccupationPolynomial, bg, _basis_momenta
)
    return evaluate_occupation_polynomial(poly, _pointwise_bg_adapter(bg))
end
function _evaluate_occupation_poly_by_style(
    ::MomentumBackground, poly::OccupationPolynomial, bg
)
    return OccupationPolynomialIntegrand(poly, _momentum_bg_adapter(bg))
end
function _evaluate_occupation_poly_by_style(
    ::MomentumBackground, poly::OccupationPolynomial, bg, basis_momenta
)
    return evaluate_occupation_polynomial(poly, _momentum_bg_adapter(bg), basis_momenta)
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

function project(
    ::LinearizedCollisionIntegrandKernel, ::Tuple{Vararg{Pair}}; value_type::Type{V}=Float64
) where {V<:Number}
    return throw(
        ArgumentError(
            "Galerkin pair projection requires a pointwise BackgroundLinearizedCollisionKernel or FiniteWidthLinearization; evaluate the momentum-dependent integrand over a quadrature grid first",
        ),
    )
end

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
function _lorentzian_line_data(m::Lorentzian, line)::LorentzianSpectralData{Float64}
    e = m.energy isa Number ? Float64(m.energy) : Float64(m.energy(line))
    g = m.width isa Number ? Float64(m.width) : Float64(m.width(line))
    z = m.weight isa Number ? Float64(m.weight) : Float64(m.weight(line))
    return LorentzianSpectralData{Float64}(e, g, z)
end

function _to_lorentzian_spectral_model(
    m::Lorentzian{T,T,T}, fw::FiniteWidthFrequencyCollision
) where {T<:Real}
    return LorentzianSpectralModel(
        LorentzianSpectralData{T}(m.energy, m.width, m.weight), fw
    )
end
function _to_lorentzian_spectral_model(m::Lorentzian, fw::FiniteWidthFrequencyCollision)
    return LorentzianSpectralModel(line -> _lorentzian_line_data(m, line), fw, Float64)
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

############################################################
# 3. Open AbstractContour & ContourBlock
############################################################

"""
    AbstractContour

Open abstract supertype for time-contour geometries in non-equilibrium Green's function
algebra. Built-in contours are [`KeldyshContour`](@ref) (two-branch real-time Schwinger-Keldysh)
and [`KonstantinovPerelContour`](@ref) (three-branch real-time plus imaginary-time Matsubara
contour of inverse temperature `β`).
"""
abstract type AbstractContour end

"""Two-branch real-time Schwinger-Keldysh contour (`t_0 -> -∞`, no vertical Matsubara track)."""
struct KeldyshContour <: AbstractContour end

"""
    KonstantinovPerelContour(β)

Three-branch Konstantinov-Perel (Schwinger-Keldysh-Matsubara) contour with vertical
imaginary-time track `[0, β]` at inverse temperature `β > 0`.
"""
struct KonstantinovPerelContour{T<:Real} <: AbstractContour
    β::T
    function KonstantinovPerelContour{T}(β::T) where {T<:Real}
        β > zero(T) ||
            throw(ArgumentError("inverse temperature β must be positive, got $β"))
        return new{T}(β)
    end
end
KonstantinovPerelContour(β::T) where {T<:Real} = KonstantinovPerelContour{T}(β)

Base.isequal(a::KonstantinovPerelContour, b::KonstantinovPerelContour) = isequal(a.β, b.β)
Base.:(==)(a::KonstantinovPerelContour, b::KonstantinovPerelContour) = isequal(a, b)
function Base.hash(c::KonstantinovPerelContour, h::UInt)
    return hash(KonstantinovPerelContour, hash(c.β, h))
end
Base.show(io::IO, ::KeldyshContour) = write(io, "KeldyshContour()")
function Base.show(io::IO, c::KonstantinovPerelContour)
    return write(io, "KonstantinovPerelContour(β=", string(c.β), ")")
end

"""
    ContourBlock(contour, S; retarded, advanced, lesser, greater[, matsubara, right_mixing, left_mixing])

Concrete contour-dispatched Keldysh/Konstantinov-Perel Green's function or self-energy
block parameterized by an [`AbstractContour`](@ref) `C` and statistics `S`.
"""
struct ContourBlock{C<:AbstractContour,S<:Statistics,T}
    contour::C
    block::MatsubaraKeldyshBlock{S,T}
end

"""Return the [`AbstractContour`](@ref) carried by a [`ContourBlock`](@ref)."""
contour(G::ContourBlock) = G.contour
statistics(::ContourBlock{C,S}) where {C,S} = S

function _empty_thermal_component(ref::AbstractMatrix)
    return similar(ref, 0, 0)
end
_empty_thermal_component(ref) = zero(ref)

function _empty_right_mixing(ref::AbstractMatrix)
    return similar(ref, size(ref, 1), 0)
end
_empty_right_mixing(ref) = zero(ref)

function _empty_left_mixing(ref::AbstractMatrix)
    return similar(ref, 0, size(ref, 2))
end
_empty_left_mixing(ref) = zero(ref)

@inline _as_block_storage(x::Matrix) = x
@inline _as_block_storage(x::AbstractMatrix) = Matrix(x)
@inline _as_block_storage(x) = x

function ContourBlock(
    c::KeldyshContour,
    ::Type{S};
    retarded,
    advanced,
    lesser,
    greater=lesser + (retarded - advanced),
) where {S<:Statistics}
    r = _as_block_storage(retarded)
    a = _as_block_storage(advanced)
    l = _as_block_storage(lesser)
    g = _as_block_storage(greater)
    m = _empty_thermal_component(r)
    rm = _empty_right_mixing(r)
    lm = _empty_left_mixing(r)
    blk = MatsubaraKeldyshBlock(
        S;
        retarded=r,
        advanced=a,
        lesser=l,
        greater=g,
        matsubara=m,
        right_mixing=rm,
        left_mixing=lm,
    )
    return ContourBlock{KeldyshContour,S,typeof(blk.retarded)}(c, blk)
end

function ContourBlock(
    c::KonstantinovPerelContour{B},
    ::Type{S};
    retarded,
    advanced,
    lesser,
    greater=lesser + (retarded - advanced),
    matsubara,
    right_mixing=_default_right_mixing(retarded, matsubara),
    left_mixing=_default_left_mixing(retarded, matsubara),
) where {B<:Real,S<:Statistics}
    r = _as_block_storage(retarded)
    a = _as_block_storage(advanced)
    l = _as_block_storage(lesser)
    g = _as_block_storage(greater)
    m = _as_block_storage(matsubara)
    rm = _as_block_storage(right_mixing)
    lm = _as_block_storage(left_mixing)
    blk = MatsubaraKeldyshBlock(
        S;
        retarded=r,
        advanced=a,
        lesser=l,
        greater=g,
        matsubara=m,
        right_mixing=rm,
        left_mixing=lm,
    )
    return ContourBlock{KonstantinovPerelContour{B},S,typeof(blk.retarded)}(c, blk)
end

function Base.isequal(a::ContourBlock, b::ContourBlock)
    return statistics(a) === statistics(b) &&
           isequal(a.contour, b.contour) &&
           isequal(a.block, b.block)
end
function Base.:(==)(a::ContourBlock, b::ContourBlock)
    return statistics(a) === statistics(b) && a.contour == b.contour && a.block == b.block
end
Base.hash(G::ContourBlock, h::UInt) = hash(ContourBlock, hash(G.block, hash(G.contour, h)))

Base.eltype(::Type{ContourBlock{C,S,T}}) where {C,S,T} = T
function Base.zero(G::ContourBlock{C,S,T}) where {C,S,T}
    return ContourBlock{C,S,T}(G.contour, zero(G.block))
end
Base.iszero(G::ContourBlock) = iszero(G.block)
Base.:-(G::ContourBlock{C,S,T}) where {C,S,T} = ContourBlock{C,S,T}(G.contour, -G.block)
function Base.:*(c::Number, G::ContourBlock{C,S}) where {C,S}
    blk = c * G.block
    return ContourBlock{C,S,typeof(blk.retarded)}(G.contour, blk)
end
Base.:*(G::ContourBlock, c::Number) = c * G

function _promote_same_contour(a::KeldyshContour, ::KeldyshContour)
    return a
end
function _promote_same_contour(
    a::KonstantinovPerelContour{B1}, b::KonstantinovPerelContour{B2}
) where {B1<:Real,B2<:Real}
    a.β == b.β || throw(
        ArgumentError(
            "KonstantinovPerelContour inverse temperatures do not match: $(a.β) != $(b.β)",
        ),
    )
    B = promote_type(B1, B2)
    return KonstantinovPerelContour{B}(convert(B, a.β))
end

function Base.:+(a::ContourBlock{C1,S}, b::ContourBlock{C2,S}) where {C1,C2,S}
    c = _promote_same_contour(a.contour, b.contour)
    blk = a.block + b.block
    return ContourBlock{typeof(c),S,typeof(blk.retarded)}(c, blk)
end
function Base.:-(a::ContourBlock{C1,S}, b::ContourBlock{C2,S}) where {C1,C2,S}
    c = _promote_same_contour(a.contour, b.contour)
    blk = a.block - b.block
    return ContourBlock{typeof(c),S,typeof(blk.retarded)}(c, blk)
end
function Base.isapprox(
    a::ContourBlock{C1,S}, b::ContourBlock{C2,S}; kwargs...
) where {C1,C2,S}
    a.contour == b.contour || return false
    return isapprox(a.block, b.block; kwargs...)
end

function component(G::ContourBlock{KeldyshContour}, which::Symbol)
    if which in (:matsubara, :M, :right_mixing, :left_mixing, Symbol("⌉"), Symbol("⌈"))
        throw(
            ArgumentError(
                "component :$which does not exist on KeldyshContour (no vertical Matsubara branch)",
            ),
        )
    end
    return component(G.block, which)
end
component(G::ContourBlock, which::Symbol) = component(G.block, which)

function component(
    G::ContourBlock{KeldyshContour}, b1::ContourBranch.T, b2::ContourBranch.T
)
    if b1 === ContourBranch.Matsubara || b2 === ContourBranch.Matsubara
        throw(ArgumentError("ContourBranch.Matsubara does not exist on KeldyshContour"))
    end
    return component(G.block, b1, b2)
end
function component(G::ContourBlock, b1::ContourBranch.T, b2::ContourBranch.T)
    return component(G.block, b1, b2)
end
function Base.getindex(G::ContourBlock, b1::ContourBranch.T, b2::ContourBranch.T)
    return component(G, b1, b2)
end
matrix(G::ContourBlock) = matrix(G.block)

"""
    restrict_contour(G::ContourBlock, ::KeldyshContour)

Restrict a three-branch Konstantinov-Perel [`ContourBlock`](@ref) to the two-branch
real-time [`KeldyshContour`](@ref) (dropping vertical Matsubara and mixing branches).
"""
function restrict_contour(
    G::ContourBlock{C,S}, c::KeldyshContour
) where {C<:AbstractContour,S<:Statistics}
    return ContourBlock(
        c,
        S;
        retarded=G.block.retarded,
        advanced=G.block.advanced,
        lesser=G.block.lesser,
        greater=G.block.greater,
    )
end

function langreth_product(
    A::ContourBlock{KeldyshContour,S},
    B::ContourBlock{KeldyshContour,S};
    real_mul::F1=*,
    matsubara_mul::F2=*,
    mixing_prefactor=-im,
) where {S<:Statistics,F1,F2}
    c_r = real_mul(A.block.retarded, B.block.retarded)
    c_a = real_mul(A.block.advanced, B.block.advanced)
    c_l =
        real_mul(A.block.retarded, B.block.lesser) +
        real_mul(A.block.lesser, B.block.advanced)
    c_g =
        real_mul(A.block.retarded, B.block.greater) +
        real_mul(A.block.greater, B.block.advanced)
    return ContourBlock(
        KeldyshContour(), S; retarded=c_r, advanced=c_a, lesser=c_l, greater=c_g
    )
end

function langreth_product(
    A::ContourBlock{KonstantinovPerelContour{B1},S},
    B::ContourBlock{KonstantinovPerelContour{B2},S};
    real_mul::F1=*,
    matsubara_mul::F2=*,
    mixing_prefactor=-im,
) where {B1<:Real,B2<:Real,S<:Statistics,F1,F2}
    c = _promote_same_contour(A.contour, B.contour)
    blk = langreth_product(A.block, B.block; real_mul, matsubara_mul, mixing_prefactor)
    return ContourBlock{typeof(c),S,typeof(blk.retarded)}(c, blk)
end

function _infer_contour_dtau(c::KonstantinovPerelContour, m::AbstractMatrix)
    nτ = size(m, 1)
    nτ > 0 ||
        throw(ArgumentError("KonstantinovPerelContour matsubara matrix must be non-empty"))
    return c.β / nτ
end
_infer_contour_dtau(c::KonstantinovPerelContour, _m) = c.β

function langreth_convolution(
    A::ContourBlock{KeldyshContour,S},
    B::ContourBlock{KeldyshContour,S};
    dt=1,
    dtau=nothing,
    mixing_prefactor=-im,
) where {S<:Statistics}
    real_mul = (x, y) -> dt * (x * y)
    return langreth_product(A, B; real_mul, mixing_prefactor)
end

function langreth_convolution(
    A::ContourBlock{KonstantinovPerelContour{B1},S},
    B::ContourBlock{KonstantinovPerelContour{B2},S};
    dt=1,
    dtau=nothing,
    mixing_prefactor=-im,
) where {B1<:Real,B2<:Real,S<:Statistics}
    c = _promote_same_contour(A.contour, B.contour)
    step_tau = dtau === nothing ? _infer_contour_dtau(c, A.block.matsubara) : dtau
    blk = langreth_convolution(
        A.block, B.block; dt=dt, dtau=step_tau, mixing_prefactor=mixing_prefactor
    )
    return ContourBlock{typeof(c),S,typeof(blk.retarded)}(c, blk)
end

function Base.show(io::IO, G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "}(", string(G.contour), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", G::ContourBlock{C,S}) where {C,S}
    write(io, "ContourBlock{", string(nameof(S)), "} on ", string(G.contour))
    if G.block.retarded isa AbstractMatrix
        write(io, "\n  real-time grid: ", string(size(G.block.retarded)))
        if G.contour isa KonstantinovPerelContour
            write(io, "\n  Matsubara grid: ", string(size(G.block.matsubara)))
        end
    end
    return nothing
end

############################################################
# 4. WignerJet Full Arithmetic & Short Verbs
############################################################

"""
    WignerJet(value, dX, dp)

First-order Wigner phase-space jet `(value, ∂_X, ∂_p)` supporting full jet arithmetic
(`+`, `-`, `*`, `/`, `inv`, `real`, `imag`, `conj`) so off-shell Dyson propagators compute
exact phase-space gradients automatically (`GR = inv(M + im * Γ / 2)`).
"""
const WignerJet = WignerPhaseSpaceJet

@inline _jet_neg(x::Number) = -x
@inline _jet_neg(x::Tuple) = map(-, x)
@inline _jet_neg(x::AbstractVector) = -x

@inline _jet_add(a::Number, b::Number) = a + b
@inline _jet_add(a::NTuple{N,Number}, b::NTuple{N,Number}) where {N} = map(+, a, b)
@inline function _jet_add(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
end
@inline _jet_add(a::AbstractVector, b::AbstractVector) = a + b

@inline _jet_sub(a::Number, b::Number) = a - b
@inline _jet_sub(a::NTuple{N,Number}, b::NTuple{N,Number}) where {N} = map(-, a, b)
@inline function _jet_sub(a::Tuple, b::Tuple)
    throw(
        DimensionMismatch(
            "WignerJet gradient dimensions $(length(a)) and $(length(b)) do not match"
        ),
    )
end
@inline _jet_sub(a::AbstractVector, b::AbstractVector) = a - b

@inline _jet_scale(c::Number, x::Number) = c * x
@inline _jet_scale(c::Number, x::Tuple) = map(v -> c * v, x)
@inline _jet_scale(c::Number, x::AbstractVector) = c .* x

@inline _jet_div(x::Number, c::Number) = x / c
@inline _jet_div(x::Tuple, c::Number) = map(v -> v / c, x)
@inline _jet_div(x::AbstractVector, c::Number) = x ./ c

@inline _jet_zero(x::Number) = zero(x)
@inline _jet_zero(x::Tuple) = map(zero, x)
@inline _jet_zero(x::AbstractVector) = zero(x)

@inline _jet_real(x::Number) = real(x)
@inline _jet_real(x::Tuple) = map(real, x)
@inline _jet_real(x::AbstractVector) = real.(x)

@inline _jet_imag(x::Number) = imag(x)
@inline _jet_imag(x::Tuple) = map(imag, x)
@inline _jet_imag(x::AbstractVector) = imag.(x)

@inline _jet_conj(x::Number) = conj(x)
@inline _jet_conj(x::Tuple) = map(conj, x)
@inline _jet_conj(x::AbstractVector) = conj.(x)

Base.:+(j::WignerJet) = j
Base.:-(j::WignerJet) = WignerJet(-j.value, _jet_neg(j.dX), _jet_neg(j.dp))
Base.zero(j::WignerJet) = WignerJet(zero(j.value), _jet_zero(j.dX), _jet_zero(j.dp))
Base.one(j::WignerJet) = WignerJet(one(j.value), _jet_zero(j.dX), _jet_zero(j.dp))
function Base.isapprox(a::WignerJet, b::WignerJet; kwargs...)
    return isapprox(a.value, b.value; kwargs...) &&
           all(isapprox.(a.dX, b.dX; kwargs...)) &&
           all(isapprox.(a.dp, b.dp; kwargs...))
end
function Base.:+(a::WignerJet, b::WignerJet)
    return WignerJet(a.value + b.value, _jet_add(a.dX, b.dX), _jet_add(a.dp, b.dp))
end
function Base.:-(a::WignerJet, b::WignerJet)
    return WignerJet(a.value - b.value, _jet_sub(a.dX, b.dX), _jet_sub(a.dp, b.dp))
end
Base.:+(a::WignerJet, c::Number) = WignerJet(a.value + c, a.dX, a.dp)
Base.:+(c::Number, a::WignerJet) = a + c
Base.:-(a::WignerJet, c::Number) = WignerJet(a.value - c, a.dX, a.dp)
Base.:-(c::Number, a::WignerJet) = WignerJet(c - a.value, _jet_neg(a.dX), _jet_neg(a.dp))

function Base.:*(a::WignerJet, b::WignerJet)
    return WignerJet(
        a.value * b.value,
        _jet_add(_jet_scale(a.value, b.dX), _jet_scale(b.value, a.dX)),
        _jet_add(_jet_scale(a.value, b.dp), _jet_scale(b.value, a.dp)),
    )
end
function Base.:*(c::Number, a::WignerJet)
    return WignerJet(c * a.value, _jet_scale(c, a.dX), _jet_scale(c, a.dp))
end
Base.:*(a::WignerJet, c::Number) = c * a

function Base.inv(a::WignerJet)
    iv = inv(a.value)
    s = -(iv * iv)
    return WignerJet(iv, _jet_scale(s, a.dX), _jet_scale(s, a.dp))
end

function Base.:/(a::WignerJet, c::Number)
    return WignerJet(a.value / c, _jet_div(a.dX, c), _jet_div(a.dp, c))
end
Base.:/(c::Number, a::WignerJet) = c * inv(a)
Base.:/(a::WignerJet, b::WignerJet) = a * inv(b)
Base.abs2(a::WignerJet) = real(a * conj(a))
function Base.:^(a::WignerJet, n::Integer)
    n == 0 && return one(a)
    n < 0 && return inv(a)^(-n)
    acc = a
    for _ in 2:n
        acc = acc * a
    end
    return acc
end

Base.real(a::WignerJet) = WignerJet(real(a.value), _jet_real(a.dX), _jet_real(a.dp))
Base.imag(a::WignerJet) = WignerJet(imag(a.value), _jet_imag(a.dX), _jet_imag(a.dp))
Base.conj(a::WignerJet) = WignerJet(conj(a.value), _jet_conj(a.dX), _jet_conj(a.dp))

"""
    poisson_bracket(A::WignerJet, B::WignerJet)

Evaluate the canonical Wigner Poisson bracket `{A, B}_PB = ∂_X A ⋅ ∂_p B - ∂_p A ⋅ ∂_X B`
with `ħ = 1` and canonical pairs `(X, p)` ordered so the time-frequency pair is `(t, -ω)`.
"""
poisson_bracket(A::WignerJet, B::WignerJet) = moyal_poisson_bracket(A, B)

"""
    moyal_star(A::WignerJet, B::WignerJet; order=Val(1))

Evaluate the scalar Wigner Moyal star product `A ⋆ B` (`A*B + (i/2){A, B}_PB` for
`order=Val(1)`, or `A*B` for `order=Val(0)`) with `ħ = 1` and `(t, -ω)` canonical pairing.
"""
function moyal_star(A::WignerJet, B::WignerJet; order::Val=Val(1))
    return moyal_star_product(A, B; gradient_order=order)
end

"""
    kadanoff_baym_lhs(G0_inv::WignerJet, Σ_re::WignerJet, G_K::WignerJet, Σ_K::WignerJet, G_re::WignerJet)

Evaluate the first-order Kadanoff-Baym Wigner gradient left-hand side
`{G0_inv - Σ_re, G_K}_PB - {Σ_K, G_re}_PB` (with `ħ = 1` and `(t, -ω)` canonical pairing),
including the Botermans-Malfliet off-shell backflow term.
"""
function kadanoff_baym_lhs(
    G0_inv::WignerJet, Σ_re::WignerJet, G_K::WignerJet, Σ_K::WignerJet, G_re::WignerJet
)
    return kadanoff_baym_gradient_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re)
end
