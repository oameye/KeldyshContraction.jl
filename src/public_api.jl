############################################################
#  Unified Public API Layer & Kinetic Protocol Dispatch
############################################################

#########################
#  Core Inspection Docs
#########################

@doc """
    matrix(x)

Assemble the 2x2 Keldysh matrix of a two-point [`DiagramExpr`](@ref),
[`ContourBlock`](@ref), or `NambuSelfEnergy`, or return the numeric matrix of a
projected collision operator.
""" matrix

@doc """
    wigner_transform(x; gradient_order=Val(0))

Transform a coordinate- or momentum-space [`DiagramExpr`](@ref) to Wigner representation
(`gradient_order = Val(0)`, `Val(1)`, or `Val(2)`).
""" wigner_transform

#########################
#  Unified `component` for Kinetic / Finite-Width Containers
#########################

"""
    component(x, which)
    component(block::ContourBlock, b1::BranchId, b2::BranchId)

Select a semantic component from any multi-component Keldysh object using a concrete
[`AbstractComponent`](@ref) selector (type or instance) or [`Matsubara`](@ref).

Supported targets:
- Two-point [`DiagramExpr`](@ref): [`Retarded`](@ref), [`Advanced`](@ref), [`Keldysh`](@ref),
  [`Lesser`](@ref), [`Greater`](@ref), [`TimeOrdered`](@ref), [`AntiTimeOrdered`](@ref),
  [`Matsubara`](@ref), [`RightMixing`](@ref), [`LeftMixing`](@ref), [`Formal`](@ref).
- [`ContourBlock`](@ref): [`Retarded`](@ref), [`Advanced`](@ref), [`Keldysh`](@ref),
  [`Lesser`](@ref), [`Greater`](@ref), [`Matsubara`](@ref), [`RightMixing`](@ref),
  [`LeftMixing`](@ref), [`Wightman`](@ref), or a pair of [`BranchId`](@ref) branches
  (`Forward`, `Backward`, `Matsubara`).
- [`NambuSelfEnergy`](@ref): [`NormalBlock`](@ref), [`AnomalousBlock`](@ref),
  [`AnomalousBarBlock`](@ref), [`NormalTransposeBlock`](@ref).
- Affine collision containers: [`OffsetComponent`](@ref) or [`DistributionComponent`](@ref).
- Finite-width linearizations: [`TotalComponent`](@ref), [`OccupationComponent`](@ref), or
  [`SpectralComponent`](@ref).
"""
component(collision::AffineCollision, ::OffsetComponent) = collision_offset(collision)
function component(collision::AffineCollision, ::DistributionComponent)
    return collision_distribution_coefficient(collision)
end
function component(collision::AffineCollision, which::AbstractComponent)
    return throw(
        ArgumentError(
            "unknown affine collision component $(typeof(which)); expected OffsetComponent or DistributionComponent",
        ),
    )
end
function component(collision::AffineCollision, which::NonInstanceComponentArg)
    return component(collision, as_component(which))
end
Base.getindex(collision::AffineCollision, which::ComponentArg) = component(collision, which)

component(response::FiniteWidthLinearization, ::TotalComponent) = response.terms
component(response::FiniteWidthLinearization, ::OccupationComponent) = response.occupation
component(response::FiniteWidthLinearization, ::SpectralComponent) = response.spectral
function component(response::FiniteWidthLinearization, which::AbstractComponent)
    return throw(
        ArgumentError(
            "unknown finite-width linearization component $(typeof(which)); expected TotalComponent, OccupationComponent, or SpectralComponent",
        ),
    )
end
function component(response::FiniteWidthLinearization, which::NonInstanceComponentArg)
    return component(response, as_component(which))
end
function Base.getindex(response::FiniteWidthLinearization, which::ComponentArg)
    return component(response, which)
end

#########################
#  Unified `evaluate`, `linearize`, `project`
#########################

"""
    evaluate(x, args...; kwargs...)

Evaluate a symbolic momentum, occupation polynomial, linearized collision kernel,
[`Lorentzian`](@ref) spectral model, or finite-width collision expression.

Supports numerical or symbolic inputs as well as custom [`BackgroundStyle`](@ref) and
[`AbstractSpectralModel`](@ref) extensions.
"""
evaluate(m::LinearMomentum, basis_momenta) = evaluate_linear_momentum(m, basis_momenta)
function evaluate(poly::MomentumPolynomial, basis_momenta)
    return evaluate_kinematic_factor(poly, basis_momenta)
end
function evaluate(poly::OccupationPolynomial, bg::PointwiseOccupationBackground)
    return evaluate_occupation_polynomial(poly, bg)
end
function evaluate(
    poly::OccupationPolynomial, bg::MomentumOccupationBackground, basis_momenta
)
    return evaluate_occupation_polynomial(poly, bg, basis_momenta)
end
function evaluate(lin::OccupationLinearization, bg::PointwiseOccupationBackground)
    return evaluate_occupation_linearization(lin, bg)
end
function evaluate(
    lin::OccupationLinearization, bg::MomentumOccupationBackground, basis_momenta
)
    return evaluate_occupation_linearization(lin, bg, basis_momenta)
end
function evaluate(kernel::LinearizedCollisionKernel, bg::OccupationBackground)
    return evaluate_collision_background(kernel, bg)
end
function evaluate(kernel::SpectralSelfEnergyKernel, bg::OccupationBackground)
    return evaluate_spectral_self_energy_background(kernel, bg)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    freq::FixedFrequency,
)
    return evaluate_finite_width_collision(collision, model, freq.ω)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    ω_external::Real,
)
    return evaluate_finite_width_collision(collision, model, ω_external)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    ::IntegrateExternal,
)
    return evaluate_external_finite_width_collision(collision, model)
end
evaluate(data::LorentzianSpectralData, ω::Real) = lorentzian_spectral_value(data, ω)

"""
    linearize(kernel[, bg])
    linearize(projection[, bg])
    linearize(fw::FiniteWidthFrequencyCollision, model::Lorentzian, bg; response=nothing, ω=nothing)

Linearize an occupation polynomial, [`CollisionKernel`](@ref), moment projection, or
finite-width collision expression around a background `bg`.

Accepts any object implementing [`BackgroundStyle`](@ref), including a plain `Number`,
`Dict`, `Function`, or custom distribution type.
"""
linearize(poly::OccupationPolynomial) = occupation_linearization(poly)
linearize(kernel::CollisionKernel) = linearize_collision_kernel(kernel)
function linearize(kernel::CollisionKernel, bg::OccupationBackground)
    return linearize_collision_kernel(kernel, bg)
end
linearize(projection::CollisionMomentProjection) = linearize_collision_moment(projection)
function linearize(projection::CollisionMomentProjection, bg::OccupationBackground)
    return linearize_collision_moment(projection, bg)
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    freq::FixedFrequency,
) where {M<:Real,S<:Statistics}
    return linearize_finite_width_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S), freq.ω
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ω_external::Real,
) where {M<:Real,S<:Statistics}
    return linearize_finite_width_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S), ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ::IntegrateExternal,
) where {M<:Real,S<:Statistics}
    return linearize_external_spectral_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S)
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    freq::FixedFrequency,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_finite_width_collision(collision, model, background, response, freq.ω)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    ω_external::Real,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_finite_width_collision(
        collision, model, background, response, ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    ::IntegrateExternal,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_external_spectral_collision(collision, model, background, response)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    freq::FixedFrequency,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_finite_width_collision(collision, model, background, response, freq.ω)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    ω_external::Real,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_finite_width_collision(
        collision, model, background, response, ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    ::IntegrateExternal,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_external_spectral_collision(collision, model, background, response)
end

const _MomentProjectablePublic = Union{
    _MomentProjectableCollision,LinearizedCollisionIntegrandKernel
}

"""
    project(kernel, ::NumberMoment)
    project(kernel, ::EnergyMoment)
    project(kernel, descriptor)
    project(linearized, modes::Tuple{Vararg{Pair}}; grid=nothing, value_type=Float64)

Project a collision kernel onto a moment or a linearized collision operator onto a finite
Galerkin matrix.
"""
project(kernel::_MomentProjectablePublic, ::NumberMoment) = number_moment_projection(kernel)
function project(kernel::_MomentProjectablePublic, ::Type{NumberMoment})
    return number_moment_projection(kernel)
end
project(kernel::_MomentProjectablePublic, ::EnergyMoment) = energy_moment_projection(kernel)
function project(kernel::_MomentProjectablePublic, ::Type{EnergyMoment})
    return energy_moment_projection(kernel)
end
function project(kernel::_MomentProjectablePublic, descriptor)
    return project_collision_moment(kernel, descriptor)
end
function project(
    kernel_or_response::Union{BackgroundLinearizedCollisionKernel,FiniteWidthLinearization},
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional,
)
    return projected_collision_matrix(kernel_or_response, basis, closure, functional)
end
function project(
    kernel::LinearizedCollisionIntegrandKernel,
    basis::CollisionProjectionBasis,
    closure::MomentumPerturbationClosure,
    functional::MomentumProjectionFunctional,
)
    return projected_collision_matrix(kernel, basis, closure, functional)
end
function project(
    kernel_or_response::Union{BackgroundLinearizedCollisionKernel,FiniteWidthLinearization},
    left::Tuple,
    right::Tuple,
    closure_fn::F1,
    functional_fn::F2,
    ::Type{A}=Float64,
    ::Type{V}=Float64,
) where {F1,F2,A<:Number,V<:Number}
    return projected_collision_matrix(
        kernel_or_response,
        CollisionProjectionBasis(left, right),
        CollisionPerturbationClosure(closure_fn, A),
        CollisionProjectionFunctional(functional_fn, V),
    )
end
function project(
    kernel::LinearizedCollisionIntegrandKernel,
    left::Tuple,
    right::Tuple,
    closure_fn::F1,
    functional_fn::F2,
    ::Type{A}=Float64,
    ::Type{V}=Float64,
) where {F1,F2,A<:Number,V<:Number}
    return projected_collision_matrix(
        kernel,
        CollisionProjectionBasis(left, right),
        MomentumPerturbationClosure(closure_fn, A),
        MomentumProjectionFunctional(functional_fn, V),
    )
end

#########################
#  Block-Syntax Macro Methods (`@params begin ... end`, `@dims begin ... end`)
#########################

function _expand_params_decl(p)
    if p isa Symbol
        return :($(esc(p)) = param_var($(QuoteNode(p)); complex=false)), esc(p)
    elseif p isa Expr && p.head === :(::) && length(p.args) == 2
        pname, ptype = p.args
        pname isa Symbol ||
            throw(ArgumentError("@params name must be a symbol, got $pname"))
        is_c = if ptype === :Complex
            true
        elseif ptype === :Real
            false
        else
            throw(ArgumentError("@params type annotation must be Real or Complex, got $ptype"))
        end
        return :($(esc(pname)) = param_var($(QuoteNode(pname)); complex=$is_c)), esc(pname)
    else
        throw(ArgumentError("invalid @params declaration: $p"))
    end
end

macro params(arg::Expr)
    raw = if arg.head === :block
        filter(x -> !(x isa LineNumberNode), arg.args)
    else
        Any[arg]
    end
    defs = Expr[]
    names = Expr[]
    sizehint!(defs, length(raw))
    sizehint!(names, length(raw))
    for p in raw
        def, name = _expand_params_decl(p)
        push!(defs, def)
        push!(names, name)
    end
    return Expr(:block, defs..., :(tuple($(names...))))
end

macro dims(arg::Expr)
    raw = if arg.head === :block
        filter(x -> !(x isa LineNumberNode), arg.args)
    else
        throw(ArgumentError("@dims expects bare variable symbols, got $arg"))
    end
    defs = map(raw) do s
        s isa Symbol || throw(ArgumentError("@dims expects bare variable symbols, got $s"))
        return :($(esc(s)) = dim_var($(QuoteNode(s))))
    end
    names = map(esc, raw)
    return Expr(:block, defs..., :(tuple($(names...))))
end

#########################
#  Public CAS Protocol Docstrings
#########################

@doc """
    Forward

Forward real-time contour branch tag (`fold=1, slot=+1`).
""" Forward
@doc """
    Backward

Backward real-time contour branch tag (`fold=1, slot=-1`).
""" Backward
@doc """
    Matsubara

Vertical imaginary-time Matsubara branch tag (`fold=0, slot=0`).
""" Matsubara
@doc """
    RealBoson

Self-conjugate real bosonic field kind (`Boson(real=true)`).
""" RealBoson
@doc """
    Majorana

Self-conjugate Majorana fermionic field kind (`Fermion(real=true)`).
""" Majorana
@doc """
    Ghost

Faddeev-Popov ghost field kind (Grassmann exchange with periodic KMS).
""" Ghost
@doc """
    QuenchedDisorder

Quenched disorder auxiliary field kind (static, elastic `ω_q = 0`).
""" QuenchedDisorder
@doc """
    MSRField

Martin-Siggia-Rose classical stochastic response field kind.
""" MSRField
@doc """
    PopovFedotov

Popov-Fedotov auxiliary spin fermion field kind (twisted KMS).
""" PopovFedotov
@doc """
    exchange_statistics(x)

Return the exchange statistics trait (`CommutingExchange` or `GrassmannExchange`) of a field kind or family.
""" exchange_statistics
@doc """
    kms_statistics(x)

Return the KMS thermal periodicity trait of a field kind or family.
""" kms_statistics
@doc """
    causal_structure(x)

Return the causal propagator structure trait of a field kind or family.
""" causal_structure
@doc """
    conjugation_structure(x)

Return the field conjugation trait (`ComplexConjugation` or `RealConjugation`) of a field kind or family.
""" conjugation_structure
@doc """
    branches(c::AbstractContour)

Return the tuple of [`BranchId`](@ref) branches belonging to an [`AbstractContour`](@ref).
""" branches
@doc """
    branch_sign(c::AbstractContour, b::BranchId)

Return the contour integration sign (`+1`, `-1`, `-im`) of branch `b` on contour `c`.
""" branch_sign
@doc """
    contour_order(c::AbstractContour, b1::BranchId, b2::BranchId)

Return the contour ordering sign (`-1`, `0`, `+1`) between branches `b1` and `b2` on contour `c`.
""" contour_order
@doc """
    unbarred_rotation_matrix(contour, basis, is_fermion::Bool, is_real::Bool)

Return the exact 2x2 unbarred field rotation matrix `U_B` for `(contour, basis, is_fermion, is_real)`.
""" unbarred_rotation_matrix
@doc """
    barred_rotation_matrix(contour, basis, is_fermion::Bool, is_real::Bool)

Return the exact 2x2 barred field rotation matrix `Ū_B` for `(contour, basis, is_fermion, is_real)`.
""" barred_rotation_matrix
@doc """
    basis_normalization(contour, basis; is_fermion=false, is_real=false)

Auto-derive exact [`BasisNormalization`](@ref) factors (`gk_scale`, `gr_scale`, `ga_scale`, `sigmak_to_phys`) from `(U_B, Ū_B)`.
""" basis_normalization
@doc """
    BranchKind

Enum module classifying contour branch kinds (`Unbranched`, `Contour`, `Rotated`, `Imaginary`).
""" BranchKind
@doc """
    CausalDirection

Enum module classifying directed propagator causality (`NonCausal`, `Forward`, `Backward`).
""" CausalDirection
@doc """
    LineRole

Enum module classifying internal propagator lines (`Bare`, `Full`, `Resummed`, `Kernel`, `Disorder`, `Custom`).
""" LineRole
@doc """
    Orientation

Enum module classifying path-integral field orientation (`Unbarred`, `Barred`).
""" Orientation
@doc """
    FieldStatistics

Enum module classifying quantum field exchange statistics (`Bosonic`, `Fermionic`).
""" FieldStatistics
@doc """
    FieldKindTag

Enum module tagging built-in field species (`Boson`, `RealBoson`, `Fermion`, `Majorana`, `Ghost`, `QuenchedDisorder`, `MSR`, `PopovFedotov`).
""" FieldKindTag
@doc """
    MetricKind

Enum module classifying metric signatures on an [`IndexSpace`](@ref) (`None`, `Euclidean`, `MinkowskiMostlyMinus`, `MinkowskiMostlyPlus`, `Symplectic`).
""" MetricKind
@doc """
    IndexVariance

Enum module classifying covariant/contravariant variance on a [`SymIndex`](@ref) (`SelfDual`, `Lower`, `Upper`).
""" IndexVariance
@doc """
    apply_tensor_rule!(rule::AbstractTensorRule, worklist, atoms, coeff, ctx::ContractionContext) -> Bool

Attempt to apply tensor contraction `rule` to monomial `(atoms, coeff)`, pushing reduced terms onto `worklist`.
""" apply_tensor_rule!
@doc """
    δ(expr, target; mode=VariationMode.Total)

Functional differentiation operator on [`DiagramExpr`](@ref), [`QExpr`](@ref), and [`Action`](@ref).
""" δ
