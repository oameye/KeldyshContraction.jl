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
    component(x, which::Symbol)
    component(block::ContourBlock, b1::BranchId, b2::BranchId)

Select a semantic component from any multi-component Keldysh object:
- Two-point [`DiagramExpr`](@ref): `:R`/`:retarded`, `:A`/`:advanced`, `:K`/`:keldysh`,
  `:lesser`, `:greater`, `:M`/`:matsubara`, `:rm`/`:right_mixing`, `:lm`/`:left_mixing`.
- [`ContourBlock`](@ref): `:R`, `:A`, `:K`, `:lesser`, `:greater`, `:matsubara`,
  `:right_mixing`, `:left_mixing`, or a pair of [`BranchId`](@ref) branches (`Forward`,
  `Backward`, `Matsubara`).
- `NambuSelfEnergy`: `:normal`, `:anomalous`, `:anomalous_bar`, `:normal_transpose`.
- Affine collision containers: `:offset` or `:distribution`.
- Finite-width linearizations: `:total`, `:occupation`, or `:spectral`.
"""
function component(collision::AffineCollision, which::Symbol)
    if which === :offset
        return collision_offset(collision)
    elseif which === :distribution
        return collision_distribution_coefficient(collision)
    end
    return throw(
        ArgumentError(
            "unknown affine collision component :$which; expected :offset or :distribution"
        ),
    )
end

function component(response::FiniteWidthLinearization, which::Symbol)
    if which === :total
        return response.terms
    elseif which === :occupation
        return response.occupation
    elseif which === :spectral
        return response.spectral
    end
    return throw(
        ArgumentError(
            "unknown finite-width linearization component :$which; expected :total, :occupation, or :spectral",
        ),
    )
end

#########################
#  Unified `evaluate`, `linearize`, `project`
#########################

"""
    evaluate(x, args...; kwargs...)

Evaluate a symbolic momentum, kinematic polynomial, occupation polynomial, linearized
collision kernel, spectral self-energy kernel, [`Lorentzian`](@ref) spectral model, or
finite-width collision expression at supplied numerical or symbolic data.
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

Linearize an occupation polynomial, [`CollisionKernel`](@ref), collision moment projection,
or finite-width collision expression around a background state `bg` (any object implementing
[`BackgroundStyle`](@ref), including a plain `Number`, `Dict`, `Function`, or custom type).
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
project(kernel::_MomentProjectablePublic, ::EnergyMoment) = energy_moment_projection(kernel)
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
#  Public CAS Protocol Docstrings
#########################

@doc "Forward real-time contour branch tag (`fold=1, slot=+1`)." Forward
@doc "Backward real-time contour branch tag (`fold=1, slot=-1`)." Backward
@doc "Vertical imaginary-time Matsubara branch tag (`fold=0, slot=0`)." Matsubara
@doc "Self-conjugate real bosonic field kind (`Boson(real=true)`)." RealBoson
@doc "Self-conjugate Majorana fermionic field kind (`Fermion(real=true)`)." Majorana
@doc "Faddeev-Popov ghost field kind (Grassmann exchange with periodic KMS)." Ghost
@doc "Quenched disorder auxiliary field kind (static, elastic `ω_q = 0`)." QuenchedDisorder
@doc "Martin-Siggia-Rose classical stochastic response field kind." MSRField
@doc "Popov-Fedotov auxiliary spin fermion field kind (twisted KMS)." PopovFedotov
@doc "Return the exchange statistics trait (`CommutingExchange` or `GrassmannExchange`) of a field kind or family." exchange_statistics
@doc "Return the KMS thermal periodicity trait of a field kind or family." kms_statistics
@doc "Return the causal propagator structure trait of a field kind or family." causal_structure
@doc "Return the field conjugation trait (`ComplexConjugation` or `RealConjugation`) of a field kind or family." conjugation_structure
@doc "Return the tuple of [`BranchId`](@ref) branches belonging to an [`AbstractContour`](@ref)." branches
@doc "Return the contour integration sign (`+1`, `-1`, `-im`) of branch `b` on contour `c`." branch_sign
@doc "Return the contour ordering sign (`-1`, `0`, `+1`) between branches `b1` and `b2` on contour `c`." contour_order
@doc "Return the exact 2x2 unbarred field rotation matrix `U_B` for `(contour, basis, is_fermion, is_real)`." unbarred_rotation_matrix
@doc "Return the exact 2x2 barred field rotation matrix `Ū_B` for `(contour, basis, is_fermion, is_real)`." barred_rotation_matrix
@doc "Auto-derive exact `BasisNormalization` factors (`gk_scale`, `gr_scale`, `ga_scale`, `sigmak_to_phys`) from `(U_B, Ū_B)`." basis_normalization
@doc "Enum module classifying contour branch kinds (`Unbranched`, `Contour`, `Rotated`, `Imaginary`)." BranchKind
@doc "Enum module classifying directed propagator causality (`NonCausal`, `Forward`, `Backward`)." CausalDirection
@doc "Enum module classifying internal propagator lines (`Bare`, `Full`, `Resummed`, `Kernel`, `Disorder`, `Custom`)." LineRole
@doc "Functional differentiation operator on `DiagramExpr`, `QExpr`, and `Action` (for example `δ(Γ2, G(ϕ))` or `δ(Σ, A; mode=:partial)`)." δ
