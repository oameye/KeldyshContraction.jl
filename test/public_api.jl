using KeldyshContraction, Test
import KeldyshContraction as KC

function is_exported(name)
    return if VERSION >= v"1.11"
        Base.isexported(KC, name)
    else
        name in names(KC; all=false, imported=false)
    end
end

@testset "declared public API" begin
    # Ordinary workflow names are imported by `using KeldyshContraction`.
    for name in (
        :InteractionLagrangian,
        :ChargedInteractionLagrangian,
        :TwoPIEffectiveAction,
        :Mixed,
        :DressedPropagator,
        :SelfEnergy,
        :fourier_transform,
        :wigner_transform,
        :kinetic_expression,
        :off_shell_collision_expression,
        :spectral_dispersive_collision,
        :reduce_frequency_collision,
        :occupation_reduced_expression,
        :quotient_loop_momenta,
        :collision_kernel,
    )
        @test is_exported(name)
    end

    # Qualified public names are semantic inspection used by the manual and canonical examples.
    for name in (
        :Regularisation,
        :LinearMomentum,
        :OffShellCollisionExpression,
        :OccupationLinearization,
        :LinearizedCollisionKernel,
        :CollisionMomentProjection,
        :NumberMoment,
        :EnergyMoment,
        :OccupationBackground,
        :MomentumOccupationBackground,
        :OccupationPolynomialIntegrand,
        :OccupationLinearizationIntegrand,
        :BackgroundOccupationLinearization,
        :BackgroundLinearizedCollisionKernel,
        :LinearizedCollisionIntegrandKernel,
        :SpectralSelfEnergyIntegrandKernel,
        :field_families,
        :field_charge,
        :target_family,
        :parameters,
        :matrix,
        :order,
        :statistics,
        :gradient_order,
        :wigner_context,
        :keldysh_component,
        :retarded_component,
        :advanced_component,
        :collision_offset,
        :collision_distribution_coefficient,
        :evaluate_linear_momentum,
        :kinematic_factor,
        :frequency_support,
        :reduced_regular_terms,
        :reduced_blocked_terms,
        :reduced_trotter_terms,
        :collision_kernel_terms,
        :occupation_linearization_terms,
        :linearized_collision_terms,
        :moment_test_function,
        :projected_collision,
        :occupation_background_value,
        :evaluate_occupation_polynomial,
        :background_occupation_linearization_terms,
        :evaluate_occupation_linearization,
        :background_linearized_collision_terms,
        :evaluate_collision_background,
        :occupation_linearization,
        :linearize_collision_kernel,
        :project_collision_moment,
        :number_moment_projection,
        :energy_moment_projection,
        :moment_weight,
        :linearize_collision_moment,
        :CollisionProjectionBasis,
        :CollisionPerturbationClosure,
        :MomentumPerturbationClosure,
        :ClosedCollisionResponseIntegrand,
        :CollisionProjectionFunctional,
        :MomentumProjectionFunctional,
        :ProjectedCollisionMatrix,
        :CollectiveModePole,
        :FrequencyDependentProjectedOperator,
        :left_projection_basis,
        :right_perturbation_basis,
        :perturbation_amplitude,
        :project_collision_channel,
        :project_collision_integrand,
        :projected_collision_matrix,
        :mode_frequency,
        :mode_damping,
        :complex_pole,
        :pole_residual,
        :is_stable_mode,
        :collective_mode_poles,
        :solve_collective_mode_pole,
        :write_latex,
        :write_typst,
        :latex_string,
        :typst_string,
        :InhomogeneousWignerContext,
        :WignerPhaseSpaceJet,
        :moyal_poisson_bracket,
        :moyal_star_product,
        :vlasov_drift_term,
        :kadanoff_baym_gradient_lhs,
        :twopi_terms,
        :twopi_self_energy,
        :twopi_self_energy_terms,
        :physical_self_energy,
        :EffectiveVertex,
        :effective_vertex,
        :external_legs,
        :vertex_terms,
        :vertex_component,
        :BetheSalpeterKernel,
        :bethe_salpeter_kernel,
        :bethe_salpeter_terms,
        :bethe_salpeter_component,
        :physical_bethe_salpeter_kernel,
        :target_families,
        :ResummedPairResponseValue,
        :PhysicalPropagatorData,
        :PhysicalPropagatorModel,
        :PairPolarizationIntegrand,
        :PairPolarizationModel,
        :ResummedResponseExpressionIntegrand,
        :ResummedResponseCollisionIntegrand,
        :evaluate_resummed_pair_response,
        :evaluate_full_pair_response,
        :pair_polarization_integrand,
        :resummed_response_collision_integrand,
        :twopi_fourier_self_energy,
        :twopi_composite_fourier_self_energy,
        :response_aware_wigner_transform,
        :response_polarization,
        :BackgroundField,
        :BackgroundPolynomial,
        :ShiftedInteractionLagrangian,
        :TadpoleKind,
        :TadpoleTerm,
        :OnePointEOM,
        :TwoPIOnePointEOM,
        :shift_field,
        :classical_lagrangian,
        :fluctuation_sector,
        :differentiate_background,
        :set_quantum_background_zero,
        :substitute_background,
        :one_point_eom,
        :tree_level_eom,
        :tadpole_terms,
        :twopi_eom_terms,
        :ContourBranch,
        :MatsubaraKeldyshBlock,
        :lesser_component,
        :greater_component,
        :matsubara_component,
        :right_mixing_component,
        :left_mixing_component,
        :branch_component,
        :keldysh_matrix,
        :langreth_product,
        :langreth_convolution,
        :asymptotic_keldysh_block,
        :kms_statistics_sign,
        :check_kms_boundary,
        :to_tikz,
        :to_dot,
        :to_svg,
        :InternalIndex,
        :FlavorPolynomial,
        :KroneckerDelta,
        :LeviCivita,
        :PauliMatrix,
        :IndexTensor,
        :FlavorTrace,
        :ONModel,
        :SUNModel,
        :PauliSpinModel,
        :IndexedDiagramTerm,
        :IndexedDiagrams,
        :IndexedSelfEnergy,
        :IndexedDressedPropagator,
        :IndexedTwoPIEffectiveAction,
        :IndexedNonLocalFourierContribution,
        :IndexedNonLocalFourierDiagrams,
        :IndexedNonLocalFourierDressedPropagator,
        :IndexedNonLocalFourierSelfEnergy,
        :indexed_terms,
        :contract_indices,
        :contract_internal_indices,
        :pauli_trace,
        :fierz_pauli,
        :sun_fierz,
        :evaluate_flavor,
        :flavor_dimension,
        :flavor_coefficient,
        :leading_large_n,
        :large_n_factor,
        :large_n_order,
        :filter_large_n,
        :VertexKernel,
        :VertexFactor,
        :NonLocalVertex,
        :NonLocalFourierContribution,
        :transfer_kernel,
        :nonlocal_vertex,
        :vertex_kernel,
        :vertex_factors,
        :vertex_arguments,
        :fourier_dressed_propagator,
        :evaluate_kinematic_factor,
        :evaluate_vertex_factor,
        :evaluate_nonlocal_contribution,
        :is_self_conjugate,
        :real_field,
        :NambuTwoPISelfEnergy,
        :nambu_twopi_self_energy,
    )
        @test !is_exported(name)
        VERSION >= v"1.11" && @test Base.ispublic(KC, name)
    end

    # Returned representation types and compiler machinery are implementation details unless
    # explicitly promoted above as a stable physical compiler boundary.
    for name in (
        :QTerm,
        :QMul,
        :QAdd,
        :Edge,
        :Diagram,
        :Diagrams,
        :DressedPropagatorSum,
        :SelfEnergySum,
        :MomentumBasis,
        :FourierDressedPropagator,
        :FourierSelfEnergy,
        :WignerDressedPropagator,
        :WignerSelfEnergy,
        :KineticSelfEnergy,
        :SpectralDispersiveCollision,
        :FrequencySupport,
        :ReducedFrequencyCollision,
        :OccupationReducedExpression,
        :LoopQuotientedExpression,
        :CollisionKernelSector,
        :KineticLine,
        :KineticTerm,
        :EnergyForm,
        :convolution_energy_mismatch,
        :lorentzian_spectral_reduction,
        :lorentzian_convolution_reduction,
        :FullRankFrequencyReduction,
        :ExceptionalFrequencyClassification,
        :StatisticalPolynomial,
        :OccupationPolynomial,
        :LoopMomentumTransform,
        :CanonicalFrequencyCollision,
        :CausalFrequencyExpression,
        :TrotterFrequencyState,
    )
        @test !is_exported(name)
        VERSION >= v"1.11" && @test !Base.ispublic(KC, name)
    end

    # The repaired reducer has one typed blocker branch, not the historical split API.
    @test !isdefined(KC, :reduced_dependent_terms)
    @test !isdefined(KC, :reduced_causal_terms)
    @test !isdefined(KC, :Destroy)
    @test !isdefined(KC, :Create)
end

function test_rak_accessors(result)
    @test KC.keldysh_component(result) === result.keldysh
    @test KC.retarded_component(result) === result.retarded
    @test KC.advanced_component(result) === result.advanced
    return nothing
end

@testset "stable RAK accessors" begin
    @qfields api_ϕ::Boson
    c, q = api_ϕ[Classical], api_ϕ[Quantum]
    interaction = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L = InteractionLagrangian(interaction, :g)
    G = DressedPropagator(L, Val(1), Val(3))
    Σ = SelfEnergy(G)
    GF = fourier_transform(G)
    ΣF = SelfEnergy(GF)
    GW = wigner_transform(GF; gradient_order=Val(0))
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    kinetic = kinetic_expression(ΣW)
    off_shell = off_shell_collision_expression(kinetic)

    test_rak_accessors(G)
    test_rak_accessors(Σ)
    test_rak_accessors(GF)
    test_rak_accessors(ΣF)
    test_rak_accessors(GW)
    test_rak_accessors(ΣW)
    test_rak_accessors(kinetic)

    @test @inferred(KC.gradient_order(off_shell)) == Val(0)
    @test @inferred(KC.wigner_context(off_shell)) == KC.wigner_context(kinetic)
    @test @inferred(KC.collision_offset(off_shell)) === off_shell.offset
    @test @inferred(KC.collision_distribution_coefficient(off_shell)) ===
        off_shell.distribution_coefficient
end
