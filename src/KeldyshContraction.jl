module KeldyshContraction

using DocStringExtensions: DocStringExtensions
using LinearAlgebra: LinearAlgebra
using EnumX: @enumx

using TermInterface: TermInterface
using SymbolicUtils: SymbolicUtils, arguments
using Combinatorics: Combinatorics
using SmallCollections: SmallCollections
using GraphCombinations:
    GraphCombinations,
    AbstractTransport,
    AnyConnectivity,
    CanonicalizationWorkspace,
    ColoredDiGraph,
    ColoredPortEdge,
    ColoredPortState,
    GraphBuilder,
    MatchingSigns,
    PortMatching,
    PortRelabeling,
    PrunedMultiplicities,
    canonical_permutation,
    canonical_rank,
    canonicalize!,
    generation_statistics,
    group_order,
    port_edges,
    push_vertex!,
    source_port_counts,
    target_port_counts
using DispatchDoctor: @stable

const ComplexRationals = Complex{Rational{Int64}}

@stable default_mode = "disable" default_codegen_level = "min" begin
    # utils
    include("utils.jl")

    # Fields
    include("keldysh_algebra/interface.jl")
    include("keldysh_algebra/derivative_metadata.jl")
    include("keldysh_algebra/keldysh_algebra.jl")
    include("keldysh_algebra/QTerm.jl")
    include("keldysh_algebra/field_math.jl")
    include("keldysh_algebra/hashing.jl")
    include("keldysh_basis.jl")
    include("parameters.jl")
    include("InteractionLagrangian.jl")
    include("charged_interaction_lagrangian.jl")

    # Propagators
    include("propagator_algebra/propagator.jl")
    include("filters.jl")
    include("propagator_algebra/momentum_algebra.jl")
    include("propagator_algebra/momentum_routing.jl")
    include("propagator_algebra/momentum_affine_routing.jl")
    include("propagator_algebra/canonicalize.jl")
    include("propagator_algebra/diagram.jl")
    include("equal_time_regularisation.jl")
    include("propagator_algebra/fourier_diagram.jl")
    include("propagator_algebra/momentum_polynomial.jl")

    # Wick contraction and pruning engines
    include("internal_indices.jl")
    include("wick_contractions.jl")
    include("fermionic_keldysh.jl")
    include("gc_wick_backend.jl")
    include("gc_self_energy_pruning.jl")
    include("dressed_propagator.jl")
    include("twopi_effective_action.jl")
    include("self_energy.jl")

    # Statistics extensions and higher-point vertices
    include("direct_self_energy.jl")
    include("twopi_self_energy.jl")
    include("mixed_statistics.jl")
    include("condensate.jl")
    include("effective_vertex.jl")
    include("bethe_salpeter.jl")

    include("propagator_algebra/fourier_transform.jl")
    include("nonlocal_vertex.jl")
    include("twopi_fourier_self_energy.jl")
    include("propagator_algebra/wigner.jl")
    include("composite_response.jl")

    # Kinetic IR, response-aware lowering, and strict-QP collision pipeline
    include("kinetics/ir_types.jl")
    include("propagator_algebra/spectral_statistical.jl")
    include("response_aware_kinetics.jl")
    include("response_aware_collision.jl")
    include("response_aware_evaluation.jl")
    include("kinetics/spectral_dispersive_collision.jl")
    include("kinetics/frequency_support.jl")
    include("kinetics/full_rank_frequency_reduction.jl")
    include("kinetics/canonical_frequency_expression.jl")
    include("kinetics/causal_frequency_integration.jl")
    include("kinetics/affine_singular_support.jl")
    include("kinetics/causal_frequency_support_reduction.jl")
    include("kinetics/exceptional_frequency_classification.jl")
    include("kinetics/collision_statistical_algebra.jl")
    include("kinetics/canonical_frequency_collision.jl")
    include("kinetics/trotter_frequency_reduction.jl")
    include("kinetics/trotter_frequency_collision.jl")
    include("kinetics/collision_frequency_assembly.jl")
    include("kinetics/collision_momentum_quotient.jl")
    include("kinetics/collision_linear_response.jl")
    include("kinetics/collision_background_response.jl")
    include("kinetics/spectral_self_energy_kernel.jl")
    include("kinetics/collision_projection.jl")
    include("kinetics/occupation_integrands.jl")
    include("kinetics/collective_mode_poles.jl")

    # Finite-width spectral models, collision evaluation, and linear response
    include("finite_width/spectral_models.jl")
    include("finite_width/collision_evaluation.jl")
    include("finite_width/linear_response.jl")
    include("diagram_internal_indices.jl")

    # show methods
    include("show_methods/latexify_recipes.jl")
    include("show_methods/printing.jl")
    include("show_methods/typst_rendering.jl")
    include("show_methods/kinetic_pipeline.jl")
    include("show_methods/physical_pipeline.jl")
    include("show_methods/physical_compaction.jl")
    include("show_methods/kernel_display_gauge.jl")
    include("matsubara_contour.jl")
    include("diagram_export.jl")

    # Unified public API layer defined after the full representation stack exists.
    include("public_api.jl")

    # v0.2 Expression-first Keldysh algebra layer
    include("algebra/sqrt2.jl")
    include("algebra/dim_poly.jl")
    include("algebra/spaces_tensors.jl")
    include("algebra/atoms.jl")
    include("algebra/qexpr.jl")
    include("algebra/contour_rotation.jl")
    include("algebra/lowering.jl")
end

# Everyday interactive physics workflow.
export @qfields,
    @params,
    @cfields,
    @coords,
    @dims,
    @indices,
    FieldFamily,
    Field,
    Boson,
    Fermion,
    Mixed,
    Classical,
    Quantum,
    One,
    Two,
    bar,
    partial,
    substitute,
    coherent_action,
    lindblad_action,
    contour_action,
    keldysh_rotate,
    propagator,
    self_energy,
    twopi_action,
    InteractionLagrangian,
    ChargedInteractionLagrangian,
    NonLocalVertex,
    DressedPropagator,
    SelfEnergy,
    TwoPIEffectiveAction,
    EffectiveVertex,
    BetheSalpeterKernel,
    wick_contraction,
    fourier_transform,
    wigner_transform,
    CollisionKernel,
    collision_kernel

# Qualified public API (66 native Julia 1.12 public symbols; 91 total public symbols).
public Regularisation,
    real_field,
    is_self_conjugate,
    field_family,
    field_families,
    field_charge,
    derivatives,
    momentum,
    convert_coefficients,
    target_family,
    parameters,
    order,
    statistics,
    matrix,
    component,
    topologies,
    render,
    NambuSelfEnergy,
    differentiate,
    physical_project,
    skeleton_self_energy,
    BackgroundField,
    shift_field,
    classical_lagrangian,
    fluctuation_sector,
    set_quantum_background_zero,
    one_point_eom,
    VertexKernel,
    transfer_kernel,
    InhomogeneousWignerContext,
    WignerPhaseSpaceJet,
    moyal_star_product,
    moyal_poisson_bracket,
    vlasov_drift_term,
    kadanoff_baym_gradient_lhs,
    kinetic_expression,
    off_shell_collision,
    spectral_dispersive,
    reduce_frequencies,
    reduce_occupations,
    quotient_momenta,
    evaluate,
    linearize,
    project,
    NumberMoment,
    EnergyMoment,
    OccupationBackground,
    LorentzianSpectralData,
    LorentzianSpectralModel,
    FixedFrequency,
    IntegrateExternal,
    resolved_only,
    CollectiveModePole,
    collective_mode_poles,
    ONModel,
    SUNModel,
    PauliSpinModel,
    KroneckerDelta,
    LeviCivita,
    PauliMatrix,
    contract_indices,
    filter_large_n,
    ContourBranch,
    MatsubaraKeldyshBlock,
    langreth_product,
    langreth_convolution,
    # v0.2 expression-first Keldysh algebra public types & protocols
    QExpr,
    DimPoly,
    AbstractIndexSpace,
    IndexSpace,
    SpinSpace,
    PauliSpace,
    AbstractTensor,
    Delta,
    Epsilon,
    Pauli,
    SUNGenerator,
    TensorExpr,
    contract_tensors,
    Kernel,
    AbstractKeldyshBasis,
    DefaultBasis,
    SymmetricRAK,
    AsymmetricRAK,
    LarkinOvchinnikov,
    MajoranaRAK,
    shift,
    large_n_order,
    WeightedFourierDiagrams,
    SymbolicTwoPIAction,
    SymbolicTwoPISelfEnergy

end
