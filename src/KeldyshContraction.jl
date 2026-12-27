module KeldyshContraction

using DocStringExtensions: DocStringExtensions
using LinearAlgebra: LinearAlgebra, SingularException
using EnumX: @enumx

using ExactCoefficients:
    ExactCoefficients,
    Coeff,
    expim,
    exponential_form,
    phase_terms,
    scalar_value,
    to_cnum,
    to_num,
    trigonometric_form
using SymbolicUtils: SymbolicUtils, arguments
import SymbolicUtils: substitute, simplify
using Symbolics: Symbolics, Num
using TermInterface: TermInterface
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
    include("algebra/field_traits.jl")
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
    include("kinetics/wigner_jet.jl")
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

    # Layer 1 & 2: Expression-first Keldysh CAS algebra layer (backed by ExactCoefficients)
    include("algebra/dim_poly.jl")
    include("algebra/spaces_tensors.jl")
    include("algebra/contours_bases.jl")
    include("algebra/atoms.jl")
    include("algebra/weight_expr.jl")
    include("algebra/qexpr.jl")
    include("algebra/contour_rotation.jl")
    include("algebra/lowering.jl")
    include("open_protocols.jl")
    include("contours/contour_core.jl")
    include("show_methods/v02_show.jl")

    # Layer 3: Unified Diagram IR, General N-Point Wick Engine, Closed δ & Resummation
    include("diagrams/ir.jl")
    include("diagrams/propagator_rules.jl")
    include("diagrams/momentum_routing.jl")
    include("diagrams/wick_engine.jl")
    include("diagrams/functional_calculus.jl")

    # Layer 4: Unified Kinetics, Spectral Models, Quadrature & Two-Tier Compilation
    include("kinetics/cas_kinetics.jl")
    include("kinetics/compile.jl")

    # Layer 5: Unified Display Projection Trait, Shared Math Emitter & Graph Exporter
    include("display/display_trait.jl")
end

# Everyday interactive physics workflow.
export @qfields,
    @params,
    @cfields,
    @coords,
    @dims,
    @indices,
    @kernels,
    expim,
    FieldFamily,
    Field,
    Boson,
    RealBoson,
    Fermion,
    Majorana,
    Ghost,
    QuenchedDisorder,
    MSRField,
    PopovFedotov,
    Mixed,
    Forward,
    Backward,
    Matsubara,
    Classical,
    Quantum,
    One,
    Two,
    at_branch,
    up,
    down,
    dual,
    bar,
    partial,
    covariant_partial,
    BilocalKernel,
    Orthogonal,
    Unitary,
    FundamentalSpace,
    AdjointSpace,
    LorentzSpace,
    SpinorSpace,
    SpinSpace,
    PauliSpace,
    IndexSpace,
    Delta,
    Metric,
    Epsilon,
    Pauli,
    SUNGenerator,
    MomVec,
    MomDot,
    substitute,
    simplify,
    coeff,
    sector,
    collect_terms,
    filter_terms,
    series,
    contract_tensors,
    canonicalize_indices,
    integrate_by_parts,
    shift,
    shift_momentum,
    large_n_order,
    keldysh_action,
    coherent_action,
    lindblad_action,
    contour_action,
    influence_action,
    split_action,
    keldysh_rotate,
    change_basis,
    to_contour_basis,
    keldysh_op,
    is_keldysh_real,
    is_keldysh_causal,
    SymmetricRAK,
    AsymmetricRAK,
    LarkinOvchinnikov,
    MajoranaRAK,
    ContourPM,
    KeldyshContour,
    KonstantinovPerelContour,
    FloquetContour,
    correlator,
    propagator,
    self_energy,
    twopi_action,
    nambu_self_energy,
    bethe_salpeter,
    effective_vertex,
    bubble,
    differentiate,
    δ,
    physical_project,
    one_point_eom,
    G,
    G0,
    F,
    Fbar,
    PropagatorRule,
    dyson_resum,
    rpa_propagator,
    tmatrix_propagator,
    expand_skeleton,
    dyson_expand,
    component,
    matrix,
    terms,
    topologies,
    weight,
    edges,
    render,
    is_tadpole,
    is_hartree,
    is_fock,
    is_skeleton,
    loop_order,
    vertex_order,
    fourier_transform,
    wigner_transform,
    collision_kernel,
    evaluate,
    linearize,
    project,
    filter_large_n,
    compile,
    compile_contour,
    Quasiparticle,
    Lorentzian,
    MultiPole,
    TabulatedSpectral,
    SelfConsistentSpectral,
    NumberMoment,
    EnergyMoment,
    MomentumGrid,
    MomentumQuadrature,
    collective_mode_poles,
    WignerJet,
    poisson_bracket,
    moyal_star,
    hermitian_part,
    keldysh_ansatz,
    kadanoff_baym_lhs,
    ContourGrid,
    ContourBlock,
    thermal_propagator,
    restrict_contour,
    langreth_product,
    langreth_convolution,
    langreth_convolution_slice,
    dilute_limit,
    classical_limit,
    regular_branch,
    pinch_branch,
    DressedPropagator,
    SelfEnergy,
    TwoPIEffectiveAction,
    EffectiveVertex,
    BetheSalpeterKernel,
    CollisionKernel

# Qualified public API (native Julia 1.12 public symbols; open protocols throughout).
public Regularisation,
    is_self_conjugate,
    field_family,
    field_families,
    field_charge,
    derivatives,
    indexed_derivatives,
    momentum,
    convert_coefficients,
    target_family,
    parameters,
    order,
    statistics,
    Rendered,
    NambuSelfEnergy,
    fluctuation_sector,
    # Kinetic pipeline & open background / spectral protocols
    kinetic_expression,
    off_shell_collision,
    spectral_dispersive,
    reduce_frequencies,
    reduce_occupations,
    quotient_momenta,
    BackgroundStyle,
    PointwiseBackground,
    MomentumBackground,
    background_style,
    background_value,
    AbstractSpectralModel,
    FrequencyIntegrationStyle,
    ExactDeltaFrequency,
    AnalyticPoleFrequency,
    AnalyticCustomFrequency,
    NumericQuadratureFrequency,
    frequency_integration_style,
    spectral_density,
    spectral_poles,
    spectral_support,
    diagonalize_bands,
    resolved_only,
    CollectiveModePole,
    # Open contour & basis protocols
    ContourBranch,
    BranchKind,
    BranchId,
    AbstractContour,
    AbstractContourBasis,
    AbstractKeldyshBasis,
    DefaultBasis,
    BasisNormalization,
    ContourMeta,
    branches,
    branch_sign,
    contour_order,
    is_imaginary,
    default_basis,
    block_components,
    unbarred_rotation_matrix,
    barred_rotation_matrix,
    basis_normalization,
    KeldyshStorage,
    KPStorage,
    OTOCStorage,
    contour,
    # Compilation protocols
    CompiledPlan,
    CompiledCollision,
    CompiledContourSelfEnergy,
    ext_vars,
    loop_vars,
    param_vars,
    emit_code,
    # Open field traits
    AbstractFieldKind,
    FieldKindTag,
    ExchangeStatistics,
    CommutingExchange,
    GrassmannExchange,
    KMSStatistics,
    PeriodicKMS,
    AntiperiodicKMS,
    TwistedKMS,
    ClassicalFDT,
    NoKMS,
    CausalStructure,
    DynamicalCausal,
    StaticDisorderCausal,
    InstantaneousCausal,
    ConjugationStructure,
    ComplexConjugation,
    RealConjugation,
    exchange_statistics,
    kms_statistics,
    causal_structure,
    conjugation_structure,
    # Core CAS types & open tensor protocols
    Coeff,
    ExactNum,
    scalar_value,
    exponential_form,
    trigonometric_form,
    phase_terms,
    DimPoly,
    FactorKey,
    WeightExpr,
    AbstractWeightedSum,
    QExpr,
    Action,
    rewrite,
    AbstractIndexSpace,
    IndexVariance,
    MetricKind,
    SymIndex,
    can_contract,
    AbstractTensor,
    TensorAtom,
    TensorExpr,
    AbstractTensorRule,
    ContractionContext,
    fresh_index!,
    to_tensor_atom,
    contract_custom_atom,
    contract_custom_pair,
    contract_custom_cluster,
    Kernel,
    KernelAtom,
    # Layer 3: Unified Diagram IR & Resummation protocols
    DiagramExpr,
    DiagramKey,
    FeynmanGraph,
    FieldSpec,
    PropagatorLineSpec,
    ExternalLeg,
    PropagatorEdge,
    IndexSkeleton,
    MomentumEdgeFlow,
    MomentumFlowData,
    ResummedLineDef,
    ResummedPropagator,
    AbstractDiagramRep,
    CoordinateRep,
    MomentumRep,
    WignerRep,
    KineticRep,
    AbstractDiagramRole,
    CorrelatorRole,
    PropagatorRole,
    SelfEnergyRole,
    EffectiveActionRole,
    VertexRole,
    BetheSalpeterRole,
    LineRole,
    CausalDirection,
    HandleKind,
    PropagatorHandle,
    AbstractPropagatorRule,
    DefaultPropagatorRule,
    AnomalousPropagatorRule,
    MatrixPropagatorRule,
    MixingPropagatorRule,
    BareCorrelator,
    propagator_spec,
    edge_index_tensor,
    ward_reduce,
    self_energy_diagram,
    WeightedFourierDiagrams,
    SymbolicTwoPIAction,
    SymbolicTwoPISelfEnergy,
    SymbolicNambuSelfEnergy

end
