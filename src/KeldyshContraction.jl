module KeldyshContraction

using LinearAlgebra: LinearAlgebra, SingularException
using EnumX: @enumx

using ExactScalars: ExactScalars, ExactScalar, to_num
using SymbolicUtils: SymbolicUtils
import SymbolicUtils: substitute, simplify
using Symbolics: Symbolics, Num
using TermInterface: TermInterface
using Combinatorics: Combinatorics
using GraphCombinations:
    AnyConnectivity,
    CanonicalizationWorkspace,
    ColoredDiGraph,
    ColoredPortEdge,
    Connected,
    GraphBuilder,
    GraphConstraints,
    Multiplicities,
    PfaffianSigns,
    PrunedMultiplicities,
    PrunedPfaffianSigns,
    UndirectedPortMatching,
    UndirectedPortState,
    canonical_permutation,
    canonicalize!,
    foreach_graph,
    group_order,
    port_edges,
    push_vertex!
import GraphCombinations: keep

const ComplexRationals = Complex{Rational{Int64}}

# Layer 1: Core field traits, momentum algebra, exact coefficients, tensor spaces, contours/bases, and QExpr CAS
include("utils.jl")
include("sorting.jl")
include("keldysh_algebra/interface.jl")
include("algebra/field_traits.jl")
include("keldysh_algebra/derivative_metadata.jl")
include("keldysh_algebra/keldysh_algebra.jl")
include("parameters.jl")
include("propagator_algebra/momentum_algebra.jl")
include("propagator_algebra/momentum_affine_routing.jl")
include("propagator_algebra/momentum_polynomial.jl")
include("algebra/dim_poly.jl")
include("algebra/spaces_tensors.jl")
include("algebra/contours_bases.jl")
include("algebra/atoms.jl")
include("algebra/weight_expr.jl")
include("algebra/qexpr.jl")
include("algebra/contour_rotation.jl")

# Layer 2: Wigner & kinetic IR foundations
include("kinetics/ir_types.jl")
include("propagator_algebra/spectral_statistical.jl")
include("kinetics/wigner_jet.jl")

# Layer 3: Unified Diagram IR, GraphCombinations Wick Engine, Closed δ & Resummation
include("diagrams/ir.jl")
include("diagrams/propagator_rules.jl")
include("diagrams/momentum_routing.jl")
include("diagrams/wick_engine.jl")
include("diagrams/functional_calculus.jl")

# Layer 4: Kinetics, Frequency Reduction, Finite-Width Models, Contours & Two-Tier Compilation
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
include("finite_width/spectral_models.jl")
include("finite_width/collision_evaluation.jl")
include("finite_width/linear_response.jl")
include("contours/contour_core.jl")
include("public_api.jl")
include("open_protocols.jl")
include("kinetics/cas_kinetics.jl")
include("kinetics/compile.jl")
include("invariants.jl")

# Layer 5: Unified Display Projection Trait, Math/Graph Emitters & Kinetic Compaction
include("display/display_trait.jl")
include("show_methods/kinetic_pipeline.jl")
include("show_methods/physical_compaction.jl")
include("show_methods/kernel_display_gauge.jl")

include("precompile.jl")

# Zero-Orphan Workflow Exported API
export @qfields,
    @cfields,
    @params,
    @dims,
    @coords,
    @indices,
    @kernels,
    Boson,
    RealBoson,
    Fermion,
    Majorana,
    MSRField,
    QuenchedDisorder,
    Forward,
    Backward,
    Matsubara,
    Classical,
    Quantum,
    at_branch,
    SymmetricRAK,
    AsymmetricRAK,
    LarkinOvchinnikov,
    MajoranaRAK,
    ContourPM,
    KeldyshContour,
    KonstantinovPerelContour,
    Orthogonal,
    FundamentalSpace,
    AdjointSpace,
    LorentzSpace,
    SpinorSpace,
    Delta,
    Metric,
    Epsilon,
    Pauli,
    SUNGenerator,
    up,
    down,
    bar,
    partial,
    keldysh_action,
    lindblad_action,
    influence_action,
    split_action,
    change_basis,
    substitute,
    simplify,
    map_coefficients,
    coeff,
    sector,
    shift,
    shift_momentum,
    momenta,
    contract_tensors,
    correlator,
    propagator,
    self_energy,
    nambu_self_energy,
    twopi_action,
    effective_vertex,
    bethe_salpeter,
    bubble,
    δ,
    vary,
    physical_project,
    one_point_eom,
    dyson_resum,
    dyson_expand,
    expand_skeleton,
    ward_reduce,
    Propagator,
    Anomalous,
    PropagatorRule,
    component,
    matrix,
    terms,
    edges,
    weight,
    loop_order,
    vertex_order,
    is_tadpole,
    is_hartree,
    is_fock,
    is_skeleton,
    is_sunset,
    group_by_topology,
    symmetry_factor,
    fourier_transform,
    wigner_transform,
    moyal_star,
    kadanoff_baym_lhs,
    collision_kernel,
    collective_mode_poles,
    evaluate,
    linearize,
    project,
    compile,
    Lorentzian,
    WignerJet,
    MomentumGrid,
    ContourGrid,
    thermal_propagator,
    langreth_convolution,
    restrict_contour,
    check_causality,
    check_fdt,
    check_kms,
    check_detailed_balance,
    check_conservation,
    check_invariants,
    render

# Qualified Public API (user types, shorthand handles, advanced tools & open-protocol hooks)
public ExactScalar,
    QExpr,
    Action,
    DiagramExpr,
    WignerRep,
    NambuSelfEnergy,
    ResummedPropagator,
    CollisionKernel,
    FiniteWidthFrequencyCollision,
    ContourBlock,
    Quasiparticle,
    DefaultBasis,
    Ghost,
    PopovFedotov,
    Regularization,
    G,
    G0,
    F,
    Fbar,
    AnomalousBar,
    MatrixPropagatorRule,
    keldysh_op,
    covariant_partial,
    large_n_order,
    truncate_large_n,
    series,
    momentum,
    InvariantCheckResult,
    InvariantReport,
    to_contour_basis,
    rewrite,
    emit_code,
    NumberMoment,
    EnergyMoment,
    dilute_limit,
    classical_limit,
    regular_branch,
    pinch_branch,
    AbstractFieldKind,
    exchange_statistics,
    kms_statistics,
    causal_structure,
    conjugation_structure,
    CommutingExchange,
    GrassmannExchange,
    PeriodicKMS,
    AntiperiodicKMS,
    TwistedKMS,
    ClassicalFDT,
    NoKMS,
    DynamicalCausal,
    StaticDisorderCausal,
    InstantaneousCausal,
    RealConjugation,
    ComplexConjugation,
    AbstractContour,
    AbstractContourBasis,
    Mat2,
    BasisNormalization,
    BranchId,
    BranchKind,
    branches,
    branch_sign,
    contour_order,
    is_imaginary,
    default_basis,
    block_components,
    unbarred_rotation_matrix,
    barred_rotation_matrix,
    basis_normalization,
    AbstractIndexSpace,
    IndexSpace,
    MetricKind,
    IndexVariance,
    space_name,
    space_dim,
    metric_kind,
    index_variance,
    SymIndex,
    AbstractTensor,
    TensorAtom,
    TensorExpr,
    AbstractTensorRule,
    apply_tensor_rule!,
    ContractionContext,
    fresh_index!,
    DEFAULT_TENSOR_RULES,
    AbstractPropagatorRule,
    can_contract,
    propagator_spec,
    edge_index_tensor,
    Orientation,
    FieldStatistics,
    FieldFamily,
    FieldKindTag,
    FieldSpec,
    PropagatorLineSpec,
    LineRole,
    CausalDirection,
    BackgroundStyle,
    PointwiseBackground,
    MomentumBackground,
    background_style,
    background_value,
    AbstractSpectralModel

end
