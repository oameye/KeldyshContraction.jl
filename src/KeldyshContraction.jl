module KeldyshContraction

using LinearAlgebra: LinearAlgebra, SingularException
using EnumX: @enumx

using ExactCoefficients: ExactCoefficients, Coeff, scalar_value, to_cnum, to_num
using SymbolicUtils: SymbolicUtils
import SymbolicUtils: substitute, simplify
using Symbolics: Symbolics, Num
using TermInterface: TermInterface
using Combinatorics: Combinatorics
using GraphCombinations:
    GraphCombinations,
    CanonicalizationWorkspace,
    ColoredDiGraph,
    GraphBuilder,
    canonical_permutation,
    canonicalize!,
    group_order,
    push_vertex!
using DispatchDoctor: @stable

const ComplexRationals = Complex{Rational{Int64}}

@stable default_mode = "disable" default_codegen_level = "min" begin
    # Layer 1: Core field traits, momentum algebra, exact coefficients, tensor spaces, contours/bases, and QExpr CAS
    include("utils.jl")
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

    # Layer 5: Unified Display Projection Trait, Math/Graph Emitters & Kinetic Compaction
    include("display/display_trait.jl")
    include("show_methods/kinetic_pipeline.jl")
    include("show_methods/physical_compaction.jl")
    include("show_methods/kernel_display_gauge.jl")
end

include("algebra/dynamic_bridges.jl")
include("precompile.jl")

# Minimal Effective Exported API (60 symbols <= 60 cap)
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
    Forward,
    Backward,
    Matsubara,
    Classical,
    Quantum,
    One,
    Two,
    bar,
    partial,
    keldysh_action,
    lindblad_action,
    influence_action,
    split_action,
    change_basis,
    SymmetricRAK,
    AsymmetricRAK,
    ContourPM,
    KeldyshContour,
    substitute,
    simplify,
    coeff,
    sector,
    shift,
    contract_tensors,
    correlator,
    propagator,
    self_energy,
    twopi_action,
    effective_vertex,
    bethe_salpeter,
    δ,
    physical_project,
    one_point_eom,
    dyson_resum,
    G,
    F,
    PropagatorRule,
    fourier_transform,
    wigner_transform,
    collision_kernel,
    evaluate,
    linearize,
    project,
    compile,
    Lorentzian,
    WignerJet,
    ContourGrid,
    matrix,
    render

# Qualified Public API (user types + complete open-protocol hooks)
public Coeff,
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
    QuenchedDisorder,
    MSRField,
    PopovFedotov,
    KonstantinovPerelContour,
    LarkinOvchinnikov,
    MajoranaRAK,
    Regularization,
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
    at_branch,
    to_contour_basis,
    nambu_self_energy,
    bubble,
    dyson_expand,
    expand_skeleton,
    ward_reduce,
    rewrite,
    component,
    emit_code,
    MomentumGrid,
    NumberMoment,
    EnergyMoment,
    dilute_limit,
    classical_limit,
    regular_branch,
    pinch_branch,
    moyal_star,
    kadanoff_baym_lhs,
    thermal_propagator,
    restrict_contour,
    langreth_convolution,
    collective_mode_poles,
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
