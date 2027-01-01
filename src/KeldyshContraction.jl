module KeldyshContraction

using LinearAlgebra: LinearAlgebra, SingularException, eigvals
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
include("algebra/components.jl")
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
include("diagrams/equal_time.jl")
include("diagrams/functional_calculus.jl")
include("diagrams/free_propagator.jl")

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
include("kinetics/collision.jl")
include("kinetics/compile.jl")
include("numerics/line_models.jl")
include("numerics/two_time_lines.jl")
include("numerics/integrate.jl")
include("numerics/collision_rates.jl")
include("numerics/grid_convolution.jl")
include("numerics/dressed_lines.jl")
include("invariants.jl")

# Layer 5: Unified Display Projection Trait, Math/Graph Emitters & Kinetic Compaction
include("display/display_trait.jl")
include("show_methods/kinetic_pipeline.jl")
include("show_methods/physical_compaction.jl")
include("show_methods/kernel_display_gauge.jl")

include("precompile.jl")

# Names a documented workflow needs. test/public_api.jl caps and lists both tiers.

# Fields and symbols
export @cfields,
    @coords,
    @dims,
    @indices,
    @kernels,
    @params,
    @qfields,
    Boson,
    Fermion,
    Majorana,
    QuenchedDisorder,
    RealBoson,
    MSRJField

# Components, contours and bases
export Advanced,
    Classical,
    Keldysh,
    Lesser,
    Matsubara,
    Quantum,
    Retarded,
    RightMixing,
    KeldyshContour,
    KonstantinovPerelContour,
    AsymmetricRAK,
    NormalOrdered,
    Weyl,
    Ito,
    Stratonovich

# Actions and algebra
export keldysh_action,
    lindblad_action, msrj_action, bar, coeff, partial, sector, shift, substitute, terms

# Diagrams
export Propagator,
    bethe_salpeter,
    dyson_resum,
    effective_vertex,
    one_point_eom,
    propagator,
    self_energy,
    twopi_action,
    free_propagator

# Transforms
export kadanoff_baym_lhs, moyal_star, wigner_transform

# Kinetics
export NumberMoment,
    classical_limit,
    collision_kernel,
    dilute_limit,
    linearize,
    matrix,
    project,
    regular_branch

# Lines and numbers
export Quasiparticle,
    thermal,
    ContourGrid,
    MomentumGrid,
    WignerJet,
    compile,
    langreth_convolution,
    restrict_contour,
    integrate,
    poles,
    Domain,
    Residues,
    Quadrature,
    OnShell

# Names you receive, need only occasionally, or extend.

# Fields and components
public Ghost,
    PopovFedotov,
    AntiTimeOrdered,
    Formal,
    Greater,
    LeftMixing,
    TimeOrdered,
    component,
    ContourPM,
    DefaultBasis,
    LarkinOvchinnikov,
    MajoranaRAK,
    SymmetricRAK,
    Backward,
    BranchId,
    CoordinateRep,
    Forward,
    MomentumRep,
    OTOCContour,
    Wightman,
    at_branch,
    ChannelKind,
    InvariantKind,
    MetricKind,
    StochasticCalculus,
    VariationMode,
    OperatorOrdering

# Tensors
public Delta,
    DiracGamma,
    Epsilon,
    Metric,
    Pauli,
    SUNGenerator,
    contract_tensors,
    covariant_partial,
    down,
    momentum,
    up,
    ward_reduce

# Algebra and diagrams
public change_basis,
    keldysh_op,
    large_n_order,
    map_coefficients,
    rewrite,
    series,
    truncate_large_n,
    bethe_salpeter_resum,
    bubble,
    correlator,
    dyson_expand,
    expand_skeleton,
    vary,
    edges,
    loop_order,
    symmetry_factor,
    weight,
    topology,
    Topology,
    fourier_transform,
    moyal_star_jet,
    wigner_gradient_expand,
    check_invariants

# Kinetics and output
public EnergyMoment, pinch_branch, emit_code, CeTZ, DOT, LaTeX, SVG, TikZ, Typst, render

# Types of results
public Action,
    ContourBlock,
    DiagramExpr,
    InvariantCheckResult,
    InvariantReport,
    OnePointEOM,
    QExpr,
    WignerGradientExpansion,
    Line,
    ResummedLine,
    PropagatorMatrix,
    Collision,
    LinearizedCollision,
    ProjectedCollision,
    Integrand,
    CollisionRHS

# Hooks for your own physics
public AbstractContour,
    AbstractFieldKind,
    AbstractPropagatorRule,
    AbstractTensor,
    AbstractTensorRule,
    AntiperiodicKMS,
    ClassicalFDT,
    CommutingExchange,
    ComplexConjugation,
    DynamicalCausal,
    GrassmannExchange,
    NoKMS,
    PeriodicKMS,
    RealConjugation,
    StaticDisorderCausal,
    TwistedKMS,
    apply_tensor_rule!,
    block_components,
    branch_sign,
    branches,
    can_contract,
    causal_structure,
    conjugation_structure,
    default_basis,
    exchange_statistics,
    is_imaginary,
    kms_statistics,
    tensor_indices,
    AbstractLineModel,
    line_value,
    spectral_branches,
    retarded_from_spectral

end
