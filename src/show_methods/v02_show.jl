# Concise 2-arg and formatted 3-arg `Base.show` methods for all public v0.2 return types.
# Ensures no public return type prints a raw `Dict{...}` or `Vector{...}` struct dump.

function _count_str(n::Int, singular::String, plural::String=string(singular, "s"))::String
    return string(n, " ", n == 1 ? singular : plural)
end

#########################
#  DressedPropagator & SelfEnergy (2-arg + WeightedFourier 3-arg)
#########################

function Base.show(io::IO, G::DressedPropagator{R,S}) where {R,S}
    write(
        io,
        "DressedPropagator{",
        string(nameof(S)),
        "}(order=",
        string(G.order),
        ", target=",
        string(name(G.target)),
        ", R=",
        string(length(G.retarded)),
        ", A=",
        string(length(G.advanced)),
        ", K=",
        string(length(G.keldysh)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, Σ::SelfEnergy{R,S}) where {R,S}
    write(
        io,
        "SelfEnergy{",
        string(nameof(S)),
        "}(order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", R=",
        string(length(Σ.retarded)),
        ", A=",
        string(length(Σ.advanced)),
        ", K=",
        string(length(Σ.keldysh)),
        ")",
    )
    return nothing
end

function _format_weight_for_mul(w::TensorExpr)::String
    s = string(w)
    return if length(w.terms) > 1 || (
        length(w.terms) == 1 && length(ExactCoefficients.poly_terms(w.terms[1].second)) > 1
    )
        string("(", s, ")")
    else
        s
    end
end

function _show_weighted_diagrams_plain(
    io::IO, ds::WeightedFourierDiagrams, indent::String; max_items::Int=20
)
    if isempty(ds.diagrams)
        write(io, indent, "0")
        return nothing
    end
    lines = String[]
    for (diag, contribs) in ds.diagrams
        nprop = _count_str(length(diag.edge_momenta), "propagator")
        for c in contribs
            buf = IOBuffer()
            has_kin = c.kinematic != _kinematic_identity()
            has_factor = !isempty(c.vertex_factors) || has_kin
            write(buf, has_factor ? _format_weight_for_mul(c.weight) : string(c.weight))
            if has_kin
                write(buf, " * (", string(c.kinematic), ")")
            end
            for vf in c.vertex_factors
                write(buf, " * ", string(vf.kernel_name), "(")
                for (i, arg) in enumerate(vf.arguments)
                    i > 1 && write(buf, ", ")
                    write(buf, string(arg))
                end
                write(buf, ")")
            end
            write(buf, "  [", nprop, "]")
            push!(lines, String(take!(buf)))
        end
    end
    sort!(lines)
    shown = min(length(lines), max_items)
    for i in 1:shown
        i > 1 && write(io, "\n")
        write(io, indent, lines[i])
    end
    if length(lines) > max_items
        write(io, "\n", indent, "... (+", string(length(lines) - max_items), " more)")
    end
    return nothing
end

function Base.show(io::IO, d::WeightedFourierDiagrams)
    write(io, "WeightedFourierDiagrams(", _count_str(length(d), "graph"), ")")
    return nothing
end

function Base.show(io::IO, Γ::SymbolicTwoPIAction)
    write(
        io,
        "SymbolicTwoPIAction(order=",
        string(Γ.order),
        ", ",
        _count_str(length(Γ), "vacuum diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, Σ::SymbolicTwoPISelfEnergy)
    write(
        io,
        "SymbolicTwoPISelfEnergy(order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", ",
        _count_str(length(Σ), "diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ds::WeightedFourierDiagrams)
    write(io, "WeightedFourierDiagrams (", _count_str(length(ds), "graph"), ")")
    isempty(ds) || (write(io, "\n"); _show_weighted_diagrams_plain(io, ds, "  "))
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", G::DressedPropagator{WeightedFourierDiagrams{S},S,Nothing}
) where {S}
    write(
        io,
        "DressedPropagator (order=",
        string(G.order),
        ", target=",
        string(name(G.target)),
        ", param=",
        string(G.parameter),
        ")",
    )
    for (label, comp) in (("G^R", G.retarded), ("G^A", G.advanced), ("G^K", G.keldysh))
        write(io, "\n  ", label, ": ", _count_str(length(comp), "graph"))
        if !isempty(comp)
            write(io, "\n")
            _show_weighted_diagrams_plain(io, comp, "    ")
        end
    end
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing}
) where {S}
    write(
        io,
        "SelfEnergy (order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", param=",
        string(Σ.parameter),
        ")",
    )
    for (label, comp) in (("Σ^R", Σ.retarded), ("Σ^A", Σ.advanced), ("Σ^K", Σ.keldysh))
        write(io, "\n  ", label, ": ", _count_str(length(comp), "graph"))
        if !isempty(comp)
            write(io, "\n")
            _show_weighted_diagrams_plain(io, comp, "    ")
        end
    end
    return nothing
end

#########################
#  2PI Effective Actions & Self-Energies
#########################

function Base.show(io::IO, Γ::TwoPIEffectiveAction{C,S}) where {C,S}
    write(
        io,
        "TwoPIEffectiveAction{",
        string(nameof(S)),
        "}(order=",
        string(Γ.order),
        ", ",
        _count_str(length(Γ), "vacuum diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Γ::TwoPIEffectiveAction{C,S}) where {C,S}
    write(
        io,
        "TwoPIEffectiveAction{",
        string(nameof(S)),
        "} (order=",
        string(Γ.order),
        ", param=",
        string(Γ.parameter),
        ", ",
        _count_str(length(Γ), "vacuum diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, Σ::TwoPISelfEnergyFunctional{C,S}) where {C,S}
    write(
        io,
        "TwoPISelfEnergyFunctional{",
        string(nameof(S)),
        "}(order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", ",
        _count_str(length(Σ), "diagram"),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", Σ::TwoPISelfEnergyFunctional{C,S}
) where {C,S}
    write(
        io,
        "TwoPISelfEnergyFunctional{",
        string(nameof(S)),
        "} (order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", ",
        _count_str(length(Σ), "diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Γ::SymbolicTwoPIAction)
    write(
        io,
        "SymbolicTwoPIAction (order=",
        string(Γ.order),
        ", param=",
        string(Γ.parameter),
        ", ",
        _count_str(length(Γ), "vacuum diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Σ::SymbolicTwoPISelfEnergy)
    write(
        io,
        "SymbolicTwoPISelfEnergy (order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", channel=:",
        string(Σ.channel),
        ", ",
        _count_str(length(Σ), "diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, Σ::SymbolicNambuSelfEnergy)
    write(
        io,
        "SymbolicNambuSelfEnergy(order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", normal=",
        string(length(Σ.normal)),
        ", anomalous=",
        string(length(Σ.anomalous)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Σ::SymbolicNambuSelfEnergy)
    write(
        io,
        "SymbolicNambuSelfEnergy (order=",
        string(Σ.order),
        ", target=",
        string(name(Σ.target)),
        ", param=",
        string(Σ.parameter),
        ")\n  normal:           ",
        _count_str(length(Σ.normal), "diagram"),
        "\n  anomalous:        ",
        _count_str(length(Σ.anomalous), "diagram"),
        "\n  anomalous_bar:    ",
        _count_str(length(Σ.anomalous_bar), "diagram"),
        "\n  normal_transpose: ",
        _count_str(length(Σ.normal_transpose), "diagram"),
    )
    return nothing
end

#########################
#  Kinetic & Collision Pipeline (2-arg concise summaries + missing 3-arg)
#########################

function Base.show(io::IO, k::CollisionKernel{C,S}) where {C,S}
    write(
        io,
        "CollisionKernel{",
        string(nameof(S)),
        "}(order=",
        string(k.order),
        ", target=",
        string(name(k.target)),
        ", ",
        _count_str(length(k.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::OffShellCollisionExpression{C,S}) where {C,S}
    write(
        io,
        "OffShellCollisionExpression{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::SpectralDispersiveCollision{C,S}) where {C,S}
    write(
        io,
        "SpectralDispersiveCollision{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::ReducedFrequencyCollision{C,S}) where {C,S}
    write(
        io,
        "ReducedFrequencyCollision{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(reduced_regular_terms(x)), "regular sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::OccupationReducedExpression{C,S}) where {C,S}
    write(
        io,
        "OccupationReducedExpression{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(occupation_reduced_terms(x)), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::LoopQuotientedExpression{C,S}) where {C,S}
    write(
        io,
        "LoopQuotientedExpression{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(loop_quotient_terms(x)), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::LinearizedCollisionKernel{C,S}) where {C,S}
    write(
        io,
        "LinearizedCollisionKernel{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(x.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", x::LinearizedCollisionKernel{C,S}
) where {C,S}
    write(
        io,
        "LinearizedCollisionKernel{",
        string(nameof(S)),
        "} (order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(x.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::BackgroundLinearizedCollisionKernel{C,S}) where {C,S}
    write(
        io,
        "BackgroundLinearizedCollisionKernel{",
        string(nameof(S)),
        "}(order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(x.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", x::BackgroundLinearizedCollisionKernel{C,S}
) where {C,S}
    write(
        io,
        "BackgroundLinearizedCollisionKernel{",
        string(nameof(S)),
        "} (order=",
        string(x.order),
        ", target=",
        string(name(x.target)),
        ", ",
        _count_str(length(x.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, x::CollisionMomentProjection)
    write(
        io,
        "CollisionMomentProjection(moment=",
        string(nameof(typeof(x.moment))),
        ", collision=",
        string(x.collision),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", x::CollisionMomentProjection)
    write(
        io,
        "CollisionMomentProjection\n  moment:    ",
        string(x.moment),
        "\n  collision: ",
        string(x.collision),
    )
    return nothing
end

function Base.show(io::IO, op::ProjectedCollisionMatrix)
    nr, nc = size(op.values)
    write(io, "ProjectedCollisionMatrix(", string(nr), "x", string(nc), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", op::ProjectedCollisionMatrix)
    nr, nc = size(op.values)
    write(io, "ProjectedCollisionMatrix (", string(nr), "x", string(nc), ")\n")
    show(io, MIME("text/plain"), op.values)
    return nothing
end

function Base.show(io::IO, p::CollectiveModePole)
    write(io, "CollectiveModePole(ω=", string(p.frequency), ", γ=", string(p.damping), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::CollectiveModePole)
    write(
        io,
        "CollectiveModePole\n  frequency: ",
        string(p.frequency),
        "\n  damping:   ",
        string(p.damping),
    )
    return nothing
end

function Base.show(io::IO, fw::FiniteWidthFrequencyCollision{C,S}) where {C,S}
    write(
        io,
        "FiniteWidthFrequencyCollision{",
        string(nameof(S)),
        "}(order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", fw::FiniteWidthFrequencyCollision{C,S}
) where {C,S}
    write(
        io,
        "FiniteWidthFrequencyCollision{",
        string(nameof(S)),
        "} (order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, fw::FiniteWidthEvaluatedCollision{C,S}) where {C,S}
    write(
        io,
        "FiniteWidthEvaluatedCollision{",
        string(nameof(S)),
        "}(order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", fw::FiniteWidthEvaluatedCollision{C,S}
) where {C,S}
    write(
        io,
        "FiniteWidthEvaluatedCollision{",
        string(nameof(S)),
        "} (order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, fw::FiniteWidthLinearization{C,S}) where {C,S}
    write(
        io,
        "FiniteWidthLinearization{",
        string(nameof(S)),
        "}(order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", fw::FiniteWidthLinearization{C,S}
) where {C,S}
    write(
        io,
        "FiniteWidthLinearization{",
        string(nameof(S)),
        "} (order=",
        string(fw.order),
        ", target=",
        string(name(fw.target)),
        ")",
    )
    return nothing
end

#########################
#  Contours & Wigner Jets
#########################

function Base.show(io::IO, ::MIME"text/plain", A::MatsubaraKeldyshBlock{S,T}) where {S,T}
    write(io, "MatsubaraKeldyshBlock{", string(nameof(S)), ",", string(T), "}")
    if A.retarded isa AbstractMatrix
        write(
            io,
            " (nt=",
            string(size(A.retarded, 1)),
            ", nτ=",
            string(size(A.matsubara, 1)),
            ")",
        )
    else
        write(
            io,
            "\n  R=",
            string(A.retarded),
            ", A=",
            string(A.advanced),
            ", <=",
            string(A.lesser),
            ", >=",
            string(A.greater),
            "\n  M=",
            string(A.matsubara),
            ", ⌉=",
            string(A.right_mixing),
            ", ⌈=",
            string(A.left_mixing),
        )
    end
    return nothing
end

#########################
#  Additional Public-Returned IR Types
#########################

function Base.show(io::IO, m::LorentzianSpectralModel{C,S}) where {C,S}
    write(
        io,
        "LorentzianSpectralModel{",
        string(nameof(S)),
        "}(",
        _count_str(length(m.data), "line"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::LorentzianSpectralModel{C,S}) where {C,S}
    show(io, m)
    return nothing
end

function Base.show(io::IO, eom::TwoPIOnePointEOM{C,S}) where {C,S}
    write(
        io,
        "TwoPIOnePointEOM{",
        string(nameof(S)),
        "}(order=",
        string(eom.order),
        ", ",
        _count_str(length(eom.diagrams), "diagram"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", eom::TwoPIOnePointEOM{C,S}) where {C,S}
    show(io, eom)
    return nothing
end

function Base.show(io::IO, k::RegularBlockedKernel)
    write(
        io,
        string(nameof(typeof(k))),
        "(order=",
        string(k.order),
        ", ",
        _count_str(length(k.regular), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", k::RegularBlockedKernel)
    show(io, k)
    return nothing
end

function Base.show(io::IO, k::CollisionKernelData)
    write(
        io,
        string(nameof(typeof(k))),
        "(order=",
        string(k.order),
        ", ",
        _count_str(length(k.terms), "sector"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", k::CollisionKernelData)
    show(io, k)
    return nothing
end

function Base.show(io::IO, l::OccupationLinearization{C,S}) where {C,S}
    write(
        io,
        "OccupationLinearization{",
        string(nameof(S)),
        "}(",
        _count_str(length(l.terms), "term"),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", l::OccupationLinearization{C,S}) where {C,S}
    show(io, l)
    return nothing
end

function Base.show(io::IO, l::BackgroundOccupationLinearization{C,S}) where {C,S}
    write(
        io,
        "BackgroundOccupationLinearization{",
        string(nameof(S)),
        "}(",
        _count_str(length(l.terms), "term"),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", l::BackgroundOccupationLinearization{C,S}
) where {C,S}
    show(io, l)
    return nothing
end

function Base.show(io::IO, j::WignerPhaseSpaceJet)
    write(
        io,
        "WignerJet(val=",
        string(j.value),
        ", ∂X=",
        string(j.dX),
        ", ∂p=",
        string(j.dp),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", j::WignerPhaseSpaceJet)
    write(
        io,
        "WignerJet\n  value: ",
        string(j.value),
        "\n  ∂X:    ",
        string(j.dX),
        "\n  ∂p:    ",
        string(j.dp),
    )
    return nothing
end
