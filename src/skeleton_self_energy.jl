function _skeleton_fourier_diagrams(
    diagrams::FourierDiagrams{C,S,E1,E2}
) where {C<:Number,S<:Statistics,E1,E2}
    out = FourierDiagrams{C,S,E1,E2}()
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_two_particle_irreducible(coordinate_edges) || continue
        out.diagrams[graph] = copy(contributions)
    end
    return out
end

function skeleton_self_energy(G::FourierDressedPropagator{C,S,O}) where {C,S,O}
    Σ = SelfEnergy(G)
    return SelfEnergy(
        _skeleton_fourier_diagrams(Σ.keldysh),
        _skeleton_fourier_diagrams(Σ.retarded),
        _skeleton_fourier_diagrams(Σ.advanced),
        Val(O),
        Σ.parameter,
        Σ.target,
    )
end
