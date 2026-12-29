function _exact_rref_with_source(
    A::Matrix{MomentumCoefficient}, source::Matrix{MomentumCoefficient}
)
    nrows, ncols = size(A)
    size(source, 1) == nrows || throw(DimensionMismatch("source row count must match A"))
    nsource = size(source, 2)
    total = ncols + nsource
    augmented = Matrix{MomentumCoefficient}(undef, nrows, total)

    for j in 1:ncols, i in 1:nrows
        augmented[i, j] = A[i, j]
    end
    for j in 1:nsource, i in 1:nrows
        augmented[i, ncols + j] = source[i, j]
    end

    pivots = Int[]
    row = 1
    for col in 1:ncols
        row > nrows && break

        pivot = 0
        for candidate in row:nrows
            if !iszero(augmented[candidate, col])
                pivot = candidate
                break
            end
        end
        iszero(pivot) && continue

        if pivot != row
            for j in 1:total
                augmented[row, j], augmented[pivot, j] = augmented[pivot, j],
                augmented[row, j]
            end
        end

        pivot_value = augmented[row, col]
        for j in col:total
            augmented[row, j] /= pivot_value
        end

        for other in 1:nrows
            other == row && continue
            factor = augmented[other, col]
            iszero(factor) && continue
            for j in col:total
                augmented[other, j] -= factor * augmented[row, j]
            end
        end

        push!(pivots, col)
        row += 1
    end

    reduced = Matrix{MomentumCoefficient}(undef, nrows, ncols)
    transformed_source = Matrix{MomentumCoefficient}(undef, nrows, nsource)
    for j in 1:ncols, i in 1:nrows
        reduced[i, j] = augmented[i, j]
    end
    for j in 1:nsource, i in 1:nrows
        transformed_source[i, j] = augmented[i, ncols + j]
    end
    return reduced, transformed_source, pivots
end
