# Package-owned stable sort for small-to-medium internal collections.
# Avoids compiling Base.Sort's multi-layer algorithm selection (CheckSorted, ComputeExtrema,
# ConsiderRadixSort, ScratchQuickSort/partition!) for every (element type, comparator) pair,
# while staying allocation-free and faster than Base.sort! for n <= 32.

const STABLE_SORT_RUN = 32

struct ByComparator{F,L}
    by::F
    lt::L
end

@inline function (cmp::ByComparator{F,L})(a, b)::Bool where {F,L}
    return cmp.lt(cmp.by(a), cmp.by(b))
end

struct PermComparator{V<:AbstractVector,L}
    keys::V
    lt::L
end

@inline function (cmp::PermComparator{V,L})(i::Int, j::Int)::Bool where {V,L}
    return @inbounds cmp.lt(cmp.keys[i], cmp.keys[j])
end

function insertion_sort!(values::Vector{T}, lo::Int, hi::Int, lt::F)::Nothing where {T,F}
    @inbounds for i in (lo + 1):hi
        val = values[i]
        j = i - 1
        while j >= lo && lt(val, values[j])
            values[j + 1] = values[j]
            j -= 1
        end
        values[j + 1] = val
    end
    return nothing
end

function merge_runs!(
    dst::Vector{T}, src::Vector{T}, lo::Int, mid::Int, hi::Int, lt::F
)::Nothing where {T,F}
    i = lo
    j = mid + 1
    k = lo
    @inbounds while i <= mid && j <= hi
        if lt(src[j], src[i])
            dst[k] = src[j]
            j += 1
        else
            dst[k] = src[i]
            i += 1
        end
        k += 1
    end
    @inbounds while i <= mid
        dst[k] = src[i]
        i += 1
        k += 1
    end
    @inbounds while j <= hi
        dst[k] = src[j]
        j += 1
        k += 1
    end
    return nothing
end

function stable_sort!(values::Vector{T}, lt::F=isless)::Vector{T} where {T,F}
    n = length(values)
    n <= 1 && return values
    if n <= STABLE_SORT_RUN
        insertion_sort!(values, 1, n, lt)
        return values
    end
    for lo in 1:STABLE_SORT_RUN:n
        insertion_sort!(values, lo, min(lo + STABLE_SORT_RUN - 1, n), lt)
    end
    src = values
    dst = similar(values)
    width = STABLE_SORT_RUN
    while width < n
        for lo in 1:(2 * width):n
            mid = lo + width - 1
            if mid < n
                merge_runs!(dst, src, lo, mid, min(lo + 2 * width - 1, n), lt)
            else
                @inbounds for idx in lo:n
                    dst[idx] = src[idx]
                end
            end
        end
        src, dst = dst, src
        width *= 2
    end
    src === values || copyto!(values, src)
    return values
end

function stable_sort(values::Vector{T}, lt::F=isless)::Vector{T} where {T,F}
    return stable_sort!(copy(values), lt)
end

function stable_sort(values::AbstractVector{T}, lt::F=isless)::Vector{T} where {T,F}
    return stable_sort!(collect(T, values), lt)
end

function stable_sort_by!(values::Vector{T}, by::F, lt::L=isless)::Vector{T} where {T,F,L}
    return stable_sort!(values, ByComparator(by, lt))
end

function stable_sort_by(
    values::AbstractVector{T}, by::F, lt::L=isless
)::Vector{T} where {T,F,L}
    return stable_sort!(collect(T, values), ByComparator(by, lt))
end

function stable_sortperm(keys::AbstractVector, lt::L=isless)::Vector{Int} where {L}
    perm = collect(1:length(keys))
    return stable_sort!(perm, PermComparator(keys, lt))
end

function stable_sortperm_by(
    keys::AbstractVector, by::F, lt::L=isless
)::Vector{Int} where {F,L}
    perm = collect(1:length(keys))
    return stable_sort!(perm, PermComparator(keys, ByComparator(by, lt)))
end
