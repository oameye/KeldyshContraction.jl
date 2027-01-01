module KeldyshFFTWExt

using FFTW: fft!, ifft!
using KeldyshContraction: KeldyshContraction

# Below this many products the direct sum is faster.
const DIRECT_PRODUCTS = 10_000

function KeldyshContraction.valid_convolution(
    g::Matrix{ComplexF64}, f::Matrix{ComplexF64}
)::Matrix{ComplexF64}
    n1, n2 = size(g)
    valid = (n1:size(f, 1), n2:size(f, 2))
    if length(g) * prod(length, valid) <= DIRECT_PRODUCTS
        return invoke(
            KeldyshContraction.valid_convolution,
            Tuple{AbstractMatrix{ComplexF64},AbstractMatrix{ComplexF64}},
            g,
            f,
        )
    end
    # The wrapped-around part of the cyclic convolution stays outside the valid range.
    padded = map(n -> nextprod((2, 3, 5, 7), n), size(f))
    a, b = zeros(ComplexF64, padded), zeros(ComplexF64, padded)
    a[axes(g)...] = g
    b[axes(f)...] = f
    fft!(a)
    fft!(b)
    a .*= b
    ifft!(a)
    return a[valid...]
end

end
