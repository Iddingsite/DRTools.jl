# Pointwise operations. Each is an `@inline` function of the Cartesian index I, run by one generic KernelAbstractions
# kernel on GPUs, and by a plain loop on the CPU (a KernelAbstractions launch on the CPU spawns tasks and allocates;
# these operations are memory-bound and cheap next to a residual evaluation). Masks: `nothing` (every entry is an
# unknown) or an array, nonzero = unknown. Element types come from the arrays: no Float64 constant appears, so
# Float32 runs on devices without Float64 (Metal).

@inline isunknown(::Nothing, I) = true
@inline isunknown(m, I) = @inbounds !iszero(m[I])

"Whether the Cartesian index I belongs to colour c of period p: (I_d - c_d) mod p_d = 0 in every direction d."
@inline incolour(I::NTuple{N,Int}, c::NTuple{N,Int}, p::NTuple{N,Int}) where {N} =
    all(ntuple(d -> mod(I[d] - c[d], p[d]) == 0, Val(N)))

"x = x0 + h e_c (e_c: the unknowns of colour c)."
@inline function perturb_at!(I, x, x0, mask, c, p, h)
    @inbounds x[I] = (incolour(Tuple(I), c, p) && isunknown(mask, I)) ? x0[I] + h : x0[I]
end

"D[I] = (R[I] - R0[I]) / h for the rows of colour c (the diagonal entries of the Jacobian)."
@inline function diagonal_at!(I, D, R, R0, mask, c, p, ih)
    @inbounds if incolour(Tuple(I), c, p) && isunknown(mask, I)
        D[I] = (R[I] - R0[I]) * ih
    end
end

"Row sums: G[I] += |R[I] - R0[I]| / h on the unknown rows."
@inline function rowsum_at!(I, G, R, R0, mask, ih)
    @inbounds if isunknown(mask, I)
        G[I] += abs(R[I] - R0[I]) * ih
    end
end

# splitmix64 finaliser: a counter-based hash, so the random start vector is reproducible and needs no host copy
@inline function mix64(z::UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
@inline function hash_index(I::NTuple{N,Int}, seed::UInt64) where {N}
    z = seed
    for d in 1:N
        z = mix64(z + UInt64(I[d]) * 0x9e3779b97f4a7c15)
    end
    return z
end

"v[I] = uniform in [-1, 1) on the unknowns, 0 elsewhere (deterministic in seed and index; 24 bits, no Float64)."
@inline function random_at!(I, v, mask, seed)
    T = eltype(v)
    @inbounds if isunknown(mask, I)
        u = Float32(hash_index(Tuple(I), seed) >> 40) * 5.9604645f-8
        v[I] = T(2u - 1)
    else
        v[I] = zero(T)
    end
end

"Zero the fixed entries: v[I] = 0 where mask[I] == 0."
@inline function mask_at!(I, v, mask)
    @inbounds isunknown(mask, I) || (v[I] = zero(eltype(v)))
end

@kernel function pointwise_kernel!(f, A, args)
    I = @index(Global, Cartesian)
    f(I, A, args...)
end

"Run `f(I, A, args...)` for every Cartesian index I of A, on A's backend."
function launch!(f::F, A, args::Vararg{Any,N}) where {F,N}       # Vararg{Any,N}: force specialisation
    if isgpu(A)
        pointwise_kernel!(KA.get_backend(A))(f, A, args; ndrange=size(A))
    else
        for I in CartesianIndices(A)
            f(I, A, args...)
        end
    end
    return nothing
end

apply_mask!(v::Tuple, m::Tuple) = tforeach(v, m) do vc, mc
    mc === nothing || launch!(mask_at!, vc, mc)
end
