# Pointwise operations. Each is an `@inline` function of the Cartesian index I, run by one generic KernelAbstractions
# kernel on GPUs, and by a loop on the CPU, threaded over the last dimension when Julia runs with several threads (a
# KernelAbstractions launch on the CPU allocates). Masks: `nothing` (every entry is an
# unknown) or an array, nonzero = unknown. Element types come from the arrays: no Float64 constant appears, so
# Float32 runs on devices without Float64 (Metal).

@inline isunknown(::Nothing, I) = true
@inline isunknown(m, I) = @inbounds !iszero(m[I])

# Probing kernels: they run on the entries of one colour only (strided views, see `colour_view`).
"x = x0 + h on the unknowns (x = x0 on fixed entries)."
@inline function perturb_at!(I, x, x0, mask, h)
    @inbounds x[I] = isunknown(mask, I) ? x0[I] + h : x0[I]
end

"x = x0."
@inline restore_at!(I, x, x0) = (@inbounds x[I] = x0[I]; nothing)

"D[I] = (R[I] - R0[I]) / h on the unknowns (the diagonal entries of the Jacobian, rows of the colour)."
@inline function diagonal_at!(I, D, R, R0, mask, ih)
    @inbounds if isunknown(mask, I)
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
        cpu_loop!(f, A, args...)
    end
    return nothing
end

# CPU: threaded over the last dimension (one contiguous block per thread) for arrays of at least CPU_THREAD_MIN entries;
# the operations are pointwise (each I writes A[I] only), so the order does not matter. The serial loop does not
# allocate; a threaded launch allocates its tasks (≈ 1.6 kB with 4 threads), negligible next to the work.
const CPU_THREAD_MIN = 1 << 14
const CPU_THREADS = Ref(true)

"""
    cpu_threads!(on::Bool) -> previous setting

Switch the threading of the CPU loops of the package on (default) or off, for all subsequent calls. Off: serial loops
whatever the number of Julia threads, e.g. when the caller already uses the cores (one MPI rank per core, a threaded
loop over subdomains). Threading needs Julia started with several threads (`julia -t 8`) and applies to arrays of at
least 16 384 entries. Returns the previous setting; `cpu_threads!()` returns the current one without changing it.
"""
cpu_threads!(on::Bool) = (old = CPU_THREADS[]; CPU_THREADS[] = on; old)
cpu_threads!() = CPU_THREADS[]

function cpu_loop!(f::F, A, args::Vararg{Any,N}) where {F,N}
    if !CPU_THREADS[] || Threads.nthreads() == 1 || length(A) < CPU_THREAD_MIN || ndims(A) == 0
        for I in CartesianIndices(A)
            f(I, A, args...)
        end
    else
        # behind an inference barrier: the callers (closures over tuples of fields) stay inferable and allocation-free;
        # one dynamic dispatch per threaded launch, on large arrays only
        Base.inferencebarrier(cpu_loop_threaded!)(f, A, args...)
    end
    return nothing
end
function cpu_loop_threaded!(f::F, A, args::Vararg{Any,N}) where {F,N}   # the closure stays out of cpu_loop!
    ax = axes(A)
    Threads.@threads for k in last(ax)                               # (:dynamic: may be nested in a threaded loop)
        for I in CartesianIndices((Base.front(ax)..., k:k))
            f(I, A, args...)
        end
    end
    return nothing
end

"""
    cpu_kloop(f, ks, n, args...)

`f(ks, args...)`: a hand-written CPU loop (the star patches) over the outer index range `ks`, split into one contiguous
block of `ks` per thread under the same conditions as [`launch!`](@ref) (several threads, `cpu_threads!()`, `n` ≥
CPU_THREAD_MIN entries of work), one call with all of `ks` otherwise: the serial path is the loop itself. `f` must
write only entries of its own k.
"""
function cpu_kloop(f::F, ks, n::Integer, args::Vararg{Any,N}) where {F,N}
    if !CPU_THREADS[] || Threads.nthreads() == 1 || n < CPU_THREAD_MIN || length(ks) < 2
        f(ks, args...)
    else
        Base.inferencebarrier(cpu_kloop_threaded)(f, ks, args...)   # as cpu_loop!: callers stay inferable
    end
    return nothing
end
function cpu_kloop_threaded(f::F, ks, args::Vararg{Any,N}) where {F,N}
    nk = length(ks); nb = min(Threads.nthreads(), nk)
    Threads.@threads for b in 1:nb
        f(ks[div((b - 1) * nk, nb)+1:div(b * nk, nb)], args...)
    end
    return nothing
end

apply_mask!(v::Tuple, m::Tuple) = tforeach(v, m) do vc, mc
    mc === nothing || launch!(mask_at!, vc, mc)
end
