# Generic "fields": an array or a tuple of arrays, handled internally as a tuple of components. Components may have
# different types and sizes, so they are never indexed with a runtime integer (type-unstable on heterogeneous tuples):
# every loop over components is a `map` over tuples (unrolled at compile time, no allocation).

comps(x::AbstractArray) = (x,)
comps(x::Tuple) = x
"Back to the user's structure: an array if `like` is an array, a tuple otherwise."
restructure(::AbstractArray, t::Tuple) = t[1]
restructure(::Tuple, t::Tuple) = t

"Apply `f` to the components of the tuples `ts` (in step), for its side effects."
tforeach(f::F, ts::Tuple...) where {F} = (map((c...) -> (f(c...); nothing), ts...); nothing)

"Masks as a tuple of components (`nothing`: every entry is an unknown)."
masks(::Nothing, xs::Tuple) = map(_ -> nothing, xs)
function masks(m, xs::Tuple)
    mc = comps(m)
    length(mc) == length(xs) || throw(ArgumentError("mask: $(length(mc)) components for $(length(xs)) fields"))
    return mc
end

"Zero-initialised copies of the structure of `t` (workspaces: rows a residual never writes stay finite)."
fsimilar(t::Tuple) = map(c -> fill!(similar(c), zero(eltype(c))), t)
"""
    y = zeros_like(x)

A zero-initialised field with the structure of `x`: an array if `x` is an array, a tuple of arrays if `x` is a tuple
(same component types, sizes and backend). For workspaces such as the residual snapshot `R0` of
[`update_dr_parameters!`](@ref) or the velocity `∂x∂τ`.
"""
zeros_like(x::Union{AbstractArray,Tuple}) = restructure(x, fsimilar(comps(x)))
fcopy!(a::Tuple, b::Tuple) = (tforeach(copyto!, a, b); a)
fzero!(t::Tuple) = (tforeach(c -> fill!(c, zero(eltype(c))), t); t)

isgpu(A) = !(KA.get_backend(A) isa KA.CPU)

"Inner product: a SIMD loop on the CPU (no allocation), a fused reduction on GPUs (a small device buffer)."
_dot(a::AbstractArray, b::AbstractArray) =
    isgpu(a) ? mapreduce(*, +, a, b)::promote_type(eltype(a), eltype(b)) : _dot_cpu(a, b)
function _dot_cpu(a, b)
    s = zero(promote_type(eltype(a), eltype(b)))
    @inbounds @simd for I in eachindex(a, b)
        s += a[I] * b[I]
    end
    return s
end
"max_I |g| / |d| over the entries with d ≠ 0 (Gershgorin ratios)."
_maxratio(G::AbstractArray, D::AbstractArray) =
    isgpu(G) ? mapreduce((g, d) -> iszero(d) ? zero(g) : g / abs(d), max, G, D)::_ratiotype(G, D) : _maxratio_cpu(G, D)
_ratiotype(G, D) = typeof(zero(eltype(G)) / one(eltype(D)))
function _maxratio_cpu(G, D)
    r = zero(eltype(G))
    @inbounds for I in eachindex(G, D)
        d = D[I]
        iszero(d) || (r = max(r, G[I] / abs(d)))
    end
    return r
end

"Σ over the entries of f(x₁[I], x₂[I], ...), the entries with m[I] == 0 skipped (m = nothing: none)."
_mapsum(f::F, m, xs::Vararg{AbstractArray,N}) where {F,N} =
    isgpu(first(xs)) ? _mapsum_gpu(f, m, xs...) : _mapsum_cpu(f, m, xs...)
# GPU reductions over several arrays: the result type is asserted, since GPUArrays' `mapreduce` is not inferred when
# the arrays are views (SubArrays of device arrays).
_mapsum_gpu(f::F, ::Nothing, xs::Vararg{AbstractArray,N}) where {F,N} = mapreduce(f, +, xs...)::_maptype(f, xs...)
_mapsum_gpu(f::F, m, xs::Vararg{AbstractArray,N}) where {F,N} =
    mapreduce((mi, x...) -> (v = f(x...); ifelse(iszero(mi), zero(v), v)), +, m, xs...)::_maptype(f, xs...)
_maptype(f::F, xs::Vararg{AbstractArray,N}) where {F,N} = typeof(f(map(x -> zero(eltype(x)), xs)...))
@inline _keep(::Nothing, I, v) = v
@inline _keep(m, I, v) = @inbounds ifelse(iszero(m[I]), zero(v), v)
function _mapsum_cpu(f::F, m, xs::Vararg{AbstractArray,N}) where {F,N}
    s = zero(promote_type(map(eltype, xs)...))
    @inbounds @simd for I in eachindex(xs...)
        s += _keep(m, I, f(map(x -> x[I], xs)...))
    end
    return s
end
"Σ over the components (masks ms) and entries of f(x₁, x₂, ...) for fields xs (tuples of components)."
fmapsum(f::F, ms::Tuple, xs::Vararg{Tuple,N}) where {F,N} = sum(map((m, c...) -> _mapsum(f, m, c...), ms, xs...))

"Inner product of two fields."
fdot(a::Tuple, b::Tuple) = sum(map(_dot, a, b))
fnorm(a::Tuple) = sqrt(fdot(a, a))
"Maximum over the components of `mapreduce(f, max, c)` (single-array reductions: no allocation on the CPU)."
fmax(f::F, t::Tuple) where {F} = maximum(map(c -> mapreduce(f, max, c), t))

synchronize(t::Tuple) = KA.synchronize(KA.get_backend(first(t)))

"Common real type of the components."
realtype(t::Tuple) = promote_type(map(c -> real(eltype(c)), t)...)

function check_fields(R::Tuple, x::Tuple)
    length(R) == length(x) || throw(ArgumentError("R has $(length(R)) components, x has $(length(x))"))
    tforeach(R, x) do Rc, xc
        size(Rc) == size(xc) || throw(DimensionMismatch("size(R) = $(size(Rc)) ≠ size(x) = $(size(xc))"))
    end
end

"Fields `a` have the structure of the fields `b`: same number of components, same sizes."
function check_same(a::Tuple, b::Tuple, what)
    length(a) == length(b) || throw(ArgumentError("$what: $(length(a)) components, expected $(length(b))"))
    tforeach(a, b) do ac, bc
        size(ac) == size(bc) || throw(DimensionMismatch("$what: size $(size(ac)) ≠ field size $(size(bc))"))
    end
end
"Mask components (or `nothing`) have the sizes of the fields."
check_masks(ms::Tuple, xs::Tuple) = tforeach(ms, xs) do mc, xc
    mc === nothing || size(mc) == size(xc) ||
        throw(DimensionMismatch("mask: size $(size(mc)) ≠ field size $(size(xc))"))
end

"Workspace fields `ws` match the fields `t` (component sizes)."
function check_workspace(ws::Tuple, t::Tuple, name)
    length(ws) == length(t) || throw(ArgumentError("$name: workspace for $(length(ws)) fields, got $(length(t))"))
    tforeach(ws, t) do w, c
        size(w) == size(c) || throw(DimensionMismatch("$name: workspace size $(size(w)) ≠ field size $(size(c))"))
    end
end
