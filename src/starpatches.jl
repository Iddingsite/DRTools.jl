# Star patches of staggered velocity fields: additive Schwarz on the blocks of the velocities on the faces that touch
# one mesh entity (its "star"). The centre is a type parameter:
#   StarPatches{:vertex, 2}: 2D, the two Vx and two Vy around a grid vertex (4×4 blocks; src/patches.jl);
#   StarPatches{:edge, 3}:   3D, the four face velocities around a grid edge (4×4 blocks, three families; src/patches3d.jl);
#   StarPatches{:vertex, 3}: 3D, the twelve face velocities touching a grid vertex (12×12 blocks; src/patches_vertex3d.jl).
# Why stars: a grad-div term γ ∇(∇·v) with γ ≫ η makes the divergence-free fields near-null modes of the momentum
# operator, and the smallest of them (the circulation around a 2D vertex or a 3D edge) lies in one star; patches that
# contain them are robust in γ/η (Schöberl 1999; Arnold, Falk & Winther 2000; Farrell, Mitchell & Wechsung 2019).

"""
    M = StarPatches(R, x; center)
    M = StarPatches{center}(R, x)        # or StarPatches{center, dimension}(R, x)

Workspace and state of the star-patch preconditioner for staggered velocity fields `x` (and their residual `R`, same
structure), on any backend: additive Schwarz on the blocks of the velocities on the faces that touch one mesh entity,
the `center` (`:vertex` or `:edge`):

| `x` | `center` | patch | block |
|---|---|---|---|
| `(Vx, Vy)`, 2D | `:vertex` (default) | the two Vx and two Vy around a grid vertex | 4×4 |
| `(Vx, Vy, Vz)`, 3D | `:edge` (default) | the four face velocities around a grid edge (edges along x, y, z) | 4×4 |
| `(Vx, Vy, Vz)`, 3D | `:vertex` | the twelve face velocities touching a grid vertex | 12×12 |

Layout: with `ncx × ncy (× ncz)` cells, each velocity component has `nc ∓ 1` nodes along its own direction (interior
nodes only, or all nodes with the boundary ones fixed by a mask) and `nc` across; one-based indices. Filled by
[`patch_preconditioner!`](@ref); passed to [`dr_update!`](@ref) and [`update_dr_parameters!`](@ref) in place of the
Jacobi preconditioner (the diagonal from [`diagonal_preconditioner`](@ref)), and to [`λmax_lanczos!`](@ref) (keyword
`M`) and [`patch_solve!`](@ref). `DynamicRelaxationTools.center(M)` returns the centre.

MAC velocities are the degrees of freedom of the lowest-order Raviart–Thomas element: the 2D vertex stars are the
vertex-star (Arnold–Falk–Winther) relaxation of grad-div problems. A 3D edge star is a 2D vertex star of the plane
normal to the edge, and holds the smallest divergence-free field of the 3D grid (the curl of a vector potential that
is 1 on that edge). A 3D vertex star holds the six edge circulations at its vertex: fewer iterations than edge stars,
at about three times the storage (78 numbers per vertex instead of 30 per cell) and work per iteration.
"""
struct StarPatches{K,N,TB,TY,X<:Tuple,R<:Tuple}
    sh::NTuple{N,Int}       # component f index along f = vertex index - sh[f] (1: interior nodes only, 0: all nodes)
    B::TB                   # per patch: block entries, then those of its inverse (upper triangle, column-wise)
    x0::X
    xb::X
    R0::R
    W::X                    # work: R - R0
    Z::X                    # work: M⁻¹ (R - R0)
    Y::TY                   # CPU work: per patch, its inverse block times its values of r (empty on GPUs)
    s::Base.RefValue{Int}
end
StarPatches{K,N}(sh, B::TB, x0::X, xb::X, R0::R, W::X, Z::X, Y::TY, s) where {K,N,TB,TY,X,R} =
    StarPatches{K,N,TB,TY,X,R}(sh, B, x0, xb, R0, W, Z, Y, s)

const VertexStar2D = StarPatches{:vertex,2}
const EdgeStar3D   = StarPatches{:edge,3}

"Centre of the patches, `:vertex` or `:edge`."
center(::StarPatches{K}) where {K} = K

default_center(x) = length(comps(x)) == 3 ? :edge : :vertex
StarPatches(R, x; center::Symbol=default_center(x)) = StarPatches{center}(R, x)
function StarPatches{K}(R, x) where {K}
    K in (:vertex, :edge) || throw(ArgumentError("StarPatches: center = :$K; expected :vertex or :edge"))
    n = length(comps(x))
    n in (2, 3) || throw(ArgumentError("StarPatches: x has $n fields; expected (Vx, Vy) in 2D or (Vx, Vy, Vz) in 3D"))
    K === :edge && return edge_star_3d(R, x)
    return n == 3 ? vertex_star_3d(R, x) : vertex_star_2d(R, x)
end
function StarPatches{K,N}(R, x) where {K,N}
    n = length(comps(x))
    n == N || throw(ArgumentError("StarPatches{:$K,$N}: x has $n fields, expected $N"))
    return StarPatches{K}(R, x)
end

# Block and work storage of all star patches: ONE array of n slots per patch, `(; a, first)`. CPU: slot first,
# (n, np...): a patch reads its entries in one stream. GPU: slot last, (np..., n): coalesced across threads. Not n
# separate arrays: on the CPU n streams defeat the prefetchers, and a GPU kernel taking n arrays loads a descriptor and
# computes an index per array (10 times slower for the 78 entries of a 3D vertex star, 1.6–1.9 times for the 10 of an
# edge star). A NamedTuple, so that KernelAbstractions adapts it to GPUs.
function slot_storage(like, T, n, nv)
    first = !isgpu(like)
    a = first ? similar(like, T, n, nv...) : similar(like, T, nv..., n)
    return (; a=fill!(a, zero(T)), first=Val(first))
end
@inline sidx(::Val{true}, s, C) = (s, Tuple(C)...)
@inline sidx(::Val{false}, s, C) = (Tuple(C)..., s)
@inline bget(B::NamedTuple, s, C) = @inbounds B.a[sidx(B.first, s, C)...]
@inline bset!(B::NamedTuple, s, C, v) = (@inbounds B.a[sidx(B.first, s, C)...] = v; nothing)
@inline badd!(B::NamedTuple, s, C, v) = (@inbounds B.a[sidx(B.first, s, C)...] += v; nothing)
"The patch-sized array of slot s (a view)."
bslot(B::NamedTuple, s) = B.first === Val(true) ? selectdim(B.a, 1, s) : selectdim(B.a, ndims(B.a), s)
bzero!(B::NamedTuple) = fill!(B.a, zero(eltype(B.a)))
