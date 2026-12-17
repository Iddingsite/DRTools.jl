# Matrix-free multilevel preconditioners for DR: Bramble-Pasciak-Xu (BPX, additive) and the symmetric multigrid V-cycle.
#
# The coarse levels are rediscretisations: the user provides the problem on every level (the same residual function
# with coarsened coefficients, own arrays), so no operator is assembled or stored. The level operator is applied as
# A e = s (R(e) - R(0)) (R affine, s the sign of the diagonal), its diagonal and λmax(D⁻¹A) are probed once. Transfers
# between levels: separable linear interpolation P per field and direction (layout :face, :cell, :cell_dirichlet,
# :node), restriction R = Pᵀ / 2ᴺ (full weighting: R A_h P ≈ A_2h for second-order operators in FD form).
#
#   BPX:      M r = Σ_ℓ P̂_ℓ D_ℓ⁻¹ R̂_ℓ r            (restrict down, scale by the level diagonals, prolong up and add)
#   V-cycle:  ν damped-Jacobi sweeps, coarse correction (recursion), ν sweeps; νc sweeps on the coarsest level
#
# Both are symmetric positive definite (R ∝ Pᵀ, symmetric smoothing with ω = 1/λmax(D⁻¹A) < 2/λmax). DR uses them as
# the Jacobi preconditioner: ∂u∂τ = β ∂u∂τ - s M R. λmin cannot be estimated in the M⁻¹ norm: use AR-DR.

const LAYOUT_CODES = (face=1, cell=2, cell_dirichlet=3, node=4)
layout_code(s::Symbol) = haskey(LAYOUT_CODES, s) ? LAYOUT_CODES[s] :
    throw(ArgumentError("layout: :face, :cell, :cell_dirichlet or :node, got :$s"))

"Coarse number of entries along one direction (fine n), or an error if n cannot be coarsened."
function coarse_length(code::Int, n::Int)
    if code == 1                                                    # interior faces: 2m - 1 -> m - 1
        isodd(n) && n >= 3 || throw(ArgumentError("layout :face needs an odd number ≥ 3 of entries, got $n"))
        return (n - 1) ÷ 2
    elseif code == 2 || code == 3                                   # cell centres: 2m -> m
        iseven(n) && n >= 2 || throw(ArgumentError("layout :cell needs an even number of entries, got $n"))
        return n ÷ 2
    else                                                            # nodes incl. boundaries: 2m - 1 -> m
        isodd(n) && n >= 3 || throw(ArgumentError("layout :node needs an odd number ≥ 3 of entries, got $n"))
        return (n - 1) ÷ 2 + 1
    end
end

# --- 1D transfers along direction d (pointwise: gather form, no atomics) ----------------------------------------------

@inline setdim(I::CartesianIndex{N}, d, j) where {N} = CartesianIndex(ntuple(k -> k == d ? j : I[k], Val(N)))

"Prolongation along d: out (fine along d) from c (coarse along d), other directions of equal size."
@inline function prolong_line_at!(I::CartesianIndex, out, c, d, code)
    T = eltype(out); i = I[d]; m = size(c, d)
    @inbounds if code == 1                                          # faces: coincident, then midpoints
        if iseven(i)
            v = c[setdim(I, d, i ÷ 2)]
        else
            J = (i + 1) ÷ 2
            v = (J > 1 ? c[setdim(I, d, J - 1)] : zero(T)) / 2 + (J <= m ? c[setdim(I, d, J)] : zero(T)) / 2
        end
    elseif code == 4                                                # nodes
        v = isodd(i) ? c[setdim(I, d, (i + 1) ÷ 2)] : (c[setdim(I, d, i ÷ 2)] + c[setdim(I, d, i ÷ 2 + 1)]) / 2
    else                                                            # cell centres, mirror (2) or Dirichlet (3) ghosts
        bc = code == 2 ? one(T) : -one(T)
        J = (i + 1) ÷ 2; cJ = c[setdim(I, d, J)]
        if isodd(i)
            v = 3cJ / 4 + (J > 1 ? c[setdim(I, d, J - 1)] : bc * cJ) / 4
        else
            v = 3cJ / 4 + (J < m ? c[setdim(I, d, J + 1)] : bc * cJ) / 4
        end
    end
    @inbounds out[I] = v
    return nothing
end
"Transpose of prolong_line_at!: out (coarse along d) from f (fine along d)."
@inline function restrict_line_at!(I::CartesianIndex, out, f, d, code)
    T = eltype(out); J = I[d]; m = size(out, d)
    @inbounds if code == 1
        v = f[setdim(I, d, 2J)] + (f[setdim(I, d, 2J - 1)] + f[setdim(I, d, 2J + 1)]) / 2
    elseif code == 4
        v = f[setdim(I, d, 2J - 1)] + ((J > 1 ? f[setdim(I, d, 2J - 2)] : zero(T)) + (J < m ? f[setdim(I, d, 2J)] : zero(T))) / 2
    else
        bc = code == 2 ? one(T) : -one(T)
        v = 3 * (f[setdim(I, d, 2J - 1)] + f[setdim(I, d, 2J)]) / 4 +
            (J > 1 ? f[setdim(I, d, 2J - 2)] : bc * f[setdim(I, d, 1)]) / 4 +
            (J < m ? f[setdim(I, d, 2J + 1)] : bc * f[setdim(I, d, 2m)]) / 4
    end
    @inbounds out[I] = v
    return nothing
end
# component loops on the level tuples: `cforeach` (map-based, see fsai.jl), which does not allocate on heterogeneous tuples
# (pointwise launches, not copyto!/fill!: threaded on the CPU, see launch!)
@inline zero_at!(I, a) = (@inbounds a[I] = zero(eltype(a)); nothing)
mlcopy!(a::Tuple, b::Tuple) = (cforeach((x, y) -> launch!(restore_at!, x, y), a, b); a)
mlzero!(a::Tuple) = (cforeach(x -> launch!(zero_at!, x), a); a)
@inline scale_at!(I, a, s) = (@inbounds a[I] *= s; nothing)
@inline ml_sweep_at!(I, z, r, t, D, mask, ω) = (@inbounds z[I] = isunknown(mask, I) ? z[I] + ω * (r[I] - t[I]) / D[I] : zero(eltype(z)); nothing)
@inline ml_scale_at!(I, z, r, D, mask, add) =
    (@inbounds z[I] = isunknown(mask, I) ? (add ? z[I] : zero(eltype(z))) + r[I] / D[I] : zero(eltype(z)); nothing)
@inline ml_axpy_at!(I, z, t, mask) = (@inbounds z[I] = isunknown(mask, I) ? z[I] + t[I] : zero(eltype(z)); nothing)
@inline ml_sub_at!(I, t, r, mask) = (@inbounds t[I] = isunknown(mask, I) ? r[I] - t[I] : zero(eltype(t)); nothing)
@inline ml_copy_at!(I, a, b, mask) = (@inbounds a[I] = isunknown(mask, I) ? b[I] : zero(eltype(a)); nothing)
@inline ml_op_at!(I, Ax, R, R0, s) = (@inbounds Ax[I] = s * (R[I] - R0[I]); nothing)

"Separable prolongation of one field: direction by direction, through buffers (fine in the directions done)."
function prolong_field!(out, c, buf, codes::NTuple{N,Int}) where {N}
    src = c
    for d in 1:N
        dst = d == N ? out : buf[d]
        launch!(prolong_line_at!, dst, src, d, codes[d])
        src = dst
    end
    return out
end
"Separable restriction of one field (transpose of the prolongation, times 1/2ᴺ)."
function restrict_field!(out, f, buf, codes::NTuple{N,Int}) where {N}
    src = f
    for d in 1:N
        dst = d == N ? out : buf[d]
        launch!(restrict_line_at!, dst, src, d, codes[d])
        src = dst
    end
    launch!(scale_at!, out, one(eltype(out)) / 2^N)
    return out
end

# --- the preconditioner -----------------------------------------------------------------------------------------------

"""
    M = MultilevelPreconditioner(residual!, problems; layout, kind=:bpx, ν=2, νc=20, k=20)

Matrix-free multilevel preconditioner of DR, from rediscretised levels: `problems[ℓ] = (; R, x, args, mask=nothing)`,
ℓ = 1 (fine) to L (coarsest), the problem on each level for `residual!(R, x, args...)` (an affine residual; fields:
arrays or tuples of arrays, views into ghost-padded arrays). Each level owns its arrays, level 1 included (a copy of
the fine problem, with the coefficients of the operator being solved): the preconditioner evaluates the residual on
it. The pressure, boundary values and sources of the levels do not matter (the operator is A e = s (R(e) - R(0))).

- `layout`: per field (a tuple of fields, or one for an array), per direction: `:face` (interior faces: 2m - 1 -> m - 1
  entries, boundary faces fixed), `:cell` (cell centres: 2m -> m, mirror ghosts: free slip, Neumann),
  `:cell_dirichlet` (cell centres, ghost = -value: Dirichlet at the wall), `:node` (nodes including the boundaries:
  2m - 1 -> m, fixed boundary nodes masked). Level ℓ + 1 must have the coarse sizes of level ℓ.
- `kind`: `:bpx` (Bramble-Pasciak-Xu, additive: restriction, scaling by the level diagonals, prolongation; no coarse
  operator applied) or `:vcycle` (symmetric V-cycle: `ν` damped-Jacobi sweeps before and after the coarse correction,
  `νc` on the coarsest level).
- `k`: Lanczos steps of the λmax estimates (per level at setup, and [`λmax_multilevel!`](@ref)).

Setup (also by [`multilevel_preconditioner!`](@ref)): per level, the diagonal by probing (period 3), λmax(D⁻¹A), R(0).
Use with [`dr_update!`](@ref) and AR-DR ([`update_dr_parameters!`](@ref) with `ardr = true`), λmax of M A from
[`λmax_multilevel!`](@ref). The applications do not allocate on the CPU.
"""
struct MultilevelPreconditioner{F,P<:AbstractVector,W<:AbstractVector,C<:Tuple,LW,V<:Tuple}
    residual!::F
    probs::P
    work::W
    codes::C
    kind::Symbol
    ν::Int
    νc::Int
    s::Base.RefValue{Int}
    lz::LW                     # Lanczos (λmax of M A): workspaces of level 1
    lv::V
end

function MultilevelPreconditioner(residual!::F, problems::AbstractVector; layout, kind::Symbol=:bpx, ν::Integer=2,
                                  νc::Integer=20, k::Integer=20) where {F}
    kind in (:bpx, :vcycle) || throw(ArgumentError("kind: :bpx or :vcycle"))
    length(problems) >= 2 || throw(ArgumentError("at least two levels"))
    probs = [(; R=comps(p.R), x=comps(p.x), args=p.args, mask=masks(get(p, :mask, nothing), comps(p.x)),
                Rs=p.R, xs=p.x) for p in problems]
    xs1  = probs[1].x
    lay  = layout isa Tuple && first(layout) isa Symbol ? (layout,) : layout
    length(lay) == length(xs1) || throw(ArgumentError("layout: $(length(lay)) fields for $(length(xs1))"))
    codes = map((l, xc) -> (length(l) == ndims(xc) || throw(ArgumentError("layout: $(length(l)) directions for a $(ndims(xc))D field"));
                            ntuple(d -> layout_code(l[d]), length(l))), lay, xs1)
    for l in 1:length(probs)-1, (f, cf) in enumerate(codes)
        nf, nc = size(probs[l].x[f]), size(probs[l+1].x[f])
        expect = ntuple(d -> coarse_length(cf[d], nf[d]), length(nf))
        nc == expect || throw(DimensionMismatch("level $(l+1), field $f: size $nc, expected $expect (coarsening of $nf)"))
    end
    work = map(eachindex(probs)) do l
        xs = probs[l].x
        vec() = map(c -> fill!(similar(c, eltype(c), size(c)), zero(eltype(c))), xs)
        nxt = l < length(probs) ? probs[l+1].x : xs
        # buffers of the transfers between l and l+1: prolongation (fine in directions ≤ d), restriction (coarse ≤ d)
        pbuf = map((f, c) -> ntuple(d -> fill!(similar(f, eltype(f), ntuple(q -> q <= d ? size(f, q) : size(c, q), ndims(f))), 0), max(ndims(f) - 1, 0)), xs, nxt)
        rbuf = map((f, c) -> ntuple(d -> fill!(similar(f, eltype(f), ntuple(q -> q <= d ? size(c, q) : size(f, q), ndims(f))), 0), max(ndims(f) - 1, 0)), xs, nxt)
        (; r=vec(), z=vec(), t=vec(), D=vec(), R0=map(c -> fill!(similar(c, eltype(c), size(c)), 0), probs[l].R),
           ω=Ref(one(realtype(xs))), pbuf, rbuf, ws=ProbeWorkspace(probs[l].Rs, probs[l].xs; rowsums=false),
           lw=LanczosWorkspace(probs[l].Rs, probs[l].xs; k))
    end
    lv = ntuple(_ -> map(c -> fill!(similar(c, eltype(c), size(c)), 0), xs1), 6)       # v, vp, Av, Avp, w, Aw
    lz = (; α=zeros(k), β=zeros(k), k)
    M = MultilevelPreconditioner(residual!, probs, work, codes, kind, Int(ν), Int(νc), Ref(0), lz, lv)
    return multilevel_preconditioner!(M)
end

"""
    multilevel_preconditioner!(M::MultilevelPreconditioner)

(Re)do the setup of `M` after a change of the coefficients in its level problems: per level, the diagonal by probing,
the damping ω = 1/λmax(D⁻¹A) of the smoothing, and R(0). Allocates only on the GPU (reductions).
"""
function multilevel_preconditioner!(M::MultilevelPreconditioner)
    for (p, w) in zip(M.probs, M.work)
        pc = diagonal_preconditioner!(w.ws, M.residual!, p.Rs, p.xs, p.args...; mask=p.mask, base=:zero)
        mlcopy!(w.D, comps(pc.P))
        M.s[] = pc.s
        # sharp bound θ + |β_k z_k|: the smoothing only needs ω < 2/λmax, and on small (coarse) levels the last β of the
        # safe bound is rounding noise once θ has converged (backend-dependent)
        l = λmax_lanczos!(w.lw, M.residual!, p.Rs, p.xs, p.args...; D=pc.D, mask=p.mask, k=min(M.lz.k, sum(length, p.xs)),
                          base=:zero, bound=:sharp)
        w.ω[] = one(w.ω[]) / l.λmax
        mlzero!(p.x); M.residual!(p.Rs, p.xs, p.args...); mlcopy!(w.R0, p.R)        # R(0)
    end
    return M
end

"Ax = A e on level l: A e = s (R(e) - R(0))."
function ml_apply_A!(Ax, e, M, l)
    p, w = M.probs[l], M.work[l]; s = eltype(first(Ax))(M.s[])
    mlcopy!(p.x, e)
    M.residual!(p.Rs, p.xs, p.args...)
    cforeach((a, R, R0) -> launch!(ml_op_at!, a, R, R0, s), Ax, p.R, w.R0)
    return Ax
end
ml_prolong!(out, c, M, l) = cforeach((o, ci, b, cd) -> prolong_field!(o, ci, b, cd), out, c, M.work[l].pbuf, M.codes)
ml_restrict!(out, f, M, l) = cforeach((o, fi, b, cd) -> restrict_field!(o, fi, b, cd), out, f, M.work[l].rbuf, M.codes)

function ml_bpx!(M)
    L = length(M.work)
    for l in 1:L-1; ml_restrict!(M.work[l+1].r, M.work[l].r, M, l); end
    w = M.work[L]
    cforeach((z, r, D, m) -> launch!(ml_scale_at!, z, r, D, m, false), w.z, w.r, w.D, M.probs[L].mask)
    for l in L-1:-1:1
        w = M.work[l]
        ml_prolong!(w.z, M.work[l+1].z, M, l)
        cforeach((z, r, D, m) -> launch!(ml_scale_at!, z, r, D, m, true), w.z, w.r, w.D, M.probs[l].mask)
    end
    return M.work[1].z
end
function ml_sweep!(M, l)
    w = M.work[l]; ω = eltype(first(w.z))(w.ω[])
    ml_apply_A!(w.t, w.z, M, l)
    cforeach((z, r, t, D, m) -> launch!(ml_sweep_at!, z, r, t, D, m, ω), w.z, w.r, w.t, w.D, M.probs[l].mask)
end
function ml_vcycle!(M, l)
    w = M.work[l]; mlzero!(w.z)
    if l == length(M.work)
        for _ in 1:M.νc; ml_sweep!(M, l); end
        return w.z
    end
    for _ in 1:M.ν; ml_sweep!(M, l); end
    ml_apply_A!(w.t, w.z, M, l)
    cforeach((t, r, m) -> launch!(ml_sub_at!, t, r, m), w.t, w.r, M.probs[l].mask)        # residual of the level
    ml_restrict!(M.work[l+1].r, w.t, M, l)
    ml_vcycle!(M, l + 1)
    ml_prolong!(w.t, M.work[l+1].z, M, l)
    cforeach((z, t, m) -> launch!(ml_axpy_at!, z, t, m), w.z, w.t, M.probs[l].mask)        # coarse correction
    for _ in 1:M.ν; ml_sweep!(M, l); end
    return w.z
end

"""
    z = multilevel_apply!(z, M::MultilevelPreconditioner, r)

`z = M r` (fields with the structure of the unknowns, fixed entries 0). Does not allocate on the CPU.
"""
function multilevel_apply!(z, M::MultilevelPreconditioner, r)
    cforeach((a, b, m) -> launch!(ml_copy_at!, a, b, m), M.work[1].r, comps(r), M.probs[1].mask)
    M.kind === :bpx ? ml_bpx!(M) : ml_vcycle!(M, 1)
    mlcopy!(comps(z), M.work[1].z)
    return z
end

"""
    dr_update!(u, ∂u∂τ, R, M::MultilevelPreconditioner, p::DRParams; mask=nothing)

The DR update with a multilevel preconditioner: `∂u∂τ = β ∂u∂τ - s M R`, `u += α ∂u∂τ` (fixed entries unchanged).
"""
function dr_update!(u, ∂u∂τ, R, M::MultilevelPreconditioner, p::DRParams; mask=nothing)
    us, ds = comps(u), comps(∂u∂τ)
    z = M.kind === :bpx ? (multilevel_apply!(M.work[1].t, M, R); M.work[1].t) :
                          (multilevel_apply!(M.lv[6], M, R); M.lv[6])                   # (the V-cycle uses work[1].t)
    cforeach((uc, dc, zc, mc) -> dr_update_ml_field!(uc, dc, zc, mc, p.α, p.β, p.s), us, ds, z, masks(mask, us))
    return nothing
end
function dr_update_ml_field!(u, d, z, m, α, β, s)
    T = eltype(d)
    launch!(dr_update_ml_at!, d, u, z, m, T(α), T(β), T(s))
    return nothing
end
"One entry of the multilevel DR update: d = β d - s z, u += α d (d = 0 and u unchanged on fixed entries)."
@inline function dr_update_ml_at!(I, d, u, z, m, α, β, s)
    @inbounds if isunknown(m, I)
        v = β * d[I] - s * z[I]
        d[I] = v
        u[I] += α * v
    else
        d[I] = zero(eltype(d))
    end
    return nothing
end
const ML_ARDR_ONLY = "λ-based damping needs λmin in the M⁻¹ norm, not available for a multilevel preconditioner: use AR-DR (ardr = true)"
λmin_rayleigh(R, R0, ∂u∂τ, M::MultilevelPreconditioner, α; mask=nothing) = throw(ArgumentError(ML_ARDR_ONLY))
"""
    update_dr_parameters!(p::DRParams, R, R0, ∂u∂τ, M::MultilevelPreconditioner, iter; mask=nothing)

AR-DR coefficients with a multilevel preconditioner (`p.ardr` must be true: λ-based damping is refused at once).
"""
function update_dr_parameters!(p::DRParams, R, R0, ∂u∂τ, M::MultilevelPreconditioner, iter::Integer; mask=nothing)
    p.ardr || throw(ArgumentError(ML_ARDR_ONLY))
    return invoke(update_dr_parameters!, Tuple{DRParams, Any, Any, Any, Any, Integer}, p, R, R0, ∂u∂τ, M, iter; mask)
end

"""
    l = λmax_multilevel!(M::MultilevelPreconditioner; k=M's k, bound=:safe, seed=1)

Largest eigenvalue of `M A` (A: the operator of level 1) by `k` Lanczos steps in the A-inner product, in which `M A` is
self-adjoint: one application of A and one of M per step, no M⁻¹. Returns `(; λmax, θ, nsteps)`: `θ` the Ritz value,
`λmax = θ` (`bound = :ritz`) or `θ + β_k` (`:safe`, an upper estimate for cold starts). Does not allocate on the CPU.
"""
function λmax_multilevel!(M::MultilevelPreconditioner; k::Integer=M.lz.k, bound::Symbol=:safe, seed::Integer=1)
    bound in (:ritz, :safe) || throw(ArgumentError("bound: :ritz or :safe"))
    v, vp, Av, Avp, w, Aw = M.lv; α, β = M.lz.α, M.lz.β; ms = M.probs[1].mask
    k = min(k, length(α)); T = realtype(v)                            # device scalars in the eltype (Metal: no Float64)
    cforeach(v, ms, ntuple(identity, Val(length(v)))) do vc, mc, c
        launch!(random_at!, vc, mc, UInt64(seed) * 0x2545f4914f6cdd1d + UInt64(c))
    end
    ml_apply_A!(Av, v, M, 1)
    nv = T(sqrt(fdot(v, Av)))
    cforeach((vc, ac) -> (vc ./= nv; ac ./= nv; nothing), v, Av)
    mlzero!(vp); mlzero!(Avp); βp = 0.0; nm = 0
    for j in 1:k
        multilevel_apply!(w, M, Av)                                    # w = M A v
        ml_apply_A!(Aw, w, M, 1)
        a = fdot(w, Av)
        let a = T(a), βp = T(βp)
            cforeach((wc, vc, pc) -> (wc .-= a .* vc .+ βp .* pc; nothing), w, v, vp)
            cforeach((wc, vc, pc) -> (wc .-= a .* vc .+ βp .* pc; nothing), Aw, Av, Avp)
        end
        b2 = fdot(w, Aw)
        # (w, Aw) ≤ 0 is impossible for SPD M A: the recurrences have lost A-orthogonality (Float32, M A ≈ I after a few
        # steps) and this step is polluted; discard it
        b2 <= 0 && j > 1 && break
        b = sqrt(max(b2, zero(b2)))
        α[j] = a; β[j] = b; nm = j
        (b <= 10eps(realtype(v)) * abs(a) || j == k) && break
        let b = T(b)
            cforeach((pc, vc, wc) -> (pc .= vc; vc .= wc ./ b; nothing), vp, v, w)
            cforeach((pc, vc, wc) -> (pc .= vc; vc .= wc ./ b; nothing), Avp, Av, Aw)
        end
        βp = b
    end
    θ = tri_eigval(α, β, nm, nm)
    return (; λmax=bound === :ritz ? θ : θ + abs(β[nm]), θ, nsteps=nm)
end
