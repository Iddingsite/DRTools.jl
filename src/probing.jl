# Colour probing of the Jacobian of the residual: diagonal, absolute row sums, Gershgorin bound.

colour_period(p::Integer, sz::Tuple) = map(s -> min(Int(p), s), sz)
function colour_period(p::Tuple, sz::Tuple)
    length(p) == length(sz) || throw(ArgumentError("period: $(length(p)) entries for $(length(sz)) dimensions"))
    return map((pd, s) -> min(Int(pd), s), p, sz)
end

"""
    ws = ProbeWorkspace(R, x; rowsums=true)

Work arrays of [`probe!`](@ref), [`diagonal_preconditioner!`](@ref) and [`λmax_gershgorin!`](@ref) for fields with
the structure, sizes, element type and backend of `R` and `x`: allocated once, reused by every call. `rowsums=false`
leaves out the row-sum array (enough for `diagonal_preconditioner!`). Fields: `D` (diagonal), `P` (preconditioner),
`G` (row sums or `nothing`), and the work arrays `x0`, `xb`, `R0`.
"""
struct ProbeWorkspace{X<:Tuple,Y<:Tuple,G}
    x0::X
    xb::X
    D::X
    P::X
    R0::Y
    G::G
end
function ProbeWorkspace(R, x; rowsums=true)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    return ProbeWorkspace(fsimilar(xs), fsimilar(xs), fsimilar(xs), fsimilar(xs), fsimilar(Rs),
                          rowsums ? fsimilar(Rs) : nothing)
end

# Row sums: G += |R - R0|/h on every component (nothing to do without the row-sum array)
accumulate_rowsums!(::Nothing, Rs, R0, ms, ih) = nothing
accumulate_rowsums!(G::Tuple, Rs, R0, ms, ih) =
    tforeach((Gd, Rd, R0d, md) -> launch!(rowsum_at!, Gd, Rd, R0d, md, ih), G, Rs, R0, ms)

"Perturb each colour of each component in turn (x = xb outside the colour), evaluate, take the diagonal (and G)."
function probe_colours!(G, ws::ProbeWorkspace, residual!::F, R, x, args::Tuple, period, th, ih, ms) where {F}
    Rs, xs = comps(R), comps(x)
    tforeach(xs, ws.xb, ws.D, Rs, ws.R0, ms) do xc, xbc, Dc, Rc, R0c, mc
        p = colour_period(period, size(xc))
        for col in CartesianIndices(p)
            c = Tuple(col)
            xv, xbv, mv = colour_view(xc, c, p), colour_view(xbc, c, p), colour_view(mc, c, p)
            launch!(perturb_at!, xv, xbv, mv, th)                  # x = xb + h e_c (x = xb elsewhere)
            residual!(R, x, args...)
            launch!(diagonal_at!, colour_view(Dc, c, p), colour_view(Rc, c, p), colour_view(R0c, c, p), mv, ih)
            accumulate_rowsums!(G, Rs, ws.R0, ms, ih)
            launch!(restore_at!, xv, xbv)                          # x = xb again
        end
    end
    return nothing
end

# The entries of colour c (period p) of an array: a strided view along its own axes (any first index, e.g.
# OffsetArrays); `nothing` (no mask) stays `nothing`.
colour_view(A, c, p) = view(A, map((ax, cd, pd) -> (first(ax) + cd - 1):pd:last(ax), axes(A), c, p)...)
colour_view(::Nothing, c, p) = nothing

"""
The probing loop, in place: ws.D (and ws.G if `rowsums` and present) from `Σ_c prod(period_c)` residual evaluations,
plus two. Each colour touches only its own entries (strided views) for the perturbation and the diagonal. `x` is
restored and `R` holds `R(x)` on return. Returns the sign of the diagonal and the number of evaluations.
"""
function probe_fields!(ws::ProbeWorkspace, residual!::F, R, x, args::Tuple; mask, period, h, base,
                       rowsums::Bool=true) where {F}
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(ws.x0, xs, "x"); check_workspace(ws.R0, Rs, "R")
    ms = masks(mask, xs)
    T  = realtype(xs)
    th = T(h); ih = one(T) / th
    fcopy!(ws.x0, xs)                                          # state to restore
    if base === :zero
        fzero!(ws.xb)
    elseif base === :current
        fcopy!(ws.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    fzero!(ws.D)
    rowsums && ws.G !== nothing && fzero!(ws.G)
    fcopy!(xs, ws.xb)
    residual!(restructure(R, ws.R0), x, args...)               # R0 = R(xb)
    if rowsums                                                 # G concrete in each branch (function barrier)
        probe_colours!(ws.G, ws, residual!, R, x, args, period, th, ih, ms)
    else
        probe_colours!(nothing, ws, residual!, R, x, args, period, th, ih, ms)
    end
    synchronize(xs)
    fcopy!(xs, ws.x0)
    residual!(R, x, args...)                                   # restore R(x)
    nres = 2 + sum(map(xc -> prod(colour_period(period, size(xc))), xs))
    return diagonal_sign(ws.D), nres
end

"""
Sign of the probed diagonal: +1 (R = A x - b, A positive) or -1 (R = b - A x). A diagonal with both signs is an
error (entries below 1000 eps of the largest are round-off and ignored).
"""
function diagonal_sign(D::Tuple)
    dmax, dmin = fmax(identity, D), -fmax(-, D)
    tol = 1000 * eps(realtype(D)) * max(dmax, -dmin)
    dmax > tol && dmin < -tol && throw(ArgumentError(
        "probing: the diagonal changes sign (min $dmin, max $dmax): no diagonal preconditioner"))
    dmax == 0 && dmin == 0 && throw(ArgumentError("probing: zero diagonal"))
    return dmin < 0 ? -1 : 1
end

const PROBE_KEYWORDS = """
- `mask`: `nothing` (every entry is an unknown) or the structure of `x`, nonzero = unknown. Fixed entries are never
  perturbed and their rows are skipped.
- `period`: colouring period, an integer or one per dimension.
- `h`: perturbation size, `A e = (R(x₀ + h e) - R(x₀)) / h`.
- `base = :current`: linearisation at the current `x` (Jacobian at `x` for a nonlinear residual if `h` is small);
  `:zero`: around `x = 0` (affine residual: no cancellation with a large `x`, e.g. in Float32).
"""

"""
    pr = probe!(ws, residual!, R, x, args...; mask=nothing, period=3, h=1, base=:current)
    pr = probe(residual!, R, x, args...; kw...)

Diagonal `D` and absolute row sums `G` (`G_i = Σ_j |A_ij|`) of the Jacobian `A = ∂R/∂x` of the residual
`residual!(R, x, args...)`, matrix-free, by colour probing: the unknowns of a colour (every `period`-th entry in each
direction, one component of `x` at a time) are perturbed together. Exact for an affine residual if no row couples
two unknowns of the same colour, i.e. if in every direction the stencil of each row spans fewer than `period` entries
of each component (`period ≥ 2w + 1`, w the half-width). Cost: `Σ_c prod(min.(period, size(x_c)))` residual
evaluations, plus two.

$PROBE_KEYWORDS
`probe!` works in the [`ProbeWorkspace`](@ref) `ws` (with row sums) and does not allocate on the CPU; `probe`
allocates a workspace. `x` is restored on return and `R` holds `R(x)`.

Returns `(; D, G, s, nres)`: `D`, `G` with the structure of `x` (arrays of `ws`), `s = ±1` the sign of the diagonal
(`-1`: `R = b - A x`, a negative operator), `nres` the number of residual evaluations.
"""
function probe!(ws::ProbeWorkspace, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, period=3, h=1, base=:current) where {F,N}
    ws.G === nothing && throw(ArgumentError("probe!: the workspace has no row sums (ProbeWorkspace(R, x; rowsums=true))"))
    s, nres = probe_fields!(ws, residual!, R, x, args; mask, period, h, base)
    return (; D=restructure(x, ws.D), G=restructure(x, ws.G), s, nres)
end
"""
    probe(residual!, R, x, args...; mask=nothing, period=3, h=1, base=:current)

[`probe!`](@ref) in a new [`ProbeWorkspace`](@ref) (allocates it).
"""
probe(residual!::F, R, x, args::Vararg{Any,N}; kw...) where {F,N} = probe!(ProbeWorkspace(R, x), residual!, R, x, args...; kw...)

"""
    pc = diagonal_preconditioner!(ws, residual!, R, x, args...; mask=nothing, period=3, h=1, base=:current)
    pc = diagonal_preconditioner(residual!, R, x, args...; kw...)

Diagonal (Jacobi) preconditioner of a DR scheme, `P = |diag(A)|`, `A = ∂R/∂x` the Jacobian of
`residual!(R, x, args...)`, by colour probing. The diagonal alone needs a coarser colouring than the row sums: no
unknown of the same colour (and component) may lie in the stencil of a row, i.e. `period ≥ w + 1` (w: the half-width
of the stencil of a component on itself). The default 3 covers w ≤ 2; `period = 2` suffices for compact stencils
(w = 1: 3-point, 5/7-point Laplacians, staggered FD Stokes, Q1 elements). A too small period gives a wrong diagonal
without warning. Cost: `Σ_c prod(min.(period, size(x_c)))` residual evaluations, plus two.

$PROBE_KEYWORDS
`diagonal_preconditioner!` works in the [`ProbeWorkspace`](@ref) `ws` (row sums not needed) and does not allocate on
the CPU; `diagonal_preconditioner` allocates a workspace.

Returns `(; P, D, s, nres)`: `P = s D > 0` on the unknowns and `1` on the fixed entries (so that `R ./ P` is safe),
`D` the signed diagonal (0 on fixed entries; what [`λmax_lanczos`](@ref) takes), `s = ±1` the sign of `D`, `nres` the
number of residual evaluations. `P`, `D` are arrays of `ws`, with the structure of `x`, on its backend and in its
precision.
"""
function diagonal_preconditioner!(ws::ProbeWorkspace, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, period=3, h=1,
                                  base=:current) where {F,N}
    s, nres = probe_fields!(ws, residual!, R, x, args; mask, period, h, base, rowsums=false)
    tforeach(ws.P, ws.D) do Pc, Dc
        o = one(eltype(Pc))
        Pc .= ifelse.(iszero.(Dc), o, s .* Dc)
    end
    return (; P=restructure(x, ws.P), D=restructure(x, ws.D), s, nres)
end
"""
    diagonal_preconditioner(residual!, R, x, args...; mask=nothing, period=3, h=1, base=:current)

[`diagonal_preconditioner!`](@ref) in a new [`ProbeWorkspace`](@ref) without row sums (allocates it).
"""
diagonal_preconditioner(residual!::F, R, x, args::Vararg{Any,N}; kw...) where {F,N} =
    diagonal_preconditioner!(ProbeWorkspace(R, x; rowsums=false), residual!, R, x, args...; kw...)

"""
    g = λmax_gershgorin!(ws, residual!, R, x, args...; preconditioned=true, mask=nothing, period=3, h=1, base=:current)
    g = λmax_gershgorin(residual!, R, x, args...; kw...)

Gershgorin bound of the largest eigenvalue of `D⁻¹A` (Jacobi-preconditioned operator, `preconditioned=true`) or of
`A`, `A = ∂R/∂x` the Jacobian of `residual!(R, x, args...)`, from [`probe!`](@ref) (same keywords and cost):
`λmax ≤ max_i Σ_j |A_ij| / |A_ii|` (resp. `max_i Σ_j |A_ij|`). The sign convention of the residual does not matter.
An upper bound, also for non-symmetric operators, if `period ≥ 2w + 1`; sharp for diagonally dominant stencils with
zero row sums (Laplacians), loose for strongly coupled systems (Stokes with a penalty term, elasticity).

Returns `(; λmax, D, G, s, nres)` (see [`probe!`](@ref)); `D` can be passed to [`λmax_lanczos`](@ref).
"""
function λmax_gershgorin!(ws::ProbeWorkspace, residual!::F, R, x, args::Vararg{Any,N}; preconditioned=true, kw...) where {F,N}
    pr = probe!(ws, residual!, R, x, args...; kw...)
    λ  = preconditioned ? maximum(map(_maxratio, ws.G, ws.D)) : fmax(identity, ws.G)
    return (; λmax=λ, pr...)
end
"""
    λmax_gershgorin(residual!, R, x, args...; preconditioned=true, mask=nothing, period=3, h=1, base=:current)

[`λmax_gershgorin!`](@ref) in a new [`ProbeWorkspace`](@ref) (allocates it).
"""
λmax_gershgorin(residual!::F, R, x, args::Vararg{Any,N}; kw...) where {F,N} =
    λmax_gershgorin!(ProbeWorkspace(R, x), residual!, R, x, args...; kw...)
