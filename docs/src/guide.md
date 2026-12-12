# User guide

## The residual

Every function takes a residual function and its arguments:

```julia
residual!(R, x, args...)      # writes R(x) in place; returns nothing
```

- `R(x) = A x - b` or `R(x) = b - A x`: the sign is detected (`s = ±1` in the results). The tools work with the
  Jacobian `A = ∂R/∂x`. For an affine residual, this is the matrix of the linear system. For a nonlinear residual it
  is the Jacobian at the current `x`. With frozen coefficients, as in a Picard iteration, it is the Picard operator.
- `x` and `R` are arrays or tuples of arrays with **the same structure and sizes**. Row `I` of component `c` of `R`
  is the equation of unknown `I` of component `c` of `x`. Components may have different sizes, as on staggered grids:
  `x = (Vx, Vy, Vz)`.
- `args...` are passed unchanged to every residual evaluation. They hold coefficients, work arrays, grid spacings, and
  so on.
- `x` is perturbed in place during the estimation and restored on return. `R` then holds `R(x)`.

### Ghost cells and padded arrays

If the residual works on padded arrays, for example `u` with ghost nodes for the boundary conditions, pass a view
of the unknowns as `x` and read the parent array inside the residual:

```julia
function residual!(R, x, k, Δx)
    u = parent(x)                        # x = view(u, 2:ncx+1)
    u[1], u[end] = -u[2], -u[end-1]      # boundary conditions through the ghosts
    @views R .= .-(k[2:end] .* (u[3:end] .- u[2:end-1]) .- k[1:end-1] .* (u[2:end-1] .- u[1:end-2])) ./ Δx^2
end
x = view(u, 2:ncx+1)
```

This works for several fields, `x = (view(Vx, 2:nx, 2:ny+1), view(Vy, 2:nx+1, 2:ny))`, and on GPUs.

### Masks

Entries of `x` that are not unknowns, such as Dirichlet nodes stored in the arrays, are excluded with `mask`. It has
the structure of `x`, with nonzero entries for unknowns and zero entries for fixed ones. Fixed entries are never
perturbed, and their rows are ignored. The preconditioner is set to 1 there, so `R ./ P` is safe.

## Colouring period

Probing perturbs many unknowns at once. All unknowns of one colour (every `period`-th entry in each direction) are
perturbed together, one component of `x` at a time. One residual evaluation then gives one column of `A` for each
unknown of the colour. The result is exact if no row couples two unknowns of the same colour. Let `w` be the
half-width of the stencil, i.e. the largest index distance between an unknown and the unknowns in its row, for the
same component:

| Quantity | Condition | Evaluations (d dimensions, nf fields) |
|---|---|---|
| diagonal (`diagonal_preconditioner`) | `period ≥ w + 1` | `nf · period^d + 2` |
| row sums (`probe`, `λmax_gershgorin`) | `period ≥ 2w + 1` | `nf · period^d + 2` |

The default `period = 3` is exact for the diagonal when `w ≤ 2` and for the row sums when `w = 1`. `period` may also
be given per direction, for example `period = (3, 5)`. Typical values:

| Discretisation | w | diagonal | row sums |
|---|---|---|---|
| 3-point, 5-point, 7-point Laplacian; Q1 elements | 1 | 2 | 3 |
| staggered FD Stokes (velocity block, with the penalty term) | 1 | 2 | 3 |
| Q2 elements, collocated SBP-SAT Stokes | 2 | 3 | 5 |

!!! warning "A too small period is not detected"
    A too small period **lumps** neighbours of the same colour into the result. The probed "diagonal" then contains
    off-diagonal entries. The probed row sums `|A_ij + A_ik|` can only be smaller than `|A_ij| + |A_ik|`, so the
    Gershgorin value may fall **below** λmax. For a patch of Q1 elements with period 1, it gives 1.0 against an
    exact λmax of 2.37, which would make DR unstable. The only built-in check is on the sign: a diagonal with both
    signs raises an error. If in doubt, increase the period, or compare two periods once.

## Backends and precision

There is no global setting. The backend comes from the arrays (`KernelAbstractions.get_backend(x)`) and the
precision from their element type (`eltype(x)`). Scalars passed to the kernels are converted to that type, and no
kernel uses Float64 internally, so Float32 works on Metal. Results come back on the backend and in the precision of
`x`. The host only computes reductions and the small tridiagonal eigenproblem of Lanczos, in Float64.

In Float32, use `base = :zero` for affine residuals. The perturbations are then applied around `x = 0`:
`(R(h v) - R(0))/h` instead of `(R(x + h v) - R(x))/h`. This avoids cancellation when `x` is large. Keep the default
`base = :current` for Jacobians of nonlinear residuals, with a step `h` small relative to `x`.

## Allocation-free use

The functions without `!` allocate their work arrays on every call. The in-place forms work in a workspace that is
allocated once, for fields with the structure, sizes, element type and backend of `R` and `x`:

```julia
ws = ProbeWorkspace(R, x)            # diagonal, preconditioner, row sums (rowsums=false: preconditioner only)
lw = LanczosWorkspace(R, x; k=20)    # up to k Lanczos steps (stores the k Lanczos vectors)
pc = diagonal_preconditioner!(ws, residual!, R, x, args...; mask)
g  = λmax_gershgorin!(ws, residual!, R, x, args...; mask)
l  = λmax_lanczos!(lw, residual!, R, x, args...; mask, D=pc.D, k=20)
```

The results refer to the workspace arrays (`pc.P`, `pc.D`, `l.u`), which the next call on the same workspace
overwrites. Copy them if they must survive that call. The exception is `v0 = l.u`: a warm restart from the
workspace's own Ritz vector is safe.

On the CPU, the in-place functions allocate nothing once compiled, provided the residual itself does not allocate,
and their return types are inferred. This holds from Julia 1.11 on. Julia 1.10 (LTS) keeps a few small temporaries,
a few kB per call, which is negligible next to a solve. The test suite checks both for a single array and for a heterogeneous tuple of
fields with a mask, in Float64 and Float32. To keep it that way:

- the pointwise operations (colouring, extraction, masks) are plain loops on the CPU and one generic
  KernelAbstractions kernel on GPUs. A KernelAbstractions launch on the CPU spawns tasks and allocates;
- loops over the fields are `map`s over tuples, unrolled at compile time. Indexing a heterogeneous tuple with a
  runtime integer would be type-unstable;
- the extreme eigenpairs of the Lanczos tridiagonal matrix come from bisection and inverse iteration on preallocated
  host vectors, not from `eigen`.

On GPUs, the reductions (inner products, maxima) need a small device buffer. The host side of the kernel launches
allocates a little memory, as on any GPU backend.

## Using the estimates in a DR solver

```julia
ws = ProbeWorkspace(R, x; rowsums=false)
lw = LanczosWorkspace(R, x; k=20)
pc = diagonal_preconditioner!(ws, residual!, R, x, args...; mask)
l  = λmax_lanczos!(lw, residual!, R, x, args...; mask, D=pc.D, k=20)        # cold start: bound = :safe
Δτ = 2 / sqrt(l.λmax)
for iter in 1:itmax
    residual!(R, x, args...)
    @. ∂x∂τ = β * ∂x∂τ - R / (pc.s * pc.P)        # R = s(A x - b): -s R/P is the preconditioned descent direction
    @. x   += α * ∂x∂τ
    if iter % nout == 0                            # refresh λmax: warm restart from the last Ritz vector
        l  = λmax_lanczos!(lw, residual!, R, x, args...; mask, D=pc.D, k=5, v0=l.u, bound=:sharp)
        Δτ = 2 / sqrt(l.λmax)
    end
end
```

For residuals written as `R = b - A x` (`s = -1`), the update is the familiar `∂x∂τ = β ∂x∂τ + R/P`.

## Iteration parameters: λmin-based damping and AR-DR

[`DRParams`](@ref) holds the iteration parameters α, β of one block of unknowns and updates them during the
iterations, either from a Rayleigh-quotient estimate of λmin (damping `c = c_fact 2√λmin`) or by AR-DR, a momentum
ramp with adaptive restart that needs λmax only:

```julia
p  = DRParams(eltype(R); s=pc.s, c_fact=0.9, 𝐶=0.99, nout=100)   # ardr=true, nrestart=10: AR-DR
set_λmax!(p, l.λmax)                                             # Δτ, α, β; again after every new λmax
R0 = map(similar, R)                                             # snapshot of the residual (λmin only)
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(p, R, R0, ∂x∂τ, pc.P, iter; mask)    # after the residual, before the update
    dr_update!(x, ∂x∂τ, R, pc.P, p; mask)                       # ∂x∂τ = β ∂x∂τ - s R/P, x += α ∂x∂τ
end
```

- `update_dr_parameters!` must be called after the residual of iteration `iter` and before the update of `∂x∂τ`:
  the last increment is then `α ∂x∂τ`, and λmin needs no division by β (which vanishes at an AR-DR restart).
- The residual is copied into `R0` only at the iteration before each λmin estimate, i.e. once every `nout`
  iterations. Call [`invalidate!`](@ref) after anything other than the update of `x` that changes the residual
  between two iterations (an outer Powell-Hestenes pressure update, a new preconditioner, ...): the next estimate
  then waits for a fresh residual difference. [`set_λmax!`](@ref) invalidates too.
- One `DRParams` per block of unknowns (e.g. velocity and fluid pressure), each with its own λmax and λmin.
- `dr_update!` is optional: the update is usually fused into the solver's own kernels, with `p.α`, `p.β`.
- `T` (here `eltype(R)`) is the precision of the parameters: `Float32` on devices without Float64.

The cost is two reductions every `nout` iterations for λmin, one every `nrestart` iterations for AR-DR. On the CPU
nothing allocates; on GPUs, the reductions need a small device buffer, as for the estimators.

### Outer loops (Powell-Hestenes, nonlinear problems)

When an outer iteration changes the residual between two DR iterations, a residual difference across it no longer
measures `A Δu`. Call [`invalidate!`](@ref) after the outer update; the λmin estimate then waits for the next
snapshot. A Powell-Hestenes (augmented Lagrangian) Stokes solver:

```julia
p = DRParams(; s=pc.s, nout=20); set_λmax!(p, l.λmax)
iter = 0
for itPH in 1:itPH_max
    for _ in 1:itmax                                    # inexact velocity solve
        iter += 1
        residual!(R, V, args...)                        # momentum, with the penalty term -∇(γ Rp)
        update_dr_parameters!(p, R, R0, ∂V∂τ, pc.P, iter)
        dr_update!(V, ∂V∂τ, R, pc.P, p)
        mod(iter, p.nout) == 0 && converged(R) && break
    end
    Pt .+= γ .* Rp                                      # pressure update
    invalidate!(p)                                      # the residual changed with Pt
end
```

For a nonlinear residual, re-estimate the preconditioner and λmax every few `nout` iterations (warm-restarted
Lanczos) and pass λmax to [`set_λmax!`](@ref), which also invalidates the snapshot. Several blocks of unknowns
(e.g. velocity and fluid pressure) take one `DRParams` each.

### λ-based damping or AR-DR?

- λ-based damping is the scheme of the GMD article. With `c_fact ≈ 0.5–1` and `nout = 10–100` it converges in
  `O(n)` iterations on linear problems. The Rayleigh quotient follows the slowest mode once the high-frequency
  content is damped; with very short solves (a few hundred iterations), it can over-estimate λmin and over-damp.
- AR-DR needs no λmin. It is the more robust choice when λmin is poorly estimated (strongly nonlinear problems,
  short inexact solves inside an outer loop). Test the restart often: `nrestart = 1–10`. Rare tests
  (`nrestart ≳ 20`) let the momentum run against the residual and can stall or diverge.
