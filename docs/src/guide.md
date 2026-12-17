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
perturbed, and their rows are ignored. The Jacobi preconditioner `pc.P` is set to 1 there, so `R ./ pc.P` is safe.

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

- the pointwise operations (colouring, extraction, masks, DR updates, multilevel transfers and smoothing, star-patch
  solves) are loops on the CPU and one generic KernelAbstractions kernel on GPUs. With several Julia threads (`julia -t 8`), the CPU loops
  over arrays of at least 16 384 entries are split across the threads along the last dimension; such a threaded
  launch allocates its tasks (about 1.6 kB), smaller arrays run serially and allocate nothing. `cpu_threads!(false)`
  makes every CPU loop serial (when the caller already uses the cores: MPI ranks, a threaded loop over subdomains);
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
    @. ∂x∂τ = β * ∂x∂τ - R / (pc.s * pc.P)        # R = s(A x - b): -s R ./ pc.P is the preconditioned descent direction
    @. x   += α * ∂x∂τ
    if iter % nout == 0                            # refresh λmax: warm restart from the last Ritz vector
        l  = λmax_lanczos!(lw, residual!, R, x, args...; mask, D=pc.D, k=5, v0=l.u, bound=:sharp)
        Δτ = 2 / sqrt(l.λmax)
    end
end
```

For residuals written as `R = b - A x` (`s = -1`), the update is the familiar `∂x∂τ = β ∂x∂τ + R ./ pc.P`.

## Iteration parameters: λmin-based damping and AR-DR

[`DRParams`](@ref) holds the iteration parameters α, β of one block of unknowns and updates them during the
iterations, either from a Rayleigh-quotient estimate of λmin (damping `c = c_fact 2√λmin`) or by AR-DR, a momentum
ramp with adaptive restart that needs λmax only:

```julia
p  = DRParams(eltype(R); s=pc.s, c_fact=0.9, 𝐶=0.99, nout=100)   # ardr=true, nrestart=10: AR-DR
set_λmax!(p, l.λmax)                                             # Δτ, α, β; again after every new λmax
R0 = zeros_like(R)                                               # snapshot of the residual (λmin only)
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(p, R, R0, ∂x∂τ, pc.P, iter; mask)    # after the residual, before the update
    dr_update!(x, ∂x∂τ, R, pc.P, p; mask)                       # ∂x∂τ = β ∂x∂τ - s R ./ pc.P, x += α ∂x∂τ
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

### Powell-Hestenes: inexact inner solves and the penalty parameter

Two choices decide the cost of a PH solver: how far each inner DR solve is converged, and the penalty `γ`.

**Inner solves.** [`PHControl`](@ref) holds the stopping rule. With `mode = :balanced`, an inner solve stops once
`‖R‖ ≤ σ ‖J‖`, where `J` is the jump of the residual at the next pressure update (for the momentum,
`J = ∇(γ Rp)`): converging further is wasted, since the update moves the residual by `‖J‖` anyway. Once the pressure
error is below the tolerance, it falls back to `mode = :fixed`, a relative drop `err_dr ≤ rel_drop · err_glob`.

```julia
ph = PHControl(; mode=:balanced, σ=0.3)
for itPH in 1:itPH_max
    ph_begin!(ph, err_glob, err_p, ϵ)
    while !ph.converged && err_glob > ϵ
        # DR iteration, then every nout iterations:
        ph_check!(ph, err_dr, norm(R), norm_of_gradient(γ .* Rp))
    end
    Pt .+= γ .* Rp; invalidate!(p)
end
```

Several blocks whose residuals jump at the update (e.g. velocity and fluid pressure in a two-phase solver) pass
tuples: `ph_check!(ph, err_dr, (‖R_V‖, ‖R_Pf‖), (‖J_V‖, ‖J_Pf‖))`.

**Penalty.** [`ph_penalty`](@ref) sets `γ = min(γ_phy, f max(η, ηref))` from the viscosity field:

```julia
γ = ph_penalty(ηc)                  # incompressible
γ = ph_penalty(ηc; γ_phy=K .* Δt)   # compressible: capped at the physical penalty
```

A pressure mode controlled by the viscosity `η` is reduced by about `1/(1 + γ/η)` per PH iteration, so `γ = f η`
reduces every mode at the same rate. A scalar `γ` from statistics of `η` (mean, harmonic or geometric) is too strong
in weak regions and too weak in strong ones. Its best factor also changes by orders of magnitude from one problem to
the next. Two corrections make the local rule robust:

- **Floor `ηref`, default `median(η)`.** The pressure of a weak inclusion is set by the matrix around it, not by
  the inclusion's own viscosity. Without the floor, these modes converge very slowly.
- **Cap `γ_phy`.** In a compressible problem, `γ = γ_phy` solves the compressible part of the pressure exactly in
  one update, and larger values are unstable. This replaces the usual harmonic mean of `γ_phy` and a numerical
  penalty, which forces `γ` below both.

`f` is not critical: `f ≈ 2.5–6` was close to optimal on every problem tested, from incompressible Stokes with
contrasts of 10⁶ to visco-elasto-plastic and two-phase flow.

### Nonlinear coefficients: relaxation

A strongly nonlinear coefficient recomputed from scratch at every DR iteration feeds its fast variations into the
iteration. [`Relaxation`](@ref) and [`relax!`](@ref) let it follow the solution more slowly:

```julia
rel = Relaxation(; mode=:exponential, θ=0.5)   # or mode=:linear; 0 < θ < 2
function residual!(R, u, k, kt, rel, args...)
    coefficient!(kt, u, args...)               # k(u)
    relax!(k, kt, rel)                         # k ← k (k(u)/k)^θ
    # ... residual with the coefficient k
end
```

- `:linear`: `k ← k + θ (k(u) - k)`.
- `:exponential`: `k ← k (k(u)/k)^θ`, which is linear in `log k`. It suits strictly positive coefficients that span
  orders of magnitude. Where either value is ≤ 0 it falls back to the linear rule, but it is not suited to
  quantities that switch on and off, such as a plastic multiplier.

When the coefficient is relaxed, refresh the diagonal preconditioner (a few residual evaluations by colour probing)
more often than λmax, e.g. every 20 iterations, so that it follows the relaxed coefficient. The probing residual
keeps the coefficient frozen.

Whether relaxation helps depends on the problem. On the nonlinear 1D Poisson problem of the Validation page,
`θ = 0.5` halves the iteration count. On a visco-elasto-plastic Stokes problem, relaxing the plastic multiplier or
the effective viscosity did not reduce it; there, a mild linear over-relaxation of the plastic multiplier (θ ≈ 1.075)
was best.

### λ-based damping or AR-DR?

- λ-based damping is the scheme of the GMD article. With `c_fact ≈ 0.5–1` and `nout = 10–100` it converges in
  `O(n)` iterations on linear problems. The Rayleigh quotient follows the slowest mode once the high-frequency
  content is damped; with very short solves (a few hundred iterations), it can over-estimate λmin and over-damp.
- AR-DR needs no λmin. It is the more robust choice when λmin is poorly estimated (strongly nonlinear problems,
  short inexact solves inside an outer loop). Test the restart often: `nrestart = 1–10`. Rare tests
  (`nrestart ≳ 20`) let the momentum run against the residual and can stall or diverge.

## FSAI preconditioner

[`fsai_preconditioner!`](@ref) builds `M = GᵀG ≈ A⁻¹`, with `G` lower triangular on the same-field pattern of each
unknown: itself and its lower neighbour in each direction (W; W, S; W, S, B in 1D, 2D, 3D). The coefficients have a
closed form from the diagonal and these couplings, which one colour probing gives (the cost of
[`diagonal_preconditioner!`](@ref) with `period = 3`). Applying `M` takes two stencil kernels per field, matrix-free,
on any backend. It replaces the Jacobi preconditioner `pc.P` in the DR loop:

```julia
M  = FSAIPreconditioner(R, x)                              # once
f  = fsai_preconditioner!(M, residual!, R, x, args...; mask)
lw = LanczosWorkspace(R, x; k=20)
dr = DRParams(; s=f.s, nout=100)                           # or ardr = true
set_λmax!(dr, λmax_lanczos!(lw, residual!, R, x, args...; mask, M, k=20).λmax)
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(dr, R, R0, ∂x∂τ, M, iter; mask)  # λmin from the Rayleigh quotient in the M⁻¹ norm, or AR-DR
    dr_update!(x, ∂x∂τ, R, M, dr; mask)                    # ∂x∂τ = β ∂x∂τ - s GᵀG R, x += α ∂x∂τ
end
```

- **Requirements.** A symmetric positive definite operator, and a stencil of half-width `w ≤ 1` of each field on
  itself for the default `period = 3` (wider stencils: `period ≥ 2w + 1`, at a higher probing cost). Couplings between
  fields (Vx–Vy) are not used. The closed form is the exact FSAI when no field couples to itself diagonally; `f.cdiag`
  reports the largest diagonal coupling relative to the diagonal (9-point stencils, curvilinear meshes). `M` stays
  symmetric positive definite either way. A non-positive pivot (operator not positive definite) is an `ArgumentError`.
- **Rebuilding.** Call `fsai_preconditioner!` again when the operator changes (nonlinear coefficients). The update
  stays in the unknowns, so the momentum `∂x∂τ` is continuous across rebuilds. The λmin estimate uses the transformed
  momentum `M.vt` (exact while `G` is unchanged, approximate for a while after a rebuild); zero it with
  [`reset_momentum!`](@ref) whenever `∂x∂τ` is zeroed.
- **Cost.** Two kernels per field and iteration (`G R`, then the fused update) instead of one broadcast; on memory-bound
  GPUs, 5–20 % more time per iteration than Jacobi in the tests below.
- **When it helps.** FSAI improves the low end of the spectrum: 30–50 % fewer iterations on variable-coefficient
  Poisson problems, incompressible Stokes with many inclusions, visco-elasto-plastic shear bands and a 3D SBP
  Stokes problem on a curvilinear mesh (see Validation). It helps little or hurts when the work is dominated by
  stiff, localised modes that Jacobi already damps fast: in Powell-Hestenes loops whose pressure corrections are
  jumps at a single inclusion or layer (compressible or two-phase inclusion problems), solved to tight tolerances,
  FSAI took up to twice as many iterations as Jacobi, although its spectrum was better. Compare both on the problem
  at hand.

## Multilevel preconditioners

Jacobi and FSAI act locally: the DR iterations still grow like the number of cells across the domain. A multilevel
preconditioner damps every band of the spectrum on the grid that resolves it, and makes the iteration count (nearly)
independent of the resolution. [`MultilevelPreconditioner`](@ref) builds one from **rediscretised** levels: the same
residual function on grids coarsened by 2, with coarsened coefficients that you provide (the package transfers residuals
and corrections, it does not coarsen grids or coefficients). Nothing is assembled or stored but the level fields, a probed diagonal per level and work arrays (≤ 1/3
of the fine fields in 2D, 1/7 in 3D).

```julia
levels = [(; R=Rℓ, x=xℓ, args=argsℓ) for ℓ in 1:L]        # level 1: a copy of the fine problem (own arrays)
M  = MultilevelPreconditioner(residual!, levels; layout=((:face, :cell), (:cell, :face)), kind=:bpx)
dr = DRParams(; ardr=true, s=M.s[])                      # AR-DR: λmax only
set_λmax!(dr, λmax_multilevel!(M).λmax)
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(dr, R, R0, ∂x∂τ, M, iter)
    dr_update!(x, ∂x∂τ, R, M, dr)                        # ∂x∂τ = β ∂x∂τ - s M R, x += α ∂x∂τ
end
```

- **`kind = :bpx`** (Bramble, Pasciak and Xu, 1990), additive: the residual is restricted down to every level, scaled
  by the level diagonals and prolonged back up, all levels summed. No coarse operator is applied during the solve: one
  application costs a few passes over the data (about 3 Jacobi iterations in the tests). **`kind = :vcycle`**: the
  multigrid V-cycle, with `ν` smoothing sweeps before and after the coarse correction on every level (the level
  operator applied through the residual), `νc` sweeps on the coarsest. Fewer DR iterations, each one dearer (about 9
  Jacobi iterations with `ν = 2` and Jacobi smoothing).
- **`smoother`**: `:jacobi` (default, damped Jacobi), `:star` (damped additive Schwarz on the [`StarPatches`](@ref) of
  each level), `:chebyshev` and `:chebyshev_star` (V-cycle only: one Chebyshev polynomial of degree `ν` in D⁻¹A or
  M⁻¹A on `[λmax / chebyshev_ratio, 1.05 λmax]`, `chebyshev_ratio = 10` by default, in place of `ν` sweeps). With BPX,
  `:star` scales each level by M⁻¹ instead of D⁻¹. `star_center` chooses the patches of the star smoothers (default:
  `:vertex` in 2D, `:edge` in 3D; `:vertex` in 3D gives the 12×12 vertex stars). See *Large grad-div terms* below.
- **`layout`**, per field and direction: `:face` (interior faces, boundary faces fixed), `:cell` (cell centres, mirror
  ghosts: free slip, Neumann), `:cell_dirichlet` (cell centres, ghost = -value), `:node` (nodes including the
  boundaries, fixed ones masked), `:cell_constant` (cell centres, piecewise constant: each fine cell takes its
  parent's value). Transfers: linear interpolation per direction (constant for `:cell_constant`); restriction =
  transpose / 2ᴺ. Each
  coarser level must have the coarsened sizes (2m - 1 → m - 1 faces, 2m → m cells, 2m - 1 → m nodes).
- **Coefficients.** The operator of each level is `A e = s (R(e) - R(0))`: pressures, boundary values and sources of
  the level problems do not matter, only the coefficients. After a change of the coefficients (nonlinear problems),
  update them on all levels and call [`multilevel_preconditioner!`](@ref).
- **AR-DR only**: λ-based damping would need λmin in the M⁻¹ norm, which neither preconditioner provides.
- **Limits.** Rediscretisation with geometric transfers does not follow sharp coefficient jumps: with high viscosity
  contrasts the constant grows (it stays nearly independent of the resolution in the tests). With a large
  Powell-Hestenes penalty relative to the viscosity and the default Jacobi smoothing, it grows like √(γ/η): use the
  flux-preserving transfer with star smoothing (below). On coarse levels too small for the coefficient structure
  (thin layers, shear bands), the V-cycle can lose its advantage.

### Large grad-div terms: flux-preserving transfer and star smoothing

A grad-div term `γ ∇(∇·v)` (Powell-Hestenes or penalty term, bulk viscosity) with `γ ≫ η` makes the divergence-free
velocity fields near-null modes. Multigrid stays robust in `γ/η` only with **both** (Schöberl, 1999; Arnold et al.,
2000):

1. a smoother whose local blocks contain the local divergence-free fields: the star patches (`smoother = :star` or
   `:chebyshev_star`), not Jacobi;
2. a prolongation that keeps divergence-free coarse fields divergence-free: the flux-preserving (lowest-order
   Raviart–Thomas) transfer, linear along each velocity's normal and constant across it.

```julia
flux = ((:face, :cell_constant), (:cell_constant, :face))                       # 2D: (Vx, Vy)
# 3D: ((:face, :cell_constant, :cell_constant), (:cell_constant, :face, :cell_constant), (:cell_constant, :cell_constant, :face))
M = MultilevelPreconditioner(residual!, levels; layout=flux, kind=:vcycle, smoother=:chebyshev_star)
```

Either alone is not enough: with the linear transfer the star smoother still degrades (2D Stokes, 64², γ/η̄ = 10⁶:
21 780 DR iterations), and with Jacobi smoothing the flux transfer does too (13 720); together they need 130. DR
iterations, 2D penalised Stokes with an inclusion, rediscretised levels to 8², AR-DR to 10⁻⁸:

| γ/η̄ | single-level star | V-cycle, flux + star | V-cycle, flux + Chebyshev–star | BPX, flux + star |
|---|---|---|---|---|
| 1 | 820 – 2 520 | 130 – 440 | 110 – 210 | 770 – 910 |
| 10⁶ | 2 220 – 15 720 | 130 – 360 | 70 – 220 | 310 – 790 |

(ranges over a strong and a weak inclusion, 64² and 128²; see Validation). The iteration count no longer depends on γ,
so a large γ is cheap: fewer Powell-Hestenes passes for the same inner cost, up to the precision limit (γ/η ≲ 10⁵–10⁶
in Float32). Chebyshev–star needs up to 2.3 times fewer iterations than star sweeps for the same work per cycle;
Chebyshev with Jacobi is not robust. At γ ≈ η the linear transfer is slightly better (it interpolates smooth fields
to second order). The same holds in 3D with the edge stars (32³: 110–300 DR iterations, flat in γ).

- **Setup cost.** Per level: the probing and factorisation of the star patches and λmax(M⁻¹A) (Lanczos), as for
  single-level patches; refresh with [`multilevel_preconditioner!`](@ref) when the coefficients change. The Chebyshev
  smoothers need it most: their interval ends at 1.05 λmax, and a λmax underestimated by 20 % (stale coefficients) can
  make the V-cycle indefinite, where damped sweeps tolerate a factor 2.
- **3D: edge or vertex stars.** `star_center = :vertex` smooths with the 12×12 vertex stars: 1.3–1.8 times fewer DR
  iterations than the default edge stars in most cases (32³), each one dearer; on one CPU thread the solve times were
  equal or slightly longer.
- **Coarse coefficients.** The levels are rediscretised: their coefficients (viscosity, γ) are yours to coarsen, and
  they decide the quality of the coarse correction. Refresh the levels with [`multilevel_preconditioner!`](@ref) when
  the coefficients change.

## Star patches (vertex and edge)

[`StarPatches`](@ref) groups the patch preconditioners of staggered velocity fields. A patch is the star of a mesh
entity, its `center`: the velocities on the faces that touch it. In 2D the centre is a grid vertex (`:vertex`, two Vx
and two Vy); in 3D a grid edge (`:edge`, four face velocities, the default). `StarPatches(R, x; center)` and
`patch_preconditioner(…; center)` select it; in 3D the vertex stars (`:vertex`, twelve face velocities) are the
alternative (see below).

On a 2D staggered grid, [`patch_preconditioner!`](@ref) solves exactly, for each grid vertex, the 4×4 block of the two
Vx and two Vy around it, and adds the corrections of the overlapping patches (additive Schwarz):

    M⁻¹ r = Σ_vertices Pᵀ (P A Pᵀ)⁻¹ P r

`P r` picks the vertex's four residuals, `P A Pᵀ` is the block of the Jacobian coupling them, and `Pᵀ` puts the four
solved values back; each velocity belongs to two vertices and receives both corrections. Jacobi is the same formula
with patches of one unknown. The blocks are probed from the residual and inverted once per refresh; the application is
fused with the DR update:

```julia
M  = StarPatches(R, x)                                     # once; x = (Vx, Vy): center = :vertex
l  = patch_preconditioner!(M, residual!, R, x, args...; mask)
lw = LanczosWorkspace(R, x; k=20)
dr = DRParams(; s=l.s, ardr=true)                          # or λ-based damping
set_λmax!(dr, λmax_lanczos!(lw, residual!, R, x, args...; mask, M, k=20).λmax)
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(dr, R, R0, ∂x∂τ, M, iter; mask)
    dr_update!(x, ∂x∂τ, R, M, dr; mask)                    # ∂x∂τ = β ∂x∂τ - s M⁻¹R, x += α ∂x∂τ
end
```

- **Why.** A grad-div term `γ ∇(∇·v)` (a Powell-Hestenes or penalty term, the bulk viscosity `K Δt` of a compressible
  material, compaction in two-phase flow) does not resist divergence-free velocity fields; only the viscosity `η` does.
  Where `γ ≫ η` (weak inclusions, a floor on `γ`), these fields are near-null modes of the momentum operator. Jacobi
  (one unknown) and preconditioners acting on one field at a time cannot represent a local divergence-free field, so
  they leave these modes unconverged, and residual-based stopping tests do not notice: tightening the tolerance does
  not reduce the error inside the inclusions. The smallest divergence-free field of a staggered grid is the circulation
  of the four velocities around a vertex, which each patch contains, so vertex patches converge these modes.
- **Layout.** `x = (Vx, Vy)`, one-based: `Vx` of size `(ncx ± 1) × ncy`, `Vy` of size `ncx × (ncy ± 1)` (interior
  nodes only, or all nodes with the boundary ones fixed by the mask). Members of a vertex outside the arrays or fixed
  by the mask are identity rows of its block.
- **Requirements.** A symmetric positive definite operator whose rows couple only to unknowns within one grid
  spacing in each direction (each field on itself and on the other). Couplings reaching further (e.g. a Newton
  Jacobian whose effective viscosity interpolates strain rates between centres and vertices) are not detected and
  contaminate the probed blocks; the same holds in 3D. The probing uses colours of period 2 along each field's own
  direction and 3 across (6 per field, 12 residual evaluations plus 2 in 2D). A block that is not positive definite
  (a non-positive diagonal entry, or a clearly negative pivot) is an `ArgumentError`.
- **Precision.** Each block is inverted after scaling to a unit diagonal, by a Cholesky factorisation whose pivots are
  clamped at `16 eps`: exact when the block is resolved at the working precision. In Float32 the divergence-free
  direction of a block in a very weak inclusion (relative eigenvalue `η/γ`, e.g. 1e-11) is below the precision; its
  pivot is then set to `16 eps` and the direction decoupled from the others, which keeps the inverse finite and of
  the order of `1/(16 eps)`, and that mode converges only as far as Float32 resolves it. A pivot below `-√eps` means
  the block is not positive definite (e.g. a Newton Jacobian): an `ArgumentError`, checked on every stored entry.
- **λmax and λmin.** λmax of `M⁻¹A` is about 4 (each unknown in two patches), as for Jacobi; estimate it with
  [`λmax_lanczos!`](@ref) and the keyword `M` (Lanczos on `A M⁻¹` in the `M⁻¹` inner product). Its Ritz vector `u` is in
  the space of the residuals; pass it as `v0` for warm restarts. λmin (λ-based damping) comes from a Rayleigh quotient
  that needs one application of `M⁻¹` every `nout` iterations. AR-DR needs neither.
- **Cost.** About three times the Jacobi update (2D test problem: 0.60 against 0.20 ms on the CPU at 512², 0.17
  against 0.06 ms on Metal at 1024²), so 1.1–1.3 times the time of a Jacobi iteration once the residual is
  counted (GPU: one kernel per field, each unknown solving its rows of its two vertices; CPU: each vertex solved once,
  then gathered, in vectorised loops). The refresh (probing and factorisation) costs about 18 residual evaluations.
- **When it helps.** Wherever the grad-div term dominates somewhere: weak inclusions, large penalties, nearly
  incompressible or low-porosity materials. In the visco-elasto-plastic shear bands (one and ten weak inclusions), it
  took 27–43 % fewer iterations than Jacobi and was 1.15–1.9 times faster (see Validation). Where `γ ≲ η` everywhere it
  behaves like a slightly better Jacobi.

### 3D: edge patches

On a 3D staggered grid the velocities sit on the cell faces, and the smallest divergence-free field is the
circulation of the four face velocities around a grid **edge** (the curl of a vector potential that is 1 on that edge;
the shear stresses live on the edges too). [`StarPatches`](@ref) with `center = :edge` solves exactly the 4×4 block of each edge: two Vx and
two Vy around a z-edge, two Vx and two Vz around a y-edge, two Vy and two Vz around an x-edge. Each 3D edge patch is a
2D vertex patch of the plane normal to the edge. The calls are the same, with `x = (Vx, Vy, Vz)`;
`:edge` is the default for three fields:

```julia
M  = StarPatches(R, x)                                     # once; x = (Vx, Vy, Vz): center = :edge
l  = patch_preconditioner!(M, residual!, R, x, args...; mask)
lw = LanczosWorkspace(R, x; k=30)
set_λmax!(dr, λmax_lanczos!(lw, residual!, R, x, args...; mask, M, k=30).λmax)
```

- **Layout.** `Vx` of size `(ncx ± 1) × ncy × ncz`, `Vy` of size `ncx × (ncy ± 1) × ncz`, `Vz` of size
  `ncx × ncy × (ncz ± 1)`, one-based; members outside the arrays or fixed by the mask are identity rows, as in 2D.
- **Probing.** Period 2 along each field's own direction and 3 across: 18 colours per field, 54 residual
  evaluations plus 2 per refresh.
- **λmax.** Each velocity is in four patches (two edges in each of two families), so λmax of `M⁻¹A` is larger than in
  2D, about 12. The top of the spectrum is more clustered: use `k ≈ 30` for a cold Lanczos estimate before warm
  restarts with `k = 5` (with `k = 20` the warm `:sharp` bound can be 1 % low).
- **Storage.** 30 numbers per cell (three families of 10 block entries), plus 12 edge-sized work arrays on the CPU
  (empty on GPUs) and 15 velocity-sized work arrays (state, base point, residual and two scratch copies).
- **Edges or vertices.** `center = :vertex` in 3D gives the 3D vertex stars: the 12 faces touching a grid vertex
  (4 Vx, 4 Vy, 4 Vz), a 12×12 block. A vertex star contains the six edge circulations at its vertex, so it is
  γ-robust too, and solves them together: fewer iterations than edge stars, at about three times the storage
  (78 numbers per vertex, plus 12 vertex-sized work arrays on every backend) and work per iteration. λmax of `M⁻¹A`
  is about 8–10. Probing costs the same (54 + 2 residual evaluations); the factorisation (12×12 per vertex) is
  heavier, and on a GPU the first build includes a long compilation.

## Initial guesses in time loops

A time loop solves one problem per step, and the plain solver starts each solve from the previous step's solution.
Extrapolating the last two or three solutions, as the predictor of implicit ODE solvers, gives a better start
(see [Method](method.md)):

```julia
y  = (Vx_interior, Vy_interior, P)        # what is carried from one step to the next (views allowed)
ex = Extrapolation(y; p=2)            # linear extrapolation: one extra copy of y
for step in 1:nt
    step > 1 && extrapolate!(y, ex; Δt)       # y: last converged solution → guess, in place (Δt: the new step)
    # update the history variables of the step (old stress, old pressure, ...), then the DR solve
    converged || reset_extrapolation!(ex)     # a failed step is not used for extrapolation
end
```

- **Variable time steps.** Pass the new step `Δt` at every call (or at none, for equal steps): the weights are
  those of the Lagrange polynomial at the actual times; for `p = 2`, `ŷ = y_{k-1} + r (y_{k-1} - y_{k-2})`,
  `r = Δt_k/Δt_{k-1}`. A step larger than `rmax` (default 2) times the previous one is not extrapolated: the
  errors of the past solutions would be amplified by `1 + 2r`.
- **Order: match the time scheme.** As in BDF codes, the predictor of a scheme of order `q` uses `q + 1` solutions.
  `p = 2` (linear, default) for backward Euler, the first-order scheme of most geodynamic codes; `p = 3`
  (quadratic) for second-order schemes (BDF2, Crank-Nicolson). A higher order than the scheme does not make the
  time integration more accurate (the solve sets the accuracy).
- **The stopping test decides what a better guess is worth.** If the tolerance is relative to the initial residual
  of each step, a better guess only lowers that residual and raises the bar. Use a scale that does not depend on the
  guess, for example a characteristic force density (a characteristic stress over a characteristic length, with an
  RMS norm) or the loads of the step; the choice is the user's.
- **What to predict.** The unknowns that converge within the step (velocity, and the Powell-Hestenes pressure after
  its last update), not the history variables. Quantities that switch on and off, such as a plastic multiplier, are
  recomputed from the guess.
- **Cost.** `p - 1` copies of `y`; one fused pass per step (the guess and the update of the history together).

## Stopping criteria

[`StoppingCriterion`](@ref) gives a common stopping test from the residual. For each field (e.g. `(Rx, Ry, Rp)`) it
computes the selected measures, each divided by its tolerance, and takes the maximum over the fields of their
minimum (converged when it is ≤ 1):

```julia
sc = StoppingCriterion(; rtol=1e-6, atol=1e-6, measures=(:rel, :abs), scale=(σc/Lc, σc/Lc, Vc/Lc))
for step in 1:nt
    residual!(R, x, args...)              # at the previous solution, before extrapolate!
    set_reference!(sc, R)                 # reference of the relative measure, independent of the guess
    step > 1 && extrapolate!(y, ex)
    for iter in 1:itmax
        residual!(R, x, args...)
        # ... DR update ...
        if mod(iter, nout) == 0
            residual_error!(sc, R)        # sc.err, sc.converged, per field: sc.rel, sc.abs
            sc.converged && break
        end
    end
end
```

- **Relative and absolute, the first met.** The default `(:rel, :abs)` stops a field when `‖R‖/‖R⁰‖ ≤ rtol` or
  `rms(R)/s ≤ atol`, as `‖R‖ ≤ max(rtol ‖R⁰‖, atol)` in PETSc. `atol` also applies to `:est`; a tolerance of `0`
  switches its measures off. The relative test cannot be met when the reference is already small (a good initial
  guess): the absolute test then stops. An absolute test alone depends on units.

!!! warning "The relative measure depends on where the initial residual sits"
    The first measure met stops the solve, so the default is only as strict as `:rel`. When the initial residual is
    concentrated in a few cells (boundary values applied to a zero guess, a localised forcing), `‖R⁰‖` is dominated
    by these cells and `‖R‖/‖R⁰‖ ≤ rtol` is met long before the solution has converged, increasingly so with
    resolution: on the 1D Poisson test with `rtol = 1e-6`, the relative error of the solution at the stop grows from
    1e-4 (100 cells) to 1e-2 (1600 cells), see [Validation](validation.md). For such problems, lower `rtol` (e.g.
    `rtol = 1e-12`, the scaled absolute test then decides), use `measures = :abs` with a characteristic `scale`, or
    take the reference at a previous solution (time steps, outer iterations), as above.
- **RMS norm.** `rms(R) = ‖R‖/√N` does not grow with the number of unknowns `N`: the same tolerance gives the same
  accuracy at every resolution, while the plain 2-norm becomes stricter with refinement (and eventually unreachable
  in floating point).
- **Characteristic scale `s`: built on the domain, not the grid.** For an FD residual in strong form, `s` is the
  magnitude of the equation's terms with the characteristic length of the problem (the domain size, or the size of
  the structures that drive the flow): `σc/Lc` for a momentum balance (`σc = 2ηc ε̇c`), `Vc/Lc = ε̇c` for continuity,
  `kc uc/Lc²` for diffusion. The absolute measure is then about the relative error of the solution in its smooth
  part (see [Method](method.md)). With the grid spacing instead of `Lc`, the scale grows with refinement and the test
  is satisfied without converging. With `scale = 1`, the plain RMS is consistent only for equations
  non-dimensionalised by these scales.
- **Error estimate `:est`.** `rms(D⁻¹R)/(λmin rms(x))` estimates the relative error of the solution from the slowest
  mode, with the λmin tracked by λ-based damping: no scale to choose, units and resolution drop out. Pass
  `residual_error!(sc, R; x, P, λmin=dr.λmin)`. It is `Inf` (not used) while λmin is unknown (AR-DR, early
  iterations): combine it with `:rel` or `:abs`. It is meant for single (linearised) solves: inside a
  Powell-Hestenes loop, λmin belongs to the penalised operator and the estimate measures the inner solve only.
- **Error estimate from the convergence rate, `:rate`.** Without λmin (AR-DR), the error is
  estimated from the observed rate: over a window of `window` checks (default 10), `ρ = ‖R‖/‖R_old‖` and
  `rate = rms(x - x_old) ρ/(1 - ρ)/rms(x)`, the sum of the remaining increments of a linearly converging iteration.
  Pass the unknowns, `residual_error!(sc, R; x)` (a tuple of views for several fields). It is `Inf` during the
  first window and while the residual does not decrease, so a solve does not stop before `window` checks. Restart
  the window when the problem changes: at each time step ([`reset_reference!`](@ref) or [`reset_window!`](@ref)).
  The window should span several AR-DR restarts (or oscillations of the residual), otherwise `ρ` is noisy. It is a
  heuristic, not a bound: it assumes that the late iterations converge linearly. Combine it with a residual test,
  `measures = (:rel, :rate)` or `(:abs, :rate)`: when the residual stagnates (round-off floor), `ρ ≥ 1` and `:rate`
  alone never stops the solve. It is meant for single linear or linearised solves: across Powell-Hestenes updates
  and changes of a plastic state, the observed rate is too fast and the solve can stop early (see
  [Validation](validation.md)).
- **Outer loops.** The references of the Powell-Hestenes loops are norms of residuals without the penalty term:
  pass them as numbers, `set_reference!(sc, (nRx, nRy, nRp))`. Fields that are not DR unknowns (the pressure
  residual) have no preconditioner: use `:rel`/`:abs` for them.
- **Masks.** `residual_error!(sc, R; mask)` excludes fixed entries from norms and counts.
