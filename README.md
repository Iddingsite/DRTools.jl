# DynamicRelaxationTools.jl

[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/)
[![CI](https://github.com/tduretz/DynamicRelaxationTools.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/tduretz/DynamicRelaxationTools.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Tools for dynamic relaxation (DR) solvers. They compute the Jacobi preconditioner and the largest eigenvalue of the
preconditioned operator from the residual function alone: no assembled matrix and no hand-derived stencil
coefficients. These quantities set the DR iteration parameters, for example the pseudo-time step
`Δτ = 2/√λmax`.

- **Generic.** The residual is any function `residual!(R, x, args...)`. The unknowns can be one array or a tuple of
  fields of different sizes (staggered grids), views into ghost-padded arrays, with masked Dirichlet entries.
- **Any backend, any precision.** The code uses broadcasts, reductions and KernelAbstractions kernels. The same call
  runs on CPU, CUDA, AMDGPU and Metal arrays, in Float32 or Float64. The backend and the precision come from the
  arrays; there is no global setting.
- **Several estimators.** The Jacobi preconditioner and the Gershgorin bound come from colour probing. The Lanczos
  iteration gives a sharper estimate of λmax and supports warm restarts.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/tduretz/DynamicRelaxationTools.jl")
```

## Quick start

```julia
using DynamicRelaxationTools

# -u'' = 1 on (0, 1), u(0) = u(1) = 0: 3-point stencil on the n interior nodes, R = A x - b
function residual!(R, x, b, h)
    R .= (2 .* x .- b .* h^2) ./ h^2
    @views R[2:end]   .-= x[1:end-1] ./ h^2
    @views R[1:end-1] .-= x[2:end]   ./ h^2
    return nothing
end

n = 100
h = 1 / (n + 1)
x, R, b = zeros(n), zeros(n), ones(n)

pc = diagonal_preconditioner(residual!, R, x, b, h)       # Jacobi preconditioner: pc.P = |diag(A)| = 2/h²
g  = λmax_gershgorin(residual!, R, x, b, h)               # Gershgorin bound of λmax(D⁻¹A): 2.0
l  = λmax_lanczos(residual!, R, x, b, h; D=pc.D, k=20)    # Ritz value l.θ = 1.9972 (exact: 1 + cos(πh) = 1.9995)
Δτ = 2 / sqrt(g.λmax)                                     # DR pseudo-time step
```

On a GPU, only the arrays change, for example `CUDA.zeros(n)`, or `MtlArray`s in Float32 with Metal. For several
fields, pass tuples and a mask:

```julia
V    = (Vx, Vy, Vz)                   # unknowns, one array per component (sizes may differ)
R    = map(similar, V)                # residuals, same sizes
mask = (mx, my, mz)                   # 1: unknown, 0: Dirichlet entry
pc   = diagonal_preconditioner(residual!, R, V, args...; mask)
l    = λmax_lanczos(residual!, R, V, args...; mask, D=pc.D, k=20)                 # cold start
l    = λmax_lanczos(residual!, R, V, args...; mask, D=pc.D, k=5, v0=l.u, bound=:sharp)   # warm restart
```

## DR iteration parameters

`DRParams` holds the parameters α, β of the damped DR scheme ([GMD 2026](https://gmd.copernicus.org/articles/19/5343/2026/),
Eqs. 16-21) and updates them during the iterations, in one of two modes:

- **λ-based damping**: `c = c_fact 2√λmin`, λmin from the Rayleigh quotient of the last increment, every `nout`
  iterations (two reductions; the residual is copied once every `nout` iterations);
- **AR-DR** (`ardr = true`): momentum ramp `β_k = (k-1)/(k+2)` with adaptive restart, tested every `nrestart`
  iterations (one reduction). Needs λmax only.

Allocation-free on the CPU, type-stable, any backend, Float32 or Float64:

```julia
p  = DRParams(eltype(R); s=pc.s, nout=100)          # DRParams(...; ardr=true, nrestart=5): AR-DR
R0 = zeros_like(R)                                  # residual snapshot (λmin only; array or tuple)
set_λmax!(p, l.λmax)                                # again after every new λmax estimate
for iter in 1:itmax
    residual!(R, x, args...)
    update_dr_parameters!(p, R, R0, ∂x∂τ, pc.P, iter)   # after the residual, before the update
    dr_update!(x, ∂x∂τ, R, pc.P, p)                     # ∂x∂τ = β ∂x∂τ - s R ./ pc.P, x += α ∂x∂τ
end
invalidate!(p)    # after an outer update that changes R (e.g. a Powell-Hestenes pressure update)
```

See the [user guide](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/guide/) for outer loops, several blocks of unknowns
and the choice between the two modes.

## Powell-Hestenes outer loops

```julia
γ  = ph_penalty(ηc; γ_phy=ηb)               # γ = min(γ_phy, 2.5 max(η, median(η)))
ph = PHControl(; mode=:balanced, σ=0.3)     # stop each inner solve once ‖R‖ ≤ σ‖∇(γRp)‖
for itPH in 1:itPH_max
    ph_begin!(ph, err_glob, err_p, ϵ)
    while !ph.converged && err_glob > ϵ
        # DR iteration; at each check: ph_check!(ph, err_dr, ‖R‖, ‖∇(γRp)‖)
    end
    Pt .+= γ .* Rp; invalidate!(p)
end
```

[`ph_penalty`](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/api/) sets a local penalty, so every pressure mode converges at
the same rate, with no tuning factor per problem. It matches or beats hand-tuned scalar penalties on five of six 2D
examples (e.g. 11.9 instead of 56.2 iterations per grid point for a compressible inclusion), and is 17 % slower on the
sixth. The balanced inner solves avoid
oversolving between pressure updates.

## Nonlinear coefficients

```julia
rel = Relaxation(; mode=:exponential, θ=0.5)   # or :linear
relax!(k, k_of_u, rel)                         # k ← k (k(u)/k)^θ, inside the residual
```

Relaxing a strongly nonlinear coefficient instead of recomputing it at every DR iteration can halve the iteration
count (nonlinear 1D Poisson, AR-DR: 42 500 → 20 300). When the coefficient is relaxed, refresh the diagonal
preconditioner every few tens of iterations.

## Initial guesses in time loops

```julia
ex = Extrapolation(y; p=2)            # y = what is carried between steps, e.g. (Vx, Vy, P)
for step in 1:nt
    step > 1 && extrapolate!(y, ex; Δt)       # y ← y_{k-1} + r (y_{k-1} - y_{k-2}), r = Δt_k/Δt_{k-1}, in place (one extra copy of y)
    # DR solve
end
```

Linear extrapolation of the last two solutions instead of the previous solution alone (the predictor of implicit
ODE solvers; `p = 2` for backward Euler, `p = 3` for second-order time schemes): on the visco-elasto-plastic
shear band problem of the GMD article, about half the DR iterations of the plain solver, for the same solution. See
the user guide and the validation page.

## Stopping criteria

```julia
sc = StoppingCriterion(; rtol=1e-6, atol=1e-6, measures=(:rel, :abs), scale=(σc/Lc, σc/Lc, Vc/Lc))  # scale per field
residual_error!(sc, (Rx, Ry, Rp))      # maxᵢ min(‖Rᵢ‖/(rtol ‖Rᵢ⁰‖), rms(Rᵢ)/(atol sᵢ)); sc.converged = err ≤ 1
```

Relative or absolute residual, whichever is met first, per field, with separate tolerances (as PETSc's
`‖R‖ ≤ max(rtol ‖R⁰‖, atol)`). The absolute measure uses the RMS norm
(resolution independent) divided by a characteristic magnitude of the equation built on the domain length, which
makes it an estimate of the relative error of the solution. `measures=(:rel, :est)` instead estimates that error
from the λmin of λ-based damping, with no scale to choose. On the 1D Poisson test, the relative measure alone stops
with errors growing from 1e-4 to 1e-2 between 100 and 1600 cells; the scaled RMS and the estimate give the same error
at every resolution. Since the first measure met stops the solve, the default inherits this weakness when the
initial residual is concentrated (boundary values on a zero guess): lower `rtol` or use `measures = :abs` there.


`measures=:rate` estimates the error from the observed convergence rate over a window of checks,
`rms(x - x_old) ρ/(1 - ρ)/rms(x)` with `ρ = ‖R‖/‖R_old‖` (`residual_error!(sc, R; x)`): no λmin and no scale, so it
also serves AR-DR. It is meant for single linear(ised) solves, combined with `:rel` or `:abs`: across
Powell-Hestenes updates (VEVP shear bands) it can stop early.

## Functions

Each function has an in-place form (`diagonal_preconditioner!`, `probe!`, `λmax_gershgorin!`, `λmax_lanczos!`,
`fsai_preconditioner!`, `patch_preconditioner!`) that works in a preallocated `ProbeWorkspace`, `LanczosWorkspace`,
`FSAIPreconditioner` or `StarPatches`. On the CPU, the in-place forms do not allocate (from
Julia 1.11; a few kB per call on 1.10) and are type-stable, which suits repeated calls inside a DR loop:

```julia
ws = ProbeWorkspace(R, x); lw = LanczosWorkspace(R, x; k=20)      # once
pc = diagonal_preconditioner!(ws, residual!, R, x, args...; mask)
l  = λmax_lanczos!(lw, residual!, R, x, args...; mask, D=pc.D, k=5, v0=l.u, bound=:sharp)   # every nout iterations
```

| Function | Returns | Cost (residual evaluations) |
|---|---|---|
| `diagonal_preconditioner` | `P = abs.(diag(A))` (1 on fixed entries), the signed diagonal `D`, its sign `s` | `nfields · period^d + 2`, `period ≥ w + 1` |
| `probe` | diagonal `D` and absolute row sums `G = Σ_j abs(A_ij)` | `nfields · period^d + 2`, `period ≥ 2w + 1` |
| `λmax_gershgorin` | `max_i G_i / abs(A_ii)`, an upper bound of λmax(D⁻¹A) | as `probe` |
| `λmax_lanczos` | Ritz value `θ` (lower bound), upper estimates `θ + abs(β_k)` and `θ + abs(β_k z_k)`, Ritz vector `u` | `k + 2` |
| `fsai_preconditioner` | FSAI preconditioner `M = GᵀG` (same-field pattern, closed form), used in place of the Jacobi preconditioner in `dr_update!`, `update_dr_parameters!` and `λmax_lanczos!` (keyword `M`) | as `diagonal_preconditioner`, `period ≥ 2w + 1` |
| `MultilevelPreconditioner` | BPX (Bramble-Pasciak-Xu) or V-cycle preconditioner from rediscretised levels (user-provided coarse problems), for `dr_update!` and AR-DR; Jacobi, star-patch or Chebyshev smoothing, linear or flux-preserving transfers (robust in the penalty with star smoothing and the flux-preserving transfer); λmax of `M A` by `λmax_multilevel!` | setup: probing per level; application with Jacobi smoothing: BPX ≈ 3, V-cycle ≈ 9 Jacobi iterations |
| `patch_preconditioner` | star patches (`StarPatches`): on 2D staggered `(Vx, Vy)` the 4×4 blocks around each grid vertex; on 3D `(Vx, Vy, Vz)` the 4×4 blocks of the four face velocities around each grid edge (`center = :edge`, default) or the 12×12 blocks of the twelve around each vertex (`center = :vertex`): additive Schwarz, robust where a grad-div (penalty, bulk viscosity) term dominates the viscosity; used in place of the Jacobi preconditioner in `dr_update!`, `update_dr_parameters!` and `λmax_lanczos!` (keyword `M`) | `12 + 2` in 2D, `54 + 2` in 3D (periods 2 along the field, 3 across) |
| `update_dr_parameters!` | DR parameters α, β of a `DRParams`: λmin by Rayleigh quotient (damping), or AR-DR | 2 reductions per `nout` (AR-DR: 1 per `nrestart`) |
| `extrapolate!` | the initial guess of a time step: extrapolation of the previous solutions | 0 (no reduction) |

`w` is the half-width of the stencil, in grid indices. The default `period = 3` is exact for the diagonal when
`w ≤ 2` and for the row sums when `w = 1`. A too small period is not detected and can make the Gershgorin value fall
below λmax. See the [user guide](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/guide/).

## Documentation

- [User guide](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/guide/): the residual contract, ghost cells, masks, the
  colouring period, backends and precision, and use in a DR loop
- [Method](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/method/): probing, Gershgorin and Lanczos, and what the
  estimates guarantee
- [Validation](https://tduretz.github.io/DynamicRelaxationTools.jl/dev/validation/): all test problems and their results

## Validation

The test suite (`test/`, own environment) compares every estimator with exact references:

- 3-point and 5-point Laplacians, against closed-form eigenvalues;
- patches of 2 × 2 Q1 and Q2 elements, against the assembled matrix;
- the 1D Poisson and 2D Stokes DR prototypes of
  [GMD 19, 5343 (2026)](https://gmd.copernicus.org/articles/19/5343/2026/), against the dense Jacobian and the
  hand-derived Gershgorin estimates;
- the multilevel preconditioners (BPX, V-cycle): exact adjoint transfers, symmetry, DR iterations independent of the
  resolution on the 1D Poisson and 2D Stokes prototypes, JLArrays and Metal (Float32); with the flux-preserving
  transfer and star (or Chebyshev–star) smoothing, DR iterations independent of the penalty (2D Stokes, 64²–128²:
  70–610 from γ/η̄ = 1 to 10⁶, against up to 188 610 with the linear transfer and star smoothing; 3D, 32³: 110–300);
- the FSAI preconditioner, against the dense FSAI and in DR solves (30–45 % fewer iterations than Jacobi on the
  prototypes);
- the vertex patches, against a dense additive Schwarz, a direct solve with a weak inclusion (converged inside it,
  where Jacobi is not) and in the shear-band time loop (27–43 % fewer iterations than Jacobi);
- the 3D star patches (edge and vertex), against a dense additive Schwarz and a direct solve with a void inclusion;
  on 32³ their iteration count stays nearly independent of the penalty (edge stars: up to 29 times fewer DR
  iterations than Jacobi at γ/η̄ = 1e5; at γ/η̄ = 2.5, 1.1–1.4 times with a strong inclusion and 2.7–3.5 times with a
  weak one; vertex stars: a further 1.2–2.2 times fewer than edge stars);
- the GPU code paths, with [JLArrays](https://github.com/JuliaGPU/GPUArrays.jl) in Float32 and Float64;
- no allocation and type stability of the in-place functions.

```bash
julia --project -e 'using Pkg; Pkg.test()'                        # tests
julia --project=docs -e 'using Pkg; Pkg.instantiate()'; julia --project=docs docs/make.jl   # docs, docs/build
```

## License

MIT, see [LICENSE](LICENSE).
