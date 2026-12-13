# DynamicRelaxationTools.jl

Tools for dynamic relaxation (DR) solvers. They compute the Jacobi preconditioner and the largest eigenvalue of the
preconditioned operator from the residual function alone: no assembled matrix and no hand-derived stencil
coefficients. These quantities set the DR iteration parameters, for example the pseudo-time step
`Δτ = 2/√λmax`.

- **Generic.** The residual is any function `residual!(R, x, args...)`. The unknowns can be one array or a tuple of
  fields of different sizes (staggered grids), views into ghost-padded arrays, with masked Dirichlet entries.
- **Any backend, any precision.** All operations are broadcasts, reductions or
  [KernelAbstractions](https://github.com/JuliaGPU/KernelAbstractions.jl) kernels. The same call runs on CPU
  arrays and on CUDA, AMDGPU or Metal arrays, in Float32 or Float64.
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

The preconditioner and the Gershgorin bound each cost 5 residual evaluations here. Lanczos costs one evaluation per
step. On a GPU, only the arrays change: for example `x, R, b = CUDA.zeros(n), CUDA.zeros(n), CUDA.ones(n)`, or
`MtlArray`s in Float32 with Metal.

For several fields, pass tuples and a mask:

```julia
V    = (Vx, Vy, Vz)                   # unknowns, one array per component (sizes may differ)
R    = map(similar, V)                # residuals, same sizes
mask = (mx, my, mz)                   # 1: unknown, 0: Dirichlet entry
pc   = diagonal_preconditioner(residual!, R, V, args...; mask)
l    = λmax_lanczos(residual!, R, V, args...; mask, D=pc.D, k=20)
```

See the [User guide](@ref) for the residual contract, the colouring period and the precision, the [Method](@ref) for
the algorithms and the meaning of the estimates, and [Validation](@ref) for the test problems.
