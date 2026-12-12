# Validation

The test suite (`test/`, own environment `test/Project.toml`) compares every estimator with an exact reference:
closed-form eigenvalues, or the assembled matrix.

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

## Model problems

`test/test_stencils.jl` and `test/test_fem_patch.jl`. λmax is that of the Jacobi-preconditioned operator `D⁻¹A`.
The probing costs are those of the minimal periods: `w + 1` for the diagonal and `2w + 1` for the row sums.

| Problem | exact λmax | Gershgorin | diagonal: evaluations | Lanczos θ | Lanczos `:safe` | Lanczos: evaluations |
|---|---|---|---|---|---|---|
| 3-point, n = 50, Dirichlet | 1.99810 | 2.00000 | 4 | 1.99705 (k = 20) | 2.39842 | 22 |
| 5-point, 24 × 16, hy ≈ 2.9 hx | 1.99117 | 2.00000 | 6 | 1.98347 (k = 20) | 2.50470 | 22 |
| 2 × 2 Q1 elements, 6 unknowns | 2.37189 | 2.40000 | 6 | 2.37189 (k = 5) | 2.40459 | 7 |
| 2 × 2 Q2 elements, 20 unknowns | 2.17687 | 3.18571 | 11 | 2.04526 (k = 5) | 2.64859 | 7 |

The exact values are `1 + cos(π/(n+1))` for the 3-point stencil, the closed form of `A_x ⊗ I + I ⊗ A_y` for the
5-point stencil, and the eigenvalues of the assembled stiffness matrix of the free nodes for the element patches.
The element patches use a coefficient that changes by a factor of 100 between elements, Dirichlet conditions on the
left edge (masked) and Neumann conditions elsewhere. The tests also check:

- the probed diagonal equals `diag(A)`. The probed row sums equal those of the assembled matrix, so the probed
  Gershgorin value equals the Gershgorin bound of the assembled matrix;
- with `k` equal to the number of unknowns and reorthogonalisation, Lanczos gives the exact λmax (and λmin) to
  1e-10. With fewer steps, `θ ≤ λmax ≤ bound_safe`. A warm restart from the Ritz vector improves `θ`;
- results without preconditioning, with the opposite sign convention, and with one period per direction;
- the effect of the colouring period on the patches:

| Patch | period | diagonal | Gershgorin (exact bound) |
|---|---|---|---|
| Q1 (w = 1) | 1 | wrong | 1.0 (2.4): **below λmax = 2.37** |
| Q1 | 2 | exact | 2.4 |
| Q2 (w = 2) | 1 | error: diagonal changes sign | — |
| Q2 | 2 | wrong | 2.67 (3.19) |
| Q2 | 3 | exact | 3.19 |

For these element matrices, the lumped entries in a row often have the same sign. The row sums are then already
exact at `period = w + 1`, but this is not guaranteed in general.

## DR prototypes

`test/test_prototypes.jl` uses the residuals of the plain-Julia prototypes of
[GMD 19, 5343 (2026)](https://gmd.copernicus.org/articles/19/5343/2026/), written on ghost-padded arrays and
passed as views.

| Case | exact λmax | Gershgorin | Lanczos θ (k = 40) |
|---|---|---|---|
| 1D Poisson, 100× coefficient jump, ncx = 400 | 1.999999 | 2.000000 | 1.99921 |
| 2D compressible Stokes, PH penalty, inclusion, 16² | 3.8866 | 3.9916 | 3.8866 |

For Stokes, the probed Gershgorin bound is identical to the hand-derived `Gershgorin_Stokes2D_SchurComplement` of the
prototype. The probed diagonal matches its analytical diagonal to round-off.

## GPU code paths

`test/test_gpu_jlarrays.jl` runs the GPU code paths with [JLArrays](https://github.com/JuliaGPU/GPUArrays.jl), the
reference GPU array type that runs on the CPU, with scalar indexing forbidden. It runs in Float32 and Float64, with a
KernelAbstractions residual (2D Poisson, masked) and with the broadcast Stokes residual on device views. Results
match the CPU ones.

The estimators were also checked on a real GPU (Apple, Metal, Float32): 3D SBP-SAT Stokes residuals on curvilinear
meshes (collocated and staggered, up to 64³ cells, three velocity fields of different sizes, masks), passed unchanged.
The probed diagonal and Gershgorin bounds matched an independent implementation exactly, and the Lanczos estimates
agreed to 0.1 %. For these operators, `period = 3` gives the exact diagonal in 83 residual evaluations, whereas the
row sums need 1031 (`period = 7`), and the Gershgorin bound is 1.5–3.3 times λmax.
