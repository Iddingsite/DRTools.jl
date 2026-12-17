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

## DR iteration parameters

`test/test_relaxation.jl` checks [`DRParams`](@ref):

- the coefficients of the damped scheme and of AR-DR, in Float64 and Float32;
- the Rayleigh quotient against its explicit value, for a tuple of fields with a mask;
- complete DR solves of the 1D Laplacian (λ-based damping and AR-DR converge in `O(n)` iterations, the Rayleigh
  quotient converges to the exact λmin of `D⁻¹A` within 1 %) and of the 2D Stokes prototype (tuple of staggered
  views, `s = -1`);
- the bookkeeping: the snapshot is taken at the iteration before each check, discarded by `invalidate!` and
  `set_λmax!`; `nout = 1`; the AR-DR ramp, restart test (every `nrestart` iterations) and `reset_ardr!`;
- the sign convention: `R = A x - f` (`s = 1`) and `R = f - A x` (`s = -1`) give the same iterates;
- `dr_update!` leaves masked entries unchanged;
- a Powell-Hestenes outer loop on the 2D Stokes prototype, with `invalidate!` after each pressure update;
- no allocation and type stability of `update_dr_parameters!`, `λmin_rayleigh`, `dr_update!`, in Float64 and
  Float32, for a heterogeneous tuple with a mask;
- the GPU code path (JLArrays, KernelAbstractions residual, Float32 and Float64): same iteration counts and
  solution as on the CPU.

## Powell-Hestenes outer loops

`test/test_powell_hestenes.jl` checks the following:

- [`PHControl`](@ref): the balanced rule `‖R‖ ≤ σ‖J‖`, per block for tuples; the fallback to the fixed relative
  drop once the pressure has converged; the `:fixed` mode; argument checks. It is type-stable and allocates nothing,
  in Float64 and Float32.
- [`ph_penalty`](@ref): the floor, the cap (scalar and field), `f` and `ηref`, and the median. The in-place form
  allocates nothing when `ηref` is given. It runs on JLArrays in Float32 and Float64.
- A complete PH solve of the 2D Stokes prototype (inclusion of viscosity 10², bulk viscosity 2·10³ η) to a
  relative tolerance of 10⁻⁸:

| penalty | inner solve | DR iterations |
|---|---|---|
| harmonic mean(ηb, 60 mean(η)) | fixed (`rel_drop = 1e-3`) | 1940 |
| `ph_penalty(η; γ_phy=ηb)` | fixed | 1880 |
| `ph_penalty(η; γ_phy=ηb)` | balanced (`σ = 0.3`) | 920 |

On the 2D examples of [AutoTuningGMD](https://github.com/tduretz/AutoTuningGMD), the penalty with `f = 2.5` was
compared with the hand-tuned scalar penalty of each example. The table gives DR iterations per grid point:

| example | hand-tuned γ | `ph_penalty` |
|---|---|---|
| compressible inclusion (10²) | 56.2 | 11.9 |
| Moulas layer, compressible (form 1, per time step) | 7.3 | 6.8 |
| Räss et al. (2022) inclusion (10⁻³, smoothed) | 10.6 | 10.2 |
| two-phase poro-viscous inclusion | 21.4 | 21.8 |
| visco-elasto-plastic shear bands (20 steps) | 74.5 | 75.4 |
| 10 inclusions, 10⁻³ and 10³ (Duretz et al., 2026, App. B) | 196 | 230 |

The rule matches or beats the hand-tuned value on all of them except the 10-inclusion case, where it is 17 % slower,
and none of them needs tuning.

## Relaxation of nonlinear quantities

`test/test_nonlinear.jl` checks [`Relaxation`](@ref) and [`relax!`](@ref):

- the linear and exponential rules, the fallback to the linear rule where a value is ≤ 0, over-relaxation and
  `θ = 1`, and argument checks;
- tuples of fields and a Float32 `θ` on Float64 fields;
- type stability and allocations, in Float64 and Float32;
- JLArrays, in Float32 and Float64;
- a DR solve (AR-DR, `𝐶 = 0.9`) of a nonlinear 1D Poisson problem, `-(k(u') u')' = 0` with a shear-thinning
  conductivity, 200 cells, to a relative tolerance of 10⁻⁸:

| coefficient update | DR iterations |
|---|---|
| `k ← k(u)` at each iteration | 9900 |
| linear, `θ = 0.5` | 9100 |
| exponential, `θ = 0.5` | 7400 |

On the 800-cell version of [AutoTuningGMD](https://github.com/tduretz/AutoTuningGMD)
(`1D/Poisson1D_NonLinear.jl`, tolerance 10⁻¹⁰, diagonal refreshed every 20 iterations), linear relaxation with
`θ = 0.5` reduces the AR-DR iteration count from 42 500 to 20 300. With λ-based damping and `θ = 0.2`, it goes from
81 400 to 33 500.

## Initial guesses in time loops

`test/test_extrapolation.jl` checks [`Extrapolation`](@ref), [`extrapolate!`](@ref), [`reset_extrapolation!`](@ref)
and [`restore_previous!`](@ref):

- the weights ([`lagrange_weights`](@ref)), and exact guesses on linear (`p = 2`) and quadratic (`p = 3`)
  trajectories, with equal and with variable time steps;
- the lower order while the history is short, the bound `rmax` on the step ratio, the reset after a failed step and
  the restart from the previous solution;
- tuples of fields of different sizes, views of ghost-padded arrays, masks, Float32;
- size checks, and the rule that `Δt` is given at every call or at none;
- JLArrays in Float32 and Float64, no allocation and type stability;
- a sequence of 12 steady problems whose data vary smoothly with a parameter t (no time derivative: a viscous
  Stokes or Poisson problem re-solved as its loads change), solved by AR-DR. On the 2D Stokes prototype (boundary
  velocity varying with t), the linear guess reaches the same accuracy as the previous solution with 0.88 times its DR
  iterations; on a Q1 and a Q2 finite-element mesh (Poisson, 16 × 16 elements, coefficient contrast 100, load and
  Dirichlet values varying with t), 0.95 and 0.92 times, and 0.79 and 0.77 for the quadratic guess. The gain is set by the change
  of the solution per step relative to the tolerance, not by the discretization.

### Visco-elasto-viscoplastic shear bands

The shear band problem of the GMD article (Sect. 7.3), solved with DynamicRelaxationTools (script not part of the package): AR-DR at
its fastest setting, 50 backward Euler steps, each solved to 10⁻⁶ on a scale independent of the guess. Residual
evaluations, linear extrapolation / previous solution:

| case | 124 × 62 | 248 × 124 |
|---|---|---|
| one inclusion | 0.53 | 0.54 |
| ten inclusions | 0.71 | 0.67 |
| one inclusion, strain softening | 0.79 | 0.78 |

- Both runs agree with a run converged to 10⁻¹⁰ within three times the error of the plain run.
- The gain comes once the bands are established (0.44 over steps 21–50); it holds for smaller time steps and with
  damping by λmin instead of AR-DR (same ratios within 0.02).
- With strain softening, the two runs can follow different (non-unique) solutions for a few steps; the bands are the
  same. A step that fails from the guess is restarted from the previous solution ([`restore_previous!`](@ref)).

## Stopping criteria

`test/test_stopping.jl` checks [`StoppingCriterion`](@ref), [`set_reference!`](@ref), [`reset_reference!`](@ref) and
[`residual_error!`](@ref), [`reset_window!`](@ref): the measures and their combination, the rate estimate on a
geometric sequence (exact), tuples of fields with a scale per field, masks,
references given as norms, argument checks and JLArrays. It also solves the 1D Poisson prototype (coefficient
contrast 100, Dirichlet values 1 and 2, zero initial guess) by DR at several resolutions. Each measure is compared
with the true error, against the direct solution. Tolerance 10⁻⁶ (`rtol` for `:rel`, `atol` for the others), DR iterations / relative error of the solution
at the stop:

| ncx | `:rel` | `:abs`, scale `kc uc/L²` | `:abs`, scale `kc uc/Δx²` | `:est` |
|---|---|---|---|---|
| 100 | 1382 / 1.1e-4 | 2827 / 2.8e-8 | 1364 / 3.7e-4 | 2798 / 6.2e-7 |
| 400 | 5115 / 1.4e-3 | 11219 / 1.3e-8 | 4583 / 6.6e-3 | 11196 / 8.6e-8 |
| 1600 | 17056 / 1.2e-2 | 93396 / 3.8e-8 | 11211 / 1.0e-1 | 45813 / 7.6e-7 |

- The relative measure stops early because the initial residual sits at the boundaries; its error grows with
  resolution. With a smooth source term and zero Dirichlet values instead, it is consistent (1.2e-6 at all
  resolutions).
- The scaled absolute measure and the estimate give a resolution-independent error with `O(n)` iterations. The
  scale built on the grid spacing is satisfied without converging. At 1600 cells the absolute measure approaches
  the round-off floor of the residual, `≈ ε_mach kc uc/Δx² · contrast`, hence the extra iterations. The estimate
  is not affected.
- The default `(:rel, :abs)` stops at the first measure met, here the relative one: it has the error of the `:rel`
  column. With `rtol = 10⁻¹², atol = 10⁻⁶`, it stops with the scaled absolute measure.
- With the data multiplied by 10⁶, the plain RMS (`scale = 1`) is never met, while the scaled RMS and the estimate
  stop at the same iteration as before.

The rate-based estimate `:rate` (window of 10 checks, 100 iterations) on the same problem, with λ-based damping and
with AR-DR (restart test every 5 iterations), for the boundary-driven case and for a uniform source term with zero
Dirichlet values. DR iterations / relative error of the solution at the stop, tolerance 10⁻⁶:

| ncx | λ-damping, BC: `:rate` | `:est` | AR-DR, BC: `:rate` | λ-damping, source: `:rate` | `:est` | AR-DR, source: `:rate` |
|---|---|---|---|---|---|---|
| 100 | 2800 / 6.0e-7 | 2800 / 6.0e-7 | 1600 / 7.9e-7 | 3300 / 8.0e-7 | 2750 / 1.4e-7 | 2200 / 5.3e-7 |
| 400 | 11100 / 5.5e-7 | 11200 / 7.3e-8 | 6300 / 5.0e-7 | 10900 / 6.7e-7 | 11000 / 4.3e-8 | 6300 / 4.4e-7 |
| 1600 | 44000 / 9.7e-7 | 45820 / 7.6e-7 | 25500 / 8.1e-7 | 43400 / 1.1e-6 | 44020 / 1.1e-7 | 25100 / 1.5e-8 |

- `:rate` stops within one window of the iteration where the true error crosses the tolerance, with both schemes;
  `:est` is not available with AR-DR.
- It is not a bound: 1.1e-6 for a tolerance of 10⁻⁶ in one case.

Inside Powell-Hestenes loops, with plasticity: visco-elasto-viscoplastic shear bands of the GMD article
(`2D/Mechanics2D_VEVP_ShearBands.jl` of AutoTuningGMD, AR-DR, balanced inner solves, tolerance 10⁻⁶ on the momentum
residuals and the plastic multiplier), errors against a run converged to 10⁻⁸ (124 × 62 cells, 50 steps; 10⁻⁹
for 62 × 31 cells, 25 steps):

| criterion | 62 × 31: DR iterations | max. step error of `τII` | 124 × 62: DR iterations | max. step error of `τII` | final `Vx` |
|---|---|---|---|---|---|
| `(:rel, :abs)` | 12075 | 3.2e-5 | 40900 | 1.5e-4 (first step), then ≤ 1e-6 | 5.9e-7 |
| `:rate` | 9980 | 1.0e-5 | 36312 | 2.8e-5 | 1.1e-4 |
| `(:rel, :rate)` | 9054 | 3.2e-5 | 34205 | 1.5e-4 (first step), 2.9e-5 | 1.1e-4 |

- With a window running across the pressure updates, `:rate` saves 10 to 25 % of the iterations but sometimes stops
  early (errors up to 1e-4 for a tolerance of 10⁻⁶): the drops of the residual at the pressure updates and the
  changes of the plastic state make the observed rate faster than that of the remaining error.
- With the window restarted at each pressure update (`reset_window!`), the balanced inner solves are shorter than a
  window, and once the residual reaches round-off `ρ ≥ 1`: `:rate` alone never stops the solve.
- `:rate` is therefore meant for single linear or linearised solves (AR-DR without λmin), not for the outer
  convergence of Powell-Hestenes loops, where `(:rel, :abs)` remains the test.

## FSAI preconditioner

`test/test_fsai.jl`:

- The closed form equals the dense FSAI on the same-field pattern (2D Stokes prototype, two fields, `R = b - A x`;
  1D Poisson, `R = A x - b`) to round-off, and `λmax_lanczos!(…; M)` matches the largest eigenvalue of `G A Gᵀ`, from
  the zero and from the current state.
- DR solves of the 1D Poisson (150 nodes) and 2D Stokes (32², nonzero pressure) prototypes, λ-based damping and AR-DR,
  to a relative error of 1e-6: FSAI takes 0.54–0.77 of the Jacobi iterations.
- Masks (fixed rows: `g = 0`, entries unchanged), rows the residual leaves at zero (treated as fixed), the transformed
  momentum and [`reset_momentum!`](@ref), a 9-point stencil (`cdiag = 1/8`, `G A Gᵀ` still positive definite), a
  non-positive pivot (`ArgumentError`), and a stencil of half-width 2 (exact with `period = 5`, not with 3).
- No allocation and type stability (`test_allocations.jl`), and the JLArrays code paths against the CPU
  (`test_gpu_jlarrays.jl`), in Float32 and Float64.

On a GPU (Apple M4 Max, Metal, Float32), FSAI was tested inside the DR solver of a 3D viscous bump (staggered SBP
2/1 discretisation on a curvilinear mesh, three velocity fields of different sizes, masks, AR-DR, balanced
Powell-Hestenes iterations), against the Jacobi preconditioner of this package. The mesh couples each field to itself
diagonally (`cdiag ≈ 0.55–0.62`), so the closed form is approximate, and the probing used `period = 7`.

| cells | Jacobi: iterations, loop time | FSAI: iterations, loop time | FSAI time per iteration |
|---|---|---|---|
| 72 × 4 × 72 | 1201, 1.61 s | 1001, 1.41 s | +5 % |
| 144 × 4 × 144 | 3201, 6.64 s | 1401, 3.34 s | +15 % |
| 216 × 4 × 216 | 3701, 11.9 s | 2901, 11.2 s | +20 % |

In the 1D and 2D models of the AutoTuningGMD gallery (CPU, one core, default resolutions), FSAI took 0.64–0.70 of
the Jacobi iterations (0.65–0.94 of the time) on the hydro-chemical model, the visco-elasto-viscoplastic shear bands
and incompressible Stokes with multiple inclusions, and 0.85 on the incompressible inclusion of Räss et al. (2022).
The gain grows with resolution: 0.62 at 256² (multiple inclusions), 0.50 at 511² (single inclusion, 0.82 of the
time), 0.32 on the nonlinear 1D Poisson problem at 3200 nodes (no gain at 800, where the iteration count is sensitive
to the preconditioner updates every 20 iterations under AR-DR). It took 1.2–2 times more on a compressible inclusion
(tolerance 1e-9), a two-phase poro-viscous inclusion and a compressible layer, where the Powell-Hestenes pressure
corrections (jumps at the interface) dominate: single solves showed FSAI 1.6 times slower than Jacobi for
right-hand sides of this kind, and 0.6 times for the others. With plasticity, the shear-band run converges to a
slightly different solution than with Jacobi (maximum τII within 0.2 %), at any tolerance: the localised problem is
not unique; Jacobi run through the FSAI code reproduces the Jacobi solution to 1e-13.

## Multilevel preconditioners

`test/test_multilevel.jl`: the transfers are exact adjoints (`⟨f, P c⟩ = 2ᴺ ⟨R f, c⟩`) for every layout in 1D, 2D, 3D
and interpolate linear functions exactly; BPX and the V-cycle are symmetric and positive definite; masked entries get
no correction; λ-based damping is refused. DR iterations (AR-DR, ‖R‖/‖R(0)‖ < 10⁻⁸), rediscretised levels:

| problem | Jacobi | BPX | V-cycle |
|---|---|---|---|
| 1D Poisson (contrast 100), 128 / 512 / 2048 cells | 2210 / 8760 / 18700 | 320 / 170 / 180 | 60 / 60 / 60 |
| 2D Stokes prototype (penalty, inclusion 100), 32² / 64² / 128² | 2760 / 5270 / 11410 | 930 / 1070 / 1160 | 620 / 700 / 750 |

In a 2D Stokes toy code with Powell-Hestenes iterations (the inclusion of Räss et al., 2022; AutoTuningGMD),
BPX needs 340–520 DR iterations from 128² to 2048² (Jacobi: 2100 to 6700 up to 512²), 16 times less time than Jacobi at
1024² on one CPU core; with 10 inclusions of viscosity contrast 10⁶ it needs 6000–12000, flat from 256² on.
No allocation and type stability of the applications, the DR update and the λmax estimate (`test_allocations.jl`).

### Large penalty: flux-preserving transfer and star smoothing

`test/test_multilevel.jl` also checks: a divergence-free coarse field (curl of a vertex stream function) stays
divergence-free to round-off with the flux-preserving transfer `(:face, :cell_constant)` and not with the linear one
(maximum divergence 4.6 relative to the field); the V-cycle and BPX with star smoothing, and the V-cycle with Chebyshev
smoothing, are symmetric positive definite; with the flux transfer, star and Chebyshev–star smoothing keep the DR
iteration count within 1.5 times from γ/η̄ = 10² to 10⁴ in 2D (32²) and 3D (16³), where Jacobi smoothing more than
doubles it; no allocation for every smoother; the JLArrays code paths of BPX and the V-cycle with star and
Chebyshev–star smoothing equal the CPU ones (Float32, Float64).

2D penalised Stokes prototype (inclusion of radius 0.2, η = 10² (strong) or 10⁻³ (weak) in η = 1, γ = (γ/η̄) mean(η),
free slip, a pressure gradient as forcing), rediscretised levels to 8², AR-DR to ‖R‖/‖R(0)‖ < 10⁻⁸; DR iterations,
64² / 128²; V-cycle with ν = 2:

| γ/η̄ | inclusion | Jacobi (one level) | star (one level) | linear + Jacobi | flux + Jacobi | linear + star | flux + star | flux + Chebyshev–star |
|---|---|---|---|---|---|---|---|---|
| 1 | strong | 2 100 / 4 040 | 1 070 / 2 520 | 170 / 150 | 300 / 410 | 100 / 130 | 130 / 190 | 140 / 110 |
| 10² | strong | 6 270 / 12 460 | 2 810 / 7 600 | 380 / 420 | 880 / 1 350 | 150 / 180 | 280 / 330 | 130 / 160 |
| 10⁴ | strong | 36 960 / 75 500 | 4 840 / 15 790 | 2 510 / 3 360 | 3 050 / 3 590 | 1 500 / 1 850 | 140 / 180 | 80 / 140 |
| 10⁶ | strong | 142 080 / > 200 000 | 4 240 / 15 720 | 7 550 / 10 850 | 13 720 / 16 910 | 21 780 / 24 220 | 130 / 140 | 70 / 150 |
| 1 | weak | 1 990 / 3 870 | 820 / 1 950 | 480 / 490 | 1 260 / 1 760 | 240 / 310 | 330 / 440 | 190 / 210 |
| 10² | weak | 12 900 / 24 590 | 1 720 / 4 060 | 1 790 / 1 890 | 2 310 / 3 040 | 680 / 960 | 510 / 610 | 220 / 270 |
| 10⁴ | weak | 62 390 / 120 660 | 3 560 / 13 300 | 8 320 / 7 920 | 9 080 / 11 380 | 8 490 / 11 670 | 330 / 470 | 220 / 220 |
| 10⁶ | weak | 79 090 / 151 160 | 2 220 / 8 380 | 7 560 / 9 750 | 11 300 / 20 960 | 119 580 / 188 610 | 310 / 360 | 220 / 210 |

Only the flux transfer with star or Chebyshev–star smoothing is flat in γ; Chebyshev with Jacobi smoothing is not
robust either (64², strong inclusion: 130 → 9 310). BPX, 64², strong / weak inclusion: linear + star 380 → no
convergence in 200 000 iterations at 10⁶; flux + star 770 / 910 at γ/η̄ = 1, 740 / 1 490 at 10², 340 / 900 at 10⁴,
310 / 790 at 10⁶ (fewer iterations as γ grows).

3D penalised Stokes prototype (the same inclusion, edge stars), 32³, levels to 4³, DR iterations, strong / weak
inclusion:

| γ/η̄ | Jacobi (one level) | star (one level) | V-cycle linear + star | V-cycle flux + star | BPX flux + star |
|---|---|---|---|---|---|
| 1 | 1 220 / 1 170 | 890 / 450 | 140 / 130 | 190 / 140 | 620 / 220 |
| 10² | 2 760 / 7 860 | 2 120 / 1 160 | 140 / 740 | 300 / 150 | 450 / 210 |
| 10⁴ | 14 860 / 30 740 | 2 730 / 2 330 | 1 330 / 8 970 | 220 / 110 | 380 / 150 |

3D, smoother patches (`star_center`), 32³, V-cycle flux + Chebyshev–star, DR iterations, strong / weak inclusion: edge
stars 100 / 70 (γ/η̄ = 1), 150 / 90 (10²), 190 / 70 (10⁴); vertex stars 140 / 50, 90 / 50, 120 / 50.

Visco-elasto-plastic shear band (examples/shear_band_vep, one weak inclusion, η from 10⁻⁶ to 1.2·10⁵, γ = K Δt),
frozen plastic states (Picard) of steps 10, 30 and 50, solved from zero velocity to ‖R‖/‖R(0)‖ < 10⁻⁶, rediscretised
levels to 62 × 31; DR iterations (the range over the three steps):

| grid | Jacobi | star patches (one level) | V-cycle flux + Chebyshev–star | V-cycle linear + Jacobi |
|---|---|---|---|---|
| 124 × 62 (2 levels) | 460–560 | 310–320 | 40 | 60 |
| 248 × 124 (3 levels) | 780–920 | 520–590 | 40 | 60 |
| 496 × 248 (4 levels) | 1 410–1 450 | 930–960 | 50 | 60 |

At 496 × 248, one CPU thread: 0.56 s per solve for the V-cycle (setup 0.39 s), 1.21 s for star patches, 1.61 s for
Jacobi. Here γ is not large next to the matrix viscosity, so the coarse correction does most of the work (the linear
transfer with Jacobi smoothing also needs only 60 iterations).

In Float32 this 2D test problem reaches a relative residual of about 10⁻⁴ only, with or without multigrid (the
residual is a difference of terms that cancel near the solution); the V-cycle with star smoothing runs on Metal and
matches the CPU (Float32) to 3·10⁻⁴.

## Vertex patches

`test/test_patches.jl`:

- The solve and the DR update equal a dense additive Schwarz built from the dense Jacobian (2D Stokes prototype), to
  round-off, for both layouts (interior nodes; all nodes with the boundary fixed by a mask) and with masks.
- `λmax_lanczos!(…; M)` matches the largest eigenvalue of `M⁻¹A`; a warm restart from its Ritz vector (k = 5,
  `bound = :sharp`) does not underestimate it. The λmin Rayleigh quotient of an eigenvector returns its eigenvalue.
- A weak inclusion (η = 1e-6, γ/η ≈ 1e7), against a direct solve: vertex patches converge everywhere (error below
  1e-6 inside the inclusion at a residual of 1e-10), Jacobi does not converge inside the inclusion (at least 100 times
  worse), and patches take fewer iterations. λ-based damping converges too.
- The JLArrays code paths against the CPU in Float32 and Float64 (blocks, solve, DR update, λmax), no allocation and
  type stability.

On the visco-elasto-plastic shear-band operator (frozen plastic state, 62 × 31, before and with 502 plastic cells),
the probed patch preconditioner equals the one from the dense Jacobian to 5e-6. On one visco-elastic step
(248 × 124, ten inclusions, η = 1e-6 inside the weak ones), against a direct solve, the velocity error inside the weak
inclusions, relative to the solution norm:

| | residual 1e-6 | residual 1e-8 |
|---|---|---|
| Jacobi | 6.0e-3 | 6.0e-3 |
| vertex patches | 2.9e-4 | 7.3e-6 |

Shear bands, 50 steps, AR-DR (restart test every 5 iterations), λmax by Lanczos, ϵ = 1e-5; DR iterations, Jacobi →
vertex patches (the first run of each series includes compilation and is left out of the speed-ups):

| | cells | one inclusion | one inclusion, linear extrapolation | ten inclusions | ten inclusions, linear extrapolation |
|---|---|---|---|---|---|
| Metal, Float32 | 496 × 248 | 29 860 → 20 460 | 19 480 → 13 720 (1.36×) | 37 060 → 22 720 (1.45×) | 34 060 → 23 580 (1.37×) |
| Metal, Float32 | 992 × 496 | 39 820 → 28 360 | 46 880 → 26 740 (1.94×) | 51 820 → 37 920 (1.22×) | 65 320 → 46 760 (1.28×) |
| CPU, Float64 | 496 × 248 | 25 460 → 17 900 | 15 780 → 11 240 (1.19×) | 27 620 → 19 900 (1.16×) | 27 360 → 19 680 (1.15×) |

The Jacobi times varied by up to 25 % between repeated runs on the same machine, so the speed-ups are indicative; the
iteration counts are reproducible. In Float32 at the finer grid, linear extrapolation costs iterations with ten
inclusions for both preconditioners; in Float64 it does not. The band
patterns of the two solvers agree; inside the weak inclusions they differ, where at ϵ = 1e-5 neither has converged the
divergence-free modes and Jacobi stays near its initial guess.

## Star patches in 3D (edge and vertex)

`test/test_patches3d.jl` (edge stars) and `test/test_patches_vertex3d.jl` (vertex stars), on a 3D Stokes test problem
(free slip, spherical inclusion, penalty γ):

- The solve and the DR update equal a dense additive Schwarz over the edge sets (4 faces) or the vertex stars (12
  faces), built from the dense Jacobian with its own indexing (doubled grid coordinates), to round-off, for both
  layouts, with masks, and (vertex stars) on a grid one cell wide.
- `λmax_lanczos!(…; M)` matches the largest eigenvalue of `M⁻¹A` (≈ 11.7 for edge stars, ≈ 8 for vertex stars on
  6³); a warm restart (k = 5, `:sharp`) from a cold run with k = 30 does not underestimate it. The λmin Rayleigh
  quotient of an eigenvector returns its eigenvalue.
- A void inclusion (η = 1e-6, γ/η ≈ 3e7, 10³), against a direct solve: both converge everywhere (error below 1e-6),
  Jacobi does not converge inside the inclusion (at least 100 times worse); vertex stars take fewer iterations than
  edge stars.
- JLArrays against the CPU in Float32 and Float64; no allocation and type stability.

γ sweep, 32³, inclusion of radius 0.2 in η = 1, pure shear, AR-DR (restart test every iteration), λmax by Lanczos
(k = 40). DR iterations, Jacobi / edge stars / vertex stars, for one penalised momentum solve (P = 0, residual 1e-8),
and for the incompressible Powell-Hestenes solve (`:balanced`, σ = 0.3, tolerance 1e-8; PH passes in parentheses):

| γ/η̄ | inclusion η | linear | Powell-Hestenes |
|---|---|---|---|
| 2.5 | 1e2 | 430 / 300 / 240 | 1 360 (96) / 1 250 (96) / 1 090 (95) |
| 60 | 1e2 | 1 410 / 1 020 / 460 | 1 710 (12) / 900 (11) / 680 (13) |
| 1e3 | 1e2 | 5 550 / 1 210 / 680 | 4 230 (9) / 1 480 (11) / 890 (10) |
| 1e5 | 1e2 | 16 070 / 560 / 320 | 22 580 (6) / 790 (6) / 590 (5) |
| 2.5 | 1e-3 | 850 / 240 / 210 | 1 200 (15) / 450 (16) / 350 (16) |
| 60 | 1e-3 | 2 710 / 520 / 410 | 3 340 (11) / 680 (9) / 520 (8) |
| 1e3 | 1e-3 | 3 550 / 1 120 / 720 | 7 640 (8) / 1 260 (6) / 830 (6) |
| 1e5 | 1e-3 | 9 220 / 650 / 370 | 14 010 (4) / 770 (4) / 540 (4) |

Jacobi's iteration count grows with γ; with star patches it stays nearly constant over five decades of γ (240–1 500
for edge stars, 210–1 090 for vertex stars).

Wall time of the same linear solve (setup excluded: probing, factorisation and Lanczos take 0.05–0.25 s), Jacobi /
edge stars / vertex stars, in seconds. Metal: Apple GPU, Float32, 64³, residual 1e-6. CPU: one thread, Float64, 32³,
residual 1e-8:

| γ/η̄ | inclusion η | Metal, 64³ | CPU, 32³ |
|---|---|---|---|
| 60 | 1e2 | 1.65 / 1.20 / 1.07 | 0.51 / 0.54 / 0.48 |
| 1e3 | 1e2 | 4.15 / 1.98 / 1.83 | 1.99 / 0.64 / 0.71 |
| 60 | 1e-3 | 0.90 / 0.76 / 0.72 | 0.97 / 0.27 / 0.43 |
| 1e3 | 1e-3 | 2.00 / 1.52 / 1.31 | 1.27 / 0.59 / 0.75 |
| time per iteration | | 1.0–1.1 / 1.2–1.3 / 1.4–1.6 ms | 0.36 / 0.53 / 1.05 ms |

On Metal the vertex stars are the fastest in these cases; on the CPU the edge stars, except where Jacobi is weakest
relative to them (strong inclusion, moderate γ). Metal timings vary by up to a factor 2 between runs (a disturbed
run was discarded); the iteration counts are reproducible. The blocks of each workspace are stored in one array
(slot first on the CPU, last on GPUs): with one array per block entry, the vertex-star update was 9–10 times slower on
both backends, the edge-star update 1.6–1.9 times, and the 2D vertex-patch update 1.5 (CPU) to 2.9 (Metal) times.

## GPU code paths

`test/test_gpu_jlarrays.jl` runs the GPU code paths with [JLArrays](https://github.com/JuliaGPU/GPUArrays.jl), the
reference GPU array type that runs on the CPU, with scalar indexing forbidden. It runs in Float32 and Float64, with a
KernelAbstractions residual (2D Poisson, masked) and with the broadcast Stokes residual on device views. Results
match the CPU ones.

On a GPU (Apple M4 Max, Metal, Float32), the 2D Stokes prototype (penalty, inclusion 100; broadcast residual on device
views) gives the same iteration counts and residuals as the CPU in Float32. Time per DR iteration (ms, 200 iterations;
CPU: one core, Float64):

| | 256² | 512² | 1024² | 2048² |
|---|---|---|---|---|
| Jacobi, CPU / Metal | 0.42 / 0.37 | 1.7 / 0.59 | 7.0 / 1.15 | 28 / 4.2 |
| BPX, CPU / Metal | 1.2 / 2.1 | 4.9 / 3.3 | 20 / 4.7 | 78 / 10.5 |
| V-cycle, CPU / Metal | 4.5 / 7.2 | 18 / 10 | 74 / 19 | 296 / 57 |

With the Float64 iteration counts to ‖R‖/‖R(0)‖ < 10⁻⁴ (Jacobi 2630 / 5090 / 10170 at 128² / 256² / 512²; BPX
280–350, V-cycle 100–150 from 128² to 1024²), BPX on Metal reaches it in about 1.6 s at 1024² (Jacobi on Metal: about
23 s, ∝ n). Below 256² the GPU is limited by kernel launches (BPX: about 6 launches per level and application). Float32
limits the attainable relative residual of a second-order discretisation to about eps·n² (10⁻³ at 256², 10⁻² at 2048²),
whatever the preconditioner: Jacobi and BPX stagnate there on Metal and on the CPU in Float32 alike.

The estimators were also checked on a real GPU (Apple, Metal, Float32): 3D SBP-SAT Stokes residuals on curvilinear
meshes (collocated and staggered, up to 64³ cells, three velocity fields of different sizes, masks), passed unchanged.
The probed diagonal and Gershgorin bounds matched an independent implementation exactly, and the Lanczos estimates
agreed to 0.1 %. For these operators, `period = 3` gives the exact diagonal in 83 residual evaluations, whereas the
row sums need 1031 (`period = 7`), and the Gershgorin bound is 1.5–3.3 times λmax.

[`extrapolate!`](@ref) was checked on the same GPU (Apple M4 Max, Metal, Float32, private storage so that scalar
indexing is impossible): exact linear and quadratic guesses on two fields of different sizes, variable time steps,
views of a ghost-padded array with a mask (ghost and fixed entries untouched), [`restore_previous!`](@ref). One call
with `p = 2` on two 2048 × 2048 fields takes 0.40 ms (16 bytes per entry, about 330 GB/s).
