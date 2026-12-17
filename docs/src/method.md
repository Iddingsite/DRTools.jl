# Method

In this section, `A` is the Jacobian of the residual, `D = diag(A)` and `P = |D|` is the Jacobi preconditioner (`pc.P` in
the code; `P` never denotes a pressure here). A DR
scheme iterates on the preconditioned system. Its stability limit is `Δτ < 2/√λmax(P⁻¹A)`, and its optimal damping
depends on `λmin(P⁻¹A)`. `P⁻¹A` is similar to the symmetric `P^{-1/2} A P^{-1/2}` when `A` is symmetric, so its
eigenvalues are real. `D⁻¹A` is the same operator for `R = A x - b` and `R = b - A x`.

## Colour probing

For an affine residual, `A e = (R(x₀ + h e) - R(x₀))/h` exactly, for any state `x₀` and step `h`. Let `e_c` be the
sum of the unit vectors of colour `c` (every `period`-th unknown in each direction, one component at a time). Then
`A e_c` contains, in row `i`, the sum of `A_ij` over the unknowns `j` of colour `c`:

- if `i` has colour `c` and no other unknown of colour `c` lies in its stencil, `(A e_c)_i = A_ii`. This holds for
  `period ≥ w + 1`;
- if no two unknowns of colour `c` lie in the stencil of row `i`, `|(A e_c)_i|` is one entry `|A_ij|`. Summing over
  the colours gives `G_i = Σ_j |A_ij|` for `period ≥ 2w + 1`.

The colouring is a structured, distance-1 (diagonal) or distance-2 (row sums) colouring of the grid. Its cost depends
only on the stencil, not on the grid size: `period^d` evaluations per field.

## Gershgorin bound

All eigenvalues of `P⁻¹A` lie in the union of the Gershgorin discs of its rows, centred at `A_ii/|A_ii| = ±1` with
radii `Σ_{j≠i} |A_ij|/|A_ii|`. Hence

```math
\lambda_{\max}(P^{-1}A) \le \max_i \frac{\sum_j |A_{ij}|}{|A_{ii}|}.
```

This bound holds for non-symmetric operators as well. It is sharp (up to `O(h²)`) for diagonally dominant stencils
with zero row sums, such as Laplacians with constant or variable coefficients, where it equals 2. It is loose for
strongly coupled systems: 3–4 for staggered Stokes with a penalty term, about 3× λmax for the collocated SBP-SAT
Stokes operator.

## Lanczos

`λmax_lanczos` runs `k` Lanczos steps on `B = s P^{-1/2} A P^{-1/2}` (`s` makes `B` positive). Products with `A` are
matrix-free: `A v = (R(x₀ + h v) - R(x₀))/h`, one residual evaluation per step. The tridiagonal matrix `T_k`
(coefficients `α_j`, `β_j`) is solved on the host. Its largest eigenvalue, the Ritz value `θ`, increases towards
λmax and is a lower bound. Two upper estimates are returned:

- `bound_safe = θ + |β_k|`: the norm of the remainder of the Krylov factorisation. It is an upper bound in practice
  (Zhou & Li, 2011) and the safe choice after a cold start.
- `bound_sharp = θ + |β_k z_k| = θ + ‖B u - θ u‖`, with `z_k` the last entry of the eigenvector of `T_k` and `u` the
  Ritz vector. Some eigenvalue lies within this distance of `θ`. It bounds λmax once `θ` has converged to it, for
  example after a warm restart from the previous Ritz vector (`v0 = l.u`).

Lanczos converges fastest when the top of the spectrum is well separated. For Laplacians, the gap at the top is
`O(h²)`, and `k = 20` gives `θ` within 0.1–0.5 % of λmax. Ghost copies of converged Ritz values appear in long runs
without reorthogonalisation. They do not affect `θ`; `reorthogonalize = true` removes them, at the cost of storing
the Lanczos vectors. With `k` equal to the number of unknowns and reorthogonalisation, Lanczos returns the full
spectrum, so `θmin` also equals λmin.

The extreme eigenvalues of the tridiagonal matrix are computed by Sturm-sequence bisection, to machine precision.
The eigenvector of the largest, needed for `bound_sharp` and the Ritz vector, comes from three steps of inverse
iteration on `σI - T_k`, with `σ` just above `θ`. That matrix is positive definite, so its LDLᵀ factorisation is
stable without pivoting. Both run on preallocated vectors, without allocation.

The start vector is a reproducible pseudo-random vector. It comes from a counter-based hash of the grid index, so it
can be generated on any device without a host transfer.

## λmin and AR-DR

The damped scheme `∂u∂τ ← β ∂u∂τ - s P⁻¹R`, `u ← u + α ∂u∂τ` (GMD 2026, Eqs. 16-17) needs λmax for the pseudo-time
step and λmin for the damping. λmin comes from the Rayleigh quotient of the last increment `Δu = α ∂u∂τ` (Eq. 21):

    λmin ≈ |Δuᵀ(R - R0)| / (Δuᵀ P Δu) = |∂u∂τᵀ(R - R0)| / (α ∂u∂τᵀ P ∂u∂τ),

since `R - R0 = s A Δu`. Late in the iterations the increment is dominated by the slowest mode, and the quotient
converges to λmin from above. It is evaluated after the residual and before the update of `∂u∂τ`, which then still
holds the increment's direction.

AR-DR (adaptive-restart dynamic relaxation) replaces the damping by the momentum ramp `β_k = (k-1)/(k+2)`, `k` the
number of iterations since the last restart, with the step `α_k = Δτ²(1 + β_k)/2` at the stability limit for this
momentum. The iteration restarts (`k = 1`, `β = 0`) when the momentum no longer points along the descent direction,
`-s Rᵀ ∂u∂τ < 0` (O'Donoghue and Candès, 2015). It needs λmax only.

## FSAI preconditioner

FSAI (Kolotilina and Yeremin, 1993) approximates `A⁻¹` by `GᵀG`, `G` lower triangular on a sparsity pattern, row `i`
determined by the local system `A[P_i, P_i] y = e_i` on its pattern `P_i`, `G[i, P_i] = yᵀ/√y_i`. It minimises the
Kaporin condition number of `G A Gᵀ` over the pattern, and `GᵀG` is symmetric positive definite for any symmetric
positive definite `A`. Applying it takes two products with sparse triangular matrices, fully parallel, unlike
incomplete Cholesky (triangular solves).

On the same-field pattern `P_i = {i, i - e_1, ..., i - e_N}` (the lower neighbour in each direction, within the
field of `i`), the lower neighbours of `i` are not coupled to each other when the field couples to itself through a
(2N+1)-point stencil. `A[P_i, P_i]` is then an arrow matrix and

    g_i = 1/√(d_i - Σ_k c_k²/d_k),    g_k = -(c_k/d_k) g_i,

with `d` the diagonal, `c_k = A[i, i - e_k]` and `d_k = d_{i - e_k}`. One colour probing gives `d` and the `c_k`: with
colours of period `p ≥ 2w + 1`, each row sees exactly one perturbed unknown of its field within the stencil, at an
offset `δ` that identifies the entry (`δ = 0`: diagonal, `δ = e_k`: lower neighbour, two or more nonzero components:
a diagonal coupling, whose size is reported). The pivot under the square root is a Schur complement of `A[P_i, P_i]`,
positive for a positive definite `A`.

The DR update stays in the unknowns, `∂u∂τ ← β ∂u∂τ - s GᵀG R`, `u ← u + α ∂u∂τ`. The λmin estimate needs
`Δuᵀ M⁻¹ Δu`, and applying `M⁻¹ = G⁻¹G⁻ᵀ` is a sequential triangular solve. Instead the transformed momentum
`ṽ ← β ṽ - s G R` is updated alongside: `∂u∂τ = Gᵀ ṽ` while `G` is unchanged, so `∂u∂τᵀ M⁻¹ ∂u∂τ = ṽᵀṽ` and

    λmin ≈ |∂u∂τᵀ(R - R0)| / (α ṽᵀṽ).

λmax of `M A` is that of `G A Gᵀ`: Lanczos on the residual `R̃(y) = G R(x₀ + Gᵀ y)`, matrix-free.

## Multilevel preconditioners

With `P_ℓ` the prolongation from level ℓ + 1 to level ℓ (separable linear interpolation, gather form), the restriction
`R_ℓ = P_ℓᵀ / 2ᴺ` makes `R_ℓ A_ℓ P_ℓ ≈ A_ℓ₊₁` for second-order operators in finite-difference form, so the rediscretised
coarse operators stand for the Galerkin ones. With `P̂_ℓ = P_1 ⋯ P_ℓ₋₁`:

    BPX:  M = Σ_ℓ P̂_ℓ D_ℓ⁻¹ R̂_ℓ          (Bramble, Pasciak and Xu, 1990; D_ℓ: the probed diagonal of level ℓ)

symmetric positive definite for any SPD level diagonals, and the symmetric V-cycle: pre-smoothing `z += ω D⁻¹(r - A z)`
(ν times, ω = 1/λmax(D⁻¹A) < 2/λmax: convergent), coarse correction `z += P M_ℓ₊₁ R (r - A z)`, post-smoothing, which is
symmetric positive definite since `R ∝ Pᵀ` and the smoother is symmetric. λmax of `M A` comes from Lanczos in the
A-inner product, in which `M A` is self-adjoint: one application of A and one of M per step, and no `M⁻¹`.

**Robustness in γ.** For `A = A_η + γ Bᵀ B` (B the discrete divergence), subspace correction is robust in γ/η if the
space decomposition decomposes the kernel of `B` stably (Schöberl, 1999; Lee et al., 2007): each divergence-free field
is a sum of divergence-free pieces of the subspaces, with bounded energy. In a multigrid method this asks two things.
The smoother's subspaces must contain local divergence-free fields: the star patches (2D vertex, 3D edge or vertex
stars) do, Jacobi does not. And the prolongation must map divergence-free coarse fields to divergence-free fine
fields. MAC velocities are the degrees of freedom of the lowest-order Raviart–Thomas element, whose spaces are nested:
the natural prolongation is the inclusion, which keeps every face flux (constant across the face) and interpolates
linearly along the normal; the fine divergence in each child cell then equals the coarse one (Arnold et al., 2000).
This is the layout `:cell_constant` across the faces. The linear interpolation across the faces (`:cell`) is not
flux preserving: a divergence-free coarse field gets a divergence of the order of its second differences, which the
penalty amplifies by γ.

**Smoothers.** Star smoothing: `z += ω M⁻¹(r - A z)`, ω = 1/λmax(M⁻¹A), M the additive Schwarz of the star patches
of the level (symmetric, so the V-cycle stays symmetric positive definite). Chebyshev smoothing (Adams et al., 2003):
on `[a, b] = [λmax/m, 1.05 λmax]` (m = `chebyshev_ratio`, 10 by default), with B = D⁻¹ or M⁻¹, θ = (b + a)/2,
δ = (b - a)/2, σ = θ/δ: `z₁ = z₀ + B r₀ / θ`, then `d_k = ρ_k ρ_{k-1} d_{k-1} + (2ρ_k/δ) B r_{k-1}`, `z_k = z_{k-1} + d_k`,
with ρ₀ = 1/σ, ρ_k = 1/(2σ - ρ_{k-1}) and r = r_level - A z: one application of A and one of B per degree, the same
fixed polynomial before and after the coarse correction (symmetric V-cycle). λmin is not needed.

## Vertex and edge patches

For a momentum operator with a grad-div term, `A v = -∇·(2η ε̇'(v)) - ∇(γ ∇·v)`, the divergence-free fields are
near-null modes where `γ ≫ η`: their Rayleigh quotient scales with `η`, the others with `γ`. A preconditioner is robust
in `γ/η` only if its local blocks contain the local divergence-free fields (Schöberl, 1999; Farrell et al., 2019).
Point and single-field line relaxations do not; on a staggered grid the smallest divergence-free field is the
circulation of the two Vx and two Vy around a grid vertex (the discrete curl of a vertex stream function), and the
vertex patches are additive Schwarz on these sets:

    M⁻¹ = Σ_c P_cᵀ (P_c A P_cᵀ)⁻¹ P_c,

`P_c` the restriction to the four velocities of vertex `c`. The patches overlap (each velocity in two of them), so
λmax(M⁻¹A) ≈ 4. MAC velocities are the degrees of freedom of the lowest-order Raviart–Thomas element on rectangles,
and these sets are the stars of the grid vertices: this is the vertex-star (Arnold–Falk–Winther) relaxation used as a
smoother in multigrid for grad-div and augmented-Lagrangian problems (Arnold et al., 2000), applied here as the
preconditioner of a DR scheme (additive Schwarz, Xu, 1992).

**Probing.** The blocks need, for each velocity, its diagonal, its coupling to the same field's neighbour across the
vertex (Vx above and below, Vy left and right) and its couplings to the four velocities of the other field around it.
With stencils of half-width 1, colours of period 2 along a field's own direction and 3 across identify each of these
entries: two Vx two cells apart along x are never in one patch, and a Vy row couples to two consecutive Vx columns
only. For each colour the kernel runs on the two strided sets of vertices that hold a perturbed member. Off-diagonal
entries are the mean of `A_kl` and `A_lk`.

**Factorisation.** Each block, scaled to a unit diagonal, is factored as `L D Lᵀ` (a modified Cholesky
factorisation) and inverted as `L⁻ᵀ D'⁻¹ L⁻¹`: the exact inverse when every pivot is at least `τ = 16 eps`. The
relative eigenvalue of a block's divergence-free direction is about `η/γ`; below the precision, rounding alone gives
its pivot either sign. A pivot in `[-√eps, τ)` is set to `τ` and its direction decoupled from the later ones (its
column of `L` set to zero): without this, the large factors that follow a tiny pivot compound through the remaining
pivots (inverses up to 1e218, or Inf in Float32, for 12×12 blocks). A pivot below `-√eps` means the block is not
positive definite: the factorisation returns NaN and the construction stops with an `ArgumentError`.

**Application.** `z = M⁻¹ r` at a velocity is the sum of its rows of the inverse blocks of its two vertices, applied to
the vertices' residuals: one kernel per field on GPUs, no write conflicts. On the CPU, each vertex is solved once and
the values are gathered.

**Spectrum.** λmax: Lanczos on `K = A M⁻¹`, which has the spectrum of `M⁻¹A` and is self-adjoint in the `M⁻¹` inner
product. With `q_j` orthonormal in that inner product and `z_j = M⁻¹ q_j`, `α_j = z_jᵀ A z_j` (one residual
evaluation), `w = A z_j - α_j q_j - β_{j-1} q_{j-1}` and `β_j = (wᵀ M⁻¹ w)^½`: the norms involve no finite
difference. `A z_j` is evaluated with a perturbation scaled to unit maximum, so that a large forcing in `R(x₀)` does not
cancel it in Float32. λmin (λ-based damping): the Rayleigh quotient of `M⁻¹A` in the `A` inner product,

    λmin ≈ (R - R0)ᵀ M⁻¹ (R - R0) / (α |∂u∂τᵀ(R - R0)|),

one application of `M⁻¹`.

**3D: edge patches.** In 3D the discrete divergence-free fields are the curls of a vector potential `ψ` on the grid
edges (`∇·∇× = 0` holds exactly on the staggered grid), and the curl of `ψ_z = 1` on one z-edge is non-zero on the four
faces that share it: Vx on the x-faces above and below the edge, Vy on the y-faces left and right of it, circulating in
the plane normal to the edge. Every discrete divergence-free field is a sum of these, so additive Schwarz on the edge
sets satisfies the same kernel decomposition as the 2D vertex patches:

    M⁻¹ = Σ_e P_eᵀ (P_e A P_eᵀ)⁻¹ P_e,

over the edges along x, y and z (three families: (Vy, Vz), (Vx, Vz), (Vx, Vy)). An edge patch is a 2D vertex patch of
the plane normal to the edge, so probing (period 2 along a field's direction and 3 across, now in three directions),
factorisation and application carry over; each velocity sums the rows of the four edges it belongs to (two per
family it is in). The patches overlap more than in 2D and λmax(M⁻¹A) ≈ 12. The vertex stars of Arnold et al. (2000)
in 3D (`center = :vertex`) are the 12 faces around a grid vertex: they contain the six edge circulations at the
vertex and are also robust. The same probing applies (the members of a star and the rows they couple to are within
one cell of the vertex); each 12×12 block is factored by the same clamped-pivot `L D Lᵀ`, written for any block size,
which keeps uncoupled (missing) members uncoupled with exact zeros. The application has two passes on every backend:
one thread per vertex multiplies its inverse block by its 12 residuals, then each velocity sums its slots of its four
vertices. λmax(M⁻¹A) ≈ 8–10.

## Initial guesses from past solutions

In a time loop, the solution of step `k` is close to those of the previous steps. As in the predictor of implicit
ODE solvers (BDF; Hairer and Wanner, 1996), the polynomial through the last `p` solutions,
evaluated at the new time, is a better starting point than the previous solution alone. With equally spaced steps
it is a fixed combination, `ŷ_k = Σᵢ ωᵢ y_{k-i}`, with `ωᵢ = (-1)^(i-1) C(p, i)` the Lagrange basis polynomials at the
new time: `2y_{k-1} - y_{k-2}` for `p = 2` (the predictor of backward Euler, BDF1), `3y_{k-1} - 3y_{k-2} + y_{k-3}` for
`p = 3` (the predictor of BDF2). With variable steps the weights follow from the actual times; for `p = 2`,
`ŷ = y_{k-1} + r (y_{k-1} - y_{k-2})`, `r = Δt_k/Δt_{k-1}`.

For a smooth trajectory the error of the guess is `O(Δtᵖ)` instead of `O(Δt)`, but the errors of the past solutions,
each converged only to the tolerance, are amplified by `Σ|ωᵢ|` (`2ᵖ - 1` with equal steps, `1 + 2r` for `p = 2`):
low orders, and a bound `rmax` on the step ratio (a safeguard of the extrapolation itself; implicit ODE solvers
limit the step ratio for step-size control, CVODE to 10). A time
scheme of first order (backward Euler, as in most geodynamic codes) needs no more than the linear predictor; a
second-order scheme (BDF2, Crank-Nicolson) takes the quadratic one, as in BDF codes, where the predictor of order
`q` uses `q + 1` solutions.

The discretized equations of geodynamic models are differential-algebraic (DAE) rather than ODEs: in a
visco-elastic model the time derivative is carried by the stresses, while velocity and pressure satisfy algebraic
equations (momentum balance, and incompressibility, of which the pressure is the multiplier, as in the incompressible
Navier-Stokes equations, a DAE of index 2); a viscous Stokes problem re-solved after each thermal step is purely
algebraic, with data that change in time. BDF codes for DAEs predict all components in the same way, algebraic ones
included (Hairer and Wanner, 1996, Ch. VI–VII): the extrapolation applies to the
velocity and the pressure as well.

[`extrapolate!`](@ref) forms the guess in place, in one pass that also stores the previous solution: `p - 1` extra
copies of the fields, no reduction.

## Stopping criteria

For a linear problem `A x = b` the error `e = x - x*` and the residual satisfy `R = s A e`. Two facts set the stopping
test:

- **Norm.** For a residual in strong form (FD, values per unknown), the entries of `R` have the units of the equation
  and do not depend on the grid, but `‖R‖₂` grows as `√N`. The RMS norm `‖R‖/√N` is the discrete `L²` norm (up to
  the domain measure) and is resolution independent.
- **Scale.** Late in the iterations the error is dominated by the slowest mode, smooth on the scale of the domain:
  `A e ≈ λ₁ e` with `λ₁ ~ kc/Lc²` (diffusion) or `ηc/Lc²` (momentum). Hence `rms(e)/uc ≈ rms(R) Lc²/(kc uc)` for
  diffusion, `rms(e)/Vc ≈ rms(R) Lc/σc` for momentum (`σc = ηc Vc/Lc`): the absolute measure with the characteristic
  scale of the domain is an estimate of the relative error of the solution. The grid spacing would correspond to
  the fastest modes, which are damped first; it is not the scale of the remaining error.

The same argument with the preconditioned operator, whose smallest eigenvalue λmin is tracked by the Rayleigh
quotient of λ-based damping, gives an estimate that needs no characteristic scale:

    e ≈ D⁻¹R / λmin,    rel. error ≈ rms(D⁻¹R) / (λmin rms(x)).

Since λmin is approached from above and the residual still holds faster modes, the estimate is conservative (in the
tests, the true error is 1 to 15 times smaller than the estimate).

Without λmin (AR-DR, whose Rayleigh quotients are not usable: the increments mix many modes, the quotient
overestimates λmin by two to three orders of magnitude), the rate of convergence gives the estimate. If the error
decreases by a factor `ρ` per window of iterations, `e_k = ρ e_{k-m}`, the increment over the window is
`x_k - x_{k-m} = e_k - e_{k-m} = -(1 - ρ)/ρ · e_k`, hence

    e_k ≈ (x_k - x_{k-m}) ρ/(1 - ρ),    ρ ≈ ‖R_k‖/‖R_{k-m}‖,

the sum of the remaining increments (geometric series). It needs no spectrum and no scale, and applies to any
linearly converging iteration. The window must be long enough for `ρ` to be the asymptotic rate (several AR-DR
restarts); as `ρ → 1` (fine grids), `1/(1 - ρ)` amplifies the noise of `ρ`.

## References

- J. H. Bramble, J. E. Pasciak, J. Xu (1990), Parallel multilevel preconditioners, *Math. Comp.* 55, 1–22.

- L. Yu. Kolotilina, A. Yu. Yeremin (1993), Factorized sparse approximate inverse preconditionings I. Theory,
  *SIAM J. Matrix Anal. Appl.* 14, 45–58.
- J. Schöberl (1999), Multigrid methods for a parameter dependent problem in primal variables, *Numer. Math.* 84,
  97–119.
- Y.-J. Lee, J. Wu, J. Xu, L. Zikatanov (2007), Robust subspace correction methods for nearly singular systems,
  *Math. Models Methods Appl. Sci.* 17, 1937–1963.
- M. Benzi, M. A. Olshanskii (2006), An augmented Lagrangian-based approach to the Oseen problem, *SIAM J. Sci.
  Comput.* 28, 2095–2113.
- Y.-h. Shih, G. Stadler, F. Wechsung (2023), Robust multigrid techniques for augmented Lagrangian preconditioning of
  incompressible Stokes equations with extreme viscosity variations, *SIAM J. Sci. Comput.* 45, S27–S53.
- M. Adams, M. Brezina, J. Hu, R. Tuminaro (2003), Parallel multigrid smoothing: polynomial versus Gauss–Seidel,
  *J. Comput. Phys.* 188, 593–610.
- D. N. Arnold, R. S. Falk, R. Winther (2000), Multigrid in H(div) and H(curl), *Numer. Math.* 85, 197–217.
- J. Xu (1992), Iterative methods by space decomposition and subspace correction, *SIAM Review* 34, 581–613.
- P. E. Farrell, L. Mitchell, F. Wechsung (2019), An augmented Lagrangian preconditioner for the 3D stationary
  incompressible Navier–Stokes equations at high Reynolds number, *SIAM J. Sci. Comput.* 41, A3073–A3096.
- Y. Zhou, R.-C. Li (2011), Bounding the spectrum of large Hermitian matrices, *Linear Algebra Appl.* 435, 480–493.
- T. F. Coleman, J. J. Moré (1983), Estimation of sparse Jacobian matrices and graph coloring problems,
  *SIAM J. Numer. Anal.* 20, 187–209.
- B. O'Donoghue, E. Candès (2015), Adaptive restart for accelerated gradient schemes, *Found. Comput. Math.* 15,
  715–732.
- Dynamic relaxation with automatic parameters: [GMD 19, 5343 (2026)](https://gmd.copernicus.org/articles/19/5343/2026/).
- E. Hairer, G. Wanner (1996), *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic
  Problems*, 2nd ed., Springer (BDF methods, predictor, variable step sizes; DAEs, Ch. VI–VII).
