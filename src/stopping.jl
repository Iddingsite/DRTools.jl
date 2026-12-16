# Stopping criteria: relative and absolute residual measures, error estimates, combined per field.

const STOP_MEASURES = (:rel, :abs, :est, :rate)

"""
    sc = StoppingCriterion(; rtol=1e-6, atol=rtol, measures=(:rel, :abs), scale=1.0, window=10)

Stopping test of an iterative solve, from the residual `R` (an array or a tuple of arrays, one per field). For each
field `i`, the selected measures are:

- `:rel`: relative residual `‖Rᵢ‖ / ‖Rᵢ⁰‖`, with the reference `‖Rᵢ⁰‖` from [`set_reference!`](@ref) (by default:
  the first residual checked).
- `:abs`: absolute residual `rms(Rᵢ) / sᵢ`. The RMS norm (`‖Rᵢ‖/√Nᵢ`, `Nᵢ` unknowns) does not grow with the
  resolution. `sᵢ = scale` (a number, or a tuple with one value per field) is a characteristic magnitude of the
  equation, built on the size of the domain, not on the grid spacing: `σc/Lc` for a momentum balance (characteristic
  stress over the domain length), `Vc/Lc` for a continuity equation, `kc uc/Lc²` for a diffusion equation. With
  `scale = 1` this is the plain RMS, consistent only if the equations are non-dimensionalised by these scales.
- `:est`: estimate of the relative error of the solution, `rms(D⁻¹Rᵢ) / (λmin rms(xᵢ))`, where `D` is the
  preconditioner and `λmin` the smallest eigenvalue of `D⁻¹A`. Near convergence the error is dominated by the
  slowest mode, so `e ≈ D⁻¹R/λmin`. No scale is needed, but it requires `x`, `P` and `λmin` (e.g. `dr.λmin` of
  [`DRParams`](@ref)) in [`residual_error!`](@ref), and the λmin of a single linear(ised) solve: it is `Inf` (not
  used) while `λmin` is not estimated (AR-DR, or before the first estimate).
- `:rate`: estimate of the relative error of the solution from the observed convergence rate, with no λmin and no
  scale: over a window of `window` checks (calls of [`residual_error!`](@ref)), `ρ = ‖Rᵢ‖/‖Rᵢ‖_old` and

      rate = rms(xᵢ - xᵢ_old) ρ/(1 - ρ) / rms(xᵢ),

  the remaining error of a linearly converging iteration (geometric series of the increments), with AR-DR as with
  λ-based damping. It requires `x`, is updated at the end of each window
  and keeps its value in between, and is `Inf` (not used) during the first window and when the residual does not
  decrease (`ρ ≥ 1`). [`reset_reference!`](@ref) and [`reset_window!`](@ref) restart the window (after an update
  that changes the problem: a Powell-Hestenes or Picard update). Cost: one copy of `x`. Combine it with `:rel` or
  `:abs` (e.g. `measures = (:rel, :rate)`): once the residual stagnates at round-off, `ρ ≥ 1` and `:rate` alone
  never stops the solve. Meant for single linear(ised) solves: across Powell-Hestenes updates or changes of a
  plastic state, the observed rate is faster than that of the remaining error and the solve can stop early.

Tolerances: `rtol` for the residual reduction `:rel`, `atol` for `:abs`, `:est` and `:rate` (estimates of the relative
error of the solution). A tolerance of `0` switches its measures off (never met). Each measure is divided by its tolerance,
and the error is the maximum over the fields of the minimum over the measures,

    err = maxᵢ minₘ mᵢ/tolₘ,     converged when err ≤ 1,

so the default `(:rel, :abs)` is met by a field when `‖Rᵢ‖ ≤ rtol ‖Rᵢ⁰‖` or `rms(Rᵢ)/sᵢ ≤ atol` (as
`‖R‖ ≤ max(rtol ‖R⁰‖, atol)` in PETSc): the relative test serves when the residual is large (the absolute measure
has an arbitrary scale), the absolute test when the reference is small (a good initial guess, a nearly converged
state).

!!! warning "The relative measure depends on where the initial residual sits"
    The test stops at the first measure met, so it is only as strict as `:rel`. When the initial residual is
    concentrated in a few cells (boundary values applied to a zero guess, a localised forcing), `‖R⁰‖` is dominated
    by these cells and `‖R‖/‖R⁰‖ ≤ rtol` is met long before the solution has converged, increasingly so with
    resolution (1D Poisson, 1600 cells: relative error 1e-2 of the solution for `rtol = 1e-6`). For such problems,
    lower `rtol`, or use `measures = :abs` with a characteristic `scale`, or take the reference at a previous
    solution (time steps, outer iterations).

Values after [`residual_error!`](@ref): `sc.err` (relative to the tolerances), `sc.converged`, and per field
`sc.rel`, `sc.abs`, `sc.est`, `sc.rate` (vectors, `Inf` for unselected measures).
"""
mutable struct StoppingCriterion
    rtol::Float64
    atol::Float64
    measures::Tuple{Vararg{Symbol}}
    scale::Union{Float64,Vector{Float64}}
    ref::Vector{Float64}        # reference norms ‖Rᵢ⁰‖ (empty: not set)
    rel::Vector{Float64}
    abs::Vector{Float64}
    est::Vector{Float64}
    rate::Vector{Float64}
    window::Int                 # :rate: checks per window
    nchk::Int                   # checks since the start of the window
    xold::Vector{Any}           # :rate: unknowns at the start of the window (empty: no window)
    nRold::Vector{Float64}      # :rate: residual norms at the start of the window
    err::Float64
    converged::Bool
end
function StoppingCriterion(; rtol=1e-6, atol=rtol, measures=(:rel, :abs), scale=1.0, window=10)
    (rtol >= 0 && atol >= 0) || throw(ArgumentError("rtol = $rtol, atol = $atol: tolerances ≥ 0"))
    ms = measures isa Symbol ? (measures,) : Tuple(measures)
    isempty(ms) && throw(ArgumentError("measures: at least one of $STOP_MEASURES"))
    all(in(STOP_MEASURES), ms) || throw(ArgumentError("measures = $ms: a subset of $STOP_MEASURES"))
    sc = scale isa Number ? Float64(scale) : Float64.(collect(scale))
    all(>(0), sc) || throw(ArgumentError("scale = $scale: scale > 0"))
    any(m -> (m == :rel ? rtol : atol) > 0, ms) ||
        throw(ArgumentError("rtol = $rtol, atol = $atol: all selected measures switched off"))
    window >= 1 || throw(ArgumentError("window = $window: window ≥ 1"))
    return StoppingCriterion(Float64(rtol), Float64(atol), ms, sc, Float64[], Float64[], Float64[], Float64[],
                             Float64[], Int(window), 0, Any[], Float64[], Inf, false)
end

nfields_check(sc::StoppingCriterion, n) =
    sc.scale isa Vector && length(sc.scale) != n &&
    throw(ArgumentError("scale has $(length(sc.scale)) values for $n fields"))
tolratio(m, tol) = m == 0 ? 0.0 : m / tol            # tol = 0: Inf (measure switched off)
fieldscale(sc::StoppingCriterion, i) = sc.scale isa Float64 ? sc.scale : sc.scale[i]

"""
    set_reference!(sc::StoppingCriterion, R; mask=nothing)
    set_reference!(sc::StoppingCriterion, norms)

Reference of the relative measure: the norms `‖Rᵢ‖` of the residual `R` (array or tuple of arrays), or given norms
(a number or a tuple, one per field), e.g. the norm of a residual without the Powell-Hestenes term, or the residual at
the previous solution of a time step (independent of the initial guess, see [`Extrapolation`](@ref)).
"""
function set_reference!(sc::StoppingCriterion, R::Union{AbstractArray,Tuple{Vararg{AbstractArray}}}; mask=nothing)
    Rs = comps(R); ms = masks(mask, Rs)
    nfields_check(sc, length(Rs))
    sc.ref = collect(Float64, map((m, c) -> sqrt(_mapsum(abs2, m, c)), ms, Rs))
    return sc
end
function set_reference!(sc::StoppingCriterion, norms::Union{Real,Tuple{Vararg{Real}}})
    sc.ref = collect(Float64, norms isa Real ? (norms,) : norms)
    nfields_check(sc, length(sc.ref))
    return sc
end

"""
    reset_reference!(sc::StoppingCriterion)

Forget the reference of the relative measure: the next [`residual_error!`](@ref) sets it from its residual (e.g. at
each time step or outer iteration). Also restarts the window of `:rate` ([`reset_window!`](@ref)).
"""
reset_reference!(sc::StoppingCriterion) = (empty!(sc.ref); reset_window!(sc); sc.err = Inf; sc.converged = false; sc)

"""
    reset_window!(sc::StoppingCriterion)

Restart the window of the measure `:rate` (keeps the reference of `:rel`): the next [`residual_error!`](@ref) starts
a new window, and `:rate` is `Inf` until it ends. Call it after an update that changes the problem within a solve,
e.g. a Powell-Hestenes pressure update, where the residual jumps.
"""
reset_window!(sc::StoppingCriterion) = (empty!(sc.xold); empty!(sc.nRold); sc.nchk = 0; fill!(sc.rate, Inf); sc)

"""
    err = residual_error!(sc::StoppingCriterion, R; mask=nothing, x=nothing, P=nothing, λmin=nothing)

Error of the residual `R` (array or tuple of arrays) for the stopping test `sc` (see [`StoppingCriterion`](@ref)):
`maxᵢ minₘ mᵢ/tolₘ` over the fields `i` and the selected measures `m`. Sets `sc.err`, `sc.converged = err ≤ 1` and
the per-field measures. If no reference is set, the norms of `R` become the reference. The measure `:est` needs the
unknowns `x` and the preconditioner `P` (same structure as `R`) and `λmin`; the measure `:rate` needs `x`. `mask`: entries that are not unknowns
(nonzero = unknown) are excluded from norms and counts.
"""
function residual_error!(sc::StoppingCriterion, R; mask=nothing, x=nothing, P=nothing, λmin=nothing)
    Rs = comps(R); ms = masks(mask, Rs); n = length(Rs)
    nfields_check(sc, n)
    nR = collect(Float64, map((m, c) -> sqrt(_mapsum(abs2, m, c)), ms, Rs))
    isempty(sc.ref) && (sc.ref = copy(nR))
    length(sc.ref) == n || throw(ArgumentError("reference has $(length(sc.ref)) norms for $n fields"))
    N  = collect(Float64, map((m, c) -> m === nothing ? length(c) : count(!iszero, m), ms, Rs))
    resize!(sc.rel, n); resize!(sc.abs, n); resize!(sc.est, n)
    fill!(sc.rel, Inf); fill!(sc.abs, Inf); fill!(sc.est, Inf)
    if :rel in sc.measures
        for i in 1:n
            sc.rel[i] = sc.ref[i] > 0 ? nR[i] / sc.ref[i] : (nR[i] == 0 ? 0.0 : Inf)
        end
    end
    if :abs in sc.measures
        for i in 1:n
            sc.abs[i] = nR[i] / sqrt(max(N[i], 1.0)) / fieldscale(sc, i)
        end
    end
    if :rate in sc.measures
        x === nothing && throw(ArgumentError("measure :rate: give x"))
        rate_update!(sc, comps(x), Rs, ms, nR)
    else
        length(sc.rate) == n || (resize!(sc.rate, n); fill!(sc.rate, Inf))
    end
    if :est in sc.measures
        (x === nothing || P === nothing) && throw(ArgumentError("measure :est: give x and P (and λmin)"))
        xs = comps(x); Ps = comps(P)
        check_fields(Rs, xs); check_fields(Rs, Ps)
        if λmin !== nothing && isfinite(λmin) && λmin > 0
            nDR = map((m, r, p) -> sqrt(_mapsum((a, b) -> abs2(a / b), m, r, p)), ms, Rs, Ps)
            nx  = map((m, c) -> sqrt(_mapsum(abs2, m, c)), ms, xs)
            for i in 1:n
                sc.est[i] = nx[i] > 0 ? nDR[i] / (λmin * nx[i]) : Inf
            end
        end
    end
    err = 0.0
    for i in 1:n
        e = Inf
        :rel in sc.measures && (e = min(e, tolratio(sc.rel[i], sc.rtol)))
        :abs in sc.measures && (e = min(e, tolratio(sc.abs[i], sc.atol)))
        :est in sc.measures && (e = min(e, tolratio(sc.est[i], sc.atol)))
        :rate in sc.measures && (e = min(e, tolratio(sc.rate[i], sc.atol)))
        err = max(err, e)
    end
    sc.err = err
    sc.converged = err <= 1
    return err
end

# :rate: at the end of each window, ρ = ‖R‖/‖R_old‖ and rate = rms(x - x_old) ρ/(1 - ρ)/rms(x) per field
function rate_update!(sc::StoppingCriterion, xs, Rs, ms, nR)
    n = length(Rs)
    check_fields(Rs, xs)
    length(sc.rate) == n || (resize!(sc.rate, n); fill!(sc.rate, Inf))
    if isempty(sc.xold) || length(sc.xold) != n
        sc.xold  = Any[copy(c) for c in xs]
        sc.nRold = copy(nR); sc.nchk = 0
        fill!(sc.rate, Inf)
        return sc
    end
    sc.nchk += 1
    sc.nchk < sc.window && return sc
    for i in 1:n
        ρ  = sc.nRold[i] > 0 ? nR[i] / sc.nRold[i] : Inf
        nx = sqrt(_mapsum(abs2, ms[i], xs[i]))
        dx = sqrt(_mapsum((a, b) -> abs2(a - b), ms[i], xs[i], sc.xold[i]))
        sc.rate[i] = nR[i] == 0 ? 0.0 : (ρ < 1 && nx > 0) ? dx * ρ / (1 - ρ) / nx : Inf
        copyto!(sc.xold[i], xs[i])
    end
    sc.nRold = copy(nR); sc.nchk = 0
    return sc
end
