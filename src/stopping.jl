# Stopping criteria: relative and absolute residual measures, combined per field.

const STOP_MEASURES = (:rel, :abs, :est)

"""
    sc = StoppingCriterion(; tol=1e-6, measures=(:rel, :abs), scale=1.0)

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

The error is the maximum over the fields of the minimum over the measures,

    err = maxᵢ minₘ mᵢ,     converged when err ≤ tol,

so the default `(:rel, :abs)` is met by a field when either its relative or its absolute residual is below `tol`:
the relative test serves when the residual is large (the absolute measure has an arbitrary scale), the absolute test
when the reference is small or arbitrary (a good initial guess, a nearly converged state).

Values after [`residual_error!`](@ref): `sc.err`, `sc.converged`, and per field `sc.rel`, `sc.abs`, `sc.est`
(vectors, `Inf` for unselected measures).
"""
mutable struct StoppingCriterion
    tol::Float64
    measures::Tuple{Vararg{Symbol}}
    scale::Union{Float64,Vector{Float64}}
    ref::Vector{Float64}        # reference norms ‖Rᵢ⁰‖ (empty: not set)
    rel::Vector{Float64}
    abs::Vector{Float64}
    est::Vector{Float64}
    err::Float64
    converged::Bool
end
function StoppingCriterion(; tol=1e-6, measures=(:rel, :abs), scale=1.0)
    tol > 0 || throw(ArgumentError("tol = $tol: tol > 0"))
    ms = measures isa Symbol ? (measures,) : Tuple(measures)
    isempty(ms) && throw(ArgumentError("measures: at least one of $STOP_MEASURES"))
    all(in(STOP_MEASURES), ms) || throw(ArgumentError("measures = $ms: a subset of $STOP_MEASURES"))
    sc = scale isa Number ? Float64(scale) : Float64.(collect(scale))
    all(>(0), sc) || throw(ArgumentError("scale = $scale: scale > 0"))
    return StoppingCriterion(Float64(tol), ms, sc, Float64[], Float64[], Float64[], Float64[], Inf, false)
end

nfields_check(sc::StoppingCriterion, n) =
    sc.scale isa Vector && length(sc.scale) != n &&
    throw(ArgumentError("scale has $(length(sc.scale)) values for $n fields"))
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
each time step or outer iteration).
"""
reset_reference!(sc::StoppingCriterion) = (empty!(sc.ref); sc.err = Inf; sc.converged = false; sc)

"""
    err = residual_error!(sc::StoppingCriterion, R; mask=nothing, x=nothing, P=nothing, λmin=nothing)

Error of the residual `R` (array or tuple of arrays) for the stopping test `sc` (see [`StoppingCriterion`](@ref)):
`maxᵢ minₘ mᵢ` over the fields `i` and the selected measures `m`. Sets `sc.err`, `sc.converged = err ≤ sc.tol` and
the per-field measures. If no reference is set, the norms of `R` become the reference. The measure `:est` needs the
unknowns `x` and the preconditioner `P` (same structure as `R`) and `λmin`. `mask`: entries that are not unknowns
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
        :rel in sc.measures && (e = min(e, sc.rel[i]))
        :abs in sc.measures && (e = min(e, sc.abs[i]))
        :est in sc.measures && (e = min(e, sc.est[i]))
        err = max(err, e)
    end
    sc.err = err
    sc.converged = err <= sc.tol
    return err
end
