# Initial guesses across time steps: Lagrange extrapolation of the previous solutions, the predictor of implicit ODE
# solvers (BDF). The guess is formed in place, in one fused pass that also updates the history.

"""
    ω = lagrange_weights(p)

Weights of the extrapolation of `p` equally spaced past solutions by their interpolating polynomial, **newest first**:

    ŷ_k = Σᵢ ωᵢ y_{k-i},   ωᵢ = (-1)^(i-1) binomial(p, i),   i = 1..p   (the Lagrange basis polynomials at t_k)

`p = 1` is the previous solution, `p = 2` the linear extrapolation `2y_{k-1} - y_{k-2}` (the predictor of backward
Euler, BDF1), `p = 3` the quadratic `3y_{k-1} - 3y_{k-2} + y_{k-3}` (the predictor of BDF2). The weights sum to 1;
errors in the past solutions are amplified by `Σ|ωᵢ| = 2ᵖ - 1`.
"""
function lagrange_weights(p::Integer)
    p >= 1 || throw(ArgumentError("p = $p: p ≥ 1"))
    return Float64[(-1)^(i - 1) * binomial(p, i) for i in 1:p]
end

"""
    ex = Extrapolation(y; p=2, rmax=2.0)

Initial guess of each time step by extrapolation of the previous solutions, as the predictor of implicit ODE
solvers (BDF; Hairer & Wanner 1996, Hindmarsh et al. 2005): the polynomial through the last `p` solutions, evaluated
at the new time. `y` is an array or a tuple of arrays (views allowed, any backend): what is carried from one step to
the next, e.g. `(Vx, Vy, P)`. Use [`extrapolate!`](@ref)`(y, ex; Δt)` at the start of every time step but the first.

- `p`: match the predictor to the time scheme, as BDF codes do (the predictor of a scheme of order `q` uses
  `q + 1` solutions). `p = 2` (linear, default) for first-order schemes: backward Euler (BDF1), as in most
  geodynamic codes. `p = 3` (quadratic) for second-order schemes (BDF2, Crank-Nicolson); it amplifies the errors
  of the past solutions by 7 instead of 3, so it pays only if they are converged well below the change per step.
  Storage: `p - 1` copies of `y`.
- Variable time steps: pass the new step `Δt` to [`extrapolate!`](@ref); the weights are those of the polynomial
  through the stored solutions at their times. For `p = 2`, `ŷ = y_{k-1} + r (y_{k-1} - y_{k-2})`,
  `r = Δt_k/Δt_{k-1}`.
- `rmax`: if the new step exceeds `rmax` times the previous one, the guess is the previous solution (extrapolating
  far beyond the data amplifies the errors of the past solutions, by `1 + 2r` for `p = 2`); the quadratic guess also
  needs `Δt_{k-1} ≤ rmax Δt_{k-2}` (closely spaced nodes after a small step amplify the errors as well), otherwise it
  is linear.

While fewer solutions are stored, the order is lowered (the second step uses at most `p = 2`).
"""
mutable struct Extrapolation{S<:Tuple,N}
    old::NTuple{N,S}         # old[1] = y_{k-2}, old[2] = y_{k-3} (when y holds y_{k-1})
    count::Int               # number of stored solutions; -1: the solution in y is not recorded at the next call
    rmax::Float64
    withdt::Int              # 0: not known yet, 1: Δt given at every call, 2: never
    dts::Vector{Float64}     # dts[1] = Δt_{k-1} = t_{k-1} - t_{k-2}, dts[2] = Δt_{k-2}
end
function Extrapolation(y; p::Integer=2, rmax=2.0)
    p in (2, 3) || throw(ArgumentError("p = $p: 2 (linear) or 3 (quadratic); p = 1 is the plain solver"))
    rmax > 0 || throw(ArgumentError("rmax = $rmax: rmax > 0"))
    ys = comps(y)
    old = ntuple(_ -> fsimilar(ys), p - 1)
    return Extrapolation{typeof(first(old)),p - 1}(old, 0, Float64(rmax), 0, ones(2))
end

"""
    reset_extrapolation!(ex::Extrapolation)

Forget the stored solutions, e.g. after a time step that did not converge: the solution in `y` at the next
[`extrapolate!`](@ref) is not recorded, and the guesses start again from the previous solution.
"""
reset_extrapolation!(ex::Extrapolation) = (ex.count = -1; ex.withdt = 0; ex)

"""
    ok = restore_previous!(y, ex::Extrapolation)

Copy the previous converged solution, stored by the last [`extrapolate!`](@ref), back into `y`: to restart a time
step from it when the solve from the extrapolated guess fails (as implicit ODE solvers retry a rejected step with a
lower order). Returns `false`, leaving `y` unchanged, if no solution is stored. The history is unchanged: the next
[`extrapolate!`](@ref) records the solution of the retried step.
"""
function restore_previous!(y, ex::Extrapolation)
    ys = comps(y)
    check_workspace(first(ex.old), ys, "restore_previous!")
    ex.count < 1 && return false
    fcopy!(ys, first(ex.old))
    return true
end

"""
    q = extrapolate!(y, ex::Extrapolation; Δt=nothing, mask=nothing)

At the start of a time step, `y` holding the converged solution of the previous step: store it and overwrite `y`
with the guess for the new step, the extrapolation of order `q` (returned). `Δt`: the new time step (`nothing`:
equal steps); give it at every call or at none (an `ArgumentError` otherwise; [`reset_extrapolation!`](@ref) allows
a switch). `y` must have the fields (number, sizes) `ex` was built for. `q = 1`: `y` unchanged (no stored solution
yet, or a step larger than `rmax` times the previous one). Entries with `mask == 0` keep their value.

One fused pass over the fields (the guess and the update of the history together), no reduction. Any backend,
Float32 or Float64; does not allocate on the CPU.
"""
function extrapolate!(y, ex::Extrapolation{S,N}; Δt=nothing, mask=nothing) where {S,N}
    h = Δt === nothing ? 1.0 : Float64(Δt)
    h > 0 || throw(ArgumentError("Δt = $Δt: Δt > 0"))
    mode = Δt === nothing ? 2 : 1
    ex.withdt == 0 && (ex.withdt = mode)
    ex.withdt == mode || throw(ArgumentError("Δt given at some calls of extrapolate! and not at others: give it at every call or at none (reset_extrapolation! to switch)"))
    ys = comps(y)
    check_workspace(first(ex.old), ys, "extrapolate!")     # y must have the fields the extrapolation was built for
    ms = masks(mask, ys)
    n = ex.count
    if n < 0                                           # after a reset: y is not a trusted solution
        ex.count = 0
        push_timestep!(ex, h)
        return 1
    end
    q = min(N + 1, n + 1)
    q >= 2 && h > ex.rmax * ex.dts[1] && (q = 1)                 # the new step: at most rmax × the previous one
    q == 3 && ex.dts[1] > ex.rmax * ex.dts[2] && (q = 2)         # p = 3 nodes: the same bound on Δt_{k-1}/Δt_{k-2}
    extrapolate_fields!(ys, ms, ex.old, extrapolation_weights(ex, q, h))
    ex.count = min(n + 1, N)
    push_timestep!(ex, h)
    return q
end
push_timestep!(ex::Extrapolation, h) = (ex.dts[2] = ex.dts[1]; ex.dts[1] = h; nothing)

"Weights (newest first, padded to N + 1 terms) of the extrapolation of order q to the time Δt ahead."
function extrapolation_weights(ex::Extrapolation{S,N}, q, h) where {S,N}
    if q == 1
        return N == 1 ? (1.0, 0.0) : (1.0, 0.0, 0.0)
    elseif q == 2
        r = h / ex.dts[1]
        return N == 1 ? (1 + r, -r) : (1 + r, -r, 0.0)
    else                                               # nodes 0, -Δt_{k-1}, -Δt_{k-1} - Δt_{k-2}; target h
        s1, s2 = -ex.dts[1], -ex.dts[1] - ex.dts[2]
        ω1 = (h - s1) * (h - s2) / (s1 * s2)
        ω2 = h * (h - s2) / (s1 * (s1 - s2))
        ω3 = h * (h - s1) / (s2 * (s2 - s1))
        return N == 1 ? (ω1, ω2) : (ω1, ω2, ω3)
    end
end

# Fused guess and history update, per field: t = y; y = Σ ωᵢ (t, a, b); b = a; a = t.
function extrapolate_fields!(ys::Tuple, ms::Tuple, old::NTuple{1}, ω::NTuple{2})
    map((yc, mc, ac) -> launch!(linear_at!, yc, ac, mc, map(eltype(yc), ω)...), ys, ms, old[1])
    return nothing
end
function extrapolate_fields!(ys::Tuple, ms::Tuple, old::NTuple{2}, ω::NTuple{3})
    map((yc, mc, ac, bc) -> launch!(quadratic_at!, yc, ac, bc, mc, map(eltype(yc), ω)...), ys, ms, old[1], old[2])
    return nothing
end
@inline function linear_at!(I, y, a, m, w1, w2)
    @inbounds begin
        t = y[I]
        isunknown(m, I) && (y[I] = w1 * t + w2 * a[I])
        a[I] = t
    end
end
@inline function quadratic_at!(I, y, a, b, m, w1, w2, w3)
    @inbounds begin
        t = y[I]
        isunknown(m, I) && (y[I] = w1 * t + w2 * a[I] + w3 * b[I])
        b[I] = a[I]
        a[I] = t
    end
end
