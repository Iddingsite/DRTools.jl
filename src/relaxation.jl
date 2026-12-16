# Iteration parameters of a second-order (damped) DR scheme: λmin-based damping and AR-DR.

"""
    p = DRParams(T=Float64; c_fact=0.9, 𝐶=0.99, nout=100, ardr=false, nrestart=10, s=-1)

Iteration parameters of a damped DR scheme for one block of unknowns, in the notation of
[GMD 19, 5343 (2026)](https://gmd.copernicus.org/articles/19/5343/2026/), Eqs. (16)-(21):

    ∂u∂τ ← β ∂u∂τ - s P⁻¹ R,    u ← u + α ∂u∂τ,
    α = 2Δτ²/(2 + cΔτ),  β = (2 - cΔτ)/(2 + cΔτ),  Δτ = 𝐶 2/√λmax,  c = c_fact 2√λmin

for a residual `R = s (A u - b)` and the diagonal (Jacobi) preconditioner `P > 0` (`s` and `P` as returned by
[`diagonal_preconditioner`](@ref): `s = -1` for `R = b - A u`, the default).

- `T`: the floating-point type of the parameters (that of the fields, e.g. `Float32` on GPUs).
- `c_fact`, `𝐶`: damping and pseudo-time-step factors (`𝐶 < 1`).
- `nout`: λmin is re-estimated every `nout` iterations (see [`update_dr_parameters!`](@ref)).
- `ardr = true`: AR-DR (adaptive-restart momentum) instead of the λmin-based damping; the restart test, one
  reduction, is done every `nrestart` iterations.

Fields read by the solver: `α`, `β` (and `Δτ`, `c`, `λmax`, `λmin`). Set λmax with [`set_λmax!`](@ref) before the
first iteration and after every new estimate.
"""
mutable struct DRParams{T<:AbstractFloat}
    c_fact::T
    𝐶::T
    nout::Int
    ardr::Bool
    nrestart::Int
    s::Int
    λmax::T
    λmin::T
    Δτ::T
    c::T
    α::T
    β::T
    k::Int          # AR-DR: iterations since the last restart
    snap::Int       # iteration whose residual the snapshot R0 holds (-1: none)
end
function DRParams(::Type{T}=Float64; c_fact=0.9, 𝐶=0.99, nout::Integer=100, ardr::Bool=false, nrestart::Integer=10,
                  s::Integer=-1) where {T<:AbstractFloat}
    nout >= 1 && nrestart >= 1 || throw(ArgumentError("nout, nrestart ≥ 1"))
    abs(s) == 1 || throw(ArgumentError("s = ±1"))
    z = zero(T)
    return DRParams{T}(T(c_fact), T(𝐶), Int(nout), ardr, Int(nrestart), Int(s), z, z, z, z, z, one(T), 0, -1)
end

"""
    α, β = dr_coefficients(Δτ, c)

Parameters of the damped scheme (Eqs. 14-17): `α = 2Δτ²/(2 + cΔτ)`, `β = (2 - cΔτ)/(2 + cΔτ)`.
"""
dr_coefficients(Δτ, c) = (2Δτ^2/(2 + c*Δτ), (2 - c*Δτ)/(2 + c*Δτ))

"""
    α, β = ardr_coefficients(k, Δτ)

Parameters of AR-DR after `k ≥ 1` iterations since the last restart: momentum `β = (k-1)/(k+2)` and the step at the
stability limit for this momentum, `α = Δτ²(1+β)/2`.
"""
function ardr_coefficients(k::Integer, Δτ::T) where {T}
    β = T(k - 1)/T(k + 2)
    return (Δτ^2*(1 + β)/2, β)
end

function set_coefficients!(p::DRParams)
    p.α, p.β = p.ardr ? ardr_coefficients(max(p.k, 1), p.Δτ) : dr_coefficients(p.Δτ, p.c)
    return p
end

"""
    set_λmax!(p::DRParams, λmax)

New estimate of λmax of the preconditioned operator: `Δτ = 𝐶 2/√λmax`, then α, β. Discards the residual snapshot
(α changes), so the next λmin is estimated from a fresh residual difference.
"""
function set_λmax!(p::DRParams{T}, λmax) where {T}
    λmax > 0 || throw(ArgumentError("λmax = $λmax: must be positive"))
    p.λmax = T(λmax)
    p.Δτ   = 2/sqrt(p.λmax)*p.𝐶
    p.snap = -1
    return set_coefficients!(p)
end

"""
    set_λmin!(p::DRParams, λmin)

New estimate of λmin: damping `c = c_fact 2√λmin`, then α, β (λ-based damping only; ignored by AR-DR). λmin is
clamped to `[0, λmax]` and `c` to `2/Δτ`, so that `β ≥ 0` (roundoff, e.g. in Float16, can make the Rayleigh quotient
far too large).
"""
function set_λmin!(p::DRParams{T}, λmin) where {T}
    p.λmin = T(p.λmax > 0 ? clamp(λmin, 0, p.λmax) : max(λmin, 0))   # roundoff (e.g. Float16) can give λmin > λmax
    p.c    = 2*sqrt(p.λmin)*p.c_fact
    p.Δτ > 0 && (p.c = min(p.c, 2/p.Δτ))                                # β ≥ 0
    return set_coefficients!(p)
end

"""
    invalidate!(p::DRParams)

Discard the residual snapshot. Call it after anything, other than the DR update of `u`, that changes the residual
between two iterations: an outer (e.g. Powell-Hestenes pressure) update, a new preconditioner, etc.
"""
invalidate!(p::DRParams) = (p.snap = -1; p)

"""
    reset_ardr!(p::DRParams)

Start a new AR-DR momentum ramp (k = 0), e.g. at a new time step.
"""
reset_ardr!(p::DRParams) = (p.k = 0; set_coefficients!(p))

"""
    λmin_rayleigh(R, R0, ∂u∂τ, P, α; mask=nothing)

Rayleigh-quotient estimate of the smallest eigenvalue of `P⁻¹A` (Eq. 21) from the last increment
`Δu = α ∂u∂τ` and the residual change it produced, `R - R0 = s A Δu`:

    λmin ≈ |Δuᵀ(R - R0)| / (Δuᵀ P Δu) = |∂u∂τᵀ(R - R0)| / (α ∂u∂τᵀ P ∂u∂τ)

Fields are arrays or tuples of arrays; `mask` excludes fixed entries. Two reductions. Returns 0 if `∂u∂τ = 0`.
"""
function λmin_rayleigh(R, R0, ∂u∂τ, P, α; mask=nothing)
    Rs, R0s, ds, Ps = comps(R), comps(R0), comps(∂u∂τ), comps(P)
    ms  = masks(mask, ds)
    num = fmapsum(rayleigh_num, ms, ds, Rs, R0s)
    den = fmapsum(rayleigh_den, ms, ds, Ps)
    return den > 0 ? abs(num)/(α*den) : zero(num)
end
@inline rayleigh_num(d, r, r0) = d*(r - r0)
@inline rayleigh_den(d, p) = d*p*d
@inline restart_dot(r, d) = r*d

"""
    new_λmin = update_dr_parameters!(p::DRParams, R, R0, ∂u∂τ, P, iter; mask=nothing)

Update the iteration parameters α, β of `p` at iteration `iter` (counted from 1). To be called after the residual
`R = R(u_k)` and before the update of `∂u∂τ`, which still holds `∂u∂τ_{k-1}`.

- λ-based damping (`p.ardr = false`): at the iterations `mod(iter, nout) == 0`, λmin from the Rayleigh quotient
  ([`λmin_rayleigh`](@ref)) of the last increment, `α ∂u∂τ_{k-1}`, and of `R - R0`, then c, α, β. The snapshot
  `R0 .= R` is taken at the iteration before each check: one copy every `nout` iterations. It is used only if
  nothing invalidated it ([`invalidate!`](@ref), [`set_λmax!`](@ref)).
- AR-DR (`p.ardr = true`): restart (k = 1, β = 0) when the momentum no longer points along the descent direction,
  `-s Rᵀ ∂u∂τ < 0`, tested every `nrestart` iterations, then α_k, β_k. `R0` is not used.

`R`, `R0`, `∂u∂τ`, `P`: arrays or tuples of arrays with the structure of the unknowns, on any backend; `mask` excludes
fixed entries. Does not allocate on the CPU. Returns `true` if a new λmin was computed.
"""
function update_dr_parameters!(p::DRParams{T}, R, R0, ∂u∂τ, P, iter::Integer; mask=nothing) where {T}
    if p.ardr
        Rs, ds = comps(R), comps(∂u∂τ)
        restart = iter > 1 && mod(iter, p.nrestart) == 0 && p.s*fmapsum(restart_dot, masks(mask, ds), Rs, ds) > 0
        p.k = restart ? 1 : p.k + 1
        p.α, p.β = ardr_coefficients(p.k, p.Δτ)
        return false
    end
    new = false
    if mod(iter, p.nout) == 0 && p.snap == iter - 1
        set_λmin!(p, λmin_rayleigh(R, R0, ∂u∂τ, P, p.α; mask))
        new = true
    end
    if mod(iter + 1, p.nout) == 0
        fcopy!(comps(R0), comps(R))
        p.snap = iter
    end
    return new
end

"""
    dr_update!(u, ∂u∂τ, R, P, p::DRParams; mask=nothing)

The DR update with the current parameters of `p`, in one fused pass per field:

    ∂u∂τ .= β ∂u∂τ .- s R ./ P,    u .+= α ∂u∂τ

on the unknowns (`mask`: fixed entries are left unchanged, their `∂u∂τ` set to 0). Fields are arrays or tuples of
arrays (`u` may be views into ghost-padded arrays), with the same structure and sizes (checked: `DimensionMismatch`
otherwise). Optional: the update is usually fused into the solver's own kernels.
"""
function dr_update!(u, ∂u∂τ, R, P, p::DRParams; mask=nothing)
    us, ds, Rs, Ps = comps(u), comps(∂u∂τ), comps(R), comps(P)
    ms = masks(mask, us)
    check_same(ds, us, "dr_update!: ∂u∂τ"); check_same(Rs, us, "dr_update!: R"); check_same(Ps, us, "dr_update!: P")
    check_masks(ms, us)                                    # the fused kernel indexes without bounds checks
    tforeach(us, ds, Rs, Ps, ms) do uc, dc, Rc, Pc, mc
        T = eltype(dc)
        launch!(dr_update_at!, dc, uc, Rc, Pc, mc, T(p.α), T(p.β), T(p.s))
    end
    return nothing
end
"One entry of the DR update: d = β d - s R/P, u += α d (d = 0 and u unchanged on fixed entries)."
@inline function dr_update_at!(I, d, u, R, P, m, α, β, s)
    @inbounds if isunknown(m, I)
        v = β * d[I] - s * R[I] / P[I]
        d[I] = v
        u[I] += α * v
    else
        d[I] = zero(eltype(d))
    end
end
