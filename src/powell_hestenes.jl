# Powell-Hestenes (augmented Lagrangian) outer loop: inexact inner DR solves and the penalty parameter.

"""
    ph = PHControl(T=Float64; mode=:balanced, σ=0.3, rel_drop=1e-3)

Stopping rule of the inner DR solve of a Powell-Hestenes (PH) outer loop, `p ← p + γ Rp` after each inner solve:

    for itPH = 1:maxPH
        ph_begin!(ph, err_glob, err_p, ϵ)
        while !ph.converged && ...
            # DR iteration
            check && ph_check!(ph, err_dr, ‖R‖, ‖J‖)
        end
        p .+= γ .* Rp; invalidate!(dr)
    end

- `mode = :balanced`: the inner solve stops once `‖R‖ ≤ σ ‖J‖` for each block of unknowns, where `J` is the change of
  that block's residual that the next PH update will cause (e.g. `J = ∇(γ Rp)` for the momentum equations). Solving
  further is wasted: the residual jumps by `‖J‖` at the update. Falls back to `:fixed` once the pressure error
  `err_p ≤ ϵ` (then `J` is too small to be a useful target). `0 < σ < 1`.
- `mode = :fixed`: the inner solve stops once `err_dr ≤ rel_drop · err_glob` (relative drop per PH iteration).

`T` is the floating-point type of the tolerances. Only scalars are passed: the norms are computed by the solver, on any
grid and backend. See [`ph_begin!`](@ref), [`ph_check!`](@ref).
"""
mutable struct PHControl{T<:AbstractFloat}
    mode::Symbol
    σ::T
    rel_drop::T
    balanced::Bool   # balanced test active in the current PH iteration
    ϵ_dr::T          # :fixed tolerance of the current PH iteration
    converged::Bool  # the inner solve can stop
end
function PHControl(::Type{T}=Float64; mode::Symbol=:balanced, σ=0.3, rel_drop=1e-3) where {T<:AbstractFloat}
    mode in (:balanced, :fixed) || throw(ArgumentError("mode = :balanced or :fixed"))
    0 < σ < 1 || throw(ArgumentError("σ = $σ: 0 < σ < 1"))
    rel_drop > 0 || throw(ArgumentError("rel_drop = $rel_drop: must be positive"))
    return PHControl{T}(mode, T(σ), T(rel_drop), false, zero(T), false)
end

"""
    ph_begin!(ph::PHControl, err_glob, err_p, ϵ)

Start a PH iteration: choose the stopping rule of the inner solve from the global error `err_glob`, the pressure
(constraint) error `err_p` and the tolerance `ϵ`, and reset `ph.converged`.
"""
function ph_begin!(ph::PHControl{T}, err_glob, err_p, ϵ) where {T}
    ph.balanced  = ph.mode === :balanced && err_p > ϵ
    ph.ϵ_dr      = ph.balanced ? zero(T) : T(err_glob*ph.rel_drop)
    ph.converged = false
    return ph
end

"""
    converged = ph_check!(ph::PHControl, err_dr, R, J)

Test at a residual check of the inner solve. `err_dr`: error of the inner solve (used by `:fixed`). `R`, `J`: norm of
the residual and of its jump at the next PH update (used by `:balanced`), scalars or tuples with one entry per block of
unknowns (e.g. `(‖R_V‖, ‖R_Pf‖)` and `(‖J_V‖, ‖J_Pf‖)` for a two-phase solver). Sets and returns `ph.converged`.
"""
ph_check!(ph::PHControl, err_dr, R::Real, J::Real) = ph_check!(ph, err_dr, (R,), (J,))
function ph_check!(ph::PHControl, err_dr, R::Tuple, J::Tuple)
    length(R) == length(J) || throw(DimensionMismatch("R and J: same number of blocks"))
    ph.converged = ph.balanced ? _balanced(ph.σ, R, J) : err_dr <= ph.ϵ_dr
    return ph.converged
end
_balanced(σ, R::Tuple, J::Tuple) = first(R) <= σ*first(J) && _balanced(σ, Base.tail(R), Base.tail(J))
_balanced(σ, ::Tuple{}, ::Tuple{}) = true

"""
    ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=median(η))

In-place form of [`ph_penalty`](@ref): writes the penalty into `γ`. Allocates nothing when `ηref` is given.
"""
function ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=_median(η))
    T = eltype(γ)
    fT, r = T(f), T(ηref)
    if γ_phy === nothing
        γ .= fT .* max.(η, r)
    else
        γp = γ_phy isa Number ? T(γ_phy) : γ_phy    # a Float64 scalar must not reach a Float32 kernel (Metal)
        γ .= min.(γp, fT .* max.(η, r))
    end
    return γ
end
"""
    γ = ph_penalty(η; f=2.5, γ_phy=nothing, ηref=median(η))
    ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=median(η))

Penalty parameter of the PH iterations from the viscosity field `η` (at the pressure points):

    γ = min(γ_phy, f max(η, ηref))

- `f η`: a pressure mode controlled by a viscosity `η` is reduced by ≈ `1/(1 + f)` per PH iteration, whatever the
  viscosity contrast. A scalar penalty from statistics of `η` cannot do that, and its best factor varies by orders of
  magnitude from one problem to another.
- `ηref` (default: the median of `η`, i.e. the dominant phase): floor. The pressure of a weak inclusion is set by the
  surrounding matrix, not by its own viscosity; without the floor such modes converge very slowly.
- `γ_phy` (scalar or field, e.g. the bulk viscosity or `K Δt`; `nothing`: incompressible): cap. With `γ = γ_phy` the
  PH update solves the compressible part of the pressure exactly, and larger values are unstable. Replaces the
  harmonic mean of `γ_phy` and a numerical penalty.

The factor `f` is not critical: `f ≈ 2.5–6` is close to optimal over the problems of the Validation page. Allocates one
host copy of `η` for the median; pass `ηref` to avoid it.
"""
ph_penalty(η; kw...) = ph_penalty!(similar(η), η; kw...)

function _median(x)
    v = sort!(vec(Array(x)))
    n = length(v)
    return isodd(n) ? v[(n+1)÷2] : (v[n÷2] + v[n÷2+1])/2
end
