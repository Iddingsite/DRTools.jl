# Relaxation of nonlinear quantities (coefficients, plastic multipliers) between DR iterations.

"""
    rel = Relaxation(T=Float64; mode=:linear, θ=0.5)

Relaxation of a nonlinear quantity `x` towards its value `x_new` computed from the current iterate, applied with
[`relax!`](@ref) at each DR iteration:

- `mode = :linear`: `x ← x + θ (x_new - x)`;
- `mode = :exponential`: `x ← x (x_new/x)^θ`, linear in `log x`. Suited to strictly positive coefficients that
  vary over orders of magnitude (conductivities, viscosities). Where `x ≤ 0` or `x_new ≤ 0`, the linear rule is used.

`0 < θ < 1` under-relaxes, `1 < θ < 2` over-relaxes, and `θ = 1` gives `x ← x_new`. `T` is the floating-point type of
`θ`; it is converted to the element type of `x` at each call.

Recomputing a strongly nonlinear coefficient from scratch at every DR iteration feeds its fast variations into the
iteration. Under-relaxing it lets the coefficient follow the solution more slowly, at little cost. When the
coefficient is under-relaxed, refresh the diagonal preconditioner more often than λmax, so that it follows the
relaxed coefficient (see the user guide).
"""
struct Relaxation{T<:AbstractFloat}
    exponential::Bool
    θ::T
end
function Relaxation(::Type{T}=Float64; mode::Symbol=:linear, θ=0.5) where {T<:AbstractFloat}
    mode in (:linear, :exponential) || throw(ArgumentError("mode = :linear or :exponential"))
    0 < θ < 2 || throw(ArgumentError("θ = $θ: 0 < θ < 2"))
    return Relaxation{T}(mode === :exponential, T(θ))
end

"""
    relax!(x, x_new, rel::Relaxation)

Relax `x` towards `x_new` in place (see [`Relaxation`](@ref)). `x` and `x_new` are arrays on any backend (one fused
broadcast), or tuples of arrays. Does not allocate.
"""
function relax!(x::AbstractArray, x_new, r::Relaxation)
    θ = convert(eltype(x), r.θ)
    x .= _relax.(x, x_new, θ, r.exponential)
    return x
end
relax!(x::Tuple, x_new::Tuple, r::Relaxation) = (tforeach((a, b) -> relax!(a, b, r), x, x_new); x)

@inline function _relax(x, y, θ, expo)
    pos = expo & (x > zero(x)) & (y > zero(y))
    ρ   = ifelse(pos, y / x, one(x))          # guarded ratio: a negative base would throw for non-integer θ
    return ifelse(pos, x * ρ^θ, x + θ * (y - x))
end
