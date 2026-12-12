# Plain-Julia FD residuals of the DR prototypes of GMD 19, 5343 (2026) (1D Poisson, 2D compressible Stokes),
# written as residual!(R, x, args...) with x a view of the unknowns inside the ghost-padded arrays.

using LinearAlgebra, Statistics

# ------------------------------------------------------------------ 1D Poisson, variable coefficient, Dirichlet (ghosts)

"R = -∂x(-k ∂x u) - b, x = view(u, 2:ncx+1): R = A x - b with A positive."
function residual_poisson1D!(R, x, q, k, b, uBC, Δx)
    u = parent(x)
    u[1]   = 2 * uBC.W - u[2]
    u[end] = 2 * uBC.E - u[end-1]
    @views q .= .-k .* (u[2:end] .- u[1:end-1]) ./ Δx
    @views R .= (q[2:end] .- q[1:end-1]) ./ Δx .- b
    return nothing
end

function setup_poisson1D(ncx)
    L, Δx = 1.0, 1.0 / ncx
    xv = LinRange(-L / 2, L / 2, ncx + 1)
    k  = @. 1 + 100 * ((1 + exp(-200 * (xv + 0.1)))^(-1) - (1 + exp(-200 * (xv - 0.1)))^(-1))
    u  = zeros(ncx + 2)
    x  = view(u, 2:ncx+1)
    R  = zeros(ncx)
    args = (zeros(ncx + 1), k, zeros(ncx), (W=1.0, E=2.0), Δx)
    return R, x, args
end

# ------------------------------------------------------------------ 2D compressible Stokes, PH penalty, free slip

@views av4_harm(A) = 1.0 ./ (0.25 .* (1.0 ./ A[1:end-1, 1:end-1] .+ 1.0 ./ A[2:end, 1:end-1] .+ 1.0 ./ A[1:end-1, 2:end] .+ 1.0 ./ A[2:end, 2:end]))

"""
Momentum residual of Stokes2D_DYREL_Decoupled_comp_v4.jl (inner loop, without the 1/D scaling), pressure frozen:
R = -∇P + ∇·τ, τ = 2η ε̇' - γ Rp, Rp = -∇·V - comp P/ηb: R = b - A x with A positive.
x = (view(Vx, 2:end-1, 2:end-1), view(Vy, 2:end-1, 2:end-1)).
"""
@views function residual_stokes2D!(R, X, Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w)
    Vx, Vy = parent(X[1]), parent(X[2])
    Rx, Ry = R
    (; ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, Rp) = w
    Vx[:, 1] .= Vx[:, 2]; Vx[:, end] .= Vx[:, end-1]
    Vy[1, :] .= Vy[2, :]; Vy[end, :] .= Vy[end-1, :]
    ∇V  .= (Vx[2:end, 2:end-1] .- Vx[1:end-1, 2:end-1]) ./ Δx .+ (Vy[2:end-1, 2:end] .- Vy[2:end-1, 1:end-1]) ./ Δy
    Exx .= (Vx[2:end, 2:end-1] .- Vx[1:end-1, 2:end-1]) ./ Δx .- 1.0 / 3.0 .* ∇V
    Eyy .= (Vy[2:end-1, 2:end] .- Vy[2:end-1, 1:end-1]) ./ Δy .- 1.0 / 3.0 .* ∇V
    Exy .= 0.5 .* ((Vx[:, 2:end] .- Vx[:, 1:end-1]) ./ Δy .+ (Vy[2:end, :] .- Vy[1:end-1, :]) ./ Δx)
    Rp  .= .-∇V .- comp .* Pt ./ ηb
    Txx .= 2.0 .* ηc .* Exx .- γ .* Rp
    Tyy .= 2.0 .* ηc .* Eyy .- γ .* Rp
    Txy .= 2.0 .* ηv .* Exy
    Rx .= .-(Pt[2:end, :] .- Pt[1:end-1, :]) ./ Δx .+ (Txx[2:end, :] .- Txx[1:end-1, :]) ./ Δx .+ (Txy[2:end-1, 2:end] .- Txy[2:end-1, 1:end-1]) ./ Δy
    Ry .= .-(Pt[:, 2:end] .- Pt[:, 1:end-1]) ./ Δy .+ (Tyy[:, 2:end] .- Tyy[:, 1:end-1]) ./ Δy .+ (Txy[2:end, 2:end-1] .- Txy[1:end-1, 2:end-1]) ./ Δx
    return nothing
end

function setup_stokes2D(ncx, ncy=ncx; ηi=1e2, γfact=60.0, Ωη=2e3, comp=true)
    Lx, Ly = 1.0, 1.0
    Δx, Δy = Lx / ncx, Ly / ncy
    xc, yc = LinRange(-Lx / 2 + Δx / 2, Lx / 2 - Δx / 2, ncx), LinRange(-Ly / 2 + Δy / 2, Ly / 2 - Δy / 2, ncy)
    xv, yv = LinRange(-Lx / 2, Lx / 2, ncx + 1), LinRange(-Ly / 2, Ly / 2, ncy + 1)
    ηv_s = ones(ncx + 1, ncy + 1); ηv_s[xv .^ 2 .+ yv' .^ 2 .< 0.2^2] .= ηi
    ηc_s = ones(ncx, ncy);         ηc_s[xc .^ 2 .+ yc' .^ 2 .< 0.2^2] .= ηi
    ηc = av4_harm(ηv_s)
    ηv = zeros(ncx + 1, ncy + 1); ηv[2:end-1, 2:end-1] .= av4_harm(ηc_s)
    ηb = ηc .* Ωη
    γn = γfact * mean(ηc) .* ones(ncx, ncy)
    γ  = comp ? (ηb .^ -1 .+ γn .^ -1) .^ -1 : γn
    Vx, Vy, Pt = zeros(ncx + 1, ncy + 2), zeros(ncx + 2, ncy + 1), zeros(ncx, ncy)
    x = (view(Vx, 2:ncx, 2:ncy+1), view(Vy, 2:ncx+1, 2:ncy))
    R = (zeros(ncx - 1, ncy), zeros(ncx, ncy - 1))
    w = (; ∇V=zeros(ncx, ncy), Exx=zeros(ncx, ncy), Eyy=zeros(ncx, ncy), Exy=zeros(ncx + 1, ncy + 1),
           Txx=zeros(ncx, ncy), Tyy=zeros(ncx, ncy), Txy=zeros(ncx + 1, ncy + 1), Rp=zeros(ncx, ncy))
    return R, x, (Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w), (; ηc, ηv, γ, Δx, Δy, ncx, ncy)
end

"Analytical Gershgorin estimate of the prototype (Gershgorin_Stokes2D_SchurComplement), interior stencil."
function gershgorin_stokes2D_analytic(ηc, ηv, γ, Δx, Δy, ncx, ncy)
    ηN = ones(ncx - 1, ncy); ηS = ones(ncx - 1, ncy)
    ηN[:, 1:end-1] .= ηv[2:end-1, 2:end-1]; ηS[:, 2:end] .= ηv[2:end-1, 2:end-1]
    ηW, ηE, ebW, ebE = ηc[1:end-1, :], ηc[2:end, :], γ[1:end-1, :], γ[2:end, :]
    Cxx = @. abs(ηN / Δy^2) + abs(ηS / Δy^2) + abs(ebE / Δx^2 + (4 // 3) * ηE / Δx^2) + abs(ebW / Δx^2 + (4 // 3) * ηW / Δx^2) +
             abs(-(-ηN / Δy - ηS / Δy) / Δy + (ebE / Δx + ebW / Δx) / Δx + ((4 // 3) * ηE / Δx + (4 // 3) * ηW / Δx) / Δx)
    Cxy = @. abs(ebE / (Δx * Δy) - 2 // 3 * ηE / (Δx * Δy) + ηN / (Δx * Δy)) + abs(ebE / (Δx * Δy) - 2 // 3 * ηE / (Δx * Δy) + ηS / (Δx * Δy)) +
             abs(ebW / (Δx * Δy) + ηN / (Δx * Δy) - 2 // 3 * ηW / (Δx * Δy)) + abs(ebW / (Δx * Δy) + ηS / (Δx * Δy) - 2 // 3 * ηW / (Δx * Δy))
    Dx  = @. -(-ηN / Δy - ηS / Δy) / Δy + (ebE / Δx + ebW / Δx) / Δx + ((4 // 3) * ηE / Δx + (4 // 3) * ηW / Δx) / Δx
    return Dx, (Cxx .+ Cxy) ./ Dx
end

# ------------------------------------------------------------------ reference: dense Jacobian (small problems)

"Dense Jacobian of an affine residual by unit perturbations (columns in the order of vcat(vec.(x)...))."
function dense_jacobian(res!, R, x, args...)
    Rs, xs = R isa Tuple ? R : (R,), x isa Tuple ? x : (x,)
    flat(t) = vcat(vec.(Array.(t))...)
    x0 = map(copy, xs)
    for xc in xs; fill!(xc, 0); end
    res!(R, x, args...); r0 = flat(Rs)
    A = zeros(length(r0), sum(length, xs)); col = 0
    for xc in xs, I in eachindex(xc)
        col += 1
        xc[I] = 1; res!(R, x, args...); xc[I] = 0
        A[:, col] .= flat(Rs) .- r0
    end
    foreach(copyto!, xs, x0)
    return A
end

"Exact extreme eigenvalues of D⁻¹A (D = diag(A)), via the symmetric D^(-1/2) A D^(-1/2)."
function exact_λ(A)
    d = diag(A)
    s = 1 ./ sqrt.(abs.(d))
    B = Symmetric(sign(d[1]) .* (s .* A .* s'))
    λ = eigvals(B)
    return λ[1], λ[end], norm(A - A') / norm(A)
end
