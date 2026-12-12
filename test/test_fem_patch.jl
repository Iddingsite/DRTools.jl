# Patches of 2 × 2 Q1 and Q2 elements (Poisson, one coefficient per element, rectangular elements), Dirichlet on the
# left edge (masked), Neumann elsewhere. The residual R = K u - f is matrix-free (element loop); the reference is the
# assembled K restricted to the free nodes. Nodes on a structured (p nex + 1) × (p ney + 1) grid: a Q_p element
# couples nodes up to p apart, so the half-width is w = p: the diagonal needs period ≥ p + 1, the row sums ≥ 2p + 1.

"1D Lagrange basis on the p + 1 equidistant nodes of [-1, 1]: values and derivatives at ξ."
function lagrange1D(p, ξ)
    ξn = range(-1, 1, p + 1)
    N  = [prod((ξ - ξn[b]) / (ξn[a] - ξn[b]) for b in 1:p+1 if b != a; init=1.0) for a in 1:p+1]
    dN = [sum(prod((ξ - ξn[c]) / (ξn[a] - ξn[c]) for c in 1:p+1 if c != a && c != b; init=1.0) / (ξn[a] - ξn[b])
              for b in 1:p+1 if b != a) for a in 1:p+1]
    return N, dN
end

gauss(n) = n == 2 ? ([-1, 1] ./ sqrt(3), [1.0, 1.0]) : ([-sqrt(3 / 5), 0.0, sqrt(3 / 5)], [5, 8, 5] ./ 9)

"Stiffness of a Q_p element of size hx × hy, coefficient k (exact Gauss quadrature, p + 1 points per direction)."
function element_stiffness(p, hx, hy, k)
    ξg, wg = gauss(p + 1)
    n  = (p + 1)^2
    Ke = zeros(n, n)
    for (qi, ξ) in enumerate(ξg), (qj, η) in enumerate(ξg)
        Nx, dNx = lagrange1D(p, ξ); Ny, dNy = lagrange1D(p, η)
        Gx = vec([dNx[a] * Ny[b] * 2 / hx for a in 1:p+1, b in 1:p+1])
        Gy = vec([Nx[a] * dNy[b] * 2 / hy for a in 1:p+1, b in 1:p+1])
        Ke .+= k * wg[qi] * wg[qj] * hx * hy / 4 .* (Gx * Gx' .+ Gy * Gy')
    end
    return Ke
end

function fem_patch(p; nex=2, ney=2, hx=1.0, hy=0.5, kel=[1.0 10.0; 100.0 1.0])
    nnx, nny = p * nex + 1, p * ney + 1
    L    = LinearIndices((nnx, nny))
    conn = [vec([L[p*(ex-1)+a, p*(ey-1)+b] for a in 1:p+1, b in 1:p+1]) for ex in 1:nex for ey in 1:ney]
    Kel  = [element_stiffness(p, hx, hy, kel[ex, ey]) for ex in 1:nex for ey in 1:ney]
    mask = ones(nnx, nny); mask[1, :] .= 0                      # Dirichlet: left edge
    K    = zeros(nnx * nny, nnx * nny)
    for (e, idx) in enumerate(conn); K[idx, idx] .+= Kel[e]; end
    return (; nnx, nny, conn, Kel, mask, K, free=findall(!iszero, vec(mask)))
end

"Matrix-free residual R = K u - f (element loop, gather/scatter); rows of fixed nodes are left as computed."
function residual_fem!(R, u, conn, Kel, f)
    R .= .-f
    for (e, idx) in enumerate(conn)
        @views R[idx] .+= Kel[e] * u[idx]
    end
    return nothing
end

@testset "patch of 2 × 2 Q$p elements" for p in (1, 2)
    P = fem_patch(p)
    u = [Float64(i + 2j) for i in 1:P.nnx, j in 1:P.nny]          # any state: the residual is affine
    R, f = zeros(P.nnx, P.nny), ones(P.nnx, P.nny)
    args = (P.conn, P.Kel, f)
    Kff  = P.K[P.free, P.free]
    dK   = diag(Kff)
    λex  = eigmax(Symmetric(Kff ./ sqrt.(dK) ./ sqrt.(dK')))     # exact λmax of D⁻¹K
    λG   = maximum(sum(abs, Kff; dims=2) ./ dK)                  # Gershgorin of the assembled matrix
    # diagonal preconditioner: period p + 1, fixed nodes get 1
    pc = diagonal_preconditioner(residual_fem!, R, u, args...; mask=P.mask, period=p + 1)
    @test vec(pc.P)[P.free] ≈ dK
    @test all(pc.P[1, :] .== 1) && all(pc.D[1, :] .== 0)
    @test pc.nres == (p + 1)^2 + 2
    p == 2 && @test_throws ArgumentError diagonal_preconditioner(residual_fem!, R, u, args...; mask=P.mask, period=1)
    # a too coarse colouring lumps neighbours into the diagonal
    @test !(vec(diagonal_preconditioner(residual_fem!, R, u, args...; mask=P.mask, period=p).P)[P.free] ≈ dK)
    # Gershgorin from probing (period 2p + 1) = Gershgorin of the assembled matrix ≥ λmax
    g = λmax_gershgorin(residual_fem!, R, u, args...; mask=P.mask, period=2p + 1)
    @test g.λmax ≈ λG && g.λmax >= λex
    @test vec(g.G)[P.free] ≈ vec(sum(abs, Kff; dims=2))
    # a too coarse colouring lumps same-colour columns, |A_ij + A_ik| ≤ |A_ij| + |A_ik|: the row sums can only drop
    # (no change if the lumped entries have the same sign), so the Gershgorin value is then no longer a bound
    for per in p+1:2p                                           # diagonal exact, row sums lumped
        gc = λmax_gershgorin(residual_fem!, R, u, args...; mask=P.mask, period=per)
        @test all(vec(gc.G)[P.free] .<= vec(sum(abs, Kff; dims=2)) .* (1 + 1e-12))
    end
    @test λmax_gershgorin(residual_fem!, R, u, args...; mask=P.mask, period=2p + 1, preconditioned=false).λmax ≈
          maximum(sum(abs, Kff; dims=2))
    # Lanczos: exact with k = number of unknowns, a lower bound with fewer steps
    nf = length(P.free)
    l  = λmax_lanczos(residual_fem!, R, u, args...; mask=P.mask, D=pc.D, k=nf, reorthogonalize=true)
    @test l.θ ≈ λex rtol = 1e-10
    @test all(l.u[1, :] .== 0)
    l3 = λmax_lanczos(residual_fem!, R, u, args...; mask=P.mask, D=pc.D, k=3)
    @test l3.θ <= λex * (1 + 1e-12)
    l0 = λmax_lanczos(residual_fem!, R, u, args...; mask=P.mask, k=nf, reorthogonalize=true)   # no preconditioner
    @test l0.θ ≈ eigmax(Symmetric(Kff)) rtol = 1e-10
    @test u == [Float64(i + 2j) for i in 1:P.nnx, j in 1:P.nny]  # state restored
end
