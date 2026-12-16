# 3-point (1D) and 5-point (2D) Laplacians with homogeneous Dirichlet conditions (constant coefficient): the
# eigenvalues are known in closed form, so every estimator can be checked against the exact λmax.
#   1D: A = tridiag(-1, 2, -1)/h², λ_i = (2 - 2cos(iπ/(n+1)))/h²
#   2D: A = A_x ⊗ I + I ⊗ A_y, λ_ij = (2 - 2cos(iπ/(nx+1)))/hx² + (2 - 2cos(jπ/(ny+1)))/hy²
# Jacobi preconditioning divides by the constant diagonal 2/h² (1D), 2/hx² + 2/hy² (2D).

"3-point stencil, x: the n interior nodes (Dirichlet nodes not stored), R = A x - f."
function residual_3pt!(R, x, f, h)
    R .= 2 .* x .- f .* h^2
    @views R[2:end]   .-= x[1:end-1]
    @views R[1:end-1] .-= x[2:end]
    R ./= h^2
    return nothing
end

"5-point stencil, x: nx × ny interior nodes, R = A x - f."
function residual_5pt!(R, x, f, hx, hy)
    R .= (2 / hx^2 + 2 / hy^2) .* x .- f
    @views R[2:end, :]   .-= x[1:end-1, :] ./ hx^2
    @views R[1:end-1, :] .-= x[2:end, :] ./ hx^2
    @views R[:, 2:end]   .-= x[:, 1:end-1] ./ hy^2
    @views R[:, 1:end-1] .-= x[:, 2:end] ./ hy^2
    return nothing
end

λ1D(i, n, h) = (2 - 2cos(i * π / (n + 1))) / h^2

@testset "3-point stencil (1D Laplacian)" begin
    n, h = 50, 1 / 51
    x, R, f = zeros(n), zeros(n), ones(n)
    λex  = λ1D(n, n, h)                       # largest eigenvalue of A
    λexP = λex / (2 / h^2)                    # of D⁻¹A: 1 + cos(π/(n+1))
    # diagonal preconditioner: half-width 1, period 2 suffices (2 colours + 2 residuals)
    pc = diagonal_preconditioner(residual_3pt!, R, x, f, h; period=2)
    @test pc.nres == 4
    @test pc.P ≈ fill(2 / h^2, n) && pc.D ≈ pc.P && pc.s == 1
    @test diagonal_preconditioner(residual_3pt!, R, x, f, h).P ≈ pc.P    # default period 3: same
    # Gershgorin: 2 (preconditioned), 4/h² (not preconditioned), period 3 = 2w + 1
    g = λmax_gershgorin(residual_3pt!, R, x, f, h)
    @test g.nres == 5
    @test g.λmax ≈ 2 && g.λmax >= λexP
    @test λmax_gershgorin(residual_3pt!, R, x, f, h; preconditioned=false).λmax ≈ 4 / h^2
    # Lanczos: k = n with reorthogonalisation gives the exact value; fewer steps bracket it
    l = λmax_lanczos(residual_3pt!, R, x, f, h; D=pc.D, k=n, reorthogonalize=true)
    @test l.θ ≈ λexP rtol = 1e-10
    @test l.θmin ≈ λ1D(1, n, h) / (2 / h^2) rtol = 1e-8               # full spectrum: λmin too
    l = λmax_lanczos(residual_3pt!, R, x, f, h; D=pc.D, k=20)
    @test l.θ <= λexP * (1 + 1e-12)
    @test l.θ ≈ λexP rtol = 1e-2
    @test l.bound_safe >= λexP && l.bound_sharp >= l.θ
    # not preconditioned, sign from the Rayleigh quotient
    l = λmax_lanczos(residual_3pt!, R, x, f, h; k=n, reorthogonalize=true)
    @test l.s == 1
    @test l.θ ≈ λex rtol = 1e-10
    # negative operator (R = b - A x): same D⁻¹A
    neg!(R, x, f, h) = (residual_3pt!(R, x, f, h); R .= .-R; nothing)
    @test λmax_gershgorin(neg!, R, x, f, h).s == -1
    @test λmax_lanczos(neg!, R, x, f, h; D=pc.D .* -1, k=n, reorthogonalize=true).θ ≈ λexP rtol = 1e-10
end

@testset "5-point stencil (2D Laplacian, hx ≠ hy)" begin
    nx, ny = 24, 16
    hx, hy = 1 / (nx + 1), 2 / (ny + 1)
    x, R, f = zeros(nx, ny), zeros(nx, ny), ones(nx, ny)
    d    = 2 / hx^2 + 2 / hy^2
    λex  = λ1D(nx, nx, hx) + λ1D(ny, ny, hy)
    λexP = λex / d
    pc = diagonal_preconditioner(residual_5pt!, R, x, f, hx, hy; period=2)
    @test pc.nres == 4 + 2 && pc.P ≈ fill(d, nx, ny)
    g = λmax_gershgorin(residual_5pt!, R, x, f, hx, hy)
    @test g.nres == 9 + 2
    @test g.λmax ≈ 2 && g.λmax >= λexP                                   # Σ|A_ij| = 2 A_ii
    @test g.D ≈ pc.D
    gp = λmax_gershgorin(residual_5pt!, R, x, f, hx, hy; period=(3, 4))   # one period per direction
    @test gp.nres == 12 + 2 && gp.λmax ≈ g.λmax
    l = λmax_lanczos(residual_5pt!, R, x, f, hx, hy; D=pc.D, k=nx * ny, reorthogonalize=true)
    @test l.θ ≈ λexP rtol = 1e-10
    l = λmax_lanczos(residual_5pt!, R, x, f, hx, hy; D=pc.D, k=30)
    @test l.θ <= λexP * (1 + 1e-12)
    @test l.θ ≈ λexP rtol = 1e-2
    lw = λmax_lanczos(residual_5pt!, R, x, f, hx, hy; D=pc.D, k=10, v0=l.u, bound=:sharp)
    @test lw.θ >= l.θ - 1e-12 && lw.λmax >= λexP
end

@testset "probing: arrays with offset axes" begin
    # same problem on 1-based arrays and on OffsetArrays (axes 0:n-1, -2:..): identical D, G, P
    n, h = 40, 1 / 41
    f = ones(n)
    res_off!(R, x, f, h) = residual_3pt!(parent(R), parent(x), f, h)
    R, x = zeros(n), zeros(n)
    Ro, xo = OffsetVector(zeros(n), 0:n-1), OffsetVector(zeros(n), 0:n-1)
    for period in (2, 3, 5)
        a = probe(residual_3pt!, R, x, f, h; period)
        b = probe(res_off!, Ro, xo, f, h; period)
        @test parent(b.D) == a.D && parent(b.G) == a.G && b.nres == a.nres
        @test parent(diagonal_preconditioner(res_off!, Ro, xo, f, h; period).P) ==
              diagonal_preconditioner(residual_3pt!, R, x, f, h; period).P
    end
    # 2D, both axes offset, with a mask
    nx, ny, hx, hy = 12, 9, 1 / 13, 1 / 10
    f2 = ones(nx, ny)
    res2_off!(R, x, f, hx, hy) = residual_5pt!(parent(R), parent(x), f, hx, hy)
    m = ones(nx, ny); m[1, :] .= 0
    R2, x2 = zeros(nx, ny), zeros(nx, ny)
    R2o, x2o, mo = OffsetArray(zeros(nx, ny), -2, 3), OffsetArray(zeros(nx, ny), -2, 3), OffsetArray(copy(m), -2, 3)
    a = probe(residual_5pt!, R2, x2, f2, hx, hy; mask=m)
    b = probe(res2_off!, R2o, x2o, f2, hx, hy; mask=mo)
    @test parent(b.D) == a.D && parent(b.G) == a.G
    @test all(iszero, parent(x2o))                                                   # x restored
end
