# FSAI preconditioner: the closed form against the dense FSAI on the same-field pattern (1D Poisson, 2D Stokes), λmax
# of G A Gᵀ, DR solves (fewer iterations than Jacobi), masks and zero rows, diagonal couplings, non-positive pivots,
# wide stencils (period).

"Dense FSAI on the same-field pattern {self, lower neighbour in each direction} (column-major within each field)."
function dense_fsai(A, sz)
    n = size(A, 1); off = cumsum([0; collect(prod.(sz))]); G = zeros(n, n)
    for f in eachindex(sz), J in CartesianIndices(sz[f])
        lin(I) = off[f] + LinearIndices(sz[f])[I]
        N = length(sz[f])
        P = [lin(J - CartesianIndex(ntuple(m -> Int(m == k), N))) for k in 1:N if J[k] > 1]
        push!(P, lin(J))
        y = A[P, P] \ [q == lin(J) ? 1.0 : 0.0 for q in P]
        G[lin(J), P] .= y ./ sqrt(y[end])
    end
    return G
end
flatf(t) = vcat(vec.(Array.(t isa Tuple ? t : (t,)))...)

"DR solve to ‖x - xs‖/‖xs‖ < tol, Jacobi or FSAI, λ-based damping or AR-DR; returns (iterations, error)."
function dr_solve(res!, R, x, args...; fsai, ardr, tol=1e-6, itmax=50_000)
    xs = x isa Tuple ? x : (x,)
    J  = dense_jacobian(res!, R, x, args...); foreach(c -> fill!(c, 0), xs)
    res!(R, x, args...); xsol = -(J \ flatf(R))
    lw = LanczosWorkspace(R, x; k=20)
    if fsai
        f = fsai_preconditioner(res!, R, x, args...; base=:zero); P = f.M; s = f.s
        λ = λmax_lanczos!(lw, res!, R, x, args...; M=P, k=20, bound=:ritz, base=:zero).λmax
    else
        pc = diagonal_preconditioner(res!, R, x, args...; base=:zero); P = pc.P; s = pc.s
        λ = λmax_lanczos!(lw, res!, R, x, args...; D=pc.D, k=20, bound=:ritz, base=:zero).λmax
    end
    dr = DRParams(; nout=50, ardr, nrestart=5, s, c_fact=0.9); set_λmax!(dr, λ)
    R0, v = zeros_like(R), zeros_like(x)
    for it in 1:itmax
        res!(R, x, args...)
        update_dr_parameters!(dr, R, R0, v, P, it)
        dr_update!(x, v, R, P, dr)
        e = norm(flatf(x) .- xsol) / norm(xsol)
        it % 10 == 0 && e < tol && return (it, e)
    end
    return (itmax, NaN)
end

"9-point Laplacian (diagonal couplings) with a zero Dirichlet frame left unwritten."
function residual_9pt!(R, x)
    @views R[2:end-1, 2:end-1] .= (8 .* x[2:end-1, 2:end-1] .- x[1:end-2, 2:end-1] .- x[3:end, 2:end-1] .-
                                   x[2:end-1, 1:end-2] .- x[2:end-1, 3:end] .- x[1:end-2, 1:end-2] .- x[3:end, 3:end] .-
                                   x[1:end-2, 3:end] .- x[3:end, 1:end-2])
    return nothing
end
"1D, A = tridiag(-c, 1, -c): FSAI pivots 1 - c² (and 1 at the first row)."
function residual_tridiag!(R, x, c)
    R .= x
    @views R[2:end]   .-= c .* x[1:end-1]
    @views R[1:end-1] .-= c .* x[2:end]
    return nothing
end
"1D fourth-order Laplacian (half-width 2) plus a mass term."
function residual_wide!(R, x)
    n = length(x)
    for i in 1:n
        r = 32 * x[i]
        for (o, w) in ((1, -16), (2, 1))
            i - o >= 1 && (r += w * x[i-o])
            i + o <= n && (r += w * x[i+o])
        end
        R[i] = r
    end
    return nothing
end

@testset "FSAI preconditioner" begin
    @testset "closed form = FSAI on the same-field pattern" begin
        R, x, args, _ = setup_stokes2D(12, 10)                       # two fields, R = b - A x (s = -1)
        J = dense_jacobian(residual_stokes2D!, R, x, args...)
        f = fsai_preconditioner(residual_stokes2D!, R, x, args...)
        @test f.s == -1 && f.cdiag == 0
        @test f.nres == 2 + 2 * 9                                    # period 3 in 2D, two fields
        G = dense_fsai(f.s .* J, map(size, x))
        r = map(c -> randn(size(c)), x); z = map(similar, r)
        fsai_mul!(z, f.M, r)
        @test flatf(z) ≈ G' * (G * flatf(r)) rtol = 1e-12
        R1, x1, a1 = setup_poisson1D(40)                             # R = A x - b (s = +1)
        J1 = dense_jacobian(residual_poisson1D!, R1, x1, a1...)
        f1 = fsai_preconditioner(residual_poisson1D!, R1, x1, a1...)
        @test f1.s == 1
        G1 = dense_fsai(J1, (size(x1),)); r1 = randn(40); z1 = similar(r1)
        @test fsai_mul!(z1, f1.M, r1) ≈ G1' * (G1 * r1) rtol = 1e-12
        # λmax of G A Gᵀ (spectrum of M A), from the zero state and around the current state (affine residual)
        lw = LanczosWorkspace(R, x; k=60)
        λex = eigmax(Symmetric(G * (f.s .* J) * G'))
        @test λmax_lanczos!(lw, residual_stokes2D!, R, x, args...; M=f.M, k=60, bound=:ritz, base=:zero).λmax ≈ λex rtol = 1e-8
        foreach(c -> c .= randn.(), x)
        x0 = map(copy, x)
        @test λmax_lanczos!(lw, residual_stokes2D!, R, x, args...; M=f.M, k=60, bound=:ritz).λmax ≈ λex rtol = 1e-8
        @test all(map(==, x, x0))                                    # x restored
        @test_throws ArgumentError λmax_lanczos!(lw, residual_stokes2D!, R, x, args...; M=f.M, D=f.M.D)
    end

    @testset "DR solves: fewer iterations than Jacobi" begin
        stokes() = (s = setup_stokes2D(32); s[3][1] .= [sin(3i / 32) * cos(2j / 32) for i in 1:32, j in 1:32]; s[1:3])
        for (setup, res!) in ((() -> setup_poisson1D(150), residual_poisson1D!), (stokes, residual_stokes2D!)), ardr in (false, true)
            R, x, a = setup(); itJ, eJ = dr_solve(res!, R, x, a...; fsai=false, ardr)
            R, x, a = setup(); itF, eF = dr_solve(res!, R, x, a...; fsai=true, ardr)
            @test eF < 1e-6 && eJ < 1e-6
            @test itF < 0.85 * itJ
        end
    end

    @testset "masks, zero rows, momentum" begin
        n = 12; h = 1 / (n + 1)
        x  = (rand(n, n), view(rand(n + 2), 2:n+1)); R = (zeros(n, n), zeros(n))
        m1 = ones(n, n); m1[[1, n], :] .= 0; m1[:, [1, n]] .= 0; m = (m1, nothing)
        f  = fsai_preconditioner(residual_two_fields!, R, x, h; mask=m)
        @test all(iszero, f.M.g[1][m1 .== 0]) && all(gl -> all(iszero, gl[m1 .== 0]), f.M.gl[1])
        @test all(>(0), f.M.g[1][m1 .== 1]) && all(>(0), f.M.g[2])
        xb = copy(x[1]); v = zeros_like(x)
        p  = DRParams(; s=f.s); set_λmax!(p, 2.0)
        residual_two_fields!(R, x, h); dr_update!(x, v, R, f.M, p; mask=m)
        @test x[1][m1 .== 0] == xb[m1 .== 0] && all(iszero, v[1][m1 .== 0])
        @test any(!iszero, f.M.vt[1]); reset_momentum!(f.M); @test all(c -> all(iszero, c), f.M.vt)
        # without the mask: the rows the residual leaves at zero are treated as fixed (as P = 1 in Jacobi)
        g = fsai_preconditioner(residual_two_fields!, R, x, h)
        @test all(iszero, g.M.g[1][m1 .== 0]) && g.M.g[1][m1 .== 1] ≈ f.M.g[1][m1 .== 1]
    end

    @testset "diagonal couplings, non-positive pivot, wide stencils" begin
        n = 10; x = zeros(n, n); R = zeros(n, n)
        f = fsai_preconditioner(residual_9pt!, R, x)
        @test f.cdiag ≈ 1 / 8                                        # |-1| / 8
        A = dense_jacobian(residual_9pt!, R, x); act = diag(A) .!= 0
        G = zeros(n^2, n^2); z = zeros(n, n)
        for j in 1:n^2                                                # columns of G: G e_j via fsai_mul! is GᵀG; build G
            e = zeros(n, n); e[j] = 1; DynamicRelaxationTools.launch!(DynamicRelaxationTools.fsai_G_at!, z, e, f.M.g[1], f.M.gl[1])
            G[:, j] .= vec(z)
        end
        @test eigmin(Symmetric((G*A*G')[act, act])) > 0               # still SPD (approximate FSAI)
        @test fsai_preconditioner(residual_9pt!, R, x; check=false).cdiag == 0
        @test_throws ArgumentError fsai_preconditioner(residual_tridiag!, zeros(8), zeros(8), 1.2)
        @test fsai_preconditioner(residual_tridiag!, zeros(8), zeros(8), 0.5).cdiag == 0
        # stencil of half-width 2: exact couplings with period ≥ 5, wrong with the default 3
        x = zeros(20); R = zeros(20); A = dense_jacobian(residual_wide!, R, x); G = dense_fsai(A, ((20,),))
        r = randn(20); z = similar(r)
        @test fsai_mul!(z, fsai_preconditioner(residual_wide!, R, x; period=5).M, r) ≈ G' * (G * r) rtol = 1e-12
        @test !(fsai_mul!(z, fsai_preconditioner(residual_wide!, R, x).M, r) ≈ G' * (G * r))
    end
end
