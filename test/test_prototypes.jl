# FD prototypes of GMD 19, 5343 (2026) (1D Poisson, 2D Stokes), masks, Float32, argument checks

"1D Poisson, strong Dirichlet: x = u (all nodes), the end rows masked (R = 0 there)."
function residual_poisson1D_masked!(R, u, k, Δx)
    n = length(u)
    R[1] = R[n] = 0
    @views R[2:n-1] .= .-(k[2:n-1] .* (u[3:n] .- u[2:n-1]) .- k[1:n-2] .* (u[2:n-1] .- u[1:n-2])) ./ Δx^2
    return nothing
end

@testset "DR prototypes (GMD 2026)" begin
    @testset "1D Poisson, variable coefficient" begin
        for ncx in (100, 400)
            R, x, args = setup_poisson1D(ncx)
            x .= range(1, 2, ncx)                                   # non-zero state: restored on return
            xs = copy(x)
            g = λmax_gershgorin(residual_poisson1D!, R, x, args...)
            @test x == xs
            l = λmax_lanczos(residual_poisson1D!, R, x, args...; D=g.D, k=40)
            @test x == xs
            _, λex, _ = exact_λ(dense_jacobian(residual_poisson1D!, R, x, args...))
            @test g.s == 1 && l.s == 1
            @test g.nres == 3 + 2
            @test λex <= g.λmax * (1 + 1e-12)                       # Gershgorin: upper bound
            @test g.λmax ≈ λex rtol = 1e-4                          # ... and sharp for a Laplacian
            @test l.θ <= λex * (1 + 1e-12)                          # Ritz value: lower bound
            @test l.θ ≈ λex rtol = 1e-3
            @test l.bound_sharp >= λex && l.bound_safe >= λex
            # warm restart from the Ritz vector: a few steps suffice
            lw = λmax_lanczos(residual_poisson1D!, R, x, args...; D=g.D, k=5, v0=l.u, bound=:sharp)
            @test lw.θ ≈ λex rtol = 1e-3
            @test lw.λmax >= λex
        end
    end

    @testset "2D Stokes, penalty, inclusion" begin
        R, x, args, P = setup_stokes2D(16)
        g = λmax_gershgorin(residual_stokes2D!, R, x, args...)
        @test g.s == -1                                             # R = b - A x
        Dx, λa = gershgorin_stokes2D_analytic(P.ηc, P.ηv, P.γ, P.Δx, P.Δy, P.ncx, P.ncy)
        @test -g.D[1][:, 2:end-1] ≈ Dx[:, 2:end-1]                  # probed = analytical diagonal (interior)
        @test g.λmax ≈ maximum(λa)
        l  = λmax_lanczos(residual_stokes2D!, R, x, args...; D=g.D, k=40)
        A  = dense_jacobian(residual_stokes2D!, R, x, args...)
        _, λex, asym = exact_λ(A)
        @test asym < 1e-12
        @test λex <= g.λmax
        @test l.θ ≈ λex rtol = 1e-3
        # sign found from the Rayleigh quotient, no preconditioner: λmax of -A
        l0 = λmax_lanczos(residual_stokes2D!, R, x, args...; k=60)
        @test l0.s == -1
        @test l0.θ ≈ eigmax(Symmetric(-A)) rtol = 1e-3
        g0 = λmax_gershgorin(residual_stokes2D!, R, x, args...; preconditioned=false)
        @test g0.λmax ≈ maximum(sum(abs, A; dims=2))
        @test g0.λmax >= eigmax(Symmetric(-A))
    end

    @testset "mask, base = :zero, Float32" begin
        n  = 200
        k  = 1 .+ 99 .* (abs.(range(-1, 1, n)) .< 0.3)
        for T in (Float64, Float32)
            u, R = T.(range(1, 2, n)), zeros(T, n)
            m  = ones(T, n); m[[1, n]] .= 0
            g  = λmax_gershgorin(residual_poisson1D_masked!, R, u, T.(k), T(1 / n); mask=m, base=:zero)
            @test u == T.(range(1, 2, n))
            @test g.D[1] == 0 && g.D[n] == 0 && g.G[1] == 0
            l  = λmax_lanczos(residual_poisson1D_masked!, R, u, T.(k), T(1 / n); mask=m, D=g.D, k=40)
            A  = dense_jacobian(residual_poisson1D_masked!, zeros(n), zeros(n), k, 1 / n)[2:n-1, 2:n-1]
            _, λex, _ = exact_λ(A)
            @test eltype(l.u) == T && l.u[1] == 0 && l.u[n] == 0
            @test g.λmax ≈ λex rtol = 1e-3
            @test l.θ ≈ λex rtol = (T == Float32 ? 1e-2 : 1e-3)
        end
    end

    @testset "argument checks" begin
        @test_throws DimensionMismatch λmax_gershgorin((R, x) -> nothing, zeros(3), zeros(4))
        @test_throws ArgumentError λmax_lanczos((R, x) -> (R .= x), zeros(3), zeros(3); bound=:foo)
    end

    @testset "diagonal preconditioner (CPU)" begin
        R, x, args, P = setup_stokes2D(16)
        g  = λmax_gershgorin(residual_stokes2D!, R, x, args...)
        pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; period=2)   # 2 × 4 colours
        @test pc.nres == 2 * 4 + 2 < g.nres
        @test pc.D == g.D && pc.s == -1
        @test all(c -> pc.P[c] == -g.D[c], 1:2)
        A = dense_jacobian(residual_stokes2D!, R, x, args...)
        @test vcat(vec.(pc.P)...) ≈ -diag(A)
    end

end
