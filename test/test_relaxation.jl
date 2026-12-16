# DR iteration parameters (DRParams): coefficients, Rayleigh-quotient λmin, λ-based damping and AR-DR in complete DR
# solves (1D Laplacian, 2D Stokes prototype on staggered views, KernelAbstractions residual on JLArrays in Float32 and
# Float64), no allocation and type stability of the in-place functions.

fnorm2(R::AbstractArray) = sqrt(sum(abs2, R))
fnorm2(R::Tuple) = sqrt(sum(c -> sum(abs2, c), R))

"DR solve with DRParams: returns the number of iterations to reach ‖R‖/‖R₀‖ < tol (checked every p.nout)."
function dr_solve!(residual!, R, R0, x, d, P, p, args...; tol, itmax, mask=nothing)
    foreach(c -> fill!(c, 0), d isa Tuple ? d : (d,))
    r0 = one(eltype(p.α))
    for iter in 1:itmax
        residual!(R, x, args...)
        iter == 1 && (r0 = fnorm2(R))
        update_dr_parameters!(p, R, R0, d, P, iter; mask)
        dr_update!(x, d, R, P, p; mask)
        mod(iter, p.nout) == 0 && fnorm2(R) / r0 < tol && return iter
    end
    return itmax
end

@testset "DR parameters" begin
    @testset "zeros_like" begin
        a = rand(Float32, 5, 3)
        z = zeros_like(a)
        @test z isa Matrix{Float32} && size(z) == size(a) && all(iszero, z) && z !== a
        A = rand(6, 6); t = (rand(4), view(A, 2:5, 2:4))
        zt = zeros_like(t)
        @test zt isa Tuple && length(zt) == 2 && map(size, zt) == map(size, t) && all(c -> all(iszero, c), zt)
        @test all(iszero, zeros_like(JLArray(a))) && zeros_like(JLArray(a)) isa JLArray{Float32}
    end
    @testset "coefficients ($T)" for T in (Float64, Float32)
        p = DRParams(T; c_fact=0.9, 𝐶=0.99)
        @test p isa DRParams{T}
        set_λmax!(p, 4)
        @test p.Δτ ≈ 0.99 && p.α ≈ 0.99^2 * 2 / 2 && p.β == 1                       # λmin = 0: no damping
        set_λmin!(p, 0.01)
        c = 2 * sqrt(T(0.01)) * T(0.9)
        @test p.c ≈ c && p.α ≈ 2p.Δτ^2 / (2 + c * p.Δτ) && p.β ≈ (2 - c * p.Δτ) / (2 + c * p.Δτ)
        @test typeof(p.α) == T && typeof(p.β) == T
        set_λmin!(p, 10)                                                     # roundoff: λmin > λmax
        @test p.λmin == p.λmax && p.β >= 0 && p.c ≈ 2 / p.Δτ
        set_λmin!(p, 0.01)
        @test ardr_coefficients(1, T(1)) == (T(1) / 2, T(0)) && eltype(ardr_coefficients(5, T(1))) == T
        q = DRParams(T; ardr=true); set_λmax!(q, 2)
        @test q.β == 0 && q.α ≈ q.Δτ^2 / 2                                          # k = 0: no momentum yet
        @test_throws ArgumentError DRParams(T; s=2)
        @test_throws ArgumentError set_λmax!(q, 0)
    end

    @testset "Rayleigh quotient" begin
        A  = SymTridiagonal(fill(2.0, 30), fill(-1.0, 29))
        d  = (randn(30), randn(4, 5))
        P  = (fill(2.0, 30), fill(3.0, 4, 5))
        R0 = (randn(30), randn(4, 5))
        B  = 1.7                                                                     # field 2: R = B Δu
        α  = 0.3
        R  = (R0[1] .+ A * (α .* d[1]), R0[2] .+ B .* α .* d[2])
        ex = (dot(d[1], A * d[1]) + B * sum(abs2, d[2])) / (dot(d[1], P[1] .* d[1]) + dot(d[2], P[2] .* d[2]))
        @test λmin_rayleigh(R, R0, d, P, α) ≈ ex
        m  = (nothing, zeros(4, 5))                                                  # field 2 fixed
        @test λmin_rayleigh(R, R0, d, P, α; mask=m) ≈ dot(d[1], A * d[1]) / dot(d[1], P[1] .* d[1])
        @test λmin_rayleigh(R, R0, map(zero, d), P, α) == 0
    end

    @testset "1D Laplacian: λ-based damping and AR-DR" begin
        n, h = 100, 1 / 101
        x, R, R0, d, f = zeros(n), zeros(n), zeros(n), zeros(n), ones(n)
        pc = diagonal_preconditioner(residual_3pt!, R, x, f, h)
        @test pc.s == 1                                                              # R = A x - f
        λmax = λmax_gershgorin(residual_3pt!, R, x, f, h).λmax
        λmin = λ1D(1, n, h) * h^2 / 2                                                # exact λmin(D⁻¹A)
        its = Dict{Symbol,Int}()
        for (name, kw) in ((:damped, (; nout=10)), (:ardr, (; ardr=true, nrestart=5, nout=10)))
            x .= 0
            p = DRParams(; s=pc.s, 𝐶=0.99, kw...)
            set_λmax!(p, λmax)
            its[name] = dr_solve!(residual_3pt!, R, R0, x, d, pc.P, p, f, h; tol=1e-10, itmax=100_000)
            @test its[name] < 100_000
            residual_3pt!(R, x, f, h)
            @test norm(R) < 1e-9 * norm(f)
            name === :damped && @test p.λmin ≈ λmin rtol = 0.01                      # Rayleigh quotient → λmin
        end
        @test its[:damped] < 10n && its[:ardr] < 10n                                 # O(n) iterations (undamped: no convergence)
    end

    @testset "2D Stokes prototype: tuple of staggered views, s = -1" begin
        R, x, args, _ = setup_stokes2D(24)
        Vx, Vy = parent(x[1]), parent(x[2])
        ncx, ncy = size(Vx, 1) - 1, size(Vy, 2) - 1
        Vx .= LinRange(-0.5, 0.5, ncx + 1) .* ones(1, ncy + 2)                       # pure shear boundary values
        Vy .= .-ones(ncx + 2) .* LinRange(-0.5, 0.5, ncy + 1)'
        foreach(c -> fill!(c, 0), x)
        R0, d = map(similar, R), map(c -> zeros(size(c)), R)
        pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
        l  = λmax_lanczos(residual_stokes2D!, R, x, args...; D=pc.D, k=30, base=:zero)
        @test pc.s == -1
        for kw in ((; nout=20), (; ardr=true, nrestart=5, nout=20))
            foreach(c -> fill!(c, 0), x)
            p = DRParams(; s=pc.s, kw...)
            set_λmax!(p, l.λmax)
            it = dr_solve!(residual_stokes2D!, R, R0, x, d, pc.P, p, args...; tol=1e-8, itmax=200_000)
            @test it < 200_000
        end
    end

    @testset "snapshot, invalidation, restart bookkeeping" begin
        n  = 10
        R, R0, d, P = rand(n), zeros(n), rand(n), fill(2.0, n)
        p  = DRParams(; nout=5); set_λmax!(p, 2)
        @test !update_dr_parameters!(p, R, R0, d, P, 3) && p.snap == -1 && all(iszero, R0)   # nothing to do
        @test !update_dr_parameters!(p, R, R0, d, P, 4) && p.snap == 4 && R0 == R            # snapshot before a check
        R .+= 1
        @test update_dr_parameters!(p, R, R0, d, P, 5) && p.λmin > 0 && p.c > 0              # check: new λmin
        λ = p.λmin
        update_dr_parameters!(p, R, R0, d, P, 9); invalidate!(p)                              # snapshot discarded
        @test !update_dr_parameters!(p, R, R0, d, P, 10) && p.λmin == λ
        update_dr_parameters!(p, R, R0, d, P, 14); set_λmax!(p, 3)                            # new λmax: discarded too
        @test !update_dr_parameters!(p, R, R0, d, P, 15) && p.λmin == λ
        q  = DRParams(; nout=1); set_λmax!(q, 2)                                              # nout = 1: every iteration
        update_dr_parameters!(q, R, R0, d, P, 1)
        @test update_dr_parameters!(q, R .+ 1, R0, d, P, 2)
        # AR-DR: ramp, restart when -s Rᵀ∂u∂τ < 0 (tested every nrestart iterations), reset
        a  = DRParams(; ardr=true, nrestart=3, s=-1); set_λmax!(a, 2)
        for it in 1:5; update_dr_parameters!(a, d, R0, d, P, it); end                       # Rᵀ∂u∂τ > 0: no restart
        @test a.k == 5 && a.β ≈ 4 / 7
        update_dr_parameters!(a, .-d, R0, d, P, 6)                                           # momentum against R
        @test a.k == 1 && a.β == 0
        update_dr_parameters!(a, .-d, R0, d, P, 7)                                           # not a test iteration
        @test a.k == 2
        reset_ardr!(a)
        @test a.k == 0 && a.β == 0
    end

    @testset "sign convention: s = ±1 give the same iterates" begin
        n, h = 50, 1 / 51
        f = ones(n)
        resm!(R, x, f, h) = (residual_3pt!(R, x, f, h); R .*= -1; nothing)                   # R = f - A x
        sol = map(((residual_3pt!, 1), (resm!, -1))) do (res!, s)
            x, R, R0, d = zeros(n), zeros(n), zeros(n), zeros(n)
            pc = diagonal_preconditioner(res!, R, x, f, h)
            @test pc.s == s
            p = DRParams(; s=pc.s, nout=10); set_λmax!(p, 2)
            it = dr_solve!(res!, R, R0, x, d, pc.P, p, f, h; tol=1e-8, itmax=10_000)
            (; it, x)
        end
        @test sol[1].it == sol[2].it && sol[1].x ≈ sol[2].x
    end

    @testset "dr_update! with a mask" begin
        u, d, R, P = zeros(6), ones(6), fill(2.0, 6), fill(2.0, 6)
        m  = [0, 1, 1, 1, 1, 0]
        p  = DRParams(; s=-1); set_λmax!(p, 2)                                             # β = 1, α = Δτ²
        dr_update!(u, d, R, P, p; mask=m)
        @test d[[1, 6]] == [0, 0] && all(d[2:5] .≈ 2) && u[[1, 6]] == [0, 0] && all(u[2:5] .≈ 2p.α)
    end

    @testset "dr_update!: sizes are checked" begin
        p = DRParams(; s=-1); set_λmax!(p, 2)
        u, d, R, P = zeros(10), zeros(10), ones(10), ones(10)
        @test_throws DimensionMismatch dr_update!(u, d, R, ones(5), p)                       # P too short
        @test_throws DimensionMismatch dr_update!(u, d, ones(9), P, p)                       # R too short
        @test_throws DimensionMismatch dr_update!(zeros(8), d, R, P, p)                      # u too short
        @test_throws DimensionMismatch dr_update!(u, d, R, P, p; mask=ones(4))              # mask too short
        @test_throws DimensionMismatch dr_update!(u, d, R, P, p; mask=ones(10, 1))          # mask of another shape
        @test_throws DimensionMismatch dr_update!((u, zeros(3)), (d, zeros(3)), (R, ones(3)), (P, ones(4)), p)
        @test_throws ArgumentError dr_update!((u,), (d, zeros(3)), (R,), (P,), p)           # number of components
        @test all(iszero, u) && all(iszero, d)                                              # nothing written
        dr_update!((u, zeros(3)), (d, zeros(3)), (R, ones(3)), (P, ones(3)), p; mask=(nothing, ones(3)))
        @test !all(iszero, u)                                                               # consistent sizes run
    end

    @testset "Powell-Hestenes outer loop (2D Stokes prototype): invalidate! after each pressure update" begin
        R, x, args, _ = setup_stokes2D(16)
        Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w = args
        Vx, Vy = parent(x[1]), parent(x[2])
        ncx, ncy = size(Pt)
        Vx .= LinRange(-0.5, 0.5, ncx + 1) .* ones(1, ncy + 2)
        Vy .= .-ones(ncx + 2) .* LinRange(-0.5, 0.5, ncy + 1)'
        foreach(c -> fill!(c, 0), x)
        R0, d = map(similar, R), map(c -> zeros(size(c)), R)
        pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
        l  = λmax_lanczos(residual_stokes2D!, R, x, args...; D=pc.D, k=30, base=:zero)
        p  = DRParams(; s=pc.s, nout=20); set_λmax!(p, l.λmax)
        iter, ePt, rV = 0, 1.0, 1.0
        for itPH in 1:50
            for _ in 1:2000                                                                   # inexact velocity solve
                iter += 1
                residual_stokes2D!(R, x, args...)
                update_dr_parameters!(p, R, R0, d, pc.P, iter)
                dr_update!(x, d, R, pc.P, p)
                mod(iter, p.nout) == 0 && fnorm2(R) < 1e-3 * fnorm2(w.Rp) * maximum(γ) && break
            end
            rV = fnorm2(R)                       # PH residual = true residual once the pressure is updated
            Pt .+= γ .* w.Rp                                                                  # pressure update
            invalidate!(p)                                                                    # R changed with Pt
            ePt = norm(w.Rp) / sqrt(length(Pt))
            ePt < 1e-8 && break
        end
        @test ePt < 1e-8 && rV < 1e-6
    end

    @testset "no allocation, type stability ($T)" for T in (Float64, Float32)
        n  = 20
        x  = (rand(T, n, n), view(rand(T, n + 2), 2:n+1))                            # heterogeneous tuple
        R  = (rand(T, n, n), rand(T, n)); R0 = map(copy, R); d = map(copy, R)
        P  = (fill(T(2), n, n), fill(T(3), n))
        m1 = ones(T, n, n); m1[1, :] .= 0
        m  = (m1, nothing)
        p  = DRParams(T; nout=10); set_λmax!(p, 2)
        q  = DRParams(T; ardr=true, nrestart=1); set_λmax!(q, 2)
        upd(p, R, R0, d, P, it, m) = update_dr_parameters!(p, R, R0, d, P, it; mask=m)
        dru(x, d, R, P, p, m)      = dr_update!(x, d, R, P, p; mask=m)
        ray(R, R0, d, P, α, m)     = λmin_rayleigh(R, R0, d, P, α; mask=m)
        for it in (9, 10, 11), pp in (p, q)                                          # snapshot, check, plain; AR-DR
            upd(pp, R, R0, d, P, it, m)
            @test allocs(upd, pp, R, R0, d, P, it, m) <= ALLOC_LIMIT
            @inferred upd(pp, R, R0, d, P, it, m)
        end
        @test allocs(dru, x, d, R, P, p, m) <= ALLOC_LIMIT
        @test allocs(ray, R, R0, d, P, p.α, m) <= ALLOC_LIMIT
        @test (@inferred ray(R, R0, d, P, p.α, m)) isa T
        @inferred dru(x, d, R, P, p, m)
        @test allocs(upd, p, R[1], R0[1], d[1], P[1], 10, nothing) <= ALLOC_LIMIT     # single array
        @test typeof(p.α) == T && typeof(p.λmin) == T
    end

    @testset "GPU reductions over views: inferred ($T)" for T in (Float32, Float64)
        V() = view(JLArray(rand(T, 6, 7)), 2:5, 2:6)                         # GPUArrays: mapreduce over views is not inferred
        R, R0, d, P, m = V(), V(), V(), V(), JLArray(ones(T, 4, 5))
        @test (@inferred λmin_rayleigh(R, R0, d, P, T(1); mask=m)) isa T
        @test (@inferred λmin_rayleigh((R,), (R0,), (d,), (P,), T(1))) isa T
        @test (@inferred DynamicRelaxationTools.fdot((R,), (d,))) isa T
        p = DRParams(T; ardr=true, nrestart=1); set_λmax!(p, 2)
        @inferred update_dr_parameters!(p, R, R0, d, P, 2; mask=m)
    end
    @testset "GPU code path (JLArrays), $T" for T in (Float32, Float64)
        n = 33
        res = map((Array, JLArray)) do AT
            R, u, args, m = setup_poisson2D(AT, T, n)
            R0, d = similar(R), fill!(similar(R), 0)
            pc = diagonal_preconditioner(residual_poisson2D!, R, u, args...; mask=m, base=:zero, period=2)
            l  = λmax_lanczos(residual_poisson2D!, R, u, args...; mask=m, D=pc.D, k=30, base=:zero)
            out = map((; damped=(; nout=10), ardr=(; ardr=true, nrestart=5, nout=10))) do kw
                u2 = copy(u)
                p  = DRParams(T; s=pc.s, kw...)
                set_λmax!(p, l.λmax)
                it = dr_solve!(residual_poisson2D!, R, R0, u2, d, pc.P, p, args...; tol=T == Float32 ? 1e-4 : 1e-10,
                               itmax=50_000, mask=m)
                @test eltype(u2) == T && typeof(p.α) == T
                (; it, u=Array(u2), λmin=p.λmin)
            end
            out
        end
        cpu, gpu = res
        for k in (:damped, :ardr)
            @test gpu[k].it < 50_000
            @test abs(gpu[k].it - cpu[k].it) <= 20                                   # same iteration, up to rounding
            @test gpu[k].u ≈ cpu[k].u rtol = (T == Float32 ? 1e-3 : 1e-8)
        end
        @test gpu.damped.λmin ≈ cpu.damped.λmin rtol = (T == Float32 ? 0.05 : 1e-6)
    end
end
