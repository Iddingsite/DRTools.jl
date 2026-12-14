# Initial guesses across time steps: Lagrange extrapolation of the previous solutions (Extrapolation), as the
# predictor of implicit ODE solvers, and a DR time loop on the 2D Stokes prototype.

using JLArrays

field_norm(R::Tuple) = sqrt(sum(c -> sum(abs2, c), R))

"Record the trajectory y(t), t = 1..k, through the extrapolation (y overwritten by each guess), as a time loop does."
function drive!(y, ex, traj, k)
    for t in 1:k
        t > 1 && extrapolate!(y, ex)
        foreach((yc, v) -> copyto!(yc, v), y isa Tuple ? y : (y,), traj(t) isa Tuple ? traj(t) : (traj(t),))
    end
    return y
end

"""
Time loop on the 2D Stokes prototype (pressure frozen): boundary velocity Vx = s(t) x, Vy = -s(t) y with
s(t) = 1 + 0.5 sin(t), t = 0.2k. Each step solved by AR-DR to ‖R‖ < tol · ‖R(step 1, x = 0)‖ (fixed scale).
`p = 0`: the plain solver; `p = 2, 3`: Extrapolation. Returns the iterations and the converged fields per step.
"""
function stokes_time_loop(p; ncx=32, nt=12, tol=1e-8, nchk=10)
    R, x, args, _ = setup_stokes2D(ncx)
    Vx, Vy = parent(x[1]), parent(x[2])
    nx, ny = size(args[1])
    xv, yv = LinRange(-0.5, 0.5, nx + 1), LinRange(-0.5, 0.5, ny + 1)
    # boundary values only (Dirichlet columns of Vx, rows of Vy); the interior is the solver's
    setbc!(s) = (Vx[1, :] .= s * xv[1]; Vx[end, :] .= s * xv[end]; Vy[:, 1] .= -s * yv[1]; Vy[:, end] .= -s * yv[end]; nothing)
    fill!(Vx, 0); fill!(Vy, 0); setbc!(1.0)
    pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
    l  = λmax_lanczos(residual_stokes2D!, R, x, args...; D=pc.D, k=30, base=:zero)
    dp = DRParams(; s=pc.s, ardr=true, nrestart=5); set_λmax!(dp, l.λmax)
    R0, d = zeros_like(R), zeros_like(R)
    ex = p > 0 ? Extrapolation(x; p) : nothing
    scale = 0.0
    iters, fields = Int[], Any[]
    for k in 1:nt
        k > 1 && ex !== nothing && extrapolate!(x, ex)          # x: the solution of step k - 1
        setbc!(1 + 0.5sin(0.2k))
        k == 1 && (residual_stokes2D!(R, x, args...); scale = field_norm(R))
        foreach(c -> fill!(c, 0), d); reset_ardr!(dp); invalidate!(dp)
        it = 0
        for iter in 1:200_000
            it = iter
            residual_stokes2D!(R, x, args...)
            (iter == 1 || mod(iter, nchk) == 0) && field_norm(R) / scale < tol && break
            update_dr_parameters!(dp, R, R0, d, pc.P, iter)
            dr_update!(x, d, R, pc.P, dp)
        end
        push!(iters, it); push!(fields, map(copy, x))
    end
    return iters, fields
end

"""
Sequence of steady problems (no time derivative) on a Q_p Poisson mesh (`test_fem_patch.jl`; nex × ney elements, coefficient 1 or 100 by blocks of 4 × 4
elements): load f = s(t) and Dirichlet u = s(t) y on the left edge, s(t) = 1 + 0.5 sin(t), t = 0.2k, as the Stokes
loop. Each step solved by AR-DR to ‖R‖ < tol · ‖R(step 1, u = 0)‖ on the free nodes. `pex = 0`: the plain solver.
"""
function fem_time_loop(pdeg, pex; nex=16, ney=16, nt=12, tol=1e-8, nchk=10)
    kel = [isodd(fld(i - 1, 4) + fld(j - 1, 4)) ? 100.0 : 1.0 for i in 1:nex, j in 1:ney]
    P = fem_patch(pdeg; nex, ney, hx=1 / nex, hy=1 / ney, kel)
    u, R, f = zeros(P.nnx, P.nny), zeros(P.nnx, P.nny), zeros(P.nnx, P.nny)
    yv = LinRange(0, 1, P.nny)
    setload!(s) = (f .= s / (nex * ney); u[1, :] .= s .* yv; nothing)
    args = (P.conn, P.Kel, f)
    setload!(1.0)
    pc = diagonal_preconditioner(residual_fem!, R, u, args...; mask=P.mask, period=pdeg + 1)
    l  = λmax_lanczos(residual_fem!, R, u, args...; mask=P.mask, D=pc.D, k=30)
    dp = DRParams(; s=pc.s, ardr=true, nrestart=5); set_λmax!(dp, l.λmax)
    R0, d = zero(R), zero(R)
    ex = pex > 0 ? Extrapolation(u; p=pex) : nothing
    rnorm() = norm(R .* P.mask)
    scale, iters, fields = 0.0, Int[], Matrix{Float64}[]
    for k in 1:nt
        k > 1 && ex !== nothing && extrapolate!(u, ex)
        setload!(1 + 0.5sin(0.2k))
        k == 1 && (residual_fem!(R, u, args...); scale = rnorm())
        fill!(d, 0); reset_ardr!(dp); invalidate!(dp)
        it = 0
        for iter in 1:500_000
            it = iter
            residual_fem!(R, u, args...)
            (iter == 1 || mod(iter, nchk) == 0) && rnorm() / scale < tol && break
            update_dr_parameters!(dp, R, R0, d, pc.P, iter; mask=P.mask)
            dr_update!(u, d, R, pc.P, dp; mask=P.mask)
        end
        push!(iters, it); push!(fields, copy(u))
    end
    return iters, fields
end

@testset "extrapolation" begin
    @testset "weights" begin
        @test lagrange_weights(1) == [1.0]
        @test lagrange_weights(2) == [2.0, -1.0]
        @test lagrange_weights(3) == [3.0, -3.0, 1.0]
        @test all(p -> sum(lagrange_weights(p)) ≈ 1, 1:6)
        @test_throws ArgumentError lagrange_weights(0)
    end

    @testset "Extrapolation: guesses" begin
        @test_throws ArgumentError Extrapolation(zeros(3); p=1)
        @test_throws ArgumentError Extrapolation(zeros(3); p=4)
        @test_throws MethodError Extrapolation(zeros(3); check=true)   # no acceptance test any more
        @test length(Extrapolation(zeros(3); p=2).old) == 1      # p - 1 extra copies
        @test length(Extrapolation(zeros(3); p=3).old) == 2

        # exact on polynomial trajectories of degree p - 1; tuple of fields of different sizes, the second a view
        a, b, c = (rand(5, 4), rand(3, 5)), (rand(5, 4), rand(3, 5)), (rand(5, 4), rand(3, 5))
        for (p, traj) in ((2, t -> map((ai, bi) -> ai .+ bi .* t, a, b)),
                          (3, t -> map((ai, bi, ci) -> ai .+ bi .* t .+ ci .* t^2, a, b, c)))
            A = zeros(6, 8)
            y = (zeros(5, 4), view(A, 2:4, 2:6))
            ex = Extrapolation(y; p)
            drive!(y, ex, traj, 6)
            @test extrapolate!(y, ex) == p
            @test all(map((u, v) -> isapprox(u, v; rtol=1e-12), y, traj(7)))
        end

        # short history: the order grows with the number of stored solutions, from 1 (the previous solution)
        y = zeros(3)
        ex = Extrapolation(y; p=3)
        y .= 1; @test extrapolate!(y, ex) == 1 && all(==(1), y)          # nothing stored yet: y unchanged
        y .= 2; @test extrapolate!(y, ex) == 2 && all(==(3), y)          # 2·2 - 1
        y .= 4; @test extrapolate!(y, ex) == 3 && all(==(3 * 4 - 3 * 2 + 1), y)

        # reset: the solution in y (a failed step) is not recorded, and the next guess is the previous solution
        y .= 5; reset_extrapolation!(ex)
        @test extrapolate!(y, ex) == 1 && all(==(5), y)                  # y not recorded
        y .= 6; @test extrapolate!(y, ex) == 1 && all(==(6), y)          # history restarts with this solution
        y .= 7; @test extrapolate!(y, ex) == 2 && all(==(8), y)

        # mask: fixed entries keep their value
        m = ones(5, 4); m[1, :] .= 0
        y = fill(1.0, 5, 4)
        ex = Extrapolation(y; p=2)
        y .= 1; extrapolate!(y, ex; mask=m)
        y .= 2; y[1, :] .= -7; extrapolate!(y, ex; mask=m)
        @test all(==(-7.0), y[1, :]) && all(==(3.0), y[2:end, :])

        # the history holds copies, not views of the solver's arrays
        P = rand(6, 6); yv = view(P, 2:5, 2:5)
        ex = Extrapolation(yv; p=2)
        extrapolate!(yv, ex); saved = copy(yv); P .= 0
        @test ex.old[1][1] == saved

        # Float32 fields
        y32 = zeros(Float32, 4)
        ex = Extrapolation(y32; p=3)
        drive!(y32, ex, t -> fill(Float32(t^2), 4), 3)
        @test extrapolate!(y32, ex) == 3 && eltype(y32) == Float32 && all(≈(16f0), y32)
    end

    @testset "Extrapolation: variable time steps" begin
        @test_throws ArgumentError Extrapolation(zeros(3); rmax=0.0)
        ts = [0.0, 1.0, 1.5, 3.5, 4.0, 4.6, 5.2]                      # irregular times, ratios ≤ 2 from step 4 on
        lin(t) = (fill(1.0 + 2t, 4), fill(-t, 3))
        quad(t) = (fill(1.0 + 2t - 0.3t^2, 4), fill(t^2, 3))
        for (p, f) in ((2, lin), (3, quad))
            y = map(zero, f(0.0)); ex = Extrapolation(y; p, rmax=Inf)
            for k in eachindex(ts)
                k > 1 && extrapolate!(y, ex; Δt=ts[k] - ts[k-1])
                foreach(copyto!, y, f(ts[k]))
            end
            @test extrapolate!(y, ex; Δt=0.7) == p
            @test all(map((u, v) -> isapprox(u, v; rtol=1e-12), y, f(ts[end] + 0.7)))   # exact at the new time
        end
        # equal-step weights on unequal steps are not exact (the reason for Δt)
        y = map(zero, lin(0.0)); ex = Extrapolation(y; p=2)
        for k in 2:3
            k > 2 && extrapolate!(y, ex); foreach(copyto!, y, lin(ts[k]))
        end
        extrapolate!(y, ex); @test !(y[1] ≈ lin(ts[3] + 0.7)[1])
        # cap: a step more than rmax times the previous one falls back to the previous solution
        y = map(zero, lin(0.0)); ex = Extrapolation(y; p=2, rmax=2.0)
        for (k, dt) in enumerate((1.0, 1.0))
            k > 1 && extrapolate!(y, ex; Δt=dt); foreach(copyto!, y, lin(Float64(k)))
        end
        @test extrapolate!(y, ex; Δt=3.0) == 1 && all(map(==, y, lin(2.0)))
        @test_throws ArgumentError extrapolate!(y, ex; Δt=-1.0)
    end

    @testset "Extrapolation: guards (review)" begin
        # p = 3 just after a step much smaller than the one before: nodes 0, -1, -1.001 would amplify noise ~4000×
        lin(t) = fill(1.0 + 2t, 4)
        y = zeros(4); ex = Extrapolation(y; p=3, rmax=2.0)
        t = 0.0
        for (k, dt) in enumerate((1.0, 1e-3, 1.0))                     # the step 1e-3 → 1 itself falls back (r > rmax)
            k > 1 && extrapolate!(y, ex; Δt=dt)
            t += dt; y .= lin(t) .+ 1e-8 .* randn(4)
        end
        @test extrapolate!(y, ex; Δt=1.0) == 2                       # nodes 0, -1, -1.001: not 3 (Δt_{k-1}/Δt_{k-2} = 1000)
        @test maximum(abs, y .- lin(t + 1.0)) < 1e-6
        # y must match the fields the extrapolation was built for
        ex = Extrapolation(zeros(3); p=2)
        extrapolate!(zeros(3), ex)
        @test_throws DimensionMismatch extrapolate!(zeros(5), ex)
        ex2 = Extrapolation((zeros(3), zeros(2)); p=2)
        @test_throws ArgumentError extrapolate!((zeros(3),), ex2)
        # Δt at every call or at none
        y = zeros(3); ex = Extrapolation(y; p=2)
        extrapolate!(y, ex; Δt=0.01)
        @test_throws ArgumentError extrapolate!(y, ex)
        y = zeros(3); ex = Extrapolation(y; p=2)
        extrapolate!(y, ex)
        @test_throws ArgumentError extrapolate!(y, ex; Δt=0.5)
        reset_extrapolation!(ex)                                       # a reset may switch
        @test extrapolate!(y, ex; Δt=0.5) == 1
    end

    @testset "Extrapolation: restore the previous solution" begin
        y = (fill(1.0, 3), fill(10.0, 2)); ex = Extrapolation(y; p=2)
        @test !restore_previous!(y, ex)                                 # nothing stored yet
        extrapolate!(y, ex)                                             # stores (1, 10)
        y[1] .= 2; y[2] .= 20
        extrapolate!(y, ex)                                             # stores (2, 20), guess (3, 30)
        @test y[1] == fill(3.0, 3)
        @test restore_previous!(y, ex) && y[1] == fill(2.0, 3) && y[2] == fill(20.0, 2)
        y[1] .= 2.5                                                     # the retried solve converges elsewhere
        @test extrapolate!(y, ex) == 2 && y[1] ≈ fill(3.0, 3)           # history: (2, 20) then (2.5, …)
        @test_throws DimensionMismatch restore_previous!((zeros(4), zeros(2)), ex)
        yJ = (JLArray(fill(1.0f0, 3)),); exJ = Extrapolation(yJ; p=3)
        extrapolate!(yJ, exJ); copyto!(yJ[1], fill(2.0f0, 3)); extrapolate!(yJ, exJ)
        @test restore_previous!(yJ, exJ) && Array(yJ[1]) == fill(2.0f0, 3)
    end

    @testset "Extrapolation: JLArrays" begin
        for T in (Float32, Float64)
            y = (JLArray(zeros(T, 5, 4)), JLArray(zeros(T, 3)))
            ex = Extrapolation(y; p=3)
            for t in 1:5
                t > 1 && extrapolate!(y, ex)
                copyto!(y[1], fill(T(t^2), 5, 4)); copyto!(y[2], fill(T(2t), 3))
            end
            @test extrapolate!(y, ex) == 3
            @test all(≈(T(36)), Array(y[1])) && all(≈(T(12)), Array(y[2]))
        end
    end

    @testset "Extrapolation: no allocation, type stability" begin
        for T in (Float64, Float32), p in (2, 3)
            y = (rand(T, 8, 7), view(rand(T, 9, 9), 2:8, 2:8))
            m = (ones(T, 8, 7), ones(T, 7, 7))
            ex = Extrapolation(y; p)
            for _ in 1:6
                extrapolate!(y, ex)
            end
            pm!(y, ex, m) = extrapolate!(y, ex; mask=m)
            pt!(y, ex) = extrapolate!(y, ex; Δt=0.9)
            @inferred extrapolate!(y, ex)
            ext = Extrapolation(y; p)                                    # Δt at every call: its own extrapolation
            foreach(_ -> pt!(y, ext), 1:6)
            @test allocs(pt!, y, ext) <= ALLOC_LIMIT
            @test allocs(extrapolate!, y, ex) <= ALLOC_LIMIT
            @test allocs(pm!, y, ex, m) <= ALLOC_LIMIT
        end
    end

    @testset "time loop (2D Stokes prototype)" begin
        it_plain, f_plain = stokes_time_loop(0)
        _, f_tight = stokes_time_loop(0; tol=1e-11)                    # the solution, to measure the errors
        err(f) = maximum(k -> maximum(map((a, b) -> norm(a - b) / norm(b), f[k], f_tight[k])), eachindex(f))
        for p in (2, 3)
            its, fs = stokes_time_loop(p)
            @test err(fs) <= 3 * err(f_plain)                          # as accurate as the plain solver
            @test sum(its) <= 0.9 * sum(it_plain)                      # fewer DR iterations in total
            @info "time loop, 2D Stokes prototype" p sum(it_plain) sum(its)
        end
    end
    @testset "time loop (Q$pdeg finite elements)" for pdeg in (1, 2)
        it_plain, f_plain = fem_time_loop(pdeg, 0)
        _, f_tight = fem_time_loop(pdeg, 0; tol=1e-11)
        err(f) = maximum(k -> norm(f[k] - f_tight[k]) / norm(f_tight[k]), eachindex(f))
        for pex in (2, 3)
            its, fs = fem_time_loop(pdeg, pex)
            @test err(fs) <= 3 * err(f_plain)
            @test sum(its) < sum(it_plain)
            @info "time loop, Q$pdeg finite elements" pex sum(it_plain) sum(its)
        end
    end
end
