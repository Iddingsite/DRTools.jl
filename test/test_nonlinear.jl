# Relaxation of nonlinear quantities: rules, type stability and allocations, tuples, JLArrays, and a DR solve of a
# nonlinear 1D Poisson problem (shear-thinning conductivity, as in AutoTuningGMD/1D/Poisson1D_NonLinear.jl).

using JLArrays

# -(k(u') u')' = 0, u(-1/2) = 1, u(1/2) = 2, k = k_ref ((u')² + ε²)^((1/n - 1)/2) + k_ref
function nl_poisson_setup(ncx; n=1.5)
    Δx = 1 / ncx
    xv = LinRange(-0.5, 0.5, ncx + 1)
    k_ref = @. 1 + 100 * ((1 + exp(-200 * (xv + 0.1)))^(-1) - (1 + exp(-200 * (xv - 0.1)))^(-1))
    return (; ncx, Δx, n, k_ref, k=copy(k_ref), kt=similar(k_ref), q=zeros(ncx + 1), ∂u∂x=zeros(ncx + 1))
end
function nl_coefficient!(k, ∂u∂x, u, w)
    ∂u∂x .= diff(u) ./ w.Δx
    k    .= w.k_ref .* (∂u∂x .^ 2 .+ 1e-12) .^ ((1 / w.n - 1) / 2) .+ w.k_ref
    return k
end
"Residual with the coefficient frozen (update = false) or relaxed towards k(u) (update = true)."
function nl_residual!(R, x, w, update, rel)
    u = parent(x)
    u[1] = 2 * 1.0 - u[2]; u[end] = 2 * 2.0 - u[end-1]
    if update
        nl_coefficient!(w.kt, w.∂u∂x, u, w)
        rel === nothing ? (w.k .= w.kt) : relax!(w.k, w.kt, rel)
    end
    w.q .= .-w.k .* diff(u) ./ w.Δx
    R .= .-diff(w.q) ./ w.Δx
    return nothing
end
"DR solve (AR-DR, 𝐶 = 0.9): λmax every 100 iterations, diagonal every `pevery`. Returns the iteration count."
function nl_poisson_solve(; ncx=200, rel=nothing, pevery=20, tol=1e-8, itmax=200_000)
    w = nl_poisson_setup(ncx)
    u = zeros(ncx + 2); x = view(u, 2:ncx+1)
    R, R0, d = zeros(ncx), zeros(ncx), zeros(ncx)
    nl_coefficient!(w.k, w.∂u∂x, u, w)
    frozen!(R, x, w) = nl_residual!(R, x, w, false, nothing)
    pc = diagonal_preconditioner(frozen!, R, x, w)
    p  = DRParams(; s=pc.s, 𝐶=0.9, ardr=true, nrestart=10, nout=100)
    set_λmax!(p, λmax_lanczos(frozen!, R, x, w; D=pc.D, k=20, bound=:ritz).λmax)
    r0 = 1.0
    for iter in 1:itmax
        nl_residual!(R, x, w, true, rel)
        iter == 1 && (r0 = norm(R))
        update_dr_parameters!(p, R, R0, d, pc.P, iter)
        dr_update!(x, d, R, pc.P, p)
        if mod(iter, 100) == 0
            norm(R) / r0 < tol && return iter
            pc = diagonal_preconditioner(frozen!, R, x, w)
            set_λmax!(p, λmax_lanczos(frozen!, R, x, w; D=pc.D, k=20, bound=:ritz).λmax)
        elseif mod(iter, pevery) == 0
            pc = diagonal_preconditioner(frozen!, R, x, w)
        end
    end
    return itmax
end

@testset "Relaxation of nonlinear quantities" begin
    @testset "rules ($T)" for T in (Float64, Float32)
        x, y = T[0, 1, 4, -1, 2], T[2, 0, 1, 3, 8]
        lin = Relaxation(T; mode=:linear, θ=0.5)
        ex  = Relaxation(T; mode=:exponential, θ=0.5)
        @test lin.θ isa T && !lin.exponential && ex.exponential
        @test relax!(copy(x), y, lin) ≈ x .+ T(0.5) .* (y .- x)
        @test relax!(copy(x), y, ex) ≈ T[1, 0.5, 2, 1, 4]          # geometric where x, y > 0; linear elsewhere
        @test relax!(T[1, 3], T[5, 7], Relaxation(T; θ=1)) == T[5, 7]
        @test relax!(T[1e-3], T[1e3], Relaxation(T; mode=:exponential, θ=0.5))[1] ≈ 1        # half way in log
        @test relax!(T[1], T[2], Relaxation(T; θ=1.5))[1] ≈ T(2.5)                           # over-relaxation
        @test_throws ArgumentError Relaxation(; mode=:other)
        @test_throws ArgumentError Relaxation(; θ=0)
        @test_throws ArgumentError Relaxation(; θ=2)
    end

    @testset "tuples, Float32 θ on Float64 fields" begin
        a, b = ([1.0, 2.0], [4.0]), ([3.0, 2.0], [16.0])
        relax!(a, b, Relaxation(Float32; mode=:exponential, θ=0.5))
        @test a[1] ≈ [sqrt(3.0), 2.0] && a[2] ≈ [8.0]
    end

    @testset "no allocation, type stability ($T)" for T in (Float64, Float32)
        x, y = rand(T, 64) .+ T(0.1), rand(T, 64) .+ T(0.1)
        for mode in (:linear, :exponential)
            r = Relaxation(T; mode, θ=0.7)
            @inferred relax!(x, y, r)
            @test allocs(relax!, x, y, r) <= ALLOC_LIMIT
            xt, yt = (x, view(rand(T, 10, 10), 2:9, 2:9)), (y, rand(T, 8, 8) .+ T(0.1))   # tuple with a view
            @inferred relax!(xt, yt, r)
            @test allocs(relax!, xt, yt, r) <= ALLOC_LIMIT
        end
    end

    @testset "JLArrays ($T)" for T in (Float32, Float64)
        x, y = rand(T, 16) .+ T(0.1), rand(T, 16) .+ T(0.1)
        for mode in (:linear, :exponential)
            r = Relaxation(T; mode, θ=0.5)
            @test Array(relax!(JLArray(x), JLArray(y), r)) ≈ relax!(copy(x), y, r)
        end
    end

    @testset "nonlinear 1D Poisson: relaxed coefficient" begin
        it_full = nl_poisson_solve()                                            # k ← k(u) at each iteration
        it_lin  = nl_poisson_solve(; rel=Relaxation(; mode=:linear, θ=0.5))
        it_exp  = nl_poisson_solve(; rel=Relaxation(; mode=:exponential, θ=0.5))
        @test it_full < 200_000 && it_lin < 200_000 && it_exp < 200_000          # all converge
        @test it_lin < it_full && it_exp < it_full                              # relaxation: fewer iterations
    end
end
