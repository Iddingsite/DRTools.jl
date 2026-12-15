# Stopping criteria: measures and their combination, tuples, masks, references, JLArrays, and DR solves of the 1D
# Poisson problem at several resolutions (true error at the stop, compared with the direct solution).

using JLArrays

"DR solve of the 1D Poisson prototype; at every iteration: the stopping error and the true relative error (RMS)."
function stop_poisson1D(ncx; sc, b=0.0, uBC=(W=1.0, E=2.0), itmax=200_000, ardr=false)
    R, x, args = setup_poisson1D(ncx)
    q, k, bb, _, Δx = args
    bb .= b
    args = (q, k, bb, uBC, Δx)
    A  = dense_jacobian(residual_poisson1D!, R, x, args...)
    x .= 0; residual_poisson1D!(R, x, args...)
    xs = -(A \ R)                                       # R = A x + R(0)
    pc = diagonal_preconditioner(residual_poisson1D!, R, x, args...)
    dr = DRParams(; nout=10, s=pc.s, ardr, nrestart=5)
    set_λmax!(dr, λmax_lanczos(residual_poisson1D!, R, x, args...; D=pc.D, k=30, bound=:ritz).λmax)
    R0, v = zero(R), zero(R)
    reset_reference!(sc)
    for iter in 1:itmax
        residual_poisson1D!(R, x, args...)
        update_dr_parameters!(dr, R, R0, v, pc.P, iter)
        if mod(iter, 10) == 0
            residual_error!(sc, R; x, P=pc.P, λmin=dr.λmin)
            sc.converged && return (; iter, e=norm(x .- xs) / norm(xs))
        elseif iter == 1
            residual_error!(sc, R; x, P=pc.P, λmin=dr.λmin)    # reference: first residual
        end
        dr_update!(x, v, R, pc.P, dr)
    end
    return (; iter=itmax, e=norm(x .- xs) / norm(xs))
end

@testset "Stopping criteria" begin
    @testset "measures and combination" begin
        R  = fill(2.0, 100)                                # ‖R‖ = 20, rms = 2
        sc = StoppingCriterion()                           # rtol = atol = 1e-6
        set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 0.5e6               # min(rel = 0.5, abs = 2) / tol
        @test sc.rel[1] ≈ 0.5 && sc.abs[1] ≈ 2.0 && sc.est[1] == Inf && !sc.converged
        sc = StoppingCriterion(; atol=1.0, measures=:abs, scale=4.0)
        @test residual_error!(sc, R) ≈ 0.5 && sc.converged && sc.rel[1] == Inf
        # Tuple of fields: max over fields of the min over measures, scale per field
        sc = StoppingCriterion(; rtol=1.0, scale=(1.0, 10.0))
        set_reference!(sc, (1.0, 1.0))
        @test residual_error!(sc, (fill(1e-2, 4), fill(1.0, 9))) ≈ 0.1    # field 1: min(0.02, 0.01); field 2: min(3, 0.1)
        @test sc.abs ≈ [1e-2, 0.1] && sc.rel ≈ [0.02, 3.0]
        # Reference from the first residual, reset
        sc = StoppingCriterion(; rtol=1.0, measures=:rel)
        @test residual_error!(sc, fill(3.0, 5)) == 1.0
        @test residual_error!(sc, fill(0.3, 5)) ≈ 0.1
        reset_reference!(sc)
        @test residual_error!(sc, fill(0.3, 5)) == 1.0
        set_reference!(sc, fill(0.6, 5))
        @test residual_error!(sc, fill(0.3, 5)) ≈ 0.5
        # Mask: excluded entries do not count in norms and sizes
        R = [1.0, 1.0, 1e6, 1.0]; m = [1, 1, 0, 1]
        sc = StoppingCriterion(; atol=1.0, measures=:abs)
        @test residual_error!(sc, R; mask=m) ≈ 1.0
        # Zero reference
        sc = StoppingCriterion(; rtol=1.0, measures=:rel); set_reference!(sc, 0.0)
        @test residual_error!(sc, zeros(3)) == 0.0 && residual_error!(sc, ones(3)) == Inf
        # :est: rms(D⁻¹R)/(λmin rms(x)); not used while λmin is unknown
        sc = StoppingCriterion(; atol=1.0, measures=(:abs, :est))
        @test residual_error!(sc, fill(2.0, 4); x=fill(10.0, 4), P=fill(4.0, 4), λmin=0.1) ≈ 0.5
        @test residual_error!(sc, fill(2.0, 4); x=fill(10.0, 4), P=fill(4.0, 4), λmin=0.0) ≈ 2.0
        @test_throws ArgumentError residual_error!(sc, fill(2.0, 4))
        # Separate tolerances: rel = 0.5, abs = 2
        R = fill(2.0, 100)
        sc = StoppingCriterion(; rtol=0.1, atol=4.0); set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 0.5 && sc.converged          # min(0.5/0.1, 2/4)
        sc = StoppingCriterion(; rtol=1.0, atol=1.0); set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 0.5 && sc.converged
        # A zero tolerance switches its measures off
        sc = StoppingCriterion(; rtol=0.0, atol=4.0); set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 0.5 && sc.rel[1] ≈ 0.5
        sc = StoppingCriterion(; rtol=1.0, atol=0.0); set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 0.5
        sc = StoppingCriterion(; rtol=0.1, atol=0.0); set_reference!(sc, 40.0)
        @test residual_error!(sc, R) ≈ 5.0 && !sc.converged
        # Arguments
        @test_throws ArgumentError StoppingCriterion(; rtol=-1.0)
        @test_throws ArgumentError StoppingCriterion(; rtol=0.0)
        @test_throws ArgumentError StoppingCriterion(; atol=0.0, measures=(:abs, :est))
        @test_throws ArgumentError StoppingCriterion(; measures=:rate, window=0)
        @test_throws ArgumentError StoppingCriterion(; measures=(:rel, :foo))
        @test_throws ArgumentError StoppingCriterion(; measures=())
        @test_throws ArgumentError StoppingCriterion(; scale=-1.0)
        @test_throws ArgumentError residual_error!(StoppingCriterion(; scale=(1.0, 1.0)), ones(3))
    end

    @testset ":rate" begin
        # Linear convergence x_k = x* + e r^k, R_k = r^k R_0: the estimate is the true error at the end of each window
        xs, e, R0, r = fill(2.0, 8), fill(1.0, 8), fill(3.0, 8), 0.9
        sc = StoppingCriterion(; atol=1e-3, measures=:rate, window=5)
        @test_throws ArgumentError residual_error!(sc, R0)
        errs = Float64[]
        for k in 0:40
            x = xs .+ e .* r^k
            residual_error!(sc, r^k .* R0; x)
            k < 5 && @test sc.rate[1] == Inf                       # first window
            k > 0 && k % 5 == 0 && @test sc.rate[1] ≈ norm(x .- xs) / norm(x) rtol=1e-10
            push!(errs, sc.rate[1])
        end
        @test errs[8] == errs[6]                                    # kept between the ends of windows
        @test sc.converged == (norm(xs .+ e .* r^40 .- xs) / norm(xs .+ e .* r^40) <= 1e-3)
        # No decrease: Inf; restart of the window
        sc = StoppingCriterion(; measures=:rate, window=2)
        for k in 0:4
            residual_error!(sc, fill(1.0, 3); x=fill(Float64(k), 3))
        end
        @test sc.rate[1] == Inf
        sc = StoppingCriterion(; measures=:rate, window=1)
        residual_error!(sc, fill(1.0, 3); x=ones(3)); residual_error!(sc, fill(0.5, 3); x=fill(1.5, 3))
        @test sc.rate[1] ≈ 0.5 / 1.5                                # ρ = 1/2: |Δx| ρ/(1-ρ)/|x|
        reset_window!(sc)
        @test sc.rate[1] == Inf
        residual_error!(sc, fill(0.5, 3); x=fill(1.5, 3))
        @test sc.rate[1] == Inf
        # Tuple of fields with a mask
        sc = StoppingCriterion(; measures=(:rel, :rate), rtol=1e-9, window=1)
        m  = (ones(Int, 4), [1, 0, 1, 1])
        residual_error!(sc, (fill(1.0, 4), [1.0, 1e9, 1.0, 1.0]); x=(ones(4), [1.0, 7.0, 1.0, 1.0]), mask=m)
        residual_error!(sc, (fill(0.5, 4), [0.25, 1e9, 0.25, 0.25]); x=(fill(2.0, 4), [2.0, -7.0, 2.0, 2.0]), mask=m)
        @test sc.rate ≈ [0.5, 1/6]                                  # ρ = 1/2 and 1/4; masked entry ignored
    end

    @testset "JLArrays" begin
        R  = (JLArray(fill(1e-2, 4)), JLArray(fill(1.0, 9)))
        sc = StoppingCriterion(; rtol=1.0, scale=(1.0, 10.0), measures=(:rel, :abs, :est))
        set_reference!(sc, (1.0, 1.0))
        x  = (JLArray(ones(4)), JLArray(ones(9))); P = (JLArray(ones(4)), JLArray(ones(9)))
        @test residual_error!(sc, R; x, P, λmin=1.0) ≈ 0.1
        sc = StoppingCriterion(; rtol=1.0, scale=(1.0, 10.0)); set_reference!(sc, (1.0, 1.0))
        @test residual_error!(sc, R; mask=(JLArray([1, 1, 0, 1]), JLArray(ones(Int, 9)))) ≈ 0.1
        sc = StoppingCriterion(; measures=:rate, window=1)
        residual_error!(sc, JLArray(fill(1.0, 3)); x=JLArray(ones(3)))
        residual_error!(sc, JLArray(fill(0.5, 3)); x=JLArray(fill(1.5, 3)))
        @test sc.rate[1] ≈ 0.5 / 1.5
    end

    @testset "1D Poisson: consistency across resolutions" begin
        tol = 1e-6
        # Boundary-driven problem: the initial residual sits at the boundaries, so the relative measure stops early,
        # more so at high resolution; the scaled absolute measure and the error estimate do not depend on it
        r = [stop_poisson1D(n; sc=StoppingCriterion(; rtol=tol, measures=:rel)) for n in (100, 400)]
        @test r[2].e > 5 * r[1].e && r[2].e > 100 * tol
        r = [stop_poisson1D(n; sc=StoppingCriterion(; atol=tol, measures=:abs)) for n in (100, 400)]   # kc uc/L² = 1
        @test all(ri -> ri.e < tol, r)
        @test 2.5 < r[2].iter / r[1].iter < 6                                                   # DR: iter ∝ n
        r = [stop_poisson1D(n; sc=StoppingCriterion(; atol=tol, measures=:est)) for n in (100, 400)]
        @test all(ri -> tol / 100 < ri.e < tol, r)              # conservative: e ≤ tol (slowest-mode estimate)
        # Units: data × 10⁶. Plain RMS changes, the scaled RMS and the estimate do not
        s = 1e6
        a = stop_poisson1D(200; uBC=(W=s, E=2s), sc=StoppingCriterion(; atol=tol, measures=:abs, scale=s))
        b = stop_poisson1D(200; sc=StoppingCriterion(; atol=tol, measures=:abs))
        @test a.iter == b.iter
        @test a.e ≈ b.e rtol=1e-4
        a = stop_poisson1D(200; uBC=(W=s, E=2s), sc=StoppingCriterion(; atol=tol, measures=:est))
        b = stop_poisson1D(200; sc=StoppingCriterion(; atol=tol, measures=:est))
        @test a.iter == b.iter
        # Default (:rel, :abs): met by the first of the two
        a = stop_poisson1D(200; sc=StoppingCriterion(; rtol=tol))
        b = stop_poisson1D(200; sc=StoppingCriterion(; rtol=tol, measures=:rel))
        @test a.iter == b.iter
        # :rate, without λmin: AR-DR and λ-based damping, stop near the true error (boundary-driven and source term)
        for ardr in (false, true), b in (0.0, 100.0)
            uBC = b == 0 ? (W=1.0, E=2.0) : (W=0.0, E=0.0)
            r = [stop_poisson1D(n; sc=StoppingCriterion(; atol=tol, measures=:rate), ardr, b, uBC) for n in (100, 400)]
            @test all(ri -> tol / 10 < ri.e < 1.5tol, r)
        end
        # Separate tolerances: a lower rtol leaves the stop to the scaled absolute measure
        a = stop_poisson1D(400; sc=StoppingCriterion(; rtol=tol^2, atol=tol))
        b = stop_poisson1D(400; sc=StoppingCriterion(; atol=tol, measures=:abs))
        @test a.iter == b.iter && a.e < tol
    end
end
