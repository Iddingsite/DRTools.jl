# Powell-Hestenes outer loop: stopping rule of the inner DR solve (PHControl), penalty parameter (ph_penalty), and a
# complete PH solve of the 2D Stokes prototype (balanced and fixed inner solves, new penalty vs a scalar penalty).

using JLArrays

@views pjump(q, Δx, Δy) = sqrt(sum(abs2, diff(q, dims=1)) / Δx^2 + sum(abs2, diff(q, dims=2)) / Δy^2)

"PH solve of the 2D Stokes prototype: returns (DR iterations, PH iterations, final global error)."
function ph_stokes2D(; ncx=32, mode=:balanced, penalty=:new, tol=1e-8)
    R, x, args, _ = setup_stokes2D(ncx)
    Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w = args
    penalty === :new && ph_penalty!(γ, ηc; γ_phy=ηb)
    Vx, Vy = parent(x[1]), parent(x[2])
    nx, ny = size(Pt)
    Vx .= LinRange(-0.5, 0.5, nx + 1) .* ones(1, ny + 2)
    Vy .= .-ones(nx + 2) .* LinRange(-0.5, 0.5, ny + 1)'
    foreach(c -> fill!(c, 0), x)
    R0, d = zeros_like(R), zeros_like(R)
    pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
    l  = λmax_lanczos(residual_stokes2D!, R, x, args...; D=pc.D, k=30, base=:zero)
    p  = DRParams(; s=pc.s, nout=20); set_λmax!(p, l.λmax)
    ph = PHControl(; mode, σ=0.3, rel_drop=1e-3)
    iter, err_glob, ePt, rV0, rP0 = 0, 1.0, 1.0, 0.0, 0.0
    for itPH in 1:200
        ph_begin!(ph, err_glob, ePt, tol)
        k = 0
        while !ph.converged && k < 50_000
            k += 1; iter += 1
            residual_stokes2D!(R, x, args...)
            update_dr_parameters!(p, R, R0, d, pc.P, iter)
            dr_update!(x, d, R, pc.P, p)
            if k == 1 || mod(iter, p.nout) == 0
                rV = fnorm2(R)
                rP = norm(w.Rp .* (1 .- γ ./ ηb))       # pressure residual after the PH update
                iter == 1 && (rV0 = rV; rP0 = rP)
                ePt      = rP / rP0
                err_glob = max(rV / rV0, ePt)
                err_glob < tol && break
                ph_check!(ph, rV / rV0, rV, ph.balanced ? pjump(γ .* w.Rp, Δx, Δy) : 0.0)
            end
        end
        Pt .+= γ .* w.Rp
        invalidate!(p)
        err_glob < tol && return (iter, itPH, err_glob)
    end
    return (iter, 200, err_glob)
end

@testset "Powell-Hestenes" begin
    @testset "PHControl: stopping rules ($T)" for T in (Float64, Float32)
        ph = PHControl(T; mode=:balanced, σ=0.3, rel_drop=1e-2)
        @test ph.σ isa T && ph.rel_drop isa T
        ph_begin!(ph, 1.0, 1e-2, 1e-8)                      # pressure not converged: balanced test
        @test ph.balanced && !ph.converged && iszero(ph.ϵ_dr)
        @test !ph_check!(ph, 1e-9, 1.0, 1.0)                # ‖R‖ > σ‖J‖, whatever err_dr
        @test ph_check!(ph, 1.0, 0.2, 1.0) && ph.converged  # ‖R‖ ≤ σ‖J‖
        @test ph_check!(ph, 1.0, (T(0.1), T(0.2)), (T(1), T(1)))
        @test !ph_check!(ph, 1.0, (T(0.1), T(0.4)), (T(1), T(1)))   # every block must pass
        ph_begin!(ph, 1e-3, 1e-9, 1e-8)                     # pressure converged: fixed relative drop
        @test !ph.balanced && !ph.converged && ph.ϵ_dr ≈ T(1e-5)
        @test !ph_check!(ph, 2e-5, 0.0, 1.0) && ph_check!(ph, 5e-6, 1.0, 0.0)
        fx = PHControl(T; mode=:fixed, rel_drop=0.1)
        ph_begin!(fx, 1.0, 1.0, 1e-8)
        @test !fx.balanced && ph_check!(fx, 0.05, 1.0, 0.0)
        @test_throws ArgumentError PHControl(; mode=:other)
        @test_throws ArgumentError PHControl(; σ=1.0)
        @test_throws ArgumentError PHControl(; rel_drop=0.0)
        @test_throws DimensionMismatch ph_check!(ph, 1.0, (1.0, 1.0), (1.0,))
    end

    @testset "ph_penalty ($T)" for T in (Float64, Float32)
        η = T[1e-3 1 1; 1 1 1e3; 1 1 1]                     # median 1
        @test ph_penalty(η) == T(2.5) .* max.(η, one(T))
        @test ph_penalty(η; f=4) == T(4) .* max.(η, one(T))
        @test ph_penalty(η; ηref=10) == T(2.5) .* max.(η, T(10))
        @test ph_penalty(η; γ_phy=T(5)) == min.(T(5), T(2.5) .* max.(η, one(T)))
        γphy = fill(T(1e4), 3, 3); γphy[1, 1] = T(1)
        γ = ph_penalty(η; γ_phy=γphy)
        @test γ[1, 1] == one(T) && γ[2, 3] == T(2500) && eltype(γ) == T
        @test DynamicRelaxationTools._median(T[3, 1, 2]) == 2 && DynamicRelaxationTools._median(T[4, 1, 3, 2]) == T(2.5)
    end

    @testset "no allocation, type stability ($T)" for T in (Float64, Float32)
        ph = PHControl(T)
        @inferred ph_begin!(ph, 1.0, 1.0, 1e-8)
        @inferred ph_check!(ph, 0.5, T(1), T(2))
        @inferred ph_check!(ph, 0.5, (T(1), T(2)), (T(3), T(4)))
        ph_begin!(ph, 1.0, 1.0, 1e-8); ph_check!(ph, 0.5, (T(1), T(2)), (T(3), T(4)))
        @test allocs(ph_begin!, ph, 1.0, 1.0, 1e-8) <= ALLOC_LIMIT
        @test allocs(ph_check!, ph, 0.5, (T(1), T(2)), (T(3), T(4))) <= ALLOC_LIMIT
        η, γ = rand(T, 16, 16) .+ T(0.5), zeros(T, 16, 16)
        pen!(γ, η, γp) = ph_penalty!(γ, η; ηref=1, γ_phy=γp)
        @test allocs(pen!, γ, η, T(2)) <= ALLOC_LIMIT
        @test allocs(pen!, γ, η, 2.0) <= ALLOC_LIMIT                                   # Float64 scalar cap
    end

    @testset "ph_penalty on JLArrays ($T)" for T in (Float32, Float64)
        η = rand(T, 8, 8) .+ T(0.1)
        γ = Array(ph_penalty(JLArray(η); γ_phy=T(1)))
        @test γ ≈ ph_penalty(η; γ_phy=T(1)) && eltype(γ) == T
        @test Array(ph_penalty(JLArray(η); γ_phy=1.0)) ≈ γ                         # Float64 scalar cap
    end

    @testset "2D Stokes prototype: PH solve" begin
        new_b = ph_stokes2D(; mode=:balanced, penalty=:new)
        new_f = ph_stokes2D(; mode=:fixed,    penalty=:new)
        old_f = ph_stokes2D(; mode=:fixed,    penalty=:old)     # γ = harmonic mean(ηb, 60 mean(η))
        @test new_b[3] < 1e-8 && new_f[3] < 1e-8 && old_f[3] < 1e-8
        @test new_f[1] < old_f[1]                                  # fewer DR iterations with the new penalty
        @test new_b[1] <= new_f[1]                                 # balanced inner solves: no oversolving
    end
end
