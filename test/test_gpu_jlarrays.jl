# GPU code paths without a GPU: JLArrays (GPUArrays' reference implementation, KernelAbstractions backend JLBackend,
# scalar indexing forbidden), in Float32 and Float64, against the same problems on plain CPU arrays.
using JLArrays, KernelAbstractions
JLArrays.allowscalar(false)
# JLBackend runs synchronously but does not define synchronize (JLArrays 0.4): test-only shim
hasmethod(KernelAbstractions.synchronize, Tuple{JLArrays.JLBackend}) ||
    (KernelAbstractions.synchronize(::JLArrays.JLBackend) = nothing)

"2D Poisson, variable coefficient, strong Dirichlet (boundary rows: R = 0, masked), as a KernelAbstractions kernel."
@kernel function poisson2D_kernel!(R, u, k, ih2)
    i, j = @index(Global, NTuple)
    nx, ny = size(u)
    @inbounds if 1 < i < nx && 1 < j < ny
        kW, kE = (k[i-1, j] + k[i, j]) / 2, (k[i+1, j] + k[i, j]) / 2
        kS, kN = (k[i, j-1] + k[i, j]) / 2, (k[i, j+1] + k[i, j]) / 2
        R[i, j] = -(kE * (u[i+1, j] - u[i, j]) - kW * (u[i, j] - u[i-1, j]) +
                    kN * (u[i, j+1] - u[i, j]) - kS * (u[i, j] - u[i, j-1])) * ih2
    else
        R[i, j] = zero(eltype(R))
    end
end
function residual_poisson2D!(R, u, k, ih2)
    poisson2D_kernel!(get_backend(u))(R, u, k, ih2; ndrange=size(u))
    return nothing
end

function setup_poisson2D(AT, T, n)
    xs = range(-1, 1, n)
    k  = [1 + 99 * (x^2 + y^2 < 0.3^2) for x in xs, y in xs]
    m  = ones(n, n); m[[1, n], :] .= 0; m[:, [1, n]] .= 0
    u  = [x + 2y for x in xs, y in xs]                        # non-zero state (Dirichlet values on the boundary)
    return AT(zeros(T, n, n)), AT(T.(u)), (AT(T.(k)), T((n - 1)^2)), AT(T.(m))
end

@testset "GPU code paths (JLArrays)" begin
    n = 33
    for T in (Float32, Float64)
        rt = T == Float32 ? 1e-4 : 1e-10
        @testset "KA residual, $T" begin
            ref, out = map((Array, JLArray)) do AT
                R, u, args, m = setup_poisson2D(AT, T, n)
                u0 = copy(u)
                pc = diagonal_preconditioner(residual_poisson2D!, R, u, args...; mask=m, base=:zero, period=2)
                g  = λmax_gershgorin(residual_poisson2D!, R, u, args...; mask=m, base=:zero)
                l  = λmax_lanczos(residual_poisson2D!, R, u, args...; mask=m, D=pc.D, k=30, base=:zero)
                @test u == u0                                    # state restored
                @test eltype(pc.P) == T && eltype(g.D) == T && eltype(l.u) == T
                @test pc.nres == 2 * 2 + 2                        # period 2 (5-point stencil): 4 colours
                (; P=Array(pc.P), D=Array(pc.D), Dg=Array(g.D), λG=g.λmax, θ=l.θ)
            end
            @test out.P ≈ ref.P rtol = rt
            @test out.D ≈ out.Dg rtol = rt                        # period 2 (diagonal) = period 3 (probe)
            @test all(out.P .> 0) && all(out.P[[1, n], :] .== 1)
            @test out.λG ≈ ref.λG rtol = rt
            @test out.θ ≈ ref.θ rtol = (T == Float32 ? 1e-3 : 1e-8)
            @test out.θ <= out.λG * (1 + 1e-6)
        end
        @testset "broadcast residual on device views (Stokes 2D), $T" begin
            R, x, args, _ = setup_stokes2D(16)
            gref = λmax_gershgorin(residual_stokes2D!, R, x, args...)
            dev(A) = JLArray(T.(A))
            Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w = args
            Vx, Vy = dev(parent(x[1])), dev(parent(x[2]))
            xd = (view(Vx, 2:size(Vx, 1)-1, 2:size(Vx, 2)-1), view(Vy, 2:size(Vy, 1)-1, 2:size(Vy, 2)-1))
            Rd = map(dev, R)
            ad = (dev(Pt), dev(ηc), dev(ηv), dev(ηb), dev(γ), T(Δx), T(Δy), comp, map(dev, w))
            pc = diagonal_preconditioner(residual_stokes2D!, Rd, xd, ad...; period=2)
            g  = λmax_gershgorin(residual_stokes2D!, Rd, xd, ad...)
            l  = λmax_lanczos(residual_stokes2D!, Rd, xd, ad...; D=pc.D, k=40)
            @test pc.s == -1 && pc.nres == 2 * 4 + 2
            @test all(c -> Array(pc.P[c]) ≈ -gref.D[c], 1:2)
            @test g.λmax ≈ gref.λmax rtol = rt
            @test l.θ ≈ 3.8866 rtol = 1e-3                        # exact λmax (dense, see runtests.jl)
        end
    end
    @testset "FSAI preconditioner, $T" for T in (Float32, Float64)
        rt = T == Float32 ? 1e-4 : 1e-10
        ref, out = map((Array, JLArray)) do AT
            R, u, args, m = setup_poisson2D(AT, T, n)
            f  = fsai_preconditioner(residual_poisson2D!, R, u, args...; mask=m)
            lw = LanczosWorkspace(R, u; k=20)
            l  = λmax_lanczos!(lw, residual_poisson2D!, R, u, args...; M=f.M, mask=m, k=20, bound=:ritz)
            p  = DRParams(T; s=f.s, nout=10); set_λmax!(p, l.λmax)
            v, R0 = zeros_like(u), zeros_like(R)
            for it in 1:40
                residual_poisson2D!(R, u, args...)
                update_dr_parameters!(p, R, R0, v, f.M, it; mask=m)
                dr_update!(u, v, R, f.M, p; mask=m)
            end
            z = zeros_like(u); fsai_mul!(z, f.M, R)
            (; g=Array(f.M.g[1]), gW=Array(f.M.gl[1][1]), gS=Array(f.M.gl[1][2]), u=Array(u), z=Array(z), λ=l.λmax,
               λmin=p.λmin, s=f.s, nres=f.nres)
        end
        @test out.s == ref.s && out.nres == ref.nres
        @test out.g ≈ ref.g rtol = rt
        @test out.gW ≈ ref.gW rtol = rt
        @test out.gS ≈ ref.gS rtol = rt
        @test out.λ ≈ ref.λ rtol = 10rt
        @test out.u ≈ ref.u rtol = 10rt
        @test out.z ≈ ref.z rtol = 100rt
    end
    @testset "multilevel preconditioner ($kind), $T" for T in (Float32, Float64), kind in (:bpx, :vcycle)
        # the V-cycle depends on ω = 1/λmax per level (Lanczos, sums in a backend-dependent order): looser match
        rt = T == Float32 ? 1e-4 : (kind === :bpx ? 1e-10 : 1e-7)
        ref, out = map((Array, JLArray)) do AT
            lv = [begin R, u, a, m = setup_poisson2D(AT, T, q); (; R, x=u, args=a, mask=m) end for q in (n, 17, 9)]
            R, u, args, m = setup_poisson2D(AT, T, n)
            M  = MultilevelPreconditioner(residual_poisson2D!, lv; layout=((:node, :node),), kind)
            l  = λmax_multilevel!(M; bound=:ritz)
            p  = DRParams(T; ardr=true, s=M.s[]); set_λmax!(p, l.λmax)
            v, R0 = zeros_like(u), zeros_like(R)
            residual_poisson2D!(R, u, args...); r0 = norm(Array(R))
            z = zeros_like(u); multilevel_apply!(z, M, R)                   # on the initial residual
            for it in 1:40
                residual_poisson2D!(R, u, args...)
                update_dr_parameters!(p, R, R0, v, M, it; mask=m)
                dr_update!(u, v, R, M, p; mask=m)
            end
            (; u=Array(u), z=Array(z), λ=l.θ, s=M.s[], r=norm(Array(R)) / r0)
        end
        @test out.s == ref.s
        @test out.λ ≈ ref.λ rtol = 10rt
        @test out.u ≈ ref.u rtol = 100rt
        @test out.z ≈ ref.z rtol = 10rt
        @test out.r < 1e-3                                                       # 40 iterations: converging
    end
    lin2, flux2 = ((:face, :cell), (:cell, :face)), ((:face, :cell_constant), (:cell_constant, :face))
    @testset "multilevel preconditioner on device views (Stokes 2D, $kind, $smoother), $T" for T in (Float32, Float64),
            (kind, smoother, lay) in ((:bpx, :jacobi, lin2), (:vcycle, :jacobi, lin2), (:bpx, :star, flux2),
                                      (:vcycle, :star, flux2), (:vcycle, :chebyshev_star, flux2))
        res = map((Array, JLArray)) do AT
            dev(A) = AT(T.(A))
            lv = map((16, 8, 4)) do q
                R, x, (Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w) = setup_stokes2D(q; comp=false)[1:3]
                Vx, Vy = dev(parent(x[1])), dev(parent(x[2]))
                xd = (view(Vx, 2:size(Vx, 1)-1, 2:size(Vx, 2)-1), view(Vy, 2:size(Vy, 1)-1, 2:size(Vy, 2)-1))
                (; R=map(dev, R), x=xd, args=(dev(Pt), dev(ηc), dev(ηv), dev(ηb), dev(γ), T(Δx), T(Δy), comp, map(dev, w)))
            end
            M = MultilevelPreconditioner(residual_stokes2D!, collect(lv); layout=lay, kind, smoother)
            r = map(c -> dev(sin.(reshape(1:length(c), size(c)))), lv[1].R)
            z = map(c -> dev(zeros(size(c))), lv[1].R); multilevel_apply!(z, M, r)
            (; z=map(Array, z), λ=λmax_multilevel!(M; bound=:ritz).θ)
        end
        rt = T == Float32 ? 1e-3 : (kind === :bpx ? 1e-9 : 1e-6)
        @test all(c -> isapprox(res[2].z[c], res[1].z[c]; rtol=rt), 1:2)
        @test res[2].λ ≈ res[1].λ rtol = rt
    end
end
