# Vertex patches: dense additive Schwarz reference, λmax of M⁻¹A, DR solves (void inclusion vs a direct solve), masks,
# GPU path (JLArrays), allocations.

"Dense additive Schwarz M⁻¹ = Σ_vertices Pᵀ (s P A Pᵀ)⁻¹ P from the dense Jacobian A (columns in vcat(vec.(x)) order)."
function dense_patches(A, x, s; mask=nothing)
    Vx, Vy = x
    ncx, ncy = size(Vy, 1), size(Vx, 2)
    sx, sy = (ncx + 1 - size(Vx, 1)) ÷ 2, (ncy + 1 - size(Vy, 2)) ÷ 2
    Lx, Ly = LinearIndices(size(Vx)), LinearIndices(size(Vy)) .+ length(Vx)
    unk(f, a, b) = f == 1 ? (1 <= a <= size(Vx, 1) && 1 <= b <= size(Vx, 2) && (mask === nothing || mask[1][a, b] != 0)) :
                            (1 <= a <= size(Vy, 1) && 1 <= b <= size(Vy, 2) && (mask === nothing || mask[2][a, b] != 0))
    N = length(Vx) + length(Vy)
    Mi = zeros(N, N)
    for j in 1:ncy+1, i in 1:ncx+1
        m = Int[]
        for (f, a, b) in ((1, i - sx, j - 1), (1, i - sx, j), (2, i - 1, j - sy), (2, i, j - sy))
            unk(f, a, b) && push!(m, f == 1 ? Lx[a, b] : Ly[a, b])
        end
        isempty(m) && continue
        Ab = s .* A[m, m]
        Mi[m, m] .+= inv((Ab + Ab') / 2)
    end
    return Mi
end
flat(t) = vcat(vec.(Array.(t))...)
"AR-DR iterations to ‖R‖ ≤ tol ‖R₀‖ with the preconditioner P (Jacobi vector or StarPatches) and λmax."
function ardr_solve!(res!, R, x, args, P, s, λ; mask=nothing, tol=1e-8, itmax=200_000)
    p = DRParams(eltype(R[1]); s, ardr=true, nrestart=5); set_λmax!(p, 1.02λ)
    d, R0 = zeros_like(R), zeros_like(R)
    res!(R, x, args...); n0 = sqrt(sum(c -> sum(abs2, c), R))
    for it in 1:itmax
        res!(R, x, args...)
        mod(it, 10) == 0 && sqrt(sum(c -> sum(abs2, c), R)) <= tol * n0 && return it
        update_dr_parameters!(p, R, R0, d, P, it; mask)
        dr_update!(x, d, R, P, p; mask)
    end
    return itmax
end

@testset "vertex patches" begin
    @testset "solve and DR update = dense additive Schwarz (interior and full layouts)" begin
        R, x, args, _ = setup_stokes2D(10, 8; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes2D!, R, x, args...)
        l = patch_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
        @test l.s == -1 && l.nres == 2 + 6 + 6
        Mi = dense_patches(A, x, l.s)
        r = (reshape(sin.(1:length(R[1])), size(R[1])), reshape(cos.(1:length(R[2])), size(R[2])))
        z = zeros_like(r)
        patch_solve!(z, l.M, r)
        @test flat(z) ≈ Mi * flat(r) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 4.0)
        d = map(c -> rand(size(c)...), r); d0 = map(copy, d); u = map(copy, x); u0 = map(copy, u)
        dr_update!(u, d, r, l.M, p)
        @test flat(d) ≈ p.β .* flat(d0) .- p.s .* (Mi * flat(r)) rtol = 1e-10
        @test flat(u) ≈ flat(u0) .+ p.α .* flat(d) rtol = 1e-10
        # full layout: Vx (ncx+1) × ncy, Vy ncx × (ncy+1), boundary nodes fixed by the mask (identity rows)
        Rf, xf, argsf, _ = setup_stokes2D(10, 8; ηi=1e-3, γfact=30.0)
        Vx, Vy = parent(xf[1]), parent(xf[2])
        xfull = (view(Vx, :, 2:9), view(Vy, 2:11, :))
        mfull = (ones(size(xfull[1])), ones(size(xfull[2])))
        mfull[1][[1, end], :] .= 0; mfull[2][:, [1, end]] .= 0
        function res_full!(Rr, X, a...)
            residual_stokes2D!((view(Rr[1], 2:10, :), view(Rr[2], :, 2:8)), (view(X[1], 2:10, :), view(X[2], :, 2:8)), a...)
            Rr[1][[1, end], :] .= 0; Rr[2][:, [1, end]] .= 0
            return nothing
        end
        Rfull = (zeros(size(xfull[1])), zeros(size(xfull[2])))
        Mf = StarPatches(Rfull, xfull)
        @test Mf.sh == (0, 0) && l.M.sh == (1, 1)
        @test l.M isa StarPatches{:vertex,2} && DynamicRelaxationTools.center(Mf) === :vertex
        patch_preconditioner!(Mf, res_full!, Rfull, xfull, argsf...; mask=mfull, base=:zero)
        rf = map(c -> rand(size(c)...), Rfull); zf = zeros_like(rf)
        patch_solve!(zf, Mf, rf; mask=mfull)
        Af = dense_jacobian(res_full!, Rfull, xfull, argsf...)
        @test flat(zf) ≈ dense_patches(Af, xfull, -1; mask=mfull) * flat(map((a, m) -> a .* m, rf, mfull)) rtol = 1e-10
        @test all(iszero, zf[1][[1, end], :]) && all(iszero, zf[2][:, [1, end]])
    end

    @testset "λmax of M⁻¹A (Lanczos, M⁻¹ inner product) and λmin Rayleigh quotient" begin
        R, x, args, _ = setup_stokes2D(12; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes2D!, R, x, args...)
        l = patch_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
        ev = sort(real.(eigvals(dense_patches(A, x, l.s) * (l.s .* A))))
        lz = λmax_lanczos(residual_stokes2D!, R, x, args...; M=l.M, k=60, base=:zero, bound=:ritz)
        @test lz.λmax ≈ ev[end] rtol = 1e-3                           # no reorthogonalisation
        @test 3 < ev[end] < 4.5                                       # overlap of the patches
        @test λmax_lanczos(residual_stokes2D!, R, x, args...; M=l.M, k=20, base=:zero).λmax >= ev[end] * (1 - 1e-3)
        # warm restart from the Ritz vector (as DR solvers refresh λmax): consistent start, the sharp bound holds
        lw = LanczosWorkspace(R, x; k=20)
        l20 = λmax_lanczos!(lw, residual_stokes2D!, R, x, args...; M=l.M, k=20, base=:zero)
        l5  = λmax_lanczos!(lw, residual_stokes2D!, R, x, args...; M=l.M, k=5, v0=map(copy, l20.u), base=:zero, bound=:sharp)
        @test l5.λmax >= ev[end] * (1 - 1e-3)
        @test l5.θ >= l20.θ * (1 - 1e-3)                              # starts where the cold run ended
        # Rayleigh quotient of an eigenvector of M⁻¹A: its eigenvalue
        F = eigen(dense_patches(A, x, l.s) * (l.s .* A)); i = argmin(abs.(F.values .- ev[1]))
        vmin = real.(F.vectors[:, i]); n1 = length(x[1])
        d = (reshape(vmin[1:n1], size(x[1])), reshape(vmin[n1+1:end], size(x[2])))
        Rd = (reshape(l.s .* (A * vmin)[1:n1], size(x[1])), reshape(l.s .* (A * vmin)[n1+1:end], size(x[2])))
        @test λmin_rayleigh(Rd, zeros_like(Rd), d, l.M, 1.0) ≈ ev[1] rtol = 1e-6
    end

    @testset "DR solves: void inclusion converged inside (Jacobi does not)" begin
        # weak inclusion η = 1e-6, penalty γ ≈ 30 mean(η): γ/η ≈ 1e7 inside
        R, x, args, _ = setup_stokes2D(24; ηi=1e-6, γfact=30.0)
        Vx, Vy = parent(x[1]), parent(x[2])                           # pure shear on the boundary nodes
        Vx .= LinRange(-0.5, 0.5, 25) .* ones(1, 26); Vy .= .-ones(26) .* LinRange(-0.5, 0.5, 25)'
        foreach(c -> fill!(c, 0), x)
        A = dense_jacobian(residual_stokes2D!, R, x, args...)
        foreach(c -> fill!(c, 0), x); residual_stokes2D!(R, x, args...); b = flat(R)
        vstar = -(A \ b)                                              # R = R(0) + A v = 0
        n = 24; xs = LinRange(-0.5 + 0.5 / n, 0.5 - 0.5 / n, n); xv = LinRange(-0.5, 0.5, n + 1)
        inside = vcat(vec([xv[i+1]^2 + xs[j]^2 < 0.15^2 for i in 1:n-1, j in 1:n]),
                      vec([xs[i]^2 + xv[j+1]^2 < 0.15^2 for i in 1:n, j in 1:n-1]))
        err(v) = (norm((v .- vstar)[inside]) / norm(vstar), norm((v .- vstar)[.!inside]) / norm(vstar))
        pc = diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero, period=3)
        λJ = λmax_lanczos(residual_stokes2D!, R, x, args...; D=pc.D, k=60, base=:zero).λmax
        itJ = ardr_solve!(residual_stokes2D!, R, x, args, pc.P, pc.s, λJ; tol=1e-10)
        eJ = err(flat(x))
        foreach(c -> fill!(c, 0), x)
        l = patch_preconditioner(residual_stokes2D!, R, x, args...; base=:zero)
        λP = λmax_lanczos(residual_stokes2D!, R, x, args...; M=l.M, k=40, base=:zero).λmax
        itP = ardr_solve!(residual_stokes2D!, R, x, args, l.M, l.s, λP; tol=1e-10)
        eP = err(flat(x))
        @test itP < 200_000 && itJ < 200_000
        @test eP[1] < 1e-6 && eP[2] < 1e-6                           # patches: converged everywhere
        @test eJ[1] > 100 * eP[1]                                     # Jacobi: not inside the inclusion
        @test itP < itJ
        # λ-based damping (λmin from the Rayleigh quotient in the A inner product) also converges
        foreach(c -> fill!(c, 0), x)
        p = DRParams(; s=l.s, ardr=false, c_fact=0.5); set_λmax!(p, 1.02λP)
        d, R0 = zeros_like(R), zeros_like(R)
        residual_stokes2D!(R, x, args...); n0 = sqrt(sum(c -> sum(abs2, c), R)); itD = 0
        for it in 1:100_000
            residual_stokes2D!(R, x, args...)
            itD = it
            sqrt(sum(c -> sum(abs2, c), R)) <= 1e-8 * n0 && break
            update_dr_parameters!(p, R, R0, d, l.M, it)
            dr_update!(x, d, R, l.M, p)
        end
        @test itD < 100_000 && p.λmin > 0
    end

    @testset "masks, arguments" begin
        R, x, args, _ = setup_stokes2D(10; ηi=1e-3)
        m = (ones(size(x[1])), ones(size(x[2]))); m[1][3, 4] = 0; m[2][5, 2] = 0
        l = patch_preconditioner(residual_stokes2D!, R, x, args...; mask=m, base=:zero)
        A = dense_jacobian(residual_stokes2D!, R, x, args...)
        r = map(c -> rand(size(c)...), R); z = zeros_like(r)
        patch_solve!(z, l.M, r; mask=m)
        @test z[1][3, 4] == 0 && z[2][5, 2] == 0
        @test flat(z) ≈ dense_patches(A, x, l.s; mask=m) * flat(map((a, mm) -> a .* mm, r, m)) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 4.0)
        u = map(copy, x); d = map(c -> ones(size(c)), x)
        dr_update!(u, d, r, l.M, p; mask=m)
        @test d[1][3, 4] == 0 && u[1][3, 4] == x[1][3, 4] && d[2][5, 2] == 0
        # positive diagonal but indefinite blocks (strong Vx-Vx couplings across a vertex): an error, not a silent blow-up
        c = 3 * maximum(abs, diagonal_preconditioner(residual_stokes2D!, R, x, args...; base=:zero).D[1])
        function res_indef!(Rr, X, a...)
            residual_stokes2D!(Rr, X, a...)
            Rr[1][:, 1:end-1] .-= c .* X[1][:, 2:end]; Rr[1][:, 2:end] .-= c .* X[1][:, 1:end-1]
            return nothing
        end
        @test_throws ArgumentError patch_preconditioner(res_indef!, R, x, args...; base=:zero)
        @test_throws ArgumentError StarPatches(R, x; center=:cell)                             # unknown centre
        @test_throws ArgumentError StarPatches{:edge}(R, x)                                    # edges: 3D only
        @test_throws ArgumentError StarPatches(R[1], x[1])                                     # one field
        @test_throws ArgumentError StarPatches((zeros(5, 4), zeros(5, 3)), (zeros(5, 4), zeros(5, 3)))   # not staggered
        @test_throws DimensionMismatch dr_update!(u, (zeros(3, 3), d[2]), r, l.M, p)
        @test_throws ArgumentError λmax_lanczos(residual_stokes2D!, R, x, args...; M=StarPatches(R, x), k=5)
    end

    @testset "GPU code path (JLArrays), $Tf" for Tf in (Float32, Float64)
        rt = Tf == Float32 ? 1e-4 : 1e-10
        res = map((Array, JLArray)) do AT
            R, x, args, _ = setup_stokes2D(16; ηi=1e-2, γfact=30.0)
            Pt, ηc, ηv, ηb, γ, Δx, Δy, comp, w = args
            Vx, Vy = AT(Tf.(parent(x[1]))), AT(Tf.(parent(x[2])))
            xd = (view(Vx, 2:16, 2:17), view(Vy, 2:17, 2:16))
            Rd = map(c -> AT(Tf.(c)), R)
            ad = (AT(Tf.(Pt)), AT(Tf.(ηc)), AT(Tf.(ηv)), AT(Tf.(ηb)), AT(Tf.(γ)), Tf(Δx), Tf(Δy), comp,
                  map(c -> AT(Tf.(c)), w))
            l = patch_preconditioner(residual_stokes2D!, Rd, xd, ad...; base=:zero)
            r = (AT(Tf.(reshape(sin.(1:length(R[1])), size(R[1])))), AT(Tf.(reshape(cos.(1:length(R[2])), size(R[2])))))
            z = zeros_like(r); patch_solve!(z, l.M, r)
            p = DRParams(Tf; s=l.s); set_λmax!(p, 4.0)
            d = zeros_like(r); dr_update!(xd, d, r, l.M, p)
            λ = λmax_lanczos(residual_stokes2D!, Rd, xd, ad...; M=l.M, k=30, base=:zero).λmax
            (; B=[Array(DynamicRelaxationTools.bslot(l.M.B, s)) for s in 1:10], z=map(Array, z), d=map(Array, d), λ,
               isgpu=l.M.B.a isa JLArray)
        end
        cpu, gpu = res
        @test gpu.isgpu
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.B, cpu.B))
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.z, cpu.z))
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.d, cpu.d))
        @test gpu.λ ≈ cpu.λ rtol = (Tf == Float32 ? 1e-3 : 1e-8)
    end

    @testset "no allocation, type stability" begin
        R, x, args, _ = setup_stokes2D(12; ηi=1e-3)
        M = StarPatches(R, x)
        pp(M, R, x) = patch_preconditioner!(M, residual_stokes2D!, R, x, args...; base=:zero)
        pp(M, R, x)
        @test allocs(pp, M, R, x) <= ALLOC_LIMIT
        p = DRParams(; s=-1); set_λmax!(p, 4.0)
        d, Rr, R0 = zeros_like(R), map(c -> rand(size(c)...), R), map(c -> rand(size(c)...), R)
        u = map(copy, x)
        du(u, d, Rr, M, p) = dr_update!(u, d, Rr, M, p)
        ps(d, M, Rr) = patch_solve!(d, M, Rr)
        ray(Rr, R0, d, M) = λmin_rayleigh(Rr, R0, d, M, 0.3)
        du(u, d, Rr, M, p); ps(d, M, Rr); ray(Rr, R0, d, M)
        @test allocs(du, u, d, Rr, M, p) <= ALLOC_LIMIT
        @test allocs(ps, d, M, Rr) <= ALLOC_LIMIT
        @test allocs(ray, Rr, R0, d, M) <= ALLOC_LIMIT
        @test (@inferred ray(Rr, R0, d, M)) isa Float64
    end
end
