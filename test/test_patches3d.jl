# Edge patches (3D): dense additive Schwarz reference, λmax of M⁻¹A, DR solves (void inclusion vs a direct solve),
# masks, GPU path (JLArrays), allocations.

"""
Dense additive Schwarz M⁻¹ = Σ_edges Pᵀ (s P A Pᵀ)⁻¹ P from the dense Jacobian A (columns in vcat(vec.(x)) order).
Independent of the package layout: unknowns located by doubled coordinates (vertex index v → 2v, cell index c → 2c - 1);
the patch of an edge is the 4 unknowns at ±1 across it in the two other directions.
"""
function dense_edge_patches(A, x, s; mask=nothing)
    nc = (size(x[2], 1), size(x[1], 2), size(x[1], 3))
    sh = ntuple(f -> (nc[f] + 1 - size(x[f], f)) ÷ 2, 3)             # 1: interior nodes only, 0: all nodes
    off = cumsum((0, map(length, x)...))
    loc = Dict{NTuple{3,Int},Int}()
    for f in 1:3, I in CartesianIndices(x[f])
        (mask === nothing || mask[f][I] != 0) || continue
        loc[ntuple(d -> d == f ? 2 * (I[d] + sh[f] - 1) : 2I[d] - 1, 3)] = off[f] + LinearIndices(x[f])[I]
    end
    Mi = zeros(size(A))
    for d in 1:3, e in CartesianIndices(ntuple(k -> k == d ? (1:nc[k]) : (0:nc[k]), 3))   # edges along d
        c = ntuple(k -> k == d ? 2e[k] - 1 : 2e[k], 3)
        m = Int[]
        for k in 1:3, δ in (-1, 1)
            k == d && continue
            q = ntuple(j -> j == k ? c[j] + δ : c[j], 3)
            haskey(loc, q) && push!(m, loc[q])
        end
        isempty(m) && continue
        Ab = s .* A[m, m]
        Mi[m, m] .+= inv((Ab + Ab') / 2)
    end
    return Mi
end
flat3(t) = vcat(vec.(Array.(t))...)
unflat3(v, like) = (o = cumsum((0, map(length, like)...)); ntuple(f -> reshape(v[o[f]+1:o[f+1]], size(like[f])), 3))

@testset "edge patches (3D)" begin
    @testset "solve and DR update = dense additive Schwarz (interior and full layouts)" begin
        R, x, args, _ = setup_stokes3D(5, 4, 6; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; base=:zero)
        @test l.M isa StarPatches{:edge,3} && DynamicRelaxationTools.center(l.M) === :edge
        @test l.s == -1 && l.nres == 2 + 3 * 18
        Mi = dense_edge_patches(A, x, l.s)
        r = map(c -> reshape(sin.(1:length(c)) .+ 0.1 .* (1:length(c)) ./ length(c), size(c)), R)
        z = zeros_like(r)
        patch_solve!(z, l.M, r)
        @test flat3(z) ≈ Mi * flat3(r) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 12.0)
        d = map(c -> rand(size(c)...), r); d0 = map(copy, d); u = map(copy, x); u0 = map(copy, u)
        dr_update!(u, d, r, l.M, p)
        @test flat3(d) ≈ p.β .* flat3(d0) .- p.s .* (Mi * flat3(r)) rtol = 1e-10
        @test flat3(u) ≈ flat3(u0) .+ p.α .* flat3(d) rtol = 1e-10
        # full layout: Vx (ncx+1) × ncy × ncz etc., boundary nodes fixed by the mask (identity rows)
        Rf, xf, argsf, _ = setup_stokes3D(5, 4, 6; ηi=1e-3, γfact=30.0)
        Vx, Vy, Vz = parent(xf[1]), parent(xf[2]), parent(xf[3])
        xfull = (view(Vx, :, 2:5, 2:7), view(Vy, 2:6, :, 2:7), view(Vz, 2:6, 2:5, :))
        mfull = map(c -> ones(size(c)), xfull)
        mfull[1][[1, end], :, :] .= 0; mfull[2][:, [1, end], :] .= 0; mfull[3][:, :, [1, end]] .= 0
        function res_full!(Rr, X, a...)
            residual_stokes3D!((view(Rr[1], 2:5, :, :), view(Rr[2], :, 2:4, :), view(Rr[3], :, :, 2:6)),
                               (view(X[1], 2:5, :, :), view(X[2], :, 2:4, :), view(X[3], :, :, 2:6)), a...)
            Rr[1][[1, end], :, :] .= 0; Rr[2][:, [1, end], :] .= 0; Rr[3][:, :, [1, end]] .= 0
            return nothing
        end
        Rfull = map(c -> zeros(size(c)), xfull)
        Mf = StarPatches(Rfull, xfull; center=:edge)
        @test Mf.sh == (0, 0, 0) && l.M.sh == (1, 1, 1)
        patch_preconditioner!(Mf, res_full!, Rfull, xfull, argsf...; mask=mfull, base=:zero)
        rf = map(c -> rand(size(c)...), Rfull); zf = zeros_like(rf)
        patch_solve!(zf, Mf, rf; mask=mfull)
        Af = dense_jacobian(res_full!, Rfull, xfull, argsf...)
        @test flat3(zf) ≈ dense_edge_patches(Af, xfull, -1; mask=mfull) * flat3(map((a, m) -> a .* m, rf, mfull)) rtol = 1e-10
        @test all(iszero, zf[1][[1, end], :, :]) && all(iszero, zf[2][:, [1, end], :]) && all(iszero, zf[3][:, :, [1, end]])
    end

    @testset "λmax of M⁻¹A (Lanczos) and λmin Rayleigh quotient" begin
        R, x, args, _ = setup_stokes3D(6; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; base=:zero)
        K = dense_edge_patches(A, x, l.s) * (l.s .* A)
        ev = sort(real.(eigvals(K)))
        lz = λmax_lanczos(residual_stokes3D!, R, x, args...; M=l.M, k=60, base=:zero, bound=:ritz)
        @test lz.λmax ≈ ev[end] rtol = 1e-3
        @test 6 < ev[end] < 13                                        # each face in 4 patches
        @test λmax_lanczos(residual_stokes3D!, R, x, args...; M=l.M, k=20, base=:zero).λmax >= ev[end] * (1 - 1e-3)
        # warm restart from the Ritz vector: the top of the spectrum is more clustered than in 2D, so the cold run
        # needs k ≈ 30 (k = 20 leaves the warm sharp bound ≈ 1% low)
        lw = LanczosWorkspace(R, x; k=30)
        l30 = λmax_lanczos!(lw, residual_stokes3D!, R, x, args...; M=l.M, k=30, base=:zero)
        l5  = λmax_lanczos!(lw, residual_stokes3D!, R, x, args...; M=l.M, k=5, v0=map(copy, l30.u), base=:zero, bound=:sharp)
        @test l5.λmax >= ev[end] * (1 - 1e-3)
        F = eigen(K); i = argmin(abs.(F.values .- ev[1]))
        vmin = real.(F.vectors[:, i])
        @test λmin_rayleigh(unflat3(l.s .* (A * vmin), x), zeros_like(R), unflat3(vmin, x), l.M, 1.0) ≈ ev[1] rtol = 1e-6
    end

    @testset "DR solves: void inclusion converged inside (Jacobi does not)" begin
        n = 10
        R, x, args, _ = setup_stokes3D(n; ηi=1e-6, γfact=30.0, r=0.25)
        Vx, Vz = parent(x[1]), parent(x[3])                           # pure shear (x, z) on the boundary nodes
        Vx .= reshape(LinRange(-0.5, 0.5, n + 1), :, 1, 1) .* ones(1, n + 2, n + 2)
        Vz .= .-reshape(LinRange(-0.5, 0.5, n + 1), 1, 1, :) .* ones(n + 2, n + 2, 1)
        foreach(c -> fill!(c, 0), x)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        foreach(c -> fill!(c, 0), x); residual_stokes3D!(R, x, args...)
        vstar = -(A \ flat3(R))                                       # R = R(0) + A v = 0
        c = LinRange(-0.5 + 0.5 / n, 0.5 - 0.5 / n, n); v = LinRange(-0.5, 0.5, n + 1)[2:end-1]
        ins(X, Y, Z) = vec([a^2 + b^2 + d^2 < 0.2^2 for a in X, b in Y, d in Z])
        inside = vcat(ins(v, c, c), ins(c, v, c), ins(c, c, v))
        err(u) = (norm((u .- vstar)[inside]) / norm(vstar), norm((u .- vstar)[.!inside]) / norm(vstar))
        pc = diagonal_preconditioner(residual_stokes3D!, R, x, args...; base=:zero, period=3)
        λJ = λmax_lanczos(residual_stokes3D!, R, x, args...; D=pc.D, k=60, base=:zero).λmax
        itJ = ardr_solve!(residual_stokes3D!, R, x, args, pc.P, pc.s, λJ; tol=1e-10)
        eJ = err(flat3(x))
        foreach(c -> fill!(c, 0), x)
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; base=:zero)
        λP = λmax_lanczos(residual_stokes3D!, R, x, args...; M=l.M, k=40, base=:zero).λmax
        itP = ardr_solve!(residual_stokes3D!, R, x, args, l.M, l.s, λP; tol=1e-10)
        eP = err(flat3(x))
        @test itP < 200_000 && itJ < 200_000
        @test eP[1] < 1e-6 && eP[2] < 1e-6                           # patches: converged everywhere
        @test eJ[1] > 100 * eP[1]                                     # Jacobi: not inside the inclusion
        @test itP < itJ
    end

    @testset "masks, arguments" begin
        R, x, args, _ = setup_stokes3D(5; ηi=1e-3)
        m = map(c -> ones(size(c)), x); m[1][2, 3, 4] = 0; m[2][4, 2, 1] = 0; m[3][1, 5, 3] = 0
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; mask=m, base=:zero)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        r = map(c -> rand(size(c)...), R); z = zeros_like(r)
        patch_solve!(z, l.M, r; mask=m)
        @test z[1][2, 3, 4] == 0 && z[2][4, 2, 1] == 0 && z[3][1, 5, 3] == 0
        @test flat3(z) ≈ dense_edge_patches(A, x, l.s; mask=m) * flat3(map((a, mm) -> a .* mm, r, m)) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 12.0)
        u = map(copy, x); d = map(c -> ones(size(c)), x)
        dr_update!(u, d, r, l.M, p; mask=m)
        @test d[1][2, 3, 4] == 0 && u[1][2, 3, 4] == x[1][2, 3, 4] && d[3][1, 5, 3] == 0
        @test_throws ArgumentError StarPatches{:edge}(R[1:2], x[1:2])                               # two fields
        @test_throws ArgumentError StarPatches(map(c -> zeros(4, 4, 4), R), map(c -> zeros(4, 4, 4), x))   # not staggered
        @test_throws DimensionMismatch dr_update!(u, (zeros(3, 3, 3), d[2], d[3]), r, l.M, p)
        @test_throws ArgumentError λmax_lanczos(residual_stokes3D!, R, x, args...; M=StarPatches(R, x), k=5)
    end

    @testset "GPU code path (JLArrays), $Tf" for Tf in (Float32, Float64)
        rt = Tf == Float32 ? 1e-4 : 1e-10
        res = map((Array, JLArray)) do AT
            R, x, args, _ = setup_stokes3D(8, 7, 6; ηi=1e-2, γfact=30.0)
            Pt, ηc, ηxy, ηxz, ηyz, γ, Δx, Δy, Δz, w = args
            Vx, Vy, Vz = map(c -> AT(Tf.(parent(c))), x)
            xd = (view(Vx, 2:8, 2:8, 2:7), view(Vy, 2:9, 2:7, 2:7), view(Vz, 2:9, 2:8, 2:6))
            Rd = map(c -> AT(Tf.(c)), R)
            ad = (AT(Tf.(Pt)), AT(Tf.(ηc)), AT(Tf.(ηxy)), AT(Tf.(ηxz)), AT(Tf.(ηyz)), Tf(γ), Tf(Δx), Tf(Δy), Tf(Δz),
                  map(c -> AT(Tf.(c)), w))
            l = patch_preconditioner(residual_stokes3D!, Rd, xd, ad...; base=:zero)
            r = map(c -> AT(Tf.(reshape(sin.(1:length(c)), size(c)))), R)
            z = zeros_like(r); patch_solve!(z, l.M, r)
            p = DRParams(Tf; s=l.s); set_λmax!(p, 12.0)
            d = zeros_like(r); dr_update!(xd, d, r, l.M, p)
            λ = λmax_lanczos(residual_stokes3D!, Rd, xd, ad...; M=l.M, k=30, base=:zero).λmax
            (; B=[Array(DynamicRelaxationTools.bslot(l.M.B[f], s)) for f in 1:3 for s in 1:10], z=map(Array, z), d=map(Array, d), λ,
               isgpu=l.M.B[1].a isa JLArray)
        end
        cpu, gpu = res
        @test gpu.isgpu
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.B, cpu.B))
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.z, cpu.z))
        @test all(map((a, b) -> isapprox(a, b; rtol=rt), gpu.d, cpu.d))
        @test gpu.λ ≈ cpu.λ rtol = (Tf == Float32 ? 1e-3 : 1e-8)
    end

    @testset "no allocation, type stability" begin
        R, x, args, _ = setup_stokes3D(6; ηi=1e-3)
        M = StarPatches(R, x)
        pp(M, R, x) = patch_preconditioner!(M, residual_stokes3D!, R, x, args...; base=:zero)
        pp(M, R, x)
        @test allocs(pp, M, R, x) <= ALLOC_LIMIT
        p = DRParams(; s=-1); set_λmax!(p, 12.0)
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
