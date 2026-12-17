# Vertex stars (3D, 12×12): dense additive Schwarz reference, λmax of M⁻¹A, DR solves (void inclusion vs a direct
# solve), masks, GPU path (JLArrays), allocations. Uses flat3, unflat3 (test_patches3d.jl).

"""
Dense additive Schwarz M⁻¹ = Σ_vertices Pᵀ (s P A Pᵀ)⁻¹ P over the 3D vertex stars, independent of the package layout:
unknowns located by doubled coordinates (vertex index v → 2v, cell index c → 2c - 1); the star of a vertex is the
unknowns at offsets with one zero and two ±1 components (the 12 faces touching it).
"""
function dense_vertex_stars(A, x, s; mask=nothing)
    nc = (size(x[2], 1), size(x[1], 2), size(x[1], 3))
    sh = ntuple(f -> (nc[f] + 1 - size(x[f], f)) ÷ 2, 3)
    off = cumsum((0, map(length, x)...))
    loc = Dict{NTuple{3,Int},Int}()
    for f in 1:3, I in CartesianIndices(x[f])
        (mask === nothing || mask[f][I] != 0) || continue
        loc[ntuple(d -> d == f ? 2 * (I[d] + sh[f] - 1) : 2I[d] - 1, 3)] = off[f] + LinearIndices(x[f])[I]
    end
    offs = [o for o in Iterators.product(-1:1, -1:1, -1:1) if count(==(0), o) == 1]
    Mi = zeros(size(A))
    for v in CartesianIndices((0:nc[1], 0:nc[2], 0:nc[3]))
        c = 2 .* Tuple(v)
        m = [loc[c .+ o] for o in offs if haskey(loc, c .+ o)]
        isempty(m) && continue
        Ab = s .* A[m, m]
        Mi[m, m] .+= inv((Ab + Ab') / 2)
    end
    return Mi
end

"""
The block inverse of `spd_inverse_n` as plain loops (the readable definition): `A = L D Lᵀ` with pivots below `τ` set
to `τ` and decoupled (column of L set to 0), NaN if a pivot is below `-√eps`; then `L⁻¹` and `X = L⁻ᵀ D⁻¹ L⁻¹`.
The package's unrolled version must give the same numbers.
"""
function ldlt_inverse_reference(A::AbstractMatrix{T}, τ) where {T}
    N = size(A, 1)
    L, d, bad = zeros(T, N, N), zeros(T, N), false
    for j in 1:N                                           # 1. L and D
        s = A[j, j]
        for k in 1:j-1
            s -= L[j, k] * L[j, k] * d[k]
        end
        bad |= s < -sqrt(eps(T))
        d[j] = s >= τ ? s : T(τ)
        for i in j+1:N
            t = A[i, j]
            for k in 1:j-1
                t -= L[i, k] * L[j, k] * d[k]
            end
            L[i, j] = s >= τ ? t / s : zero(T)             # unresolved direction: decoupled
        end
    end
    bad && return fill(T(NaN), N, N)
    Li = Matrix{T}(I, N, N)                                # 2. L⁻¹, unit lower triangular
    for j in 1:N, i in j+1:N
        t = zero(T)
        for k in j:i-1
            t -= L[i, k] * Li[k, j]
        end
        Li[i, j] = t
    end
    X = zeros(T, N, N)                                     # 3. X = L⁻ᵀ D⁻¹ L⁻¹
    for j in 1:N, i in 1:j
        t = zero(T)
        for k in j:N
            t += Li[k, i] * Li[k, j] / d[k]
        end
        X[i, j] = X[j, i] = t
    end
    return X
end

"The 78 block slots of a 3D vertex-star workspace as vertex-sized host arrays (whatever the storage layout)."
star_blocks(M) = ntuple(s -> Array(DynamicRelaxationTools.bslot(M.B, s)), 78)

@testset "vertex stars (3D)" begin
    @testset "solve and DR update = dense additive Schwarz (interior and full layouts)" begin
        R, x, args, _ = setup_stokes3D(5, 4, 6; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; center=:vertex, base=:zero)
        @test l.M isa StarPatches{:vertex,3} && DynamicRelaxationTools.center(l.M) === :vertex
        @test l.s == -1 && l.nres == 2 + 3 * 18
        Mi = dense_vertex_stars(A, x, l.s)
        r = map(c -> reshape(sin.(1:length(c)) .+ 0.1 .* (1:length(c)) ./ length(c), size(c)), R)
        z = zeros_like(r)
        patch_solve!(z, l.M, r)
        @test flat3(z) ≈ Mi * flat3(r) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 8.0)
        d = map(c -> rand(size(c)...), r); d0 = map(copy, d); u = map(copy, x); u0 = map(copy, u)
        dr_update!(u, d, r, l.M, p)
        @test flat3(d) ≈ p.β .* flat3(d0) .- p.s .* (Mi * flat3(r)) rtol = 1e-10
        @test flat3(u) ≈ flat3(u0) .+ p.α .* flat3(d) rtol = 1e-10
        # full layout: boundary nodes fixed by the mask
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
        Mf = StarPatches(Rfull, xfull; center=:vertex)
        @test Mf.sh == (0, 0, 0) && l.M.sh == (1, 1, 1)
        patch_preconditioner!(Mf, res_full!, Rfull, xfull, argsf...; mask=mfull, base=:zero)
        rf = map(c -> rand(size(c)...), Rfull); zf = zeros_like(rf)
        patch_solve!(zf, Mf, rf; mask=mfull)
        Af = dense_jacobian(res_full!, Rfull, xfull, argsf...)
        @test flat3(zf) ≈ dense_vertex_stars(Af, xfull, -1; mask=mfull) * flat3(map((a, m) -> a .* m, rf, mfull)) rtol = 1e-10
        @test all(iszero, zf[1][[1, end], :, :]) && all(iszero, zf[2][:, [1, end], :]) && all(iszero, zf[3][:, :, [1, end]])
    end

    @testset "λmax of M⁻¹A (Lanczos) and λmin Rayleigh quotient" begin
        R, x, args, _ = setup_stokes3D(6; ηi=1e-3, γfact=30.0)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; center=:vertex, base=:zero)
        K = dense_vertex_stars(A, x, l.s) * (l.s .* A)
        ev = sort(real.(eigvals(K)))
        lz = λmax_lanczos(residual_stokes3D!, R, x, args...; M=l.M, k=60, base=:zero, bound=:ritz)
        @test lz.λmax ≈ ev[end] rtol = 1e-3
        @test 6 < ev[end] < 9                                         # each face in 4 stars
        lw = LanczosWorkspace(R, x; k=30)
        l30 = λmax_lanczos!(lw, residual_stokes3D!, R, x, args...; M=l.M, k=30, base=:zero)
        @test l30.λmax >= ev[end] * (1 - 1e-3)
        l5  = λmax_lanczos!(lw, residual_stokes3D!, R, x, args...; M=l.M, k=5, v0=map(copy, l30.u), base=:zero, bound=:sharp)
        @test l5.λmax >= ev[end] * (1 - 1e-3)
        F = eigen(K); i = argmin(abs.(F.values .- ev[1]))
        vmin = real.(F.vectors[:, i])
        @test λmin_rayleigh(unflat3(l.s .* (A * vmin), x), zeros_like(R), unflat3(vmin, x), l.M, 1.0) ≈ ev[1] rtol = 1e-6
    end

    @testset "DR solves: void inclusion converged inside, fewer iterations than edge patches" begin
        n = 10
        R, x, args, _ = setup_stokes3D(n; ηi=1e-6, γfact=30.0, r=0.25)
        Vx, Vz = parent(x[1]), parent(x[3])
        Vx .= reshape(LinRange(-0.5, 0.5, n + 1), :, 1, 1) .* ones(1, n + 2, n + 2)
        Vz .= .-reshape(LinRange(-0.5, 0.5, n + 1), 1, 1, :) .* ones(n + 2, n + 2, 1)
        foreach(c -> fill!(c, 0), x)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        foreach(c -> fill!(c, 0), x); residual_stokes3D!(R, x, args...)
        vstar = -(A \ flat3(R))
        err(u) = norm(u .- vstar) / norm(vstar)
        its = map((:edge, :vertex)) do c
            foreach(v -> fill!(v, 0), x)
            l = patch_preconditioner(residual_stokes3D!, R, x, args...; center=c, base=:zero)
            λ = λmax_lanczos(residual_stokes3D!, R, x, args...; M=l.M, k=40, base=:zero).λmax
            it = ardr_solve!(residual_stokes3D!, R, x, args, l.M, l.s, λ; tol=1e-10)
            (it, err(flat3(x)))
        end
        (itE, eE), (itV, eV) = its
        @test itV < 200_000 && eV < 1e-6                              # converged everywhere
        @test itV < itE
    end

    @testset "block factorisation: clamped pivots stay bounded, indefinite blocks are flagged" begin
        D = DynamicRelaxationTools
        for T in (Float64, Float32), N in (4, 12)
            τ = 16 * eps(T)
            Q = Matrix(qr([sin(1.3i + 0.7j^2) for i in 1:N, j in 1:N]).Q)   # deterministic orthogonal basis
            λs = collect(range(T(0.2), T(2), length=N)); λs[1:3] .= (T(1e-12), T(1e-9), T(0))   # rank-deficient SPD
            A = Q * Diagonal(λs) * Q'; w = 1 ./ sqrt.(diag(A)); A = T.(Symmetric(w .* A .* w'))
            Ai = D.spd_inverse_n(D.SMatrix{N,N,T}(A), τ)
            # finite and of the order of 1/τ: was 1e218 (Float64) / Inf (Float32) before decoupling. The bound is
            # loose on purpose: the amplification of a clamped direction depends on the basis Q, which depends on the
            # platform's LAPACK (about 15/τ on macOS arm64, above 100/τ on Linux x86-64)
            mx = maximum(abs, Ai)
            @test all(isfinite, Ai) && mx <= 1e6 / τ && Ai == Ai'
            @test eigmin(Symmetric(Float64.(Matrix(Ai)))) >= -10 * N * eps(T) * mx   # positive up to rounding
            @test Ai == ldlt_inverse_reference(A, τ)              # the unrolled code is the plain-loop algorithm
            λs[1] = T(-0.3)                                       # indefinite: NaN (flagged by the caller)
            A = Q * Diagonal(λs) * Q'; w = 1 ./ sqrt.(abs.(diag(A))); A = T.(Symmetric(w .* A .* w'))
            all(>(0), diag(A)) && @test all(isnan, D.spd_inverse_n(D.SMatrix{N,N,T}(A), τ))
            B = T.(Q * Diagonal(range(0.5, 2, length=N)) * Matrix(qr([cos(0.9i * j + i) for i in 1:N, j in 1:N]).Q)')
            B = (B + B') / 2; B = B + N * I; wb = 1 ./ sqrt.(diag(B)); B = wb .* B .* wb'
            @test D.spd_inverse_n(D.SMatrix{N,N,T}(B), τ) ≈ inv(B) rtol = (T == Float32 ? 1e-4 : 1e-10)   # exact when resolved
            @test D.spd_inverse_n(D.SMatrix{N,N,T}(B), τ) == ldlt_inverse_reference(B, τ)
        end
    end

    @testset "masks, arguments" begin
        R, x, args, _ = setup_stokes3D(5; ηi=1e-3)
        m = map(c -> ones(size(c)), x); m[1][2, 3, 4] = 0; m[2][4, 2, 1] = 0; m[3][1, 5, 3] = 0
        l = patch_preconditioner(residual_stokes3D!, R, x, args...; center=:vertex, mask=m, base=:zero)
        A = dense_jacobian(residual_stokes3D!, R, x, args...)
        r = map(c -> rand(size(c)...), R); z = zeros_like(r)
        patch_solve!(z, l.M, r; mask=m)
        @test z[1][2, 3, 4] == 0 && z[2][4, 2, 1] == 0 && z[3][1, 5, 3] == 0
        @test flat3(z) ≈ dense_vertex_stars(A, x, l.s; mask=m) * flat3(map((a, mm) -> a .* mm, r, m)) rtol = 1e-10
        p = DRParams(; s=l.s); set_λmax!(p, 8.0)
        u = map(copy, x); d = map(c -> ones(size(c)), x)
        dr_update!(u, d, r, l.M, p; mask=m)
        @test d[1][2, 3, 4] == 0 && u[1][2, 3, 4] == x[1][2, 3, 4] && d[3][1, 5, 3] == 0
        @test_throws ArgumentError StarPatches(map(c -> zeros(4, 4, 4), R), map(c -> zeros(4, 4, 4), x); center=:vertex)
        @test StarPatches{:vertex,3}(R, x) isa StarPatches{:vertex,3}                       # the printed type name works
        @test_throws ArgumentError StarPatches{:vertex,2}(R, x)                                # dimension mismatch
        @test_throws "4 fields" StarPatches((R..., R[1]), (x..., x[1]))                        # clear message
        @test_throws DimensionMismatch dr_update!(u, (zeros(3, 3, 3), d[2], d[3]), r, l.M, p)
        @test_throws ArgumentError λmax_lanczos(residual_stokes3D!, R, x, args...; M=StarPatches(R, x; center=:vertex), k=5)
        # one cell across: the checked path
        R1, x1, args1, _ = setup_stokes3D(3, 1, 4; ηi=1e-3)
        l1 = patch_preconditioner(residual_stokes3D!, R1, x1, args1...; center=:vertex, base=:zero)
        r1 = map(c -> rand(size(c)...), R1); z1 = zeros_like(r1)
        patch_solve!(z1, l1.M, r1)
        @test flat3(z1) ≈ dense_vertex_stars(dense_jacobian(residual_stokes3D!, R1, x1, args1...), x1, l1.s) * flat3(r1) rtol = 1e-10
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
            l = patch_preconditioner(residual_stokes3D!, Rd, xd, ad...; center=:vertex, base=:zero)
            r = map(c -> AT(Tf.(reshape(sin.(1:length(c)), size(c)))), R)
            z = zeros_like(r); patch_solve!(z, l.M, r)
            p = DRParams(Tf; s=l.s); set_λmax!(p, 8.0)
            d = zeros_like(r); dr_update!(xd, d, r, l.M, p)
            λ = λmax_lanczos(residual_stokes3D!, Rd, xd, ad...; M=l.M, k=30, base=:zero).λmax
            (; B=star_blocks(l.M), z=map(Array, z), d=map(Array, d), λ, isgpu=l.M.B.a isa JLArray)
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
        M = StarPatches(R, x; center=:vertex)
        pp(M, R, x) = patch_preconditioner!(M, residual_stokes3D!, R, x, args...; base=:zero)
        pp(M, R, x)
        @test allocs(pp, M, R, x) <= ALLOC_LIMIT
        p = DRParams(; s=-1); set_λmax!(p, 8.0)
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

@testset "star patches: threaded CPU loops = serial loops ($center)" for center in (:edge, :vertex)
    # 28 × 24 × 26 cells: every field above CPU_THREAD_MIN, so the loops are threaded with several Julia threads
    R, x, args, _ = setup_stokes3D(28, 24, 26; ηi=1e-3, γfact=30.0)
    @test minimum(length, x) >= DynamicRelaxationTools.CPU_THREAD_MIN
    M = patch_preconditioner(residual_stokes3D!, R, x, args...; base=:zero, center).M
    r = map(c -> randn(size(c)), R); p = DRParams(; s=M.s[]); set_λmax!(p, 8.0)
    out = map((true, false)) do on
        old = cpu_threads!(on)
        z = zeros_like(r); patch_solve!(z, M, r)
        d = map(c -> fill!(similar(c), 0.5), r); u = map(copy, x); dr_update!(u, d, r, M, p)
        cpu_threads!(old)
        (z, d, u)
    end
    @test all(map((a, b) -> all(map(==, a, b)), out[1], out[2]))
end
