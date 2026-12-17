# The in-place functions do not allocate on the CPU (after compilation) and are type-stable, for a single array and
# for a heterogeneous tuple of fields (a matrix and a view, a mask), in Float64 and Float32. The residuals used here
# do not allocate either, so any allocation would come from DynamicRelaxationTools.

"Two uncoupled fields: a 5-point Laplacian on x[1] (matrix, masked boundary), a 3-point one on x[2] (a view)."
function residual_two_fields!(R, x, h)
    R1, R2 = R
    x1, x2 = x
    T = eltype(x1)
    @views R1[2:end-1, 2:end-1] .= (4 .* x1[2:end-1, 2:end-1] .- x1[1:end-2, 2:end-1] .- x1[3:end, 2:end-1] .-
                                    x1[2:end-1, 1:end-2] .- x1[2:end-1, 3:end]) ./ h^2
    R2 .= 2 .* x2 ./ h^2 .+ x2
    @views R2[2:end]   .-= x2[1:end-1] ./ h^2
    @views R2[1:end-1] .-= x2[2:end] ./ h^2
    return nothing
end

alloc_diag(ws, R, x, h, m)       = diagonal_preconditioner!(ws, residual_two_fields!, R, x, h; mask=m, period=2)
alloc_gersh(ws, R, x, h, m)      = λmax_gershgorin!(ws, residual_two_fields!, R, x, h; mask=m)
alloc_lanczos(lw, R, x, h, m, D) = λmax_lanczos!(lw, residual_two_fields!, R, x, h; mask=m, D, k=15)
alloc_warm(lw, R, x, h, m, D, u) = λmax_lanczos!(lw, residual_two_fields!, R, x, h; mask=m, D, k=5, v0=u,
                                                 bound=:sharp, reorthogonalize=true, base=:zero)
alloc_1D(ws, R, x, b, h)         = λmax_gershgorin!(ws, residual_3pt!, R, x, b, h)
"Bytes allocated by f(args...) after a warm-up call; a function barrier, so the caller's variables do not matter."
allocs(f::F, args...) where {F} = (f(args...); @allocated f(args...))
# Julia 1.10 (LTS) keeps a few small temporaries (closures over tuples, keyword forwarding) that Julia ≥ 1.11
# eliminates: a few kB per call there, zero from 1.11 on.
const ALLOC_LIMIT = VERSION >= v"1.11" ? 0 : 32_000

@testset "no allocation, type stability ($T)" for T in (Float64, Float32)
    n  = 20
    h  = T(1 / (n + 1))
    x1 = rand(T, n, n); w2 = rand(T, n + 2)
    x  = (x1, view(w2, 2:n+1))                                   # heterogeneous tuple
    R  = (zeros(T, n, n), zeros(T, n))
    m1 = ones(T, n, n); m1[[1, n], :] .= 0; m1[:, [1, n]] .= 0
    m  = (m1, nothing)                                           # mask on the first field only
    ws = ProbeWorkspace(R, x)
    lw = LanczosWorkspace(R, x; k=15)
    D  = alloc_diag(ws, R, x, h, m).D
    alloc_gersh(ws, R, x, h, m)
    l  = alloc_lanczos(lw, R, x, h, m, D)
    alloc_warm(lw, R, x, h, m, D, l.u)
    @test allocs(alloc_diag, ws, R, x, h, m) <= ALLOC_LIMIT
    @test allocs(alloc_gersh, ws, R, x, h, m) <= ALLOC_LIMIT
    @test allocs(alloc_lanczos, lw, R, x, h, m, D) <= ALLOC_LIMIT
    @test allocs(alloc_warm, lw, R, x, h, m, D, l.u) <= ALLOC_LIMIT
    @inferred alloc_diag(ws, R, x, h, m)
    @inferred alloc_gersh(ws, R, x, h, m)
    @inferred alloc_lanczos(lw, R, x, h, m, D)
    @inferred alloc_warm(lw, R, x, h, m, D, l.u)
    # the estimates themselves: field 2 dominates, λ(D⁻¹A) → (2/h² (1 + cos(πh)) + 1)/(2/h² + 1)
    λex = (2 / h^2 * (1 + cos(π / (n + 1))) + 1) / (2 / h^2 + 1)
    @test l.θ ≈ λex rtol = (T == Float32 ? 1e-2 : 5e-3)
    # single array
    x, R, b = zeros(T, n), zeros(T, n), ones(T, n)
    ws = ProbeWorkspace(R, x)
    alloc_1D(ws, R, x, b, h)
    @test allocs(alloc_1D, ws, R, x, b, h) <= ALLOC_LIMIT
    @test (@inferred alloc_1D(ws, R, x, b, h)).λmax ≈ 2
    # workspace / field mismatch
    @test_throws DimensionMismatch λmax_gershgorin!(ws, residual_3pt!, zeros(T, n + 1), zeros(T, n + 1), b, h)
    @test_throws ArgumentError λmax_lanczos!(LanczosWorkspace(R, x; k=3), residual_3pt!, R, x, b, h; k=4)
end

# FSAI: construction, DR update, λmin (λ-based damping), Lanczos on G A Gᵀ, application
alloc_fsai(M, R, x, h, m)        = fsai_preconditioner!(M, residual_two_fields!, R, x, h; mask=m)
alloc_fsai_upd(x, v, R, M, p, m) = dr_update!(x, v, R, M, p; mask=m)
alloc_fsai_par(p, R, R0, v, M, it, m) = update_dr_parameters!(p, R, R0, v, M, it; mask=m)
alloc_fsai_lz(lw, R, x, h, m, M) = λmax_lanczos!(lw, residual_two_fields!, R, x, h; mask=m, M, k=15)
alloc_fsai_mul(z, M, r)          = fsai_mul!(z, M, r)
@testset "FSAI: no allocation, type stability ($T)" for T in (Float64, Float32)
    n  = 20
    h  = T(1 / (n + 1))
    x  = (rand(T, n, n), view(rand(T, n + 2), 2:n+1))
    R  = (zeros(T, n, n), zeros(T, n))
    m1 = ones(T, n, n); m1[[1, n], :] .= 0; m1[:, [1, n]] .= 0
    m  = (m1, nothing)
    M  = FSAIPreconditioner(R, x)
    lw = LanczosWorkspace(R, x; k=15)
    f  = alloc_fsai(M, R, x, h, m)
    p  = DRParams(T; s=f.s, nout=10); set_λmax!(p, alloc_fsai_lz(lw, R, x, h, m, M).λmax)
    v, R0 = zeros_like(x), zeros_like(R)
    for it in 1:30
        residual_two_fields!(R, x, h); alloc_fsai_par(p, R, R0, v, M, it, m); alloc_fsai_upd(x, v, R, M, p, m)
    end
    @test p.λmin > 0
    @test allocs(alloc_fsai, M, R, x, h, m) <= ALLOC_LIMIT
    @test allocs(alloc_fsai_upd, x, v, R, M, p, m) <= ALLOC_LIMIT
    @test allocs(alloc_fsai_par, p, R, R0, v, M, 30, m) <= ALLOC_LIMIT
    @test allocs(alloc_fsai_lz, lw, R, x, h, m, M) <= ALLOC_LIMIT
    @test allocs(alloc_fsai_mul, v, M, R) <= ALLOC_LIMIT
    @inferred alloc_fsai(M, R, x, h, m)
    @inferred alloc_fsai_upd(x, v, R, M, p, m)
    @inferred alloc_fsai_par(p, R, R0, v, M, 30, m)
    @inferred alloc_fsai_lz(lw, R, x, h, m, M)
    @inferred alloc_fsai_mul(v, M, R)
end

# Multilevel preconditioners: application, DR update, λmax of M A (the setup probes: see the probing functions)
ml_apply(z, M, R)        = multilevel_apply!(z, M, R)
ml_update(x, v, R, M, p) = dr_update!(x, v, R, M, p)
ml_λmax(M)               = λmax_multilevel!(M)
@testset "multilevel: no allocation, type stability ($kind, $smoother)" for (kind, smoother) in
        ((:bpx, :jacobi), (:bpx, :star), (:vcycle, :jacobi), (:vcycle, :star), (:vcycle, :chebyshev), (:vcycle, :chebyshev_star))
    lv = [begin R, x, a = setup_stokes2D(n; comp=false)[1:3]; (; R, x, args=a) end for n in (32, 16, 8)]
    M  = MultilevelPreconditioner(residual_stokes2D!, lv; layout=((:face, :cell), (:cell, :face)), kind, smoother)
    R, x, args = setup_stokes2D(32; comp=false)[1:3]; residual_stokes2D!(R, x, args...)
    z, v = zeros_like(x), zeros_like(x)
    p = DRParams(; ardr=true, s=M.s[]); set_λmax!(p, ml_λmax(M).λmax)
    @test allocs(ml_apply, z, M, R) <= ALLOC_LIMIT
    @test allocs(ml_update, x, v, R, M, p) <= ALLOC_LIMIT
    @test allocs(ml_λmax, M) <= ALLOC_LIMIT
    @inferred ml_apply(z, M, R); @inferred ml_update(x, v, R, M, p); @inferred ml_λmax(M)
end
