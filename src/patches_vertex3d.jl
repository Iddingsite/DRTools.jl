# Vertex stars of a 3D staggered velocity field (StarPatches{:vertex,3}): additive Schwarz on the 12×12 blocks of the
# twelve face velocities touching each grid vertex (4 Vx, 4 Vy, 4 Vz).
#
# Why. A vertex star contains the six edge circulations of the edges meeting at its vertex (src/patches3d.jl), so it
# is robust in γ/η like the edge stars, and solves the six together: fewer iterations (κ about 3 to 4 times smaller in
# the tests), at about three times the storage and work per iteration (78 block entries per vertex instead of 3 × 10).
# These are the 3D vertex stars of Arnold, Falk & Winther (2000).
#
# Layout. Vertex V, V_d ∈ 1:nc_d+1. Member k ∈ 1:12: component f = (k-1) ÷ 4 + 1, and with (e, g) the two other
# directions (increasing) and (δe, δg) = ((k-1) % 4) ÷ 2, (k-1) % 2: index V_f - sh_f along f, V_e - 1 + δe along e,
# V_g - 1 + δg along g. Members outside the arrays or fixed (mask) are identity rows of the block.
#
# Probing. As for the edge stars (period 2 along a component, 3 across; 54 + 2 residual evaluations): with couplings
# within one grid spacing, the members of a star and the rows they couple to are within one cell of the vertex.
#
# Storage. 78 entries per vertex (upper triangle, column by column), then those of the inverse; Y: 12 work slots
# (pass 1 output), on every backend; each in one array (`slot_storage`: slot first on the CPU, last on GPUs).
#
# Application, CPU and GPU: two passes. Pass 1, one thread per vertex: Y[·][V] = (inverse block) · (its 12 values of
# r). Pass 2, one thread per velocity: the sum of its slots in the Y of its 4 vertices, fused with the DR update.

const VertexStar3D = StarPatches{:vertex,3}
const NSTAR = 12
const NSTARU = 78                                          # NSTAR (NSTAR + 1) / 2

"3D vertex stars (`StarPatches{:vertex,3}`): the workspace for `x = (Vx, Vy, Vz)`."
function vertex_star_3d(R, x)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    (length(xs) == 3 && all(c -> ndims(c) == 3, xs)) ||
        throw(ArgumentError("StarPatches{:vertex}: x = (Vx, Vy, Vz), three 3D fields (or (Vx, Vy) in 2D)"))
    foreach(Base.require_one_based_indexing, xs)
    Vx, Vy, Vz = xs
    nc = (size(Vy, 1), size(Vx, 2), size(Vx, 3))
    d  = ntuple(f -> nc[f] + 1 - size(xs[f], f), 3)
    ok = all(in((0, 2)), d) && size(Vy, 3) == nc[3] && size(Vz, 1) == nc[1] && size(Vz, 2) == nc[2]
    ok || throw(ArgumentError("StarPatches{:vertex}: sizes $(map(size, xs)) are not a staggered (Vx, Vy, Vz) " *
                              "triple: expected Vx (ncx ± 1) × ncy × ncz, Vy ncx × (ncy ± 1) × ncz, Vz ncx × ncy × (ncz ± 1)"))
    T = realtype(xs)
    nv = (nc[1] + 1, nc[2] + 1, nc[3] + 1)
    B, Y = slot_storage(Vx, T, NSTARU, nv), slot_storage(Vx, T, NSTAR, nv)
    return VertexStar3D(map(v -> v ÷ 2, d), B, fsimilar(xs), fsimilar(xs), fsimilar(Rs), fsimilar(xs), fsimilar(xs), Y,
                        Ref(0))
end


# --- layout ------------------------------------------------------------------------------------------------------------

"Slot of entry (k, l) of a symmetric block in the upper-triangle storage (column by column)."
@inline upper_slot(k, l) = (m = max(k, l); n = min(k, l); (m * (m - 1)) ÷ 2 + n)
"The two directions other than f, increasing."
@inline others(f) = f == 1 ? (2, 3) : f == 2 ? (1, 3) : (1, 2)
"Component and index of member k of vertex V."
@inline function star_member(k, V, sh)
    f = (k - 1) ÷ 4 + 1; q = (k - 1) % 4
    e, g = others(f)
    δe, δg = q ÷ 2, q % 2
    J = (V[1] - (f == 1 ? sh[1] : (e == 1 ? 1 - δe : 1 - δg)),
         V[2] - (f == 2 ? sh[2] : (e == 2 ? 1 - δe : 1 - δg)),
         V[3] - (f == 3 ? sh[3] : (e == 3 ? 1 - δe : 1 - δg)))
    return f, J
end
"Member k of vertex V is an unknown (inside its array, not fixed)."
@inline function star_ok(F, m, k, V, sh)
    f, J = star_member(k, V, sh)
    C = CartesianIndex(J)
    return f == 1 ? inbounds3(F[1], J) && isunknown(m[1], C) :
           f == 2 ? inbounds3(F[2], J) && isunknown(m[2], C) :
                    inbounds3(F[3], J) && isunknown(m[3], C)
end
"Value of the fields F at member k of vertex V; 0 if it is not an unknown."
@inline function star_val(F, m, k, V, sh)
    f, J = star_member(k, V, sh)
    T = eltype(F[1]); C = CartesianIndex(J)
    @inbounds if f == 1
        return (inbounds3(F[1], J) && isunknown(m[1], C)) ? T(F[1][C]) : zero(T)
    elseif f == 2
        return (inbounds3(F[2], J) && isunknown(m[2], C)) ? T(F[2][C]) : zero(T)
    else
        return (inbounds3(F[3], J) && isunknown(m[3], C)) ? T(F[3][C]) : zero(T)
    end
end
@inline star_vals(F, m, V, sh) = SVector(ntuple(k -> star_val(F, m, k, V, sh), Val(NSTAR)))
# y = (inverse block of vertex C) · r from the 78 stored entries, unrolled (each off-diagonal entry used twice): no
# 12×12 matrix is assembled, and every array index is a constant.
@generated function star_apply(B, C, r::SVector{NSTAR,T}) where {T}
    y = [Symbol(:y, k) for k in 1:NSTAR]
    ex = Expr[:($(y[k]) = zero(T)) for k in 1:NSTAR]
    for l in 1:NSTAR, k in 1:l
        s = upper_slot(k, l)
        if k == l
            push!(ex, :($(y[k]) += bget(B, $s, C) * r[$k]))
        else
            b = Symbol(:b, s)
            push!(ex, :($b = bget(B, $s, C)), :($(y[k]) += $b * r[$l]), :($(y[l]) += $b * r[$k]))
        end
    end
    return :(@inbounds begin $(ex...); SVector($(y...)) end)
end
# Store y in the 12 work slots of vertex C (unrolled).
@generated function star_store!(Y, C, y::SVector{N}) where {N}
    return :(@inbounds begin $([:(bset!(Y, $k, C, y[$k])) for k in 1:N]...); nothing end)
end

"""
    Ai = spd_inverse_n(A, τ)

Inverse of the symmetric N × N `A` (unit diagonal) through `A = L D Lᵀ` with clamped pivots (a modified Cholesky
factorisation), `L⁻ᵀ D'⁻¹ L⁻¹`: exactly `A⁻¹` when every pivot is at least `τ`. A pivot in `[-√eps, τ)` is a direction
the working precision cannot resolve (rounding makes it either sign): it is set to `τ` and decoupled from the later
directions (its column of `L` set to 0), so that the error does not propagate; the result stays symmetric positive
definite. A pivot below `-√eps`: `A` is not positive definite, and the result is NaN (an error for the caller).
Uncoupled rows and columns of `A` (identity rows) stay uncoupled, with exact zeros.
"""
@inline spd_inverse_n(A::SMatrix{N,N,T}, τ) where {N,T} = ldlt_inverse_unrolled(A, T(τ))

# --- the block inverse, unrolled -------------------------------------------------------------------------------------
#
# The algorithm, for a symmetric A with unit diagonal (written out as plain loops in `ldlt_inverse_reference`,
# test/test_patches_vertex3d.jl, which the tests compare with this version entry by entry):
#
#   1. A = L D Lᵀ:   d_j  = A_jj - Σ_{k<j} L_jk² d_k
#                    L_ij = (A_ij - Σ_{k<j} L_ik L_jk d_k) / d_j                    (i > j)
#      a pivot d_j < τ is set to τ, with L_ij = 0 (decoupled); d_j < -√eps flags A as not positive definite.
#   2. L⁻¹ (unit lower triangular):   (L⁻¹)_ij = -Σ_{k=j}^{i-1} L_ik (L⁻¹)_kj          (i > j)
#   3. A⁻¹ = L⁻ᵀ D⁻¹ L⁻¹:              X_ij = Σ_{k ≥ max(i,j)} (L⁻¹)_ki (L⁻¹)_kj / d_k
#
# Why unrolled: each entry is a local scalar (L_i_j, d_j, Li_i_j, X_i_j), so no array is created and nothing can be
# heap-allocated. The same algorithm on MMatrix work arrays allocated when bounds checks are on (`--check-bounds=yes`,
# as in CI): their error paths keep the arrays on the heap, an allocation on the CPU and an error inside a GPU kernel.
#
# Each step function below returns the assignments of one step, for a given N, as a list of expressions.

# names of the local scalars
sym_L(i, k)  = Symbol(:L_, i, :_, k)                       # L_ik, i > k
sym_d(k)     = Symbol(:d_, k)                              # pivot d_k
sym_Li(i, k) = i == k ? :(one(T)) : Symbol(:Li_, i, :_, k) # (L⁻¹)_ik, i ≥ k (unit diagonal)
sym_X(i, j)  = Symbol(:X_, min(i, j), :_, max(i, j))       # X_ij = X_ji
"`init - t₁ - t₂ - …` and `init + t₁ + t₂ + …` as expressions (the order of the loops of the reference)."
minus_sum(init, terms) = foldl((acc, t) -> :($acc - $t), terms; init)
plus_sum(init, terms)  = foldl((acc, t) -> :($acc + $t), terms; init)

"Step 1: the pivots d_j and the columns of L, clamped and decoupled where unresolved."
function ldlt_exprs(N)
    ex = Expr[]
    for j in 1:N
        pivot = minus_sum(:(A[$j, $j]), [:($(sym_L(j, k)) * $(sym_L(j, k)) * $(sym_d(k))) for k in 1:j-1])
        ok = Symbol(:ok_, j)
        push!(ex, :(s = $pivot), :(bad |= s < neg), :($ok = s >= τ), :($(sym_d(j)) = ifelse($ok, s, τ)))
        for i in j+1:N
            num = minus_sum(:(A[$i, $j]), [:($(sym_L(i, k)) * $(sym_L(j, k)) * $(sym_d(k))) for k in 1:j-1])
            push!(ex, :($(sym_L(i, j)) = ifelse($ok, $num / $(sym_d(j)), zero(T))))
        end
    end
    return ex
end

"Step 2: the entries of L⁻¹ below the diagonal."
function unit_lower_inverse_exprs(N)
    ex = Expr[]
    for j in 1:N, i in j+1:N
        entry = minus_sum(:(zero(T)), [:($(sym_L(i, k)) * $(sym_Li(k, j))) for k in j:i-1])
        push!(ex, :($(sym_Li(i, j)) = $entry))
    end
    return ex
end

"Step 3: the upper triangle of X = L⁻ᵀ D⁻¹ L⁻¹."
function inverse_exprs(N)
    ex = Expr[]
    for j in 1:N, i in 1:j
        entry = plus_sum(:(zero(T)), [:($(sym_Li(k, i)) * $(sym_Li(k, j)) / $(sym_d(k))) for k in j:N])
        push!(ex, :($(sym_X(i, j)) = $entry))
    end
    return ex
end

@generated function ldlt_inverse_unrolled(A::SMatrix{N,N,T}, τ::T) where {N,T}
    return quote
        neg = -sqrt(eps(T))
        bad = false
        @inbounds begin
            $(ldlt_exprs(N)...)
            $(unit_lower_inverse_exprs(N)...)
            $(inverse_exprs(N)...)
        end
        bad && return SMatrix{$N,$N,T}($(fill(:(T(NaN)), N * N)...))
        return SMatrix{$N,$N,T}($((sym_X(i, j) for j in 1:N for i in 1:N)...))
    end
end

# --- kernels -----------------------------------------------------------------------------------------------------------

"Probing, one colour: vertex V = start + (I - 1) .* step reads the response of its members' rows to member k."
@inline function star_probe_member_at!(I, Cv, B, Rs, R0s, Fs, ms, k, start, step, ih, sh)
    V = (start[1] + (I[1] - 1) * step[1], start[2] + (I[2] - 1) * step[2], start[3] + (I[3] - 1) * step[3])
    C = CartesianIndex(V)
    no = (nothing, nothing, nothing)
    @inbounds if star_ok(Fs, ms, k, V, sh)
        for l in 1:NSTAR
            star_ok(Fs, ms, l, V, sh) || continue
            v = (star_val(Rs, no, l, V, sh) - star_val(R0s, no, l, V, sh)) * ih
            badd!(B, upper_slot(k, l), C, l == k ? v : v / 2)
        end
    end
    return nothing
end

"Vertex I: its block replaced by its inverse (as `patch_factor_at!`, 12×12); NaN in B[1] if a diagonal ≤ 0."
@inline function star_factor_at!(I, B1, B, Fs, ms, sh, s)
    T = eltype(B1); V = (I[1], I[2], I[3])
    @inbounds begin
        ok = SVector(ntuple(k -> star_ok(Fs, ms, k, V, sh), Val(NSTAR)))
        A  = SMatrix{NSTAR,NSTAR,T}(ntuple(i -> (k = (i - 1) % NSTAR + 1; l = (i - 1) ÷ NSTAR + 1;
                                    (ok[k] & ok[l]) ? s * bget(B, upper_slot(k, l), I) : (k == l ? one(T) : zero(T))), Val(NSTAR * NSTAR)))
        d  = diag(A)
        if !all(>(zero(T)), d)
            B1[I] = T(NaN)
            return nothing
        end
        w  = one(T) ./ sqrt.(d)
        Ai = spd_inverse_n(A .* (w * w'), 16 * eps(T)) .* (w * w')
        for l in 1:NSTAR, k in 1:l
            bset!(B, upper_slot(k, l), I, Ai[k, l])
        end
    end
    return nothing
end

"Pass 1 at vertex I: Y[·][I] = (inverse block) · (its values of r)."
@inline function star_solve_at!(I, Y1, Y, B, rs, ms, sh)
    V = (I[1], I[2], I[3])
    star_store!(Y, I, star_apply(B, I, star_vals(rs, ms, V, sh)))
    return nothing
end

"Pass 2: z at node J of component F = the sum of its slots in the Y of its 4 vertices."
@inline function star_gather(Y, ::Val{F}, J, sh) where {F}
    e, g = others(F)
    V0 = (J[1] + (F == 1) * sh[1] + (e == 1 || g == 1), J[2] + (F == 2) * sh[2] + (e == 2 || g == 2),
          J[3] + (F == 3) * sh[3] + (e == 3 || g == 3))          # the vertex with δe = δg = 0
    k0 = 4 * (F - 1) + 1
    Ve = eshift(V0, e, -1); Vg = eshift(V0, g, -1); Veg = eshift(Ve, g, -1)
    return bget(Y, k0, CartesianIndex(V0)) + bget(Y, k0 + 1, CartesianIndex(Vg)) + bget(Y, k0 + 2, CartesianIndex(Ve)) +
           bget(Y, k0 + 3, CartesianIndex(Veg))
end
@inline function star_solve_gather_at!(I, z, vF, Y, mf, sh)
    @inbounds z[I] = isunknown(mf, I) ? star_gather(Y, vF, (I[1], I[2], I[3]), sh) : zero(eltype(z))
    return nothing
end
@inline function star_dr_at!(I, du, u, vF, Y, mf, sh, α, β, s)
    @inbounds if isunknown(mf, I)
        v = β * du[I] - s * star_gather(Y, vF, (I[1], I[2], I[3]), sh)
        du[I] = v
        u[I] += α * v
    else
        du[I] = zero(eltype(du))
    end
    return nothing
end

# --- CPU pass 1: one loop over all vertices, indices clamped (see `edge_solve_family_cpu!`) -------------------------

"Index offsets of the 12 members (relative to the vertex)."
star_offsets(sh) = ntuple(k -> star_member(k, (0, 0, 0), sh)[2], Val(NSTAR))
@inline function star_clamped_val(rs, ms, k, V, o)
    f = (k - 1) ÷ 4 + 1
    @inbounds if f == 1
        return mval3(rs[1], ms[1], clamp3(V .+ o, rs[1]))
    elseif f == 2
        return mval3(rs[2], ms[2], clamp3(V .+ o, rs[2]))
    else
        return mval3(rs[3], ms[3], clamp3(V .+ o, rs[3]))
    end
end
function star_solve_cpu!(M::VertexStar3D, rs, ms)
    B, Y, sh = M.B, M.Y, M.sh
    if any(isempty, rs)                                    # one cell across: checked path
        launch!(star_solve_at!, bslot(Y, 1), Y, B, rs, ms, sh)
        return nothing
    end
    nv = size(bslot(B, 1))
    cpu_kloop(star_solve_slab!, 1:nv[3], prod(nv), Y, B, rs, ms, sh, nv)   # threaded over k
    return nothing
end
function star_solve_slab!(ks, Y, B, rs, ms, sh, nv)
    os = star_offsets(sh)                                  # local (not an argument): kept out of memory in the loop
    @inbounds for k in ks, j in 1:nv[2]
        @simd for i in 1:nv[1]
            V = (i, j, k)
            r = SVector(ntuple(m -> star_clamped_val(rs, ms, m, V, os[m]), Val(NSTAR)))
            star_store!(Y, CartesianIndex(V), star_apply(B, CartesianIndex(V), r))
        end
    end
    return nothing
end
star_gather_cpu!(z, Y, vF, m, sh) = cpu_kloop(star_gather_slab!, axes(z, 3), length(z), z, Y, vF, m, sh)
function star_gather_slab!(ks, z, Y, vF, m, sh)
    T = eltype(z)
    @inbounds for k in ks, j in axes(z, 2)
        @simd for i in axes(z, 1)
            z[i, j, k] = ifelse(keep3(m, (i, j, k)), star_gather(Y, vF, (i, j, k), sh), zero(T))
        end
    end
    return nothing
end
star_dr_cpu!(du, u, Y, vF, m, sh, α, β, s) = cpu_kloop(star_dr_slab!, axes(du, 3), length(du), du, u, Y, vF, m, sh, α, β, s)
function star_dr_slab!(ks, du, u, Y, vF, m, sh, α, β, s)
    T = eltype(du)
    @inbounds for k in ks, j in axes(du, 2)
        @simd for i in axes(du, 1)
            v = ifelse(keep3(m, (i, j, k)), β * du[i, j, k] - s * star_gather(Y, vF, (i, j, k), sh), zero(T))
            du[i, j, k] = v
            u[i, j, k] += α * v
        end
    end
    return nothing
end

# --- construction ------------------------------------------------------------------------------------------------------

"""
Perturb each colour of each component in turn, evaluate, accumulate the blocks of the vertices holding a perturbed
member: a node I of component f is member 4(f-1) + 2δe + δg + 1 of the vertex with index I_f + sh_f along f and
I_d + 1 - δ_d along the two other directions d = e, g.
"""
function star_probe_colours!(M::VertexStar3D, residual!::F, R, x, args::Tuple, th, ih, ms) where {F}
    Rs, xs = comps(R), comps(x)
    ps = edge_periods(xs)
    sh = M.sh
    B1 = bslot(M.B, 1)
    nv = size(B1)
    for f in 1:3
        xc, xbc, mc, p = xs[f], M.xb[f], ms[f], ps[f]
        e, g = others(f)
        for col in CartesianIndices(p)
            c = Tuple(col)
            xv, xbv, mv = colour_view(xc, c, p), colour_view(xbc, c, p), colour_view(mc, c, p)
            launch!(perturb_at!, xv, xbv, mv, th)
            residual!(R, x, args...)
            for δe in 0:1, δg in 0:1
                k = 4 * (f - 1) + 2δe + δg + 1
                start = eshift(eshift(eshift(c, f, sh[f]), e, 1 - δe), g, 1 - δg)
                all(d -> start[d] <= nv[d], (1, 2, 3)) || continue
                Cv = view(B1, start[1]:p[1]:nv[1], start[2]:p[2]:nv[2], start[3]:p[3]:nv[3])
                launch!(star_probe_member_at!, Cv, M.B, Rs, M.R0, xs, ms, k, start, p, ih, sh)
            end
            launch!(restore_at!, xv, xbv)
        end
    end
    return nothing
end

function patch_sign(M::VertexStar3D)
    d = ntuple(k -> bslot(M.B, upper_slot(k, k)), Val(NSTAR))
    dmax, dmin = fmax(identity, d), -fmax(-, d)
    tol = 1000 * eps(realtype(d)) * max(dmax, -dmin)
    dmax > tol && dmin < -tol && throw(ArgumentError(
        "patch preconditioner: the diagonal changes sign (min $dmin, max $dmax)"))
    dmax == 0 && dmin == 0 && throw(ArgumentError("patch preconditioner: zero diagonal"))
    return dmin < 0 ? -1 : 1
end

"""
    l = patch_preconditioner!(M::StarPatches{:vertex,3}, residual!, R, x, args...; mask=nothing, h=1, base=:current)

Vertex-star preconditioner for 3D staggered velocity fields `x = (Vx, Vy, Vz)` (see [`StarPatches`](@ref)): additive
Schwarz on the 12×12 blocks of the Jacobian restricted to the twelve face velocities touching each grid vertex,
probed (as for the edge stars: 54 residual evaluations, plus two), symmetrised and inverted (clamped-pivot Cholesky,
as in 2D). Each star contains the six edge circulations at its vertex: fewer iterations than the edge stars, at about
three times the storage (78 numbers per vertex) and work per iteration. λmax of `M⁻¹A` is about 8–10 (each velocity is in
4 stars). Requirements, keywords and return value: as for the edge stars.
"""
function patch_preconditioner!(M::VertexStar3D, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, h=1,
                               base=:current) where {F,N}
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(M.x0, xs, "x"); check_workspace(M.R0, Rs, "R")
    ms = masks(mask, xs)
    check_masks(ms, xs)
    T  = realtype(xs)
    th = T(h); ih = one(T) / th
    copy3!(M.x0, xs)
    if base === :zero
        fzero!(M.xb)
    elseif base === :current
        copy3!(M.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    bzero!(M.B)
    copy3!(xs, M.xb)
    residual!(restructure(R, M.R0), x, args...)
    star_probe_colours!(M, residual!, R, x, args, th, ih, ms)
    synchronize(xs)
    copy3!(xs, M.x0)
    residual!(R, x, args...)
    s = patch_sign(M)
    M.s[] = s
    B1 = bslot(M.B, 1)
    launch!(star_factor_at!, B1, M.B, xs, ms, M.sh, T(s))
    fmax(v -> !isfinite(v), (M.B.a,)) && throw(ArgumentError(
        "patch preconditioner: a block is not positive definite (a non-positive diagonal entry, or a pivot " *
        "below -√eps after scaling to a unit diagonal)"))
    nres = 2 + sum(map(prod, edge_periods(xs)))
    return (; M, s, nres)
end

# --- application -------------------------------------------------------------------------------------------------------

"Pass 1 on any backend."
function star_pass1!(M::VertexStar3D, rs, ms)
    if isgpu(rs[1])
        launch!(star_solve_at!, bslot(M.Y, 1), M.Y, M.B, rs, ms, M.sh)
    else
        star_solve_cpu!(M, rs, ms)
    end
    return nothing
end

"""
    patch_solve!(z, M::StarPatches{:vertex,3}, r; mask=nothing)

`z = M⁻¹ r`: each unknown sums the rows of the inverse blocks of its four vertex stars. On fixed entries `z = 0`.
"""
function patch_solve!(z, M::VertexStar3D, r; mask=nothing)
    zs, rs = comps(z), comps(r)
    check_same(zs, rs, "patch_solve!: r"); check_workspace(M.x0, zs, "patch_solve!")
    ms = masks(mask, zs)
    check_masks(ms, zs)
    star_pass1!(M, rs, ms)
    if isgpu(zs[1])
        launch!(star_solve_gather_at!, zs[1], Val(1), M.Y, ms[1], M.sh)
        launch!(star_solve_gather_at!, zs[2], Val(2), M.Y, ms[2], M.sh)
        launch!(star_solve_gather_at!, zs[3], Val(3), M.Y, ms[3], M.sh)
    else
        star_gather_cpu!(zs[1], M.Y, Val(1), ms[1], M.sh)
        star_gather_cpu!(zs[2], M.Y, Val(2), ms[2], M.sh)
        star_gather_cpu!(zs[3], M.Y, Val(3), ms[3], M.sh)
    end
    return z
end

"""
    dr_update!(u, ∂u∂τ, R, M::StarPatches{:vertex,3}, p::DRParams; mask=nothing)

The DR update with the 3D vertex stars: `∂u∂τ = β ∂u∂τ - s M⁻¹ R`, `u += α ∂u∂τ` on the unknowns.
"""
function dr_update!(u, ∂u∂τ, R, M::VertexStar3D, p::DRParams; mask=nothing)
    us, ds, Rs = comps(u), comps(∂u∂τ), comps(R)
    ms = masks(mask, us)
    check_same(ds, us, "dr_update!: ∂u∂τ"); check_same(Rs, us, "dr_update!: R"); check_masks(ms, us)
    check_workspace(M.x0, us, "dr_update!: M")
    T = eltype(ds[1])
    α, β, s = T(p.α), T(p.β), T(p.s)
    star_pass1!(M, Rs, ms)
    if isgpu(ds[1])
        launch!(star_dr_at!, ds[1], us[1], Val(1), M.Y, ms[1], M.sh, α, β, s)
        launch!(star_dr_at!, ds[2], us[2], Val(2), M.Y, ms[2], M.sh, α, β, s)
        launch!(star_dr_at!, ds[3], us[3], Val(3), M.Y, ms[3], M.sh, α, β, s)
    else
        star_dr_cpu!(ds[1], us[1], M.Y, Val(1), ms[1], M.sh, α, β, s)
        star_dr_cpu!(ds[2], us[2], M.Y, Val(2), ms[2], M.sh, α, β, s)
        star_dr_cpu!(ds[3], us[3], M.Y, Val(3), ms[3], M.sh, α, β, s)
    end
    return nothing
end
