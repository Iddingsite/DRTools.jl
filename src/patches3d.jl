# Edge patches of a 3D staggered velocity field: additive Schwarz on the 4×4 blocks of the four face velocities around
# each grid edge (two components, in the plane normal to the edge).
#
# Why. As in 2D (src/patches.jl): a grad-div term γ ∇(∇·v) with γ ≫ η makes the divergence-free fields near-null modes
# of the momentum operator. In 3D they are the discrete curls of a vector potential living on the edges, and the
# smallest one is the circulation of the four face velocities around one edge (ψ_z = 1 on a z-edge: Vx above and
# below it, Vy left and right of it). Patches containing these circulations are robust in γ/η (Schöberl 1999). An edge
# patch is a 2D vertex patch of the plane normal to the edge.
#
# Families. Edges along z: fields (Vx, Vy); along y: (Vx, Vz); along x: (Vy, Vz). A family is named by its two
# directions (P, Q), P < Q (fields P and Q are the velocities normal to directions P and Q). Its edges E have vertex
# indices along P and Q (1:nc+1) and the cell index along the third direction (1:nc); members:
#   1: field P at E - sh_P e_P - e_Q,  2: field P at E - sh_P e_P,  3: field Q at E - e_P - sh_Q e_Q,  4: field Q at E - sh_Q e_Q,
# sh_f = 1 if field f holds its interior nodes only along its own direction (nc_f - 1), 0 if all (nc_f + 1). Members
# outside the arrays or fixed (mask) are identity rows of the block. Each face velocity is in 4 patches (2 families).
#
# Probing. Field f: period 2 along its own direction, 3 across (18 colours per field, 54 residual evaluations): as in
# 2D, the members of a patch are within one index across the edge, and two nodes of field f two apart along f are
# never in one patch.
#
# Storage: per family, 10 block entries per edge in one array (`slot_storage`: slot first on the CPU, last on GPUs).
# Application, λ estimates: as in 2D.

const EDGE_FAMILIES = ((1, 2), (1, 3), (2, 3))

"3D edge stars (`StarPatches{:edge,3}`): the workspace for `x = (Vx, Vy, Vz)`."
function edge_star_3d(R, x)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    (length(xs) == 3 && all(c -> ndims(c) == 3, xs)) ||
        throw(ArgumentError("StarPatches{:edge}: x = (Vx, Vy, Vz), three 3D fields"))
    foreach(Base.require_one_based_indexing, xs)
    Vx, Vy, Vz = xs
    nc = (size(Vy, 1), size(Vx, 2), size(Vx, 3))
    d  = ntuple(f -> nc[f] + 1 - size(xs[f], f), 3)
    ok = all(in((0, 2)), d) && size(Vy, 3) == nc[3] && size(Vz, 1) == nc[1] && size(Vz, 2) == nc[2]
    ok || throw(ArgumentError("StarPatches{:edge}: sizes $(map(size, xs)) are not a staggered (Vx, Vy, Vz) triple: expected " *
                              "Vx (ncx ± 1) × ncy × ncz, Vy ncx × (ncy ± 1) × ncz, Vz ncx × ncy × (ncz ± 1)"))
    T = realtype(xs)
    ne(P, Q) = ntuple(k -> k == P || k == Q ? nc[k] + 1 : nc[k], 3)
    B = map(PQ -> slot_storage(Vx, T, 10, ne(PQ...)), EDGE_FAMILIES)
    Y = map(PQ -> slot_storage(Vx, T, 4, isgpu(Vx) ? (0, 0, 0) : ne(PQ...)), EDGE_FAMILIES)   # Y: CPU path only
    return EdgeStar3D(map(v -> v ÷ 2, d), B, fsimilar(xs), fsimilar(xs), fsimilar(Rs), fsimilar(xs), fsimilar(xs), Y,
                       Ref(0))
end

# --- layout ------------------------------------------------------------------------------------------------------------

@inline eshift(E::NTuple{3,Int}, d, δ) = (E[1] + (d == 1) * δ, E[2] + (d == 2) * δ, E[3] + (d == 3) * δ)
"Index of member k of edge E of family (P, Q): field P for k ≤ 2, field Q otherwise."
@inline function edge_member(k, E, ::Val{P}, ::Val{Q}, sh) where {P,Q}
    k == 1 && return eshift(eshift(E, P, -sh[P]), Q, -1)
    k == 2 && return eshift(E, P, -sh[P])
    k == 3 && return eshift(eshift(E, P, -1), Q, -sh[Q])
    return eshift(E, Q, -sh[Q])
end
@inline inbounds3(A, J) = (1 <= J[1] <= size(A, 1)) & (1 <= J[2] <= size(A, 2)) & (1 <= J[3] <= size(A, 3))
"Member k of edge E (family P, Q; fields Fa = field P, Fb = field Q) is an unknown."
@inline function edge_member_ok(Fa, Fb, ma, mb, k, E, vP, vQ, sh)
    J = edge_member(k, E, vP, vQ, sh)
    return k <= 2 ? inbounds3(Fa, J) && isunknown(ma, CartesianIndex(J)) :
                    inbounds3(Fb, J) && isunknown(mb, CartesianIndex(J))
end
"Value of (Fa, Fb) at member k of edge E; 0 if it is not an unknown."
@inline function edge_member_val(Fa, Fb, ma, mb, k, E, vP, vQ, sh)
    J = edge_member(k, E, vP, vQ, sh)
    T = eltype(Fa)
    @inbounds if k <= 2
        return (inbounds3(Fa, J) && isunknown(ma, CartesianIndex(J))) ? Fa[J...] : zero(T)
    else
        return (inbounds3(Fb, J) && isunknown(mb, CartesianIndex(J))) ? T(Fb[J...]) : zero(T)
    end
end
@inline edge_vals(Fa, Fb, ma, mb, E, vP, vQ, sh) =
    SVector(edge_member_val(Fa, Fb, ma, mb, 1, E, vP, vQ, sh), edge_member_val(Fa, Fb, ma, mb, 2, E, vP, vQ, sh),
            edge_member_val(Fa, Fb, ma, mb, 3, E, vP, vQ, sh), edge_member_val(Fa, Fb, ma, mb, 4, E, vP, vQ, sh))
"Copy the three fields (explicit, see `copy2!`)."
@inline copy3!(a::Tuple, b::Tuple) = (copyto!(a[1], b[1]); copyto!(a[2], b[2]); copyto!(a[3], b[3]); a)
@inline copyfields!(a::NTuple{2,Any}, b::Tuple) = copy2!(a, b)
@inline copyfields!(a::NTuple{3,Any}, b::Tuple) = copy3!(a, b)

# --- kernels -----------------------------------------------------------------------------------------------------------

"Probing, one colour: edge E = start + (I - 1) .* step reads the response of its members' rows to member k."
@inline function edge_probe_member_at!(I, Cv, B, Ra, Rb, R0a, R0b, Fa, Fb, ma, mb, k, start, step, ih, vP, vQ, sh)
    E = (start[1] + (I[1] - 1) * step[1], start[2] + (I[2] - 1) * step[2], start[3] + (I[3] - 1) * step[3])
    C = CartesianIndex(E)
    @inbounds if edge_member_ok(Fa, Fb, ma, mb, k, E, vP, vQ, sh)
        for l in 1:4
            edge_member_ok(Fa, Fb, ma, mb, l, E, vP, vQ, sh) || continue
            v = (edge_member_val(Ra, Rb, nothing, nothing, l, E, vP, vQ, sh) -
                 edge_member_val(R0a, R0b, nothing, nothing, l, E, vP, vQ, sh)) * ih
            badd!(B, upper4(k, l), C, l == k ? v : v / 2)
        end
    end
    return nothing
end

"Edge I of family (P, Q): its block replaced by its inverse (as `patch_factor_at!`); NaN in B[1] if a diagonal ≤ 0."
@inline function edge_factor_at!(I, B1, B, Fa, Fb, ma, mb, vP, vQ, sh, s)
    T = eltype(B1); E = (I[1], I[2], I[3])
    @inbounds begin
        ok = SVector(edge_member_ok(Fa, Fb, ma, mb, 1, E, vP, vQ, sh), edge_member_ok(Fa, Fb, ma, mb, 2, E, vP, vQ, sh),
                     edge_member_ok(Fa, Fb, ma, mb, 3, E, vP, vQ, sh), edge_member_ok(Fa, Fb, ma, mb, 4, E, vP, vQ, sh))
        b  = ntuple(m -> s * bget(B, m, I), Val(10))
        e(k, l) = (ok[k] & ok[l]) ? b[upper4(k, l)] : (k == l ? one(T) : zero(T))
        A  = SMatrix{4,4,T}(e(1, 1), e(2, 1), e(3, 1), e(4, 1), e(1, 2), e(2, 2), e(3, 2), e(4, 2),
                            e(1, 3), e(2, 3), e(3, 3), e(4, 3), e(1, 4), e(2, 4), e(3, 4), e(4, 4))
        d  = diag(A)
        if !all(>(zero(T)), d)
            B1[I] = T(NaN)
            return nothing
        end
        w  = one(T) ./ sqrt.(d)
        Ai = spd_inverse(A .* (w * w'), 16 * eps(T)) .* (w * w')
        for l in 1:4, k in 1:l
            bset!(B, upper4(k, l), I, Ai[k, l])
        end
    end
    return nothing
end

"(Row k of the inverse block of edge E) · (its values of r)."
@inline function edge_row(B, k, E, ra, rb, ma, mb, vP, vQ, sh)
    C = CartesianIndex(E)
    row = SVector(bget(B, upper4(k, 1), C), bget(B, upper4(k, 2), C), bget(B, upper4(k, 3), C), bget(B, upper4(k, 4), C))
    return dot(row, edge_vals(ra, rb, ma, mb, E, vP, vQ, sh))
end
"Contribution of family (P, Q) to z at node I of field P (members 2 and 1 of its two edges) or of field Q (4 and 3)."
@inline function edge_za(B, I, ra, rb, ma, mb, vP::Val{P}, vQ::Val{Q}, sh) where {P,Q}
    E = eshift(I, P, sh[P])
    return edge_row(B, 2, E, ra, rb, ma, mb, vP, vQ, sh) + edge_row(B, 1, eshift(E, Q, 1), ra, rb, ma, mb, vP, vQ, sh)
end
@inline function edge_zb(B, I, ra, rb, ma, mb, vP::Val{P}, vQ::Val{Q}, sh) where {P,Q}
    E = eshift(I, Q, sh[Q])
    return edge_row(B, 4, E, ra, rb, ma, mb, vP, vQ, sh) + edge_row(B, 3, eshift(E, P, 1), ra, rb, ma, mb, vP, vQ, sh)
end
"z = M⁻¹ r at node I of field F: the sum over its two families (two edges each)."
@inline function edge_z(I, ::Val{F}, B, r, m, sh) where {F}
    J = (I[1], I[2], I[3])
    V1, V2, V3 = Val(1), Val(2), Val(3)
    if F == 1
        return edge_za(B[1], J, r[1], r[2], m[1], m[2], V1, V2, sh) + edge_za(B[2], J, r[1], r[3], m[1], m[3], V1, V3, sh)
    elseif F == 2
        return edge_zb(B[1], J, r[1], r[2], m[1], m[2], V1, V2, sh) + edge_za(B[3], J, r[2], r[3], m[2], m[3], V2, V3, sh)
    else
        return edge_zb(B[2], J, r[1], r[3], m[1], m[3], V1, V3, sh) + edge_zb(B[3], J, r[2], r[3], m[2], m[3], V2, V3, sh)
    end
end
@inline function edge_solve_at!(I, z, vF, B, r, m, mf, sh)
    @inbounds z[I] = isunknown(mf, I) ? edge_z(I, vF, B, r, m, sh) : zero(eltype(z))
    return nothing
end
@inline function edge_dr_at!(I, du, u, vF, B, R, m, mf, sh, α, β, s)
    @inbounds if isunknown(mf, I)
        v = β * du[I] - s * edge_z(I, vF, B, R, m, sh)
        du[I] = v
        u[I] += α * v
    else
        du[I] = zero(eltype(du))
    end
    return nothing
end

# --- CPU: two passes (each edge solved once) ------------------------------------------------------------------------

"Inverse block of edge C as an SMatrix."
@inline function edge_inverse(B, C)
    b1, b2, b3, b4, b5 = bget(B, 1, C), bget(B, 2, C), bget(B, 3, C), bget(B, 4, C), bget(B, 5, C)
    b6, b7, b8, b9, b10 = bget(B, 6, C), bget(B, 7, C), bget(B, 8, C), bget(B, 9, C), bget(B, 10, C)
    return SMatrix{4,4}(b1, b2, b4, b7, b2, b3, b5, b8, b4, b5, b6, b9, b7, b8, b9, b10)
end
@inline mval3(r, ::Nothing, J) = @inbounds r[J...]
@inline mval3(r, m, J) = @inbounds ifelse(iszero(m[J...]), zero(eltype(r)), r[J...])
@inline clamp3(J, A) = (clamp(J[1], 1, size(A, 1)), clamp(J[2], 1, size(A, 2)), clamp(J[3], 1, size(A, 3)))
"""
Pass 1, family (P, Q): Y[·][E] = (inverse block of edge E) · (its values of r), one loop over all edges. A member
outside its array is an identity row of the block, so the inverse couples it to the other members by exact zeros: its
value is read at the nearest index inside the array (finite, multiplied by 0 in the members' rows), and its own Y slot
is never gathered. Fixed members (mask) are read as 0. (Splitting off an unclamped interior loop was measured slower.)
"""
function edge_solve_family_cpu!(Y, B, ra, rb, ma, mb, vP::Val{P}, vQ::Val{Q}, sh) where {P,Q}
    ne = size(bslot(B, 1))
    if isempty(ra) || isempty(rb)                          # no index to clamp to (one cell across): checked path
        for C in CartesianIndices(ne)
            y = edge_inverse(B, C) * edge_vals(ra, rb, ma, mb, Tuple(C), vP, vQ, sh)
            bset!(Y, 1, C, y[1]); bset!(Y, 2, C, y[2]); bset!(Y, 3, C, y[3]); bset!(Y, 4, C, y[4])
        end
        return nothing
    end
    cpu_kloop(edge_solve_slab!, 1:ne[3], prod(ne), Y, B, ra, rb, ma, mb, vP, vQ, sh, ne)   # threaded over k
    return nothing
end
function edge_solve_slab!(ks, Y, B, ra, rb, ma, mb, ::Val{P}, ::Val{Q}, sh, ne) where {P,Q}
    o1 = eshift(eshift((0, 0, 0), P, -sh[P]), Q, -1); o2 = eshift((0, 0, 0), P, -sh[P])
    o3 = eshift(eshift((0, 0, 0), P, -1), Q, -sh[Q]); o4 = eshift((0, 0, 0), Q, -sh[Q])
    @inbounds for k in ks, j in 1:ne[2]
        @simd for i in 1:ne[1]
            E = (i, j, k)
            r = SVector(mval3(ra, ma, clamp3(E .+ o1, ra)), mval3(ra, ma, clamp3(E .+ o2, ra)),
                        mval3(rb, mb, clamp3(E .+ o3, rb)), mval3(rb, mb, clamp3(E .+ o4, rb)))
            y = edge_inverse(B, CartesianIndex(E)) * r
            C = CartesianIndex(E)
            bset!(Y, 1, C, y[1]); bset!(Y, 2, C, y[2]); bset!(Y, 3, C, y[3]); bset!(Y, 4, C, y[4])
        end
    end
    return nothing
end
function edge_solve_cpu!(M::EdgeStar3D, r, m)
    V1, V2, V3 = Val(1), Val(2), Val(3)
    edge_solve_family_cpu!(M.Y[1], M.B[1], r[1], r[2], m[1], m[2], V1, V2, M.sh)
    edge_solve_family_cpu!(M.Y[2], M.B[2], r[1], r[3], m[1], m[3], V1, V3, M.sh)
    edge_solve_family_cpu!(M.Y[3], M.B[3], r[2], r[3], m[2], m[3], V2, V3, M.sh)
    return nothing
end
"Pass 2: z at node J of field F from the Y of its four edges."
@inline function edge_gather(Y, ::Val{F}, J, sh) where {F}
    @inbounds if F == 1
        E1 = eshift(J, 1, sh[1])
        return bget(Y[1], 2, CartesianIndex(E1)) + bget(Y[1], 1, CartesianIndex(eshift(E1, 2, 1))) + bget(Y[2], 2, CartesianIndex(E1)) +
               bget(Y[2], 1, CartesianIndex(eshift(E1, 3, 1)))
    elseif F == 2
        E2 = eshift(J, 2, sh[2])
        return bget(Y[1], 4, CartesianIndex(E2)) + bget(Y[1], 3, CartesianIndex(eshift(E2, 1, 1))) + bget(Y[3], 2, CartesianIndex(E2)) +
               bget(Y[3], 1, CartesianIndex(eshift(E2, 3, 1)))
    else
        E3 = eshift(J, 3, sh[3])
        return bget(Y[2], 4, CartesianIndex(E3)) + bget(Y[2], 3, CartesianIndex(eshift(E3, 1, 1))) + bget(Y[3], 4, CartesianIndex(E3)) +
               bget(Y[3], 3, CartesianIndex(eshift(E3, 2, 1)))
    end
end
@inline keep3(::Nothing, J) = true
@inline keep3(m, J) = @inbounds !iszero(m[J...])
edge_gather_cpu!(z, Y, vF, m, sh) = cpu_kloop(edge_gather_slab!, axes(z, 3), length(z), z, Y, vF, m, sh)
function edge_gather_slab!(ks, z, Y, vF, m, sh)
    T = eltype(z)
    @inbounds for k in ks, j in axes(z, 2)
        @simd for i in axes(z, 1)
            J = (i, j, k)
            z[i, j, k] = ifelse(keep3(m, J), edge_gather(Y, vF, J, sh), zero(T))
        end
    end
    return nothing
end
edge_dr_cpu!(du, u, Y, vF, m, sh, α, β, s) = cpu_kloop(edge_dr_slab!, axes(du, 3), length(du), du, u, Y, vF, m, sh, α, β, s)
function edge_dr_slab!(ks, du, u, Y, vF, m, sh, α, β, s)
    T = eltype(du)
    @inbounds for k in ks, j in axes(du, 2)
        @simd for i in axes(du, 1)
            J = (i, j, k)
            v = ifelse(keep3(m, J), β * du[i, j, k] - s * edge_gather(Y, vF, J, sh), zero(T))
            du[i, j, k] = v
            u[i, j, k] += α * v
        end
    end
    return nothing
end

# --- construction ------------------------------------------------------------------------------------------------------

"Colour periods of the probing: 2 along the field's own direction, 3 across (clamped to the sizes)."
edge_periods(xs) = ntuple(f -> colour_period(ntuple(d -> d == f ? 2 : 3, 3), size(xs[f])), 3)

"Probe kernel on the edges start:step:end of family `fam` (member k perturbed in each)."
function probe_edges!(M::EdgeStar3D, ::Val{fam}, Rs, xs, ms, k, start, step, ih) where {fam}
    P, Q = EDGE_FAMILIES[fam]
    B = M.B[fam]
    B1 = bslot(B, 1)
    ne = size(B1)
    all(d -> start[d] <= ne[d], (1, 2, 3)) || return nothing
    Cv = view(B1, start[1]:step[1]:ne[1], start[2]:step[2]:ne[2], start[3]:step[3]:ne[3])
    launch!(edge_probe_member_at!, Cv, B, Rs[P], Rs[Q], M.R0[P], M.R0[Q], xs[P], xs[Q], ms[P], ms[Q], k, start, step,
            ih, Val(P), Val(Q), M.sh)
    return nothing
end
"Probe the edges of family `fam` holding a perturbed node of field f (colour start c, period p)."
@inline function probe_family!(M::EdgeStar3D, vfam::Val{fam}, f, c, p, Rs, xs, ms, ih) where {fam}
    P, Q = EDGE_FAMILIES[fam]
    sh = M.sh
    if f == P
        E = eshift(c, P, sh[P])
        probe_edges!(M, vfam, Rs, xs, ms, 2, E, p, ih)
        probe_edges!(M, vfam, Rs, xs, ms, 1, eshift(E, Q, 1), p, ih)
    elseif f == Q
        E = eshift(c, Q, sh[Q])
        probe_edges!(M, vfam, Rs, xs, ms, 4, E, p, ih)
        probe_edges!(M, vfam, Rs, xs, ms, 3, eshift(E, P, 1), p, ih)
    end
    return nothing
end

"""
Perturb each colour of each field in turn, evaluate, accumulate the blocks of the edges holding a perturbed member: a
node I of field f is, in each family (P, Q) containing f, member 2 of edge I + sh_P e_P and member 1 of I + sh_P e_P + e_Q
(f = P), or member 4 of I + sh_Q e_Q and member 3 of I + sh_Q e_Q + e_P (f = Q).
"""
function edge_probe_colours!(M::EdgeStar3D, residual!::F, R, x, args::Tuple, th, ih, ms) where {F}
    Rs, xs = comps(R), comps(x)
    ps = edge_periods(xs)
    for f in 1:3
        xc, xbc, mc, p = xs[f], M.xb[f], ms[f], ps[f]
        for col in CartesianIndices(p)
            c = Tuple(col)
            xv, xbv, mv = colour_view(xc, c, p), colour_view(xbc, c, p), colour_view(mc, c, p)
            launch!(perturb_at!, xv, xbv, mv, th)
            residual!(R, x, args...)
            probe_family!(M, Val(1), f, c, p, Rs, xs, ms, ih)
            probe_family!(M, Val(2), f, c, p, Rs, xs, ms, ih)
            probe_family!(M, Val(3), f, c, p, Rs, xs, ms, ih)
            launch!(restore_at!, xv, xbv)
        end
    end
    return nothing
end

function patch_sign(M::EdgeStar3D)
    d = (bslot(M.B[1], 1), bslot(M.B[1], 3), bslot(M.B[1], 6), bslot(M.B[1], 10), bslot(M.B[2], 1), bslot(M.B[2], 3),
         bslot(M.B[2], 6), bslot(M.B[2], 10), bslot(M.B[3], 1), bslot(M.B[3], 3), bslot(M.B[3], 6), bslot(M.B[3], 10))
    dmax, dmin = fmax(identity, d), -fmax(-, d)
    tol = 1000 * eps(realtype(d)) * max(dmax, -dmin)
    dmax > tol && dmin < -tol && throw(ArgumentError(
        "patch preconditioner: the diagonal changes sign (min $dmin, max $dmax)"))
    dmax == 0 && dmin == 0 && throw(ArgumentError("patch preconditioner: zero diagonal"))
    return dmin < 0 ? -1 : 1
end

"""
    l = patch_preconditioner!(M::StarPatches{:edge}, residual!, R, x, args...; mask=nothing, h=1, base=:current)

Edge-patch preconditioner of a DR scheme for 3D staggered velocity fields `x = (Vx, Vy, Vz)` (see
[`StarPatches`](@ref)): additive Schwarz on the 4×4 blocks of the Jacobian restricted to the four face velocities around
each grid edge (three families: edges along x, y, z), probed (period 2 along the field's direction, 3 across: 54
residual evaluations, plus two), symmetrised and inverted as in 2D. λmax of `M⁻¹A` is larger than in 2D (each velocity
is in 4 patches): about 12; estimate it with [`λmax_lanczos!`](@ref) (keyword `M`).

Requirements: a symmetric positive definite operator whose rows couple only to unknowns within one grid spacing in
each direction (the standard staggered Stokes stencil). Couplings reaching further (e.g. a Newton Jacobian whose
effective viscosity interpolates strain rates between centres and vertices) are not detected and contaminate the
probed blocks. A non-positive diagonal entry is an `ArgumentError`.

Keywords (`mask`, `h`, `base`) and return value `(; M, s, nres)`: as for [`patch_preconditioner!`](@ref) with
[`StarPatches`](@ref).
"""
function patch_preconditioner!(M::EdgeStar3D, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, h=1,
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
    foreach(bzero!, M.B)
    copy3!(xs, M.xb)
    residual!(restructure(R, M.R0), x, args...)
    edge_probe_colours!(M, residual!, R, x, args, th, ih, ms)
    synchronize(xs)
    copy3!(xs, M.x0)
    residual!(R, x, args...)
    s = patch_sign(M)
    M.s[] = s
    V1, V2, V3 = Val(1), Val(2), Val(3)
    launch!(edge_factor_at!, bslot(M.B[1], 1), M.B[1], xs[1], xs[2], ms[1], ms[2], V1, V2, M.sh, T(s))
    launch!(edge_factor_at!, bslot(M.B[2], 1), M.B[2], xs[1], xs[3], ms[1], ms[3], V1, V3, M.sh, T(s))
    launch!(edge_factor_at!, bslot(M.B[3], 1), M.B[3], xs[2], xs[3], ms[2], ms[3], V2, V3, M.sh, T(s))
    fmax(v -> !isfinite(v), (M.B[1].a, M.B[2].a, M.B[3].a)) && throw(ArgumentError(
        "patch preconditioner: a block is not positive definite (a non-positive diagonal entry, or a pivot " *
        "below -√eps after scaling to a unit diagonal)"))
    nres = 2 + sum(map(prod, edge_periods(xs)))
    return (; M, s, nres)
end

# --- application -------------------------------------------------------------------------------------------------------

"""
    patch_solve!(z, M::EdgeStar3D, r; mask=nothing)

`z = M⁻¹ r`: each unknown sums the rows of the inverse blocks of its four edges. On fixed entries `z = 0`.
"""
function patch_solve!(z, M::EdgeStar3D, r; mask=nothing)
    zs, rs = comps(z), comps(r)
    check_same(zs, rs, "patch_solve!: r"); check_workspace(M.x0, zs, "patch_solve!")
    ms = masks(mask, zs)
    check_masks(ms, zs)
    if isgpu(zs[1])
        launch!(edge_solve_at!, zs[1], Val(1), M.B, rs, ms, ms[1], M.sh)
        launch!(edge_solve_at!, zs[2], Val(2), M.B, rs, ms, ms[2], M.sh)
        launch!(edge_solve_at!, zs[3], Val(3), M.B, rs, ms, ms[3], M.sh)
    else
        edge_solve_cpu!(M, rs, ms)
        edge_gather_cpu!(zs[1], M.Y, Val(1), ms[1], M.sh)
        edge_gather_cpu!(zs[2], M.Y, Val(2), ms[2], M.sh)
        edge_gather_cpu!(zs[3], M.Y, Val(3), ms[3], M.sh)
    end
    return z
end

"""
    dr_update!(u, ∂u∂τ, R, M::EdgeStar3D, p::DRParams; mask=nothing)

The DR update with the edge-patch preconditioner: `∂u∂τ = β ∂u∂τ - s M⁻¹ R`, `u += α ∂u∂τ` on the unknowns.
"""
function dr_update!(u, ∂u∂τ, R, M::EdgeStar3D, p::DRParams; mask=nothing)
    us, ds, Rs = comps(u), comps(∂u∂τ), comps(R)
    ms = masks(mask, us)
    check_same(ds, us, "dr_update!: ∂u∂τ"); check_same(Rs, us, "dr_update!: R"); check_masks(ms, us)
    check_workspace(M.x0, us, "dr_update!: M")
    T = eltype(ds[1])
    α, β, s = T(p.α), T(p.β), T(p.s)
    if isgpu(ds[1])
        launch!(edge_dr_at!, ds[1], us[1], Val(1), M.B, Rs, ms, ms[1], M.sh, α, β, s)
        launch!(edge_dr_at!, ds[2], us[2], Val(2), M.B, Rs, ms, ms[2], M.sh, α, β, s)
        launch!(edge_dr_at!, ds[3], us[3], Val(3), M.B, Rs, ms, ms[3], M.sh, α, β, s)
    else
        edge_solve_cpu!(M, Rs, ms)
        edge_dr_cpu!(ds[1], us[1], M.Y, Val(1), ms[1], M.sh, α, β, s)
        edge_dr_cpu!(ds[2], us[2], M.Y, Val(2), ms[2], M.sh, α, β, s)
        edge_dr_cpu!(ds[3], us[3], M.Y, Val(3), ms[3], M.sh, α, β, s)
    end
    return nothing
end
