using Test
using Random
using LinearAlgebra
using MOADyna

include("quanty_akm_oracle.jl")
const PG = MOADyna.PointGroups

const _SEEDED_GROUPS = [
    (:C1,  1),  (:Ci,  2),  (:Cs,  2),
    (:C2,  2),  (:C2v, 4),  (:C2h, 4),
    (:C3,  3),  (:C3v, 6),
    (:C4,  4),  (:C4v, 8),  (:C4h, 8), (:S4, 4),
    (:D2,  4),  (:D2h, 8),
    (:D3,  6),  (:D3h, 12), (:D3d, 12),
    (:D4,  8),  (:D4h, 16),
    (:T,   12), (:Td,  24), (:Th,  24),
    (:O,   24), (:Oh,  48),
]

function _closure_error(D, G)
    maximum(opnorm(D[i] * D[j] - D[G.multable[i, j]]) for i in eachindex(D), j in eachindex(D))
end

@testset "Group operations and characters" begin
    groups = Dict(g => pointgroup(g) for g in reference_label_groups())
    @test all(length(groups[name].elements) == n for (name, n) in _SEEDED_GROUPS)
    @test all(ir.provenance == :reference for G in values(groups) for ir in G.irreps)
    @test all(norm(e.matrix' * e.matrix - I) < 1e-9 for G in values(groups) for e in G.elements)
    @test all(values(groups)) do G
        M = G.multable
        r = eachindex(G.elements)
        all(M[M[i,j],k] == M[i,M[j,k]] for i in r, j in r, k in r)
    end
    @test all(G.multable[i,j] == G.multable[j,i] == 1 for G in values(groups)
              for (i,j) in enumerate(G.inverses))
    @test all(sort(reduce(vcat, G.classes)) == eachindex(G.elements) for G in values(groups))
    @test all(sum(ir.dim^2 for ir in values(G.complex_irreps)) == length(G.elements)
              for G in values(groups))
    @test all(values(groups)) do G
        χ = hcat([ir.characters for ir in values(G.complex_irreps)]...)
        maximum(abs, χ' * Diagonal(length.(G.classes)) * χ - length(G.elements) * I) < 1e-6
    end
    @test maximum(_closure_error(ir.matrices, G) for G in values(groups)
                  for ir in values(G.complex_irreps)) < 1e-9
    @test maximum(abs(tr(D) - ir.characters[G.elem_class[i]]) for G in values(groups)
                  for ir in values(G.complex_irreps) for (i,D) in enumerate(ir.matrices)) < 1e-9

    G = groups[:C4]
    e = first(G.elements)
    @test GroupElement(e.matrix, :identity) in Set([e])
    table, fresh = character_table(G), character_table(G)
    @test all(getproperty(table, k) !== getproperty(fresh, k)
              for k in (:classes, :class_sizes, :irreps, :ir_dims, :characters))

    # Four one-dimensional irreps can share an initial four-dimensional block.
    Z = PG._class_operators(PG._regular_rep(G.multable), G.classes)
    blocks = PG._simultaneous_diagonalise(Matrix{ComplexF64}(I, 4, 4), Z)
    @test length(blocks) == 4
    V = hcat(blocks...)
    @test V' * V ≈ I
end

@testset "Mulliken labels and settings" begin
    labels(G) = getfield.(G.irreps, :label)
    @test labels(pointgroup(:Oh)) == [:A1g, :A2g, :Eg, :T1g, :T2g, :A1u, :A2u, :Eu, :T1u, :T2u]
    @test labels(pointgroup(:Td)) == labels(pointgroup(:O)) == [:A1, :A2, :E, :T1, :T2]
    @test labels(pointgroup(:C4v)) == [:A1, :A2, :B1, :B2, :E]
    @test labels(pointgroup(:C3v)) == [:A1, :A2, :E]
    settings = [(pointgroup(g), pointgroup(g; setting=:y)) for g in (:D3h, :D3d, :C3v, :D6h)]
    @test all(G.setting === :default && Y.setting === :y for (G,Y) in settings)
    @test all(length(Y.elements) == length(G.elements) && Set(Y.elements) != Set(G.elements)
              for (G,Y) in settings)
    @test all(sort(labels(Y)) == sort(labels(G)) for (G,Y) in settings)
    @test all(ir.provenance === :reference for (_,Y) in settings for ir in Y.irreps)
    @test all(norm(e.matrix' * e.matrix - I) < 1e-9 for (_,Y) in settings for e in Y.elements)
end

@testset "Wigner matrices, projectors and subduction" begin
    G = pointgroup(:Oh)
    @test maximum(_closure_error([wignerd(e, ℓ) for e in G.elements], G) for ℓ in 1:3) < 1e-9
    @test Set(classify_subspace(tr.(PG.wignerd_for(G, 2)), G)) == Set(subduce(G, 2))
    groups = pointgroup.((:Oh, :Td, :C4v, :D4h, :Th, :D3, :D2h, :C3v))
    Ps = [project(g, ir.label, ℓ) for g in groups for ℓ in 1:3 for ir in g.irreps]
    @test all(maximum(abs, P - P') < 1e-9 for P in Ps)
    @test all(maximum(abs, P^2 - P) < 1e-9 for P in Ps)
    @test all(groups) do g
        dims = Dict(ir.label => ir.real_dim for ir in g.irreps)
        all(sum(m * dims[lbl] for (lbl,m) in subduce(g, ℓ)) == 2ℓ + 1 for ℓ in 0:4)
    end
end

_akm_dict(out) = Dict((e.k, e.m) => e.coeff for e in out)
_akm_error(a,b) = maximum(abs(get(a,k,0) - get(b,k,0)) for k in union(keys(a), keys(b)); init=0.0)
_cf_matrix(ℓ, out) = sum(e.coeff * PG.Bkm_matrix(ℓ, e.k, e.m) for e in out)

@testset "Crystal-field linearity and Hermiticity" begin
    auto = PG._construct_pointgroup(:_test_unknown, :default, PG.POINTGROUP_GENERATORS[:S4])
    @test all(ir.provenance === :computed_auto for ir in auto.irreps)
    blocks = [Matrix{Float64}(I, m, m) for (_,m) in subduce(auto, 2)]
    @test_throws ArgumentError expand_clm(auto, 2, blocks)
    @test expand_clm(auto, 2, blocks; experimental=true) isa AbstractVector
    rng = MersenneTwister(13)
    for (G, ℓ) in ((pointgroup(:C4v), 3), (auto, 2))
        cf(p) = expand_clm(G, ℓ, p; experimental=G === auto)
        samples = [randn(rng, nparams(G, ℓ)) for _ in 1:10]
        ds = _akm_dict.(cf.(samples))
        @test all(abs(get(d, (k,-m), 0) - (-1.0)^m * conj(v)) < 1e-9
                  for d in ds for ((k,m), v) in d)
        @test all(1:5) do i
            a, b = ds[i], ds[i+5]
            expected = Dict(k => 0.7 * get(a,k,0) - 1.3 * get(b,k,0) for k in union(keys(a), keys(b)))
            _akm_error(_akm_dict(cf(0.7 * samples[i] - 1.3 * samples[i+5])), expected) < 1e-10
        end
        if G.name == :C4v
            @test all(m in (0, -4, 4) for d in ds for (_,m) in keys(d))
        end
    end
end

@testset "Oracle 4: Quanty Akm" begin
    rng = MersenneTwister(4242)
    @test all(!fix.broken && !isempty(fix.entries) && has_reference_labels(fix.group)
              for fix in QUANTY_AKM_FIXTURES)
    @test all(nparams(pointgroup(fix.group), fix.ell) == length(fix.param_names)
              for fix in QUANTY_AKM_FIXTURES)
    @test maximum(QUANTY_AKM_FIXTURES) do fix
        G = pointgroup(fix.group)
        maximum(1:3) do _
            p = randn(rng, length(fix.param_names))
            expected = Dict((e.k, e.m) => dot(e.coeffs, p) for e in fix.entries)
            _akm_error(_akm_dict(expand_clm(G, fix.ell, p)), expected)
        end
    end < 1e-10
end

function _cf_blocks(G, ℓ)
    Dl = PG.wignerd_for(G, ℓ)
    U, blocks = PG._symmetry_adapted_basis(G, ℓ, Dl)
    fields = PG._invariant_fields(Dl, ℓ)
    bases = Dict(b.label => PG._cf_block_basis(G, ℓ, b, U, fields) for b in blocks)
    return U, blocks, bases
end

function _cf_roundtrip(G, ℓ, rng)
    p = randn(rng, nparams(G, ℓ))
    U, blocks, bases = _cf_blocks(G, ℓ)
    H = zeros(ComplexF64, size(U))
    i = 1
    for b in blocks, P in bases[b.label]
        H[b.col_range, b.col_range] .+= p[i] .* P
        i += 1
    end
    direct = U * H * U'
    V = _cf_matrix(ℓ, expand_clm(G, ℓ, p))
    return i == length(p) + 1 && norm(U'U - I) < 1e-8 &&
           norm(V - V') < 1e-8 * max(1, norm(V)) &&
           norm(V - direct) < 1e-7 * max(1, norm(direct))
end

@testset "Crystal-field bases and reconstruction" begin
    gens = PG._hermitian_cf_generators.(1:3)
    @test all(norm(H - H') < 1e-12 for g in gens for H in g)
    @test all(PG._herm_rank(g) == (ℓ + 1) * (2ℓ + 1) for (ℓ,g) in enumerate(gens))
    A, B = ComplexF64[1 0; 0 -1], ComplexF64[0 im; -im 0]
    Q = PG._orthonormal_hermitian_basis([A, B, A])
    @test length(Q) == 2 && all(ishermitian, Q)
    @test [real(dot(X,Y)) for X in Q, Y in Q] ≈ I
    @test Q == PG._orthonormal_hermitian_basis([A, B, A])
    @test [nparams(pointgroup(g), ℓ) for (g,ℓ) in ((:D3d,2),(:C4v,3),(:D2h,2))] == [4,6,6]

    rng = MersenneTwister(2026)
    groups = pointgroup.(reference_label_groups())
    @test all(_cf_roundtrip(G, ℓ, rng) for G in groups for ℓ in 1:3)
    @test all(((:D3d,2), (:C3v,2), (:D3,3), (:S6,2), (:C5,3))) do (g, ℓ)
        G = pointgroup(g)
        Dl = PG.wignerd_for(G, ℓ)
        out = expand_clm(G, ℓ, randn(rng, nparams(G, ℓ)))
        all(out) do e
            B = PG.Bkm_matrix(ℓ, e.k, e.m)
            abs(e.coeff) ≤ 1e-9 || norm(sum(D * B * D' for D in Dl) / length(Dl)) > 1e-8
        end
    end
    R = [1 2 2; 2 1 -2; -2 2 -1] / 3
    G = rotate(pointgroup(:C3v), R)
    @test nparams(G, 2) == 4
    V = _cf_matrix(2, expand_clm(G, 2, randn(rng, 4)))
    @test maximum(norm(D * V - V * D) for D in PG.wignerd_for(G, 2)) < 1e-9
    @test _cf_roundtrip(rotate(pointgroup(:Td), R), 3, rng)

    # Tied largest entries in the irrep basis resolve deterministically by first coordinate.
    tied1 = only(PG._orthonormal_hermitian_basis([ComplexF64[-1 0; 0 -(1 + 1e-15)]]))
    tied2 = only(PG._orthonormal_hermitian_basis([ComplexF64[-(1 + 1e-15) 0; 0 -1]]))
    @test real(tied1[1, 1]) > 0 && tied1 ≈ tied2
end

@testset "D3d ℓ=2 and the Quanty D3dB/C trigonal field" begin
    function quanty_d3d(E, orientation=1)
        E0, E1, E2, E3 = E
        im3 = orientation * (2*sqrt(35)*E1 - 2*sqrt(35)*E2 - sqrt(70)*E3) / sqrt(50)
        Dict((0,0) => (E0 + 2*E1 + 2*E2)/5 + 0im,
             (2,0) => (E0 - E1 - 2*sqrt(2)*E3) + 0im,
             (4,0) => (9*E0 - 2*E1 - 7*E2 + 10*sqrt(2)*E3)/5 + 0im,
             (4,-3) => im3 * im,
             (4,3)  => im3 * im)
    end
    rng = MersenneTwister(3)
    @test all(Iterators.product((-1, 1), 1:5)) do (orientation, _)
        target = quanty_d3d(randn(rng, 4), orientation)
        V = sum(c * PG.Bkm_matrix(2, k, m) for ((k, m), c) in target)
        _akm_error(_akm_dict(PG._solve_Akm((V + V') / 2, 2)), target) < 1e-9
    end
    G = pointgroup(:D3d)
    ds = [_akm_dict(expand_clm(G, 2, randn(rng, 4))) for _ in 1:5]
    @test all(keys(d) ⊆ keys(quanty_d3d(zeros(4))) for d in ds)
    @test all(abs(imag(d[km])) < 1e-8 for d in ds for km in keys(d) if km[2] == 0)
    @test all(abs(real(d[(4,m)])) < 1e-8 for d in ds for m in (-3,3))
    @test all(abs(d[(4,3)] - d[(4,-3)]) < 1e-8 for d in ds)
end

@testset "Full and compact field blocks" begin
    G = pointgroup(:D3d)
    E = last(_cf_blocks(pointgroup(:C4v), 3))[:E]
    @test length(E) == 3 && all(norm(imag(P)) < 1e-9 for P in E)
    A = last(_cf_blocks(G, 3))[:A2u]
    @test 1 <= length(A) <= 3 && all(size(P) == (2,2) && norm(P - P') < 1e-9 for P in A)
    Eg = last(_cf_blocks(G, 2))[:Eg]
    @test length(Eg) == 3 && all(norm(P - P') < 1e-9 for P in Eg)
    H = first(P for P in Eg if norm(imag(P)) > 1e-6)
    out = expand_clm(G, 2, [zeros(ComplexF64,1,1), H])
    @test any(e.k == 4 && abs(e.m) == 3 && abs(e.coeff) > 1e-6 for e in out)
    @test_throws ArgumentError expand_clm(G, 2, [zeros(1,1), [1.0 0.4; 0.4 -0.7]])
    @test all(pointgroup.((:D3d, :C3v, :D4h))) do g
        expand_clm_central(g, 2, randn(MersenneTwister(1), length(subduce(g,2)))) isa AbstractVector
    end
    R = randn(MersenneTwister(11), ComplexF64, 5, 5)
    @test_throws ErrorException PG._solve_Akm(R + R', 2)
    @test PG._solve_Akm(1.3 * PG.Bkm_matrix(2,0,0) + 0.7 * PG.Bkm_matrix(2,2,0), 2) isa AbstractVector
end
