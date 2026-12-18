using LinearAlgebra
using SparseArrays
using Random: MersenneTwister
using MOADyna.Responses: block_lanczos, cf_block, _cf_grid, _build_T_K, _resolvent_from_lanczos

@testset "Block Lanczos and the projected resolvent" begin
    rng = MersenneTwister(0)
    N = 200
    A = randn(rng, ComplexF64, N, N)
    H = sparse((A + A') / 2)
    X = randn(rng, ComplexF64, N, 3)
    L = block_lanczos(H, X; krylovdim=N+5, reorth=:full, tol=1e-14, deflate_tol=1e-14)
    zs = collect(-5.0:2.5:5.0) .+ 0.25im
    χ = _cf_grid(L.α, L.β, L.R, zs, identity, ComplexF64)
    expected = stack(z -> X' * ((z*I - Matrix(H)) \ X), zs)
    @test size(χ) == (3, 3, length(zs))
    @test maximum(abs, χ - expected) < 1e-9
    @test cf_block(L.α, L.β, conj(zs[1])) ≈ cf_block(L.α, L.β, zs[1])' atol=1e-12

    @testset "Dependent and independent source columns" begin
        v1, v2 = X[:, 1], X[:, 2]
        dependent = block_lanczos(H, hcat(v1, v2, v1 + v2); krylovdim=30, deflate_tol=1e-10)
        @test size(dependent.R) == (2, 3)
        @test dependent.n_iter ≥ 25 && all(a -> size(a) == (2, 2), dependent.α)

        kept = block_lanczos(H, X[:, 1:2]; krylovdim=50, retain_basis=true, tol=1e-14)
        V = kept.V_basis
        @test kept.n_iter == length(kept.α) == 50 && length(V) == 51
        @test maximum(norm(v' * v - I) for v in V) < 1e-10
        @test maximum(norm(V[k]' * V[k+1]) for k in 1:10) < 1e-9
        T = _build_T_K(kept.α, kept.β)
        @test size(T, 1) == sum(k -> size(V[k], 2), eachindex(kept.α))

        full = block_lanczos(H, X[:, 1:2]; krylovdim=12, reorth=:full, retain_basis=true)
        Q = hcat(full.V_basis...)
        @test norm(Q' * Q - I) < 1e-9
    end

    @testset "Disconnected sources retain their original coordinates" begin
        rows = [31, 170]
        Hs = sparse(ComplexF64.(Diagonal(range(-1, 1; length=256))))
        Hs[31, 170] = 0.1 + 0.2im
        Hs[170, 31] = 0.1 - 0.2im
        Xs = zeros(ComplexF64, 256, 5)
        Xs[rows, :] = randn(rng, ComplexF64, 2, 5)
        result = block_lanczos(Hs, Xs; krylovdim=64, reorth=:full,
                               retain_basis=true, threaded=true)
        @test result.converged && size(result.R) == (2, 5)
        @test all(size(V, 1) == 256 for V in result.V_basis)
        @test result.V_basis[1] * result.R ≈ Xs atol=1e-12
        z = 0.2 + 0.4im
        exact = Xs[rows, :]' * ((z*I - Matrix(Hs[rows, rows])) \ Xs[rows, :])
        @test result.R' * cf_block(result.α, result.β, z) * result.R ≈ exact atol=1e-10
    end

    @testset "Capped intermediate propagator" begin
        f = FermionSite{6}(:s)
        h = Hilbert(:s => f)
        b = basis(h, n_fermion(h) == 1)
        A6 = randn(MersenneTwister(0xCAFE), 6, 6)
        H6 = sparse(A6 + A6')
        Tin, Tout = cdag(f, 2) * c(f, 1), cdag(f, 2) * c(f, 3)
        ψ = ComplexF64[1, 0, 0, 0, 0, 0]
        x = assemble(Tin, b) * ψ
        inner = block_lanczos(H6, reshape(x, :, 1); krylovdim=3, retain_basis=true)
        @test inner.n_iter == 3 && length(inner.V_basis) == 4
        V = hcat(inner.V_basis[1:3]...)
        z = 1.0 + 0.25im
        Yref = V * ((z*I - V'*H6*V) \ (V'*x))
        Y = vec(_resolvent_from_lanczos(inner, z))
        @test Y ≈ Yref
        # The decay intensity uses the same retained intermediate action.
        decay = assemble(Tout', b)
        @test norm(decay * Y)^2 ≈ abs2(Yref[2])
    end

    @test_throws ArgumentError block_lanczos(H, X; reorth=:bogus)
    @test_throws ArgumentError block_lanczos(H, X; krylovdim=0)
    @test_throws ArgumentError block_lanczos(H, X; max_iter=0)
    @test_throws DimensionMismatch block_lanczos(H, X[1:end-1, :])
    @test_throws ArgumentError block_lanczos(H, zero(X))
    @test_throws ArgumentError block_lanczos(H, zeros(N, 1))
end

@testset "Lanczos exhaustion and scaling" begin
    z = 0.5 + 0.25im
    scales = ((1., 1., 0.), (1e13, 1., 0.), (1., 1e-13, 0.), (1., 1., 1e13))
    @test all(Iterators.product((1, 2), scales)) do (channels, (amplitude, energy, shift))
        unit = Matrix{Float64}(I, channels, channels)
        Z = zero(unit)
        H = sparse([Z unit; unit Z])
        L = block_lanczos(energy * H + shift*I, amplitude * [unit; Z];
                          krylovdim=4, reorth=:full, threaded=false)
        response = L.R' * cf_block(L.α, L.β, energy*z + shift) * L.R
        L.n_iter == 2 && isapprox(energy * response / amplitude^2,
                                  (z / (z^2 - 1)) * unit; rtol=1e-13)
    end
    @test all(Iterators.product((1, 2), (0., 1.))) do (channels, energy)
        unit = Matrix{Float64}(I, channels, channels)
        L = block_lanczos(Diagonal(fill(energy, 2channels)), [unit; zero(unit)]; krylovdim=4)
        L.converged && L.n_iter == 1 && isempty(L.β) &&
            L.R' * cf_block(L.α, L.β, z) * L.R ≈ unit / (z - energy)
    end
    h = spdiagm(0 => collect(range(-1.0, 1.0; length=1024)))
    @test block_lanczos(h, ones(1024, 1); krylovdim=510).n_iter == 510
    @test block_lanczos(h, ones(1024, 1); krylovdim=510, max_iter=17).n_iter == 17
end
