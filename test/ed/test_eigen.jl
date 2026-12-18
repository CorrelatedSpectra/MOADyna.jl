using LinearAlgebra, SparseArrays, Random

@testset "Hermitian eigenproblems" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    full = basis(h)
    sector = basis(h, n_fermion(h) == 1)
    U = 4n(s, 1) * n(s, 2)

    @testset "Energy ordering" begin
        @test eigen(n(s, 1), full; n=4).values ≈ [0, 0, 1, 1]
        @test eigen(U, full; n=4).values ≈ [0, 0, 0, 4]
        @test all(only(eigen(U, full; which).values) == 4 for which in (:LR, :LM))

        # Two spin channels with particle-hole partners interleaved by magnitude.
        site = FermionSite{4}(:f)
        hf = Hilbert(:f => site)
        bb = basis(hf, n_fermion(hf) == 1)
        δ = 1e-10
        energies = [-1-3δ, 1+2δ, -1-δ, 1.0]
        H = onebody(Diagonal(energies), hf)
        E = eigen(H, bb; n=4, which=:LM, dense_below=0)
        @test E.values ≈ energies atol=1e-13
        @test E.vectors' * E.vectors ≈ I atol=1e-12
        @test norm(Diagonal(energies) * E.vectors - E.vectors * Diagonal(E.values)) < 1e-12
    end

    @testset "Working precision" begin
        @test all((Int, Float32, ComplexF32)) do T
            t = T <: Real ? one(T) : T(im)
            M = T[0 t; conj(t) 0]
            H = onebody(M, h)
            all((eigen(H, sector), eigen(H, sector; dense_below=0),
                 eigen(H, sector; backend=:matrixfree, n=2))) do E
                eltype(E.values) === real(float(T)) && eltype(E.vectors) === float(T) &&
                    first(E.values) ≈ -1 && norm(M * E.vectors - E.vectors * Diagonal(E.values)) < 1e-5
            end
        end
    end

    @testset "Adaptive single-precision block" begin
        hf = Hilbert(:f => FermionSite{6}(:f))
        allowed = n_fermion(hf) == 1
        M = SymTridiagonal(Float32[3, 4, 2, 3, 4, 5], ones(Float32, 5))
        E = eigen(onebody(M, hf), hf; restrictions=allowed, adaptive=true,
                  backend=:matrixfree, seed=basis(hf, allowed), n=2)
        @test E.values ≈ eigvals(M)[1:2] && E.selection.residual_norm <= 100eps(Float32)
    end

    @testset "Heisenberg chain" begin
        sites = [SpinSite{1//2}(Symbol("s$i")) for i in 1:6]
        bb = basis(Hilbert(s.name => s for s in sites))
        H = sum(S(sites[i]) ⋅ S(sites[i+1]) for i in 1:5)
        dense = eigen(H, bb)
        iterative = eigen(H, bb; dense_below=0, krylovdim=32, tol=1e-12)
        @test dense.values ≈ iterative.values atol=1e-10
        @test abs(dot(dense.vectors, iterative.vectors)) ≈ 1 atol=1e-10

        failure = try
            eigen(H, bb; n=3, dense_below=0, maxiter=1, krylovdim=6, tol=1e-14)
        catch e
            e
        end
        @test failure isa ConvergenceError && failure.converged < 3 && max_normres(failure) > 0

        e1 = eigen(H, bb; n=3, dense_below=0)
        e2 = eigen(H, bb; n=3, dense_below=0)
        @test e1.values == e2.values
        @test all(abs(dot(x, y)) ≈ 1 for (x, y) in zip(eachcol(e1.vectors), eachcol(e2.vectors)))

        seed = randn(MersenneTwister(41), length(bb))
        @test all((Float32, BigFloat)) do T
            x0 = T.(seed)
            E = eigen(H, bb; x0, dense_below=0)
            eltype(E.values) === Float64 && E.values ≈ dense.values
        end
    end

    @testset "Input validation" begin
        @test_throws DimensionMismatch eigen(assemble(U, sector), full)
        @test_throws ArgumentError eigen(U, full; n=0)
        @test_throws ArgumentError eigen(U, full; n=length(full) + 1)
        @test_throws ArgumentError eigen(U, full; which=:SM)
        @test_throws ArgumentError eigen(U, full; n=3, krylovdim=2)
        @test_throws ArgumentError eigen(U, full; degen_tol=-1)
        @test_throws ArgumentError eigen(U, h; restrictions=nothing, degen_tol=NaN)
        @test_throws DimensionMismatch eigen(U, full; x0=ones(5))
        @test_throws ArgumentError eigen(U, full; x0=ones(ComplexF64, 4))
        @test_throws ArgumentError eigen(U, full; x0=fill("x", 4))
        @test_throws ArgumentError eigen(sparse([0.0 1; 0 0]), sector)
        spin = SpinSite{1//2}(:a)
        E = eigen(S(spin)[2], basis(Hilbert(:a => spin)); x0=[1, 0], dense_below=0)
        @test eltype(E.vectors) === ComplexF64 && only(E.values) ≈ -0.5
    end
end
