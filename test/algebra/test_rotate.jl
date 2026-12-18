using LinearAlgebra: I, qr, det, ishermitian
using Random: MersenneTwister, randn
using SparseArrays: sparse, spdiagm

@testset "Fermionic basis rotations" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    op = cdag(s, 1) * c(s, 2)
    @test rotate(op, h, Matrix{Float64}(I, 2, 2)) == op

    U = [1.0 1.0; -1.0 1.0] / sqrt(2)
    number = rotate(n(s, 1), h, U)
    @test eltype(number) === Float64
    @test number' == number
    @test rotate(rotate(op, h, U), h, U') ≈ op atol=1e-12
    op32 = onebody(Float32[0 1; 0 0], h)
    rotated32 = rotate(op32, h, Float32.(U))
    @test eltype(rotated32) === Float32 && isapprox(rotated32, rotate(op, h, U); atol=1e-7)
    @test rotate(op, h, sparse(U)) ≈ rotate(op, h, U)
    @test_throws ArgumentError rotate(op, h, [1.0 0.5; 0.0 1.0])

    # Sakurai substitution conjugates U on creation and leaves annihilation unchanged.
    phase = cis(π / 3)
    @test rotate(op, h, [1 0; 0 phase]) ≈ phase * op atol=1e-12
end

@testset "Complex two-particle projection" begin
    s, t = FermionSite{4}(:s), FermionSite{3}(:t)
    h, target = Hilbert(:s => s), Hilbert(:t => t)
    U = Matrix(qr(randn(MersenneTwister(512), ComplexF64, 4, 4)).Q)[:, 1:3]
    pair = (0.3 + 0.15im) * cdag(s, 1) * cdag(s, 2) * c(s, 4) * c(s, 3)
    projected = rotate(pair, h, U; h_out=target, project=true)
    sector = basis(target, n_fermion(target) == 2)
    # Each two-particle amplitude is a minor of the single-particle isometry.
    pairs = ([1, 2], [1, 3], [2, 3])
    expected = [(0.3 + 0.15im) * conj(det(U[1:2, a])) * det(U[3:4, b])
                for a in pairs, b in pairs]
    @test Matrix(matrixfree(projected, sector)) ≈ expected
    H = rotate(add_hc(pair) + n(s, 1)*n(s, 2), h, U; h_out=target, project=true)
    @test ishermitian(assemble(compile(H, sector), sector)) && ishermitian(matrixfree(H, sector))
end

@testset "Block rotations" begin
    p = FermionSite{6}(:Ni_2p)
    d = FermionSite{10}(:Ni_3d)
    h = Hilbert(:Ni_2p => p, :Ni_3d => d)
    rng = MersenneTwister(20260507)
    U = Matrix{Float64}(I, 16, 16)
    U[7:16, 7:16] = Matrix(qr(randn(rng, 10, 10)).Q)
    @test rotate(n(d), h, U) ≈ n(d) atol=1e-12
    @test rotate(n(p, 3), h, U) ≈ n(p, 3) atol=1e-12

    # Rotate a dense bath block while keeping the two-mode interaction local.
    site = FermionSite{120}(:star)
    star = Hilbert(:star => site)
    V = zeros(ComplexF64, 120, 120)
    V[1:2, 1:2] = [1 im; im 1] / sqrt(2)
    V[3:end, 3:end] = Matrix(qr(randn(rng, 118, 118)).Q)
    H = spdiagm(1 => ones(119), -1 => ones(119))
    interaction = 4 * n(site, 1) * n(site, 2)
    rotated = rotate(onebody(H, star) + interaction, star, V)
    @test rotated ≈ onebody(V' * H * V, star) + interaction atol=1e-12
end

@testset "Projection onto the first two modes" begin
    s, t = FermionSite{4}(:s), FermionSite{2}(:s)
    h, target = Hilbert(:s => s), Hilbert(:s => t)
    U = Matrix{Float64}(I, 4, 2)
    @test_throws ArgumentError rotate(n(s, 1), h, U)
    project_mode(i) = rotate(n(s, i), h, U; h_out=target, project=true)
    @test all(project_mode(i) == n(t, i) for i in 1:2)
    @test isempty(project_mode(3))
    U[1, 2] = 1
    @test_throws ArgumentError rotate(n(s, 1), h, U; h_out=target, project=true)
end
