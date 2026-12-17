@testset "observables" begin

    s1 = FermionSite{2}(:s1)
    s2 = FermionSite{2}(:s2)
    bs = BosonSite{5}(:b1)
    sp = SpinSite{1//2}(:sp1)

    h = Hilbert(:s1 => s1, :s2 => s2, :b1 => bs, :sp1 => sp)

    @testset "Site selection and composition" begin
        nf, nb, sz = n_fermion(h), n_boson(h), Sz_total(h)
        @test nf isa ParticleCount{Fermionic} && nf.sites == [s1, s2]
        @test nb isa ParticleCount{Bosonic} && nb.sites == [bs]
        @test sz isa TotalSz && sz.sites == [sp]
        @test (n_fermion([s1]) + n_fermion([s2])).sites == nf.sites
        @test_throws ArgumentError Sz_total(s1)
        @test_throws ArgumentError Sz_total(AbstractSite[s1, s2])
        h_spin = Hilbert(:sp1 => sp, :sp2 => SpinSite{1}(:sp2))
        @test length(basis(h_spin, Sz_total(h_spin) == -1//2)) == 2
    end

    @testset "WeightedParticleCount" begin
        wpc = WeightedParticleCount([s1, s2], [-1//2, 1//2, -1//2, 1//2])
        @test (wpc == 0).bounds == 0:0
        @test (wpc == 1//2).bounds == (1//2):(1//2)
        @test_throws ArgumentError wpc == 0.5
        @test_throws ArgumentError WeightedParticleCount([s1, s2], [1, -1])
        @test_throws ArgumentError WeightedParticleCount([s1], [0.5, -0.5])
        @test_throws ArgumentError WeightedParticleCount([bs], [1])
        @test_throws ArgumentError WeightedParticleCount([sp], [1])
        @test_throws ArgumentError WeightedParticleCount([s1, s1], [1, 0, -1, 0])
        @test_throws OverflowError WeightedParticleCount([s1], [2^62//1, 1//4])

        s3 = FermionSite{1}(:s3)
        wpc_a = WeightedParticleCount([s1], [1, -1])
        wpc_b = WeightedParticleCount([s3], [1])
        merged = wpc_a + wpc_b
        @test merged.sites == [s1, s3] && merged.weights == [1, -1, 1]
        @test_throws ArgumentError wpc_a + wpc_a
        mixed = wpc_a + WeightedParticleCount([s3], [1//2])
        @test mixed isa WeightedParticleCount{Rational{Int}} && mixed.weights == [1, -1, 1//2]
    end

    @testset "Restriction construction" begin
        nf = n_fermion(h)
        @test (nf == 8).bounds == (8 == nf).bounds == 8:8
        @test (nf ∈ 6:8).bounds == 6:8
        @test isempty((nf >= 5).bounds)
        @test (nf <= 10).bounds == 0:4
        @test_throws ArgumentError nf in 0:2:2
        @test_throws ArgumentError Restriction(nf, 0:2:2)
        @test_throws ArgumentError n_boson(h) in 0.0:1.0
    end

    @testset "Signed restrictions" begin
        hs = Hilbert(:sp1 => sp)
        hf = Hilbert(:s1 => s1)
        sz = Sz_total(hs)
        w = WeightedParticleCount([s1], [-1//2, 1//2])
        @test (sz <= 0).bounds == (-1//2):(1//2):0
        @test (0 <= sz).bounds == 0:(1//2):(1//2)
        @test all(basis(hs, sz <= n).states == UInt64[0] for n in (0, 1//3))
        @test all(basis(hs, sz >= n).states == UInt64[1] for n in (0, -1//3))
        @test all(basis(hf, n >= w).states == UInt64[0, 1, 3] for n in (0, 1//3))
        @test all(basis(hf, w >= n).states == UInt64[0, 2, 3] for n in (0, -1//3))
        @test length(basis(hf, w == 1//3)) == 0
        @test length(basis(hs, sz in 0:1)) == 0
        @test length(basis(hs, sz in (-1//2):1:(1//2))) == 2
        @test length(basis(hs, sz in 0:1//2:(typemax(Int)//2))) == 1
        @test length(basis(hf, n_fermion(hf) <= 3//2)) == 3
        @test length(basis(hf, w <= -1//2)) == 1
        @test_throws ArgumentError sz == 0.5
        @test_throws ArgumentError 0.0 <= w
        @test_throws ArgumentError w in (-1//2):1:(1//2)
    end

end
