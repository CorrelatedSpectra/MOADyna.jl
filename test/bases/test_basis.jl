@testset "EagerBasis" begin

    @testset "fermion full Fock" begin
        s = FermionSite{3}(:s)
        h = Hilbert(:s => s)
        b = EagerBasis(h)
        @test length(b) == 8
        # All states must be distinct.
        states = Set([Tuple(get_state(b, i)) for i in 1:length(b)])
        @test length(states) == 8
        # And sorted lexicographically.
        @test issorted(get_state(b, i)[1] for i in 1:length(b))
    end

    @testset "fermion with particle-count restriction" begin
        s = FermionSite{4}(:s)
        h = Hilbert(:s => s)
        @test all(length(EagerBasis(h, n_fermion(h) == k)) == binomial(4, k)
                  for k in 0:4)
    end

    @testset "fermion with range restriction" begin
        s = FermionSite{4}(:s)
        h = Hilbert(:s => s)
        b = EagerBasis(h, n_fermion(h) ∈ 1:3)
        @test length(b) == binomial(4,1) + binomial(4,2) + binomial(4,3)
    end

    @testset "two fermion sites with disjoint particle restrictions" begin
        s_up = FermionSite{4}(:up)
        s_dn = FermionSite{4}(:dn)
        h = Hilbert(:up => s_up, :dn => s_dn)
        b = EagerBasis(h, n_fermion([s_up]) == 2, n_fermion([s_dn]) == 1)
        @test length(b) == binomial(4,2) * binomial(4,1)
    end

    @testset "boson full" begin
        b_site = BosonSite{3}(:b)
        h = Hilbert(:b => b_site)
        bb = EagerBasis(h)
        @test length(bb) == 4
    end

    @testset "spin full" begin
        sp = SpinSite{1}(:sp)
        h = Hilbert(:sp => sp)
        b = EagerBasis(h)
        @test length(b) == 3
    end

    @testset "WeightedParticleCount Sz=0" begin
        # 4-mode site with weights [1,-1,1,-1]: Σ wᵢnᵢ = 0 sector
        s = FermionSite{4}(:s)
        h = Hilbert(:s => s)
        wpc = WeightedParticleCount([s], [1, -1, 1, -1])
        b = EagerBasis(h, wpc == 0)
        # Hand-computed: 6 states (00,11,0011,1001,0110,1111 in mode order)
        @test length(b) == 6
    end

    @testset "WeightedParticleCount Sz=1//2 (rational target)" begin
        # 2-mode site, weights [+1//2, -1//2]: target Sz=+1//2 means up-down=1, so
        # bit pattern (1, 0) only.
        s = FermionSite{2}(:s)
        h = Hilbert(:s => s)
        wpc = WeightedParticleCount([s], [1//2, -1//2])
        b = EagerBasis(h, wpc == 1//2)
        @test length(b) == 1
        @test get_state(b, 1)[1] == 0x01
    end

    @testset "get_index roundtrip" begin
        s = FermionSite{4}(:s)
        h = Hilbert(:s => s)
        b = EagerBasis(h)
        @test all(get_index(b, collect(get_state(b, i))) == i for i in 1:length(b))
        # Absent state.
        @test get_index(b, [UInt64(0)]) == 1   # 0 occupation present
        # Construct an absent query via wrong-length state — DimensionMismatch.
        @test_throws DimensionMismatch get_index(b, [UInt64(0), UInt64(0)])
    end

    @testset "basis_id is unique" begin
        s = FermionSite{2}(:s)
        h = Hilbert(:s => s)
        b1 = EagerBasis(h)
        b2 = EagerBasis(h)
        @test basis_id(b1) != basis_id(b2)
    end

    @testset "Grouped shell counts with a spin filter" begin
        a, b = FermionSite{4}(:a), FermionSite{4}(:b)
        h = Hilbert(:a => a, :b => b)
        total = n_fermion(h) == 4
        shell = n_fermion([a]) in 1:2
        spin = WeightedParticleCount([a, b], repeat([-1, 1], 4)) == 0
        expected = UInt64[x for x in 0:255 if count_ones(x) == 4 &&
                          count_ones(x & 0x0f) in 1:2 && count_ones(x & 0x55) == 2]
        @test all(basis(h, rs...).states == expected
                  for rs in ((total, shell, spin), (spin, shell, total)))
        @test basis(h, shell, total).states == basis(h, total, shell).states
    end

    @testset "Fixed particle and spin sectors" begin
        s = FermionSite{8}(:s)
        h = Hilbert(:s => s)
        w = WeightedParticleCount([s], repeat([1, -1], 4))
        @test all(length(basis(h, n_fermion(h) == k, w == 0)) == binomial(4, k÷2)^2
                  for k in (2, 4, 6))
        @test length(basis(h, n_fermion(h) in 2:6, w == 0)) == sum(binomial(4, k)^2 for k in 1:3)
        s12 = FermionSite{12}(:s)
        h12 = Hilbert(:s => s12)
        w12 = WeightedParticleCount([s12], repeat([1, -1], 6))
        @test length(basis(h12, n_fermion(h12) == 6, w12 == 0)) == binomial(6, 3)^2
    end

    @testset "suffix-pruned weighted-sum walk" begin
        # Pure-weighted partition: dispatcher routes to _walk_weighted_pruned!.
        # 8-mode FermionSite, weights [+1,-1,+1,-1,+1,-1,+1,-1], target 0
        # — Sz=0 over all n_fermion. Σ_{k=0..4} C(4,k)^2 = 70.
        s = FermionSite{8}(:s)
        h = Hilbert(:s => s)
        w = WeightedParticleCount([s], [1, -1, 1, -1, 1, -1, 1, -1])
        b = EagerBasis(h, w == 0)
        @test length(b) == sum(binomial(4, k)^2 for k in 0:4)

        # TotalSz on multiple SpinSite{1//2}: also routes to weighted-pruned
        # (BYTESUM kernel, no POPCOUNT). 6 spins, Sz=0 → C(6, 3) = 20.
        sites = [SpinSite{1//2}(Symbol("s$i")) for i in 1:6]
        hsp = Hilbert(s.name => s for s in sites)
        b_sp = EagerBasis(hsp, Sz_total(hsp) == 0)
        @test length(b_sp) == binomial(6, 3)

        # SpinSite{1} chain Sz=2: encoded values 0/1/2; sum-check correctness.
        sp1_sites = [SpinSite{1}(Symbol("p$i")) for i in 1:3]
        hsp1 = Hilbert(s.name => s for s in sp1_sites)
        b_sp1 = EagerBasis(hsp1, Sz_total(hsp1) == 2)
        # mz_total = 2 across 3 sites with mz_i ∈ {-1,0,1}: count compositions.
        ok = 0
        for a in -1:1, b in -1:1, c in -1:1
            (a + b + c == 2) && (ok += 1)
        end
        @test length(b_sp1) == ok
    end

    @testset "popcount enumerator handles 64-mode boundary" begin
        h = Hilbert(:s => FermionSite{64}(:s))
        @test all(length(basis(h, n_fermion(h) == k)) == binomial(64, k) for k in (0, 1, 2, 63, 64))
    end

    @testset "basis() factory function" begin
        s = FermionSite{4}(:s)
        h = Hilbert(:s => s)

        # Default: eager
        b_default = basis(h, n_fermion(h) == 2)
        @test b_default isa EagerBasis
        @test length(b_default) == 6   # C(4,2)

        # Equivalence with direct EagerBasis
        b_explicit = EagerBasis(h, n_fermion(h) == 2)
        @test length(b_default) == length(b_explicit)
        @test get_state(b_default, 1) == get_state(b_explicit, 1)

        # ShellModel overload
        m = ShellModel([:Ni_3d])
        b_shell = basis(m, nshells(m, :Ni_3d) == 5)
        @test b_shell isa EagerBasis
        @test length(b_shell) == binomial(10, 5)

        # lazy=true currently rejects
        @test_throws ArgumentError basis(h, n_fermion(h) == 2; lazy = true)
    end
end
