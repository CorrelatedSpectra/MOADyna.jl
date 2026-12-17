using LinearAlgebra

@testset "Two-orbital interactions and spin" begin
    site = FermionSite{4}(:d)
    h = Hilbert(:d => site)
    pairs = [(1, 2), (3, 4)]  # (down, up) per orbital
    U, J = 5.0, 0.5
    sector = basis(h, n_fermion(h) == 2)
    levels(op) = eigen(op, sector; n=length(sector)).values

    dd = density_density(site, pairs; U, J)
    kan = kanamori(site, pairs; U, J)
    @test dd' == dd && kan' == kan
    @test kanamori(site, pairs; U, J=0) == density_density(site, pairs; U)
    @test all(f(site, pairs; U, J, Up=3.0) != f(site, pairs; U, J)
              for f in (density_density, kanamori))

    # Spin flip restores the triplet, pair hopping splits the doubly occupied states.
    @test levels(dd) ≈ [U-3J, U-3J, U-2J, U-2J, U, U] atol=1e-10
    @test levels(kan) ≈ [U-3J, U-3J, U-3J, U-J, U-J, U+J] atol=1e-10

    sx, sy, sz = Sx(site, pairs), Sy(site, pairs), Sz(site, pairs)
    s2 = Ssqr(site, pairs)
    @test all(op' == op for op in (sx, sy, sz, s2))
    @test sx * sy - sy * sx == im * sz
    @test kan * Splus(site, pairs) == Splus(site, pairs) * kan
    polarized = basis(h, n_fermion(h) == 2, WeightedParticleCount([site], [-1, 1, -1, 1]) == 2)
    @test only(eigen(s2, polarized).values) ≈ 2.0  # S(S+1) for the triplet

    @test_throws ArgumentError density_density(site, []; U)
    @test_throws ArgumentError Sz(site, [])
    @test_throws ArgumentError Splus(site, [])
end
