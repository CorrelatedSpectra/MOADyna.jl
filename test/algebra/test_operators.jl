using LinearAlgebra: ⋅

@testset "Operator constructors" begin
    f, p = FermionSite{2}(:f), BosonSite{5}(:p)
    a, d = SpinSite{1//2}(:a), SpinSite{1//2}(:d)
    ops = (c(f, 1), cdag(f, 2), n(f, 1), b(p), bdag(p), n_b(p),
           Sx(a, 1//2), Sy(a, -1//2), Sz(a, 1//2), Splus(a, -1//2), Sminus(a, 1//2))
    @test all(op isa OperatorSum && length(op) == 1 for op in ops)
    @test n(f) == n(f, 1) + n(f, 2)
    @test c(f, 1) == c(f, (1,))
    @test S(a) isa NTuple{3,OperatorSum}

    # Spin-½ Heisenberg dimer, with a singlet and a triplet.
    sector = basis(Hilbert(:a => a, :d => d))
    @test eigen(S(a) ⋅ S(d), sector; n=4).values ≈ [-0.75, 0.25, 0.25, 0.25]
end
