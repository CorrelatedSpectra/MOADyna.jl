@testset "algebraic properties" begin
    # Property-based sanity checks. These exercise algebraic invariants the
    # canonicalization and arithmetic should preserve.

    s = FermionSite{2}(:s)
    t = FermionSite{2}(:t)

    # Build a few small operators to combine
    A = c(s, 1) * cdag(t, 1) - 0.5 * n(s, 2)
    B = cdag(s, 1) * c(t, 1) + 0.3 * n(s, 1)
    C = 0.7 * cdag(s, 2) * c(s, 1)

    @testset "addition is commutative" begin
        @test A + B == B + A
        @test (A + B) + C == A + (B + C)
    end

    @testset "scalar associates" begin
        @test 2.0 * (3.0 * A) == 6.0 * A
        @test (2.0 + 3.0) * A == 2.0 * A + 3.0 * A
    end

    @testset "distributivity" begin
        @test A * (B + C) == A * B + A * C
        @test (A + B) * C == A * C + B * C
    end

    @testset "adjoint properties" begin
        @test (A')' == A
        @test (A + B)' == A' + B'
        @test (A * B)' == B' * A'
        @test (2.0 * A)' == 2.0 * A'                # real scalar — conj is identity
        @test (1.0im * A)' == -1.0im * A'           # imaginary scalar conjugates
    end

    @testset "zero is the additive identity" begin
        z = zero(A)
        @test A + z == A
        @test z + A == A
    end

    @testset "one is the multiplicative identity" begin
        i = one(OperatorSum{Float64})
        @test A * i == A
        @test i * A == A
    end

    @test isempty(c(s, 1) * cdag(t, 1) + cdag(t, 1) * c(s, 1))
    @test n(s, 1) * n(s, 1) == n(s, 1)
end
