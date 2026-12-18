# Reference matrices and spectra for small occupation and spin sectors.
using LinearAlgebra: eigvals, Diagonal, ⋅

@testset "one-mode number operator" begin
    s = FermionSite{1}(:s)
    h = Hilbert(:s => s)
    b = EagerBasis(h)
    H = n(s, 1)
    M = Matrix(assemble(H, b))
    @test M ≈ Diagonal([0.0, 1.0])
end

@testset "two-mode hopping" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    H = cdag(s, 1) * c(s, 2) + cdag(s, 2) * c(s, 1)
    b = EagerBasis(h, n_fermion(h) == 1)
    M = Matrix(assemble(H, b))
    @test size(M) == (2, 2)
    # Off-diagonal hopping entry: +1 (no Pauli sign for n=1 sector).
    @test M ≈ [0.0 1.0; 1.0 0.0]
end

@testset "Hubbard U n_↑ n_↓" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    U = 4.0
    H = U * n(s, 1) * n(s, 2)
    b = EagerBasis(h)
    M = Matrix(assemble(H, b))
    # Only |11⟩ has both modes occupied. State indices: 0,1,2,3.
    expected = zeros(4, 4)
    expected[4, 4] = U
    @test M ≈ expected
end

@testset "bosonic ladder" begin
    b_site = BosonSite{3}(:b)
    h = Hilbert(:b => b_site)
    H = n_b(b_site)
    b = EagerBasis(h)
    M = Matrix(assemble(H, b))
    @test M ≈ Diagonal([0.0, 1.0, 2.0, 3.0])
end

@testset "Heisenberg dimers" begin
    # For J = 1 the multiplets have energies S_tot(S_tot + 1)/2 - S(S + 1).
    for (spin, levels) in ((1//2, [-0.75, 0.25, 0.25, 0.25]),
                           (1, [-2.0, -1, -1, -1, 1, 1, 1, 1, 1]))
        a, b = SpinSite{spin}(:a), SpinSite{spin}(:b)
        M = Matrix(assemble(S(a) ⋅ S(b), basis(Hilbert(:a => a, :b => b))))
        @test M ≈ M'
        @test sort(real.(eigvals(M))) ≈ levels
    end
end

@testset "WeightedParticleCount Sz=0 sector" begin
    s = FermionSite{4}(:s)
    h = Hilbert(:s => s)
    wpc = WeightedParticleCount([s], [1, -1, 1, -1])
    b = EagerBasis(h, wpc == 0)
    @test b.states == UInt64[0, 3, 6, 9, 12, 15]

    H = cdag(s, 1) * c(s, 3) + cdag(s, 3) * c(s, 1)
    M = Matrix(assemble(H, b))
    @test size(M) == (6, 6)
    # Hermitian.
    @test M ≈ M'
end
