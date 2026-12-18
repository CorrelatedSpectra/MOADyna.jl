@testset "Boson ladder and cutoff" begin
    using LinearAlgebra: Diagonal

    Nmax = 5
    site = BosonSite{Nmax}(:p)
    bb = basis(Hilbert(:p => site))
    B = Matrix(assemble(b(site), bb))
    Bd = Matrix(assemble(bdag(site), bb))
    Nb = Matrix(assemble(n_b(site), bb))
    @test Nb ≈ Diagonal(0:Nmax) atol=1e-12
    @test Bd ≈ B' atol=1e-12
    @test Bd * B ≈ Nb atol=1e-12
    @test B * Bd ≈ Diagonal([1:Nmax; 0]) atol=1e-12
    # At the cutoff b†|Nmax⟩ vanishes, giving the commutator eigenvalue −Nmax.
    @test B * Bd - Bd * B ≈ Diagonal([ones(Nmax); -Nmax]) atol=1e-12
end

@testset "Displaced oscillator" begin
    ω, λ = 1.0, 0.5
    site = BosonSite{30}(:p)
    H = ω * n_b(site) + λ * (bdag(site) + b(site))
    E = eigen(H, basis(Hilbert(:p => site)))
    @test only(E.values) ≈ -λ^2 / ω atol=1e-10
end
