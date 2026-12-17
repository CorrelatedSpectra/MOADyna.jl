@testset "Hubbard-Holstein" begin
    @testset "Hubbard dimer with decoupled phonons" begin
        L = 2
        Nmax_ph = 3
        t_hop, U, ω = 1.0, 4.0, 1.0

        electrons = [FermionSite{2}(Symbol("e$i")) for i in 1:L]
        phonons   = [BosonSite{Nmax_ph}(Symbol("p$i")) for i in 1:L]
        h = Hilbert(s.name => s for s in vcat(electrons, phonons))

        H_hop = -t_hop * sum(cdag(electrons[1], σ) * c(electrons[2], σ) +
                             cdag(electrons[2], σ) * c(electrons[1], σ)
                             for σ in 1:2)
        H_U   = U * sum(n(electrons[i], 1) * n(electrons[i], 2) for i in 1:L)
        H_ph  = ω * sum(n_b(p) for p in phonons)
        H     = H_hop + H_U + H_ph

        bb = EagerBasis(h, n_fermion(h) == 2)
        E = eigen(H, bb; n = 1)
        E_exact = U / 2 - sqrt((U / 2)^2 + 4 * t_hop^2)
        @test E.values[1] ≈ E_exact atol = 1e-10
    end

    @testset "Local polaron and vacuum" begin
        ω, g = 1.0, 0.5
        electron, phonon = FermionSite{2}(:e), BosonSite{20}(:p)
        h = Hilbert(:e => electron, :p => phonon)
        H = ω * n_b(phonon) + g * (bdag(phonon) + b(phonon)) * n(electron)
        ground(k) = only(eigen(H, basis(h, n_fermion(h) == k)).values)
        @test ground(1) ≈ -g^2 / ω atol=1e-10
        @test ground(0) ≈ 0.0 atol=1e-12
    end
end
