using Test
using MOADyna
using MOADyna.Algebra: OperatorSum

@testset "Two electrons in a d shell" begin
    m = ShellModel(:Ni_3d)
    U, J = 5.0, 0.5
    dd = density_density(m, :Ni_3d; U, J)
    full = kanamori(m, :Ni_3d; U, J)
    no_exchange = density_density(m, :Ni_3d; U, J=0)
    @test all(H isa OperatorSum && !isempty(H) && H == H' for H in (dd, full, no_exchange))
    @test kanamori(m, :Ni_3d; U, J=0) == no_exchange
    @test dd != density_density(m, :Ni_3d; U, J, Up=3.0)
    @test full != kanamori(m, :Ni_3d; U, J, Up=3.0)
    @test_throws KeyError density_density(m, :Cu_3d; U, J)
    @test_throws KeyError kanamori(m, :Cu_3d; U, J)

    b = basis(m, total(m) == 2)
    Edd = eigen(dd, b; n=length(b)).values
    # Twenty parallel pairs, twenty antiparallel pairs and five double occupations.
    @test all(isreal, Edd)
    @test Edd ≈ vcat(fill(U-3J, 20), fill(U-2J, 20), fill(U, 5)) atol=1e-10
    # Pair hopping splits the doubly occupied configurations into a singlet
    # at U+4J and four states degenerate with the interorbital singlets.
    E = eigen(full, b; n=length(b)).values
    @test E ≈ vcat(fill(U-3J, 30), fill(U-J, 14), U+4J) atol=1e-10
end

@testset "Kanamori couplings in spin-fast order" begin
    # Kanamori, Prog. Theor. Phys. 30, 275 (1963). In each pair the
    # down-spin mode comes first. Sum each parallel-spin pair once.
    m = ShellModel(:Ni_3d)
    site = site_of(m, :Ni_3d)
    U, J = 5.0, 0.5
    pairs = [(2i-1, 2i) for i in 1:5]
    H = sum(U * n(site, d) * n(site, u) for (d, u) in pairs)
    for (di, ui) in pairs, (dj, uj) in pairs
        di == dj && continue
        H += (U-2J) * n(site, ui) * n(site, dj)
        if di < dj
            H += (U-3J) * (n(site, di) * n(site, dj) + n(site, ui) * n(site, uj))
        end
        H += J * cdag(site, ui) * cdag(site, di) * c(site, dj) * c(site, uj)
        H -= J * cdag(site, ui) * c(site, di) * cdag(site, dj) * c(site, uj)
    end
    @test kanamori(m, :Ni_3d; U, J) == H
end
