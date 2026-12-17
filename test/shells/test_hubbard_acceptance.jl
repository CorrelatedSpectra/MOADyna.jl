using Test
using MOADyna

@testset "Half-filled d shell with Kanamori and density-density interactions" begin
    # The fully polarized determinant remains a variational state after
    # including spin flips and pair hopping.
    m = ShellModel([:test_3d])

    U, J = 5.0, 0.5

    H_dd = density_density(m, :test_3d; U = U, J = J)
    H_K  = kanamori(m, :test_3d; U = U, J = J)

    @test H_dd' == H_dd
    @test H_K'  == H_K

    # Half-filled (5 electrons) sector: C(10,5) = 252 states
    basis = EagerBasis(m, total(m) == 5)

    gs_dd = eigen(H_dd, basis; n = 1)
    gs_K  = eigen(H_K,  basis; n = 1)

    @test isreal(gs_dd.values[1])
    @test isreal(gs_K.values[1])
    # Kanamori GS energy is <= density-density GS energy
    @test gs_K.values[1] <= gs_dd.values[1] + 1e-10
end

@testset "Hubbard dimer without hopping" begin
    m = ShellModel(:A_1s, :B_1s)
    U = 4.0
    H = density_density(m, :A_1s; U) + density_density(m, :B_1s; U)
    b = basis(m, total(m) == 2)
    # Four singly occupied states and two configurations with a doublon.
    @test eigen(H, b; n=length(b)).values ≈ [0, 0, 0, 0, U, U] atol=1e-10
end

@testset "shell-keyed onsite + Hubbard composition end-to-end" begin
    m = ShellModel(:Ni_3d, :L_3d)
    Udd, Delta = 7.3, 4.7
    ε = onsite_energies(m; U=(Ni_3d=Udd,),
                         anchors=[(Ni_3d=8, L_3d=10) => 0.0, (Ni_3d=9, L_3d=9) => Delta])
    H = density_density(m, :Ni_3d; U=Udd) +
        ε.Ni_3d * n(m, :Ni_3d) + ε.L_3d * n(m, :L_3d)
    @test H' == H

    # d⁸L¹⁰ sector: C(10,8)·C(10,10) = 45 states. By the ZSA construction
    # this baseline has GS energy ≈ 0.
    basis_d8 = EagerBasis(m, nshells(m, :Ni_3d) == 8, nshells(m, :L_3d) == 10)
    gs_d8 = eigen(H, basis_d8; n = 1)
    @test gs_d8.values[1] ≈ 0.0 atol=1e-8

    # d⁹L⁹ sector: GS energy ≈ Δ (charge-transfer anchor).
    basis_d9 = EagerBasis(m, nshells(m, :Ni_3d) == 9, nshells(m, :L_3d) == 9)
    gs_d9 = eigen(H, basis_d9; n = 1)
    @test gs_d9.values[1] ≈ Delta atol=1e-8
end

@testset "shell-keyed Sz expectation on a fully-polarised state" begin
    m = ShellModel(:Ni_3d)
    site = site_of(m, :Ni_3d)
    w_up = repeat([0, 1], 5)
    basis_5up = EagerBasis(m,
        nshells(m, :Ni_3d) == 5,
        WeightedParticleCount([site], w_up) == 5)

    @test length(basis_5up) == 1   # the unique fully-up d5 state

    @test only(assemble(Sz(m, :Ni_3d), basis_5up)) ≈ 5/2
end
