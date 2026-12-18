using Test, MOADyna

@testset "Embedding vectors and blocks" begin
    m = ShellModel([:Ni_3d, :L_3d])
    d, ligand = nshells(m, :Ni_3d), nshells(m, :L_3d)
    from = basis(m, d == 8, ligand == 10)
    to = basis(m, d + ligand == 18)
    X = randn(ComplexF64, length(from), 3)
    Y = embed(X, from => to)
    @test all(Y[:, j] == embed(X[:, j], from => to) for j in axes(X, 2))
    rows = [get_index(to, get_state(from, i)) for i in 1:length(from)]
    @test Y[rows, :] == X
    @test all(iszero, Y[setdiff(1:length(to), rows), :])
    @test eltype(embed(real(X), from => to)) === Float64
    @test_throws ArgumentError embed(Y, to => from)
    @test_throws DimensionMismatch embed(zeros(2), from => to)

    a, b = FermionSite{1}(:a), FermionSite{1}(:b)
    ab = basis(Hilbert(:a => a, :b => b))
    ba = basis(Hilbert(:b => b, :a => a))
    @test_throws ArgumentError embed(ones(4), ab => ba)
end
