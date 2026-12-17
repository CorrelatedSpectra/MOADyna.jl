using Test
using MOADyna
using LinearAlgebra: dot

@testset "Expectation values and table layout" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    n1, n2 = n(s, 1), n(s, 2)
    ops = ["n_1" => n1, "n_2" => n2, "n_tot" => n1 + n2]
    H = 0.7n1 + 1.3n2 + 0.4add_hc(cdag(s, 1) * c(s, 2))
    states = eigen(H, h; restrictions=nothing, n=4)
    E, b = states.eigen, states.basis
    table = expectation_table(states, ops; digits=6)
    lines = split(chomp(table), '\n')
    @test split(lines[1]) == ["i", "E", "n_1", "n_2", "n_tot"]
    @test lines[2:end] == split(chomp(expectation_table(E, b, ops; digits=6, header=false)), '\n')

    values = [parse.(Float64, split(line)) for line in lines[2:end]]
    M = [assemble(op, b) for (_, op) in ops]
    @test all(eachindex(E.values)) do i
        ψ = E.vectors[:, i]
        ref = [i, E.values[i], (real(dot(ψ, A * ψ)) for A in M)...]
        maximum(abs, values[i] - ref) <= 5e-7
    end
    @test all(isapprox(row[3] + row[4], row[5]; atol=1e-6) for row in values)
    @test_throws DimensionMismatch expectation_table(E, basis(h, n_fermion(h) == 1), ops)
    @test_throws ArgumentError expectation_table(states, basis(h), ops)
end
