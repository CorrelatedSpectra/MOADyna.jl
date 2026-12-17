using Test
using LinearAlgebra: norm
using Random
using MOADyna

@testset "Configuration weights" begin
    m = ShellModel(:Ni_3d, :L_3d)
    b = basis(m, n_fermion(m.hilbert) == 18)
    shells = (:Ni_3d, :L_3d)
    # Ten Ni electrons and eight ligand electrons occupy the lowest 18 modes.
    i = get_index(b, UInt64[(1 << 18) - 1])
    large = zeros(Float32, length(b))
    large[i] = 1f20
    w = configuration_weights(large, b, m; group_by=shells)
    @test only(w) == ((Ni_3d=10, L_3d=8) => Float64(large[i])^2)

    ψ = randn(MersenneTwister(0xCAFE), ComplexF64, length(b))
    ψ ./= norm(ψ)
    full = configuration_weights(ψ, b, m; group_by=shells)
    subset = configuration_weights(ψ, b, m; group_by=(:Ni_3d,))
    @test all(isapprox(sum(last, w), 1; atol=1e-12) for w in (full, subset))
    @test all(issorted(w; by=last, rev=true) for w in (full, subset))
    @test length(subset) <= min(length(full), length(range_of(m, :Ni_3d)) + 1)
    @test all(keys(occ) == shells for (occ, _) in full)
    @test all(keys(occ) == (:Ni_3d,) for (occ, _) in subset)

    @test_throws ArgumentError configuration_weights(ψ, b, m; group_by=())
    @test_throws ArgumentError configuration_weights(ψ, b, m; group_by=(:Ni_3d, :Nope))
    @test_throws DimensionMismatch configuration_weights(ψ[2:end], b, m; group_by=shells)
end
