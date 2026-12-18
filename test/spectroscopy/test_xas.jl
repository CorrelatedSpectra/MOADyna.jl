@testset "XAS sources and polarisation axes" begin
    (; s, b, H, op, ψ, Eg, peak) = _two_level_spectrum()
    ω = 0.:0.05:10.
    Γ = 0.2
    args = (; ω_grid=ω, Γ, Eg)
    scalar = xas(H, b, op, ψ; args...)
    line = inv.(ω .- peak .+ im * Γ/2)
    @test scalar.tensor ≈ line atol=1e-10
    @test scalar.Eg == Eg && scalar.block_size == 1 && length(scalar.chunks) == 1
    md = scalar.metadata
    @test (md[:function], md[:Γ], md[:Eg], md[:n_T], md[:n_ψ]) == (:xas, Γ, Eg, 1, 1)
    @test md[:basis_id] == basis_id(b) && md[:converged] && md[:n_iter_per_ψ] == [1]

    E = eigen(Hermitian(Matrix(H)))
    @test xas(H, b, op, E; omega_grid=ω, Gamma=Γ).tensor ≈ line
    @test_throws ArgumentError xas(H, b, op, E; args...)
    @test_throws ArgumentError xas(H, b, op, ψ; ω_grid=ω)
    @test_throws ArgumentError xas(H, b, op, ψ; args..., Gamma=Γ)
    @test_throws ArgumentError xas(H, b, op, ψ; args..., omega_grid=ω)
    @test_throws ArgumentError xas(H, b, op, ψ; Eg, ω_grid=ω, Γ=-0.1)
    @test_throws ArgumentError xas(H, b, op, ψ; Eg, ω_grid=ω, Γ=Inf)

    source = assemble(op, b) * ψ
    @test xas(H, b, source; args...).tensor ≈ line atol=1e-13
    @test_throws ArgumentError xas(H, b, source; ω_grid=ω)
    @test_throws DimensionMismatch xas(H, b, source[1:2]; args...)
    @test_throws ArgumentError xas(H, b, op', ψ; args...)
    @test_throws ArgumentError xas(H, b, op, ψ; args..., restrictions=n_fermion([s]) == 0)

    tensor = xas(H, b, [op, 0.5op], ψ; args...)
    @test tensor.tensor ≈ [1. 0.5; 0.5 0.25] .* reshape(line, 1, 1, :)
    states = [ψ, sqrt(2) * ψ, source]
    list = xas(H, b, op, states; args...)
    @test list.tensor ≈ [1., 2., 0.] * transpose(line)
    @test length(list.chunks) == 3 && isempty(poles(list; ψ_index=3))
    both = xas(H, b, [op, 0.5op], states; args...)
    @test both.tensor ≈ reshape(tensor.tensor, 2, 2, 1, :) .* reshape([1., 2., 0.], 1, 1, 3)
    @test iszero(xas(H, b, op, [source]; args...).tensor)
    @test_throws ArgumentError xas(H, b, op, [source]; Eg)
    auto = xas(H, b, op, [source, ψ]; Eg, Γ)
    @test auto.metadata[:auto_range] && first(auto.ω_grid) < peak < last(auto.ω_grid)
    @test step(auto.ω_grid) <= Γ / DEFAULTS.auto_range_density
end
