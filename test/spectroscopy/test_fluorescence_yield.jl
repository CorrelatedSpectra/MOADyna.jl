@testset "Fluorescence yield and integrated RIXS" begin
    (; b, H, incoming, outgoing, ψ, Eg, εi) = _three_level_spectrum()
    ωi, ωf = 3.5:0.25:6.5, -10.:0.02:14.
    params = (; ω_in_grid=ωi, Γ_intermediate=0.8)
    fy = fluorescence_yield(H, b, incoming, outgoing, ψ; Eg, params...)
    line = π ./ ((ωi .- εi).^2 .+ 0.4^2)
    @test fy.tensor isa Vector{Float64} && fy.tensor ≈ line
    @test polarise(fy) == fy.tensor
    @test_throws ArgumentError re_broaden(fy)
    @test_throws ArgumentError fluorescence_yield(H, b, incoming, outgoing, ψ;
                                                   Eg, Γ_intermediate=-1., ω_in_grid=ωi)
    E = eigen(Hermitian(Matrix(H)))
    auto = fluorescence_yield(H, b, incoming, outgoing, E; Gamma_intermediate=0.8)
    @test abs(auto.ω_grid[argmax(auto.tensor)] - εi) <= step(auto.ω_grid)
    summed = fluorescence_yield(H, b, [incoming, 2incoming], [outgoing, im*outgoing],
                                ψ; Eg, params...)
    @test summed.tensor ≈ 10line
    states = [ψ, sqrt(2) * ψ, [0., 1., 0.]]
    multi = fluorescence_yield(H, b, incoming, outgoing, states; Eg, params...)
    @test multi.tensor ≈ [1., 2., 0.] * transpose(line)
    @test_throws ArgumentError fluorescence_yield(H, b, incoming, outgoing, [last(states)]; Eg)

    scattering = rixs(H, H, b, incoming, outgoing, ψ; Eg, params..., ω_out_grid=ωf, Γ_final=0.05)
    integrated = vec(sum(polarise(scattering); dims=2)) .* step(ωf)
    @test maximum(abs.(integrated ./ fy.tensor .- 1)) < 1e-2
end

@testset "Fluorescence at a regular real frequency" begin
    s = FermionSite{2}(:s)
    b = basis(Hilbert(:s => s), n_fermion([s]) == 1)
    H = sparse([0. 1.; 1. 0.])
    op = Diagonal(ones(2))
    fy(Γ, ω) = fluorescence_yield(H, b, op, op, [1., 0.];
                                 Eg=0., Γ_intermediate=Γ, ω_in_grid=[ω], reorth=:full)
    @test all(Γ -> isapprox(only(fy(Γ, 0.).tensor), π / (1 + (Γ/2)^2); rtol=1e-12),
              (0., 2e-310, 0.5))
    @test_throws SingularException fy(0., 1.)
end
