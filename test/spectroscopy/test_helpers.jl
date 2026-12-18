@testset "XAS poles, polarisation and sample windows" begin
    (; b, H, op, ψ, Eg, peak) = _two_level_spectrum()
    grid = 0.:0.05:10.
    args = (; ω_grid=grid, Γ=0.2, Eg)
    a = xas(H, b, op, ψ; args...)
    p = only(poles(a))
    @test p.E ≈ peak + Eg
    @test only(p.weight) ./ (grid .+ Eg .+ 0.1im .- p.E) ≈ a.tensor atol=1e-10
    @test polarise(a) ≈ -imag.(a.tensor)
    @test grid[argmax(polarise(a))] == peak
    wider = re_broaden(a; Gamma=0.5)
    @test wider.tensor ≈ xas(H, b, op, ψ; args..., Γ=0.5).tensor atol=1e-12
    @test wider.metadata[:Γ] == 0.5 && wider.metadata[:rebroadened_from] == (Γ=0.2,)
    @test_throws ArgumentError re_broaden(a; Γ_intermediate=0.5)
    @test_throws ArgumentError re_broaden(a; Γ_final=0.5)
    @test_throws ArgumentError re_broaden(a; Γ=-0.5)
    @test_throws ArgumentError re_broaden(a; Γ=0.2, σ_gauss=0., sigma_gauss=0.)

    tensor = xas(H, b, [op, im*op/2], ψ; args...)
    ε = [1., im]
    @test polarise(tensor, ε) ≈ 0.25polarise(a)
    @test_throws ArgumentError polarise(tensor)
    @test_throws ArgumentError polarise(a, ε)
    @test_throws DimensionMismatch polarise(tensor, [1])
    for rule in (:peak, :integrated)
        lo, hi = plot_range(tensor; rule)
        @test first(grid) <= lo <= peak <= hi <= last(grid)
    end
    # A single boundary sample can contain both quantiles.
    for ω in ([peak, 6., 7.], [3., 4., peak])
        sharp = xas(H, b, op, ψ; Eg, ω_grid=ω, Γ=1e-4)
        @test plot_range(sharp; rule=:integrated) == (peak, peak)
    end
    crop = restrict_to_window(tensor, (4., 6.))
    @test crop.ω_grid == 4.:0.05:6. && crop.metadata[:restrict_window] == (4., 6.)
    @test crop.tensor == tensor.tensor[:,:,81:121]
    @test_throws ArgumentError restrict_to_window(a, (20., 30.))
end

@testset "Spectrum algebra" begin
    (; b, H, op, ψ, Eg) = _two_level_spectrum()
    args = (; ω_grid=0.:0.2:10., Eg)
    a = xas(H, b, op, ψ; args...)
    c = re_broaden(a; Γ=0.4)
    sum_ac = a + c
    @test sum_ac.tensor ≈ a.tensor + c.tensor && sum_ac.chunks === nothing
    @test sum_ac.metadata[:function] == :xas && sum_ac.metadata[:algebraic_combination]
    @test !haskey(sum_ac.metadata, :Γ) && !haskey(a.metadata, :algebraic_combination)
    @test (a - c).tensor ≈ a.tensor - c.tensor
    @test (a*2).tensor ≈ (2a).tensor ≈ 2a.tensor
    @test average([a,c]).tensor ≈ sum_ac.tensor / 2
    @test weighted_sum([a,c], [0.3,0.7]).tensor ≈ 0.3a.tensor + 0.7c.tensor
    @test_throws ArgumentError re_broaden(sum_ac; Γ=0.3)
    @test_throws ArgumentError a + restrict_to_window(a, (1., 5.))
    @test_throws ArgumentError a + fluorescence_yield(H, b, op, op, ψ; Eg, ω_in_grid=args.ω_grid)
end

@testset "RIXS polarisation, broadening and energy loss" begin
    (; H, b, incoming, outgoing, ψ, Eg) = _three_level_spectrum()
    args = (; Eg, Γ_intermediate=0.5, Γ_final=0.05, ω_in_grid=4.:0.25:6., ω_out_grid=0.:0.1:4.)
    scalar = rixs(H, H, b, incoming, outgoing, ψ; args...)
    tensor = rixs(H, H, b, [incoming, 0.5im*incoming], [outgoing, 0.5outgoing], ψ; args...)
    ε, η = [1., im], [1., -im]
    @test polarise(tensor, ε, η) ≈ abs2(0.5*(1 + 0.5im)) * polarise(scalar) atol=1e-10
    @test polarise(tensor, [0,1], [0,1]) ≈ polarise(scalar) / 16
    @test polarise(average([tensor, 2tensor]), ε, η) ≈ 1.5polarise(tensor, ε, η)
    @test_throws ArgumentError polarise(scalar, [1], [1])
    @test_throws ArgumentError polarise(tensor)
    @test_throws DimensionMismatch polarise(tensor, [1], η)
    @test plot_range(tensor) == plot_range(scalar)
    wider = re_broaden(scalar; Γ_final=0.2)
    @test wider.tensor ≈ rixs(H, H, b, incoming, outgoing, ψ; args..., Γ_final=0.2).tensor
    @test wider.metadata[:Γ_final] == 0.2 && wider.metadata[:rebroadened_from] == (Γ_final=0.05,)
    @test re_broaden(scalar; Γ=0.2).tensor ≈ wider.tensor
    crop = restrict_to_window(tensor, (1., 3.))
    @test first(crop.ω_grid) === args.ω_in_grid && last(crop.ω_grid) == 1.:0.1:3.
    @test polarise(crop, ε, η) ≈ polarise(tensor, ε, η)[:,11:31]
end
