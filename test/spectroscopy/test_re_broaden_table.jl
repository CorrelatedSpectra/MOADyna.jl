@testset "Pole-dependent widths and Gaussian convolution" begin
    (; s, b, H, incoming, outgoing, ψ, Eg) = _three_level_spectrum()
    op = incoming + 2cdag(s, 3)*c(s, 1)
    ω = collect(-4.:0.05:10.)
    a = xas(H, b, op, ψ; Eg, ω_grid=ω, Γ=0.2)
    # Γ(2) = 0.3 by interpolation, Γ(5) = 0.5 by clamping.
    table = [4. => 0.5, 0. => 0.1]
    varied = re_broaden_table(a; lorentz_table=table)
    reference = 4 ./ (ω .- 2 .+ 0.15im) + 1 ./ (ω .- 5 .+ 0.25im)
    @test varied.tensor ≈ reference rtol=1e-12
    @test re_broaden_table(a; Lorentz_table=[6. => 0.2]).tensor ≈ a.tensor
    gaussian = re_broaden_table(a; lorentz_table=table, sigma_gauss=0.4)
    @test maximum(polarise(gaussian)) < maximum(polarise(varied))
    @test sum(polarise(gaussian)) ≈ sum(polarise(varied)) rtol=1e-2
    constant = re_broaden(gaussian; Γ=0.2)
    @test constant.tensor ≈ a.tensor
    @test all(k -> !haskey(constant.metadata, k), (:σ_gauss, :Γ_table, :lorentz_table))
    @test_throws ArgumentError re_broaden_table(a)
    @test_throws ArgumentError re_broaden_table(a; lorentz_table=[])
    @test_throws ArgumentError re_broaden_table(a; lorentz_table=[0. => -0.1])
    @test_throws ArgumentError re_broaden_table(a; lorentz_table=table, gauss=-0.1)
    @test_throws ArgumentError re_broaden_table(a; lorentz_table=table, gauss=0., σ_gauss=0.4)
    @test_throws ArgumentError re_broaden_table(a; lorentz_table=table, Lorentz_table=table)

    r = rixs(H, H, b, incoming, outgoing, ψ; Eg, ω_in_grid=[4.9, 5.], ω_out_grid=ω)
    loss = re_broaden_table(r; lorentz_table=table)
    @test loss.tensor ≈ re_broaden(r; Γ_final=0.3).tensor
    @test re_broaden(loss; Γ_final=0.05).tensor ≈ r.tensor
    reversed = xas(H, b, op, ψ; Eg, ω_grid=reverse(ω))
    @test re_broaden_table(reversed; lorentz_table=table, gauss=0.4).tensor ≈ reverse(gaussian.tensor)
    one = xas(H, b, op, ψ; Eg, ω_grid=[3.])
    @test re_broaden(one; Γ=1., σ_gauss=0.1).tensor ≈ one.tensor
    uneven = xas(H, b, op, ψ; Eg, ω_grid=[2., 3., 5.])
    @test_throws ArgumentError re_broaden(uneven; Γ=0.2, σ_gauss=0.2)
end
