using MOADyna.Spectroscopy: Defaults

@testset "Spectroscopy defaults" begin
    d = Defaults()
    @test (d.krylovdim, d.reorth, d.tol) == (200, :none, 1e-10)
    @test (d.Γ_xas, d.Γ_intermediate, d.Γ_final, d.Γ_response) == (1., 1., 0.05, 0.1)
    @test (d.auto_range_padding, d.auto_range_density) == (5., 3.)
    saved = deepcopy(DEFAULTS)
    try
        aliases = (:Gamma_xas, :Gamma_intermediate, :Gamma_final, :Gamma_response)
        widths = (:Γ_xas, :Γ_intermediate, :Γ_final, :Γ_response)
        for (i, key) in enumerate(aliases)
            setproperty!(DEFAULTS, key, i / 4)
        end
        @test all(i -> getproperty(DEFAULTS, widths[i]) == i/4, eachindex(aliases))
        DEFAULTS.Γ_xas = 0.3
        DEFAULTS.krylovdim = 150
        @test (DEFAULTS.Γ_xas, DEFAULTS.krylovdim) == (0.3, 150)
        @test_throws ErrorException DEFAULTS.Gamma_xas
        @test_throws ArgumentError setproperty!(DEFAULTS, :unknown, 1.0)
        @test_throws ErrorException DEFAULTS.unknown
    finally
        for key in fieldnames(Defaults)
            setproperty!(DEFAULTS, key, getproperty(saved, key))
        end
    end
end
