@testset "Fitting without Optim" begin
    model, θ = _gradient_fixture()
    @test_throws "Optim" G.fit_spectrum(model, zeros(2, 1, 4), θ)
end

using Optim

@testset "Weighted XAS fit" begin
    model, θ = _gradient_fixture()
    target = G.spectrum(model, θ)
    initial = [0.35, 0.15]
    # Integer weights have ratios 1 : 2.5 : 1.5 : 2. Squaring 200 overflows Int16.
    w = reshape(Int16[80, 200, 120, 160, 120, 160, 80, 200], size(target))
    fit = G.fit_spectrum(model, target, initial; loss_weights=w,
                         options=Optim.Options(g_tol=1e-10, iterations=500))
    @test fit.θ ≈ θ atol=1e-5
    @test fit.loss < 1e-12
    @test initial == [0.35, 0.15]
    @test_throws DimensionMismatch G.fit_spectrum(model, target[:,:,1:3], θ)
    @test_throws ArgumentError G.fit_spectrum(model, complex.(target), θ)
    @test_throws ArgumentError G.fit_spectrum(model, target, θ; loss_weights=-w)
end
