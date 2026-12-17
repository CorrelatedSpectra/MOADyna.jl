@testset "Thermal XAS on a half-filled Hubbard dimer" begin
    (; s, b, H, E, Eg) = _spectroscopy_dimer()
    hop = cdag(s, 1)*c(s, 3)
    op = hop + hop'
    τ = 0.8
    grid = (; ω_grid=range(-6., 6.; length=200), Γ=0.1)
    energies = E.values[1:3]
    weights = exp.((Eg .- energies) ./ τ)
    weights ./= sum(weights)
    result = xas(H, b, op, E; temperature=τ, N_states=3, grid...)
    manual = sum(eachindex(weights)) do i
        weights[i] * xas(H, b, op, E.vectors[:,i]; Eg=energies[i], grid...).tensor
    end
    @test result.tensor ≈ manual atol=1e-10
    @test result.Eg == Eg && result.chunks === nothing
    md = result.metadata
    @test md[:thermal] && md[:temperature] == τ && md[:N_kept] == 3
    @test md[:ensemble_weights] ≈ weights && md[:ensemble_energies] ≈ energies
    ground = xas(H, b, op, E; grid...)
    r0 = xas(H, b, op, E; T=0., N_states=3, grid...)
    @test r0.metadata[:N_kept] == 1 && r0.tensor ≈ ground.tensor
    tensor = xas(H, b, [op, 0.5op], E; T=τ, N_states=3, grid...)
    @test polarise(tensor, [1, 0]) ≈ polarise(result)
    @test_throws ArgumentError xas(H, b, op, E; grid..., N_states=2)
    @test_throws ArgumentError xas(H, b, op, E; grid..., T=τ, N_states=1.5)
    @test_throws ArgumentError xas(H, b, op, E; grid..., T=τ, N_states=0)
    @test_throws ArgumentError xas(H, b, op, E; grid..., T=τ, degen_tol=Inf)
end

@testset "Pauli-blocked states retain their Boltzmann weights" begin
    (; s, b, H, incoming, outgoing, ψ, Eg, εi, εf) = _three_level_spectrum()
    E = eigen(Hermitian(Matrix(H)))
    τ = 2.
    weight = inv(1 + exp(-εi/τ) + exp(-εf/τ))
    grid = [3., 4.8, 5., 6.]
    absorption(x; kwargs...) = xas(H, b, incoming, x; ω_grid=grid, kwargs...)
    scattering(x; kwargs...) = rixs(H, H, b, incoming, outgoing, x;
                                     ω_in_grid=grid, ω_out_grid=[1.,2.], kwargs...)
    yield_spectrum(x; kwargs...) = fluorescence_yield(H, b, incoming, outgoing, x;
                                                       ω_in_grid=grid, kwargs...)
    for calculate in (absorption, scattering, yield_spectrum)
        thermal = calculate(E; T=τ)
        @test thermal.tensor ≈ weight * calculate(ψ; Eg).tensor
        @test thermal.metadata[:N_kept] == 3 && thermal.metadata[:converged]
        @test_throws ArgumentError calculate(E; T=τ, degen_tol=0.)
    end
    @test_throws ArgumentError xas(H, b, incoming, E; temperature=τ, ω_grid=:auto)
    @test_throws ArgumentError rixs(H, H, b, incoming, outgoing, E;
                                   T=τ, ω_in_grid=grid, ω_out_grid=:auto)
    @test_throws ArgumentError fluorescence_yield(H, b, incoming, outgoing, E;
                                                 temperature=τ, ω_in_grid=:auto)
    # An incomplete bright recurrence still counts if a later state is dark.
    mixed = incoming + cdag(s, 3)*c(s, 1)
    short = xas(H, b, mixed, E; T=τ, ω_grid=grid, krylovdim=1)
    @test !short.metadata[:converged]
end
