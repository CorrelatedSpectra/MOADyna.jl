@testset "Current and spin response against dense resolvents" begin
    d = _spectroscopy_dimer()
    a, b = SpinSite{1//2}(:a), SpinSite{1//2}(:b)
    spins = basis(Hilbert(:a => a, :b => b))
    Hs = assemble(S(a) ⋅ S(b), spins)
    Es = eigen(Hermitian(Matrix(Hs)))
    ω = -2.:0.1:8.
    Γ, V = 0.2, 2.
    σ(H, b, op; kwargs...) = optical_conductivity(H, b, op; volume=V, kwargs...)
    for (calculate, H, space, op, E) in (
            (σ, d.H, d.b, d.current, d.E),
            (dynamical_structure_factor, Hs, spins, S(a)[3], Es))
        ψ₀, Eg = E.vectors[:,1], E.values[1]
        args = (; ω_grid=ω, Γ)
        r = calculate(H, space, op; args...)
        @test r.tensor isa Vector{Float64}
        @test r.ω_grid == (calculate === σ ? filter(>(0), ω) : ω)
        x = assemble(op, space) * ψ₀
        χ = [dot(x, ((w + Eg + im*Γ/2)*I - Matrix(H)) \ x) for w in r.ω_grid]
        ref = calculate === σ ? -imag.(χ) ./ (r.ω_grid .* V) : -imag.(χ) ./ π
        @test r.tensor ≈ ref atol=1e-10
        @test calculate(H, space, op; omega_grid=ω, Gamma=Γ, ψ₀, Eg).tensor ≈ ref
        tensor = calculate(H, space, [op, im*op]; args...)
        @test size(tensor.tensor) == (2, 2, length(r.ω_grid))
        @test tensor.tensor[1,2,:] ≈ (calculate === σ ? -real.(χ) ./ (r.ω_grid .* V) : -real.(χ) ./ π)
        thermal = calculate(H, space, op; args..., temperature=0.7)
        @test thermal.tensor ≈ calculate(H, space, op; args..., T=0.7).tensor
        @test_throws ArgumentError calculate(H, space, OperatorSum[]; args...)
        @test_throws ArgumentError calculate(H, space, op; Γ)
        @test_throws ArgumentError calculate(H, space, op; args..., Eg)
        @test_throws ArgumentError calculate(H, space, op; args..., ψ₀)
        @test_throws ArgumentError calculate(H, space, op; args..., ψ₀, Eg, T=0.7)
        @test_throws ArgumentError calculate(H, space, op; args..., T=0.7, temperature=0.7)
        @test_throws ArgumentError calculate(H, space, op; args..., degen_tol=1e-8)
        @test_throws ArgumentError calculate(H, space, op; ω_grid=ω, Γ=-1.)
    end
    regular = σ(d.H, d.b, d.current; ω_grid=ω, Γ, T=0.)
    @test regular.tensor ≈ σ(d.H, d.b, d.current; ω_grid=ω, Γ).tensor atol=1e-12
    @test regular.metadata[:dropped_nonpositive_ω] == count(<=(0), ω)
    @test regular.metadata[:observable] == :sigma_regular && regular.metadata[:volume] == V
    @test_throws ArgumentError σ(d.H, d.b, d.current; ω_grid=[-1.,0.], Γ)
    for volume in (0., -1., Inf)
        @test_throws ArgumentError optical_conductivity(d.H, d.b, d.current; ω_grid=ω, volume)
    end
end
