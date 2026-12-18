using Test
using LinearAlgebra
using MOADyna
using MOADyna.Responses: block_lanczos, _build_T_K, _hermitian_cf_grid!, _evaluate

@testset "Lanczos, pole and grid representations" begin
    # Sz₁ sends the Heisenberg singlet to a triplet with amplitude 1/2.
    H = diagm([0.25, -0.25, -0.25, 0.25])
    H[2, 3] = H[3, 2] = 0.5
    Eg, Γ = -0.75, 0.05
    X = reshape([0., 1., 1., 0.] / sqrt(8), :, 1)
    result = block_lanczos(H, X; krylovdim=20)
    L = LanczosResponse(result.α, result.β, result.R, Eg, Γ, 1, 1.0, result.converged)
    Lrem = LanczosResponse(L.α, L.β, L.R, Eg, Γ, -1, 1.0)
    poles = eigvals(Hermitian(_build_T_K(L.α, L.β))) .- Eg
    ω = range(-2., 2.; length=50)

    @test all((L, Lrem)) do response
        P = to_pole(response)
        P.poles ≈ response.sign .* poles && only(P.poles) ≈ response.sign &&
            only(only(P.residues)) ≈ 0.25 && iszero(P.a0) && to_pole(P) === P
    end
    @test all(Iterators.product((L, Lrem), (Γ, 0.1))) do (response, width)
        P = to_pole(response)
        expected = 0.25 ./ (ω .- response.sign .+ im * width/2)
        all((response, P)) do R
            G = to_grid(R, ω; Γ=width)
            (G.Eg, G.Γ) == (Eg, width) && G.ω == ω &&
                maximum(abs, vec(G.data) - expected) < 1e-10
        end
    end
    G = to_grid(L, ω)
    @test maximum(abs, G.data - stack(L, ω)) < 1e-12
    @test to_grid(G, collect(ω)) === G
    @test_throws ArgumentError to_grid(G, ω .+ 0.1)
    @test_throws ArgumentError to_grid(G, ω[2:end])
    @test_throws ArgumentError to_grid(G, ω; Γ=0.1)
end

@testset "Block spectral expansion with complex source factors" begin
    α = [ComplexF64[1 im; -im 2], fill(0.3+0im, 1, 1)]
    β = [ComplexF64[0.5 0.2im]]
    R = ComplexF64[1 2im; 0.3im -1]
    L = LanczosResponse(α, β, R, -0.2, 0.1, -1, 0.2+0.1im)
    zs = range(-2., 2.; length=240) .+ 0.1im
    shifts = L.Eg .- zs
    left = -L.prefactor * R'
    data = Array{ComplexF64}(undef, 2, 2, length(zs))
    @test _hermitian_cf_grid!(data, α, β, R, left, shifts, [2, 1])
    expected = stack(z -> _evaluate(L, z), zs)
    @test maximum(abs, data - expected) < 1e-10
    @test _evaluate(L, zs) ≈ expected
    @test !_hermitian_cf_grid!(data, α, β, R, left, real.(shifts), [2, 1])
end

@testset "Working precision" begin
    L = LanczosResponse([zeros(Float32, 1, 1)], Matrix{Float32}[], fill(1f20, 1, 1),
                         0., 0.1, 1, 1f20)
    expected = Float64(1f20)^3 / (0.2+1im)
    @test only(_evaluate(L, 0.2+1im)) ≈ expected
    @test only(_evaluate(L, [0.2+1im])) ≈ expected
    P = PoleResponse([0.3], [ones(Float32, 1, 1)]; Γ=0.1)
    @test eltype(P(0.4)) == ComplexF64 && P(0.4) == _evaluate(P, 0.4+0.05im)
end
