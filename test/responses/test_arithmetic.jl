using Test
using LinearAlgebra
using MOADyna
using MOADyna.Responses: _evaluate

@testset "Response algebra" begin
    I2 = Matrix{Float64}(I, 2, 2)
    a = [1.0 0.3; 0.3 2.0]
    L = LanczosResponse([a, a + 2I], [0.5I2], I2, 0.5, 0.1, 1, 1.0, false)
    Lrem = LanczosResponse([a], Matrix{Float64}[], I2, L.Eg, L.Γ, -1, 1.0)
    P = PoleResponse([1.0, 3.0], [I2, 2I2]; a0=a, Eg=L.Eg, Γ=L.Γ)
    G = to_grid(P, [-1., 0., 1.])
    gf = GreensFunction(P, P)
    z = 0.7 + 0.3im

    @testset "Frequency arguments and scaling" begin
        @test all(size(_evaluate(r, ComplexF64[])) == (2, 2, 0) for r in (L, P, gf))
        @test G(0.0) == G.data[:, :, 2]
        @test_throws ArgumentError G(1e-6)
        @test all((L, P, G, gf)) do r
            c = 2.0 + im
            eltype(c * r) === ComplexF64 && (c * r)(0.) ≈ c * r(0.) &&
                (r * c)(0.) ≈ (c * r)(0.) && (-r)(0.) ≈ -r(0.) &&
                (r - r)(0.) ≈ zeros(2, 2)
        end
        @test (2f0 * L).α === L.α && !(2f0 * L).converged
        @test (im * GreensFunction(P, nothing)).removal === nothing
        @test (2G).ω == G.ω && (2G).Eg == G.Eg && (2G).Γ == G.Γ
    end

    @testset "Analytic reflection and pointwise grid adjoints" begin
        A = ComplexF64[1 2+im; 3-im 4]
        nonhermitian = PoleResponse([1.0], [A]; a0=im*A, Γ=0.1)
        @test all((nonhermitian, im*L, Lrem, GreensFunction(nonhermitian, nonhermitian))) do r
            isapprox(_evaluate(r', z), _evaluate(r, conj(z))'; atol=1e-12)
        end
        @test L' isa PoleResponse && Lrem' isa PoleResponse
        @test adjoint(GreensFunction(P, nothing)).removal === nothing
        @test all(G'(w) ≈ G(w)' for w in G.ω)
        @test_throws ArgumentError adjoint(GridResponse(zeros(2, 3), G.ω; Γ=G.Γ))
    end

    @testset "Only coincident poles combine" begin
        p, q = 1.0, 1.0 + 5e-13
        A = PoleResponse([q, p], [4I2, I2]; Γ=0.1)
        B = PoleResponse([p], [2I2]; Γ=0.1)
        C = PoleResponse([p-1.], [I2]; Γ=0.1)
        @test (A+B).poles == (B+A).poles == [p, q]
        @test (A+B).residues == (B+A).residues == [3I2, 4I2]
        @test sum(e * r for (e, r) in zip((A+B).poles, (A+B).residues)) == (3p + 4q)*I2
        @test ((A+B)+C).poles == (A+(B+C)).poles == [0., p, q]
        @test ((A+B)+C).residues == (A+(B+C)).residues
        @test A.residues == [4I2, I2] && B.residues == [2I2]
        @test all((L+L, L+to_pole(L), to_pole(L)+L)) do sum
            sum isa PoleResponse && _evaluate(sum, z) ≈ 2_evaluate(L, z)
        end
        @test_throws ArgumentError P + A
        @test_throws ArgumentError A + PoleResponse([p], [I2]; Γ=0.2)
        @test_throws DimensionMismatch A + PoleResponse([p], [ones(1, 1)]; Γ=0.1)
    end

    @testset "Compatible channels and grids" begin
        add = GreensFunction(P, nothing)
        mixed = gf + im * add
        @test mixed isa GreensFunction{ComplexF64,PoleResponse{ComplexF64}}
        @test _evaluate(mixed, z) ≈ _evaluate(gf, z) + im * _evaluate(add, z)
        @test (add + add).removal === nothing
        @test GreensFunction(L, im * P).addition isa PoleResponse{ComplexF64}
        @test GreensFunction(L, im * L).addition isa LanczosResponse{ComplexF64}
        real_grid = GridResponse(real.(G.data), G.ω; Eg=G.Eg, Γ=G.Γ)
        @test GreensFunction(real_grid, G).addition isa GridResponse{ComplexF64,3}
        @test (G + real_grid).data ≈ G.data + real_grid.data
        @test_throws ArgumentError G + to_grid(P, [0., 1., 2.])
        @test_throws ArgumentError GreensFunction(G, nothing) + add
        @test_throws ArgumentError GreensFunction(P, G)
        @test_throws DimensionMismatch G + GridResponse(zeros(1, 2, 3), G.ω; Eg=G.Eg, Γ=G.Γ)
        row = PoleResponse([1.], [ones(1, 2)]; Γ=0.1)
        @test_throws DimensionMismatch GreensFunction(P, row)
        @test size(GreensFunction(row, row')) == (1, 2)
        @test size(GreensFunction(nothing, row)) == (2, 1)
    end
end
