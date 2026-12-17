using Test, MOADyna, HDF5

@testset "Operator HDF5 round-trip" begin
    a, d = FermionSite{3}(:a), FermionSite{2}(:d)
    h = Hilbert(:a => a, :d => d)
    mixed = 0.7 * cdag(a, 1) * c(d, 1) + 0.3 * n(a, 1) +
            (1.2 + 0.5im) * cdag(a, 2) * cdag(d, 1) * c(d, 2) * c(a, 3)
    mktempdir() do dir
        path = joinpath(dir, "op.h5")
        ops = (mixed, 2.0 + 0.5 * n(a, 1), one(OperatorSum{Float32}), OperatorSum{ComplexF32}(),
               onebody(ComplexF32[0 im; -im 0], [(d, 1), (d, 2)]))
        @test all(ops) do op
            save_operator(path, op)
            loaded = load_operator(path, h)
            typeof(loaded) === typeof(op) && loaded == op
        end

        save_operator(path, mixed)
        HDF5.h5open(path, "r+") do f
            HDF5.delete_attribute(f, "eltype")
        end
        @test load_operator(path, h) == mixed
        @test_throws KeyError load_operator(path, Hilbert(:a => a))
        @test_throws ArgumentError load_operator(path, Hilbert(:a => FermionSite{1}(:a), :d => d))
        @test_throws ArgumentError save_operator(path, one(OperatorSum{BigFloat}))
        @test_throws ArgumentError save_operator(path, b(BosonSite{3}(:p)))
        @test_throws ArgumentError save_operator(path, Sx(SpinSite{1}(:s), 0))
        HDF5.h5open(path, "w") do f
            HDF5.attributes(f)["version"] = "999"
        end
        @test_throws ArgumentError load_operator(path, h)
    end
end
