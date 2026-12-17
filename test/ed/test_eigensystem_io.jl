using Test, MOADyna, HDF5

@testset "Eigensystem HDF5 round-trip" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    sector = basis(h, n_fermion(h) == 1)
    mktempdir() do dir
        path = joinpath(dir, "states.h5")
        @test all((Float32, Float64, ComplexF32, ComplexF64)) do T
            t = T <: Real ? one(T) : T(im)
            H = onebody(T[0 t; conj(t) 0], h)
            E = eigen(H, sector; n=2)
            save_eigensystem(path, E; basis_id=basis_id(sector))
            saved = load_eigensystem(path)
            eltype(saved.values) === real(T) && saved.values == E.values &&
                eltype(saved.vectors) === T && saved.vectors == E.vectors &&
                saved.basis_id === basis_id(sector)
        end

        H = add_hc(cdag(s, 1) * c(s, 2))
        E = eigen(H, sector)
        save_eigensystem(path, E; basis_id="ground")
        saved = load_eigensystem(path)
        @test saved.basis_id == "ground"
        @test eigen(H, sector; x0=saved.vectors[:, 1], dense_below=0).values ≈ E.values

        h5open(path, "w") do f
            HDF5.attributes(f)["version"] = "1"
            f["values"] = E.values
            f["vectors"] = ComplexF64.(E.vectors)
        end
        legacy = load_eigensystem(path)
        @test legacy.basis_id === nothing && legacy.values == E.values &&
              eltype(legacy.vectors) === ComplexF64 && legacy.vectors == E.vectors
        h5open(path, "w") do f
            HDF5.attributes(f)["version"] = "999"
        end
        @test_throws ArgumentError load_eigensystem(path)
    end
end
