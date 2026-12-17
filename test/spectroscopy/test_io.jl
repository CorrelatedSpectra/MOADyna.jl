using HDF5: h5open, attributes, create_group

@testset "Spectra on nonuniform grids" begin
    (; s, b, H, incoming, outgoing, ψ, Eg) = _three_level_spectrum()
    ω = [0., 0.15, 1.2345678901234567, 2., 4.9, 5.]
    op = incoming + cdag(s, 3)*c(s, 1)
    args = (; ω_grid=ω, Γ=0.2)
    scalar = xas(H, b, op, ψ; args..., Eg)
    tensor = xas(H, b, [incoming, im*op], ψ; args..., Eg)
    χ = kubo_response(H, b, op', op; T=0.8, args...)
    σ = optical_conductivity(H, b, op; volume=2., ψ₀=ψ, args..., Eg)
    mktempdir() do dir
        for original in (scalar, tensor, χ, σ), ext in ("txt", "h5")
            path = joinpath(dir, "spectrum.$ext")
            loaded = load_spectra(save_spectra(original, path))
            @test loaded.ω_grid == original.ω_grid && loaded.tensor == original.tensor
            @test loaded.Eg == original.Eg && loaded.metadata[:function] == original.metadata[:function]
            @test isnothing(loaded.chunks) == (ext == "txt" || isnothing(original.chunks))
        end
        path = joinpath(dir, "scalar.hdf5")
        loaded = load_spectra(save_spectra(scalar, path))
        @test re_broaden(loaded; Γ=0.5).tensor ≈ xas(H, b, op, ψ; args..., Γ=0.5, Eg).tensor
        @test all(k -> loaded.metadata[k] === scalar.metadata[k],
                  (:reorth, :converged, :T_is_vector_input, :ψ_is_list_input, :restrictions))
        @test polarise(loaded) ≈ polarise(scalar)
        @test loaded.metadata[:basis_id] === scalar.metadata[:basis_id]
        h5open(path, "r") do f
            @test all(k -> Set(keys(f["chunks/1/$k"])) == Set(["block_sizes", "data"]), ("α", "β"))
        end

        mixed = average([tensor, 2tensor])
        file = joinpath(dir, "spectrum.unknown")
        @test_throws ArgumentError save_spectra(mixed, file)
        save_spectra(mixed, file; format=:h5)
        @test polarise(load_spectra(file; format=:h5), [1, im]) ≈ polarise(mixed, [1, im])
        r = rixs(H, H, b, incoming, outgoing, ψ; Eg, ω_in_grid=[4., 4.5, 5.2], ω_out_grid=ω)
        restored = load_spectra(save_spectra(r, path))
        @test restored.ω_grid == r.ω_grid && restored.tensor == r.tensor
        @test re_broaden(restored; Γ_final=0.4).tensor ≈ re_broaden(r; Γ_final=0.4).tensor
        @test_throws ArgumentError save_spectra(r, joinpath(dir, "map.txt"))

        path = joinpath(dir, "spectrum.dat")
        header = "# Tensor shape: (2,), eltype = ComplexF64\n"
        for data in ("0 1 2\n", "0 1 2\n1 2\n", "0 1 2\n1 2 3 4\n")
            write(path, header * data)
            @test_throws ArgumentError load_spectra(path)
        end
    end
end

@testset "Legacy HDF5 ranges and per-block groups" begin
    mktempdir() do dir
        path = joinpath(dir, "legacy.h5")
        h5open(path, "w") do f
            attributes(f)["format_version"] = 1
            grids = create_group(f, "grids")
            grids["ω_first"], grids["ω_last"], grids["ω_npts"] = 0., 2., 3
            f["Eg"], f["block_size"] = 0., 1
            f["tensor"] = inv.([0., 1., 2.] .- 1 .+ 0.1im)
            chunk = create_group(create_group(f, "chunks"), "1")
            chunk["R_real"], chunk["R_imag"] = ones(1,1), zeros(1,1)
            chunk["raw_block_size"], chunk["ψ_index"], chunk["ω_in_index"] = 1, 1, 0
            chunk["n_iter"], chunk["converged"] = 1, true
            α = create_group(chunk, "α")
            α["count"] = 1
            a = create_group(α, "1")
            a["real"], a["imag"] = ones(1,1), zeros(1,1)
            create_group(chunk, "β")["count"] = 0
        end
        loaded = load_spectra(path)
        @test loaded.ω_grid == 0.:1.:2.
        pole = only(poles(loaded))
        @test pole.E == 1. && only(pole.weight) == 1.
    end
end
