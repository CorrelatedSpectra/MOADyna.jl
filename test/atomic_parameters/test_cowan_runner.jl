using Test
using MOADyna: MOADyna, atomic_parameters, radial_wavefunction, radial_integral

@testset "Cowan configuration and out36" begin
    AP = MOADyna.AtomicParameters
    default = AP._build_in36(:Pr, 3, "4f2")
    override = AP._build_in36(:Pr, 3, "4f2"; ion_label="Pr III")
    @test occursin("Pr IV", default) && occursin("Pr III", override)
    @test all(occursin("4f2", deck) for deck in (default, override))
    @test all(occursin("$el I ", AP._build_in36(el, -1, config))
              for (el, config) in ((:Fe, "3d9"), (:Co, "3d10")))

    text = """
      nl  wnl  ee  az  (r-3) (r-2) (r-1) (r+1) (r+2) (r+3) (r+4) (r+6)
      3d  8. -26.30124-0.07993  7.0 2.6 1.3 0.95 1.16D+00 1.77 3.264d+00 17.87
      nl  wnl  ----blume-watson----
      3d  8.  6.07D-03 666.02
      ( 3d, 3d) 2 8.99d-01 ryd = 98664.5 cm-1 1.000 0 0.0 ryd
    """
    block = AP._parse_block(text)
    @test (block.rk[("3d",2)], block.rk[("3d",4)]) == (1.16, 3.264)
    @test block.zeta["3d"] == 0.00607
    @test block.fk[("3d","3d",2)] == 0.899
    @test_throws KeyError AP._shape_to_nested(block, "3d", "3d8")  # missing F⁴
    @test_throws ArgumentError AP._parse_block(replace(text, "6.07D-03" => "NaN"))
end

@testset "Live Cowan RCN" begin
    AP = MOADyna.AtomicParameters
    binary = AP._resolve_cowan_path(nothing)
    if binary === nothing || !isfile(binary)
        @info "Skipping live Cowan tests. Set MOADYNA_COWAN or TTMULT to the RCN executable."
    else
        pr = atomic_parameters(:Pr, "4f2"; cowan=binary, keep_scratch=true)
        try
            @test all(isfile(joinpath(pr.scratch_path, f)) for f in ("in36", "out36"))
            @test all(isapprox.(values(pr.Fff), (12.222, 7.667, 5.515); atol=0.01))
            @test pr.zeta.f ≈ 0.1024 atol=0.005
            @test all(isnan, (pr.Fdf..., pr.Gdf..., pr.zeta.d))
            @test startswith(String(pr.provenance), "cowan_") && pr.scaling === :HF
        finally
            rm(pr.scratch_path; force=true, recursive=true)
        end

        # Compare live results with the tabulated Ni²⁺ parameters.
        ni = AP._run_cowan(:Ni, "3d8"; binary)
        ref = atomic_parameters(:Ni, "3d8")
        @test all(isapprox.(values(ni.Fdd), values(ref.Fdd); atol=0.05))
        @test ni.zeta.d ≈ ref.zeta.d atol=0.005
        @test all(isapprox.(values(ni.r), values(ref.r); atol=0.01))
        @test startswith(String(ni.provenance), "cowan_") && !haskey(ni, :scratch_path)

        rw = radial_wavefunction(:Ni, "3d8"; cowan=binary)
        @test length(rw.r) == length(rw.P["3d"]) == 641 && issorted(rw.r)
        @test rw.r[end] ≈ 1910.724 atol=0.01
        @test Set(keys(rw.P)) == Set(["1s","2s","2p","3s","3p","3d"])
        P = rw.P["3d"]
        @test radial_integral(P, P, rw.r, 0; kind=:power, weight=:reduced) ≈ 1 atol=1e-3
        moments = [radial_integral(P, P, rw.r, k; kind=:bessel, q=4.5, weight=:reduced)
                   for k in (0,2,4)]
        @test all(isapprox.(moments, [0.070, 0.161, 0.086]; atol=0.002))
        @test haskey(radial_wavefunction(:Li, "2s1"; cowan=binary).P, "2s")
    end
end

@testset "Radial parser with a padded Fortran record" begin
    mesh, kmsh = 5, 8
    r = collect(0.0:4.0)
    ru = [-3.0, -1.0, -2.0, -0.5, -1.5]
    pnl = (collect(1.0:5.0), collect(0.5:4.5))
    payload = IOBuffer()
    write(payload, zeros(UInt8, 24))
    for a in (r, ru, pnl...)
        write(payload, a, zeros(kmsh - mesh))
    end
    write(payload, Int32(7))
    bytes = take!(payload)
    marker = Int32(length(bytes))
    text = """
     Synthetic   nconf=  1    z= 28    ncores=  1    nvales=  1    ion= 2
    0rcn mod 36  ihf1= 2    mesh= $mesh   idb= $mesh   r(mesh)=4.0D0     irel= 1
      nl   wnl         ee
      1s    2.    -100.00000    1.0
      2s    2.     -10.00000    1.0
    """
    mktempdir() do dir
        path = joinpath(dir, "tape2n")
        write(path, marker, bytes, marker)
        AP = MOADyna.AtomicParameters
        res = AP._parse_cowan_radial(text, path)
        @test res.r == r
        @test res.P == Dict("1s" => pnl[1], "2s" => pnl[2])
        rel = replace(text, "irel= 1" => "irel= 4")
        @test_throws ErrorException AP._parse_cowan_radial(rel, path)
    end
end
