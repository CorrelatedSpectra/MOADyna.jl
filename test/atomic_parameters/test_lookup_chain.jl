@testset "Cowan lookup" begin
    withenv("MOADYNA_COWAN" => nothing, "TTMULT" => nothing) do
        @test_throws r"(?s)Static coverage.*MOADYNA_COWAN" atomic_parameters(:Pr, "4f2")
        @test_throws ArgumentError radial_wavefunction(:Ni, "3d8")
    end
    withenv("MOADYNA_COWAN" => "", "TTMULT" => "missing_ttmult") do
        @test_throws r"Cowan binary not found.*missing_ttmult" atomic_parameters(:Pr, "4f2")
        @test_throws r"Cowan binary not found.*explicit_path" atomic_parameters(:Pr, "4f2"; cowan="explicit_path")
    end
end
