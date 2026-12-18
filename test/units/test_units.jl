using Test
using MOADyna: convert_energy
using MOADyna.Units

@testset "Units — energy conversions" begin
    @test convert_energy(300, :K => :eV) ≈ 300 * Units.kB_eV rtol = 1e-14
    @test convert_energy(1, :Ha => :eV) ≈ 27.211386245988 rtol=1e-14
    @test convert_energy(1, :Hartree, :Rydberg) == 2
    @test_throws ArgumentError convert_energy(1, :unknown => :eV)
end
