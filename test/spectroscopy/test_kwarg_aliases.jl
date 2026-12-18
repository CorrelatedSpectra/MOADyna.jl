using MOADyna.Spectroscopy: _resolve_pair

@testset "Keyword aliases" begin
    resolve(a, b) = _resolve_pair(a, b; default=:auto, name="ω_grid")
    grid = -2.:0.1:5.
    @test resolve(nothing, nothing) === :auto
    @test resolve(grid, nothing) === resolve(nothing, grid) === grid
    @test_throws ArgumentError resolve(:auto, grid)
    @test_throws ArgumentError _resolve_pair(0., 0.; default=1., name="Γ")
end
