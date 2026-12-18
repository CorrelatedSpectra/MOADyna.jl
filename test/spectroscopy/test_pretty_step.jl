using MOADyna.Spectroscopy: pretty_step, auto_grid

@testset "Automatic frequency grids" begin
    steps = (0.333 => 0.2, 0.2 => 0.2, 0.05 => 0.05, 0.0167 => 0.01, 0.01 => 0.01,
             7. => 5., 15. => 10., 99. => 50., 100. => 100., 0.001 => 0.001, 2. => 2., 5. => 5., 1. => 1.)
    @test all(p -> pretty_step(first(p)) == last(p), steps)
    @test_throws ArgumentError pretty_step(0.)
    @test_throws ArgumentError pretty_step(-1.)
    ω = auto_grid(-1., 4., 1.)
    @test step(ω) == 0.2 && first(ω) <= -6. && last(ω) >= 9.
    @test all(x -> x ≈ round(x/step(ω))*step(ω), (first(ω), last(ω)))
    @test step(auto_grid(-2., 6., 0.05)) == 0.01
    @test all(Γ -> Γ / step(auto_grid(-1., 4., Γ)) >= DEFAULTS.auto_range_density, (1., 0.05))
    fine = auto_grid(-1., 4., 1.; padding=0., density=10.)
    @test first(fine) > first(ω) && last(fine) < last(ω) && step(fine) < step(ω)
    @test_throws ArgumentError auto_grid(-1., 1., 0.)
    @test_throws ArgumentError auto_grid(-1., 1., 1.; density=0.)
    @test_throws ArgumentError auto_grid(-1., 1., 1.; padding=-1.)
    @test_throws ArgumentError auto_grid(2., 1., 1.)
end
