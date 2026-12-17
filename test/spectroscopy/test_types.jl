using MOADyna.Spectroscopy: tridiagonal

@testset "Deflated spectrum and precision" begin
    ω = -1f0:0.25f0:1f0
    R = ComplexF32[1 0 0]
    c = LanczosChunk([zeros(ComplexF32, 1, 1)], Matrix{ComplexF32}[], R, 3, 1, 0, 1, true)
    md = Dict{Symbol,Any}(:function => :xas, :Γ => 0.1, :n_T => 3, :n_ψ => 1,
                          :T_is_vector_input => true, :ψ_is_list_input => false)
    s = SpectraTensor{ComplexF32,Float32,3,typeof(ω)}(
        zeros(ComplexF32, 3, 3, length(ω)), [c], ω, 0., 3, md)
    td = tridiagonal(find_chunk(s))
    @test td.R === R && td.α === c.α && td.β === c.β
    @test occursin("block=1×3", sprint(show, c))
    @test occursin("chunks=1", sprint(show, s))
    @test occursin("chunks=nothing", sprint(show, 2s))
    @test_throws ArgumentError find_chunk(s; ψ_index=2)
    widened = re_broaden(s; Γ=0.2)
    @test all(x -> x isa SpectraTensor{ComplexF32,Float32},
              (s+s, restrict_to_window(s, (-0.5, 0.5)), widened))
    @test size(widened.tensor) == (3, 3, length(ω))
end
