using RecipesBase
using MOADyna.TightBinding: KPath, BandStructure

@testset "Spectroscopy plot recipes" begin
    s = FermionSite{2}(:s)
    b = basis(Hilbert(:s => s), n_fermion([s]) == 1)
    H = assemble(2.0n(s, 2), b)
    op = cdag(s, 2)*c(s, 1)
    ψ, ω = [1., 0.], [0.5, 1.1, 2., 2.5]
    recipe(x; kwargs...) = only(RecipesBase.apply_recipe(Dict{Symbol,Any}(kwargs), x))
    X = xas(H, b, op, ψ; Eg=0., ω_grid=ω)
    @test recipe(X).args == (ω, polarise(X))
    @test recipe(2X).args == (ω, 2polarise(X))
    mktempdir() do dir
        loaded = load_spectra(save_spectra(X, joinpath(dir, "xas.txt")))
        delete!(loaded.metadata, :ψ_is_list_input)
        delete!(loaded.metadata, :T_is_vector_input)
        @test recipe(loaded).args == (ω, polarise(X))
    end
    tensor = xas(H, b, [op, im*op], ψ; Eg=0., ω_grid=ω)
    @test last(recipe(tensor).args) ≈ 2polarise(X)
    ε = [1., -im]
    @test last(recipe(tensor; polarisation=ε).args) ≈ polarise(tensor, ε)
    @test_throws ArgumentError recipe(xas(H, b, op, [ψ]; Eg=0., ω_grid=ω))
    loss = [-0.1, 0., 0.1]
    r = rixs(H, H, b, op, op, ψ; Eg=0., ω_in_grid=ω, ω_out_grid=loss)
    heatmap = recipe(r)
    @test heatmap.plotattributes[:seriestype] == :heatmap
    @test heatmap.args == (ω, loss, permutedims(polarise(r)))
    fy = fluorescence_yield(H, b, op, op, ψ; Eg=0., ω_in_grid=ω)
    @test recipe(fy).args == (ω, fy.tensor)
    χ = kubo_response(H, b, op', op; T=0., ω_grid=ω)
    @test recipe(χ).args == (ω, -imag.(χ.tensor))
    for f in (optical_conductivity, dynamical_structure_factor)
        r = f(H, b, [op, im*op]; ψ₀=ψ, Eg=0., ω_grid=ω)
        @test last(recipe(r).args) == permutedims(reshape(r.tensor, 4, :))
    end
end

@testset "Band recipe with a disconnected path" begin
    path = KPath(nothing, [0., 1., 1., 2.]; breaks=[3],
                 labels=[1=>"GAMMA", 2=>"X", 3=>"M", 4=>"GAMMA"])
    bands = BandStructure(path, [0. 1. 2. 3.; 4. 5. 6. 7.])
    lines = RecipesBase.apply_recipe(Dict{Symbol,Any}(:energy_zero => 1.), bands)
    @test length(lines) == 2 && first(lines).plotattributes[:xticks] == ([0.,1.,2.], ["Γ","X|M","Γ"])
    @test all(line -> isequal(line.args[1], [0.,1.,NaN,1.,2.]), lines)
    @test isequal(last(lines).args[2], [3.,4.,NaN,5.,6.])
    @test path.distance == [0., 1., 1., 2.]
end
