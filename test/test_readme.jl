# Execute only self-contained Julia examples beginning with `using MOADyna`.
using Test

function _readme_runnable_blocks(readme)
    normalized = replace(readme, "\r\n" => "\n")
    blocks = [m.captures[1] for m in eachmatch(r"```julia\n(.*?)```"s, normalized)]
    return filter(b -> startswith(strip(b), "using MOADyna"), blocks)
end

@testset "README" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    runnable = _readme_runnable_blocks(readme)

    @test length(runnable) == 2   # quick-start + NiO L2,3 XAS

    for (i, code) in enumerate(runnable)
        @testset "block $i runs" begin
            sandbox = Module(Symbol("READMEBlock", i))
            @test (Base.include_string(sandbox, code); true)
        end
    end
end
