using Test
using MOADyna

@testset "Number and spin on shells and orbitals" begin
    m = ShellModel(:Ni_2p, :Ni_3d, :L_3d)
    p, d, l = m.shells
    ops = (n, Sz, Splus)

    @test all(op(m) == op(m, p) + op(m, d) + op(m, l) for op in ops)
    @test all(op(m, p, d) == op(m, p) + op(m, d) for op in ops)
    @test all(ops) do op
        ms = op === n ? [-2, 0, 2] : [-1, 0, 1]
        op(m, d => ms) == sum(op(m, d => mv) for mv in ms)
    end
    @test map(op -> length(op(m, d)), ops) == (10, 10, 5)
    @test map(op -> length(op(m, d => 0)), ops) == (2, 2, 1)
    @test length(n(m, d => [-1, 1])) == 4
    @test iszero(sum(t.coefficient for t in Sz(m, d)))
    @test all(op(m, d)' == op(m, d) for op in (n, Sz, Sx, Sy, Ssqr))
    @test all(op(m, d => 0)' == op(m, d => 0) for op in (n, Sz))

    @test all(((), (d,), (d => 0,))) do args
        Sminus(m, args...) == Splus(m, args...)'
    end
    sp, sm = Splus(m, d), Sminus(m, d)
    @test Sx(m, d) == (1//2) * (sp + sm)
    @test Sy(m, d) == (-im/2) * (sp - sm)
    @test all(((), (d,), (d => 0,))) do args
        sx, sy, sz = Sx(m, args...), Sy(m, args...), Sz(m, args...)
        Ssqr(m, args...) == sx*sx + sy*sy + sz*sz
    end

    for op in (n, Sz, Splus, Sminus, Sx, Sy, Ssqr)
        @test_throws KeyError op(m, :Cu_3d)
        @test_throws ArgumentError op(m, d => 3)
    end
    @test_throws KeyError n(m, :Cu_3d => 0)
    @test_throws KeyError Sz(m, :Cu_3d => 0)
    @test_throws ArgumentError Sz(m, d => -3)
end
