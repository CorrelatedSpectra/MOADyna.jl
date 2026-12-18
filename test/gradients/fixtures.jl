using Test, MOADyna, LinearAlgebra, SparseArrays
const G = MOADyna.Gradients

# A complex, gapped initial sector and a larger final sector with unequal channel counts.
function _gradient_fixture()
    names = [:a, :b]
    Dg = Matrix{ComplexF64}(Diagonal([0, 1, 2.5, 4]))
    C1g = ComplexF64[0 1 0.5 0; 1 0 0 0.2; 0.5 0 0 0; 0 0.2 0 0]
    C2g = ComplexF64[0 0 0 0.3im; 0 0 0.1im 0; 0 -0.1im 0 0; -0.3im 0 0 0]
    g_model = G.AffineModel([Dg, C1g, C2g],
                            G.AffineMap([1.0, 0, 0], [0.0 0; 1 0; 0 1]), names)
    Df  = Matrix{ComplexF64}(Diagonal([0.0, 1, 2, 3, 4, 5]))
    C1f = zeros(ComplexF64, 6, 6)
    C1f[1, 2] = 0.7
    C1f[2, 1] = 0.7
    C1f[3, 5] = 0.4
    C1f[5, 3] = 0.4
    C1f[1, 4] = 0.2
    C1f[4, 1] = 0.2
    C2f = zeros(ComplexF64, 6, 6)
    C2f[1, 3] = 0.5im
    C2f[3, 1] = -0.5im
    C2f[2, 4] = 0.3im
    C2f[4, 2] = -0.3im
    f_model = G.AffineModel([Df, C1f, C2f],
                            G.AffineMap([1.0, 0, 0], [0.0 0; 1 0; 0 1]), names)
    M0  = ComplexF64[1 0 0 0; 0.3 1 0 0; 0 0.2 1 0; 0 0 0.5 1; 0.1im 0 0 0.2; 0 0.4 0 0]
    Emb = Matrix(qr(M0).Q)[:, 1:4]
    A1 = ComplexF64[0 1 0 0 0 0; 0 0 0.5im 0 0 0; 0 0 0 1 0 0; 0 0 0 0 0 0; 0 0 0 0.3 0 0; 0 0 0 0 0 0]
    A2 = ComplexF64[0 0 0 0 0 0; 1 0 0 0 0 0; 0 0.2im 0 0 0 0; 0 0 1 0 0 0; 0 0 0 0 0 0; 0 0 0 0 0.5 0]
    B1 = ComplexF64[0 0 1 0 0 0; 0 0 0 0 1 0; 0 0 0 0 0 0; 0.4im 0 0 0 0 0; 0 0 0 0 0 0; 0 0 0 0 0 0]
    ω_grid = [-1.0, 0.5, 2.0, 4.5]
    model = G.XASGradientModel(g_model, f_model, (A1, A2), (B1,), Emb, ω_grid; Γ = 0.4)
    return model, [0.3, 0.2]
end

_directions(θ) = eachcol(Matrix{Float64}(I, length(θ), length(θ)))
_central(f, θ, v; δ=1e-5) = (f(θ + δ*v) - f(θ - δ*v)) / (2δ)
