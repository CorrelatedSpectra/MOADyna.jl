module MOADynaOptimExt

using MOADyna
using Optim
const G = MOADyna.Gradients

function G.fit_spectrum(model::G.XASGradientModel, target::AbstractArray,
                        θ0::AbstractVector; optimizer=Optim.LBFGS(),
                        options::Optim.Options=Optim.Options(), loss_weights=nothing)
    shape = (length(model.A), length(model.B), length(model.ω_grid))
    size(target) == shape || throw(DimensionMismatch("expected target shape $shape"))
    eltype(target) <: Real && all(isfinite, target) ||
        throw(ArgumentError("target must be real and finite"))
    if loss_weights !== nothing
        size(loss_weights) == shape && eltype(loss_weights) <: Real &&
            all(w -> isfinite(w) && w >= 0, loss_weights) ||
            throw(ArgumentError("loss_weights must be finite, real, nonnegative and have shape $shape"))
    end
    w = loss_weights === nothing ? nothing : Float64.(loss_weights)
    function fg!(_F, grad, θ)
        if grad === nothing
            S = G.spectrum(model, θ)
        else
            S, pull = G.spectrum_with_pullback(model, θ)
        end
        residual = S .- target
        weighted = w === nothing ? residual : w .* residual
        if grad !== nothing
            grad .= pull(w === nothing ? residual : w .* weighted)
        end
        return 0.5 * sum(abs2, weighted)
    end

    result = Optim.optimize(Optim.only_fg!(fg!), collect(Float64, θ0), optimizer, options)
    return (θ=Optim.minimizer(result), loss=Optim.minimum(result), result=result)
end

end # module MOADynaOptimExt
