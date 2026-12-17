function _resolve_pair(primary, alias; default, name::AbstractString)
    primary !== nothing && alias !== nothing &&
        throw(ArgumentError("specify $name only once"))
    return primary !== nothing ? primary : alias !== nothing ? alias : default
end

function _linewidth(primary, alias, default, name)
    width = _resolve_pair(primary, alias; default, name)
    width isa Real || throw(ArgumentError("supply a real width for $name"))
    value = Float64(width)
    isfinite(value) && value >= 0 || throw(ArgumentError("$name must be finite and nonnegative"))
    return value
end

function _frequency_grid(primary, alias, name; auto=true)
    grid = _resolve_pair(primary, alias; default=:auto, name)
    auto && grid === :auto && return grid
    grid isa AbstractVector{<:Real} && !isempty(grid) && all(isfinite, grid) ||
        throw(ArgumentError("supply a nonempty vector of finite frequencies for $name"))
    return grid
end

function _lanczos_options(krylovdim, reorth, tol, threaded)
    _validate_threading(threaded)
    return (; krylovdim=something(krylovdim, DEFAULTS.krylovdim),
            reorth=something(reorth, DEFAULTS.reorth), tol=something(tol, DEFAULTS.tol), threaded)
end
