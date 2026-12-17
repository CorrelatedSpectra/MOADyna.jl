"""Round the positive target spacing down to a multiple of 1, 2 or 5 per decade."""
function pretty_step(target::Real)
    isfinite(target) && target > 0 || throw(ArgumentError("target must be finite and positive"))
    e    = floor(log10(target))
    mant = target / 10.0^e        # ∈ [1, 10), modulo FP drift at boundaries
    # Roundoff near 2 or 5 can otherwise select the next smaller spacing.
    pmant = mant < prevfloat(2.0) ? 1.0 : mant < prevfloat(5.0) ? 2.0 : 5.0
    return round(pmant * 10.0^e; sigdigits = 1)
end

"""
    auto_grid(e_min::Real, e_max::Real, Γ_axis::Real;
              padding::Real = DEFAULTS.auto_range_padding,
              density::Real = DEFAULTS.auto_range_density) -> AbstractRange

Cover the excitation window with at least `density` samples per
Lorentzian full width. Pad both ends by `padding * Γ_axis` and
round them outward to multiples of the chosen spacing.
"""
function auto_grid(e_min::Real, e_max::Real, Γ_axis::Real;
                   padding::Real = DEFAULTS.auto_range_padding,
                   density::Real = DEFAULTS.auto_range_density)
    isfinite(Γ_axis) && Γ_axis > 0 ||
        throw(ArgumentError("auto_grid: Γ_axis must be > 0; got $Γ_axis"))
    isfinite(density) && density > 0 ||
        throw(ArgumentError("auto_grid: density must be > 0; got $density"))
    isfinite(padding) && padding ≥ 0 ||
        throw(ArgumentError("auto_grid: padding must be ≥ 0; got $padding"))
    e_min ≤ e_max ||
        throw(ArgumentError("auto_grid: e_min ($e_min) must be ≤ e_max ($e_max)"))

    target_step = Γ_axis / density
    step        = pretty_step(target_step)

    ω_min = floor((e_min - padding * Γ_axis) / step) * step
    ω_max = ceil((e_max + padding * Γ_axis) / step) * step
    n_points = round(Int, (ω_max - ω_min) / step) + 1
    return range(ω_min, ω_max; length = n_points)
end
