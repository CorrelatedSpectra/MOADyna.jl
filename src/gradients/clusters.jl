"Fixed energy interval and sample indices used for integrating a spectrum."
struct FrozenWindow
    lo::Float64
    hi::Float64
    center::Float64
    members::UnitRange{Int}
end

"""
    SpectralCluster

Integrated spectral weight `moment0` and first moment `moment1` about
the fixed window center, with one matrix entry per transition pair.
"""
struct SpectralCluster
    center::Float64
    moment0::Matrix{Float64}
    moment1::Matrix{Float64}
    width::Float64
    members::UnitRange{Int}
end

# Endpoints receive half of the adjacent interval inside the window.
function _window_weights(ω::AbstractVector, mem::UnitRange{Int})
    a, b = first(mem), last(mem)
    w = zeros(Float64, length(mem))
    a == b && return w                       # single sample ⇒ zero-width trapezoid
    for (k, i) in enumerate(mem)
        lo = i == a ? ω[a] : ω[i - 1]
        hi = i == b ? ω[b] : ω[i + 1]
        w[k] = (hi - lo) / 2
    end
    return w
end

"""
    freeze_windows(model, θ_ref; cluster_tol, pad=0.0)

Group the reference excitation energies `E_f − E0` within `cluster_tol`
of the first energy in each cluster. Extend each end by `pad`. The windows
must be disjoint and each must cover at least two samples for integration.
"""
function freeze_windows(model::XASGradientModel, θ_ref::AbstractVector;
                        cluster_tol::Real, pad::Real = 0.0)
    (cluster_tol > 0 && isfinite(cluster_tol)) || throw(ArgumentError(
        "freeze_windows: cluster_tol must be positive and finite; got $(cluster_tol)."))
    (pad ≥ 0 && isfinite(pad)) || throw(ArgumentError(
        "freeze_windows: pad must be nonnegative and finite; got $(pad)."))
    E0, _ = _xas_ground(model, hamiltonian(model.g_model, θ_ref))
    Hf = hamiltonian(model.f_model, θ_ref)
    _require_explicit_spectrum(Hf)
    εf = eigvals(Hermitian(Matrix(Hf))) .- E0
    ω = model.ω_grid
    windows = FrozenWindow[]
    i = 1
    while i ≤ length(εf)
        j = i
        while j < length(εf) && εf[j + 1] - εf[i] ≤ cluster_tol   # distance from start
            j += 1
        end
        lo, hi = εf[i] - pad, εf[j] + pad
        members = searchsortedfirst(ω, lo):searchsortedlast(ω, hi)
        length(members) >= 2 || throw(ArgumentError(
            "window [$lo, $hi] needs at least two samples, increase pad or refine the grid"))
        center = sum(@view ω[members]) / length(members)
        push!(windows, FrozenWindow(lo, hi, center, members))
        i = j + 1
    end
    for k in 1:length(windows) - 1
        last(windows[k].members) < first(windows[k + 1].members) || throw(ArgumentError(
            "freeze_windows: windows $(k) and $(k + 1) share ω-grid points " *
            "($(windows[k].members) ∩ $(windows[k + 1].members) ≠ ∅); reduce pad or " *
            "raise cluster_tol so the windows are disjoint."))
    end
    return windows
end

function _window_moments(S::AbstractArray{<:Real,3}, win::FrozenWindow, ω::AbstractVector)
    nA, nB = size(S, 1), size(S, 2)
    m0 = zeros(Float64, nA, nB)
    m1 = zeros(Float64, nA, nB)
    w = _window_weights(ω, win.members)
    for (k, i) in enumerate(win.members)
        m0 .+= w[k] .* @view S[:, :, i]
        m1 .+= (w[k] * (ω[i] - win.center)) .* @view S[:, :, i]
    end
    return m0, m1
end

"""
    spectral_clusters(model, θ, windows)

Integrate the intensity and its first moment over fixed windows with
trapezoidal weights.
"""
function spectral_clusters(model::XASGradientModel, θ::AbstractVector,
                           windows::Vector{FrozenWindow})
    S = spectrum(model, θ)
    ω = model.ω_grid
    return [begin
                m0, m1 = _window_moments(S, win, ω)
                SpectralCluster(win.center, m0, m1, win.hi - win.lo, win.members)
            end for win in windows]
end

"""
    spectral_clusters_jvp(model, θ, θ̇, windows)

Return derivatives of both moments along `θ̇` at fixed window membership.
"""
function spectral_clusters_jvp(model::XASGradientModel, θ::AbstractVector,
                               θ̇::AbstractVector, windows::Vector{FrozenWindow})
    _, dS = spectrum_and_jvp(model, θ, θ̇)
    ω = model.ω_grid
    return [begin
                d0, d1 = _window_moments(dS, win, ω)
                (dmoment0 = d0, dmoment1 = d1)
            end for win in windows]
end
