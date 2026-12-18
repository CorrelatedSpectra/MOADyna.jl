module MOADynaPlotsExt

using MOADyna: SpectraTensor, BandStructure
using MOADyna.Spectroscopy: polarise
using RecipesBase

function _line_data(spec, fn, polarisation)
    data = spec.tensor
    if fn === :xas && ndims(data) == 3
        polarisation isa AbstractVector && return polarise(spec, polarisation)
        polarisation === :isotropic ||
            throw(ArgumentError("use :isotropic or a polarisation vector for XAS"))
        return [-sum(i -> imag(M[i,i]), axes(M, 1)) for M in eachslice(data; dims=3)]
    end
    polarisation === :isotropic || throw(ArgumentError("polarisation requires a tensor XAS or RIXS result"))
    if fn in (:optical_conductivity, :dynamical_structure_factor, :kubo_response)
        values = fn === :kubo_response ? -imag.(data) : data
        # Each pair of operators gives a separate line, including cross channels.
        return ndims(values) == 1 ? values : permutedims(reshape(values, :, length(spec.ω_grid)))
    end
    fn in (:xas, :fluorescence_yield) || throw(ArgumentError("unsupported spectrum $fn"))
    ndims(data) == 1 || throw(ArgumentError("select a single initial state before plotting"))
    return polarise(spec)
end

@recipe function f(spec::SpectraTensor)
    fn = spec.metadata[:function]
    get(spec.metadata, :ψ_is_list_input, false) &&
        throw(ArgumentError("select a single initial state before plotting"))
    polarisation = pop!(plotattributes, :polarisation, :isotropic)
    if spec.ω_grid isa Tuple
        ω_in, ω_out = spec.ω_grid
        if polarisation isa Tuple && length(polarisation) == 2
            intensity = polarise(spec, polarisation...)
        elseif polarisation === :isotropic && ndims(spec.tensor) == 2
            intensity = polarise(spec)
        else
            throw(ArgumentError("supply (ε_in, ε_out) for polarisation-resolved RIXS"))
        end
        seriestype := :heatmap
        xlabel --> "ω_in (eV)"
        ylabel --> "Energy loss (eV)"
        colorbar_title --> "Intensity (arb. u.)"
        collect(ω_in), collect(ω_out), permutedims(intensity)
    else
        intensity = _line_data(spec, fn, polarisation)
        xlabel --> (fn === :fluorescence_yield ? "ω_in (eV)" : "ω (eV)")
        ylabel --> (fn === :fluorescence_yield ? "Fluorescence yield (arb. u.)" :
                    fn === :optical_conductivity ? "Re σ(ω)" :
                    fn === :dynamical_structure_factor ? "S(q, ω)" :
                    fn === :kubo_response ? "−Im χ(ω)" : "Intensity (arb. u.)")
        legend --> false
        collect(spec.ω_grid), intensity
    end
end

@recipe function f(bands::BandStructure)
    energy_zero = pop!(plotattributes, :energy_zero, 0.0)
    isfinite(energy_zero) || throw(ArgumentError("energy_zero must be finite"))
    path = bands.path
    xlabel --> "k path (Å⁻¹)"
    ylabel --> (iszero(energy_zero) ? "Energy (eV)" : "E − E₀ (eV)")
    linewidth --> 1.5
    seriescolor --> :steelblue
    label --> ""
    if !isempty(path.labels)
        positions, names = Float64[], String[]
        for (i, name) in sort(path.labels; by=first)
            name = uppercase(name) == "GAMMA" ? "Γ" : name
            x = path.distance[i]
            if !isempty(positions) && x == last(positions)
                name in split(last(names), '|') || (names[end] *= "|" * name)
            else
                push!(positions, x)
                push!(names, name)
            end
        end
        xticks --> (positions, names)
    end
    # Insert one NaN at the start of each disconnected path section.
    x = copy(path.distance)
    for j in reverse(path.breaks)
        insert!(x, j, NaN)
    end
    for b in axes(bands.energies, 1)
        y = bands.energies[b, :] .- energy_zero
        for j in reverse(path.breaks)
            insert!(y, j, NaN)
        end
        @series begin
            primary := b == 1
            x, y
        end
    end
    nothing
end

end # module MOADynaPlotsExt
