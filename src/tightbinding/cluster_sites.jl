"""
    cluster_sites(lattice, positions; centres, neighbors=1:size(positions,2),
                  radius, atol=1e-10)

Select sites around one or more centres in a periodic structure. Columns of
`lattice` are direct lattice vectors and columns of `positions` are Cartesian
site positions, both in Å. Positions need not be wrapped into the home cell.

Each entry in `centres` is a site index in the reference cell, or an explicit
`(cell, site)` pair. `neighbors` lists reference-cell site indices whose
periodic images may be added. Include an image when its distance to any centre
is at most `radius + atol`; both distances are in Å. The search includes all
images within that distance, including for nonorthogonal lattices.

Return ordered `(cell, site)` pairs: distinct centres first in their supplied
order, then the remaining images sorted by cell and site. Centres are always
included, even when absent from `neighbors`. Shared neighbors appear once.
Site indices retain their meaning in the supplied `positions`; for atomic
positions use [`cluster_orbitals`](@ref) to map atoms to Wannier orbitals.

# Example
```julia
sites = cluster_sites(lattice, atoms; centres=[1, 2], neighbors=3:9, radius=2.5)
```
"""
function cluster_sites(lattice::AbstractMatrix, positions::AbstractMatrix;
                       centres, neighbors=1:size(positions, 2), radius::Real,
                       atol::Real=1e-10)
    D, n = size(positions)
    D > 0 || throw(ArgumentError("positions must have at least one coordinate"))
    A = _geometry_matrix(lattice, (D, D), "lattice")
    x = _geometry_matrix(positions, (D, n), "positions")
    rank(A) == D || throw(ArgumentError("lattice vectors must be independent"))
    isfinite(radius) && radius >= 0 && isfinite(atol) && atol >= 0 ||
        throw(ArgumentError("radius and atol must be finite and nonnegative"))
    distance = Float64(radius + atol)
    isfinite(distance) || throw(ArgumentError("radius + atol must be finite"))
    inverse = inv(A)
    bounds = distance .* [norm(row) for row in eachrow(inverse)]

    selected = Tuple{NTuple{D,Int},Int}[]
    for centre in centres
        cell, site = centre isa Integer ? (ntuple(_ -> 0, D), centre) : centre
        site isa Integer && 1 <= site <= n ||
            throw(ArgumentError("centre site index must lie in 1:$n"))
        push!(selected, (_cell_tuple(cell, Val(D)), Int(site)))
    end
    unique!(selected)
    isempty(selected) && throw(ArgumentError("supply at least one centre"))
    candidates = unique(collect(neighbors))
    all(i -> i isa Integer && 1 <= i <= n, candidates) ||
        throw(ArgumentError("neighbor site indices must lie in 1:$n"))
    images = Set{Tuple{NTuple{D,Int},Int}}()
    for (central_cell, central_site) in selected, site in candidates
        displacement = x[:, central_site] + A*collect(central_cell) - x[:, site]
        midpoint = inverse * displacement
        # Cauchy–Schwarz bounds every integer image inside the Cartesian sphere.
        # Round outward so the distance check decides inclusion at boundaries.
        ranges = ntuple(i -> floor(Int, midpoint[i]-bounds[i]):
                             ceil(Int, midpoint[i]+bounds[i]), D)
        for cell in Iterators.product(ranges...)
            norm(A*collect(cell) - displacement) <= distance && push!(images, (cell, site))
        end
    end
    setdiff!(images, selected)
    append!(selected, sort!(collect(images)))
    return selected
end

"""
    cluster_orbitals(model, sites, orbital_atoms; positions, atol=1e-8)

Map the `(cell, atom)` pairs from [`cluster_sites`](@ref) to ordered
`(cell, orbital)` pairs for [`finite_cluster`](@ref). The integer
`orbital_atoms[i]` assigns Wannier orbital `i` to an atom in the reference
cell. Orbitals on each atom retain their order in the model.

Columns of `positions` are Cartesian atom positions in Å, defaulting to
`model.metadata[:atoms].positions`. Each Wannier centre is shifted to
its nearest periodic image relative to its assigned atom. Two images
whose distances tie within `atol` Å make the assignment ambiguous.
"""
function cluster_orbitals(model::TightBindingModel{D}, sites, orbital_atoms;
                          positions=nothing, atol::Real=1e-8) where {D}
    model.lattice === nothing && throw(ArgumentError("cluster_orbitals requires a lattice"))
    model.centres === nothing && throw(ArgumentError("cluster_orbitals requires Wannier centres"))
    if positions === nothing
        atoms = get(model.metadata, :atoms, nothing)
        hasproperty(atoms, :positions) || throw(ArgumentError("supply Cartesian atom positions in Å"))
        positions = atoms.positions
    end
    isfinite(atol) && atol >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
    positions isa AbstractMatrix || throw(ArgumentError("supply Cartesian atom positions as columns"))
    n = size(positions, 2)
    x = _geometry_matrix(positions, (D, n), "positions")
    length(orbital_atoms) == size(model, 1) ||
        throw(DimensionMismatch("supply one atom index per orbital"))
    A = SMatrix{D,D,Float64}(model.lattice)
    geometry = _image_geometry(A)
    by_atom = [Tuple{NTuple{D,Int},Int}[] for _ in 1:n]
    for (i, atom) in enumerate(orbital_atoms)
        atom isa Integer && 1 <= atom <= n || throw(ArgumentError("invalid atom for orbital $i"))
        d = A * SVector{D}(model.centres[:, i]) - SVector{D}(x[:, atom])
        images = _nearest_images(<=, d, geometry, atol)
        length(images) == 1 || throw(ArgumentError("ambiguous periodic image of orbital $i on atom $atom"))
        push!(by_atom[atom], (only(images), i))
    end
    result = Tuple{NTuple{D,Int},Int}[]
    for (cell, atom) in sites
        atom isa Integer && 1 <= atom <= n || throw(ArgumentError("invalid cluster atom $atom"))
        R = _cell_tuple(cell, Val(D))
        for (shift, i) in by_atom[atom]
            push!(result, (R .+ shift, i))
        end
    end
    return result
end

"""
    finite_cluster(model, sites, orbital_atoms; kwargs...)

Construct an open cluster from selected atom images and an orbital-to-atom
assignment. Keywords are forwarded to [`cluster_orbitals`](@ref).
"""
finite_cluster(model::TightBindingModel, sites, orbital_atoms; kwargs...) =
    finite_cluster(model, cluster_orbitals(model, sites, orbital_atoms; kwargs...))
