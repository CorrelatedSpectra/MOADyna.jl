const _EIGENSYSTEM_IO_VERSION = "1"

"""
    save_eigensystem(file::AbstractString, sys; basis_id=nothing)

Save `sys.values` and the columns of `sys.vectors` in HDF5, preserving
single or double precision and real or complex vectors. Optionally
store a basis identifier or a string label. Use [`load_eigensystem`](@ref)
to read the eigenpairs.
"""
function save_eigensystem(file::AbstractString, sys; basis_id=nothing)
    values, vectors = sys.values, sys.vectors
    T = eltype(vectors)
    eltype(values) <: Union{Float32,Float64} && T <: Union{Float32,Float64,ComplexF32,ComplexF64} ||
        throw(ArgumentError("expected single- or double-precision eigenpairs with real eigenvalues"))
    values isa AbstractVector && vectors isa AbstractMatrix && length(values) == size(vectors, 2) ||
        throw(DimensionMismatch("expected one eigenvalue per eigenvector column"))
    HDF5.h5open(file, "w") do f
        attrs = HDF5.attributes(f)
        attrs["version"] = _EIGENSYSTEM_IO_VERSION
        attrs["eltype"] = string(T)
        f["values"] = collect(values)
        f["vectors"] = collect(vectors)
        basis_id === nothing || (f["basis_id"] = basis_id)
    end
    return file
end

"""
    load_eigensystem(file::AbstractString)

Return `(; values, vectors, basis_id)` from a file written by
[`save_eigensystem`](@ref). A missing identifier gives `nothing`.
Legacy files without an `eltype` attribute use `Float64` energies
and `ComplexF64` vectors.
"""
function load_eigensystem(file::AbstractString)
    HDF5.h5open(file, "r") do f
        attrs = HDF5.attributes(f)
        version = read(attrs["version"])
        version == _EIGENSYSTEM_IO_VERSION || throw(ArgumentError(
            "unrecognized eigensystem version $(repr(version)), expected $(repr(_EIGENSYSTEM_IO_VERSION))"))
        values, vectors = read(f["values"]), read(f["vectors"])
        if haskey(attrs, "eltype")
            read(attrs["eltype"]) == string(eltype(vectors)) ||
                throw(ArgumentError("eigenvector type disagrees with the stored eltype"))
        else
            values = convert(Vector{Float64}, values)
            vectors = convert(Matrix{ComplexF64}, vectors)
        end
        basis_id = haskey(f, "basis_id") ? read(f["basis_id"]) : nothing
        return (; values, vectors, basis_id)
    end
end
