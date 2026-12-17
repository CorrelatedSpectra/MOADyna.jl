const _IO_FORMAT_VERSION = 2

"""
    save_spectra(result, filename; format=:auto)

Write a spectrum as text (`.txt` or `.dat`) or HDF5 (`.h5` or `.hdf5`).
Text stores one row per frequency, with adjacent real and imaginary
columns for complex data. Use HDF5 for RIXS maps and for retaining
Lanczos chunks for later re-broadening.
"""
function save_spectra(result::SpectraTensor, filename::AbstractString;
                      format::Symbol = :auto)
    fmt = format === :auto ? _detect_format(filename) : format
    if fmt === :txt
        return _save_spectra_txt(result, filename)
    elseif fmt === :h5
        return _save_spectra_h5(result, filename)
    else
        throw(ArgumentError("save_spectra: unknown format :$fmt; expected :txt or :h5"))
    end
end

"""
    load_spectra(filename; format=:auto)

Read a spectrum written by [`save_spectra`](@ref). Text restores the grid,
tensor and basic metadata. HDF5 also restores retained Lanczos data.
"""
function load_spectra(filename::AbstractString; format::Symbol = :auto)
    fmt = format === :auto ? _detect_format(filename) : format
    if fmt === :txt
        return _load_spectra_txt(filename)
    elseif fmt === :h5
        return _load_spectra_h5(filename)
    else
        throw(ArgumentError("load_spectra: unknown format :$fmt; expected :txt or :h5"))
    end
end

function _detect_format(filename::AbstractString)
    ext = lowercase(splitext(filename)[2])
    ext in (".txt", ".dat")          && return :txt
    ext in (".h5",  ".hdf5", ".jld") && return :h5
    throw(ArgumentError("save/load_spectra: cannot infer format from extension '$ext'; pass `format = :txt` or `:h5`"))
end

function _save_spectra_txt(result::SpectraTensor, filename::AbstractString)
    grid = result.ω_grid
    grid isa AbstractVector{<:Real} || throw(ArgumentError("use HDF5 to save a RIXS map"))
    tensor, md = result.tensor, result.metadata
    size(tensor, ndims(tensor)) == length(grid) ||
        throw(DimensionMismatch("frequency grid and tensor length disagree"))
    data = reshape(tensor, :, length(grid))
    is_complex = eltype(tensor) <: Complex
    open(filename, "w") do io
        println(io, "# MOADyna.Spectroscopy output")
        println(io, "# Created: ", Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"))
        println(io, "# MOADyna version: ", Base.pkgversion(@__MODULE__))
        println(io, "# Format version: ", _IO_FORMAT_VERSION, " (txt)")
        println(io, "# Function: ", md[:function])
        println(io, "# Tensor shape: ", size(tensor), ", eltype = ", eltype(tensor))
        println(io, "# Ground state: E_g = ", result.Eg, " eV")
        println(io, "# Block size: ", result.block_size)
        haskey(md, :Γ) && println(io, "# Broadening: Γ = ", md[:Γ], " eV (FWHM Lorentzian)")
        haskey(md, :converged) && println(io, "# Converged: ", md[:converged])
        for (key, val) in md
            key in (:function, :Γ, :Eg, :converged) && continue
            println(io, "# meta ", key, ": ", val)
        end
        println(io, "# Columns: ω (eV), ", is_complex ? "Re/Im pairs" : "values",
                " in column-major tensor order")
        for (ω, column) in zip(grid, eachcol(data))
            @printf(io, "%.17g", ω)
            for x in column
                @printf(io, "  %.17g", real(x))
                is_complex && @printf(io, "  %.17g", imag(x))
            end
            println(io)
        end
    end
    return filename
end

function _load_spectra_txt(filename::AbstractString)
    md = Dict{Symbol,Any}()
    rows = Vector{Float64}[]
    for line in eachline(filename)
        isempty(strip(line)) && continue
        if startswith(line, "#")
            _parse_header_line!(line, md)
        else
            push!(rows, parse.(Float64, split(line)))
        end
    end
    isempty(rows) && throw(ArgumentError("no spectrum data in $filename"))
    ncols = length(first(rows))
    !haskey(md, :tensor_shape) && !(ncols in (2, 3)) &&
        throw(ArgumentError("supply a tensor shape for multichannel data"))
    shape = Tuple(pop!(md, :tensor_shape, (length(rows),)))
    !isempty(shape) && all(>(0), shape) && last(shape) == length(rows) ||
        throw(ArgumentError("row count does not match tensor shape $shape"))
    kind = pop!(md, :tensor_eltype, ncols == 2 ? "Float64" : "ComplexF64")
    is_complex = occursin("Complex", kind)
    width = 1 + (is_complex ? 2 : 1) * prod(shape[1:end-1])
    all(row -> length(row) == width, rows) ||
        throw(ArgumentError("expected $width columns in every spectrum row"))
    grid = first.(rows)
    tensor = Array{is_complex ? ComplexF64 : Float64}(undef, shape)
    for (row, column) in zip(rows, eachcol(reshape(tensor, :, length(grid))))
        for j in eachindex(column)
            column[j] = is_complex ? complex(row[2j], row[2j+1]) : row[j+1]
        end
    end
    md[:function] = Symbol(get(md, :function, :unknown))
    md[:loaded_from] = filename
    return SpectraTensor{eltype(tensor),Float64,ndims(tensor),typeof(grid)}(
        tensor, nothing, grid, get(md, :Eg, 0.0), get(md, :block_size, 1), md)
end

function _parse_header_line!(line::AbstractString, meta::Dict{Symbol,Any})
    body = strip(replace(line, r"^#\s*" => ""))
    isempty(body) && return
    parts = split(body, ":"; limit = 2)
    length(parts) == 2 || return
    key, val = strip(parts[1]), strip(parts[2])
    if key == "MOADyna version"
        meta[:moad_version] = val
    elseif key == "Created"
        meta[:created] = val
    elseif key == "Function"
        meta[:function] = val
    elseif key == "Ground state"
        m = match(r"E_g\s*=\s*([\-+0-9.eE]+)", val)
        m === nothing || (meta[:Eg] = parse(Float64, m.captures[1]))
    elseif key == "Broadening"
        m = match(r"=\s*([\-+0-9.eE]+)", val)
        m === nothing || (meta[:Γ] = parse(Float64, m.captures[1]))
    elseif key == "Tensor shape"
        sm = match(r"\(([^)]+)\)", val)
        if sm !== nothing
            parts  = strip.(split(sm.captures[1], ","))
            parts  = filter(!isempty, parts)        # drop trailing-comma empties
            shape  = parse.(Int, parts)
            meta[:tensor_shape] = shape
        end
        em = match(r"eltype\s*=\s*(\S+)", val)
        em === nothing || (meta[:tensor_eltype] = em.captures[1])
    elseif key == "Block size"
        meta[:block_size] = parse(Int, val)
    elseif key == "Converged"
        meta[:converged] = lowercase(val) in ("true", "yes")
    elseif startswith(key, "meta ") && val in ("true", "false")
        meta[Symbol(key[6:end])] = parse(Bool, val)
    elseif key in ("meta n_T", "meta n_ψ")
        meta[Symbol(key[6:end])] = parse(Int, val)
    end
    return
end

function _h5_save_grid(g, name, grid)
    if grid isa AbstractRange
        g[name * "_first"] = first(grid)
        g[name * "_last"] = last(grid)
        g[name * "_npts"] = length(grid)
    else
        g[name] = collect(grid)
    end
end

function _h5_load_grid(g, name)
    haskey(g, name) && return read(g[name])
    return range(read(g[name * "_first"]), read(g[name * "_last"]);
                 length=read(g[name * "_npts"]))
end

function _save_spectra_h5(result::SpectraTensor{S,T}, filename::AbstractString) where {S,T}
    HDF5.h5open(filename, "w") do f
        HDF5.attributes(f)["format_version"] = _IO_FORMAT_VERSION
        HDF5.attributes(f)["moad_version"] = string(Base.pkgversion(@__MODULE__))
        HDF5.attributes(f)["precision"] = string(T)
        f["tensor"] = result.tensor
        grids = HDF5.create_group(f, "grids")
        if result.ω_grid isa Tuple
            _h5_save_grid(grids, "ω_in", first(result.ω_grid))
            _h5_save_grid(grids, "ω_out", last(result.ω_grid))
        else
            _h5_save_grid(grids, "ω", result.ω_grid)
        end
        f["Eg"]         = result.Eg
        f["block_size"] = result.block_size

        if result.chunks !== nothing
            cg = HDF5.create_group(f, "chunks")
            for (n, chunk) in enumerate(result.chunks)
                g = HDF5.create_group(cg, string(n))
                g["raw_block_size"] = chunk.raw_block_size
                g["ψ_index"]        = chunk.ψ_index
                g["ω_in_index"]     = chunk.ω_in_index
                g["n_iter"]         = chunk.n_iter
                g["converged"]      = chunk.converged
                g["R"] = chunk.R
                _h5_save_block_list(g, "α", chunk.α)
                _h5_save_block_list(g, "β", chunk.β)
            end
        end

        mg = HDF5.create_group(f, "metadata")
        for (k, v) in result.metadata
            payload, tag = _h5_meta_pair(v)
            mg[string(k)] = payload
            HDF5.attributes(mg[string(k)])["__type"] = tag
        end
    end
    return filename
end

# Deflation can change both dimensions of a coupling block.
function _h5_save_block_list(g, name, blocks::Vector{Matrix{T}}) where {T}
    bg = HDF5.create_group(g, name)
    sizes = Matrix{Int}(undef, 2, length(blocks))
    data = Vector{T}(undef, sum(length, blocks; init=0))
    offset = 1
    for (i, block) in enumerate(blocks)
        sizes[1, i], sizes[2, i] = size(block)
        copyto!(data, offset, block, 1, length(block))
        offset += length(block)
    end
    bg["block_sizes"] = sizes
    bg["data"] = data
end

function _h5_load_block_list(g)
    if !haskey(g, "block_sizes")
        # Legacy files stored each block in a separate group.
        blocks = Matrix{ComplexF64}[]
        for i in 1:read(g["count"])
            block = g[string(i)]
            push!(blocks, complex.(read(block["real"]), read(block["imag"])))
        end
        return blocks
    end
    sizes, data = read(g["block_sizes"]), read(g["data"])
    blocks = Vector{Matrix{eltype(data)}}(undef, size(sizes, 2))
    offset = 1
    for (i, dims) in enumerate(eachcol(sizes))
        m, n = dims
        blocks[i] = reshape(data[offset:offset+m*n-1], m, n)
        offset += m*n
    end
    return blocks
end

_h5_meta_pair(v::Bool)            = (v, "Bool")
_h5_meta_pair(v::Integer)         = (v, "Int")
_h5_meta_pair(v::AbstractFloat)   = (Float64(v), "Float64")
_h5_meta_pair(v::AbstractString)  = (String(v), "String")
_h5_meta_pair(v::Symbol)          = (string(v), "Symbol")
_h5_meta_pair(v::Nothing)         = ("nothing", "Nothing")
_h5_meta_pair(v::Tuple{Vararg{Real}}) = (collect(v), "Tuple")
_h5_meta_pair(v::Vector{NTuple{2,Float64}}) = (stack(v), "Pairs")
_h5_meta_pair(v::AbstractVector{<:Number}) = (collect(v), "Vector")
_h5_meta_pair(v) = (string(v), "Repr")

function _h5_load_meta(d)
    val = read(d)
    haskey(HDF5.attributes(d), "__type") || return val
    type_tag = read(HDF5.attributes(d)["__type"])
    if type_tag == "Symbol"
        return Symbol(val)
    elseif type_tag == "Bool"
        return Bool(val)
    elseif type_tag == "Nothing"
        return nothing
    elseif type_tag == "Tuple"
        return Tuple(val)
    elseif type_tag == "Pairs"
        return Tuple.(eachcol(val))
    else
        return val
    end
end

function _load_spectra_h5(filename::AbstractString)
    HDF5.h5open(filename, "r") do f
        format_version = read(HDF5.attributes(f)["format_version"])
        format_version in (1, _IO_FORMAT_VERSION) ||
            throw(ArgumentError("unsupported spectrum format $format_version"))
        T = haskey(HDF5.attributes(f), "precision") &&
            read(HDF5.attributes(f)["precision"]) == "Float32" ? Float32 : Float64
        tensor = read(f["tensor"])
        grids = f["grids"]
        ω_grid = if haskey(grids, "ω_in") || haskey(grids, "ω_in_first")
            (_h5_load_grid(grids, "ω_in"), _h5_load_grid(grids, "ω_out"))
        else
            _h5_load_grid(grids, "ω")
        end
        Eg         = read(f["Eg"])
        block_size = read(f["block_size"])

        chunks = if HDF5.haskey(f, "chunks")
            cs = LanczosChunk{Complex{T}}[]
            cg = f["chunks"]
            for k in 1:length(cg)
                g = cg[string(k)]
                R = haskey(g, "R") ? read(g["R"]) : complex.(read(g["R_real"]), read(g["R_imag"]))
                α = _h5_load_block_list(g["α"])
                β = _h5_load_block_list(g["β"])
                push!(cs, LanczosChunk(
                    α, β, R,
                    read(g["raw_block_size"]),
                    read(g["ψ_index"]),
                    read(g["ω_in_index"]),
                    read(g["n_iter"]),
                    read(g["converged"])))
            end
            cs
        else
            nothing
        end

        meta = Dict{Symbol,Any}()
        if HDF5.haskey(f, "metadata")
            mg = f["metadata"]
            for k in keys(mg)
                meta[Symbol(k)] = _h5_load_meta(mg[k])
            end
        end
        meta[:loaded_from] = filename

        F = typeof(ω_grid)
        N = ndims(tensor)
        return SpectraTensor{eltype(tensor), T, N, F}(
            tensor, chunks, ω_grid, Eg, block_size, meta)
    end
end
