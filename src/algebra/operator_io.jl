# =====================================================================
# Operator I/O — save / load OperatorSum to HDF5
# =====================================================================
#
# HDF5 layout:
#   /version          attribute, "1"
#   /eltype           coefficient type attribute (legacy files use ComplexF64)
#   /coefficients     vector of length N_terms
#   /chains/term_<i>  group per term, with:
#     kinds           Vector{String}   (e.g. "c", "cdag")
#     site_names      Vector{String}
#     label_kind      String           ("int1" for FermionSite single-Int tuples)
#     labels          Vector{Int}      (one per ladder entry; valid for "int1")
#
const _OPERATOR_IO_VERSION = "1"

"""
    save_operator(file::AbstractString, op::OperatorSum)

Save a fermionic `OperatorSum` to HDF5. The coefficient dataset retains
the real or complex scalar type for native HDF5 numbers. Load it with
[`load_operator`](@ref) and a `Hilbert` containing the same sites.
Unsupported coefficient types or non-fermionic operators raise `ArgumentError`.
"""
function save_operator(file::AbstractString, op::OperatorSum{T}) where {T}
    T <: Union{HDF5.ScalarType,Complex{<:HDF5.ScalarType}} ||
        throw(ArgumentError("HDF5 cannot store operator coefficients of type $T losslessly"))
    for term in op
        for entry in term.chain
            entry.site isa FermionSite ||
                throw(ArgumentError("save_operator requires FermionSite operators"))
        end
    end

    HDF5.h5open(file, "w") do f
        HDF5.attributes(f)["version"] = _OPERATOR_IO_VERSION
        HDF5.attributes(f)["eltype"] = string(T)

        n_terms = length(op)
        coeffs = Vector{T}(undef, n_terms)
        chains_grp = HDF5.create_group(f, "chains")

        for (i, term) in enumerate(op)
            coeffs[i] = term.coefficient
            tg = HDF5.create_group(chains_grp, "term_$(i)")
            n_entries = length(term.chain)
            kinds = Vector{String}(undef, n_entries)
            site_names = Vector{String}(undef, n_entries)
            labels = Vector{Int}(undef, n_entries)
            for (j, entry) in enumerate(term.chain)
                kinds[j] = string(entry.kind)
                site_names[j] = string(name(entry.site))
                labels[j] = Int(entry.label[1])
            end
            tg["kinds"]      = kinds
            tg["site_names"] = site_names
            tg["label_kind"] = "int1"
            tg["labels"]     = labels
        end

        f["coefficients"] = coeffs
    end
    return file
end

"""
    load_operator(file::AbstractString, hilbert::Hilbert) -> OperatorSum

Load a fermionic `OperatorSum` written by [`save_operator`](@ref), resolving
site names and validating mode labels against `hilbert`. Legacy files
without a coefficient-type attribute load as `ComplexF64`.

Raises `ArgumentError` if the file's `/version` attribute is unrecognized
or if a saved chain reports an unsupported `label_kind`. Raises
`KeyError` if a saved site name is not present in `hilbert`.
"""
function load_operator(file::AbstractString, hilbert::Hilbert)
    HDF5.h5open(file, "r") do f
        version = read(HDF5.attributes(f)["version"])
        version == _OPERATOR_IO_VERSION || throw(ArgumentError(
            "operator I/O: unrecognized version \"$version\" (this MOADyna supports \"$_OPERATOR_IO_VERSION\")"))

        coeffs = read(f["coefficients"])
        chains_grp = f["chains"]

        n_groups = length(keys(chains_grp))
        n_groups == length(coeffs) || throw(ArgumentError(
            "operator I/O: /chains has $(n_groups) term groups but /coefficients has $(length(coeffs)) entries"))

        attrs = HDF5.attributes(f)
        T = if haskey(attrs, "eltype")
            read(attrs["eltype"]) == string(eltype(coeffs)) ||
                throw(ArgumentError("operator I/O: coefficient type disagrees with eltype attribute"))
            eltype(coeffs)
        else
            ComplexF64
        end
        out = OperatorSum{T}()
        for i in 1:length(coeffs)
            tg = chains_grp["term_$(i)"]
            label_kind = read(tg["label_kind"])
            label_kind == "int1" || throw(ArgumentError(
                "operator I/O: unsupported label_kind \"$label_kind\" (this MOADyna expects \"int1\" for FermionSite)"))

            kinds      = read(tg["kinds"])
            site_names = read(tg["site_names"])
            labels     = read(tg["labels"])

            length(kinds) == length(site_names) == length(labels) || throw(ArgumentError(
                "operator I/O: chain term_$(i) has inconsistent array lengths " *
                "(kinds=$(length(kinds)), site_names=$(length(site_names)), labels=$(length(labels)))"))

            entries = LadderEntry[]
            for j in eachindex(kinds)
                site_key = Symbol(site_names[j])
                site = hilbert.sites[site_key]   # KeyError if missing
                site isa FermionSite || throw(ArgumentError(
                    "operator I/O supports FermionSite only; site :$site_key in `hilbert` has type $(typeof(site))"))
                kind = Symbol(kinds[j])
                kind in (:c, :cdag) || throw(ArgumentError("invalid fermion operator $kind"))
                push!(entries, LadderEntry(kind, site, normalize_label(site, labels[j])))
            end

            chain = Tuple(entries)
            out.terms[chain] = OperatorTerm(T(coeffs[i]), chain)
        end
        return out
    end
end
