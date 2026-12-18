# One RCN configuration per deck. Slater integrals come from the explicit
# shell-pair tables, spin-orbit constants from the Blume–Watson column,
# and radial moments from the orbital table.

const _RYDBERG_TO_EV = convert_energy(1, :Ry => :eV)
const _BOHR2_TO_ANG2 = bohr_angstrom^2
const _BOHR4_TO_ANG4 = bohr_angstrom^4

const ATOMIC_NUMBER = Dict{Symbol, Int}(
    :H => 1,  :He => 2,  :Li => 3,  :Be => 4,  :B => 5,  :C => 6,
    :N => 7,  :O => 8,   :F => 9,   :Ne => 10,
    :Na => 11, :Mg => 12, :Al => 13, :Si => 14, :P => 15, :S => 16,
    :Cl => 17, :Ar => 18, :K => 19, :Ca => 20,
    # 3d block
    :Sc => 21, :Ti => 22, :V => 23, :Cr => 24, :Mn => 25,
    :Fe => 26, :Co => 27, :Ni => 28, :Cu => 29, :Zn => 30,
    # 4d block (incl. Rb, Sr)
    :Rb => 37, :Sr => 38, :Y => 39, :Zr => 40, :Nb => 41,
    :Mo => 42, :Tc => 43, :Ru => 44, :Rh => 45, :Pd => 46,
    :Ag => 47, :Cd => 48,
    # Lanthanides (4f block) — relevant for live Cowan runs
    :La => 57, :Ce => 58, :Pr => 59, :Nd => 60, :Pm => 61,
    :Sm => 62, :Eu => 63, :Gd => 64, :Tb => 65, :Dy => 66,
    :Ho => 67, :Er => 68, :Tm => 69, :Yb => 70, :Lu => 71,
    # 5d block (relevant for live Cowan runs of heavy TMs)
    :Hf => 72, :Ta => 73, :W => 74, :Re => 75, :Os => 76,
    :Ir => 77, :Pt => 78, :Au => 79, :Hg => 80,
)

# Roman numerals 1..20 — Cowan labels ions by ion-stage = charge + 1.
const _ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
                "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII",
                "XIX", "XX")

function _run_cowan(element::Symbol, config::AbstractString;
                    binary::AbstractString, scaling::Symbol=:HF,
                    keep_scratch::Bool=false, radial::Bool=false)
    path = abspath(binary)
    isfile(path) || throw(ArgumentError("Cowan binary not found at $path."))
    haskey(ATOMIC_NUMBER, element) || throw(ArgumentError(
        "Cowan runner: no atomic number registered for element=$element."))

    # The charge sets the cosmetic ion label. The configuration fixes the occupation.
    hole, (n, letter, ne) = _config_components(config)
    group = get(_GROUP_NUMBER, element, 0)
    charge = group == 0 ? 0 : group - ne + (hole !== nothing)
    deck = _build_in36(element, charge, config)
    scratch = mktempdir(; cleanup=!keep_scratch)
    try
        write(joinpath(scratch, "in36"), deck)
        run(pipeline(Cmd(`$path`; dir=scratch); stdout=devnull, stderr=devnull))
        output = joinpath(scratch, "out36")
        isfile(output) || error("Cowan did not produce out36 for $element $config.")
        text = read(output, String)
        radial && return _parse_cowan_radial(text, joinpath(scratch, "tape2n"))

        params = _shape_to_nested(_parse_block(text), "$n$letter", config)
        result = merge(_apply_scaling(params, scaling),
                       (provenance=Symbol(:cowan_, _banner_tag(path)), scaling=scaling))
        return keep_scratch ? merge(result, (scratch_path=scratch,)) : result
    finally
        keep_scratch || rm(scratch; force=true, recursive=true)
    end
end

# ---------------------------------------------------------------------
# Optional radial-wavefunction extraction (Cowan tape2n)
# ---------------------------------------------------------------------
#
# RCN writes the bound radial functions P_nl(r) = r·R_nl(r) to the binary
# file `tape2n` (a single Fortran *unformatted* sequential record, normally
# consumed by RCN2/RCG). The formatted `out36` carries only the ⟨r^k⟩
# moments and the mesh metadata — not the tabulated P(r). We read the
# radial functions from `tape2n` directly.
#
# The record is `write(2) <header scalars>, r, ru, ((pnl(i,m)...)), iw6`,
# where `r`, `ru` and each `pnl(:,m)` are length-`kmsh` REAL*8 arrays (kmsh
# is a build-time parameter ≥ the physical `mesh`; entries past `mesh` are
# zero). The three arrays sit at the *tail* of the record, so we anchor the
# parse from the end and never have to decode the variable header. `kmsh`
# is recovered by requiring `r[mesh]` to equal the `r(mesh)` value printed
# in out36. Little-endian REAL*8 (the platform RCN runs on).

"""
    _parse_out36_radial_meta(out36) -> (mesh, ncsp, orbitals, r_mesh, irel)

From RCN out36 text, parse the radial mesh size `mesh`, the number of
bound orbitals `ncsp = ncores + nvales`, their ordered labels (e.g.
`["1s","2s","2p","3s","3p","3d"]`), the largest mesh radius `r(mesh)`
(Bohr), and the relativistic flag `irel` — everything needed to anchor
and validate the `tape2n` parse.
"""
function _parse_out36_radial_meta(out36::AbstractString)
    m_mesh = match(r"mesh=\s*(\d+)", out36)
    m_mesh === nothing && throw(ErrorException("Cowan radial: 'mesh=' not found in out36"))
    mesh = parse(Int, m_mesh.captures[1])

    m_rm = match(r"r\(mesh\)=\s*([-+0-9.EeDd]+)", out36)
    m_rm === nothing && throw(ErrorException("Cowan radial: 'r(mesh)=' not found in out36"))
    r_mesh = _parse_float(m_rm.captures[1])

    m_nc = match(r"ncores=\s*(\d+)", out36)
    m_nv = match(r"nvales=\s*(\d+)", out36)
    (m_nc === nothing || m_nv === nothing) &&
        throw(ErrorException("Cowan radial: 'ncores='/'nvales=' not found in out36"))
    ncsp = parse(Int, m_nc.captures[1]) + parse(Int, m_nv.captures[1])

    # Relativistic flag. The tail-anchored parser is validated only for the
    # non-relativistic record (irel<3: a single large-component `pnl`); the
    # Dirac path (irel≥3) also carries `qnl` and is not supported here.
    m_ir = match(r"irel=\s*(\d+)", out36)
    irel = m_ir === nothing ? 1 : parse(Int, m_ir.captures[1])

    # Ordered orbital labels from the "nl wnl ee az …" table: rows like
    # "  3d    9.    -2.98036 …". Take the first `ncsp` (the table repeats).
    orbitals = String[]
    for line in split(out36, '\n')
        mo = match(r"^\s{2,}([1-9][spdfgh])\s+[\d.]+\s+-?\d", line)
        mo === nothing && continue
        push!(orbitals, mo.captures[1])
        length(orbitals) == ncsp && break
    end
    length(orbitals) == ncsp ||
        throw(ErrorException("Cowan radial: found $(length(orbitals)) orbital labels, expected $ncsp"))
    return (mesh, ncsp, orbitals, r_mesh, irel)
end

"""
    _read_tape2n(path, ncsp, mesh, r_mesh) -> (r, pnl)

Tail-anchored parse of an RCN `tape2n` record. Returns the radial mesh
`r` (length `mesh`, Bohr) and `pnl`, a `Vector` of `ncsp` radial functions
`P_nl(r) = r·R_nl(r)` (each length `mesh`), in the orbital order RCN
writes them (`ns..ncspvs`, i.e. `1..ncsp` for the RCN mod-36 deck, valence
last). `kmsh` is auto-detected by requiring the recovered `r[1:mesh]` to be
a finite, strictly increasing mesh ending at `r_mesh`. Assumes little-endian
REAL*8 and 4-byte Fortran record-length markers (gfortran default).
"""
function _read_tape2n(path::AbstractString, ncsp::Int, mesh::Int, r_mesh::Float64)
    (ENDIAN_BOM == 0x04030201) || throw(ErrorException(
        "Cowan radial: tape2n parsing is implemented for little-endian hosts only " *
        "(RCN's REAL*8 records); this host is big-endian."))
    raw = read(path)
    length(raw) ≥ 8 || throw(ErrorException("Cowan radial: tape2n too small ($(length(raw)) bytes)"))
    # Strip the 4-byte leading/trailing Fortran record-length markers.
    lead  = reinterpret(Int32, raw[1:4])[1]
    trail = reinterpret(Int32, raw[end-3:end])[1]
    (lead == trail && Int(lead) + 8 == length(raw)) ||
        throw(ErrorException("Cowan radial: tape2n is not a single unformatted record with " *
                             "4-byte length markers (markers $(lead)/$(trail), file " *
                             "$(length(raw)) bytes); 8-byte markers / multi-record streams " *
                             "are not supported."))
    rec = @view raw[5:end-4]
    n = length(rec); d = 8
    getf64(off, len) = reinterpret(Float64, rec[off+1:off+len*d])   # off is 0-based bytes

    # A candidate `kmsh` is accepted only if the recovered length-`kmsh`
    # r-array is a genuine Cowan mesh: r[1:mesh] finite, non-negative,
    # strictly increasing and ending at r_mesh, AND the padding r[mesh+1:kmsh]
    # is (numerically) zero — Cowan zero-pads past the physical mesh. The
    # zero-padding test is what rejects a false match on the adjacent `ru`
    # (potential) array, which can itself look monotonic.
    function valid_kmsh(rfull, cand)
        head = @view rfull[1:mesh]
        all(isfinite, head) || return false
        head[1] ≥ 0 || return false
        all(>(0), diff(head)) || return false
        isapprox(head[end], r_mesh; rtol = 1e-4) || return false
        if cand > mesh
            pad = @view rfull[mesh+1:cand]
            all(x -> abs(x) ≤ 1e-8 * max(r_mesh, 1.0), pad) || return false
        end
        return true
    end

    # Layout from the record tail: … [r:kmsh][ru:kmsh][pnl:kmsh*ncsp][iw6:int4].
    kmsh = 0
    cand = mesh
    while (2 + ncsp) * cand * d + 4 ≤ n
        r_off = n - ((2 + ncsp) * cand * d + 4)
        rfull = collect(getf64(r_off, cand))
        if valid_kmsh(rfull, cand)
            kmsh = cand; break
        end
        cand += 1
    end
    kmsh == 0 && throw(ErrorException(
        "Cowan radial: could not locate a valid radial mesh in tape2n " *
        "(ncsp=$ncsp, mesh=$mesh, r(mesh)=$r_mesh) — binary format mismatch?"))

    r_off   = n - ((2 + ncsp) * kmsh * d + 4)
    pnl_off = r_off + 2 * kmsh * d
    r   = collect(getf64(r_off, kmsh))[1:mesh]
    pnl = [collect(getf64(pnl_off + (m - 1) * kmsh * d, kmsh))[1:mesh] for m in 1:ncsp]
    # Sanity: every written orbital is finite and not identically zero
    # (catches an orbital-count / layout mismapping).
    for (m, P) in enumerate(pnl)
        (all(isfinite, P) && any(!iszero, P)) || throw(ErrorException(
            "Cowan radial: orbital $m parsed as non-finite or all-zero — " *
            "tape2n layout mismatch (ncsp=$ncsp, kmsh=$kmsh)?"))
    end
    return r, pnl
end

"""
    _parse_cowan_radial(out36, tape2n_path) -> (r, P)

Combine the out36 metadata and the `tape2n` binary into the public radial
return: `r` (Bohr) and `P`, a `Dict` mapping each orbital label (`"3d"`, …)
to its `P_nl(r) = r·R_nl(r)` on the mesh `r` (normalised `∫P² dr = 1`).
"""
function _parse_cowan_radial(out36::AbstractString, tape2n_path::AbstractString)
    isfile(tape2n_path) || throw(ErrorException(
        "Cowan radial: tape2n not found at $(tape2n_path) (did RCN write it?)"))
    mesh, ncsp, orbitals, r_mesh, irel = _parse_out36_radial_meta(out36)
    irel < 3 || throw(ErrorException(
        "Cowan radial: out36 reports irel=$irel (fully relativistic); the tape2n " *
        "radial parser supports only non-relativistic records (irel<3, single " *
        "large-component pnl)."))
    r, pnl = _read_tape2n(tape2n_path, ncsp, mesh, r_mesh)
    P = Dict{String, Vector{Float64}}(orbitals[m] => pnl[m] for m in 1:ncsp)
    return (r = r, P = P)
end

# ---------------------------------------------------------------------
# Deck generation
# ---------------------------------------------------------------------

"""
    _build_in36(element, charge, config_str; ion_label=nothing) -> String

Generate a one-configuration RCN deck. Format (column-oriented):

```
21 -9    2   10  0.2    5.e-08    1.e-11-2   190    1.0 0.65  0.0  0.0   -6
   <Z>   <ION><LABEL padded to 21 chars>< config>
   -1
```

where `Z` and `ION = charge + 1` are right-aligned in 5-character fields,
the label is `<element symbol> <Roman numeral>` left-justified in a
21-character field, and the configuration string follows immediately.
This matches the deck format used by McGuinness's TCD distribution and
mretegan/atomic-parameters' templates.

# Ion label convention (cosmetic only; Cowan ignores it numerically)

The default label uses the **spectroscopy convention**: `ion_stage =
charge + 1`, so neutral atom = "I", singly ionised = "II", and so on
(e.g. Pr⁰ → "Pr I", Pr³⁺ → "Pr IV"). Pass an explicit `ion_label`
string to override the label only — F^k, G^k, ζ, and ⟨r^k⟩ depend
solely on Z and the configuration string, never on this label.
"""
function _build_in36(element::Symbol, charge::Int, config_str::AbstractString;
                     ion_label::Union{AbstractString, Nothing} = nothing)
    Z = ATOMIC_NUMBER[element]
    ion_stage = clamp(charge + 1, 1, length(_ROMAN))
    label = ion_label === nothing ?
        string(element, " ", _ROMAN[ion_stage]) :
        String(ion_label)
    # The configuration starts at column 32, after two I5 fields and a 21-character label.
    label_padded = rpad(label, 21)
    z_field = lpad(string(Z), 5)
    ion_field = lpad(string(ion_stage), 5)
    header = "21 -9    2   10  0.2    5.e-08    1.e-11-2   190    1.0 0.65  0.0  0.0   -6"
    record = string(z_field, ion_field, label_padded, config_str)
    return string(header, "\n", record, "\n   -1\n")
end

# ---------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------

"""
    BlockData

Holds the parsed contents of one Cowan single-configuration block.
"""
struct BlockData
    fk::Dict{Tuple{String,String,Int}, Float64}   # (shellA, shellB, k) → value in Ry
    gk::Dict{Tuple{String,String,Int}, Float64}   # (shellA, shellB, k) → value in Ry
    zeta::Dict{String, Float64}                   # shell label "3d" → value in Ry
    rk::Dict{Tuple{String,Int}, Float64}          # (shell, k) → ⟨r^k⟩ in a₀^k
end

"""
    _parse_block(text) -> BlockData

Parse a Cowan out36 single-configuration text block. Walks the file
once and harvests:

  * `( shellA, shellB)  k  value ryd  =  value cm-1  frac  k  value ryd ...`
    lines from the "slater integrals" section.
  * `nl  wnl  blume-watson(ryd)  blume-watson(cm-1) ...` lines from the
    `--zeta--` table.
  * `nl  wnl  ee  az  (r-3)..(r+6)` lines from the orbital table.
"""
function _parse_block(text::AbstractString)
    fk = Dict{Tuple{String,String,Int}, Float64}()
    gk = Dict{Tuple{String,String,Int}, Float64}()
    zeta = Dict{String, Float64}()
    rk = Dict{Tuple{String,Int}, Float64}()

    table = :none
    for line in eachsplit(text, '\n')
        if occursin(r"^\s*nl\s+wnl\s+ee\s+az\s+\(r-3\)", line)
            table = :orbital
        elseif occursin(r"^\s*nl\s+wnl\s+----blume-watson", line)
            table = :zeta
        elseif table !== :none && !isempty(strip(line)) && !occursin(r"\(ryd\)", line)
            m = match(r"^\s*([0-9][spdfg])\s+(.+)", line)
            if m === nothing
                table = :none
            else
                label, row = m.captures
                fields = _cowan_fields(row)
                if table === :orbital && length(fields) >= 10
                    # wnl, ee, az, r⁻³, r⁻², r⁻¹, r, r², r³, r⁴, r⁶
                    rk[(label, 2)] = _parse_float(fields[8])
                    rk[(label, 4)] = _parse_float(fields[10])
                elseif table === :zeta && length(fields) >= 2
                    zeta[label] = _parse_float(fields[2])
                end
                continue
            end
        end

        # ----- Slater integrals lines -----
        # Shape: " ( shellA, shellB)  <k>  <Fk> ryd  =  <Fk> cm-1  <frac>  <k>  <Gk> ryd  =  <Gk> cm-1  <frac>"
        m = match(r"^\s*\(\s*([0-9][spdfg])\s*,\s*([0-9][spdfg])\s*\)\s+([0-9]+)\s+(\S+)\s+ryd\s*=\s*\S+\s+cm-1\s+\S+\s+([0-9]+)\s+(\S+)\s+ryd",
                  line)
        if m !== nothing
            sa, sb = String(m.captures[1]), String(m.captures[2])
            kF = parse(Int, m.captures[3])
            valF = _parse_float(m.captures[4])
            kG = parse(Int, m.captures[5])
            valG = _parse_float(m.captures[6])
            fk[(sa, sb, kF)] = valF
            # G^0 entries are dummies (always 0.0); skip them.
            if !(kG == 0 && valG == 0.0)
                gk[(sa, sb, kG)] = valG
            end
        end
    end

    return BlockData(fk, gk, zeta, rk)
end

# Fixed-width fields can touch at a minus sign. Keep overflow fields in
# position so they cannot silently shift the following radial moments.
function _cowan_fields(row)
    return split(replace(row, r"(?<=[\d.])(?=[+-])" => " "))
end

function _parse_float(tok::AbstractString)
    x = parse(Float64, replace(tok, 'D' => 'E', 'd' => 'e'))
    isfinite(x) || throw(ArgumentError("Non-finite Cowan value $tok."))
    return x
end

# ---------------------------------------------------------------------
# Shape into nested NamedTuple
# ---------------------------------------------------------------------

"""
    _shape_to_nested(block, shell, config) -> NamedTuple

Read the valence and core-hole integrals for a normalised configuration.
Energies are in eV and radial moments in Å² and Å⁴. Absent channels carry NaN.
"""
function _shape_to_nested(block::BlockData, shell::AbstractString, config::AbstractString)
    is_d_shell = shell in ("3d", "4d", "5d")
    is_f_shell = shell in ("4f", "5f")

    is_d_shell || is_f_shell || throw(ArgumentError("Unsupported valence shell $shell."))
    occ = _config_occupancy(config)
    core = is_d_shell ? "2p" : "3d"
    hole = _shell_open(occ, core)
    valence_open = _shell_open(occ, shell)
    ne = occ[shell]

    # A same-shell integral requires two electrons. A core-valence integral
    # requires a core hole and at least one valence electron.
    function value(table, key, required)
        x = get(table, key, NaN)
        required && !isfinite(x) && throw(KeyError(
            "Missing or non-finite Cowan parameter $key for configuration $config."))
        return x
    end
    F(k) = value(block.fk, (shell, shell, k), ne >= 2) * _RYDBERG_TO_EV
    mixed(table, k) = hole ? value(table, (core, shell, k), ne >= 1) * _RYDBERG_TO_EV : NaN
    ζ = value(block.zeta, shell, valence_open) * _RYDBERG_TO_EV
    ζcore = hole ? value(block.zeta, core, true) * _RYDBERG_TO_EV : NaN
    moment(k) = value(block.rk, (shell, k), valence_open)
    r = (r2=moment(2) * _BOHR2_TO_ANG2, r4=moment(4) * _BOHR4_TO_ANG4)
    if is_d_shell
        return (Fdd=(F2=F(2), F4=F(4)),
                Fpd=(F2=mixed(block.fk, 2),),
                Gpd=(G1=mixed(block.gk, 1), G3=mixed(block.gk, 3)),
                zeta=(d=ζ, p=ζcore), r=r, unreliable=false, configuration=String(config))
    end
    return (Fff=(F2=F(2), F4=F(4), F6=F(6)),
            Fdf=(F2=mixed(block.fk, 2), F4=mixed(block.fk, 4)),
            Gdf=(G1=mixed(block.gk, 1), G3=mixed(block.gk, 3), G5=mixed(block.gk, 5)),
            zeta=(f=ζ, d=ζcore), r=r, unreliable=false, configuration=String(config))
end

# ----- Required / optional helpers ---------------------------------------

# Normalised tokens start with a one-digit principal quantum number and a letter.
_config_occupancy(config) = Dict(String(tok[1:2]) => parse(Int, tok[3:end]) for tok in split(config))

# An open subshell has at least one electron and at least one hole.
_shell_open(occ, label) = 0 < get(occ, label, 0) < _SHELL_CAPACITY[last(label)]

# ---------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------

"""
    _banner_tag(binary) -> Symbol

Derive a short provenance tag from the binary path's basename. We don't
exec the binary just to read a banner — RCN doesn't print one without
a deck — so we use the filename, e.g. `rcnlanl` → `:rcnlanl`.
"""
function _banner_tag(binary::AbstractString)
    name = lowercase(basename(String(binary)))
    # Strip common suffixes.
    name = replace(name, r"\.exe$" => "")
    return Symbol(name)
end
