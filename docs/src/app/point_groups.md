# Point-Group Theory Primer

This primer introduces `MOADyna.PointGroups` through worked crystal-field
examples at the level of Atkins–Child–Phillips (*Tables for Group Theory*) and
Cotton (*Chemical Applications of Group Theory*). For a concise task-oriented
reference, see the [Point Groups](@ref) manual chapter.

---

## 1. What this layer does

A point group is a finite set of rotations and improper rotations (reflections,
inversion, rotoreflections) that leave a molecule or coordination polyhedron
unchanged while fixing at least one spatial point. In transition-metal
spectroscopy, the relevant group is set by the coordination geometry:
octahedral (``O_h``), tetrahedral (``T_d``), square-planar (``C_{4v}`` or
``D_{4h}``), trigonal bipyramidal (``D_{3h}``), and so on.

`MOADyna.PointGroups` turns a Schoenflies symbol into a computable object. Calling
`pointgroup(:Oh)`:

- enumerates all 48 symmetry operations of ``O_h`` by breadth-first closure
  from minimal Cartesian generators,
- partitions those 48 elements into 10 conjugacy classes,
- computes the 10 irreducible representations (irreps) and their Mulliken labels
  (`A1g`, `T2g`, …) by Burnside–Dixon diagonalisation in the regular
  representation, cross-validated against curated reference tables,
- provides Wigner ``D``-matrices so any group element can act on any
  angular-momentum shell.

Subduction, projectors, crystal-field expansions, and state classification all
build directly on these four ingredients.

### Quick start

```@example primer
using MOADyna

G = pointgroup(:Oh)           # construct O_h; eager: all irreps computed now
print_character_table(G)      # pretty-prints the canonical 10×10 table

subduce(G, 2)                 # how D^2 (d-shell) decomposes into Oh irreps
```

```@example primer
expand_clm_central(G, 2, [0.6, -0.4])
# returns Akm coefficients for a d-shell in Oh with ε(Eg)=0.6, ε(T2g)=-0.4
```

To list all 42 groups with curated Mulliken labels, call
`reference_label_groups()`:

```@example primer
reference_label_groups()
```

---

## 2. Group construction

### From Schoenflies symbol to `PointGroup`

```@example primer
G = pointgroup(:Oh)
```

This call executes a six-step pipeline:

1. Look up minimal ``3 \times 3`` Cartesian generators for ``O_h``.
2. Close the group under matrix multiplication (48 orthogonal matrices for ``O_h``).
3. Build the multiplication table and partition elements into conjugacy classes.
4. Compute the complex character table by simultaneous diagonalisation of class
   sums in the regular representation (Burnside–Dixon).
5. Apply Frobenius–Schur folding to combine complex-conjugate irrep pairs into
   real Mulliken irreps (for cyclic-family groups such as ``C_3``, ``S_4``, …).
6. Match character rows against the curated reference table to assign canonical
   Mulliken labels (`A1g`, `T2g`, …); any mismatch throws an error.

### Conjugacy classes

Two elements ``g, h \in G`` are conjugate when ``h = k g k^{-1}`` for some
``k \in G``. Characters — traces of representation matrices — are constant on
each conjugacy class, so character tables have one column per class rather than
one per element.

For reference-table groups, class labels follow Schoenflies–Mulliken notation:
`E` (identity), `8C3` (eight three-fold rotations about body diagonals),
`6C2pr` (six two-fold rotations about face diagonals), and so on, where any
leading integer in printed tables gives the class size. [`pointgroup`](@ref)
accepts registered Schoenflies symbols (`POINTGROUP_GENERATORS`); check
`has_reference_labels(:YourGroup)` when canonical published Mulliken labels are
required.

### Irreducible representations and Frobenius–Schur folding

Every finite group has as many distinct complex irreps as conjugacy classes. In
cyclic-family groups with complex-conjugate pairs of 1D irreps, standard
Mulliken tables fold each pair into a single 2D real label `E`. For example,
``C_3`` has complex irreps ``e^{2\pi i/3}`` and ``e^{-2\pi i/3}``, folded into
the 2D Mulliken irrep `E` (whereas the 2D `E` irrep of ``C_{4v}`` is already a
single irreducible representation over ``\mathbb{C}``).

Internally, `PointGroup` stores both the complex constituents (`ComplexIR`) and
the displayed Mulliken irreps (`IRrep`), so projector formulas work identically
for ordinary irreps (`A1g`, `T2g`) and folded `E` pairs.

### Frame rotations

To realise a group in a rotated Cartesian frame (for instance with ``C_4``
along ``x`` instead of ``z``), use `rotate`:

```@example primer
Ry = [0 0 1; 0 1 0; -1 0 0]     # rotate z → x
G_rotated = rotate(G, Ry)
```

`G_rotated` is a `PointGroup` with the same abstract structure and Mulliken
labels, expressed in the rotated frame.

---

## 3. Character tables

The character table collects the trace of each irrep evaluated on each conjugacy
class. It determines how representations decompose, multiply, and project.

### Accessing the character table

```@example primer
G = pointgroup(:Oh)

# Source :reference — canonical published ordering of classes and IRs
ct = character_table(G; source=:reference)
ct.classes     # [:E, :C3, :C2pr, :C4, :C2sq, :i, :S4, :S6, :σh, :σd]
ct.irreps      # [:A1g, :A2g, :Eg, :T1g, :T2g, :A1u, :A2u, :Eu, :T1u, :T2u]
ct.characters  # 10×10 Matrix{Float64}

# Source :computed — same algebra, discovery class ordering
ct2 = character_table(G; source=:computed)

# Compare both orderings
character_table_compare(G)
```

`print_character_table(G)` prints the reference table when available (or the
computed table otherwise).

### Example: ``O_h`` character table

```@example primer
print_character_table(pointgroup(:Oh))
```

Note how `T1g` and `T2g` differ by the sign of their character on the
face-diagonal ``C_2'`` class (`6C2pr`): `T1g` has ``\chi(C_2') = -1`` whereas
`T2g` has ``\chi(C_2') = +1``, following Cotton's convention.

### Key property: character orthogonality

For any two complex irreps ``\Gamma`` and ``\Lambda`` of ``G``:

```math
\frac{1}{|G|} \sum_{g \in G} \chi_\Gamma(g)^* \, \chi_\Lambda(g) = \delta_{\Gamma \Lambda}.
```

Both `subduce` and `classify_subspace` evaluate this inner product.

---

## 4. Subduction and projectors

### Subduction ``D^\ell \downarrow G``

An angular-momentum shell ``\ell`` carries the ``(2\ell+1)``-dimensional
representation ``D^\ell`` of ``\mathrm{O}(3)``. Restricted to a finite subgroup
``G \subset \mathrm{O}(3)``, ``D^\ell`` decomposes into complex irreps ``\gamma``:

```math
D^\ell \downarrow G = \bigoplus_\Gamma m_\Gamma \, \Gamma,
\qquad
m_\gamma = \frac{1}{|G|} \sum_{g \in G} \chi_\gamma(g)^* \, \chi_{D^\ell}(g),
```

where for a folded real 2D Mulliken label ``\Gamma = \gamma \oplus \bar{\gamma}``
both complex-conjugate 1D constituents share the same multiplicity
``m_\Gamma = m_\gamma = m_{\bar{\gamma}}`` (inserting the summed character
``\chi_\gamma + \chi_{\bar{\gamma}}`` directly would double-count ``m_\Gamma``).

In MOADyna:

```@example primer
G = pointgroup(:Oh)
subduce(G, 2)   # d-shell (ℓ=2) restricted to Oh
```

```@example primer
subduce(G, 3)   # f-shell (ℓ=3)
```

```@example primer
subduce(pointgroup(:C4v), 2)
```

An electron in a ``d``-shell (``\ell = 2``) in an octahedral field splits into
a 2D ``E_g`` level and a 3D ``T_{2g}`` level, each with multiplicity
``m_\Gamma = 1``.

### IR projectors

For an absolutely irreducible complex constituent ``\gamma`` of degree ``d_\gamma``,
the orthogonal projector onto its isotypic subspace in ``V_\ell`` is

```math
P_\gamma = \frac{d_\gamma}{|G|} \sum_{g \in G} \chi_\gamma(g)^* \, D^\ell(g),
```

and for a folded real 2D Mulliken irrep ``E = \gamma \oplus \bar{\gamma}`` (each
constituent having ``d_\gamma = 1``), `project(G, :E, ℓ)` sums the constituent
projectors ``P_E = P_\gamma + P_{\bar{\gamma}}``:

```@example primer
G = pointgroup(:Oh)
P_Eg  = project(G, :Eg,  2)   # 5×5 complex Hermitian matrix
P_T2g = project(G, :T2g, 2)   # 5×5 complex Hermitian matrix
```

Projectors are Hermitian (``P_\Gamma^\dagger = P_\Gamma``) and idempotent
(``P_\Gamma^2 = P_\Gamma``):

```@example primer
using MOADyna, LinearAlgebra
G = pointgroup(:Oh)
P = project(G, :T2g, 2)

@show norm(P^2 - P)
@show real(tr(P))

# Apply to the m = 0 spherical harmonic (index 3 in -2,-1,0,+1,+2 ordering)
v = zeros(ComplexF64, 5)
v[3] = 1.0
@show norm(P * v);   # zero: d_{z^2} (m = 0) lies entirely in Eg, not T2g
```

---

## 5. Crystal-field expansion: `expand_clm`

Given orbital splittings in a coordination environment, `expand_clm` and
`expand_clm_central` solve for the Racah-normalised crystal-field coefficients
``A_{km}``.

### Structure of a ``G``-invariant crystal field

On a single ``\ell``-shell, a ``G``-invariant potential
``V = \sum_{k,m} A_{km} C^k_m`` is block-diagonal over the Mulliken irreps
``\Gamma`` appearing in ``D^\ell \downarrow G``:

```math
V = \bigoplus_\Gamma H_\Gamma.
```

For an absolutely irreducible real/complex irrep, ``H_\Gamma = M_\Gamma \otimes I_{d_\Gamma}``
with a real-symmetric (or Hermitian, for 1D irreps in ``C_1`` / ``C_i``)
``m_\Gamma \times m_\Gamma`` multiplicity matrix ``M_\Gamma``. For folded real
2D Mulliken irreps ``E = \gamma \oplus \bar{\gamma}`` (such as in cyclic/trigonal
groups ``C_3``, ``S_6``, ``C_{3h}``), copies can also couple through the
antisymmetric ``2 \times 2`` partner endomorphism ``\otimes J``. `expand_clm`
spans the full crystal-field-reachable Hermitian basis on every block;
`nparams(G, ℓ)` returns the exact number of independent real parameters:

```@example primer
G = pointgroup(:Oh)
@show nparams(G, 2)   # Eg and T2g, both m=1 → 2 energies
@show nparams(G, 3)   # A2u, T1u, T2u, all m=1 → 3 energies

G4 = pointgroup(:C4v)
@show nparams(G4, 2)  # A1, B1, B2, E, all m=1 → 4 energies
@show nparams(G4, 3); # A1, B1, B2 (m=1) + E (m=2, 2×2 symmetric) → 3 + 3 = 6
```

### `expand_clm_central` — one energy per irrep

When every ``m_\Gamma = 1`` (or when setting ``H_\Gamma = \varepsilon_\Gamma I``),
supply one energy per irrep in `subduce(G, ℓ)` order:

```@example primer
subduce(G, 2)  # first entry: Eg, second: T2g
```

For an octahedral ``d``-shell with ``\varepsilon_{E_g} = 0.6\text{ eV}`` and
``\varepsilon_{T_{2g}} = -0.4\text{ eV}`` (``10Dq = 1.0\text{ eV}``):

```@example primer
using MOADyna
G = pointgroup(:Oh)
akm = expand_clm_central(G, 2, [0.6, -0.4])
for a in akm
    println("A$(a.k),$(a.m) = ", round(real(a.coeff), digits=4))
end
```

Only ``k = 4`` terms survive for a ``d``-shell in ``O_h``, obeying the cubic
relation ``A_{4,\pm 4} = \sqrt{5/14}\,A_{4,0}``.

### `expand_clm` — multiplicity-aware blocks

Pass either one block matrix per irrep in `subduce` order or a flat parameter
vector:

```@example primer
G = pointgroup(:Oh)
blocks = [fill(0.6, 1, 1), fill(-0.4, 1, 1)]
akm = expand_clm(G, 2, blocks)
expand_clm(G, 2, [0.6, -0.4])   # equivalent flat-vector call for m=1
```

### Example: ``d``-shell in ``C_{4v}``

Square-pyramidal or ``C_{4v}``-distorted coordination splits a ``d``-shell into
four multiplicity-1 irreps:

```@example primer
using MOADyna
G = pointgroup(:C4v)
sub = subduce(G, 2)
# A1 ↔ d_{z^2},  B1 ↔ d_{x^2-y^2},  B2 ↔ d_{xy},  E ↔ {d_{xz}, d_{yz}}
ε = Dict(:A1 => -0.6, :B1 => 1.2, :B2 => 0.3, :E => -0.5)
akm = expand_clm_central(G, 2, [ε[label] for (label, _) in sub])
for a in akm
    println("A$(a.k),$(a.m) = ", round(real(a.coeff), digits=4))
end
```

Both ``k = 2`` (``A_{2,0}``) and ``k = 4`` (``A_{4,0}``, ``A_{4,\pm 4}``) terms
appear once ``O_h`` symmetry is lowered to ``C_{4v}``.

### Example: ``d``-shell in ``D_{4h}``

``D_{4h} = C_{4v} \times \{E, i\}`` adds even parity (`g`) to the four ``C_{4v}``
irreps of a ``d``-shell:

```@example primer
using MOADyna
G = pointgroup(:D4h)
sub = subduce(G, 2)
ε_tet = Dict(:A1g => -0.5, :B1g => 1.0, :B2g => 0.2, :Eg => -0.4)
akm = expand_clm_central(G, 2, [ε_tet[label] for (label, _) in sub])
for a in akm
    println("A$(a.k),$(a.m) = ", round(real(a.coeff), digits=4))
end
```

### Example: ``d``-shell in ``T_d``

Tetrahedral ``T_d`` lacks inversion and splits the ``d``-shell into `E` and `T2`:

```@example primer
using MOADyna
G_Oh = pointgroup(:Oh)
G_Td = pointgroup(:Td)

akm_Oh = expand_clm_central(G_Oh, 2, [0.6, -0.4])   # Eg=0.6, T2g=-0.4
akm_Td = expand_clm_central(G_Td, 2, [-0.4, 0.6])   # E=-0.4, T2=+0.6

for a in akm_Oh; println("Oh A$(a.k),$(a.m) = $(round(real(a.coeff), digits=4))"); end
for a in akm_Td; println("Td A$(a.k),$(a.m) = $(round(real(a.coeff), digits=4))"); end
```

With ``E`` below ``T_2`` by ``1.0\text{ eV}``, ``A_{4,0}`` and ``A_{4,\pm 4}``
carry the opposite sign to ``O_h``.

### Example: ``f``-shell in ``C_{4v}`` (multiplicity ``m_E = 2``)

An ``f``-shell (``\ell = 3``) in ``C_{4v}`` has a multiplicity-2 `E` block:

```@example primer
using MOADyna
G = pointgroup(:C4v)
@show subduce(G, 3)
@show nparams(G, 3)

blocks = [
    fill(1.0, 1, 1),         # A1
    fill(0.5, 1, 1),         # B1
    fill(-0.3, 1, 1),        # B2
    [1.2  0.4;               # E: two diagonal energies + off-diagonal mixing
     0.4 -0.8],
]
akm = expand_clm(G, 3, blocks)
for a in akm
    println("A$(a.k),$(a.m) = ", round(real(a.coeff), digits=4))
end
```

### Curated vs. experimental mode

By default, `expand_clm` and `expand_clm_central` require curated reference
labels (`has_reference_labels(G.name) == true`) and aligned multiplicity spaces
so parameter ordering matches standard published tables. Pass `experimental = true`
to opt into deterministic internal ordering for groups without curated labels or
for shells with ``m_\Gamma \ge 3`` repeated multidimensional irreps.

---

## 6. Symmetry classification

### Classifying a subspace

Given the character ``\chi_S(g) = \mathrm{Tr}_S\,U(g)`` of a ``G``-invariant
subspace across `G.elements`, `classify_subspace` returns its irrep
multiplicities:

```@example primer
using MOADyna, LinearAlgebra
G = pointgroup(:Oh)

chi_D2 = ComplexF64[tr(wignerd(e, 2)) for e in G.elements]
classify_subspace(chi_D2, G)
```

### Classifying many-body eigenstates

For a single state ``|\psi\rangle``, `classify_state` evaluates the irrep
projector weights ``w_\Gamma = \langle\psi | P_\Gamma | \psi\rangle`` and
returns `(weights, dominant_IR, dominant_weight)`. You can pass either
precomputed expectation values ``\langle\psi | U(g) | \psi\rangle`` or a
many-body wavefunction / `Eigenstates` directly together with its
[`ShellModel`](@ref):

```@example primer
using MOADyna

m = ShellModel([:Ni_3d])
G = pointgroup(:Oh)
H = coulomb(m, :Ni_3d; U = 0.0, F = (10.0, 6.0)) + Akm(m, :Ni_3d, :Oh, [0.6, -0.4])
states = eigen(H, m; restrictions = (nshells(m, :Ni_3d) == 8,), n = 3)

classify_state(states, m, G; state = 1)
```

See [Point Groups](@ref) and [Diagnostics](@ref) for full details on restricted
and selected bases.

---

## 7. Conventions and gotchas

### Active rotation convention

MOADyna uses the **active** rotation convention: group operations rotate physical
states while coordinate axes remain fixed, sending
``|\ell, m\rangle \mapsto \sum_{m'} D^\ell_{m'm}(R)\,|\ell, m'\rangle``. Texts
or servers using the passive convention use the inverse/adjoint Wigner matrix
``D^\ell(R^{-1}) = D^\ell(R)^\dagger``.

### ``C^k_m``: Racah-normalised spherical harmonics

`expand_clm` expands potentials in Racah-normalised spherical harmonics

```math
C^k_m(\hat{r}) = \sqrt{\frac{4\pi}{2k+1}}\,Y^k_m(\hat{r}),
```

normalised so that ``C^k_0(\hat{z}) = 1``, with single-shell reduced matrix
elements evaluated from Wigner ``3j`` symbols. Hermiticity enforces

```math
A_{k,-m} = (-1)^m A_{k,m}^*.
```

### Wigner ``D^\ell``: ``zyz`` Euler angles and parity

Every group element is decomposed in the ``zyz`` Euler convention
``R(\alpha,\beta,\gamma) = R_z(\alpha) R_y(\beta) R_z(\gamma)``. Improper
rotations (``\det R = -1``) carry the shell parity factor ``(-1)^\ell``:

```math
D^\ell(R) = (-1)^\ell D^\ell(-R) \qquad (\det R = -1),
```

so inversion acts as ``+1`` on ``d``-shells (``\ell = 2``) and ``-1`` on
``f``-shells (``\ell = 3``).

### ``C_{4v}`` and ``D_{4h}`` selection rules

In ``C_{4v}`` and ``D_{4h}``, the four-fold ``C_4`` axis restricts surviving
``A_{km}`` terms to ``m \equiv 0 \pmod 4``, leaving ``A_{2,0}``, ``A_{4,0}``,
and ``A_{4,\pm 4}`` for a ``d``-shell while forcing ``A_{2,\pm 2}`` and
``A_{4,\pm 2}`` to zero.

### Multiplicity-space gauge

When ``m_\Gamma > 1``, `MOADyna.PointGroups` constructs a deterministic canonical
basis on the multiplicity space by projecting real tesseral harmonics onto a
seed partner row (fixing the phase of the first peak tesseral component positive
and transporting partner rows via the group's matrix units), followed by
``C^2_0`` alignment for ``m_\Gamma = 2`` multidimensional real irreps. For
``m_\Gamma = 1`` (almost all ``d``-shell crystal fields) there is no
multiplicity gauge freedom; for ``m_\Gamma \ge 2`` (such as the ``E`` block of
an ``f``-shell in ``C_{4v}``), off-diagonal mixing parameters are defined with
respect to this canonical basis and are related to other codes' conventions by
an orthogonal/unitary rotation within the multiplicity block.

---

## 8. Further reading

- Cotton, *Chemical Applications of Group Theory*, 3rd ed. — Mulliken irrep
  labelling conventions followed by MOADyna.
- Atkins, Child, and Phillips, *Tables for Group Theory* — character and
  direct-product tables for common point groups.
- Tinkham, *Group Theory and Quantum Mechanics* — Wigner–Eckart theorem and
  Wigner ``D``-matrices.
- Bradley and Cracknell, *The Mathematical Theory of Symmetry in Solids* —
  reference for crystallographic point and space groups.
- Griffith, *The Theory of Transition-Metal Ions* — multiplet and ligand-field
  theory.
