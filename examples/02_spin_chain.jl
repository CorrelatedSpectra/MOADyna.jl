# =====================================================================
# Spin-S Heisenberg chain — same code for any S
# =====================================================================
#
# Demonstrates SpinSite{S} and the built-in Heisenberg dot product
# S(s1) ⋅ S(s2) across spin-1/2, spin-1, and spin-3/2 chains:
#
#   H = J Σ_<ij> S_i · S_j

using MOADyna
using LinearAlgebra: ⋅

const L = 4
const J = 1.0

function build_heisenberg(S_value)
    sites   = [SpinSite{S_value}(Symbol("s$i")) for i in 1:L]
    hilbert = Hilbert(s.name => s for s in sites)
    H       = J * sum(S(sites[i]) ⋅ S(sites[i+1]) for i in 1:L-1)
    return H, hilbert
end

for S_value in (1//2, 1, 3//2)
    H, hilbert = build_heisenberg(S_value)
    sector = basis(hilbert, Sz_total(hilbert) == 0)
    sys    = eigen(H, sector; n = 2)
    println("=" ^ 60)
    println("Heisenberg chain L=$L, S=$S_value  (Sz=0 states: $(length(sector)))")
    println("Lowest 2 energies: ", round.(sys.values; digits = 6))
end
