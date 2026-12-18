function _spectrum_basis(states::Eigenstates, restrictions)
    b = basis(states.basis.hilbert, _restriction_list(restrictions)...)
    length(b) > 0 || throw(ArgumentError("the spectroscopy sector is empty"))
    return b
end

function _symbolic_transitions(T)
    all(t -> t isa OperatorSum, _to_T_list(T)) || throw(ArgumentError(
        "the Eigenstates workflow requires symbolic transitions, use explicit bases for matrix actions"))
    return T
end

"""
    xas(H, T, states::Eigenstates; restrictions, backend=states.backend, kwargs...)

Compute absorption from basis-carrying eigenstates and symbolic operators.
`restrictions` defines the complete propagation sector, which can differ from
the initial-state sector. Construct its basis, Hamiltonian action and rectangular
transition actions automatically. `backend` selects `:sparse` or `:matrixfree`.

The propagation basis contains every state satisfying `restrictions`. Response
basis selection is provided by `selected_response`. Other keywords, including
broadening, grids and `temperature`, follow `xas`.
For repeated calculations with the same actions, use the explicit-basis interface.
"""
function xas(H::OperatorSum, T, states::Eigenstates;
             restrictions, backend::Symbol=states.backend, threaded=:auto, kwargs...)
    b = _spectrum_basis(states, restrictions)
    action = _build_action(H, b; backend, threaded)
    return xas(action, b, _symbolic_transitions(T), states.eigen;
               initial_basis=states.basis, threaded, kwargs...)
end

"""
    rixs(H_f, H_i, T_in, T_out, states::Eigenstates;
         restrictions_final, restrictions_intermediate,
         backend=states.backend, kwargs...)

Compute RIXS from symbolic Hamiltonians/transitions and basis-carrying initial
states. Construct the complete intermediate and final sectors from their explicit
restrictions. Both transitions use absorption orientation. `T_in` maps initial
states to intermediate states and `T_out` maps final states to intermediate states.

Each response basis contains all states in its specified sector. Other keywords,
including thermal ensembles, follow `rixs`. Use explicit actions to reuse
preparation across calls.
"""
function rixs(H_f::OperatorSum, H_i::OperatorSum, T_in, T_out, states::Eigenstates;
              restrictions_final, restrictions_intermediate,
              backend::Symbol=states.backend, threaded=:auto, kwargs...)
    final = _spectrum_basis(states, restrictions_final)
    intermediate = _spectrum_basis(states, restrictions_intermediate)
    Af = _build_action(H_f, final; backend, threaded)
    Ai = _build_action(H_i, intermediate; backend, threaded)
    return rixs(Af, Ai, final, _symbolic_transitions(T_in), _symbolic_transitions(T_out),
                states.eigen; initial_basis=states.basis, intermediate_basis=intermediate,
                threaded, kwargs...)
end

"""
    fluorescence_yield(H_i, T_excite, T_decay, states::Eigenstates;
                       restrictions_intermediate, restrictions_final,
                       backend=states.backend, kwargs...)

Compute fluorescence yield with automatically constructed, complete intermediate
and final sectors. `T_decay` maps the final sector given by `restrictions_final`
to the intermediate sector.
Other keywords follow `fluorescence_yield`.
"""
function fluorescence_yield(H_i::OperatorSum, T_excite, T_decay, states::Eigenstates;
                            restrictions_intermediate, restrictions_final,
                            backend::Symbol=states.backend, threaded=:auto, kwargs...)
    intermediate = _spectrum_basis(states, restrictions_intermediate)
    final = _spectrum_basis(states, restrictions_final)
    action = _build_action(H_i, intermediate; backend, threaded)
    return fluorescence_yield(action, intermediate, _symbolic_transitions(T_excite),
                              _symbolic_transitions(T_decay), states.eigen;
                              initial_basis=states.basis, final_basis=final, threaded, kwargs...)
end
