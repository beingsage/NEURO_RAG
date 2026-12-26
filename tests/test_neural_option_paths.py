import numpy as np

from benchmark import SpikingMultimodalMemoryBaseline, evaluate_conductance_synapse
from spiking_multimodal_memory import CA3Attractor


def test_conductance_mode_obeys_voltage_driving_force_and_reversals():
    result = evaluate_conductance_synapse()
    assert result["expected_signs_and_reversal"]
    assert result["conductance_mode_voltage_dependent"]
    assert result["current_mode_voltage_invariant"]


def test_theta_oscillator_evaluates_phase_at_delayed_arrival():
    ca3 = CA3Attractor(n_e=1, n_i=0, recurrent_scale=0.0, seed=3)
    ca3.add_input_synapse("ec", post=0, weight=0.01, delay=10.0, gain=1.0)

    ca3.run(
        20.0,
        {"ec": [0.0]},
        M=0.0,
        record=False,
        phase=0.0,
        phase_mode="retrieve",
        theta_frequency_hz=25.0,
    )

    arrival_gain = ca3.input_synapses["ec"][0]._arrival_gains[0]
    assert np.isclose(arrival_gain, 0.5, atol=1e-12)


def test_numpy_ca3_backend_initializes_after_explicit_reset():
    ca3 = CA3Attractor(
        n_e=4,
        n_i=1,
        recurrent_scale=0.0,
        neuron_backend="numpy",
        seed=5,
    )
    ca3.reset()
    ca3.run(1.0, {}, M=0.0, record=False)

    assert ca3.neuron_backend == "numpy"
    assert ca3._numpy_params["tau_m"].shape == (5,)
    assert ca3._numpy_state is None


def test_zero_plasticity_defers_eligibility_until_plastic_window():
    ca3 = CA3Attractor(n_e=1, n_i=0, recurrent_scale=0.0, seed=7)
    ca3.add_input_synapse("ec", post=0, weight=0.1, delay=0.0, gain=1.0)
    synapse = ca3.input_synapses["ec"][0]

    ca3.run(0.1, {"ec": [0.0]}, M=0.0, record=False)
    assert synapse.pre_trace == 0.0
    assert synapse._arrival_stdp_index == 0

    ca3.run(0.1, {}, M=1.0, record=False)
    assert synapse._arrival_stdp_index == 1
    assert synapse.pre_trace > 0.0


def test_neural_adapter_passes_opt_in_mechanisms_to_memory():
    adapter = SpikingMultimodalMemoryBaseline(
        enable_theta_gating=True,
        enable_theta_oscillator=True,
        theta_frequency_hz=8.0,
        reentrant_iterations=1,
        enable_conductance_synapses=True,
        learned_text_sparse_code=True,
        dg_neurogenesis=True,
        enable_synaptic_scaling=True,
        enable_delay_learning=True,
        masked_cue_replay_modality="sql",
        masked_cue_replay_fraction=0.4,
        masked_cue_replay_lr=0.02,
    ).fit([])

    memory = adapter.memory
    assert memory.enable_theta_oscillator
    assert memory.ca3.conductance_based_synapses
    assert memory.text_enc.learned_sparse_code
    assert memory.dg.recruit_unseen
    assert memory.ca3.enable_synaptic_scaling
    assert memory.enable_delay_learning
    assert memory.masked_cue_replay_modality == "sql"
    assert memory.masked_cue_replay_fraction == 0.4
    assert memory.masked_cue_replay_lr == 0.02
    assert adapter.reentrant_iterations == 1
