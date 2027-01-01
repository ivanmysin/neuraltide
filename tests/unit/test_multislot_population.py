import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config
from neuraltide.core.base import PopulationModel
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.training import MSELoss
from neuraltide.training.adjoint import AdjointSolver


class _SecondSlotRatePopulation(PopulationModel):
    def __init__(self):
        self.state_size = [tf.TensorShape([1, 1]), tf.TensorShape([1, 1])]
        super().__init__(n_units=1, dt=0.5, name="custom")
        self.gain = self._make_param(
            {"gain": {"value": 2.0, "trainable": True}}, "gain"
        )

    def get_initial_state(self, batch_size=1):
        dtype = neuraltide.config.get_dtype()
        return [
            tf.zeros([batch_size, 1], dtype=dtype),
            tf.ones([batch_size, 1], dtype=dtype),
        ]

    def derivatives(self, state, total_synaptic_input):
        return [tf.zeros_like(state[0]), 0.25 * tf.ones_like(state[1])]

    def get_firing_rate(self, state):
        return self.gain * state[1]

    @property
    def parameter_spec(self):
        return {}

    def call(self, t, extra_inputs=None):
        raise NotImplementedError


def _make_network():
    graph = NetworkGraph(dt=0.5)
    graph.add_population("custom", _SecondSlotRatePopulation())
    with pytest.warns(UserWarning, match="has no incoming synapses"):
        return NetworkRNN(graph, EulerIntegrator())


def _t_sequence():
    return tf.constant([[[0.0], [0.5], [1.0]]], dtype=tf.float32)


def test_scan_output_uses_second_population_state_slot():
    output = _make_network()(_t_sequence())

    np.testing.assert_allclose(
        output.firing_rates["custom"].numpy(),
        np.array([[[2.25], [2.5], [2.75]]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_adjoint_matches_bptt_for_second_slot_rate():
    network = _make_network()
    t_sequence = _t_sequence()
    target = {"custom": tf.zeros([1, 3, 1], dtype=tf.float32)}
    loss_fn = MSELoss(target)
    solver = AdjointSolver(network, network._integrator)

    adjoint_grads, variables, adjoint_output = solver.compute_gradients(
        t_sequence, None, target, loss_fn
    )
    np.testing.assert_allclose(
        adjoint_output.firing_rates["custom"].numpy(),
        np.array([[[2.25], [2.5], [2.75]]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    with tf.GradientTape() as tape:
        bptt_loss = loss_fn(network(t_sequence), network)
    bptt_grads = tape.gradient(bptt_loss, network.trainable_variables)

    assert len(variables) == len(adjoint_grads) == len(bptt_grads) == 1
    np.testing.assert_allclose(
        adjoint_grads[0].numpy(), bptt_grads[0].numpy(), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        adjoint_grads[0].numpy(), [6.2916667], rtol=1e-5, atol=1e-6
    )
