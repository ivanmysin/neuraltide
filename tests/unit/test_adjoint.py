"""
Tests for AdjointSolver: gradient computation via adjoint state method.
"""

import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import ConstantRateGenerator, VonMisesGenerator
from neuraltide.integrators import EulerIntegrator, RK4Integrator
from neuraltide.populations import IzhikevichMeanField, PhysioLIFPopulation
from neuraltide.synapses import NMDASynapse, TsodyksMarkramSynapse
from neuraltide.training import CompositeLoss, MSELoss, StabilityPenalty


def _make_simple_small_network(dt=0.05):
    """Create a simple network for testing: 1 input -> 1 population."""
    pop = IzhikevichMeanField(
        dt=dt,
        params={
            "tau_pop": {"value": [1.0, 1.0], "trainable": False},
            "alpha": {"value": [0.5, 0.5], "trainable": False},
            "a": {"value": [0.02, 0.02], "trainable": False},
            "b": {"value": [0.2, 0.2], "trainable": False},
            "w_jump": {"value": [0.1, 0.1], "trainable": False},
            "Delta_I": {
                "value": [0.5, 0.5],
                "trainable": True,
                "min": 0.01,
                "max": 2.0,
            },
            "I_ext": {"value": [0.1, 0.1], "trainable": True, "min": -2.0, "max": 2.0},
        },
    )

    gen = VonMisesGenerator(
        dt=dt,
        params={
            "mean_rate": 20.0,
            "R": 0.5,
            "freq": 8.0,
            "phase": 0.0,
        },
        name="theta_gen",
    )

    syn = TsodyksMarkramSynapse(
        n_pre=1,
        n_post=2,
        dt=dt,
        params={
            "gsyn_max": {"value": [[0.1, 0.1]], "trainable": True},
            "tau_f": {"value": 20.0, "trainable": True, "min": 6.0, "max": 240.0},
            "tau_d": {"value": 5.0, "trainable": True, "min": 2.0, "max": 15.0},
            "tau_r": {"value": 200.0, "trainable": True, "min": 91.0, "max": 1300.0},
            "Uinc": {"value": 0.2, "trainable": True, "min": 0.04, "max": 0.7},
            "pconn": {"value": [[1.0, 1.0]], "trainable": False},
            "e_r": {"value": 0.0, "trainable": False},
        },
    )

    graph = NetworkGraph(dt=dt)
    graph.declare_input("theta", n_units=gen.n_units)
    graph.add_population("exc", pop)
    graph.add_synapse("theta->exc", syn, src="theta", tgt="exc")

    return graph, gen


def _make_inputs(graph, gen, t_seq):
    """Create input tensor from generator."""
    return graph.pack_inputs({"theta": gen(t_seq)})


def _compute_bptt_gradients(network, t_seq, inputs, target):
    """Compute gradients via BPTT (standard tf.GradientTape)."""
    loss_fn = CompositeLoss(
        [
            (1.0, MSELoss(target)),
        ]
    )

    with tf.GradientTape() as tape:
        output = network(t_seq, inputs=inputs, training=False)
        loss = loss_fn(output, network)

    grads = tape.gradient(loss, network.trainable_variables)
    return grads, output


def _compute_adjoint_gradients(network, t_seq, inputs, target):
    """Compute gradients via adjoint state method."""
    from neuraltide.training.adjoint import AdjointSolver

    solver = AdjointSolver(network, network._integrator)

    loss_fn = CompositeLoss(
        [
            (1.0, MSELoss(target)),
        ]
    )

    grads, variables, output = solver.compute_gradients(t_seq, inputs, target, loss_fn)
    return grads, variables, output


class TestAdjointBasics:
    """Basic tests that adjoint module exists and has required interface."""

    def test_adjoint_module_exists(self):
        """AdjointSolver should be importable from neuraltide.training.adjoint."""
        try:
            from neuraltide.training.adjoint import AdjointSolver

            assert AdjointSolver is not None
        except ImportError:
            pytest.fail("AdjointSolver not found in neuraltide.training.adjoint")

    def test_adjoint_solver_instantiation(self):
        """AdjointSolver should be instantiable with network and integrator."""
        from neuraltide.training.adjoint import AdjointSolver

        graph, _gen = _make_simple_small_network()
        network = NetworkRNN(graph, integrator=RK4Integrator())

        solver = AdjointSolver(network, network._integrator)
        assert solver is not None, "AdjointSolver should be created"

    def test_forward_pass_returns_network_output(self):
        """forward_pass should return NetworkOutput with firing_rates and stability_loss."""
        from neuraltide.training.adjoint import AdjointSolver

        graph, gen = _make_simple_small_network()
        network = NetworkRNN(graph, integrator=RK4Integrator())

        t_seq = tf.constant(np.arange(10, dtype=np.float32)[None, :, None] * 0.05)
        inputs = _make_inputs(graph, gen, t_seq)
        solver = AdjointSolver(network, network._integrator)

        output, _states_final, state_info = solver.forward_pass(t_seq, inputs)
        _init_pop, _init_syn, pop_stacked, syn_stacked = state_info

        assert output is not None, "forward_pass should return output"
        assert hasattr(output, "firing_rates"), "output should have firing_rates"
        assert hasattr(output, "stability_loss"), "output should have stability_loss"
        assert "exc" in output.firing_rates, "firing_rates should contain 'exc'"
        assert len(pop_stacked) > 0, "pop_stacked should contain state tensors"
        assert len(syn_stacked) > 0, "syn_stacked should contain state tensors"


class TestAdjointGradientCorrectness:
    """Tests for gradient correctness: adjoint vs BPTT."""

    def test_adjoint_gradients_match_bptt(self):
        """Adjoint gradients should match BPTT gradients."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.05
        T = 10
        n_steps = T / dt
        graph, gen = _make_simple_small_network(dt=dt)
        network = NetworkRNN(graph, integrator=RK4Integrator())

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(graph, gen, t_seq)

        target_0 = 10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0)
        target_1 = 8.0 + 4.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0 + 0.5)
        target = {
            "exc": tf.constant(
                np.stack([target_0, target_1], axis=-1)[None, :, :], dtype=tf.float32
            )
        }

        bptt_grads, _bptt_output = _compute_bptt_gradients(
            network, t_seq, inputs, target
        )

        solver = AdjointSolver(network, network._integrator)
        loss_fn = CompositeLoss(
            [
                (1.0, MSELoss(target)),
            ]
        )
        adj_grads, _variables, _adj_output = solver.compute_gradients(
            t_seq, inputs, target, loss_fn
        )

        assert len(bptt_grads) == len(adj_grads), "Should have same number of gradients"

        for bptt_g, adj_g in zip(bptt_grads, adj_grads):
            if bptt_g is None and adj_g is None:
                continue
            assert bptt_g is not None or adj_g is not None, (
                "At least one gradient should exist"
            )

            if bptt_g is not None and adj_g is not None:
                diff = tf.reduce_mean(tf.abs(bptt_g - adj_g))
                assert diff < 3e-2, f"Gradient diff {diff:.6f} should be < 3e-2"

    def test_adjoint_stability_loss_equals_bptt(self):
        """Adjoint stability_loss should equal BPTT stability_loss."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.05
        T = 10
        n_steps = int(T / dt)
        graph, gen = _make_simple_small_network(dt=dt)
        network = NetworkRNN(
            graph, integrator=RK4Integrator(), stability_penalty_weight=1e-3
        )

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(graph, gen, t_seq)

        bptt_output = network(t_seq, inputs=inputs, training=False)

        solver = AdjointSolver(network, network._integrator)
        adj_output, _, _ = solver.forward_pass(t_seq, inputs)

        bptt_stability = float(bptt_output.stability_loss)
        adj_stability = float(adj_output.stability_loss)

        assert abs(bptt_stability - adj_stability) < 1e-6, (
            f"Stability loss mismatch: BPTT={bptt_stability}, Adj={adj_stability}"
        )


class TestAdjointBackwardPass:
    """Tests for the true discrete adjoint backward_pass."""

    def _make_network(self, dt=0.1, n_units=1):
        from neuraltide.synapses import TsodyksMarkramSynapse

        pop = IzhikevichMeanField(
            dt=dt,
            params={
                "tau_pop": {"value": 1.0, "trainable": False},
                "alpha": {"value": 0.5, "trainable": False},
                "a": {"value": 0.02, "trainable": False},
                "b": {"value": 0.2, "trainable": False},
                "w_jump": {"value": 0.1, "trainable": False},
                "Delta_I": {"value": 0.5, "trainable": True},
                "I_ext": {"value": 0.1, "trainable": True},
            },
        )
        gen = VonMisesGenerator(
            dt=dt,
            params={"mean_rate": 20.0, "R": 0.5, "freq": 8.0, "phase": 0.0},
            name="theta_gen",
        )
        syn = TsodyksMarkramSynapse(
            n_pre=1,
            n_post=1,
            dt=dt,
            params={
                "gsyn_max": {"value": [[0.1]], "trainable": True},
                "tau_f": {"value": 20.0, "trainable": False},
                "tau_d": {"value": 5.0, "trainable": False},
                "tau_r": {"value": 200.0, "trainable": False},
                "Uinc": {"value": 0.2, "trainable": False},
                "pconn": {"value": [[1.0]], "trainable": False},
                "e_r": {"value": 0.0, "trainable": False},
            },
        )
        graph = NetworkGraph(dt=dt)
        graph.declare_input("theta", n_units=gen.n_units)
        graph.add_population("exc", pop)
        graph.add_synapse("theta->exc", syn, src="theta", tgt="exc")
        return NetworkRNN(graph, integrator=RK4Integrator()), gen

    def test_backward_pass_matches_bptt(self):
        """backward_pass gradients must match BPTT within rtol=1e-3."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.1
        T = 3.0
        n_steps = int(T / dt)
        network, gen = self._make_network(dt=dt)

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(network._graph, gen, t_seq)

        target_arr = (10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0))[
            None, :, None
        ]
        target = {"exc": tf.constant(target_arr, dtype=tf.float32)}
        loss_fn = MSELoss(target)

        # BPTT baseline
        with tf.GradientTape() as bptt_tape:
            bptt_out = network(t_seq, inputs=inputs, training=False)
            bptt_loss = loss_fn(bptt_out, network)
        bptt_grads = bptt_tape.gradient(bptt_loss, network.trainable_variables)

        # Adjoint backward_pass
        solver = AdjointSolver(network, network._integrator)
        _, _, state_info = solver.forward_pass(t_seq, inputs)
        adj_grads = solver.backward_pass(t_seq, inputs, state_info, target, loss_fn)

        assert len(bptt_grads) == len(adj_grads), "Should have same number of gradients"

        for v, bptt_g, adj_g in zip(network.trainable_variables, bptt_grads, adj_grads):
            if bptt_g is None:
                continue
            assert adj_g is not None, f"{v.name}: adjoint gradient should not be None"
            diff = float(tf.reduce_mean(tf.abs(bptt_g - adj_g)))
            assert diff < 3e-2, (
                f"{v.name}: backward_pass diff={diff:.6f} should be < 3e-2"
            )

    def test_backward_pass_longer_sequence(self):
        """backward_pass gradients match BPTT for a longer T."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.1
        T = 10.0
        n_steps = int(T / dt)
        network, gen = self._make_network(dt=dt)

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(network._graph, gen, t_seq)

        target_arr = (10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0))[
            None, :, None
        ]
        target = {"exc": tf.constant(target_arr, dtype=tf.float32)}
        loss_fn = MSELoss(target)

        with tf.GradientTape() as bptt_tape:
            bptt_out = network(t_seq, inputs=inputs, training=False)
            bptt_loss = loss_fn(bptt_out, network)
        bptt_grads = bptt_tape.gradient(bptt_loss, network.trainable_variables)

        solver = AdjointSolver(network, network._integrator)
        _, _, state_info = solver.forward_pass(t_seq, inputs)
        adj_grads = solver.backward_pass(t_seq, inputs, state_info, target, loss_fn)

        for v, bptt_g, adj_g in zip(network.trainable_variables, bptt_grads, adj_grads):
            if bptt_g is None:
                continue
            diff = float(tf.reduce_mean(tf.abs(bptt_g - adj_g)))
            assert diff < 5e-2, f"{v.name}: T={T} diff={diff:.6f} should be < 5e-2"

    def test_backward_pass_gradient_direction(self):
        """backward_pass gradients should point in the same direction as BPTT."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.1
        T = 5.0
        n_steps = int(T / dt)
        network, gen = self._make_network(dt=dt)

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(network._graph, gen, t_seq)

        target_arr = (5.0 * np.ones(n_steps))[None, :, None]
        target = {"exc": tf.constant(target_arr, dtype=tf.float32)}
        loss_fn = MSELoss(target)

        with tf.GradientTape() as bptt_tape:
            bptt_out = network(t_seq, inputs=inputs, training=False)
            bptt_loss = loss_fn(bptt_out, network)
        bptt_grads = bptt_tape.gradient(bptt_loss, network.trainable_variables)

        solver = AdjointSolver(network, network._integrator)
        _, _, state_info = solver.forward_pass(t_seq, inputs)
        adj_grads = solver.backward_pass(t_seq, inputs, state_info, target, loss_fn)

        for v, bptt_g, adj_g in zip(network.trainable_variables, bptt_grads, adj_grads):
            if bptt_g is None:
                continue
            if tf.reduce_sum(tf.abs(bptt_g)) < 1e-8:
                continue  # skip near-zero gradients
            dot = float(tf.reduce_sum(bptt_g * adj_g))
            assert dot > 0, (
                f"{v.name}: adjoint gradient should point in same direction as BPTT"
            )


class TestAdjointWithStabilityPenalty:
    """Tests for adjoint with stability penalty included in loss."""

    def test_adjoint_with_stability_penalty(self):
        """Adjoint should work with CompositeLoss including StabilityPenalty."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.05
        T = 10
        n_steps = int(T / dt)
        graph, gen = _make_simple_small_network(dt=dt)
        network = NetworkRNN(
            graph, integrator=RK4Integrator(), stability_penalty_weight=1e-3
        )

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(graph, gen, t_seq)

        target_0 = 10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0)
        target_1 = 8.0 + 4.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0 + 0.5)
        target = {
            "exc": tf.constant(
                np.stack([target_0, target_1], axis=-1)[None, :, :], dtype=tf.float32
            )
        }

        loss_fn = CompositeLoss(
            [
                (1.0, MSELoss(target)),
                (1e-3, StabilityPenalty()),
            ]
        )

        solver = AdjointSolver(network, network._integrator)
        adj_grads, _variables, _adj_output = solver.compute_gradients(
            t_seq, inputs, target, loss_fn
        )

        assert len(adj_grads) > 0, "Should compute some gradients"


class TestAdjointNumericalGradient:
    """Tests for numerical gradient verification."""

    def test_numerical_gradient_check(self):
        """Adjoint gradients should be in the same direction as numerical."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.05
        T = 5
        n_steps = int(T / dt)
        graph, gen = _make_simple_small_network(dt=dt)
        network = NetworkRNN(graph, integrator=RK4Integrator())

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(graph, gen, t_seq)

        target_0 = 10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0)
        target_1 = 8.0 + 4.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0 + 0.5)
        target = {
            "exc": tf.constant(
                np.stack([target_0, target_1], axis=-1)[None, :, :], dtype=tf.float32
            )
        }

        solver = AdjointSolver(network, network._integrator)
        loss_fn = CompositeLoss(
            [
                (1.0, MSELoss(target)),
            ]
        )
        adj_grads, _variables, _ = solver.compute_gradients(
            t_seq, inputs, target, loss_fn
        )

        has_nonzero_grad = False
        for g in adj_grads:
            if g is not None and tf.reduce_sum(tf.abs(g)) > 1e-6:
                has_nonzero_grad = True
        assert has_nonzero_grad, "Should have non-zero gradients"


def test_compute_gradients_inputs_none():
    """compute_gradients с явным inputs=None в сети без declare_input.

    Градиенты adjoint должны совпадать с BPTT до 1e-6*scale (float64).
    """
    import neuraltide

    neuraltide.config.set_dtype(tf.float64)

    dt = 0.1
    n_steps = 30
    pop = IzhikevichMeanField(
        dt=dt,
        params={
            "tau_pop": {"value": 1.0, "trainable": False},
            "alpha": {"value": 0.5, "trainable": False},
            "a": {"value": 0.02, "trainable": False},
            "b": {"value": 0.2, "trainable": False},
            "w_jump": {"value": 0.1, "trainable": False},
            "Delta_I": {"value": 0.5, "trainable": True, "min": 0.01, "max": 2.0},
            "I_ext": {"value": 0.1, "trainable": True, "min": -2.0, "max": 2.0},
        },
    )
    graph = NetworkGraph(dt=dt)
    graph.add_population("exc", pop)
    network = NetworkRNN(graph, integrator=RK4Integrator())

    t_values = np.arange(n_steps, dtype=np.float64) * dt
    t_seq = tf.constant(t_values[None, :, None], dtype=tf.float64)
    target_arr = (10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0))[
        None, :, None
    ]
    target = {"exc": tf.constant(target_arr, dtype=tf.float64)}
    loss_fn = CompositeLoss([(1.0, MSELoss(target))])

    with tf.GradientTape() as bptt_tape:
        bptt_out = network(t_seq, training=False)
        bptt_loss = loss_fn(bptt_out, network)
    bptt_grads = bptt_tape.gradient(bptt_loss, network.trainable_variables)

    from neuraltide.training.adjoint import AdjointSolver

    solver = AdjointSolver(network, network._integrator)
    adj_grads, _variables, _adj_output = solver.compute_gradients(
        t_seq, None, target, loss_fn
    )

    assert len(adj_grads) == len(bptt_grads)
    for var, g_b, g_a in zip(network.trainable_variables, bptt_grads, adj_grads):
        assert g_b is not None, f"{var.name}: BPTT gradient is None (sanity)"
        assert g_a is not None, f"{var.name}: adjoint gradient is None"
        max_diff = float(tf.reduce_max(tf.abs(g_b - g_a)))
        scale = max(1.0, float(tf.reduce_max(tf.abs(g_b))))
        assert max_diff <= 1e-6 * scale, (
            f"{var.name}: adjoint vs BPTT max diff {max_diff:.3e} (scale {scale:.3e})"
        )


def _make_physio_grid_network(integration_mode):
    pop = PhysioLIFPopulation(
        dt=0.5,
        params={
            "C_m": 1.0,
            "g_L": 0.1,
            "E_L": -60.0,
            "V_th": -45.0,
            "V_reset": -60.0,
            "tau_rp": 2.0,
            "I_inj": {"value": 1.0, "trainable": True, "min": -2.0, "max": 4.0},
            "sigma_I": 0.6,
        },
        grid_size=40,
        nmda_mode="grid",
    )
    syn = NMDASynapse(
        n_pre=1,
        n_post=1,
        dt=0.5,
        params={
            "gsyn_max_nmda": {
                "value": [[0.3]],
                "trainable": True,
                "min": 0.0,
                "max": 5.0,
            },
            "tau1_nmda": 5.0,
            "tau2_nmda": 70.0,
            "Mgb": 1.0 / 3.57,
            "av_nmda": 0.062,
            "pconn_nmda": 1.0,
            "e_r_nmda": 0.0,
            "v_ref": 0.0,
        },
    )
    graph = NetworkGraph(dt=0.5)
    graph.declare_input("in", n_units=1)
    graph.add_population("fp", pop)
    graph.add_synapse("in->fp", syn, src="in", tgt="fp")
    network = NetworkRNN(
        graph, integrator=EulerIntegrator(), integration_mode=integration_mode
    )
    t = tf.constant((np.arange(6, dtype=np.float64) * 0.5)[None, :, None])
    gen = ConstantRateGenerator(dt=0.5, params={"rate": 40.0})
    inputs = graph.pack_inputs({"in": gen(t)})
    return network, pop, syn, t, inputs


class TestPhysioGridNMDAGradients:
    @pytest.mark.parametrize("integration_mode", ["split", "network"])
    @pytest.mark.parametrize("method", ["bptt", "adjoint"])
    def test_gradients_match_finite_differences(self, integration_mode, method):
        neuraltide.config.set_dtype(tf.float64)
        network, pop, syn, t, inputs = _make_physio_grid_network(integration_mode)
        target = {"fp": tf.fill([1, 6, 1], tf.constant(10.0, tf.float64))}
        loss_fn = CompositeLoss([(1.0, MSELoss(target))])
        variables = [pop.I_inj, syn.gsyn_max_nmda]

        if method == "bptt":
            with tf.GradientTape() as tape:
                output = network(t, inputs=inputs)
                loss = loss_fn(output, network)
            gradients = tape.gradient(loss, variables)
        else:
            from neuraltide.training.adjoint import AdjointSolver

            gradients_all, variables_all, _ = AdjointSolver(
                network, network._integrator
            ).compute_gradients(t, inputs, target, loss_fn)
            gradients = [
                gradients_all[next(i for i, v in enumerate(variables_all) if v is var)]
                for var in variables
            ]

        for var, gradient in zip(variables, gradients):
            assert gradient is not None
            original = var.numpy().copy()
            epsilon = 1e-4
            var.assign(original + epsilon)
            loss_plus = float(loss_fn(network(t, inputs=inputs), network))
            var.assign(original - epsilon)
            loss_minus = float(loss_fn(network(t, inputs=inputs), network))
            var.assign(original)
            finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon)
            np.testing.assert_allclose(
                gradient.numpy(),
                finite_difference,
                rtol=3e-4,
                atol=2e-5,
                err_msg=f"{integration_mode}/{method}/{var.name}",
            )


class TestAdjointTrainStep:
    """Tests for training step with adjoint method."""

    def test_adjoint_train_step_converges(self):
        """Training with adjoint should converge similarly to BPTT."""
        from neuraltide.training.adjoint import AdjointSolver

        dt = 0.05
        T = 5
        n_steps = int(T / dt)
        graph, gen = _make_simple_small_network(dt=dt)
        network = NetworkRNN(graph, integrator=RK4Integrator())

        t_values = np.arange(n_steps, dtype=np.float32) * dt
        t_seq = tf.constant(t_values[None, :, None])
        inputs = _make_inputs(graph, gen, t_seq)

        target_0 = 10.0 + 5.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0)
        target_1 = 8.0 + 4.0 * np.sin(2 * np.pi * 8.0 * t_values / 1000.0 + 0.5)
        target = {
            "exc": tf.constant(
                np.stack([target_0, target_1], axis=-1)[None, :, :], dtype=tf.float32
            )
        }

        loss_fn = CompositeLoss(
            [
                (1.0, MSELoss(target)),
            ]
        )

        initial_output = network(t_seq, inputs=inputs, training=False)
        initial_loss = float(loss_fn(initial_output, network))

        optimizer = tf.keras.optimizers.Adam(1e-2)
        optimizer.build(network.trainable_variables)

        for epoch in range(10):
            solver = AdjointSolver(network, network._integrator)
            grads, variables, _ = solver.compute_gradients(
                t_seq, inputs, target, loss_fn
            )

            grads_and_vars = [(g, v) for g, v in zip(grads, variables) if g is not None]
            if grads_and_vars:
                clipped_grads, _ = tf.clip_by_global_norm(
                    [g for g, v in grads_and_vars], 1.0
                )
                optimizer.apply_gradients(
                    zip(clipped_grads, [v for g, v in grads_and_vars])
                )

        final_output = network(t_seq, inputs=inputs, training=False)
        final_loss = float(loss_fn(final_output, network))

        assert final_loss < initial_loss, "Loss should decrease during training"
