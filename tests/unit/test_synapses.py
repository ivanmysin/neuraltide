import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.synapses import (
    CompositeSynapse,
    NMDASynapse,
    SecondOrderSynapse,
    StaticSynapse,
    TsodyksMarkramSynapse,
)


def _make_default_synapse_params(n_pre, n_post):
    return {
        "gsyn_max": np.ones((n_pre, n_post)) * 0.01,
        "tau_f": np.ones((n_pre, n_post)) * 100.0,
        "tau_d": np.ones((n_pre, n_post)) * 200.0,
        "tau_r": np.ones((n_pre, n_post)) * 10.0,
        "Uinc": np.ones((n_pre, n_post)) * 0.5,
        "pconn": np.ones((n_pre, n_post)),
        "e_r": np.zeros((n_pre, n_post)),
    }


def _make_default_nmda_params(n_pre, n_post):
    return {
        "gsyn_max_nmda": np.ones((n_pre, n_post)) * 0.01,
        "tau1_nmda": np.ones((n_pre, n_post)) * 5.0,
        "tau2_nmda": np.ones((n_pre, n_post)) * 70.0,
        "Mgb": np.ones((n_pre, n_post)) * 0.2,
        "av_nmda": np.ones((n_pre, n_post)) * 0.08,
        "pconn_nmda": np.ones((n_pre, n_post)),
        "e_r_nmda": np.zeros((n_pre, n_post)),
        "v_ref": np.zeros((n_pre, n_post)),
    }


def _make_default_static_params(n_pre, n_post):
    return {
        "gsyn_max": np.ones((n_pre, n_post)) * 0.01,
        "pconn": np.ones((n_pre, n_post)),
        "e_r": np.zeros((n_pre, n_post)),
    }


class TestTsodyksMarkramDerivatives:
    """Tests for TsodyksMarkramSynapse derivatives method."""

    def test_has_derivatives_method(self):
        """Synapse should have derivatives method."""
        n_pre, n_post = 2, 3
        params = _make_default_synapse_params(n_pre, n_post)
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=0.1, params=params)

        assert hasattr(syn, "derivatives"), "Synapse should have derivatives method"
        assert callable(syn.derivatives), "derivatives should be callable"

    def test_derivatives_shape(self):
        """derivatives should return list of same shape as state."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_synapse_params(n_pre, n_post)
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = syn.get_initial_state()
        pre_rate = tf.ones([1, n_pre])
        post_v = tf.zeros([1, n_post])

        derivs = syn.derivatives(state, pre_rate, post_v)

        assert len(derivs) == len(state), "derivatives should have same length as state"
        for d, s in zip(derivs, state):
            assert d.shape == s.shape, (
                f"Derivative shape {d.shape} should match state shape {s.shape}"
            )

    def test_derivatives_zero_input_no_change(self):
        """With zero input, derivatives should reflect decay."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_synapse_params(n_pre, n_post)
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.ones([n_pre, n_post]) * 0.5,
            tf.ones([n_pre, n_post]) * 0.1,
            tf.ones([n_pre, n_post]) * 0.2,
        ]
        pre_rate = tf.zeros([1, n_pre])
        post_v = tf.zeros([1, n_post])

        derivs = syn.derivatives(state, pre_rate, post_v)

        for d in derivs:
            assert not tf.reduce_any(tf.math.is_nan(d)), (
                "Derivatives should not contain NaN"
            )

    def test_derivatives_euler_integration(self):
        """Euler integration of derivatives should produce similar results to forward."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_synapse_params(n_pre, n_post)
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        pre_rate = tf.ones([1, n_pre]) * 100.0
        post_v = tf.zeros([1, n_post])

        state = syn.get_initial_state()
        target_state_fwd = None
        for _ in range(100):
            _current_dict, new_state = syn.forward(pre_rate, post_v, state, dt)
            target_state_fwd = new_state
            state = new_state

        state = syn.get_initial_state()
        for _ in range(100):
            derivs = syn.derivatives(state, pre_rate, post_v)
            new_state = [state[i] + dt * derivs[i] for i in range(len(state))]
            state = new_state

        for i in range(len(state)):
            diff = tf.reduce_mean(tf.abs(state[i] - target_state_fwd[i]))
            assert diff < 0.1, f"State {i}: Euler diff {diff:.4f} should be small"


class TestTsodyksMarkramForward:
    """Tests for TsodyksMarkramSynapse forward() (analytic one-step scheme)."""

    def test_tm_forward_release_uses_updated_u(self):
        """Релиз считается через U_new (обновлённый u), а не через U.

        Ручной одношаговый эталон в numpy: U_new = u_ + Uinc*(1-u_)*s,
        released = U_new * r_ * s, R_new = r_ - released, A_new = a_ + released
        (тайминг hippocampome). Совпадение с forward() до 1e-12 в float64.
        """
        neuraltide.config.set_dtype(tf.float64)
        n_pre, n_post = 1, 1
        dt = 1.0
        R0, U0, A0 = 0.8, 0.1, 0.05
        tau_f, tau_d, tau_r = 100.0, 200.0, 10.0
        Uinc = 0.5
        s = 0.1  # FRpre_normed = pconn * dt * pre_rate / 1000
        pre_rate = 100.0  # при pconn=1, dt=1: 1 * 1 * 100 / 1000 = 0.1

        params = {
            "gsyn_max": np.ones((n_pre, n_post)) * 0.01,
            "tau_f": np.ones((n_pre, n_post)) * tau_f,
            "tau_d": np.ones((n_pre, n_post)) * tau_d,
            "tau_r": np.ones((n_pre, n_post)) * tau_r,
            "Uinc": np.ones((n_pre, n_post)) * Uinc,
            "pconn": np.ones((n_pre, n_post)),
            "e_r": np.zeros((n_pre, n_post)),
        }
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.constant([[[R0]]], dtype=tf.float64),
            tf.constant([[[U0]]], dtype=tf.float64),
            tf.constant([[[A0]]], dtype=tf.float64),
        ]
        pre_rate_t = tf.constant([[pre_rate]], dtype=tf.float64)
        post_v_t = tf.zeros([1, n_post], dtype=tf.float64)

        _, new_state = syn.forward(pre_rate_t, post_v_t, state, dt)

        # Ручной numpy-эталон
        a_ = A0 * np.exp(-dt / tau_d)
        tau1r = tau_d / (tau_d - tau_r)
        r_ = 1.0 + (R0 - 1.0 + tau1r * A0) * np.exp(-dt / tau_r) - tau1r * A0
        u_ = U0 * np.exp(-dt / tau_f)
        U_new_ref = u_ + Uinc * (1.0 - u_) * s
        released_ref = U_new_ref * r_ * s
        R_new_ref = r_ - released_ref
        A_new_ref = a_ + released_ref

        R_new, U_new, A_new = [t.numpy() for t in new_state]
        np.testing.assert_allclose(U_new, U_new_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(R_new, R_new_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(A_new, A_new_ref, rtol=1e-12, atol=1e-12)


class TestNMDADerivatives:
    """Tests for NMDASynapse derivatives method."""

    def test_has_derivatives_method(self):
        """Synapse should have derivatives method."""
        n_pre, n_post = 2, 3
        params = _make_default_nmda_params(n_pre, n_post)
        syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=0.1, params=params)

        assert hasattr(syn, "derivatives"), "Synapse should have derivatives method"
        assert callable(syn.derivatives), "derivatives should be callable"

    def test_derivatives_shape(self):
        """derivatives should return list of same shape as state."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_nmda_params(n_pre, n_post)
        syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = syn.get_initial_state()
        pre_rate = tf.ones([1, n_pre])
        post_v = tf.zeros([1, n_post])

        derivs = syn.derivatives(state, pre_rate, post_v)

        assert len(derivs) == len(state), "derivatives should have same length as state"
        for d, s in zip(derivs, state):
            assert d.shape == s.shape, (
                f"Derivative shape {d.shape} should match state shape {s.shape}"
            )

    def test_derivatives_euler_integration(self):
        """Euler integration of derivatives should track forward closely.

        forward() — полу-неявный Эйлер той же ОДУ (drive-терм без dt,
        ≡ derivatives), поэтому расхождение с явным Эйлером derivatives
        за 100 шагов — только O(dt²) на шаг (~1e-4), а не O(dt).
        """
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_nmda_params(n_pre, n_post)
        syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        pre_rate = tf.ones([1, n_pre]) * 100.0
        post_v = tf.zeros([1, n_post])

        state = syn.get_initial_state()
        target_state_fwd = None
        for _ in range(100):
            _current_dict, new_state = syn.forward(pre_rate, post_v, state, dt)
            target_state_fwd = new_state
            state = new_state

        state = syn.get_initial_state()
        for _ in range(100):
            derivs = syn.derivatives(state, pre_rate, post_v)
            new_state = [state[i] + dt * derivs[i] for i in range(len(state))]
            state = new_state

        for i in range(len(state)):
            diff = tf.reduce_mean(tf.abs(state[i] - target_state_fwd[i]))
            assert diff < 1e-2, f"State {i}: Euler diff {diff:.6f} should be small"


class TestNMDAForward:
    """Tests for NMDASynapse forward() (semi-implicit Euler of the same ODE)."""

    def test_nmda_forward_matches_euler_step(self):
        """forward() ≡ один шаг полу-неявного Эйлера той же ОДУ, что derivatives().

        Ручной numpy-эталон: s = pconn·rate/1000 (частота в кГц, БЕЗ dt);
        d_new = d + dt·(s − g − (τ1+τ2)·d)/(τ1·τ2); g_new = g + dt·d_new;
        токи — через compute_current([g_new, d_new], ...).
        Совпадение с forward() до 1e-12 в float64.
        """
        neuraltide.config.set_dtype(tf.float64)
        n_pre, n_post = 2, 3
        dt = 0.1
        g0 = np.array([[0.20, 0.05, 0.10], [0.00, 0.30, 0.15]], dtype=np.float64)
        d0 = np.array([[0.010, -0.020, 0.030], [0.005, 0.000, 0.020]], dtype=np.float64)
        rate = np.array([[120.0, 80.0]], dtype=np.float64)  # [1, n_pre], Гц
        post_v = np.array([[-65.0, -50.0, -70.0]], dtype=np.float64)
        pconn = np.full((n_pre, n_post), 0.7)
        tau1 = np.full((n_pre, n_post), 5.0)
        tau2 = np.full((n_pre, n_post), 70.0)
        params = {
            "gsyn_max_nmda": np.full((n_pre, n_post), 0.02),
            "tau1_nmda": tau1,
            "tau2_nmda": tau2,
            "Mgb": np.full((n_pre, n_post), 0.2),
            "av_nmda": np.full((n_pre, n_post), 0.08),
            "pconn_nmda": pconn,
            "e_r_nmda": np.zeros((n_pre, n_post)),
            "v_ref": np.zeros((n_pre, n_post)),
        }
        syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.constant(g0[None], dtype=tf.float64),
            tf.constant(d0[None], dtype=tf.float64),
        ]
        pre_rate_t = tf.constant(rate, dtype=tf.float64)
        post_v_t = tf.constant(post_v, dtype=tf.float64)

        currents, new_state = syn.forward(pre_rate_t, post_v_t, state, dt)

        # Ручной numpy-эталон: drive-терм — частота в кГц (без множителя dt).
        s_input = pconn * (rate[0][:, None] / 1000.0)  # [n_pre, n_post]
        d_new_ref = d0 + dt * (s_input - g0 - (tau1 + tau2) * d0) / (tau1 * tau2)
        g_new_ref = g0 + dt * d_new_ref

        np.testing.assert_allclose(
            new_state[0].numpy()[0], g_new_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            new_state[1].numpy()[0], d_new_ref, rtol=1e-12, atol=1e-12
        )

        ref_currents = syn.compute_current(
            [
                tf.constant(g_new_ref[None], dtype=tf.float64),
                tf.constant(d_new_ref[None], dtype=tf.float64),
            ],
            pre_rate_t,
            post_v_t,
        )
        np.testing.assert_allclose(
            currents["I_syn"].numpy(),
            ref_currents["I_syn"].numpy(),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            currents["g_syn"].numpy(),
            ref_currents["g_syn"].numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_nmda_forward_clamps_tiny_tau(self):
        """forward() клампит tau к 1e-6 (согласовано с derivatives()).

        tau1_nmda=0.0 → результат конечен и совпадает с ручным
        полу-неявным шагом Эйлера, где tau клампятся к 1e-6.
        """
        neuraltide.config.set_dtype(tf.float64)
        n_pre, n_post = 2, 3
        dt = 0.1
        g0 = np.array([[0.20, 0.05, 0.10], [0.00, 0.30, 0.15]], dtype=np.float64)
        d0 = np.array([[0.010, -0.020, 0.030], [0.005, 0.000, 0.020]], dtype=np.float64)
        rate = np.array([[120.0, 80.0]], dtype=np.float64)  # [1, n_pre], Гц
        post_v = np.array([[-65.0, -50.0, -70.0]], dtype=np.float64)
        pconn = np.full((n_pre, n_post), 0.7)
        tau1 = np.zeros((n_pre, n_post))  # экстремально малый time constant
        tau2 = np.full((n_pre, n_post), 70.0)
        params = {
            "gsyn_max_nmda": np.full((n_pre, n_post), 0.02),
            "tau1_nmda": tau1,
            "tau2_nmda": tau2,
            "Mgb": np.full((n_pre, n_post), 0.2),
            "av_nmda": np.full((n_pre, n_post), 0.08),
            "pconn_nmda": pconn,
            "e_r_nmda": np.zeros((n_pre, n_post)),
            "v_ref": np.zeros((n_pre, n_post)),
        }
        syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.constant(g0[None], dtype=tf.float64),
            tf.constant(d0[None], dtype=tf.float64),
        ]
        pre_rate_t = tf.constant(rate, dtype=tf.float64)
        post_v_t = tf.constant(post_v, dtype=tf.float64)

        currents, new_state = syn.forward(pre_rate_t, post_v_t, state, dt)

        # Ручной numpy-эталон с клампленными tau (как в derivatives()).
        tau1_c = np.maximum(tau1, 1e-6)
        tau2_c = np.maximum(tau2, 1e-6)
        s_input = pconn * (rate[0][:, None] / 1000.0)  # [n_pre, n_post]
        d_new_ref = d0 + dt * (s_input - g0 - (tau1_c + tau2_c) * d0) / (
            tau1_c * tau2_c
        )
        g_new_ref = g0 + dt * d_new_ref

        for t in new_state + [currents["I_syn"], currents["g_syn"]]:
            assert np.all(np.isfinite(t.numpy())), "forward() должен быть конечен"

        np.testing.assert_allclose(
            new_state[0].numpy()[0], g_new_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            new_state[1].numpy()[0], d_new_ref, rtol=1e-12, atol=1e-12
        )


class TestSecondOrderForward:
    """Tests for SecondOrderSynapse forward() (semi-implicit Euler of the ODE)."""

    def test_second_order_forward_matches_euler_step(self):
        """forward() ≡ один шаг полу-неявного Эйлера той же ОДУ, что derivatives().

        Ручной numpy-эталон: s = pconn·rate/1000 (частота в кГц, БЕЗ dt);
        dg_new = dg + dt·(s − (τ1+τ2)·dg − g)/(τ1·τ2); g_new = g + dt·dg_new;
        токи — через compute_current([g_new, dg_new], ...).
        Совпадение с forward() до 1e-12 в float64.
        """
        neuraltide.config.set_dtype(tf.float64)
        n_pre, n_post = 2, 3
        dt = 0.1
        g0 = np.array([[0.20, 0.05, 0.10], [0.00, 0.30, 0.15]], dtype=np.float64)
        dg0 = np.array(
            [[0.010, -0.020, 0.030], [0.005, 0.000, 0.020]], dtype=np.float64
        )
        rate = np.array([[120.0, 80.0]], dtype=np.float64)  # [1, n_pre], Гц
        post_v = np.array([[-65.0, -50.0, -70.0]], dtype=np.float64)
        pconn = np.full((n_pre, n_post), 0.7)
        tau1 = np.full((n_pre, n_post), 3.0)
        tau2 = np.full((n_pre, n_post), 10.0)
        params = {
            "gsyn_max": np.full((n_pre, n_post), 0.5),
            "tau1": tau1,
            "tau2": tau2,
            "pconn": pconn,
            "e_r": np.full((n_pre, n_post), 1.0),
        }
        syn = SecondOrderSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.constant(g0[None], dtype=tf.float64),
            tf.constant(dg0[None], dtype=tf.float64),
        ]
        pre_rate_t = tf.constant(rate, dtype=tf.float64)
        post_v_t = tf.constant(post_v, dtype=tf.float64)

        currents, new_state = syn.forward(pre_rate_t, post_v_t, state, dt)

        # Ручной numpy-эталон: drive-терм — частота в кГц (без множителя dt).
        s_input = pconn * (rate[0][:, None] / 1000.0)  # [n_pre, n_post]
        dg_new_ref = dg0 + dt * (s_input - (tau1 + tau2) * dg0 - g0) / (tau1 * tau2)
        g_new_ref = g0 + dt * dg_new_ref

        np.testing.assert_allclose(
            new_state[0].numpy()[0], g_new_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            new_state[1].numpy()[0], dg_new_ref, rtol=1e-12, atol=1e-12
        )

        ref_currents = syn.compute_current(
            [
                tf.constant(g_new_ref[None], dtype=tf.float64),
                tf.constant(dg_new_ref[None], dtype=tf.float64),
            ],
            pre_rate_t,
            post_v_t,
        )
        np.testing.assert_allclose(
            currents["I_syn"].numpy(),
            ref_currents["I_syn"].numpy(),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            currents["g_syn"].numpy(),
            ref_currents["g_syn"].numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_second_order_forward_clamps_tiny_tau(self):
        """forward() клампит tau к 1e-6 (согласовано с derivatives()).

        tau1=0.0 → результат конечен и совпадает с ручным полу-неявным
        шагом Эйлера, где tau клампятся к 1e-6.
        """
        neuraltide.config.set_dtype(tf.float64)
        n_pre, n_post = 2, 3
        dt = 0.1
        g0 = np.array([[0.20, 0.05, 0.10], [0.00, 0.30, 0.15]], dtype=np.float64)
        dg0 = np.array(
            [[0.010, -0.020, 0.030], [0.005, 0.000, 0.020]], dtype=np.float64
        )
        rate = np.array([[120.0, 80.0]], dtype=np.float64)  # [1, n_pre], Гц
        post_v = np.array([[-65.0, -50.0, -70.0]], dtype=np.float64)
        pconn = np.full((n_pre, n_post), 0.7)
        tau1 = np.zeros((n_pre, n_post))  # экстремально малый time constant
        tau2 = np.full((n_pre, n_post), 10.0)
        params = {
            "gsyn_max": np.full((n_pre, n_post), 0.5),
            "tau1": tau1,
            "tau2": tau2,
            "pconn": pconn,
            "e_r": np.full((n_pre, n_post), 1.0),
        }
        syn = SecondOrderSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = [
            tf.constant(g0[None], dtype=tf.float64),
            tf.constant(dg0[None], dtype=tf.float64),
        ]
        pre_rate_t = tf.constant(rate, dtype=tf.float64)
        post_v_t = tf.constant(post_v, dtype=tf.float64)

        currents, new_state = syn.forward(pre_rate_t, post_v_t, state, dt)

        # Ручной numpy-эталон с клампленными tau (как в derivatives()).
        tau1_c = np.maximum(tau1, 1e-6)
        tau2_c = np.maximum(tau2, 1e-6)
        s_input = pconn * (rate[0][:, None] / 1000.0)  # [n_pre, n_post]
        dg_new_ref = dg0 + dt * (s_input - (tau1_c + tau2_c) * dg0 - g0) / (
            tau1_c * tau2_c
        )
        g_new_ref = g0 + dt * dg_new_ref

        for t in new_state + [currents["I_syn"], currents["g_syn"]]:
            assert np.all(np.isfinite(t.numpy())), "forward() должен быть конечен"

        np.testing.assert_allclose(
            new_state[0].numpy()[0], g_new_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            new_state[1].numpy()[0], dg_new_ref, rtol=1e-12, atol=1e-12
        )


class TestStaticSynapseDerivatives:
    """Tests for StaticSynapse derivatives method."""

    def test_has_derivatives_method(self):
        """Synapse should have derivatives method."""
        n_pre, n_post = 2, 3
        params = _make_default_static_params(n_pre, n_post)
        syn = StaticSynapse(n_pre=n_pre, n_post=n_post, dt=0.1, params=params)

        assert hasattr(syn, "derivatives"), "Synapse should have derivatives method"
        assert callable(syn.derivatives), "derivatives should be callable"

    def test_derivatives_returns_empty_or_zero(self):
        """Static synapse with no state should return empty derivatives."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_static_params(n_pre, n_post)
        syn = StaticSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = []
        pre_rate = tf.ones([1, n_pre])
        post_v = tf.zeros([1, n_post])

        derivs = syn.derivatives(state, pre_rate, post_v)

        assert len(derivs) == 0, "Static synapse should have empty derivatives"

    @pytest.mark.parametrize("dt", [0.1, 0.5, 1.0])
    def test_static_forward_matches_compute_current(self, dt):
        """forward() and compute_current() give identical frequency-scaled current.

        FRpre_normed = pconn * (pre_firing_rate / 1000) — no dt factor.
        With pre=100 Hz, gsyn_max=1, pconn=1, e_r=0.5, post_v=0.1:
        I_syn = 1 * (100/1000) * (0.5 - 0.1) = 0.040, g_syn = 0.1.
        """
        n_pre, n_post = 1, 1
        params = {
            "gsyn_max": np.ones((n_pre, n_post)),
            "pconn": np.ones((n_pre, n_post)),
            "e_r": np.full((n_pre, n_post), 0.5),
        }
        syn = StaticSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        state = syn.get_initial_state()
        pre_rate = tf.ones([1, n_pre]) * 100.0
        post_v = tf.ones([1, n_post]) * 0.1

        fwd_currents, new_state = syn.forward(pre_rate, post_v, state, dt)
        cc_currents = syn.compute_current(state, pre_rate, post_v)

        assert new_state == [], "Static synapse should not change state"
        np.testing.assert_allclose(fwd_currents["I_syn"].numpy(), 0.040, rtol=1e-6)
        np.testing.assert_allclose(cc_currents["I_syn"].numpy(), 0.040, rtol=1e-6)
        np.testing.assert_allclose(
            fwd_currents["g_syn"].numpy(), cc_currents["g_syn"].numpy(), rtol=1e-6
        )
        np.testing.assert_allclose(fwd_currents["g_syn"].numpy(), 0.1, rtol=1e-6)


class TestCompositeSynapseDerivatives:
    """Tests for CompositeSynapse derivatives method."""

    def test_has_derivatives_method(self):
        """Synapse should have derivatives method."""
        n_pre, n_post = 2, 3

        tm_params = _make_default_synapse_params(n_pre, n_post)
        tm_syn = TsodyksMarkramSynapse(
            n_pre=n_pre, n_post=n_post, dt=0.1, params=tm_params
        )

        nmda_params = _make_default_nmda_params(n_pre, n_post)
        nmda_syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=0.1, params=nmda_params)

        composite = CompositeSynapse(
            n_pre=n_pre,
            n_post=n_post,
            dt=0.1,
            components=[("tm", tm_syn), ("nmda", nmda_syn)],
        )

        assert hasattr(composite, "derivatives"), (
            "CompositeSynapse should have derivatives method"
        )
        assert callable(composite.derivatives), "derivatives should be callable"

    def test_derivatives_shape(self):
        """derivatives should return list matching combined state size."""
        n_pre, n_post = 2, 3

        tm_params = _make_default_synapse_params(n_pre, n_post)
        tm_syn = TsodyksMarkramSynapse(
            n_pre=n_pre, n_post=n_post, dt=0.1, params=tm_params
        )

        nmda_params = _make_default_nmda_params(n_pre, n_post)
        nmda_syn = NMDASynapse(n_pre=n_pre, n_post=n_post, dt=0.1, params=nmda_params)

        composite = CompositeSynapse(
            n_pre=n_pre,
            n_post=n_post,
            dt=0.1,
            components=[("tm", tm_syn), ("nmda", nmda_syn)],
        )

        state = composite.get_initial_state()
        pre_rate = tf.ones([1, n_pre])
        post_v = tf.zeros([1, n_post])

        derivs = composite.derivatives(state, pre_rate, post_v)

        assert len(derivs) == len(state), "derivatives should have same length as state"
        for d, s in zip(derivs, state):
            assert d.shape == s.shape, (
                f"Derivative shape {d.shape} should match state shape {s.shape}"
            )


class TestSynapseIntegratorInterface:
    """Test that synapses can be integrated like populations."""

    def test_synapse_integrator_interface(self):
        """Synapse should work with integrator.step_synapse interface."""
        n_pre, n_post = 2, 3
        dt = 0.1
        params = _make_default_synapse_params(n_pre, n_post)
        syn = TsodyksMarkramSynapse(n_pre=n_pre, n_post=n_post, dt=dt, params=params)

        pre_rate = tf.ones([1, n_pre]) * 50.0
        post_v = tf.zeros([1, n_post])

        state = syn.get_initial_state()

        integrator = EulerIntegrator()
        new_state, local_error = integrator.step_synapse(
            syn, state, pre_rate, post_v, dt
        )

        assert len(new_state) == len(state), "New state should have same length"
        assert local_error is not None, "Local error should be returned"
