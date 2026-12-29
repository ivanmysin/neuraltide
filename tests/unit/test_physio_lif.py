import numpy as np
import pytest
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import erfcx

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.physio_lif import PhysioLIFPopulation

# Канонические параметры физиологического LIF (образец PhasePrecession/lif_model.py):
# C_m=1.0, g_L=0.1, E_L=-60, V_th=-45, V_reset=-60, tau_rp=2.0, sigma_I=0.6.
# tau_m = C_m/g_L = 10 мс, V_ss = E_L + I_inj/g_L.


@pytest.fixture
def physio_params():
    return {
        "C_m": {"value": 1.0, "trainable": False},
        "g_L": {"value": 0.1, "trainable": False},
        "E_L": {"value": -60.0, "trainable": False},
        "V_th": {"value": -45.0, "trainable": False},
        "V_reset": {"value": -60.0, "trainable": False},
        "tau_rp": {"value": 2.0, "trainable": False},
        "I_inj": {"value": 1.0, "trainable": False},
        "sigma_I": {"value": 0.6, "trainable": False},
    }


def lif_stationary_rate(
    i_total, sigma_i, c_m=1.0, g_l=0.1, e_l=-60.0, v_th=-45.0, v_reset=-60.0, tau_rp=2.0
):
    """Стационарная частота LIF через уравнение (21) Brunel (2000):
    физиологический FP сводится к OU с tau_m = C_m/g_L,
    mu = E_L + I_total/g_L, sigma = sigma_I/sqrt(g_L*C_m)."""
    tau_m = c_m / g_l
    mu = e_l + i_total / g_l
    sigma = sigma_i / np.sqrt(g_l * c_m)
    y_r = (v_reset - mu) / sigma
    y_th = (v_th - mu) / sigma
    integral, _ = quad(lambda u: erfcx(-u), y_r, y_th, epsabs=1e-12)
    nu_ms = 1.0 / (tau_rp + tau_m * np.sqrt(np.pi) * integral)
    return 1000.0 * nu_ms


def make_step_fn(pop):
    integrator = EulerIntegrator()
    zero = tf.zeros([1, 1], dtype=tf.float32)
    syn = {"I_syn": zero, "g_syn": zero}

    @tf.function
    def step_n(state, n):
        for _ in tf.range(n):
            state, _ = integrator.step(pop, state, syn)
        return state

    return step_n


class TestPhysioLIFPopulation:
    def test_missing_param_raises(self):
        with pytest.raises(ValueError, match="required parameter"):
            PhysioLIFPopulation(dt=0.5, params={"C_m": 1.0, "g_L": 0.1})

    def test_v_min_default_is_v_reset(self, physio_params):
        """Домен по умолчанию — [V_reset, V_th] (ловушка №1 troubleshooting)."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=300)
        assert pop.v_min == -60.0
        assert pop.v_max == -45.0
        assert pop.dV == pytest.approx(15.0 / 299.0)

    def test_explicit_v_min_and_reset_index(self, physio_params):
        pop = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=300, v_min=-80.0
        )
        assert pop.v_min == -80.0
        assert pop._reset_index == round((-60.0 - (-80.0)) / pop.dV)

    def test_state_size(self, physio_params):
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=300)
        assert pop.state_size == [
            tf.TensorShape([1, 300]),
            tf.TensorShape([1, 1]),
            tf.TensorShape([1, 4]),  # tau_rp/dt = 2/0.5
        ]

    def test_initial_state_normalization(self, physio_params):
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=300)
        state = pop.get_initial_state()
        assert len(state) == 3
        P, p_r, buf = state
        assert P.shape == (1, 300)
        assert p_r.shape == (1, 1)
        assert buf.shape == (1, 4)
        mass = np.sum(P.numpy()) * pop.dV + p_r.numpy()[0, 0]
        assert mass == pytest.approx(1.0, abs=1e-5)
        assert P.numpy()[0, -1] == 0.0  # поглощающий узел на пороге

    def test_initial_state_center_at_v_ss(self, physio_params):
        """Центр начальной гауссианы — V_ss = E_L + I_inj/g_L (внутри сетки)."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=300)
        state = pop.get_initial_state()
        dV = tf.constant(pop.dV, dtype=state[0].dtype)
        v_mean = float((tf.reduce_sum(pop._v_grid * state[0], axis=-1) * dV).numpy()[0])
        # V_ss = -60 + 1.0/0.1 = -50 мВ
        assert v_mean == pytest.approx(-50.0, abs=0.5)

    def test_fp_coefficients_mapping(self):
        """float64: alpha=(g_L*E_L+I_inj+I_syn)/C_m, beta=g_L/C_m,
        D=sigma_I^2/(2*C_m^2)."""
        neuraltide.config.set_dtype(tf.float64)
        params = {
            "C_m": 1.0,
            "g_L": 0.1,
            "E_L": -60.0,
            "V_th": -45.0,
            "V_reset": -60.0,
            "tau_rp": 2.0,
            "I_inj": 1.0,
            "sigma_I": 0.6,
        }
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=64)
        i_syn = tf.constant([[0.5]], dtype=tf.float64)
        syn = {"I_syn": i_syn, "g_syn": tf.zeros([1, 1], dtype=tf.float64)}
        alpha, beta, D = pop._fp_coefficients(syn, tf.float64)
        assert alpha.shape == (1,)
        assert float(alpha.numpy()[0]) == pytest.approx(
            (0.1 * -60.0 + 1.0 + 0.5) / 1.0, rel=1e-12
        )
        assert float(beta.numpy()) == pytest.approx(0.1, rel=1e-12)
        assert float(D.numpy()) == pytest.approx(0.36 / 2.0, rel=1e-12)

    def test_g_syn_does_not_enter_drift(self, physio_params):
        """g_syn НЕ входит в коэффициенты (current-only, фаза 1):
        при том же I_syn результат не зависит от g_syn."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        state = pop.get_initial_state()
        i_syn = tf.constant([[0.3]], dtype=tf.float32)
        syn_a = {"I_syn": i_syn, "g_syn": tf.zeros([1, 1], dtype=tf.float32)}
        syn_b = {"I_syn": i_syn, "g_syn": tf.ones([1, 1], dtype=tf.float32)}
        d_a = pop.derivatives(state, syn_a)
        d_b = pop.derivatives(state, syn_b)
        for x, y in zip(d_a, d_b):
            np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=1e-6, atol=1e-9)

    def test_probability_conservation(self, physio_params):
        """Нормировка ∫P dV + p_r = 1 сохраняется на протяжении прогона."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=250)
        state = make_step_fn(pop)(pop.get_initial_state(), 2000)
        mass = np.sum(state[0].numpy()) * pop.dV + state[1].numpy()[0, 0]
        assert mass == pytest.approx(1.0, abs=1e-4)

    def test_stationary_rate_matches_brunel_analytic(self):
        """Установившаяся частота совпадает с уравнением (21) Brunel (2000),
        пересчитанным в физиологические единицы.

        Режим подобен тесту BrunelFokkerPlanck: V_ss на 2 мВ ниже порога,
        V_reset на 8 мВ ниже V_ss. Сверка с аналитикой надёжна в такой
        геометрии (ловушка №4 docs/troubleshooting.md: при малом σ_V и μ
        далеко ниже порога расхождение дискретной схемы с аналитикой
        растёт — это свойство FP-ядра, общее с BrunelFokkerPlanck).
        """
        params = {
            "C_m": 1.0,
            "g_L": 0.1,
            "E_L": -60.0,
            "V_th": -45.0,
            "V_reset": -55.0,
            "tau_rp": 2.0,
            "I_inj": 1.3,
            "sigma_I": 0.6,
        }
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=250)
        step_n = make_step_fn(pop)
        state = step_n(pop.get_initial_state(), 2400)  # 1200 мс прогрев
        integrator = EulerIntegrator()
        zero = tf.zeros([1, 1], dtype=tf.float32)
        syn = {"I_syn": zero, "g_syn": zero}
        rates = []
        for _ in range(400):  # 200 мс измерение
            state, _ = integrator.step(pop, state, syn)
            rates.append(pop.get_firing_rate(state).numpy()[0, 0])
        nu_sim = np.mean(rates)

        nu_ref = lif_stationary_rate(i_total=1.3, sigma_i=0.6, v_reset=-55.0)
        assert nu_sim == pytest.approx(nu_ref, rel=0.05)
        assert np.all(np.array(rates) >= 0.0)

    def test_synaptic_current_drives_rate(self, physio_params):
        """I_syn — ток (uA/cm^2): положительный ток повышает частоту."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=250)
        zero = tf.zeros([1, 1], dtype=tf.float32)
        rates = []
        for i_syn in (0.0, 0.5):
            integrator = EulerIntegrator()
            syn = {"I_syn": tf.constant([[i_syn]], dtype=tf.float32), "g_syn": zero}

            @tf.function
            def step_n(state, n, integrator=integrator, syn=syn):
                for _ in tf.range(n):
                    state, _ = integrator.step(pop, state, syn)
                return state

            state = step_n(pop.get_initial_state(), 1200)
            rates.append(pop.get_firing_rate(state).numpy()[0, 0])
        assert rates[1] > rates[0]

    def test_trainable_i_inj_gradient(self, physio_params):
        params = {
            **physio_params,
            "I_inj": {"value": 1.0, "trainable": True, "min": -2.0, "max": 4.0},
        }
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=100)
        integrator = EulerIntegrator()
        zero = tf.zeros([1, 1], dtype=tf.float32)
        syn = {"I_syn": zero, "g_syn": zero}
        with tf.GradientTape() as tape:
            state = pop.get_initial_state()
            for _ in range(10):
                state, _ = integrator.step(pop, state, syn)
            loss = tf.reduce_sum(pop.get_firing_rate(state))
        grads = tape.gradient(loss, pop.trainable_variables)
        assert len(grads) == 1
        assert grads[0] is not None
        assert np.all(np.isfinite(grads[0].numpy()))

    def test_observables(self, physio_params):
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        obs = pop.observables(pop.get_initial_state())
        assert "firing_rate" in obs
        assert "v_mean" in obs
        assert "p_refractory" in obs
        assert obs["firing_rate"].shape == (1, 1)
        assert obs["v_mean"].shape == (1, 1)

    def test_parameter_spec_units(self, physio_params):
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        spec = pop.parameter_spec
        assert spec["C_m"]["units"] == "uF/cm^2"
        assert spec["g_L"]["units"] == "mS/cm^2"
        assert spec["E_L"]["units"] == "mV"
        assert spec["V_th"]["units"] == "mV"
        assert spec["V_reset"]["units"] == "mV"
        assert spec["tau_rp"]["units"] == "ms"
        assert spec["I_inj"]["units"] == "uA/cm^2"
        assert spec["sigma_I"]["units"] == "uA/cm^2"
        assert set(spec) == {
            "C_m",
            "g_L",
            "E_L",
            "V_th",
            "V_reset",
            "tau_rp",
            "I_inj",
            "sigma_I",
        }

    def test_tf_function_compatible(self, physio_params):
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        zero = tf.zeros([1, 1], dtype=tf.float32)
        syn = {"I_syn": zero, "g_syn": zero}

        @tf.function
        def step(state):
            return pop.derivatives(state, syn)

        dP, dp_r, dbuf = step(pop.get_initial_state())
        assert dP.shape == (1, 100)
        assert dp_r.shape == (1, 1)
        assert dbuf.shape == (1, 4)

    def test_network_smoke(self, physio_params):
        """Прогон через NetworkRNN: firing_rates [1, T, 1], значения конечны."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        graph = NetworkGraph(dt=0.5)
        graph.add_population("fp", pop)
        with pytest.warns(UserWarning, match="no incoming synapses"):
            graph.validate()
        network = NetworkRNN(graph, integrator=EulerIntegrator())
        t_seq = tf.constant(np.arange(0, 100, 0.5, dtype=np.float32)[None, :, None])
        output = network(t_seq)
        rates = output.firing_rates["fp"]
        assert rates.shape == (1, 200, 1)
        assert np.all(np.isfinite(rates.numpy()))
