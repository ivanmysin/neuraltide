import numpy as np
import pytest
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import erfcx

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck
from neuraltide.synapses import NMDASynapse


@pytest.fixture(autouse=True)
def _float64():
    """FP-солвер с неявной трёхдиагональной системой требует float64."""
    neuraltide.config.set_dtype(tf.float64)
    yield


@pytest.fixture
def brunel_params():
    """Канонические физиологические параметры LIF (абсолютный фрейм).

    τ_m = C_m/g_L = 10 мс, E_L = V_reset = −60 мВ, V_th = −45 мВ,
    τ_rp = 2 мс, σ_I = 0.30 мкА/см².
    """
    return {
        "C_m": {"value": 1.0, "trainable": False},
        "g_L": {"value": 0.1, "trainable": False},
        "E_L": {"value": -60.0, "trainable": False},
        "V_th": {"value": -45.0, "trainable": False},
        "V_reset": {"value": -60.0, "trainable": False},
        "tau_rp": {"value": 2.0, "trainable": False},
        "I_inj": {"value": 1.5, "trainable": False},
        "sigma_I": {"value": 0.30, "trainable": False},
    }


def brunel_stationary_rate(mu, sigma, v_theta, v_reset, tau, tau_rp):
    """Стационарная частота ν0 (Гц) из самосогласованного уравнения
    (21) Brunel (2000) для чисто Feedforward случая."""
    y_r = (v_reset - mu) / sigma
    y_th = (v_theta - mu) / sigma
    integral, _ = quad(lambda u: erfcx(-u), y_r, y_th, epsabs=1e-12)
    nu_ms = 1.0 / (tau_rp + tau * np.sqrt(np.pi) * integral)
    return 1000.0 * nu_ms


def analytic_rate(pop: BrunelFokkerPlanck, i_syn: float = 0.0) -> float:
    """Аналитика LIF для текущих параметров популяции.

    σ_V = sqrt(2·D·τ_m) — параметр шума в аналитической формуле
    Брюнеля для FP с D = σ_I²/(2C_m²). (Наблюдаемая стационарная
    ширина распределения при этом меньше из-за поглощающего порога.)
    """
    c_m = float(pop.C_m[0])
    g_l = float(pop.g_L[0])
    tau = c_m / g_l
    sigma_v = float(np.sqrt(2.0 * pop.diffusion() * tau))
    mu = float(pop.E_L[0]) + (float(pop.I_inj[0]) + i_syn) / g_l
    return brunel_stationary_rate(
        mu,
        sigma_v,
        float(pop.V_th[0]),
        float(pop.V_reset[0]),
        tau,
        float(pop.tau_rp[0]),
    )


def make_step_fn(pop):
    """Скомпилированный цикл интегрирования (быстрый в тестах)."""
    integrator = EulerIntegrator()
    zero = tf.zeros([1, 1], dtype=tf.float32)
    syn = {"I_syn": zero, "g_syn": zero}

    @tf.function
    def step_n(state, n):
        for _ in tf.range(n):
            state, _ = integrator.step(pop, state, syn)
        return state

    return step_n


class TestBrunelFokkerPlanck:
    def test_initial_state_normalization(self, brunel_params):
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=250)
        state = pop.get_initial_state()
        assert len(state) == 3
        P, p_r, buf = state
        assert P.shape == (1, 250)
        assert p_r.shape == (1, 1)
        assert buf.shape == (1, 4)  # tau_rp/dt = 2/0.5
        mass = np.sum(P.numpy()) * pop.dV + p_r.numpy()[0, 0]
        assert mass == pytest.approx(1.0, abs=1e-5)
        assert P.numpy()[0, -1] == 0.0  # поглощающий узел на пороге

    def test_missing_param_raises(self):
        with pytest.raises(ValueError, match="required parameter"):
            BrunelFokkerPlanck(dt=0.5, params={"C_m": 1.0})

    def test_invalid_threshold_raises(self, brunel_params):
        params = {
            **brunel_params,
            "V_th": {"value": -60.0, "trainable": False},
        }
        with pytest.raises(ValueError, match="V_th must be greater"):
            BrunelFokkerPlanck(dt=0.5, params=params, grid_size=100)

    def test_probability_conservation(self, brunel_params):
        """Нормировка ∫P dV + p_r = 1 сохраняется на протяжении прогона."""
        params = {
            **brunel_params,
            "I_inj": {"value": 0.0, "trainable": False},
        }
        pop = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=250)
        state = make_step_fn(pop)(pop.get_initial_state(), 2000)
        mass = np.sum(state[0].numpy()) * pop.dV + state[1].numpy()[0, 0]
        assert mass == pytest.approx(1.0, abs=1e-4)

    def test_stationary_rate_matches_brunel(self, brunel_params):
        """Установившаяся частота совпадает с уравнением (21) Brunel (2000)."""
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=250)
        step_n = make_step_fn(pop)
        state = step_n(pop.get_initial_state(), 2400)  # 1200 мс прогрев
        rates = []
        integrator = EulerIntegrator()
        zero = tf.zeros([1, 1], dtype=tf.float32)
        syn = {"I_syn": zero, "g_syn": zero}
        for _ in range(400):  # 200 мс измерение
            state, _ = integrator.step(pop, state, syn)
            rates.append(pop.get_firing_rate(state).numpy()[0, 0])
        nu_sim = np.mean(rates)
        nu_ref = analytic_rate(pop)
        assert nu_sim == pytest.approx(nu_ref, rel=0.08)
        assert np.all(np.array(rates) >= 0.0)

    def test_grid_convergence(self, brunel_params):
        """Грубая и тонкая сетки дают одну и ту же установившуюся частоту
        и обе согласуются с аналитикой в пределах нескольких процентов."""
        params = {
            **brunel_params,
            "I_inj": {"value": 2.0, "trainable": False},
        }
        pop_ref = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=500)
        nu_ref = analytic_rate(pop_ref)
        rates = []
        for grid in (150, 500):
            pop = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=grid)
            step_n = make_step_fn(pop)
            state = step_n(pop.get_initial_state(), 3000)
            integrator = EulerIntegrator()
            zero = tf.zeros([1, 1], dtype=tf.float32)
            syn = {"I_syn": zero, "g_syn": zero}
            rate_samples = []
            for _ in range(400):
                state, _ = integrator.step(pop, state, syn)
                rate_samples.append(pop.get_firing_rate(state).numpy()[0, 0])
            rates.append(float(np.mean(rate_samples)))
        assert abs(rates[0] - rates[1]) / rates[1] < 0.02
        assert abs(rates[1] - nu_ref) / nu_ref < 0.05

    def test_sigma_increases_rate(self, brunel_params):
        """Рост σ при фиксированном μ повышает частоту разрядов."""
        rates = []
        for sigma in (0.30, 0.50):
            params = {
                **brunel_params,
                "I_inj": {"value": 1.2, "trainable": False},
                "sigma_I": {"value": sigma, "trainable": False},
            }
            pop = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=250)
            state = make_step_fn(pop)(pop.get_initial_state(), 1600)
            rates.append(pop.get_firing_rate(state).numpy()[0, 0])
        assert rates[1] > rates[0]

    def test_synaptic_input_drives_rate(self, brunel_params):
        """I_syn добавляется к μ: положительный ток повышает частоту."""
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=250)
        zero = tf.zeros([1, 1], dtype=tf.float32)
        rates = []
        for i_syn in (0.0, 0.4):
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

    def test_observables(self, brunel_params):
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=250)
        obs = pop.observables(pop.get_initial_state())
        assert "firing_rate" in obs
        assert "v_mean" in obs
        assert "p_refractory" in obs
        assert obs["firing_rate"].shape == (1, 1)
        assert obs["v_mean"].shape == (1, 1)
        # Абсолютный фрейм: средний потенциал отрицательный, около E_L.
        assert -60.0 <= float(obs["v_mean"][0, 0]) <= -45.0

    def test_trainable_inj_gradient(self, brunel_params):
        params = {
            **brunel_params,
            "I_inj": {"value": 1.5, "trainable": True, "min": 0.0, "max": 4.0},
        }
        pop = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=100)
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

    def test_tf_function_compatible(self, brunel_params):
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=100)
        zero = tf.zeros([1, 1], dtype=tf.float32)
        syn = {"I_syn": zero, "g_syn": zero}

        @tf.function
        def step(state):
            return pop.derivatives(state, syn)

        dP, dp_r, dbuf = step(pop.get_initial_state())
        assert dP.shape == (1, 100)
        assert dp_r.shape == (1, 1)
        assert dbuf.shape == (1, 4)

    def test_nmda_block_and_drift(self, brunel_params):
        """B(V) is the canonical Mg block; g_nmda depolarises the drift."""
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=100)
        b = pop.nmda_block(
            tf.constant([[-60.0, -45.0]], dtype=tf.float64)
        ).numpy()[0]
        assert 0.07 < b[0] < 0.09
        assert 0.16 < b[1] < 0.19
        v = tf.constant([[-55.0]], dtype=tf.float64)
        i_syn = tf.zeros([1, 1], dtype=tf.float64)
        a0 = pop.drift(v, i_syn)
        a1 = pop.drift(v, i_syn, tf.constant([[0.01]], dtype=tf.float64))
        assert float(a1[0, 0]) > float(a0[0, 0])

    def test_network_nmda_input_increases_rate(self, brunel_params):
        """The graph aggregates g_nmda and the FP rate responds to it."""
        params = {
            **brunel_params,
            "I_inj": {"value": 1.0, "trainable": False},
        }
        T = 1000
        t_seq = tf.constant(
            np.arange(0, T, 0.5, dtype=np.float64)[None, :, None]
        )

        def run(gsyn_nmda: float) -> float:
            pop = BrunelFokkerPlanck(dt=0.5, params=params, grid_size=100)
            graph = NetworkGraph(dt=0.5)
            graph.declare_input("theta", n_units=1)
            graph.add_population("fp", pop)
            syn = NMDASynapse(
                n_pre=1, n_post=1, dt=0.5, shared_gsyn=True,
                params={
                    "gsyn_max_nmda": {"value": gsyn_nmda, "trainable": False},
                    "tau1_nmda": 2.0,
                    "tau2_nmda": 50.0,
                    "Mgb": 1.0 / 3.57,
                    "av_nmda": 0.062,
                    "pconn_nmda": 1.0,
                    "e_r_nmda": 0.0,
                    "v_ref": 0.0,
                },
            )
            graph.add_synapse("theta->fp", syn, src="theta", tgt="fp")
            network = NetworkRNN(graph, EulerIntegrator())
            inputs = graph.pack_inputs(
                {"theta": tf.ones([1, t_seq.shape[1], 1], dtype=tf.float64) * 5.0}
            )
            out = network(t_seq, inputs=inputs)
            return float(tf.reduce_mean(out.firing_rates["fp"]))

        assert run(0.5) > run(0.0)

    def test_network_smoke(self, brunel_params):
        """Прогон через NetworkRNN: firing_rates [1, T, 1], значения конечны."""
        pop = BrunelFokkerPlanck(dt=0.5, params=brunel_params, grid_size=100)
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
