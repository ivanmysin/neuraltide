import warnings

import numpy as np
import pytest
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import erfcx

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import ConstantRateGenerator
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck
from neuraltide.populations.physio_lif import PhysioLIFPopulation
from neuraltide.synapses import NMDASynapse, StaticSynapse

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


def make_rate_scan_fn(pop):
    """Скомпилированный цикл интегрирования со сбором ν(t) (float64)."""
    integrator = EulerIntegrator()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}

    @tf.function
    def run(state, n_steps):
        rates = tf.TensorArray(tf.float64, size=n_steps)
        for i in tf.range(n_steps):
            state, _ = integrator.step(pop, state, syn)
            rates = rates.write(i, pop.get_firing_rate(state)[0, 0])
        return rates.stack()

    return run


class TestPhysioLIFPopulation:
    def test_missing_param_raises(self):
        with pytest.raises(ValueError, match="required parameter"):
            PhysioLIFPopulation(dt=0.5, params={"C_m": 1.0, "g_L": 0.1})

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("C_m", 0.0),
            ("C_m", -1.0),
            ("g_L", 0.0),
            ("g_L", -0.1),
            ("sigma_I", -0.1),
            ("V_reset", -45.0),
        ],
    )
    def test_invalid_parameter_domain_raises(self, physio_params, name, value):
        with pytest.raises(ValueError, match=name):
            PhysioLIFPopulation(
                dt=0.5, params={**physio_params, name: value}, grid_size=100
            )

    def test_v_min_default_grid_margin(self):
        """Дефолт: v_min = min(V_reset, E_L) − 3·σ_V,
        σ_V = sigma_I·√(1/(2·g_L·C_m)) — запас снизу от шума/входов."""
        sigma_v = 0.6 * np.sqrt(1.0 / (2.0 * 0.1 * 1.0))
        params = {
            "C_m": 1.0,
            "g_L": 0.1,
            "E_L": -65.0,
            "V_th": -45.0,
            "V_reset": -60.0,
            "tau_rp": 2.0,
            "I_inj": 1.0,
            "sigma_I": 0.6,
        }
        # E_L < V_reset: запас отсчитывается от E_L
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=300)
        assert pop.v_min == pytest.approx(-65.0 - 3.0 * sigma_v)
        assert pop.v_max == -45.0
        # E_L == V_reset: формула min даёт тот же уровень запаса
        pop_eq = PhysioLIFPopulation(
            dt=0.5, params={**params, "E_L": -60.0}, grid_size=300
        )
        assert pop_eq.v_min == pytest.approx(-60.0 - 3.0 * sigma_v)

    def test_explicit_v_min_overrides_default(self, physio_params):
        """Явный v_min ниже min(V_reset, E_L) — без предупреждения,
        домен переопределён."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pop = PhysioLIFPopulation(
                dt=0.5, params=physio_params, grid_size=300, v_min=-80.0
            )
        assert pop.v_min == -80.0
        assert pop.v_max == -45.0
        assert pop.dV == pytest.approx(35.0 / 299.0)

    def test_explicit_v_min_without_margin_warns(self, physio_params):
        """Явный v_min ≥ min(V_reset, E_L): UserWarning (сетка без запаса)."""
        with pytest.warns(UserWarning, match="сетка без запаса снизу"):
            PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=64, v_min=-60.0)

    def test_explicit_v_min_e_l_below_reset_warns(self):
        """Порог предупреждения — min(V_reset, E_L): при E_L < V_reset
        предупреждаем и про v_min = V_reset."""
        params = {
            "C_m": 1.0,
            "g_L": 0.1,
            "E_L": -65.0,
            "V_th": -45.0,
            "V_reset": -60.0,
            "tau_rp": 2.0,
            "I_inj": 1.0,
            "sigma_I": 0.6,
        }
        with pytest.warns(UserWarning, match="сетка без запаса снизу"):
            PhysioLIFPopulation(dt=0.5, params=params, grid_size=64, v_min=-60.0)

    def test_default_reset_index_inside_grid(self, physio_params):
        """При дефолтном v_min узел V_reset — внутри сетки, не нижняя граница."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=300)
        assert 0 < pop._reset_index < pop.grid_size - 1
        assert pop._reset_index == round((-60.0 - pop.v_min) / pop.dV)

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

    @staticmethod
    def _assert_stable_euler_step(pop, state, i_syn=0.0):
        neuraltide.config.set_dtype(tf.float64)
        zero = tf.zeros([1, 1], dtype=tf.float64)
        syn = {
            "I_syn": tf.constant([[i_syn]], dtype=tf.float64),
            "g_syn": zero,
        }
        new_state, _ = EulerIntegrator().step(pop, state, syn)
        P, p_r, _ = new_state
        mass = float(tf.reduce_sum(P) * pop.dV + p_r[0, 0])
        assert np.all(np.isfinite(P.numpy()))
        assert mass == pytest.approx(1.0, abs=1e-8)

    def test_cfl_sigma_assign_10_conserves_mass(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        state = pop.get_initial_state()
        pop.sigma_I.assign([10.0])
        self._assert_stable_euler_step(pop, state)

    @pytest.mark.parametrize(
        ("name", "value"),
        [("C_m", 0.2), ("g_L", 2.0), ("I_inj", 100.0)],
    )
    def test_cfl_recomputes_after_parameter_assign(self, physio_params, name, value):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        state = pop.get_initial_state()
        getattr(pop, name).assign([value])
        self._assert_stable_euler_step(pop, state)

    def test_cfl_strong_current_conserves_mass(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        self._assert_stable_euler_step(pop, pop.get_initial_state(), i_syn=100.0)

    def test_trainable_sigma_gradient_after_assign(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        params = {
            **physio_params,
            "sigma_I": {"value": 0.6, "trainable": True, "min": 0.0},
        }
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=100)
        state = pop.get_initial_state()
        pop.sigma_I.assign([10.0])
        zero = tf.zeros([1, 1], dtype=tf.float64)
        syn = {"I_syn": zero, "g_syn": zero}
        with tf.GradientTape() as tape:
            new_state, _ = EulerIntegrator().step(pop, state, syn)
            loss = tf.reduce_sum(pop.get_firing_rate(new_state))
        grad = tape.gradient(loss, pop.sigma_I)
        mass = float(tf.reduce_sum(new_state[0]) * pop.dV + new_state[1][0, 0])
        assert mass == pytest.approx(1.0, abs=1e-8)
        assert grad is not None
        assert np.all(np.isfinite(grad.numpy()))

    def test_cfl_tf_function_after_sigma_assign(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
        state = pop.get_initial_state()
        pop.sigma_I.assign([10.0])
        zero = tf.zeros([1, 1], dtype=tf.float64)
        syn = {"I_syn": zero, "g_syn": zero}
        integrator = EulerIntegrator()

        @tf.function
        def step(state):
            return integrator.step(pop, state, syn)[0]

        new_state = step(state)
        mass = float(tf.reduce_sum(new_state[0]) * pop.dV + new_state[1][0, 0])
        assert np.all(np.isfinite(new_state[0].numpy()))
        assert mass == pytest.approx(1.0, abs=1e-8)

    def test_observables_v_mean_uses_active_mass(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=36, v_min=-80.0
        )
        state = pop.get_initial_state()
        P = tf.tensor_scatter_nd_update(
            tf.zeros_like(state[0]), [[0, 20]], tf.constant([0.5], tf.float64)
        )
        state = [P, tf.constant([[0.5]], tf.float64), state[2]]
        assert pop.observables(state)["v_mean"].numpy()[0, 0] == pytest.approx(
            -60.0, abs=1e-12
        )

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

    def test_network_static_synapse_gradient(self, physio_params):
        """Сетевой smoke со StaticSynapse: ConstantRate-вход через
        declare_input (e_r в мВ, gsyn в mS/cm² → ток uA/cm²), 300 шагов
        конечны, firing_rate ≥ 0, масса ≈ 1, градиент по trainable
        I_inj существует и конечен (tape поверх NetworkRNN)."""
        params = {
            **physio_params,
            "I_inj": {"value": 1.0, "trainable": True, "min": -2.0, "max": 4.0},
        }
        pop = PhysioLIFPopulation(dt=0.5, params=params, grid_size=100)
        syn = StaticSynapse(
            n_pre=1,
            n_post=1,
            dt=0.5,
            params={"gsyn_max": [[0.3]], "pconn": [[1.0]], "e_r": 0.0},
            name="in->fp",
        )
        gen = ConstantRateGenerator(dt=0.5, params={"rate": 20.0})
        graph = NetworkGraph(dt=0.5)
        graph.declare_input("in", n_units=1)
        graph.add_population("fp", pop)
        graph.add_synapse("in->fp", syn, src="in", tgt="fp")
        network = NetworkRNN(graph, integrator=EulerIntegrator())
        t_seq = tf.constant((np.arange(300, dtype=np.float32) * 0.5)[None, :, None])
        inputs = graph.pack_inputs({"in": gen(t_seq)})
        with tf.GradientTape() as tape:
            output = network(t_seq, inputs=inputs)
            loss = tf.reduce_sum(output.firing_rates["fp"])
        grads = tape.gradient(loss, pop.trainable_variables)
        rates = output.firing_rates["fp"].numpy()
        assert rates.shape == (1, 300, 1)
        assert np.all(np.isfinite(rates))
        assert np.all(rates >= 0.0)
        pop_state = output.final_state[0]
        mass = float(tf.reduce_sum(pop_state[0]) * pop.dV + pop_state[1][0, 0])
        assert mass == pytest.approx(1.0, abs=1e-4)
        assert len(grads) == 1
        assert grads[0] is not None
        assert np.all(np.isfinite(grads[0].numpy()))

    def test_network_nmda_synapse_gradient(self, physio_params):
        """Сетевой smoke со штатным NMDASynapse: сеть передаёт v_mean,
        синапс считает g·B(v_mean)·(e_r − v_mean) (Mg-блок линеаризован
        по среднему потенциалу). Jahr–Stevens: Mgb=1/3.57, av=0.062,
        v_ref=0; gsyn_max_nmda в mS/cm², e_r_nmda в мВ → ток uA/cm².
        ConstantRate-вход через declare_input, 300 шагов: конечно,
        firing_rate ≥ 0, масса ≈ 1, градиент по trainable gsyn_max_nmda
        существует и конечен (tape поверх NetworkRNN)."""
        pop = PhysioLIFPopulation(dt=0.5, params=physio_params, grid_size=100)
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
                "tau1_nmda": [[5.0]],
                "tau2_nmda": [[70.0]],
                "Mgb": [[1.0 / 3.57]],
                "av_nmda": [[0.062]],
                "pconn_nmda": [[1.0]],
                "e_r_nmda": [[0.0]],
                "v_ref": [[0.0]],
            },
            name="in->fp",
        )
        gen = ConstantRateGenerator(dt=0.5, params={"rate": 20.0})
        graph = NetworkGraph(dt=0.5)
        graph.declare_input("in", n_units=1)
        graph.add_population("fp", pop)
        graph.add_synapse("in->fp", syn, src="in", tgt="fp")
        network = NetworkRNN(graph, integrator=EulerIntegrator())
        t_seq = tf.constant((np.arange(300, dtype=np.float32) * 0.5)[None, :, None])
        inputs = graph.pack_inputs({"in": gen(t_seq)})
        with tf.GradientTape() as tape:
            output = network(t_seq, inputs=inputs)
            loss = tf.reduce_sum(output.firing_rates["fp"])
        grads = tape.gradient(loss, syn.trainable_variables)
        rates = output.firing_rates["fp"].numpy()
        assert rates.shape == (1, 300, 1)
        assert np.all(np.isfinite(rates))
        assert np.all(rates >= 0.0)
        pop_state = output.final_state[0]
        mass = float(tf.reduce_sum(pop_state[0]) * pop.dV + pop_state[1][0, 0])
        assert mass == pytest.approx(1.0, abs=1e-4)
        assert len(grads) == 1
        assert grads[0] is not None
        assert np.all(np.isfinite(grads[0].numpy()))


class TestPhysioLIFGridNMDA:
    @staticmethod
    def _params(physio_params, **overrides):
        return {**physio_params, **overrides}

    @staticmethod
    def _nmda(name="nmda"):
        return NMDASynapse(
            n_pre=1,
            n_post=1,
            dt=0.5,
            params={
                "gsyn_max_nmda": [[0.3]],
                "tau1_nmda": [[5.0]],
                "tau2_nmda": [[70.0]],
                "Mgb": [[1.0 / 3.57]],
                "av_nmda": [[0.062]],
                "pconn_nmda": [[1.0]],
                "e_r_nmda": [[0.0]],
                "v_ref": [[0.0]],
            },
            name=name,
        )

    def test_grid_mode_has_population_wide_gate_defaults(self, physio_params):
        pop = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=50, nmda_mode="grid"
        )
        assert pop.nmda_mode == "grid"
        assert pop.E_NMDA.numpy() == pytest.approx([0.0])
        assert pop.Mg.numpy() == pytest.approx([1.0])
        assert pop.gamma_Mg.numpy() == pytest.approx([0.062])
        spec = pop.parameter_spec
        assert spec["E_NMDA"]["units"] == "mV"
        assert spec["Mg"]["units"] == "mM"
        assert spec["gamma_Mg"]["units"] == "mV^-1"
        with pytest.raises(ValueError, match="nmda_mode"):
            PhysioLIFPopulation(
                dt=0.5, params=physio_params, grid_size=50, nmda_mode="unknown"
            )

    def test_grid_face_drift_and_dynamic_cfl_match_manual_formula(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        params = self._params(physio_params, C_m=2.0, g_L=0.2, I_inj=1.5)
        pop = PhysioLIFPopulation(
            dt=0.5,
            params=params,
            grid_size=7,
            v_min=-80.0,
            nmda_mode="grid",
        )
        syn = {
            "I_syn": tf.constant([[1.2]], tf.float64),
            "g_syn": tf.zeros([1, 1], tf.float64),
            "g_nmda": tf.constant([[0.4]], tf.float64),
            "I_nmda_mean": tf.constant([[0.7]], tf.float64),
        }
        alpha, beta, D = pop._fp_coefficients(syn, tf.float64)
        np.testing.assert_allclose(alpha.numpy(), [(0.2 * -60.0 + 1.5 + 0.5) / 2.0])
        v_face = 0.5 * (pop._v_grid[:, 1:] + pop._v_grid[:, :-1])
        drift = pop._drift_at_faces(alpha, beta, syn, v_face, tf.float64)

        v = v_face.numpy()[0]
        block = 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * v))
        a = (-0.2 * (v + 60.0) + 1.5 + 0.5 + 0.4 * block * (0.0 - v)) / 2.0
        np.testing.assert_allclose(drift.numpy()[0], -a, rtol=1e-12, atol=1e-12)

        n_sub = pop._dynamic_cfl_substeps(
            alpha, beta, D, tf.float64, total_synaptic_input=syn
        )
        expected = max(
            1,
            int(
                np.ceil(
                    0.5
                    * (2.0 * float(D) + np.max(np.abs(a)) * pop.dV)
                    / (0.9 * pop.dV**2)
                )
            ),
        )
        assert n_sub.shape == (1,)
        assert int(n_sub[0]) == expected

    def test_grid_euler_substep_matches_manual_full_drift_upwind(self, physio_params):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(
            dt=0.5,
            params=self._params(physio_params, sigma_I=0.0),
            grid_size=6,
            v_min=-80.0,
            nmda_mode="grid",
        )
        P = tf.constant([[0.0, 0.2, 0.0, 0.5, 0.1, 0.0]], tf.float64)
        syn = {
            "I_syn": tf.constant([[0.9]], tf.float64),
            "g_syn": tf.zeros([1, 1], tf.float64),
            "g_nmda": tf.constant([[0.4]], tf.float64),
            "I_nmda_mean": tf.constant([[0.4]], tf.float64),
        }
        alpha, beta, D = pop._fp_coefficients(syn, tf.float64)
        h = tf.constant(1e-3, tf.float64)
        P_new, nu = pop._euler_substep(
            P,
            alpha,
            beta,
            D,
            tf.zeros([1, 1], tf.float64),
            tf.constant(pop.dV, tf.float64),
            h,
            syn,
        )

        p = P.numpy()[0]
        v_face = 0.5 * (pop._v_grid.numpy()[0, 1:] + pop._v_grid.numpy()[0, :-1])
        block = 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * v_face))
        a = -0.1 * (v_face + 60.0) + 1.0 + 0.5 + 0.4 * block * (0.0 - v_face)
        drift = -a
        upwind = np.where(drift >= 0.0, p[1:], p[:-1])
        flux = -drift * upwind
        flux[-1] = 0.0
        expected = p.copy()
        expected[0] -= 1e-3 * flux[0] / pop.dV
        expected[1:-1] -= 1e-3 * np.diff(flux) / pop.dV
        expected[-1] = 0.0
        np.testing.assert_allclose(P_new.numpy()[0], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nu.numpy(), 0.0, atol=1e-15)

    def test_grid_strong_nmda_uses_full_drift_cfl_and_conserves_mass(
        self, physio_params
    ):
        neuraltide.config.set_dtype(tf.float64)
        pop = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=80, nmda_mode="grid"
        )
        state = pop.get_initial_state()
        syn = {
            "I_syn": tf.zeros([1, 1], tf.float64),
            "g_syn": tf.zeros([1, 1], tf.float64),
            "g_nmda": tf.constant([[100.0]], tf.float64),
            "I_nmda_mean": tf.zeros([1, 1], tf.float64),
        }
        new_state, _ = EulerIntegrator().step(pop, state, syn)
        mass = float(tf.reduce_sum(new_state[0]) * pop.dV + new_state[1][0, 0])
        assert np.all(np.isfinite(new_state[0].numpy()))
        assert mass == pytest.approx(1.0, abs=1e-8)

    def test_narrow_distribution_approaches_mean_and_wide_has_jensen_correction(
        self, physio_params
    ):
        neuraltide.config.set_dtype(tf.float64)
        mean = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=301, v_min=-80.0
        )
        grid = PhysioLIFPopulation(
            dt=0.5,
            params=physio_params,
            grid_size=301,
            v_min=-80.0,
            nmda_mode="grid",
        )
        differences = []
        for sigma in (1.0, 8.0):
            v = grid._v_grid.numpy()[0]
            p = np.exp(-0.5 * ((v + 60.0) / sigma) ** 2)
            p[-1] = 0.0
            p /= np.sum(p) * grid.dV
            v_mean = np.sum(v * p) * grid.dV
            block_mean = 1.0 / (1.0 + np.exp(-0.062 * v_mean) / 3.57)
            i_nmda = 0.4 * block_mean * (0.0 - v_mean)
            syn = {
                "I_syn": tf.constant([[i_nmda]], tf.float64),
                "g_syn": tf.zeros([1, 1], tf.float64),
                "g_nmda": tf.constant([[0.4]], tf.float64),
                "I_nmda_mean": tf.constant([[i_nmda]], tf.float64),
            }
            P = tf.constant(p[None], tf.float64)
            args = (
                tf.zeros([1, 1], tf.float64),
                tf.constant(grid.dV, tf.float64),
                tf.constant(1e-3, tf.float64),
                syn,
            )
            alpha_m, beta_m, d_m = mean._fp_coefficients(syn, tf.float64)
            alpha_g, beta_g, d_g = grid._fp_coefficients(syn, tf.float64)
            p_mean, _ = mean._euler_substep(P, alpha_m, beta_m, d_m, *args)
            p_grid, _ = grid._euler_substep(P, alpha_g, beta_g, d_g, *args)
            differences.append(float(tf.reduce_max(tf.abs(p_mean - p_grid))))
        assert differences[0] < 5e-5
        assert differences[1] > 1e-4
        assert differences[1] > 3.0 * differences[0]

    @pytest.mark.parametrize("integration_mode", ["split", "network"])
    def test_mixed_network_nmda_is_not_double_counted_and_slots_are_independent(
        self, physio_params, integration_mode
    ):
        neuraltide.config.set_dtype(tf.float64)
        mean = PhysioLIFPopulation(
            dt=0.5, params=physio_params, grid_size=50, name="mean"
        )
        grid = PhysioLIFPopulation(
            dt=0.5,
            params=physio_params,
            grid_size=50,
            nmda_mode="grid",
            name="grid",
        )
        nmda_mean = self._nmda("nmda_mean")
        nmda_grid = self._nmda("nmda_grid")
        static_mean = StaticSynapse(
            n_pre=1,
            n_post=1,
            dt=0.5,
            params={"gsyn_max": [[0.1]], "pconn": [[1.0]], "e_r": 0.0},
            name="static_mean",
        )
        static_grid = StaticSynapse(
            n_pre=1,
            n_post=1,
            dt=0.5,
            params={"gsyn_max": [[0.1]], "pconn": [[1.0]], "e_r": 0.0},
            name="static_grid",
        )
        graph = NetworkGraph(dt=0.5)
        graph.declare_input("in", n_units=1)
        graph.add_population("mean", mean)
        graph.add_population("grid", grid)
        graph.add_synapse("nmda_mean", nmda_mean, src="in", tgt="mean")
        graph.add_synapse("static_mean", static_mean, src="in", tgt="mean")
        graph.add_synapse("nmda_grid", nmda_grid, src="in", tgt="grid")
        graph.add_synapse("static_grid", static_grid, src="in", tgt="grid")
        network = NetworkRNN(
            graph, integrator=EulerIntegrator(), integration_mode=integration_mode
        )
        t = tf.zeros([2, 1, 1], tf.float64)
        inputs = tf.constant([[[20.0]], [[80.0]]], tf.float64)
        pop0, syn0 = network.get_initial_state(batch_size=2)
        syn0[0] = tf.fill([2, 1, 1], tf.constant(0.2, tf.float64))
        syn0[2] = tf.fill([2, 1, 1], tf.constant(0.2, tf.float64))
        output = network(t, inputs=inputs, initial_state=(pop0, syn0))

        for index, (pop, nmda, static) in enumerate(
            (
                (mean, nmda_mean, static_mean),
                (grid, nmda_grid, static_grid),
            )
        ):
            state0 = pop0[3 * index : 3 * index + 3]
            post_v = pop.observables(state0)["v_mean"]
            syn_state = nmda.get_initial_state(batch_size=2)
            syn_state[0] = tf.fill([2, 1, 1], tf.constant(0.2, tf.float64))
            if integration_mode == "split":
                derivs = nmda.derivatives(syn_state, inputs[:, 0], post_v)
                syn_state = [s + 0.5 * ds for s, ds in zip(syn_state, derivs)]
            nc = nmda.compute_current(syn_state, inputs[:, 0], post_v)
            sc = static.compute_current([], inputs[:, 0], post_v)
            if pop is mean:
                expected_input = {
                    "I_syn": nc["I_syn"] + sc["I_syn"],
                    "g_syn": nc["g_syn"] + sc["g_syn"],
                }
            else:
                expected_input = {
                    "I_syn": sc["I_syn"],
                    "g_syn": nc["g_syn"] + sc["g_syn"],
                    "g_nmda": nc["g_nmda"],
                    "I_nmda_mean": tf.zeros_like(nc["I_nmda_mean"]),
                }
            expected, _ = EulerIntegrator().step(pop, state0, expected_input)
            for got, want in zip(
                output.final_state[0][3 * index : 3 * index + 3], expected
            ):
                np.testing.assert_allclose(
                    got.numpy(), want.numpy(), rtol=1e-10, atol=1e-11
                )
            assert not np.array_equal(
                output.final_state[0][3 * index].numpy()[0],
                output.final_state[0][3 * index].numpy()[1],
            )


class TestPhysioLIFCrossFrame:
    """Cross-frame equivalence с BrunelFokkerPlanck (Review Focus 2 плана
    context/fp_physio_plan.md): physio-подбор под брунелевский фрейм даёт
    те же коэффициенты ядра (α, β, D) и те же траектории.

    Подбор: E_L=0, g_L=C_m/τ, I_inj=μ·g_L, σ_I=σ·√(g_L·C_m)
    (= σ·C_m/√τ), V_th=θ, V_reset=v_r, tau_rp и сетка те же, что у
    brunel. Тогда:

        α = (g_L·E_L + I_inj + I_syn)/C_m = μ/τ   (при I_syn=0),
        β = g_L/C_m = 1/τ,
        D = σ_I²/(2·C_m²) = σ²/(2·τ).

    Важно про σ: у Брюнеля σ² — вдвое больше стационарной дисперсии ОУ
    (его eq. (6): τ·∂P/∂t = (σ²/2)·∂²P/∂V² + …), поэтому эквивалентный
    σ_I = σ·√(g_L·C_m), а не σ·√(2·g_L·C_m); стационарная дисперсия
    напряжения σ_V = σ_I/√(2·g_L·C_m) = σ/√2.
    """

    TAU = 20.0
    THETA = 20.0
    V_RESET = 10.0
    TAU_RP = 2.0
    MU = 18.0
    SIGMA = 3.0
    GRID = 250
    V_MIN = -80.0

    def _make_pair(self):
        """BrunelFokkerPlanck и эквивалентный PhysioLIFPopulation (float64).

        Геометрия — «брунелоподобная» из теста BrunelFokkerPlanck
        (near-threshold: μ на 2 мВ ниже порога, v_r на 8 мВ ниже μ),
        домен [v_min=-80, θ], grid 250.
        """
        neuraltide.config.set_dtype(tf.float64)
        c_m = 1.0
        g_l = c_m / self.TAU
        brunel = BrunelFokkerPlanck(
            dt=0.5,
            params={
                "tau_m": self.TAU,
                "v_theta": self.THETA,
                "v_reset": self.V_RESET,
                "tau_rp": self.TAU_RP,
                "mu_0": self.MU,
                "sigma_ext": self.SIGMA,
            },
            grid_size=self.GRID,
            v_min=self.V_MIN,
        )
        physio = PhysioLIFPopulation(
            dt=0.5,
            params={
                "C_m": c_m,
                "g_L": g_l,
                "E_L": 0.0,
                "V_th": self.THETA,
                "V_reset": self.V_RESET,
                "tau_rp": self.TAU_RP,
                "I_inj": self.MU * g_l,
                "sigma_I": self.SIGMA * np.sqrt(g_l * c_m),
            },
            grid_size=self.GRID,
            v_min=self.V_MIN,
        )
        return brunel, physio

    def test_fp_coefficients_match_brunel_frame(self):
        """(α, β, D) physio-фрейма совпадают с брунелевскими до 1e-15."""
        brunel, physio = self._make_pair()
        i_syn = tf.zeros([1, 1], dtype=tf.float64)
        syn = {"I_syn": i_syn, "g_syn": tf.zeros([1, 1], dtype=tf.float64)}
        alpha_b, beta_b, d_b = brunel._fp_coefficients(syn, tf.float64)
        alpha_p, beta_p, d_p = physio._fp_coefficients(syn, tf.float64)
        assert float(alpha_p[0]) == pytest.approx(float(alpha_b[0]), rel=1e-15)
        assert float(beta_p) == pytest.approx(float(beta_b), rel=1e-15)
        assert float(d_p) == pytest.approx(float(d_b), rel=1e-15)
        # контроль подстановки против прямых формул брунелевского фрейма
        assert float(alpha_p[0]) == pytest.approx(self.MU / self.TAU, rel=1e-15)
        assert float(beta_p) == pytest.approx(1.0 / self.TAU, rel=1e-15)
        assert float(d_p) == pytest.approx(self.SIGMA**2 / (2.0 * self.TAU), rel=1e-15)

    def test_trajectories_bit_equivalent(self, monkeypatch):
        """200 шагов Эйлера (dt=0.5) от общего начального состояния:
        ν/mass/v_mean на шагах 50/100/200 совпадают до 1e-12, масса
        conservation (∫P dV + p_r = 1) держится на протяжении прогона.

        CFL-субшагивание — внутренний стабилизатор явной схемы, а не
        часть математического фрейма: критерий brunel раздельный
        (n_sub=7 в этой геометрии), physio — динамический комбинированный,
        и при разном дроблении дискретные траектории расходятся на
        ~5e-3 (проверено численно). Здесь отключаем динамический критерий
        и фиксируем общий n_sub — тогда совпадение битовое (worst diff = 0).
        Динамический путь проверен отдельными CFL-регрессиями.
        """
        brunel, physio = self._make_pair()
        monkeypatch.setattr(
            physio,
            "_dynamic_cfl_substeps",
            lambda alpha, beta, D, dtype, total_synaptic_input=None: None,
        )
        physio._n_sub = brunel._n_sub
        physio._dt_sub = brunel._dt_sub
        integrator = EulerIntegrator()
        zero = tf.zeros([1, 1], dtype=tf.float64)
        syn = {"I_syn": zero, "g_syn": zero}
        state_b = brunel.get_initial_state()
        state_p = [tf.identity(s) for s in state_b]
        prev = 0
        for target in (50, 100, 200):
            for _ in range(target - prev):
                state_b, _ = integrator.step(brunel, state_b, syn)
                state_p, _ = integrator.step(physio, state_p, syn)
            prev = target
            obs_b = brunel.observables(state_b)
            obs_p = physio.observables(state_p)
            mass_p = float(tf.reduce_sum(state_p[0]) * physio.dV + state_p[1][0, 0])
            assert mass_p == pytest.approx(1.0, abs=1e-6), f"mass @ {target}"
            for key in ("firing_rate", "v_mean", "p_refractory"):
                vb = float(obs_b[key].numpy()[0, 0])
                vp = float(obs_p[key].numpy()[0, 0])
                assert abs(vb - vp) < 1e-12, f"{key} @ step {target}"


class TestPhysioLIFStationaryEq21:
    """Стационарная частота против обобщённого уравнения (21) Brunel (2000).

    Формула — context/Brunel - 2000 - Dynamics of sparsely connected
    networks of excitatory and inhibitory spiking neurons.pdf, eq. (21):

        ν0 = [τ_rp + τ_m·√π · ∫_{y_r}^{y_th} erfcx(-u) du]⁻¹,
        y = (V − μ)/σ,

    с подстановкой μ → V_ss = E_L + I_inj/g_L, σ → σ_I/√(g_L·C_m)
    (= √2·σ_V: у Брюнеля σ² вдвое больше стационарной дисперсии ОУ,
    а σ_V² = D·τ_m — ловушка №3 docs/troubleshooting.md). Реализация —
    helper lif_stationary_rate выше.

    Протокол (по брифу): float64, прогон до стационара
    (T ≥ 20·τ_rp + 5·τ_m), усреднение по последним 20% шагов.
    """

    def test_near_threshold_grid250(self):
        """Near-threshold: V_ss = V_th − 0.5·σ_V, rel < 0.2% (grid 250).

        «Рабочая» геометрия, как у теста BrunelFokkerPlanck (не
        дальнепороговая — ловушка №4 troubleshooting): V_reset на 8 мВ
        ниже V_ss, домен [−80, V_th] (v_min как в brunel-тесте).
        σ_V = 6 мВ: при σ_V = 4 мВ расхождение 0.29% (пороговый слой
        чувствителен к дискретизации ближе к порогу), σ_V = 6 мВ —
        0.107%; на узком домене [V_reset, V_th] здесь 1.8% (ловушка №1
        касается высоких токов, но и near-threshold широкий домен
        точнее).
        """
        neuraltide.config.set_dtype(tf.float64)
        c_m, g_l, e_l, v_th = 1.0, 0.1, -60.0, -45.0
        sig_v = 6.0
        v_ss = v_th - 0.5 * sig_v
        v_reset = v_ss - 8.0
        i_inj = g_l * (v_ss - e_l)
        sig_i = sig_v * np.sqrt(2.0 * g_l * c_m)
        pop = PhysioLIFPopulation(
            dt=0.5,
            params={
                "C_m": c_m,
                "g_L": g_l,
                "E_L": e_l,
                "V_th": v_th,
                "V_reset": v_reset,
                "tau_rp": 2.0,
                "I_inj": i_inj,
                "sigma_I": sig_i,
            },
            grid_size=250,
            v_min=-80.0,
        )
        n_steps = 1200  # T = 600 мс ≥ 20·τ_rp + 5·τ_m = 90 мс
        rates = make_rate_scan_fn(pop)(pop.get_initial_state(), n_steps).numpy()
        n_win = round(n_steps * 0.2)
        nu_sim = float(np.mean(rates[-n_win:]))
        nu_ref = lif_stationary_rate(
            i_total=i_inj,
            sigma_i=sig_i,
            c_m=c_m,
            g_l=g_l,
            e_l=e_l,
            v_th=v_th,
            v_reset=v_reset,
        )
        assert abs(nu_sim - nu_ref) / nu_ref < 0.002
        assert np.all(np.isfinite(rates))
        assert np.all(rates >= 0.0)

    def test_suprathreshold_grid500(self):
        """Suprathreshold (V_ss на 20 мВ выше порога): rel < 4% (grid 500).

        Зеркало теста сходимости по сетке BrunelFokkerPlanck (μ=40,
        σ=2, grid 500): в надпороговом режиме ошибка доминирует по
        пространству (тонкий пороговый слой при σ=2 мВ на сетке),
        и у BrunelFokkerPlanck здесь тот же класс точности (~4%).
        """
        neuraltide.config.set_dtype(tf.float64)
        c_m, g_l, e_l = 1.0, 0.05, 0.0
        v_th, v_reset = 20.0, 10.0
        mu, sigma = 40.0, 2.0
        i_inj = g_l * (mu - e_l)
        sig_i = sigma * np.sqrt(g_l / c_m)
        pop = PhysioLIFPopulation(
            dt=0.5,
            params={
                "C_m": c_m,
                "g_L": g_l,
                "E_L": e_l,
                "V_th": v_th,
                "V_reset": v_reset,
                "tau_rp": 2.0,
                "I_inj": i_inj,
                "sigma_I": sig_i,
            },
            grid_size=500,
            v_min=-80.0,
        )
        n_steps = 1600  # T = 800 мс ≥ 20·τ_rp + 5·τ_m = 140 мс
        rates = make_rate_scan_fn(pop)(pop.get_initial_state(), n_steps).numpy()
        n_win = round(n_steps * 0.2)
        nu_sim = float(np.mean(rates[-n_win:]))
        nu_ref = lif_stationary_rate(
            i_total=i_inj,
            sigma_i=sig_i,
            c_m=c_m,
            g_l=g_l,
            e_l=e_l,
            v_th=v_th,
            v_reset=v_reset,
        )
        assert abs(nu_sim - nu_ref) / nu_ref < 0.04
        assert np.all(np.isfinite(rates))
        assert np.all(rates >= 0.0)
