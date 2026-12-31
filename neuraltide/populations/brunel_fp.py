import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.types import StateList, TensorType
from neuraltide.populations.fokker_planck import FokkerPlanckPopulation


class BrunelFokkerPlanck(FokkerPlanckPopulation):
    """
    Популяция ЛИФ-нейронов в приближении Фоккера–Планка (Brunel, 2000,
    модель A: одинаковые нейроны) — OU-частный случай общего FP-ядра
    базового класса с α = μ/τ_m, β = 1/τ_m, D = σ²/(2τ_m).

    Уравнение (6) из статьи:

        τ_m · ∂P/∂t = (σ²(t)/2) · ∂²P/∂V²
                      + ∂/∂V [ (V − μ(t)) · P ]

    Граничные условия:
        - порог v_theta: поглощающая граница, P(θ, t) = 0;
          частота разрядов ν(t) — поток через порог:
              ν = −(σ²/(2·τ_m)) · ∂P/∂V |_{V=θ}   (уравнения (9), (12) из FP.md)
        - v_reset: реинжекция потока ν(t − τ_rp) в точке сброса
          (уравнение (10));
        - рефрактерная масса p_r(t) = ∫_{t−τ_rp}^{t} ν(u) du
          (уравнение (12));
        - нормировка: ∫P(V,t)dV + p_r(t) = 1.

    Связь с сетью (по умолчанию):
        μ(t) = mu_0 + I_syn(t)   — синаптический ток (мВ) добавляется
                                   к дрейфу;
        σ²(t) = sigma_ext²       — параметр.

    Дискретизация — конечно-объёмная схема базового класса: диффузия —
    центральные разности, дрейф — против потока (upwind); на последней
    грани (у порога) адвективный член отключён, что соответствует
    P(θ) = 0. Задержка рефрактерности ν(t − τ_rp) хранится в кольцевом
    буфере из n_delay = τ_rp/dt шагов; поэтому производная буфера корректна
    для метода Эйлера (рекомендуется EulerIntegrator или HeunIntegrator).

    Состояние: [P, p_r, nu_buf]:
        P:      [1, grid_size] — плотность вероятности на сетке V;
        p_r:    [1, 1]         — рефрактерная масса;
        nu_buf: [1, n_delay]   — история ν (1/мс), буфер задержки.

    Параметры (params):
        tau_m:      мембранная постоянная времени (мс);
        v_theta:    пороговый потенциал (мВ);
        v_reset:    потенциал сброса (мВ);
        tau_rp:     рефрактерный период (мс);
        mu_0:       средний дрейф в покое (мВ);
        sigma_ext:  стандартное отклонение шума (мВ).

    Пример:
        pop = BrunelFokkerPlanck(
            dt=0.5,
            params={
                'tau_m':      {'value': 20.0, 'trainable': False},
                'v_theta':    {'value': 20.0, 'trainable': False},
                'v_reset':    {'value': 10.0, 'trainable': False},
                'tau_rp':     {'value': 2.0,  'trainable': False},
                'mu_0':       {'value': 20.0, 'trainable': True,
                               'min': 0.0, 'max': 40.0},
                'sigma_ext':  {'value': 2.0,  'trainable': True,
                               'min': 0.1, 'max': 6.0},
            },
            grid_size=300,
            v_min=-80.0,
        )
    """

    def __init__(
        self,
        dt: float,
        params: dict,
        grid_size: int = 300,
        v_min: float = -100.0,
        name: str = "brunel_fokker_planck",
        **kwargs,
    ):
        self._params = params
        self._validate_params(params)

        # Порог задаётся параметром, поэтому сетка строится до super().__init__
        v_theta = float(
            params["v_theta"]["value"]
            if isinstance(params["v_theta"], dict)
            else params["v_theta"]
        )
        super().__init__(
            n_units=1,
            dt=dt,
            grid_size=grid_size,
            v_min=v_min,
            v_max=v_theta,
            name=name,
            **kwargs,
        )

        self.tau_m = self._make_param(self._params, "tau_m")
        self.v_theta = self._make_param(self._params, "v_theta")
        self.v_reset = self._make_param(self._params, "v_reset")
        self.tau_rp = self._make_param(self._params, "tau_rp")
        self.mu_0 = self._make_param(self._params, "mu_0")
        self.sigma_ext = self._make_param(self._params, "sigma_ext")

        # Индекс узла сетки, ближайшего к v_reset
        reset_v = self._params["v_reset"]
        reset_v = reset_v["value"] if isinstance(reset_v, dict) else reset_v
        self._reset_index = round((float(reset_v) - v_min) / self.dV)
        self._reset_index = min(max(self._reset_index, 0), grid_size - 2)

        # Длина буфера задержки рефрактерности (в шагах dt)
        rp = self._params["tau_rp"]
        rp = rp["value"] if isinstance(rp, dict) else rp
        self._n_delay = max(1, round(float(rp) / dt))

        # Внутреннее субшагивание для устойчивости явной конечно-объёмной
        # схемы: ограничения Куранта по диффузии и по дрейфу (худший случай
        # |βV − α| ≤ β·span при μ внутри сетки; D = σ²/(2τ), β = 1/τ).
        tau_v = float(
            self._params["tau_m"]["value"]
            if isinstance(self._params["tau_m"], dict)
            else self._params["tau_m"]
        )
        sig_v = float(
            self._params["sigma_ext"]["value"]
            if isinstance(self._params["sigma_ext"], dict)
            else self._params["sigma_ext"]
        )
        D0 = sig_v * sig_v / (2.0 * tau_v)
        beta0 = 1.0 / tau_v
        span = v_theta - v_min
        self._n_sub, self._dt_sub = self._cfl_substepping(dt, self.dV, D0, beta0, span)

        self.state_size = [
            tf.TensorShape([1, self.grid_size]),
            tf.TensorShape([1, 1]),
            tf.TensorShape([1, self._n_delay]),
        ]

        dtype = neuraltide.config.get_dtype()
        self._inject_mask = tf.one_hot(self._reset_index, self.grid_size, dtype=dtype)[
            tf.newaxis, :
        ]

    @staticmethod
    def _validate_params(params: dict) -> None:
        required = ["tau_m", "v_theta", "v_reset", "tau_rp", "mu_0", "sigma_ext"]
        for name in required:
            if name not in params:
                raise ValueError(
                    f"BrunelFokkerPlanck: required parameter '{name}' "
                    f"not found in params."
                )

    def _fp_coefficients(
        self,
        total_synaptic_input: dict[str, TensorType],
        dtype: tf.DType,
    ) -> tuple[TensorType, TensorType, TensorType]:
        """α = μ/τ_m [B], β = 1/τ_m, D = σ²/(2τ_m)."""
        tau = tf.cast(self.tau_m[0], dtype)
        beta = 1.0 / tau
        D = self._sigma2_over_2tau(dtype)
        I_syn = total_synaptic_input["I_syn"]
        # Синаптический вход per-batch: [B, 1] -> [B]
        mu = tf.cast(self.mu_0[0], dtype) + tf.cast(I_syn[:, 0], dtype)
        return mu / tau, beta, D

    def _sigma2_over_2tau(self, dtype) -> TensorType:
        sigma = tf.cast(self.sigma_ext[0], dtype)
        tau = tf.cast(self.tau_m[0], dtype)
        return sigma * sigma / (2.0 * tau)

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        dtype = neuraltide.config.get_dtype()
        mu0 = tf.cast(self.mu_0[0], dtype)
        sigma = tf.cast(self.sigma_ext[0], dtype)
        # Центр начального распределения — внутри сетки, даже если
        # mu_0 > v_theta (режим выше порога)
        center = tf.minimum(mu0, tf.cast(self.v_theta[0], dtype) - 3.0 * sigma)
        # Per-sample P [1, grid] -> broadcast на батч.
        P = self._gaussian_initial_state(center, sigma)
        P = tf.broadcast_to(P, [batch_size, self.grid_size])
        p_r = tf.zeros([batch_size, 1], dtype=dtype)
        nu_buf = tf.zeros([batch_size, self._n_delay], dtype=dtype)
        return [P, p_r, nu_buf]

    def get_firing_rate(self, state: StateList) -> TensorType:
        dtype = neuraltide.config.get_dtype()
        D = self._sigma2_over_2tau(dtype)
        nu_ms = self._threshold_flux(state[0], D, self.dV)
        return 1000.0 * nu_ms  # 1/мс → Гц, shape [..., 1]

    def observables(self, state: StateList) -> dict[str, TensorType]:
        dtype = neuraltide.config.get_dtype()
        P = state[0]
        dV = tf.constant(self.dV, dtype=dtype)
        # Средний V активной (не рефрактерной) массы — per-batch.
        active_mass = tf.reduce_sum(P, axis=-1) * dV  # [B]
        v_mean = (
            tf.reduce_sum(self._v_grid * P, axis=-1)
            * dV
            / tf.maximum(active_mass, 1e-9)
        )
        return {
            "firing_rate": self.get_firing_rate(state),
            "v_mean": tf.reshape(v_mean, [-1, 1]),
            "p_refractory": state[1],
        }

    @property
    def parameter_spec(self) -> dict[str, dict[str, any]]:
        return {
            "tau_m": {
                "shape": (1,),
                "trainable": self.tau_m.trainable,
                "constraint": self._constraint_name(self.tau_m),
                "units": "ms",
            },
            "v_theta": {
                "shape": (1,),
                "trainable": self.v_theta.trainable,
                "constraint": self._constraint_name(self.v_theta),
                "units": "mV",
            },
            "v_reset": {
                "shape": (1,),
                "trainable": self.v_reset.trainable,
                "constraint": self._constraint_name(self.v_reset),
                "units": "mV",
            },
            "tau_rp": {
                "shape": (1,),
                "trainable": self.tau_rp.trainable,
                "constraint": self._constraint_name(self.tau_rp),
                "units": "ms",
            },
            "mu_0": {
                "shape": (1,),
                "trainable": self.mu_0.trainable,
                "constraint": self._constraint_name(self.mu_0),
                "units": "mV",
            },
            "sigma_ext": {
                "shape": (1,),
                "trainable": self.sigma_ext.trainable,
                "constraint": self._constraint_name(self.sigma_ext),
                "units": "mV",
            },
        }

    def _constraint_name(self, var: tf.Variable) -> str:
        if var.constraint is not None:
            return var.constraint.__class__.__name__
        return None
