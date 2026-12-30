import warnings

import numpy as np
import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.types import StateList, TensorType
from neuraltide.populations.fokker_planck import FokkerPlanckPopulation


class PhysioLIFPopulation(FokkerPlanckPopulation):
    """
    Популяция физиологических ЛИФ-нейронов в приближении Фоккера–Планка
    в абсолютных (размерных) единицах — частный случай общего FP-ядра
    базового класса. Мембранная динамика:

        C_m · dV/dt = −g_L·(V − E_L) + I_inj + I_syn(t) + шум,
        dV/dt = α − β·V + шум,

    с коэффициентами ядра (τ_m = C_m/g_L):

        α(t) = (g_L·E_L + I_inj + I_syn(t)) / C_m   [B],
        β      = g_L / C_m,
        D      = sigma_I² / (2·C_m²).

    Граничные условия и состояние — как у BrunelFokkerPlanck
    ([P, p_r, nu_buf], поглощающий порог, реинжекция ν(t − τ_rp) в узел
    V_reset, рефрактерная масса p_r, нормировка ∫P dV + p_r = 1).

    Домен сетки по умолчанию — с запасом снизу:
    v_min = min(V_reset, E_L) − 3·σ_V, где
    σ_V = sigma_I/√(2·g_L·C_m) — стационарная дисперсия напряжения
    (эвристика ~99.7 %). V_reset — точка реинжекции, а не граница: шум
    и входы уводят V ниже V_reset, а при E_L < V_reset стационарная масса
    концентрируется около V_ss ≈ E_L; узкий домен [V_reset, V_th] теряет
    эту массу. Явный v_min переопределяет дефолт; при явном
    v_min ≥ min(V_reset, E_L) выдаётся UserWarning («сетка без запаса
    снизу»).

    Начальное распределение — гауссиана с центром min(V_ss, V_th − 3·σ_V),
    где V_ss = E_L + I_inj/g_L — стационарный потенциал покоя, и
    σ_V = √(D·τ_m) = sigma_I/√(2·g_L·C_m) — стационарная дисперсия
    OU-процесса (не √(2·D·τ_m), ловушка №3 troubleshooting).

    Связь с сетью — current-only (фаза 1): в дрейф входит только ток
    I_syn (uA/cm²); суммарная проводимость g_syn НЕ входит в коэффициенты
    (β = g_L/C_m фиксирована параметрами мембраны) — из пар «гsyn/е_r»
    популяция потребляет только синаптический ток; используйте
    синаптические модели, выдающие ток в абсолютных единицах.

    Дискретизация и внутреннее CFL-субшагивание — конечно-объёмная схема
    базового класса. Задержка рефрактерности ν(t − τ_rp) хранится в
    кольцевом буфере из n_delay = τ_rp/dt шагов; поэтому производная
    буфера корректна для метода Эйлера (рекомендуется EulerIntegrator
    или HeunIntegrator).

    Параметры (params):
        C_m:       удельная ёмкость мембраны (uF/cm²);
        g_L:       удельная утечка (mS/cm²);
        E_L:       потенциал покоя (мВ);
        V_th:      пороговый потенциал (мВ);
        V_reset:   потенциал сброса (мВ);
        tau_rp:    рефрактерный период (мс);
        I_inj:     постоянный инжектируемый ток (uA/cm²);
        sigma_I:   стандартное отклонение шумового тока (uA/cm^2).

    Пример:
        pop = PhysioLIFPopulation(
            dt=0.5,
            params={
                'C_m':     {'value': 1.0,  'trainable': False},
                'g_L':     {'value': 0.1,  'trainable': False},
                'E_L':     {'value': -60.0, 'trainable': False},
                'V_th':    {'value': -45.0, 'trainable': False},
                'V_reset': {'value': -60.0, 'trainable': False},
                'tau_rp':  {'value': 2.0,  'trainable': False},
                'I_inj':   {'value': 1.0,  'trainable': True,
                            'min': -2.0, 'max': 4.0},
                'sigma_I': {'value': 0.6,  'trainable': False},
            },
            grid_size=300,
        )
    """

    def __init__(
        self,
        dt: float,
        params: dict,
        grid_size: int = 300,
        v_min: float | None = None,
        name: str = "physio_lif",
        **kwargs,
    ):
        self._params = params
        self._validate_params(params)

        # Порог задаётся параметром, поэтому сетка строится до super().__init__
        v_th = self._param_value(params, "V_th")
        v_reset = self._param_value(params, "V_reset")
        e_l = self._param_value(params, "E_L")
        floor = min(v_reset, e_l)
        if v_min is None:
            # Дефолт: запас снизу от min(V_reset, E_L) на 3·σ_V (~99.7 %).
            # V_reset — точка реинжекции, а не граница: шум и входы уводят
            # V ниже V_reset, а при E_L < V_reset масса сидит около E_L.
            c_m = self._param_value(params, "C_m")
            g_l = self._param_value(params, "g_L")
            sig_i = self._param_value(params, "sigma_I")
            sigma_v = sig_i * np.sqrt(1.0 / (2.0 * g_l * c_m))
            v_min = floor - 3.0 * sigma_v
        elif v_min >= floor:
            warnings.warn(
                "PhysioLIFPopulation: сетка без запаса снизу: шум уводит "
                "V ниже; рекомендуется v_min ≤ min(V_reset, E_L) − 3σ_V",
                UserWarning,
                stacklevel=2,
            )
        super().__init__(
            n_units=1,
            dt=dt,
            grid_size=grid_size,
            v_min=v_min,
            v_max=v_th,
            name=name,
            **kwargs,
        )

        self.C_m = self._make_param(self._params, "C_m")
        self.g_L = self._make_param(self._params, "g_L")
        self.E_L = self._make_param(self._params, "E_L")
        self.V_th = self._make_param(self._params, "V_th")
        self.V_reset = self._make_param(self._params, "V_reset")
        self.tau_rp = self._make_param(self._params, "tau_rp")
        self.I_inj = self._make_param(self._params, "I_inj")
        self.sigma_I = self._make_param(self._params, "sigma_I")

        # Индекс узла сетки, ближайшего к v_reset
        reset_v = self._param_value(self._params, "V_reset")
        self._reset_index = round((reset_v - v_min) / self.dV)
        self._reset_index = min(max(self._reset_index, 0), grid_size - 2)

        # Длина буфера задержки рефрактерности (в шагах dt)
        self._n_delay = max(1, round(self._param_value(self._params, "tau_rp") / dt))

        # Внутреннее субшагивание для устойчивости явной конечно-объёмной
        # схемы. Базовый _cfl_substepping() оценивает диффузионный и
        # адвективный Куранта раздельно (2·D·h ≤ dV², |u|·h ≤ dV), но
        # совместная явная схема «центральная диффузия + upwind-дрейф»
        # устойчива только при комбинированном условии
        # 2·D·h/dV² + |u|·h/dV ≤ 1, т.е. h ≤ dV²/(2·D + |u|·dV).
        # На узком домене [V_reset, V_th] раздельный критерий недостаточен
        # (сеточная неустойчивость и рост массы), поэтому здесь — свой,
        # комбинированный расчёт субшагов. |u| = |β·V − α| оценивается
        # в худшей точке сетки при начальных параметрах.
        c_m = self._param_value(self._params, "C_m")
        g_l = self._param_value(self._params, "g_L")
        sig_i = self._param_value(self._params, "sigma_I")
        i_inj = self._param_value(self._params, "I_inj")
        D0 = sig_i * sig_i / (2.0 * c_m * c_m)
        beta0 = g_l / c_m
        alpha0 = (g_l * self._param_value(self._params, "E_L") + i_inj) / c_m
        span = v_th - v_min
        u_max = max(
            beta0 * span,
            abs(beta0 * v_min - alpha0),
            abs(beta0 * v_th - alpha0),
        )
        dt_lim = self.dV * self.dV / (2.0 * D0 + u_max * self.dV)
        self._n_sub = max(1, int(np.ceil(dt / (0.9 * dt_lim))))
        self._dt_sub = dt / self._n_sub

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
    def _param_value(params: dict, name: str) -> float:
        v = params[name]
        return float(v["value"] if isinstance(v, dict) else v)

    @classmethod
    def _validate_params(cls, params: dict) -> None:
        required = [
            "C_m",
            "g_L",
            "E_L",
            "V_th",
            "V_reset",
            "tau_rp",
            "I_inj",
            "sigma_I",
        ]
        for name in required:
            if name not in params:
                raise ValueError(
                    f"PhysioLIFPopulation: required parameter '{name}' "
                    f"not found in params."
                )

    def _diffusion(self, dtype) -> TensorType:
        c_m = tf.cast(self.C_m[0], dtype)
        sigma = tf.cast(self.sigma_I[0], dtype)
        return sigma * sigma / (2.0 * c_m * c_m)

    def _fp_coefficients(
        self,
        total_synaptic_input: dict[str, TensorType],
        dtype: tf.DType,
    ) -> tuple[TensorType, TensorType, TensorType]:
        """α = (g_L·E_L + I_inj + I_syn)/C_m [B], β = g_L/C_m,
        D = sigma_I²/(2·C_m²). g_syn не входит (current-only, фаза 1)."""
        c_m = tf.cast(self.C_m[0], dtype)
        g_l = tf.cast(self.g_L[0], dtype)
        e_l = tf.cast(self.E_L[0], dtype)
        i_inj = tf.cast(self.I_inj[0], dtype)
        # Синаптический ток per-batch: [B, 1] -> [B], uA/cm²
        i_syn = tf.cast(total_synaptic_input["I_syn"][:, 0], dtype)
        alpha = (g_l * e_l + i_inj + i_syn) / c_m
        beta = g_l / c_m
        D = self._diffusion(dtype)
        return alpha, beta, D

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        dtype = neuraltide.config.get_dtype()
        g_l = tf.cast(self.g_L[0], dtype)
        # τ_m = C_m/g_L; σ_V = √(D·τ_m) — дисперсия стационарного OU.
        tau_m = tf.cast(self.C_m[0], dtype) / g_l
        D = self._diffusion(dtype)
        sigma_v = tf.sqrt(D * tau_m)
        # Стационарный потенциал покоя V_ss = E_L + I_inj/g_L; центр —
        # внутри сетки, даже если V_ss выше порога.
        v_ss = tf.cast(self.E_L[0], dtype) + tf.cast(self.I_inj[0], dtype) / g_l
        v_th = tf.cast(self.V_th[0], dtype)
        center = tf.minimum(v_ss, v_th - 3.0 * sigma_v)
        # Per-sample P [1, grid] -> broadcast на батч.
        P = self._gaussian_initial_state(center, sigma_v)
        P = tf.broadcast_to(P, [batch_size, self.grid_size])
        p_r = tf.zeros([batch_size, 1], dtype=dtype)
        nu_buf = tf.zeros([batch_size, self._n_delay], dtype=dtype)
        return [P, p_r, nu_buf]

    def get_firing_rate(self, state: StateList) -> TensorType:
        dtype = neuraltide.config.get_dtype()
        D = self._diffusion(dtype)
        nu_ms = self._threshold_flux(state[0], D, self.dV)
        return 1000.0 * nu_ms  # 1/мс → Гц, shape [..., 1]

    def observables(self, state: StateList) -> dict[str, TensorType]:
        dtype = neuraltide.config.get_dtype()
        P = state[0]
        dV = tf.constant(self.dV, dtype=dtype)
        # Масса и средний V — per-batch (по последней оси сетки).
        mass = tf.reduce_sum(P, axis=-1) * dV + state[1][:, 0]  # [B]
        v_mean = tf.reduce_sum(self._v_grid * P, axis=-1) * dV / tf.maximum(mass, 1e-9)
        return {
            "firing_rate": self.get_firing_rate(state),
            "v_mean": tf.reshape(v_mean, [-1, 1]),
            "p_refractory": state[1],
        }

    @property
    def parameter_spec(self) -> dict[str, dict[str, any]]:
        return {
            "C_m": {
                "shape": (1,),
                "trainable": self.C_m.trainable,
                "constraint": self._constraint_name(self.C_m),
                "units": "uF/cm^2",
            },
            "g_L": {
                "shape": (1,),
                "trainable": self.g_L.trainable,
                "constraint": self._constraint_name(self.g_L),
                "units": "mS/cm^2",
            },
            "E_L": {
                "shape": (1,),
                "trainable": self.E_L.trainable,
                "constraint": self._constraint_name(self.E_L),
                "units": "mV",
            },
            "V_th": {
                "shape": (1,),
                "trainable": self.V_th.trainable,
                "constraint": self._constraint_name(self.V_th),
                "units": "mV",
            },
            "V_reset": {
                "shape": (1,),
                "trainable": self.V_reset.trainable,
                "constraint": self._constraint_name(self.V_reset),
                "units": "mV",
            },
            "tau_rp": {
                "shape": (1,),
                "trainable": self.tau_rp.trainable,
                "constraint": self._constraint_name(self.tau_rp),
                "units": "ms",
            },
            "I_inj": {
                "shape": (1,),
                "trainable": self.I_inj.trainable,
                "constraint": self._constraint_name(self.I_inj),
                "units": "uA/cm^2",
            },
            "sigma_I": {
                "shape": (1,),
                "trainable": self.sigma_I.trainable,
                "constraint": self._constraint_name(self.sigma_I),
                "units": "uA/cm^2",
            },
        }

    def _constraint_name(self, var: tf.Variable) -> str:
        if var.constraint is not None:
            return var.constraint.__class__.__name__
        return None
