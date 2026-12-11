import numpy as np
import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.types import StateList, TensorType
from neuraltide.populations.fokker_planck import FokkerPlanckPopulation


class BrunelFokkerPlanck(FokkerPlanckPopulation):
    """
    Популяция ЛИФ-нейронов в приближении Фоккера–Планка (Brunel, 2000,
    модель A: одинаковые нейроны), записанная в АБСОЛЮТНОМ
    физиологическом фрейме (мВ).

    Уравнение:

        ∂P/∂t = D · ∂²P/∂V² − ∂/∂V [ a(V) · P ]

        a(V) = [ −g_L (V − E_L) + I_syn(t) + I_inj ] / C_m
        D    = σ_I² / (2 C_m²)

    Единицы: V в мВ, t в мс, C_m в мкФ/см², g_L в мС/см²,
    I_syn и I_inj в мкА/см², σ_I в мкА/см², D в мВ²/мс.

    Граничные условия:
        - V_th: поглощающая граница, P(V_th, t) = 0; частота разрядов —
          поток через порог:
              ν = a(V_th) P(V_th−) + D ∂P/∂V |_{V_th−}
          (для a ≥ 0; при a < 0 остаётся только диффузионный член);
        - V_reset: отражающая граница; поток ν(t−τ_rp) реинжектируется
          в точку сброса;
        - рефрактерная масса p_r(t) = ∫_{t−τ_rp}^{t} ν(u) du;
        - нормировка ∫P dV + p_r = 1.

    Связь с сетью: I_syn — суммарный синаптический ток в мкА/см².
    Если синапс задан в физиологических единицах (gsyn в мС/см²,
    e_r в мВ), произведение gsyn·(e_r − V) уже даёт мкА/см², поэтому
    никакого пересчёта не требуется.

    Численная схема: полностью неявный (backward Euler) upwind
    конечно-объёмный шаг. Матрица I − dt·L — M-матрица, поэтому схема
    безусловно устойчива и сохраняет массу и положительность при любом
    dt. Внутри `derivatives` решается трёхдиагональная система, а
    возвращается эффективная производная (P_new − P)/dt; это делает
    шаг точным для `EulerIntegrator` и не требует CFL-субшагов.
    Используйте `EulerIntegrator` (Heun/RK4 с этой популяцией
    некорректны).

    Состояние: [P, p_r, nu_buf]:
        P:      [B, grid_size] — плотность вероятности на сетке V;
        p_r:    [B, 1]         — рефрактерная масса;
        nu_buf: [B, n_delay]   — история ν (1/мс), буфер задержки.

    Параметры (params):
        C_m:      удельная ёмкость мембраны (мкФ/см²);
        g_L:      проводимость утечки (мС/см²);
        E_L:      потенциал утечки (мВ);
        V_th:     порог (мВ);
        V_reset:  потенциал сброса (мВ);
        tau_rp:   рефрактерный период (мс);
        I_inj:    тонический ток (мкА/см²), по умолчанию 0;
        sigma_I:  амплитуда белого шума тока (мкА/см²), по умолчанию 0.30.

    Канонические физиологические значения:
        C_m = 1, g_L = 0.1 (τ_m = 10 мс), E_L = V_reset = −60 мВ,
        V_th = −45 мВ, tau_rp = 2 мс, sigma_I = 0.30 мкА/см².

    Пример:
        pop = BrunelFokkerPlanck(
            dt=0.5,
            params={
                "C_m":     {"value": 1.0,   "trainable": False},
                "g_L":     {"value": 0.1,   "trainable": False},
                "E_L":     {"value": -60.0, "trainable": False},
                "V_th":    {"value": -45.0, "trainable": False},
                "V_reset": {"value": -60.0, "trainable": False},
                "tau_rp":  {"value": 2.0,   "trainable": False},
                "I_inj":   {"value": 0.9,   "trainable": False},
                "sigma_I": {"value": 0.30,  "trainable": False},
            },
            grid_size=300,
        )
    """

    _DEFAULTS = {
        "I_inj": 0.0,
        "sigma_I": 0.30,
        # NMDA voltage dependence (Mg block).  Defaults are the canonical
        # Jahr-Stevens values; g_nmda itself arrives through the graph.
        "E_NMDA": 0.0,
        "Mg": 1.0,
        "gamma_Mg": 0.062,
    }

    def __init__(
        self,
        dt: float,
        params: dict,
        grid_size: int = 300,
        name: str = "brunel_fokker_planck",
        **kwargs,
    ):
        # Копия, чтобы не мутировать переданный словарь при добавлении
        # необязательных параметров.
        params = dict(params)
        for key, default in self._DEFAULTS.items():
            if key not in params:
                params[key] = {"value": default, "trainable": False}
        self._params = params
        self._validate_params(params)

        v_reset = self._param_value(params["V_reset"])
        v_theta = self._param_value(params["V_th"])
        if v_theta <= v_reset:
            raise ValueError(
                "BrunelFokkerPlanck: V_th must be greater than V_reset, "
                f"got V_th={v_theta}, V_reset={v_reset}"
            )

        super().__init__(
            n_units=1,
            dt=dt,
            grid_size=grid_size,
            v_min=v_reset,
            v_max=v_theta,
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
        self.E_NMDA = self._make_param(self._params, "E_NMDA")
        self.Mg = self._make_param(self._params, "Mg")
        self.gamma_Mg = self._make_param(self._params, "gamma_Mg")

        # Сброс совпадает с нижней границей сетки. Если V_reset
        # trainable, индекс всё равно фиксируется: сетка строится по
        # значению из params, а не по переменной.
        self._reset_index = 0

        # Длина буфера задержки рефрактерности (в шагах dt)
        rp = self._param_value(self._params["tau_rp"])
        self._n_delay = max(1, round(float(rp) / dt))

        self.state_size = [
            tf.TensorShape([1, self.grid_size]),
            tf.TensorShape([1, 1]),
            tf.TensorShape([1, self._n_delay]),
        ]

        dtype = neuraltide.config.get_dtype()
        self._v_grid = self._v_grid_or_linspace(dtype)
        self._inject_mask = tf.one_hot(self._reset_index, self.grid_size, dtype=dtype)[
            tf.newaxis, :
        ]

    @staticmethod
    def _param_value(spec) -> float:
        return float(spec["value"] if isinstance(spec, dict) else spec)

    @classmethod
    def _validate_params(cls, params: dict) -> None:
        required = ["C_m", "g_L", "E_L", "V_th", "V_reset", "tau_rp"]
        for name in required:
            if name not in params:
                raise ValueError(
                    f"BrunelFokkerPlanck: required parameter '{name}' "
                    f"not found in params."
                )
        if cls._param_value(params["C_m"]) <= 0.0:
            raise ValueError("BrunelFokkerPlanck: C_m must be positive")
        if cls._param_value(params["g_L"]) <= 0.0:
            raise ValueError("BrunelFokkerPlanck: g_L must be positive")
        if cls._param_value(params["sigma_I"]) < 0.0:
            raise ValueError("BrunelFokkerPlanck: sigma_I must be non-negative")

    # ------------------------------------------------------------------ #
    # Физиология
    # ------------------------------------------------------------------ #

    def nmda_block(self, v_grid: TensorType) -> TensorType:
        """B(V) = 1 / (1 + (Mg/3.57) exp(−γ V)) — Mg²⁺-блок (V в мВ)."""
        dtype = neuraltide.config.get_dtype()
        mg = tf.cast(self.Mg[0], dtype)
        gamma = tf.cast(self.gamma_Mg[0], dtype)
        return 1.0 / (1.0 + (mg / 3.57) * tf.exp(-gamma * v_grid))

    def drift(
        self,
        v_grid: TensorType,
        i_syn: TensorType,
        g_nmda: TensorType | None = None,
    ) -> TensorType:
        """d V/dt (мВ/мс) как функция V и синаптических входов.

        Args:
            v_grid: [1, grid_size] — потенциалы сетки, мВ.
            i_syn:  [B, 1] — суммарный синаптический ток AMPA/GABA,
                    мкА/см² (посчитан синапсами при v_mean).
            g_nmda: [B, 1] — пре-блочная NMDA-проводимость, мС/см².
                    Если задана, Mg-блок B(V) усредняется по P(V) внутри
                    FP-решателя, а не вычисляется при <V>.

        Returns:
            [B, grid_size] — дрейф a(V), мВ/мс.
        """
        dtype = neuraltide.config.get_dtype()
        c_m = tf.cast(self.C_m[0], dtype)
        g_l = tf.cast(self.g_L[0], dtype)
        e_l = tf.cast(self.E_L[0], dtype)
        i_inj = tf.cast(self.I_inj[0], dtype)
        i_syn = tf.cast(i_syn, dtype)
        a = (-g_l * (v_grid - e_l) + i_inj + i_syn) / c_m
        if g_nmda is not None:
            g_nmda = tf.cast(g_nmda, dtype)
            e_nmda = tf.cast(self.E_NMDA[0], dtype)
            b = self.nmda_block(v_grid)
            a = a + g_nmda * b * (e_nmda - v_grid) / c_m
        return a

    def diffusion(self) -> TensorType:
        """D = σ_I² / (2 C_m²), мВ²/мс."""
        dtype = neuraltide.config.get_dtype()
        c_m = tf.cast(self.C_m[0], dtype)
        sigma = tf.cast(self.sigma_I[0], dtype)
        return sigma * sigma / (2.0 * c_m * c_m)

    def _operator_diagonals(
        self, a: TensorType, d: TensorType
    ) -> tuple[TensorType, TensorType, TensorType]:
        """Диагонали оператора L: dP/dt = L P (upwind + диффузия).

        Возвращает (low, diag, up) полной длины [B, M] в компактной
        конвенции `tf.linalg.tridiagonal_solve`: low[j] = L[j+1, j],
        diag[j] = L[j, j], up[j] = L[j−1, j] (up[0] и low[-1] не
        используются).
        """
        dtype = neuraltide.config.get_dtype()
        dV = tf.constant(self.dV, dtype=dtype)
        # Скорости на гранях: [B, M-1]
        af = 0.5 * (a[:, 1:] + a[:, :-1])
        ci = tf.where(af >= 0.0, af, 0.0) + d / dV
        c1 = tf.where(af < 0.0, af, 0.0) - d / dV
        zero = tf.zeros_like(a[:, :1])

        # diag[:-1] += -ci/dV; up[:-1] += -c1/dV
        diag = tf.concat([-ci / dV, zero], axis=1)
        up = tf.concat([-c1 / dV, zero], axis=1)
        # low[1:] += ci/dV; diag[1:] += c1/dV
        low = tf.concat([zero, ci / dV], axis=1)
        diag = diag + tf.concat([zero, c1 / dV], axis=1)
        return low, diag, up

    # ------------------------------------------------------------------ #
    # Состояние
    # ------------------------------------------------------------------ #

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        dtype = neuraltide.config.get_dtype()
        tau_m = self.C_m[0] / self.g_L[0]
        sigma_v = tf.sqrt(tf.maximum(2.0 * self.diffusion() * tau_m, 1e-6))
        center = tf.cast(self.E_L[0], dtype)
        P = self._gaussian_initial_state(center, sigma_v)
        P = tf.broadcast_to(P, [batch_size, self.grid_size])
        p_r = tf.zeros([batch_size, 1], dtype=dtype)
        nu_buf = tf.zeros([batch_size, self._n_delay], dtype=dtype)
        return [P, p_r, nu_buf]

    def derivatives(
        self,
        state: StateList,
        total_synaptic_input: dict[str, TensorType],
    ) -> StateList:
        P, p_r, nu_buf = state
        I_syn = total_synaptic_input["I_syn"]
        g_nmda = total_synaptic_input.get("g_nmda")

        dtype = neuraltide.config.get_dtype()
        dV = tf.constant(self.dV, dtype=dtype)
        dt = tf.constant(self.dt, dtype=dtype)
        d = self.diffusion()
        if g_nmda is None:
            g_nmda = tf.zeros([tf.shape(P)[0], 1], dtype=dtype)
        a = self.drift(self._v_grid, I_syn, g_nmda)

        low, diag, up = self._operator_diagonals(a, d)
        batch = tf.shape(P)[0]
        zero = tf.zeros([batch, 1], dtype=dtype)
        one = tf.ones([batch, 1], dtype=dtype)

        # A = I − dt·L. `low/diag/up` — в конвенции scipy banded
        # (up[j] = L[j, j+1], low[j] = L[j, j−1-сдвиг]); tf.linalg
        # .tridiagonal_solve в compact-формате ожидает super с выравниванием
        # влево и sub с выравниванием вправо. Переводим явно.
        m = self.grid_size
        super_a = tf.concat(
            [-dt * up[:, : m - 2], tf.zeros([batch, 2], dtype=dtype)], axis=1
        )
        diag_a = tf.concat(
            [1.0 - dt * diag[:, : m - 1], one], axis=1
        )
        # A[M-1, M-2] = 0 (пороговая строка не зависит от P[-2]).
        sub_a = tf.concat(
            [
                zero,
                -dt * low[:, 1 : m - 1],
                tf.zeros([batch, 1], dtype=dtype),
            ],
            axis=1,
        )
        diagonals = tf.stack([super_a, diag_a, sub_a], axis=1)

        nu_delayed = nu_buf[:, 0:1]
        rhs = P + dt * nu_delayed / dV * self._inject_mask
        rhs = tf.concat([rhs[:, :-1], zero], axis=1)

        P_new = tf.linalg.tridiagonal_solve(
            diagonals, rhs[..., tf.newaxis], partial_pivoting=False
        )[..., 0]
        P_new = tf.maximum(P_new, 0.0)
        P_new = tf.concat([P_new[:, :-1], zero], axis=1)

        # Поток через порог: адвекция (upwind) + диффузия.
        a_last = 0.5 * (a[:, -1] + a[:, -2])
        P_up = tf.where(a_last >= 0.0, P_new[:, -2], 0.0)
        J_out = a_last * P_up + d * (P_new[:, -2] - P_new[:, -1]) / dV
        nu_now = tf.maximum(J_out, 0.0)[:, tf.newaxis]

        p_r_new = tf.maximum(p_r + dt * (nu_now - nu_delayed), 0.0)
        nu_buf_new = tf.concat([nu_buf[:, 1:], nu_now], axis=1)

        # Эффективная производная: шаг Эйлера даёт ровно новое состояние.
        dP = (P_new - P) / dt
        dp_r = (p_r_new - p_r) / dt
        dbuf = (nu_buf_new - nu_buf) / dt
        return [dP, dp_r, dbuf]

    def get_firing_rate(self, state: StateList) -> TensorType:
        """Частота (Гц) — последний поток через порог в буфере ν (1/мс).

        Индексация через `...` поддерживает как состояние [B, ...], так и
        стек скана [T, B, ...].
        """
        return 1000.0 * state[2][..., -1:]

    def observables(self, state: StateList) -> dict[str, TensorType]:
        dtype = neuraltide.config.get_dtype()
        P = state[0]
        dV = tf.constant(self.dV, dtype=dtype)
        mass = tf.reduce_sum(P, axis=-1) * dV
        v_mean = tf.reduce_sum(self._v_grid * P, axis=-1) * dV / tf.maximum(
            mass, 1e-9
        )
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
            "E_NMDA": {
                "shape": (1,),
                "trainable": self.E_NMDA.trainable,
                "constraint": self._constraint_name(self.E_NMDA),
                "units": "mV",
            },
            "Mg": {
                "shape": (1,),
                "trainable": self.Mg.trainable,
                "constraint": self._constraint_name(self.Mg),
                "units": "mM",
            },
            "gamma_Mg": {
                "shape": (1,),
                "trainable": self.gamma_Mg.trainable,
                "constraint": self._constraint_name(self.gamma_Mg),
                "units": "1/mV",
            },
        }

    def _constraint_name(self, var: tf.Variable) -> str:
        if var.constraint is not None:
            return var.constraint.__class__.__name__
        return None
