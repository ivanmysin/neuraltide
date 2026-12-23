import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.base import SynapseModel
from neuraltide.core.types import StateList, TensorType


class SecondOrderSynapse(SynapseModel):
    """
    Синапс второго порядка без пластичности.

    Состояние: [g_s, dg_s], каждое shape [n_pre, n_post].

    Уравнение:
        tau1 * tau2 * d²g_s/dt² + (tau1 + tau2) * dg_s/dt + g_s = nu_pre
    где nu_pre = pconn * (rate_pre / 1000) — входная частота в Гц,
    приведённая к кГц (та же семантика drive-терма, что у derivatives).

    forward() — один шаг полу-неявного Эйлера этой ОДУ с шагом dt:
    обновлённый dg_s используется для g_s (g_s_new = g_s + dt*dg_s_new).
    Это не аналитический пропагатор.

    Стационарное состояние: g_s,eq = nu_pre
    Ток: I_syn = gsyn_max * g_s * (e_r - V)
    """

    def __init__(self, n_pre: int, n_post: int, dt: float, params: dict, **kwargs):
        super().__init__(n_pre=n_pre, n_post=n_post, dt=dt, **kwargs)

        self.gsyn_max = self._make_param(params, "gsyn_max")
        self.tau1 = self._make_param(params, "tau1")
        self.tau2 = self._make_param(params, "tau2")
        self.pconn = self._make_param(params, "pconn")
        self.e_r = self._make_param(params, "e_r")

        self.state_size = [
            tf.TensorShape([n_pre, n_post]),
            tf.TensorShape([n_pre, n_post]),
        ]

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        dtype = neuraltide.config.get_dtype()
        return [
            tf.zeros([batch_size, self.n_pre, self.n_post], dtype=dtype),
            tf.zeros([batch_size, self.n_pre, self.n_post], dtype=dtype),
        ]

    def forward(
        self,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
        state: StateList,
        dt: float,
    ) -> tuple[dict[str, TensorType], StateList]:
        """Один шаг полу-неявного Эйлера ОДУ синапса (см. derivatives).

        pre_firing_rate — частота пресинаптической популяции в Гц;
        drive-терм s_input = pconn*nu_pre/1000 совпадает с derivatives()
        (без множителя dt). Возвращает токи, вычисленные для обновлённого
        состояния [g_s_new, dg_s_new].
        """
        g_s, dg_s = state

        dtype = neuraltide.config.get_dtype()
        gsyn_max = tf.cast(self.gsyn_max, dtype)
        tau1 = tf.maximum(tf.cast(self.tau1, dtype), 1e-6)
        tau2 = tf.maximum(tf.cast(self.tau2, dtype), 1e-6)
        pconn = tf.cast(self.pconn, dtype)
        e_r = tf.cast(self.e_r, dtype)

        firing_probs = pre_firing_rate / 1000.0
        s_input = pconn * firing_probs[:, :, tf.newaxis]  # [B, n_pre, n_post]

        tau12 = tau1 * tau2
        t12_sum = tau1 + tau2

        dg_s_new = dg_s + dt * (s_input - t12_sum * dg_s - g_s) / tau12
        g_s_new = g_s + dt * dg_s_new

        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        I_pair = gsyn_max * g_s_new * (e_r - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(gsyn_max * g_s_new, axis=-2)

        return ({"I_syn": I_syn, "g_syn": g_syn}, [g_s_new, dg_s_new])

    def derivatives(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> StateList:
        g_s, dg_s = state

        dtype = neuraltide.config.get_dtype()
        pconn = tf.cast(self.pconn, dtype)
        tau1 = tf.maximum(tf.cast(self.tau1, dtype), 1e-6)
        tau2 = tf.maximum(tf.cast(self.tau2, dtype), 1e-6)

        firing_probs = pre_firing_rate / 1000.0
        s_input = pconn * firing_probs[:, :, tf.newaxis]  # [B, n_pre, n_post]

        tau12 = tau1 * tau2
        t12_sum = tau1 + tau2

        d_g_s_dt = dg_s
        d_dg_s_dt = (s_input - t12_sum * dg_s - g_s) / tau12

        d_g_s_dt = neuraltide.config.maybe_check_numerics(
            d_g_s_dt, "SecondOrder d(g_s)/dt NaN"
        )
        d_dg_s_dt = neuraltide.config.maybe_check_numerics(
            d_dg_s_dt, "SecondOrder d(dg_s)/dt NaN"
        )

        return [d_g_s_dt, d_dg_s_dt]

    def compute_current(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> dict[str, TensorType]:
        dtype = neuraltide.config.get_dtype()
        gsyn_max = tf.cast(self.gsyn_max, dtype)
        e_r = tf.cast(self.e_r, dtype)

        g_s = state[0]

        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        I_pair = gsyn_max * g_s * (e_r - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(gsyn_max * g_s, axis=-2)

        return {"I_syn": I_syn, "g_syn": g_syn}

    @property
    def parameter_spec(self) -> dict[str, dict[str, any]]:
        return {
            "gsyn_max": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.gsyn_max.trainable,
                "constraint": "NonNegConstraint",
                "units": "mS/cm^2",
            },
            "tau1": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.tau1.trainable,
                "constraint": "MinMaxConstraint",
                "units": "ms",
            },
            "tau2": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.tau2.trainable,
                "constraint": "MinMaxConstraint",
                "units": "ms",
            },
            "pconn": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": "UnitIntervalConstraint",
                "units": "dimensionless",
            },
            "e_r": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "mV",
            },
        }
