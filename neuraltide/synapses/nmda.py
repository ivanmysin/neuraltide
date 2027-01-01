import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.base import (
    SynapseModel,
    _make_minmax_constraint,
    _parse_param_spec,
)
from neuraltide.core.types import StateList, TensorType, cast_if_needed


class NMDASynapse(SynapseModel):
    """
    NMDA синапс с двойной экспонентой и магниевым блоком.

    Состояние: [gnmda, dgnmda], shape [n_pre, n_post].

    ОДУ (derivatives):
        d(gnmda)/dt  = dgnmda
        d(dgnmda)/dt = (s_input - gnmda - (tau1 + tau2)*dgnmda) / (tau1*tau2)
    где s_input = pconn_nmda * (nu_pre / 1000) — входная частота nu_pre в Гц,
    приведённая к кГц (та же семантика drive-терма, что у derivatives).

    forward() — один шаг полу-неявного Эйлера этой ОДУ с шагом dt:
    обновлённый dgnmda используется для gnmda
    (gnmda_new = gnmda + dt*dgnmda_new). Это не аналитический пропагатор.

    Магниевый блок:
        mg_block = 1 / (1 + Mgb * exp(-av*(post_v - v_ref)))

    current-словарь дополнительно содержит pre-block `g_nmda` (без Mg-блока)
    и `I_nmda_mean == I_syn`; это позволяет постсинаптической FP-популяции
    применить распределённый Mg-блок без повторного учёта NMDA-тока.

    Args:
        shared_gsyn: если True, `gsyn_max_nmda` — один параметр shape (1, 1),
            broadcast на все пре-/постсинаптические пары.
    """

    def __init__(
        self,
        n_pre: int,
        n_post: int,
        dt: float,
        params: dict,
        shared_gsyn: bool = False,
        **kwargs,
    ):
        super().__init__(n_pre=n_pre, n_post=n_post, dt=dt, **kwargs)

        self.shared_gsyn = shared_gsyn
        if shared_gsyn:
            self.gsyn_max_nmda = self._make_shared_gsyn(params)
        else:
            self.gsyn_max_nmda = self._make_param(params, "gsyn_max_nmda")
        self.tau1_nmda = self._make_param(params, "tau1_nmda")
        self.tau2_nmda = self._make_param(params, "tau2_nmda")
        self.Mgb = self._make_param(params, "Mgb")
        self.av_nmda = self._make_param(params, "av_nmda")
        self.pconn_nmda = self._make_param(params, "pconn_nmda")
        self.e_r_nmda = self._make_param(params, "e_r_nmda")
        self.v_ref = self._make_param(params, "v_ref")

        self.state_size = [
            tf.TensorShape([n_pre, n_post]),
            tf.TensorShape([n_pre, n_post]),
        ]

    def _make_shared_gsyn(self, params: dict) -> tf.Variable:
        raw, train, lo, hi = _parse_param_spec(
            params, "gsyn_max_nmda", f"NMDASynapse '{self.name}'"
        )
        value = tf.constant(raw, dtype=neuraltide.config.get_dtype())
        if int(tf.size(value).numpy()) != 1:
            raise ValueError(
                "NMDASynapse: shared_gsyn=True requires a scalar gsyn_max_nmda."
            )
        return self.add_weight(
            shape=(1, 1),
            initializer=tf.keras.initializers.Constant(
                tf.reshape(value, [1, 1]).numpy()
            ),
            trainable=train,
            constraint=_make_minmax_constraint(lo, hi) if train else None,
            dtype=neuraltide.config.get_dtype(),
            name="gsyn_max_nmda",
        )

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
        состояния [gnmda_new, dgnmda_new].
        """
        gnmda, dgnmda = state

        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        gsyn_max_nmda = _c(self.gsyn_max_nmda, dtype)
        tau1_nmda = tf.maximum(_c(self.tau1_nmda, dtype), 1e-6)
        tau2_nmda = tf.maximum(_c(self.tau2_nmda, dtype), 1e-6)
        Mgb = _c(self.Mgb, dtype)
        av_nmda = _c(self.av_nmda, dtype)
        pconn_nmda = _c(self.pconn_nmda, dtype)
        e_r_nmda = _c(self.e_r_nmda, dtype)
        v_ref = _c(self.v_ref, dtype)

        firing_probs = pre_firing_rate / 1000.0
        s_input = pconn_nmda * firing_probs[:, :, tf.newaxis]  # [B, n_pre, n_post]

        dgnmda_new = dgnmda + dt * (
            s_input - gnmda - (tau1_nmda + tau2_nmda) * dgnmda
        ) / (tau1_nmda * tau2_nmda)
        gnmda_new = gnmda + dt * dgnmda_new

        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        mg_block = 1.0 / (1.0 + Mgb * tf.exp(-av_nmda * (post_v - v_ref)))

        g_nmda = tf.reduce_sum(gsyn_max_nmda * gnmda_new, axis=-2)
        g_eff = gsyn_max_nmda * gnmda_new * mg_block
        I_pair = g_eff * (e_r_nmda - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(g_eff, axis=-2)

        return (
            {
                "I_syn": I_syn,
                "g_syn": g_syn,
                "g_nmda": g_nmda,
                "I_nmda_mean": I_syn,
            },
            [gnmda_new, dgnmda_new],
        )

    def derivatives(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> StateList:
        """
        Compute derivatives for the NMDA synapse dynamics.

        Differential equations:
            d(gnmda)/dt = dgnmda
            d(dgnmda)/dt = (s_input - gnmda - (tau1 + tau2)*dgnmda) / (tau1*tau2)

        where s_input = pconn * firing_probability (converted to rate)
        """
        gnmda, dgnmda = state

        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        pconn = _c(self.pconn_nmda, dtype)
        tau1 = tf.maximum(_c(self.tau1_nmda, dtype), 1e-6)
        tau2 = tf.maximum(_c(self.tau2_nmda, dtype), 1e-6)

        firing_probs = pre_firing_rate / 1000.0
        s_input = pconn * firing_probs[:, :, tf.newaxis]  # [B, n_pre, n_post]

        d_gnmda_dt = dgnmda

        d_dgnmda_dt = (s_input - gnmda - (tau1 + tau2) * dgnmda) / (tau1 * tau2)

        d_gnmda_dt = neuraltide.config.maybe_check_numerics(
            d_gnmda_dt, "NMDA d(gnmda)/dt NaN"
        )
        d_dgnmda_dt = neuraltide.config.maybe_check_numerics(
            d_dgnmda_dt, "NMDA d(dgnmda)/dt NaN"
        )

        return [d_gnmda_dt, d_dgnmda_dt]

    def compute_current(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> dict[str, TensorType]:
        """
        Compute synaptic current and conductance from state.

        `I_syn` и `g_syn` включают Mg-блок по `post_voltage`. Дополнительные
        `g_nmda = Σ_pre(gsyn_max_nmda·gnmda)` не зависит от `post_voltage`,
        а `I_nmda_mean` совпадает с `I_syn`.
        """
        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        gsyn_max_nmda = _c(self.gsyn_max_nmda, dtype)
        Mgb = _c(self.Mgb, dtype)
        av_nmda = _c(self.av_nmda, dtype)
        e_r_nmda = _c(self.e_r_nmda, dtype)
        v_ref = _c(self.v_ref, dtype)

        gnmda = state[0]

        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        mg_block = 1.0 / (1.0 + Mgb * tf.exp(-av_nmda * (post_v - v_ref)))

        g_nmda = tf.reduce_sum(gsyn_max_nmda * gnmda, axis=-2)
        g_eff = gsyn_max_nmda * gnmda * mg_block
        I_pair = g_eff * (e_r_nmda - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(g_eff, axis=-2)

        return {
            "I_syn": I_syn,
            "g_syn": g_syn,
            "g_nmda": g_nmda,
            "I_nmda_mean": I_syn,
        }

    @property
    def parameter_spec(self) -> dict[str, dict[str, any]]:
        return {
            "gsyn_max_nmda": {
                "shape": (1, 1) if self.shared_gsyn else (self.n_pre, self.n_post),
                "trainable": self.gsyn_max_nmda.trainable,
                "constraint": "NonNegConstraint",
                "units": "mS/cm^2",
            },
            "tau1_nmda": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "ms",
            },
            "tau2_nmda": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "ms",
            },
            "Mgb": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "mM",
            },
            "av_nmda": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "mV^-1",
            },
            "pconn_nmda": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": "UnitIntervalConstraint",
                "units": "dimensionless",
            },
            "e_r_nmda": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "mV",
            },
            "v_ref": {
                "shape": (self.n_pre, self.n_post),
                "trainable": False,
                "constraint": None,
                "units": "mV",
            },
        }
