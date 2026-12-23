import tensorflow as tf
from typing import Dict, Tuple

import neuraltide
import neuraltide.config
from neuraltide.core.base import SynapseModel
from neuraltide.core.types import TensorType, StateList, cast_if_needed


class TsodyksMarkramSynapse(SynapseModel):
    """
    Синапс Цойдокса-Маркрама с кратковременной пластичностью (STP).

    Состояние: [R, U, A], каждое shape [n_pre, n_post].

    Уравнения (аналитическое решение между шагами):
        a_  = A * exp(-dt/tau_d)
        r_  = 1 + (R - 1 + tau_d/(tau_d - tau_r)*A) * exp(-dt/tau_r)
              - tau_d/(tau_d - tau_r)*A
        u_  = U * exp(-dt/tau_f)
        U_new = u_ + Uinc*(1 - u_)*FRpre_normed
        released = U_new * r_ * FRpre_normed
        R_new = r_ - released
        A_new = a_ + released
    """

    def __init__(self, n_pre: int, n_post: int, dt: float, params: dict, **kwargs):
        super().__init__(n_pre=n_pre, n_post=n_post, dt=dt, **kwargs)

        self.gsyn_max = self._make_param(params, "gsyn_max")
        self.tau_f = self._make_param(params, "tau_f")
        self.tau_d = self._make_param(params, "tau_d")
        self.tau_r = self._make_param(params, "tau_r")
        self.Uinc = self._make_param(params, "Uinc")
        self.pconn = self._make_param(params, "pconn")
        self.e_r = self._make_param(params, "e_r")

        self.state_size = [
            tf.TensorShape([n_pre, n_post]),
            tf.TensorShape([n_pre, n_post]),
            tf.TensorShape([n_pre, n_post]),
        ]

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        dtype = neuraltide.config.get_dtype()
        return [
            tf.ones([batch_size, self.n_pre, self.n_post], dtype=dtype),
            tf.zeros([batch_size, self.n_pre, self.n_post], dtype=dtype),
            tf.zeros([batch_size, self.n_pre, self.n_post], dtype=dtype),
        ]

    def forward(
        self,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
        state: StateList,
        dt: float,
    ) -> Tuple[Dict[str, TensorType], StateList]:
        R, U, A = state

        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        pconn = _c(self.pconn, dtype)
        tau_d = tf.maximum(_c(self.tau_d, dtype), 1e-6)
        tau_f = tf.maximum(_c(self.tau_f, dtype), 1e-6)
        tau_r = tf.maximum(_c(self.tau_r, dtype), 1e-6)
        Uinc = _c(self.Uinc, dtype)
        gsyn_max = _c(self.gsyn_max, dtype)
        e_r = _c(self.e_r, dtype)

        # pre_rate [B, n_pre] -> [B, n_pre, 1] (батч-ось сохраняется;
        # прежний transpose корректен только при B=1)
        firing_probs = dt * pre_firing_rate / 1000.0
        FRpre_normed = pconn * firing_probs[:, :, tf.newaxis]

        tau1r = tf.math.divide_no_nan(tau_d, tau_d - tau_r)

        exp_d = tf.exp(-dt / tau_d)
        exp_f = tf.exp(-dt / tau_f)
        exp_r = tf.exp(-dt / tau_r)

        a_ = A * exp_d
        r_ = 1.0 + (R - 1.0 + tau1r * A) * exp_r - tau1r * A
        u_ = U * exp_f

        U_new = u_ + Uinc * (1.0 - u_) * FRpre_normed
        released = U_new * r_ * FRpre_normed

        A_new = a_ + released
        R_new = r_ - released

        g_eff = gsyn_max * A_new
        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        I_pair = g_eff * (e_r - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(g_eff, axis=-2)

        return ({"I_syn": I_syn, "g_syn": g_syn}, [R_new, U_new, A_new])

    def derivatives(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> StateList:
        """
        Compute derivatives for the Tsodyks-Markram short-term plasticity dynamics.

        Differential equations:
            dA/dt = -A/tau_d + U * R * s_input
            dU/dt = -U/tau_f + Uinc * (1 - U) * s_input
            dR/dt = (1 - R - A)/tau_r - U * R * s_input

        where s_input = pconn * firing_probability (converted to rate)
        """
        R, U, A = state

        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        pconn = _c(self.pconn, dtype)
        tau_d = tf.maximum(_c(self.tau_d, dtype), 1e-6)
        tau_f = tf.maximum(_c(self.tau_f, dtype), 1e-6)
        tau_r = tf.maximum(_c(self.tau_r, dtype), 1e-6)
        Uinc = _c(self.Uinc, dtype)

        firing_probs = pre_firing_rate / 1000.0
        s_input = pconn * firing_probs[:, :, tf.newaxis]  # [B, n_pre, n_post]

        dA_dt = -A / tau_d + U * R * s_input

        dU_dt = -U / tau_f + Uinc * (1.0 - U) * s_input

        dR_dt = (1.0 - R - A) / tau_r - U * R * s_input

        dR_dt = neuraltide.config.maybe_check_numerics(
            dR_dt, "TsodyksMarkram dR/dt NaN"
        )
        dU_dt = neuraltide.config.maybe_check_numerics(
            dU_dt, "TsodyksMarkram dU/dt NaN"
        )
        dA_dt = neuraltide.config.maybe_check_numerics(
            dA_dt, "TsodyksMarkram dA/dt NaN"
        )

        return [dR_dt, dU_dt, dA_dt]

    def compute_current(
        self,
        state: StateList,
        pre_firing_rate: TensorType,
        post_voltage: TensorType,
    ) -> Dict[str, TensorType]:
        """
        Compute synaptic current and conductance from state.

        Used after numerical integration to compute currents.
        """

        dtype = neuraltide.config.get_dtype()
        _c = cast_if_needed
        gsyn_max = _c(self.gsyn_max, dtype)
        e_r = _c(self.e_r, dtype)

        if len(state) > 0:
            R_new, U_new, A_new = state
            g_eff = gsyn_max * A_new
        else:
            firing_probs = pre_firing_rate / 1000.0
            FRpre_normed = _c(self.pconn, dtype) * firing_probs[:, :, tf.newaxis]
            g_eff = gsyn_max * FRpre_normed

        post_v = post_voltage[:, tf.newaxis, :]  # [B, 1, n_post]
        I_pair = g_eff * (e_r - post_v)
        I_syn = tf.reduce_sum(I_pair, axis=-2)  # [B, n_post]
        g_syn = tf.reduce_sum(g_eff, axis=-2)

        return {"I_syn": I_syn, "g_syn": g_syn}

    @property
    def parameter_spec(self) -> Dict[str, Dict[str, any]]:
        return {
            "gsyn_max": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.gsyn_max.trainable,
                "constraint": "NonNegConstraint",
                "units": "mS/cm^2",
            },
            "tau_f": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.tau_f.trainable,
                "constraint": "MinMaxConstraint",
                "units": "ms",
            },
            "tau_d": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.tau_d.trainable,
                "constraint": "MinMaxConstraint",
                "units": "ms",
            },
            "tau_r": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.tau_r.trainable,
                "constraint": "MinMaxConstraint",
                "units": "ms",
            },
            "Uinc": {
                "shape": (self.n_pre, self.n_post),
                "trainable": self.Uinc.trainable,
                "constraint": "MinMaxConstraint",
                "units": "dimensionless",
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
