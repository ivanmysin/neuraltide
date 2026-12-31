"""Пин эталонных чисел FP-ядра (refactor-invariance).

nu/mass собраны на коде ДО рефакторинга (HEAD 4edf47a, скрипт
/tmp/fp_ref_step1.py): float64, один BrunelFokkerPlanck с параметрами из
docstring-примера (dt=0.5, tau_m=20, v_theta=20, v_reset=10, tau_rp=2,
mu_0=20, sigma_ext=2, grid_size=300, v_min=-80.0), EulerIntegrator, 200 шагов.
v_mean пересчитан по активной массе; эталоны записаны 17 значащими цифрами
(%.17g, точный round-trip double).
"""

import pytest
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

PARAMS = {
    "tau_m": {"value": 20.0, "trainable": False},
    "v_theta": {"value": 20.0, "trainable": False},
    "v_reset": {"value": 10.0, "trainable": False},
    "tau_rp": {"value": 2.0, "trainable": False},
    "mu_0": {"value": 20.0, "trainable": False},
    "sigma_ext": {"value": 2.0, "trainable": False},
}

# step: (nu_hz, mass, v_mean) — nu/mass до рефакторинга; v_mean пересчитан
# независимо как Σ(V·P)·dV / ΣP·dV по активной массе.
REFERENCE = {
    50: (20.89065424578423, 0.99999999999999989, 16.48933044438246),
    100: (17.460687615186494, 1.0000000000000002, 15.963295567143154),
    200: (18.0784711509522, 1.0, 16.053165809580818),
}


def test_fp_core_matches_prerefactor_reference():
    neuraltide.config.set_dtype(tf.float64)
    pop = BrunelFokkerPlanck(dt=0.5, params=PARAMS, grid_size=300, v_min=-80.0)
    integrator = EulerIntegrator()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}

    state = pop.get_initial_state()
    dV = tf.constant(pop.dV, dtype=tf.float64)
    checkpoints = {}
    for step in range(1, 201):
        state, _ = integrator.step(pop, state, syn)
        if step in REFERENCE:
            P, p_r, _buf = state
            obs = pop.observables(state)
            nu_hz = float(obs["firing_rate"].numpy()[0, 0])
            v_mean = float(obs["v_mean"].numpy()[0, 0])
            mass = float(tf.reduce_sum(P) * dV + p_r[0, 0])
            checkpoints[step] = (nu_hz, mass, v_mean)

    for step, (nu_ref, mass_ref, vmean_ref) in REFERENCE.items():
        nu_hz, mass, v_mean = checkpoints[step]
        assert nu_hz == pytest.approx(nu_ref, abs=1e-12), f"nu @ step {step}"
        assert mass == pytest.approx(mass_ref, abs=1e-12), f"mass @ step {step}"
        assert v_mean == pytest.approx(vmean_ref, abs=1e-12), f"v_mean @ step {step}"
