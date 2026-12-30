"""
Пример: PhysioLIFPopulation — физиологический ЛИФ в приближении
Фоккера–Планка (размерные единицы: uF/cm², mS/cm², мВ, uA/cm², мс).

Демонстрируется:
- Сходимость к стационарной частоте разрядов
- Сравнение с аналитическим решением (уравнение (21) Brunel 2000,
  пересчитанное в физиологические единицы: μ → V_ss = E_L + I/g_L,
  σ → sigma_I/√(g_L·C_m))
- Сохранение полной вероятности ∫P dV + p_r = 1
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import erfcx

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import PhysioLIFPopulation
from neuraltide.utils import seed_everything

seed_everything(42)

# Сверка со стационарной аналитикой численно чувствительна — float64
# устанавливается до создания моделей
neuraltide.config.set_dtype(tf.float64)

dt = 0.5
T = 600  # мс

# Канонические параметры (образец PhasePrecession/lif_model.py):
# τ_m = C_m/g_L = 10 мс. Near-threshold режим: V_ss = E_L + I_inj/g_L
# на 0.5·σ_V ниже порога, V_reset на 8 мВ ниже V_ss; σ_V = 6 мВ.
c_m, g_l, e_l, v_th, tau_rp = 1.0, 0.1, -60.0, -45.0, 2.0
sig_v = 6.0
v_ss = v_th - 0.5 * sig_v
v_reset = v_ss - 8.0
i_inj = g_l * (v_ss - e_l)
sig_i = sig_v * np.sqrt(2.0 * g_l * c_m)

pop = PhysioLIFPopulation(
    dt=dt,
    params={
        "C_m": {"value": c_m, "trainable": False},
        "g_L": {"value": g_l, "trainable": False},
        "E_L": {"value": e_l, "trainable": False},
        "V_th": {"value": v_th, "trainable": False},
        "V_reset": {"value": v_reset, "trainable": False},
        "tau_rp": {"value": tau_rp, "trainable": False},
        "I_inj": {"value": i_inj, "trainable": False},
        "sigma_I": {"value": sig_i, "trainable": False},
    },
    grid_size=250,
    # домен [−80, V_th], как в стационарных тестах: near-threshold
    # сверка с аналитикой на широком домене точнее (по умолчанию
    # v_min = min(V_reset, E_L) − 3·σ_V — запас снизу от шума/входов)
    v_min=-80.0,
)

t_values = np.arange(0, T, dt, dtype=np.float64)

# Прогон — скомпилированным циклом: в этой геометрии комбинированный
# CFL-критерий PhysioLIF даёт ~217 внутренних субшагов на шаг сети,
# и тот же цикл в eager выполнялся бы десятки минут (см.
# tests/unit/test_physio_lif.py, make_rate_scan_fn).
integrator = EulerIntegrator()
zero = tf.zeros([1, 1], dtype=tf.float64)
syn = {"I_syn": zero, "g_syn": zero}


@tf.function
def run(state, n_steps):
    rates = tf.TensorArray(tf.float64, size=n_steps)
    masses = tf.TensorArray(tf.float64, size=n_steps)
    d_v = tf.constant(pop.dV, dtype=tf.float64)
    for i in tf.range(n_steps):
        rates = rates.write(i, pop.get_firing_rate(state)[0, 0])
        masses = masses.write(i, tf.reduce_sum(state[0]) * d_v + state[1][0, 0])
        state, _ = integrator.step(pop, state, syn)
    return rates.stack(), masses.stack()


rate_hist, mass_hist = run(pop.get_initial_state(), len(t_values))
rate_hist = rate_hist.numpy()
mass_hist = mass_hist.numpy()

# Аналитическая стационарная частота: уравнение (21) Brunel (2000)
# с подстановкой μ → V_ss, σ → sigma_I/√(g_L·C_m) (= √2·σ_V), τ_m = C_m/g_L
tau_m = c_m / g_l
mu = e_l + i_inj / g_l
sigma = sig_i / np.sqrt(g_l * c_m)
y_r = (v_reset - mu) / sigma
y_th = (v_th - mu) / sigma
integral, _ = quad(lambda u: erfcx(-u), y_r, y_th, epsabs=1e-12)
nu_ref = 1000.0 / (tau_rp + tau_m * np.sqrt(np.pi) * integral)
n_win = round(len(rate_hist) * 0.2)
nu_sim = np.mean(rate_hist[-n_win:])
rel_err = abs(nu_sim - nu_ref) / nu_ref * 100.0
print(
    f"Стационарная частота: симуляция = {nu_sim:.2f} Гц, "
    f"аналитика (21) = {nu_ref:.2f} Гц (расхождение {rel_err:.3f} %)"
)
print(
    f"Сохранение нормы ∫P dV + p_r: "
    f"min = {mass_hist.min():.6f}, max = {mass_hist.max():.6f}"
)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

axes[0].plot(
    t_values,
    rate_hist,
    linewidth=1.0,
    color="tab:blue",
    label="PhysioLIFPopulation rate",
)
axes[0].axhline(
    nu_ref,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"аналитика (21): {nu_ref:.1f} Гц",
)
axes[0].set_ylabel("Firing rate (Hz)")
axes[0].set_title("Частота разрядов: установление к стационару")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

axes[1].plot(t_values, mass_hist, linewidth=1.0, color="tab:green")
axes[1].set_ylabel("∫P dV + p_r")
axes[1].set_xlabel("Time (ms)")
axes[1].set_title("Сохранение полной вероятности")
axes[1].set_ylim(mass_hist.min() - 5e-5, mass_hist.max() + 5e-5)
axes[1].grid(True, alpha=0.3)

fig.suptitle(
    f"PhysioLIF: C_m = {c_m} uF/cm², g_L = {g_l} mS/cm², "
    f"V_th = {v_th} мВ, I_inj = {i_inj:.2f} uA/cm², "
    f"σ_I = {sig_i:.3f} uA/cm²",
    fontsize=13,
)
plt.tight_layout()
plt.savefig("example_physio_lif.png", dpi=150)
plt.show()
print("Figure saved as example_physio_lif.png")
