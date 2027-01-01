"""
Класс D: XLA-interference — non-jit grad_core, затем jit grad_core на ТОЙ
ЖЕ сети (documented-баг TF 2.21, см. benchmarks/g1_calibration_xla.py:
21-41 и модульный docstring).

Конфигурация попытки (бриф task-1):
    сеть: 2 популяции WilsonCowan (exc/inh) + 3 StaticSynapse (drive
        exc, drive_inh, inhibitory inh->exc), Euler, dt=0.5 мс, T=200,
        batch=1, float64;
    шаг 1: CalibrationProblem(compiled=True, jit_compile=False) на сети;
        два вызова value_and_gradient (φ₀, φ₁≠φ₀) — non-jit grad_core
        трассирует backward-граф через общую библиотеку функций сети;
    шаг 2: ВТОРОЙ CalibrationProblem(compiled=True, jit_compile=True)
        на ТОЙ ЖЕ сети (тот же space/t/inputs/objective); вызов
        value_and_gradient — XLA-компиляция градиента того же графа.

Ожидаемый результат (documented): не segfault, а Python-исключение
tf.errors.InvalidArgumentError «BroadcastGradientArgs must be a
compile-time constant» в while_grad → returncode 1 → вердикт OTHER.
Если исключения нет — NOT_REPRODUCED (интерференция не подтверждена).

Self-contained. Диагностика (RSS, время, число трассировок ядра) — stdout.
"""

import platform
import resource
import time

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.optimization import CalibrationProblem, ParameterSpace
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.training import MSELoss
from neuraltide.utils import seed_everything

DT = 0.5
T = 200

BROADCAST_MARK = "BroadcastGradientArgs"


def _diag(msg: str) -> None:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg} | rss={rss_mb:.0f} MB", flush=True)


def build_shared() -> tuple:
    """Одна сеть + общие space/t/inputs/objective для обеих задач."""
    pop_exc = WilsonCowan(
        dt=DT,
        params={
            "tau": {"value": [8.0], "trainable": True, "min": 1.0, "max": 50.0},
            "a": 1.0,
            "theta": 0.0,
            "w": 0.2,
            "I_ext": {"value": [0.8], "trainable": True},
            "max_rate": 100.0,
        },
        name="exc",
    )
    pop_inh = WilsonCowan(
        dt=DT,
        params={
            "tau": {"value": [12.0], "trainable": True, "min": 1.0, "max": 50.0},
            "a": 1.0,
            "theta": 0.0,
            "w": 0.1,
            "I_ext": [0.3],
            "max_rate": 100.0,
        },
        name="inh",
    )
    syn_drive = StaticSynapse(
        n_pre=1,
        n_post=1,
        dt=DT,
        params={
            "gsyn_max": {
                "value": [[0.05]],
                "trainable": True,
                "min": 0.001,
                "max": 1.0,
            },
            "pconn": [[1.0]],
            "e_r": 0.0,
        },
        name="drive",
    )
    syn_inh = StaticSynapse(
        n_pre=1,
        n_post=1,
        dt=DT,
        params={"gsyn_max": [[-0.04]], "pconn": [[1.0]], "e_r": 0.0},
        name="inh->exc",
    )
    syn_drive_inh = StaticSynapse(
        n_pre=1,
        n_post=1,
        dt=DT,
        params={"gsyn_max": [[0.03]], "pconn": [[1.0]], "e_r": 0.0},
        name="drive_inh",
    )

    graph = NetworkGraph(dt=DT)
    graph.declare_input("in", n_units=1)
    graph.add_population("exc", pop_exc)
    graph.add_population("inh", pop_inh)
    graph.add_synapse("drive", syn_drive, src="in", tgt="exc")
    graph.add_synapse("drive_inh", syn_drive_inh, src="in", tgt="inh")
    graph.add_synapse("inh->exc", syn_inh, src="inh", tgt="exc")
    network = NetworkRNN(graph, EulerIntegrator())

    dtype = neuraltide.config.get_dtype()
    t_seq = tf.constant((np.arange(T) * DT)[None, :, None], dtype=dtype)
    inputs = graph.pack_inputs(
        {"in": tf.constant(10.0 * np.ones((1, T, 1)), dtype=dtype)}
    )
    target = network(t_seq, inputs=inputs).firing_rates
    loss = MSELoss({name: rates + 0.5 for name, rates in target.items()})
    space = ParameterSpace.from_network(network)
    return network, space, t_seq, inputs, loss


def make_problem(network, space, t_seq, inputs, loss, jit_compile: bool):
    return CalibrationProblem(
        network,
        space,
        t_seq,
        inputs=inputs,
        objective=loss,
        compiled=True,
        jit_compile=jit_compile,
    )


def main() -> None:
    print(
        f"[config] class=xla_interference | TF {tf.__version__}, Python "
        f"{platform.python_version()}, CPU | 2 pop + 3 syn, Euler, T={T}, "
        f"dt={DT} мс, batch=1, float64, compiled=True | шаг 1: non-jit "
        f"grad_core (2 вызова value_and_gradient) | шаг 2: jit grad_core на "
        f"ТОЙ ЖЕ сети",
        flush=True,
    )
    neuraltide.config.set_dtype(tf.float64)  # до создания моделей
    seed_everything(23)
    t0 = time.perf_counter()

    network, space, t_seq, inputs, loss = build_shared()
    phi0 = space.pack()
    _diag(f"сеть построена: size(phi)={space.size}")

    # --- Шаг 1: non-jit grad_core на сети --------------------------------
    problem_nj = make_problem(network, space, t_seq, inputs, loss, False)
    t1 = time.perf_counter()
    eval0, grad0 = problem_nj.value_and_gradient(phi0)
    _diag(
        f"non-jit value_and_gradient #1: loss={float(eval0.loss):.6f}, "
        f"||g||={float(tf.norm(grad0)):.4f}, {time.perf_counter() - t1:.1f} c"
    )
    t1 = time.perf_counter()
    eval1, grad1 = problem_nj.value_and_gradient(phi0 * 1.1)
    _diag(
        f"non-jit value_and_gradient #2 (phi*1.1): loss={float(eval1.loss):.6f}, "
        f"||g||={float(tf.norm(grad1)):.4f}, {time.perf_counter() - t1:.1f} c"
    )

    # --- Шаг 2: jit grad_core на ТОЙ ЖЕ сети ------------------------------
    problem_jit = make_problem(network, space, t_seq, inputs, loss, True)
    _diag(
        "jit-задача создана на той же сети; первый value_and_gradient "
        "(XLA-компиляция градиента)..."
    )
    t1 = time.perf_counter()
    try:
        eval2, grad2 = problem_jit.value_and_gradient(phi0)
    except Exception as exc:
        text = str(exc)
        _diag(
            f"jit value_and_gradient бросил {type(exc).__name__} за "
            f"{time.perf_counter() - t1:.1f} c"
        )
        print(
            f"[result] jit-on-shared-network raised: {type(exc).__name__} | "
            f"{BROADCAST_MARK} in message: {BROADCAST_MARK in text} | "
            f"first line: {text.splitlines()[0] if text else '<empty>'}",
            flush=True,
        )
        if BROADCAST_MARK in text:
            print(
                "[result] documented XLA-interference воспроизведён как "
                "Python-исключение (не segfault) -> вердикт OTHER",
                flush=True,
            )
        raise
    _diag(
        f"jit value_and_gradient завершён: loss={float(eval2.loss):.6f}, "
        f"||g||={float(tf.norm(grad2)):.4f}, {time.perf_counter() - t1:.1f} c"
    )
    print(
        f"[result] completed: returncode=0 NOT_REPRODUCED | jit-интерференция "
        f"не подтверждена на TF {tf.__version__} | wall="
        f"{time.perf_counter() - t0:.1f} c",
        flush=True,
    )


if __name__ == "__main__":
    main()
