"""
Класс C: SIGSEGV в residual_jacobian (forward-mode JVP якобиана невязок)
(PhasePrecession report.md §11).

Конфигурация попытки (бриф task-1, разведка sensitivities.py):
    stage 1 (small): крошечная сеть 1 pop + 1 syn (3 trainable-записи:
        exc/tau, exc/I_ext, drive/gsyn_max), B=1, T=50 шагов, eager,
        float64, ResidualLoss; residual_jacobian(problem, phi,
        max_params=4) — 1 оценка невязок + 3 JVP-прогона под
        tf.autodiff.ForwardAccumulator (primals = trainable vars + φ,
        sensitivities.py:219-286);
    stage 2 (эскалация, если small выжил): 47 популяций WilsonCowan +
        48 StaticSynapse = 142 записи (как у класса A), B=4, T=1000,
        residual_jacobian(..., max_params=200) — 1 + 142 прямых прогона.

Порядок — small затем эскалация: segfault на любом этапе даёт returncode
-11/139 → REPRODUCED; обёртка видит, на каком этапе оборвался stdout.
Гипотеза краша: forward-JVP через ForwardAccumulator на длинном скане
сети (в оригинале — 142 параметра, B=4, окно 1500-2500 мс).

По умолчанию выполняется только small stage. Эскалация стоимостью >1 часа
запускается отдельным regression-тестом и только при явном
NT_RUN_JACOBIAN_ESCALATION=1; её бюджет в harness — 10800 секунд (3 часа).

Self-contained. Диагностика (RSS, время, размеры) — в stdout.
"""

import os
import platform
import resource
import time

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.optimization import (
    CalibrationProblem,
    ObservationSpec,
    ParameterSpace,
    ResidualLoss,
    residual_jacobian,
)
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.utils import seed_everything

DT = 0.5


def _diag(msg: str) -> None:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg} | rss={rss_mb:.0f} MB", flush=True)


def _build(
    n_pops: int, batch: int, n_steps: int, obs_pops: tuple[int, ...]
) -> CalibrationProblem:
    """Цепочка n_pops WilsonCowan + (n_pops+1) StaticSynapse, драйв 'in'.

    Trainable-записи: 2*n_pops (tau+I_ext) + (n_pops+1) gsyn_max.
    """
    graph = NetworkGraph(dt=DT)
    graph.declare_input("in", n_units=1)
    for i in range(n_pops):
        graph.add_population(
            f"p{i}",
            WilsonCowan(
                dt=DT,
                params={
                    "tau": {
                        "value": [8.0 + 0.05 * i],
                        "trainable": True,
                        "min": 1.0,
                        "max": 50.0,
                    },
                    "a": 1.0,
                    "theta": 0.0,
                    "w": 0.2,
                    "I_ext": {"value": [0.5 + 0.01 * i], "trainable": True},
                    "max_rate": 100.0,
                },
                name=f"p{i}",
            ),
        )
    links = [(i, i + 1) for i in range(n_pops - 1)]
    links.append((0, n_pops - 1))  # n_pops == 1: self-link p0 -> p0
    if n_pops > 10:
        links.append((2, 10))
    for k, (src, tgt) in enumerate(links):
        graph.add_synapse(
            f"s{k}",
            StaticSynapse(
                n_pre=1,
                n_post=1,
                dt=DT,
                params={
                    "gsyn_max": {
                        "value": [[0.03]],
                        "trainable": True,
                        "min": 0.001,
                        "max": 1.0,
                    },
                    "pconn": [[1.0]],
                    "e_r": 0.0,
                },
                name=f"s{k}",
            ),
            src=f"p{src}",
            tgt=f"p{tgt}",
        )
    network = NetworkRNN(graph, EulerIntegrator())

    dtype = neuraltide.config.get_dtype()
    t_seq = tf.constant(
        np.broadcast_to((np.arange(n_steps) * DT)[None, :, None], (batch, n_steps, 1)),
        dtype=dtype,
    )
    rates_np = np.linspace(5.0, 16.0, batch)[:, None, None] * np.ones((1, n_steps, 1))
    inputs = graph.pack_inputs({"in": tf.constant(rates_np, dtype=dtype)})
    target = network(t_seq, inputs=inputs).firing_rates
    loss = ResidualLoss(
        [
            ObservationSpec(
                name=f"obs{k}",
                population=f"p{i}",
                target=target[f"p{i}"] + 0.5,
                sigma=2.0,
            )
            for k, i in enumerate(obs_pops)
        ]
    )
    space = ParameterSpace.from_network(network)
    return CalibrationProblem(network, space, t_seq, inputs=inputs, objective=loss)


def _run_jacobian(stage: str, problem: CalibrationProblem, max_params: int) -> None:
    _diag(
        f"{stage}: residual_jacobian старт (size={problem.size}, "
        f"max_params={max_params}, T={problem.t_sequence.shape[1]}, "
        f"B={problem.t_sequence.shape[0]})"
    )
    t0 = time.perf_counter()
    result = residual_jacobian(problem, None, max_params=max_params)
    _diag(
        f"{stage}: residual_jacobian завершён | J{result.J.shape}, "
        f"loss={result.loss:.6f}, n_forward={result.n_forward}, "
        f"wall={result.wall_time:.1f} c (pure), {time.perf_counter() - t0:.1f} c"
    )


def main() -> None:
    escalate = os.environ.get("NT_RUN_JACOBIAN_ESCALATION") == "1"
    print(
        f"[config] class=residual_jacobian | TF {tf.__version__}, Python "
        f"{platform.python_version()}, CPU | stage1: 1 pop + 1 syn "
        f"(3 записи), B=1, T=50, max_params=4 | stage2 (эскалация, "
        f"opt-in={escalate}): 47 pop + 48 syn (142 записи), B=4, T=1000, "
        f"max_params=200 | eager, float64",
        flush=True,
    )
    neuraltide.config.set_dtype(tf.float64)  # до создания моделей
    seed_everything(23)
    t0 = time.perf_counter()

    # --- Stage 1: small (T=50, 2-4 параметра) ----------------------------
    small = _build(n_pops=1, batch=1, n_steps=50, obs_pops=(0,))
    _run_jacobian("stage1_small", small, max_params=4)
    print(
        "[result] stage1 completed: segfault на small-конфиге НЕ воспроизведён",
        flush=True,
    )

    if escalate:
        # --- Stage 2: эскалация к 142 параметрам, T=1000 ------------------
        big = _build(
            n_pops=47,
            batch=4,
            n_steps=1000,
            obs_pops=(0, 23, 46),
        )
        _run_jacobian("stage2_escalated", big, max_params=200)

    print(
        f"[result] completed: returncode=0 NOT_REPRODUCED | "
        f"escalation={escalate} | wall={time.perf_counter() - t0:.1f} c",
        flush=True,
    )


if __name__ == "__main__":
    main()
