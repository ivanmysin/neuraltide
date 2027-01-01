"""
Класс A: SIGSEGV в FrozenProblem на раздутой сети (PhasePrecession report.md §9).

Конфигурация попытки (бриф task-1, разведка механики problem.py):
    сеть: 47 популяций WilsonCowan (цепочка) + 48 StaticSynapse
        (46 звеньев цепочки + 2 skip-link'а) => 2*47 + 48 = 142 trainable-
        записей (47 tau + 47 I_ext + 48 gsyn_max);
    протокол: B=12 направлений постоянного драйва (rate 5..16 Гц по слотам
        батча), T=1000 шагов, dt=0.5 мс, eager (compiled=False), float64;
    FrozenProblem(free_names=30): свободны p0/I_ext, p1/I_ext и 28
        gsyn_max (s0..s27); 112 записей (47 tau + 45 I_ext + 20 gsyn_max)
        заморожены на текущих значениях модели;
    evaluate() + minimize_lbfgsb(frozen, maxiter=2).

Гипотеза краша: eager-путь value_and_gradient строит свежий backward-граф
на каждую итерацию L-BFGS-B поверх полного пространства (_chain_gradient
по 142 переменным, затем gather по _free_index — problem.py:2220-2231,
_state.py:350-409).

Self-contained (не импортирует benchmarks/тесты). Запускается субпроцессом
из test_crashers.py. Вердикт ставит обёртка по returncode: -11/139 →
REPRODUCED. Диагностика (RSS через resource, время, размеры) — в stdout.
"""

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
    FrozenProblem,
    ObservationSpec,
    ParameterSpace,
    ResidualLoss,
    minimize_lbfgsb,
)
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.utils import seed_everything

DT = 0.5
N_POPS = 47  # -> 47 tau + 47 I_ext записей
B = 12  # направлений драйва
T = 1000  # шагов (500 мс окно)
N_FREE_GSYN = 28  # свободных gsyn_max; free_names = 2 I_ext + 28 gsyn = 30

# Целевые популяции наблюдений (начало/середина/конец цепочки).
OBS_POPS = (0, N_POPS // 2, N_POPS - 1)


def _diag(msg: str) -> None:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg} | rss={rss_mb:.0f} MB", flush=True)


def build_network() -> tuple[NetworkGraph, NetworkRNN]:
    """47 популяций WilsonCowan в цепочке + 48 StaticSynapse (142 записи)."""
    graph = NetworkGraph(dt=DT)
    graph.declare_input("in", n_units=1)
    for i in range(N_POPS):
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
    links = [(i, i + 1) for i in range(N_POPS - 1)] + [(0, N_POPS - 1), (2, 10)]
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
    return graph, NetworkRNN(graph, EulerIntegrator())


def main() -> None:
    print(
        f"[config] class=frozen_problem | TF {tf.__version__}, Python "
        f"{platform.python_version()}, CPU | N_POPS={N_POPS}, B={B}, T={T}, "
        f"dt={DT} мс, dtype=float64, eager (compiled=False) | entries: "
        f"{2 * N_POPS} pop (tau+I_ext) + {N_POPS + 1} gsyn = "
        f"{3 * N_POPS + 1} | free_names={2 + N_FREE_GSYN}",
        flush=True,
    )
    neuraltide.config.set_dtype(tf.float64)  # до создания моделей
    seed_everything(23)

    t0 = time.perf_counter()
    graph, network = build_network()
    _diag(f"сеть построена: {3 * N_POPS + 1} trainable-записей")

    dtype = neuraltide.config.get_dtype()
    t_seq = tf.constant(
        np.broadcast_to((np.arange(T) * DT)[None, :, None], (B, T, 1)), dtype=dtype
    )
    rates_np = np.linspace(5.0, 16.0, B)[:, None, None] * np.ones((1, T, 1))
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
            for k, i in enumerate(OBS_POPS)
        ]
    )
    space = ParameterSpace.from_network(network)
    problem = CalibrationProblem(network, space, t_seq, inputs=inputs, objective=loss)
    free_names = ["p0/I_ext", "p1/I_ext"] + [
        f"s{k}/gsyn_max" for k in range(N_FREE_GSYN)
    ]
    frozen = FrozenProblem(problem, free_names=free_names)
    _diag(
        f"задача готова: size(phi)={space.size}, frozen.size={frozen.size}, "
        f"заморожено={space.size - frozen.size} (build {time.perf_counter() - t0:.1f} c)"
    )

    eval0 = frozen.evaluate()
    _diag(f"frozen.evaluate(): loss={float(eval0.loss):.6f}")

    result = minimize_lbfgsb(frozen, maxiter=2)
    _diag(
        f"minimize_lbfgsb(maxiter=2): nit={result.nit}, nfev={result.nfev}, "
        f"njev={result.njev}, loss {result.base.history[0]['loss']:.6f} -> "
        f"{result.base.loss_best:.6f}"
    )

    print(
        f"[result] completed: returncode=0 NOT_REPRODUCED | wall="
        f"{time.perf_counter() - t0:.1f} c | n_gradient={frozen.n_gradient}",
        flush=True,
    )


if __name__ == "__main__":
    main()
