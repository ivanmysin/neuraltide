"""
Класс B: SIGSEGV в balanced_gradient со stop_gradient-компонентами
(PhasePrecession report.md §10).

Конфигурация попытки (бриф task-1, разведка robust.py):
    сеть: крошечная — 1 популяция WilsonCowan (exc) + 1 StaticSynapse
        (drive, вход -> exc); 3 trainable-записи (exc/tau, exc/I_ext,
        drive/gsyn_max);
    протокол: B=4 направления постоянного драйва (5/10/15/20 Гц), T=2000
        шагов (1000 мс), dt=0.5 мс, eager, float64;
    main: objective.components() -> 5 компонент: 3 дифференцируемых
        (envelope, phase_curve, slope_loss — ResidualLoss по трём
        ObservationSpec) + 2 диагностических, обёрнутых в
        tf.stop_gradient (phase_rms_deg, slope_mean); вызов
        balanced_gradient(problem, phi, weights=1 на компоненту,
        projector=capture) — один persistent tape, tape.gradient на
        КАЖДУЮ компоненту (robust.py:838-845, None-обработка
        _state.py:389-401);
    контроль: те же B/T на том же problem, objective с 3 дифференцируемыми
        компонентами и 0 stop_gradient, projector=None (взвешенная сумма).

Порядок как в report.md §10: сначала main-конфигурация (краш случался до
печати потерь), затем контроль. Гипотеза: persistent tape + несколько
компонент с нулевым градиентом (stop_gradient) при построении backward-
графа по сети.

Self-contained. Вердикт ставит обёртка по returncode: -11/139 →
REPRODUCED. Диагностика (RSS, время) — в stdout.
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
    ObservationSpec,
    ParameterSpace,
    ResidualLoss,
    balanced_gradient,
)
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.utils import seed_everything

DT = 0.5
B = 4  # направлений драйва
T = 2000  # шагов = 1000 мс

# Имя, отступ цели и масштаб для трёх дифференцируемых компонент.
DIFF_COMPONENTS = (
    ("envelope", 0.5, 1.0),
    ("phase_curve", 0.25, 1.0),
    ("slope_loss", 0.75, 1.0),
)


def _diag(msg: str) -> None:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg} | rss={rss_mb:.0f} MB", flush=True)


class FiveComponentLoss(ResidualLoss):
    """5 компонент: 3 дифференцируемых (ResidualLoss) + 2 stop_gradient."""

    def components(self, predictions, model):
        comps = super().components(predictions, model)
        rates = predictions.firing_rates["exc"]
        # Диагностические компоненты (как phase_rms_deg/slope_mean в
        # report.md §10): значения есть, градиент оборван tf.stop_gradient.
        comps["phase_rms_deg"] = tf.stop_gradient(tf.reduce_mean(rates) * 3.6)
        comps["slope_mean"] = tf.stop_gradient(
            tf.math.reduce_std(tf.reduce_mean(rates, axis=1))
        )
        return comps


class CaptureProjector:
    """projector=capture: сохраняет per-component градиенты, возвращает сумму."""

    def __init__(self) -> None:
        self.captured: dict[str, np.ndarray] = {}

    def __call__(self, grads) -> np.ndarray:
        self.captured = {
            str(k): np.asarray(v, dtype=np.float64).copy() for k, v in grads.items()
        }
        total = np.zeros_like(next(iter(self.captured.values())))
        for g in self.captured.values():
            total = total + g
        return total


def build_problem(objective) -> CalibrationProblem:
    """Крошечная сеть 1 pop + 1 synapse; objective подставляется снаружи."""
    graph = NetworkGraph(dt=DT)
    graph.declare_input("in", n_units=1)
    pop = WilsonCowan(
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
    syn = StaticSynapse(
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
    graph.add_population("exc", pop)
    graph.add_synapse("drive", syn, src="in", tgt="exc")
    network = NetworkRNN(graph, EulerIntegrator())

    dtype = neuraltide.config.get_dtype()
    t_seq = tf.constant(
        np.broadcast_to((np.arange(T) * DT)[None, :, None], (B, T, 1)), dtype=dtype
    )
    rates_np = np.linspace(5.0, 20.0, B)[:, None, None] * np.ones((1, T, 1))
    inputs = graph.pack_inputs({"in": tf.constant(rates_np, dtype=dtype)})
    target = network(t_seq, inputs=inputs).firing_rates["exc"]
    observations = [
        ObservationSpec(
            name=name,
            population="exc",
            target=target + offset,
            sigma=2.0,
        )
        for name, offset, _scale in DIFF_COMPONENTS
    ]
    loss = objective(observations)
    space = ParameterSpace.from_network(network)
    return CalibrationProblem(network, space, t_seq, inputs=inputs, objective=loss)


def main() -> None:
    print(
        f"[config] class=balanced_gradient | TF {tf.__version__}, Python "
        f"{platform.python_version()}, CPU | сеть 1 pop + 1 syn (3 записи), "
        f"B={B}, T={T} (1000 мс), dt={DT} мс, eager, float64 | main: "
        f"components=5 (2 stop_gradient), projector=capture | control: "
        f"components=3 (0 stop_gradient), projector=None",
        flush=True,
    )
    neuraltide.config.set_dtype(tf.float64)  # до создания моделей
    seed_everything(23)
    t0 = time.perf_counter()

    # --- Main: 5 компонент, 2 stop_gradient, projector=capture -----------
    problem = build_problem(FiveComponentLoss)
    _diag(f"main: задача готова (size={problem.size}); запуск balanced_gradient")
    projector = CaptureProjector()
    losses, weighted = balanced_gradient(
        problem,
        None,
        weights={name: 1.0 for name, _, _ in DIFF_COMPONENTS}
        | {"phase_rms_deg": 1.0, "slope_mean": 1.0},
        projector=projector,
    )
    _diag(
        "main: balanced_gradient завершён | losses="
        + ", ".join(f"{k}={v:.4f}" for k, v in losses.items())
        + f" | captured={sorted(projector.captured)} | ||w||={np.linalg.norm(weighted):.4f}"
    )

    # --- Контроль: 3 компонента, 0 stop_gradient, projector=None ---------
    control = build_problem(ResidualLoss)
    losses_c, weighted_c = balanced_gradient(
        control,
        None,
        weights={name: 1.0 for name, _, _ in DIFF_COMPONENTS},
        projector=None,
    )
    _diag(
        "control: balanced_gradient завершён | losses="
        + ", ".join(f"{k}={v:.4f}" for k, v in losses_c.items())
        + f" | ||w||={np.linalg.norm(weighted_c):.4f}"
    )

    print(
        f"[result] completed: returncode=0 NOT_REPRODUCED | wall="
        f"{time.perf_counter() - t0:.1f} c",
        flush=True,
    )


if __name__ == "__main__":
    main()
