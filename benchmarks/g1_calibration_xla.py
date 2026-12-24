#!/usr/bin/env python
"""
Бенчмарк G1: диагностика перекомпиляции XLA-ядра при смене φ
(этап 2 плана .superpowers/sdd/perf_xla_plan, задача 2).

Задача: маленькая CalibrationProblem (2 популяции WilsonCowan — exc/inh,
StaticSynapse от входа к обеим популяциям и inhibitory inh→exc, MSELoss
по обеим активностям, EulerIntegrator, dt=0.5 мс, float64, T=200),
compiled=True.

Диагностика: compiled-ядро (eval_core/grad_core) кэшируется задачей по
(experiment, id(objective), id(t), id(inputs), chunk..., jit_compile) — φ
в ключ НЕ входит, поэтому φ передаётся аргументом tf.function и повторная
трассировка не ожидается. Проверяем факт: серия value_and_gradient с
разными φ — φ₀ (2×), φ₁≠φ₀ (2×), φ₂ (1×) — в двух режимах
jit_compile=False/True; для каждого вызова замеряем время и число
трассировок ядра (core.grad_core.experimental_get_tracing_count()).

Важно: режимы строятся на РАЗНЫХ экземплярах сети. Совместное
использование одной сети — сначала прогон non-jit grad_core, затем
компиляция под XLA градиента того же графа — падает на TF 2.21 (CPU):
InvalidArgumentError «BroadcastGradientArgs must be a compile-time
constant» в while_grad (пересечение через общую библиотеку функций
сети). Поэтому _run_diag принимает фабрику задач, а не саму задачу.

Критерий вердикта: если при jit_compile=True число трассировок >1 после
серии с разными φ — перекомпиляция XLA-ядра подтверждена на этом dev;
если след = 1 и повторные вызовы быстрые — не подтверждена. Режим
jit_compile=False — контроль (обычный tf.function без XLA).

Первый вызов jit-режима компилирует XLA-кластер — это может занять
минуты; повторные вызовы должны быть быстрыми. Smoke-прогон на
крошечной задаче — tests/unit/test_calibration_xla_diag.py.

Запуск:
    python benchmarks/g1_calibration_xla.py
"""

import argparse
import functools
import platform
import time

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import ConstantRateGenerator
from neuraltide.integrators import EulerIntegrator
from neuraltide.optimization import CalibrationProblem, ParameterSpace
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.training import MSELoss
from neuraltide.utils import seed_everything

DT = 0.5


def build_diag_problem(T: int, jit_compile: bool = False) -> CalibrationProblem:
    """
    Диагностическая задача: 2 популяции WilsonCowan (exc/inh),
    StaticSynapse от входа к обеим популяциям и inhibitory inh→exc,
    MSELoss.

    Обучаемые параметры: exc/tau, exc/I_ext, drive/gsyn_max. Целевые
    траектории — прогон при параметрах конструктора (+0.5). Каждый вызов
    строит НОВЫЙ экземпляр сети (совместное использование сети non-jit и
    jit-прогонами ломает XLA-компиляцию градиента — см. модульный
    docstring). Сеть строится в текущем глобальном dtype (вызывайте
    после set_dtype).
    """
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
        params={
            "gsyn_max": [[-0.04]],
            "pconn": [[1.0]],
            "e_r": 0.0,
        },
        name="inh->exc",
    )
    syn_drive_inh = StaticSynapse(
        n_pre=1,
        n_post=1,
        dt=DT,
        params={
            "gsyn_max": [[0.03]],
            "pconn": [[1.0]],
            "e_r": 0.0,
        },
        name="drive_inh",
    )
    gen = ConstantRateGenerator(dt=DT, params={"rate": 10.0})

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
    inputs = graph.pack_inputs({"in": gen(t_seq)})

    target = network(t_seq, inputs=inputs).firing_rates
    loss = MSELoss({name: rates + 0.5 for name, rates in target.items()})

    space = ParameterSpace.from_network(network)
    return CalibrationProblem(
        network,
        space,
        t_seq,
        inputs=inputs,
        objective=loss,
        compiled=True,
        jit_compile=jit_compile,
    )


def _core_tracing_count(problem: CalibrationProblem) -> int:
    """Число трассировок grad_core закэшированного compiled-ядра."""
    core = problem._get_compiled_core(
        objective=problem.objective,
        t_sequence=problem.t_sequence,
        inputs=problem.inputs,
    )
    return int(core.grad_core.experimental_get_tracing_count())


def _series(problem: CalibrationProblem, phis) -> list[dict]:
    """Серия value_and_gradient: время и #трассировок на каждый вызов."""
    rows = []
    for i, phi in enumerate(phis):
        phi_t = problem.pack(phi)
        t0 = time.perf_counter()
        problem.value_and_gradient(phi_t)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "phi": i,
                "time_s": float(elapsed),
                "tracings": _core_tracing_count(problem),
            }
        )
    return rows


def _run_diag(problem, phis) -> dict[str, list[dict]]:
    """
    Диагностика перекомпиляции: серия value_and_gradient с разными φ в
    обоих режимах jit_compile.

    Args:
        problem: фабрика задач — callable(jit_compile: bool) ->
            CalibrationProblem (compiled=True). Для каждого режима
            строится СВОЙ экземпляр (новая сеть): совместное использование
            одной сети non-jit-прогоном и последующей XLA-компиляцией
            градиента падает на TF 2.21 (CPU), см. модульный docstring.
        phis: последовательность векторов φ одинаковой размерности
            (например [φ₀, φ₀, φ₁, φ₁, φ₂] — повторы оценивают
            быстродействие повторного вызова, новые φ — перекомпиляцию).

    Returns:
        {'non_jit': [row...], 'jit': [row...]}, row = {'phi', 'time_s',
        'tracings'} — время вызова и кумулятивное число трассировок
        grad_core после вызова.
    """
    return {
        "non_jit": _series(problem(jit_compile=False), phis),
        "jit": _series(problem(jit_compile=True), phis),
    }


def _print_table(res: dict[str, list[dict]]) -> None:
    print(f"{'режим':>8}{'вызов':>7}{'φ':>4}{'время,с':>12}{'#трассировок':>14}")
    print("-" * 45)
    for mode in ("non_jit", "jit"):
        for call, row in enumerate(res[mode], start=1):
            print(
                f"{mode:>8}{call:>7}{row['phi']:>4}"
                f"{row['time_s']:>12.3f}{row['tracings']:>14d}"
            )


def _verdict(res: dict[str, list[dict]]) -> str:
    """Вердикт по критерию брифа: >1 трассировка при jit → подтверждена."""
    jit_tr = [row["tracings"] for row in res["jit"]]
    non_tr = [row["tracings"] for row in res["non_jit"]]
    if jit_tr[-1] > 1:
        return (
            f"ПОДТВЕРЖДЕНА: grad_core перетрассировался при смене φ "
            f"(non_jit: {non_tr[-1]}, jit: {jit_tr[-1]} трассировок за серию)"
        )
    return (
        f"НЕ подтверждена: след grad_core = 1 и повторные вызовы быстрые "
        f"(non_jit: {non_tr[-1]}, jit: {jit_tr[-1]} трассировок за серию; "
        f"второй вызов φ₀: non_jit {res['non_jit'][1]['time_s']:.3f} с, "
        f"jit {res['jit'][1]['time_s']:.3f} с)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="G1: диагностика перекомпиляции XLA-ядра при смене φ, "
        "CalibrationProblem(compiled=True) × jit_compile."
    )
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--T", type=int, default=200, help="длина протокола (бриф: 200)"
    )
    args = parser.parse_args()

    neuraltide.config.set_dtype(tf.float64)  # до создания моделей
    seed_everything(args.seed)

    print("=" * 78)
    print("G1: диагностика перекомпиляции — CalibrationProblem.value_and_gradient")
    print("=" * 78)
    print(
        f"TF {tf.__version__}, Python {platform.python_version()}, CPU, "
        f"dtype={neuraltide.config.get_dtype().name}, dt={DT} мс; "
        "сеть: 2×WilsonCowan + 3×StaticSynapse, Euler; серия φ₀ (2×), "
        "φ₁≠φ₀ (2×), φ₂ (1×); файлы не создаются"
    )

    factory = functools.partial(build_diag_problem, T=args.T)
    phi0 = factory(jit_compile=False).pack()
    phis = [phi0, phi0, phi0 * 1.1, phi0 * 1.1, phi0 * 0.9]

    print(
        "\nзамеры (первый вызов каждого режима трассирует ядро; при jit — "
        "компиляция XLA-кластера)..."
    )
    res = _run_diag(factory, phis)

    print()
    _print_table(res)

    print("\n[вердикт]")
    print(
        "  Критерий: при jit_compile=True >1 трассировка grad_core после "
        "серии с разными φ → перекомпиляция подтверждена;"
    )
    print(
        "  след = 1 и быстрые повторные вызовы → не подтверждена "
        "(φ не входит в ключ кэша ядра — ожидается переиспользование графа)."
    )
    print(f"  Перекомпиляция XLA-ядра при смене φ: {_verdict(res)}")


if __name__ == "__main__":
    main()
