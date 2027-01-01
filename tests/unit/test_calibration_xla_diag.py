"""
Smoke-тест бенчмарка G1 (benchmarks/g1_calibration_xla.py).

Крошечная диагностическая задача (T=64): _run_diag строит независимые
non-jit/jit-задачи через фабрику, прогоняет серию value_and_gradient с
разными φ и возвращает dict с ключами {'non_jit', 'jit'}; строки содержат
время вызова и кумулятивное число трассировок grad_core. Проверяется
структура результата и работоспособность счётчика трассировок, а не
абсолютные времена и не вердикт о перекомпиляции (это вывод основного
бенчмарка).

Первый вызов jit-режима компилирует XLA-кластер — при запуске файла
используйте внешний timeout ≤300 с.
"""

import functools

import numpy as np

from benchmarks.g1_calibration_xla import _run_diag, _run_lbfgsb, build_diag_problem

N_PHI = 5  # серия брифа: φ₀ (2×), φ₁≠φ₀ (2×), φ₂ (1×)


def test_run_diag_smoke():
    factory = functools.partial(build_diag_problem, T=64)
    phi0 = factory(jit_compile=False).pack()
    phis = [phi0, phi0, phi0 * 1.1, phi0 * 1.1, phi0 * 0.9]

    res = _run_diag(factory, phis)

    assert set(res) == {"non_jit", "jit"}
    for rows in res.values():
        assert len(rows) == N_PHI
        assert [row["phi"] for row in rows] == [0, 1, 2, 3, 4]
        for row in rows:
            assert row["time_s"] > 0.0
            assert row["tracings"] >= 1


def test_run_lbfgsb_smoke():
    """End-to-end ветка на крошечной задаче (maxiter=2): структура строк."""
    factory = functools.partial(build_diag_problem, T=64)

    res = _run_lbfgsb(factory, maxiter=2)

    assert set(res) == {"non_jit", "jit"}
    for row in res.values():
        assert row["wall_time_s"] > 0.0
        assert row["njev"] >= 1
        assert row["nfev"] == row["njev"]  # jac=True
        assert row["loss0"] > row["loss_best"]  # оптимизатор улучшил потерю
        assert np.isfinite(row["loss_best"])
        assert row["tracings"] >= 1
