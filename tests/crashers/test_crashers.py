"""
Crasher-харнесс: subprocess-прогоны четырёх self-contained сценариев крашей
градиентной машинерии TF (план .superpowers/sdd/p2_robustness_plan, task 1).

Классы (конфигурации — в шапках repro_*.py):
    repro_frozen.py           — SIGSEGV FrozenProblem на 142 записях, B=12;
    repro_balanced.py         — SIGSEGV balanced_gradient со stop_gradient-
                                компонентами (5 компонент, projector=capture);
    repro_jacobian.py         — SIGSEGV residual_jacobian (forward-JVP);
                                эскалация small → 142 параметра, T=1000;
    repro_xla_interference.py — non-jit grad_core → jit grad_core на той же
                                сети (ожидается Python-краш
                                BroadcastGradientArgs, не segfault).

Вердикты: REPRODUCED (returncode -11/139 — SIGSEGV), NOT_REPRODUCED (0),
OTHER (иной ненулевой код/исключение), TIMEOUT. Исправленные сценарии —
regression-пины: любой вердикт, кроме NOT_REPRODUCED, проваливает тест;
вердикт и хвост stdout сохраняются в диагностике pytest.

Запуск:
    NT_RUN_CRASHERS=1 pytest tests/crashers -q -s    # весь харнесс
    NT_RUN_CRASHERS=1 pytest tests/crashers -q -s -k xla  # один класс
Без NT_RUN_CRASHERS=1 каталог не собирается (см. conftest.py). Флаг -s
выводит вердикты и хвосты stdout сценариев в реальном времени; без него
при зелёном прогоне вывод pytest захватывается (см. также леджер прогона
в task-1-report.md).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CRASHERS_DIR = Path(__file__).resolve().parent

TAIL_LINES = 40
DEFAULT_TIMEOUT_S = 1800

SCENARIOS = [
    pytest.param("repro_frozen.py", id="frozen_problem"),
    pytest.param("repro_balanced.py", id="balanced_gradient"),
    pytest.param("repro_jacobian.py", id="residual_jacobian"),
    pytest.param("repro_xla_interference.py", id="xla_interference"),
]

pytestmark = pytest.mark.skipif(
    os.environ.get("NT_RUN_CRASHERS") != "1",
    reason="crasher-сценарии: установите NT_RUN_CRASHERS=1",
)


def run_scenario(script: str, timeout_s: int = DEFAULT_TIMEOUT_S):
    """
    Прогон одного сценария в субпроцессе (сегфолт не роняет pytest).

    Args:
        script: имя файла сценария в каталоге tests/crashers.
        timeout_s: бюджет wall-clock времени сценария в секундах
            (`subprocess.run(timeout=…)`); сценарии с эскалацией — до 1800.

    Returns:
        (returncode, tail_stdout): код возврата субпроцесса (строка
        "TIMEOUT" при превышении бюджета) и хвост stdout (TAIL_LINES строк)
        для леджера.
    """
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    try:
        proc = subprocess.run(
            [sys.executable, str(CRASHERS_DIR / script)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tail = exc.stdout or ""
        if isinstance(tail, bytes):
            tail = tail.decode("utf-8", errors="replace")
        return "TIMEOUT", "\n".join(tail.splitlines()[-TAIL_LINES:])
    tail = "\n".join(proc.stdout.splitlines()[-TAIL_LINES:])
    return proc.returncode, tail


def _verdict(returncode) -> str:
    """Вердикт воспроизводимости по returncode субпроцесса."""
    if returncode == "TIMEOUT":
        return "TIMEOUT"
    if returncode in (-11, 139):
        return "REPRODUCED"
    if returncode == 0:
        return "NOT_REPRODUCED"
    return "OTHER"


@pytest.mark.parametrize("script", SCENARIOS)
def test_crash_scenario(script: str):
    """Исправленный сценарий обязан завершиться успешно."""
    returncode, tail = run_scenario(script)
    verdict = _verdict(returncode)
    print(f"\n===== {script}: returncode={returncode} verdict={verdict} =====")
    print("--- stdout tail ---")
    print(tail)
    print("--- end tail ---")
    assert returncode == 0, (
        f"{script}: returncode={returncode}, verdict={verdict}\n"
        f"stdout tail ({TAIL_LINES} lines max):\n{tail}"
    )


@pytest.mark.parametrize("returncode", [-11, 139, 1, "TIMEOUT"])
def test_crash_scenario_rejects_unsuccessful_returncode(monkeypatch, returncode):
    def unsuccessful_run(script, timeout_s=DEFAULT_TIMEOUT_S):
        return returncode, "diagnostic stdout tail"

    monkeypatch.setattr(sys.modules[__name__], "run_scenario", unsuccessful_run)
    with pytest.raises(AssertionError, match="diagnostic stdout tail"):
        test_crash_scenario("repro_frozen.py")
