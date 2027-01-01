"""
Crasher-харнесс: subprocess-прогоны четырёх self-contained сценариев крашей
градиентной машинерии TF (план .superpowers/sdd/p2_robustness_plan, task 1).

Классы (конфигурации — в шапках repro_*.py):
    repro_frozen.py           — SIGSEGV FrozenProblem на 142 записях, B=12;
    repro_balanced.py         — SIGSEGV balanced_gradient со stop_gradient-
                                компонентами (5 компонент, projector=capture);
    repro_jacobian.py         — SIGSEGV residual_jacobian (forward-JVP);
                                обязательный small stage; большая эскалация
                                142 параметра, T=1000 — отдельный opt-in;
    repro_xla_interference.py — non-jit grad_core → jit grad_core на той же
                                сети (ожидается Python-краш
                                BroadcastGradientArgs, не segfault).

Вердикты: REPRODUCED (returncode -11/139 — SIGSEGV), NOT_REPRODUCED (0),
OTHER (иной ненулевой код/исключение), TIMEOUT. Исправленные сценарии —
regression-пины: любой вердикт, кроме NOT_REPRODUCED, проваливает тест;
вердикт и хвост stdout сохраняются в диагностике pytest.

Запуск:
    NT_RUN_CRASHERS=1 pytest tests/crashers -q -s    # обязательные small/regular
    NT_RUN_CRASHERS=1 pytest tests/crashers -q -s -k xla  # один класс
    NT_RUN_CRASHERS=1 NT_RUN_JACOBIAN_ESCALATION=1 \
        pytest tests/crashers -q -s -k jacobian_escalation  # большой stage (>1 ч)
Без NT_RUN_CRASHERS=1 каталог не собирается (см. conftest.py). Обычный
Jacobian-сценарий принудительно получает NT_RUN_JACOBIAN_ESCALATION=0, поэтому
при установленных обоих флагах большой stage выполняется только в отдельном
test_jacobian_escalation с timeout 10800 с. Флаг -s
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
JACOBIAN_ESCALATION_TIMEOUT_S = 10800
JACOBIAN_ESCALATION_ENV = "NT_RUN_JACOBIAN_ESCALATION"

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


def run_scenario(
    script: str,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    extra_env: dict[str, str] | None = None,
):
    """
    Прогон одного сценария в субпроцессе (сегфолт не роняет pytest).

    Args:
        script: имя файла сценария в каталоге tests/crashers.
        timeout_s: бюджет wall-clock времени сценария в секундах
            (`subprocess.run(timeout=…)`); большая Jacobian-эскалация — 10800.
        extra_env: явные переопределения окружения subprocess; обязательный
            Jacobian-сценарий получает NT_RUN_JACOBIAN_ESCALATION=0.

    Returns:
        (returncode, tail_stdout): код возврата субпроцесса (строка
        "TIMEOUT" при превышении бюджета) и хвост stdout (TAIL_LINES строк)
        для леджера.
    """
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if extra_env is not None:
        env.update(extra_env)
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
    if script == "repro_jacobian.py":
        returncode, tail = run_scenario(
            script, extra_env={JACOBIAN_ESCALATION_ENV: "0"}
        )
    else:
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
    expected_verdict = {
        -11: "REPRODUCED",
        139: "REPRODUCED",
        1: "OTHER",
        "TIMEOUT": "TIMEOUT",
    }[returncode]

    def unsuccessful_run(script, timeout_s=DEFAULT_TIMEOUT_S):
        return returncode, "diagnostic stdout tail"

    monkeypatch.setattr(sys.modules[__name__], "run_scenario", unsuccessful_run)
    with pytest.raises(AssertionError) as exc_info:
        test_crash_scenario("repro_frozen.py")
    message = str(exc_info.value)
    assert f"returncode={returncode}" in message
    assert f"verdict={expected_verdict}" in message
    assert "diagnostic stdout tail" in message


def _fake_jacobian_stages(monkeypatch):
    import repro_jacobian

    stages = []
    monkeypatch.setattr(repro_jacobian, "_build", lambda **kwargs: object())
    monkeypatch.setattr(
        repro_jacobian,
        "_run_jacobian",
        lambda stage, problem, max_params: stages.append(stage),
    )
    return repro_jacobian, stages


def test_jacobian_main_defaults_to_small_stage(monkeypatch):
    monkeypatch.delenv(JACOBIAN_ESCALATION_ENV, raising=False)
    jacobian, stages = _fake_jacobian_stages(monkeypatch)
    jacobian.main()
    assert stages == ["stage1_small"]


def test_jacobian_main_escalates_with_explicit_opt_in(monkeypatch):
    monkeypatch.setenv(JACOBIAN_ESCALATION_ENV, "1")
    jacobian, stages = _fake_jacobian_stages(monkeypatch)
    jacobian.main()
    assert stages == ["stage1_small", "stage2_escalated"]


def test_default_jacobian_scenario_disables_ambient_escalation(monkeypatch):
    calls = []

    def successful_run(script, timeout_s=DEFAULT_TIMEOUT_S, extra_env=None):
        calls.append((script, timeout_s, extra_env))
        return 0, "small stage completed"

    monkeypatch.setenv(JACOBIAN_ESCALATION_ENV, "1")
    monkeypatch.setattr(sys.modules[__name__], "run_scenario", successful_run)
    test_crash_scenario("repro_jacobian.py")
    assert calls == [
        (
            "repro_jacobian.py",
            DEFAULT_TIMEOUT_S,
            {JACOBIAN_ESCALATION_ENV: "0"},
        )
    ]


@pytest.mark.skipif(
    os.environ.get(JACOBIAN_ESCALATION_ENV) != "1",
    reason="большая Jacobian-эскалация: установите NT_RUN_JACOBIAN_ESCALATION=1",
)
def test_jacobian_escalation():
    returncode, tail = run_scenario(
        "repro_jacobian.py",
        timeout_s=JACOBIAN_ESCALATION_TIMEOUT_S,
        extra_env={JACOBIAN_ESCALATION_ENV: "1"},
    )
    verdict = _verdict(returncode)
    assert returncode == 0, (
        f"repro_jacobian.py escalation: returncode={returncode}, "
        f"verdict={verdict}\nstdout tail ({TAIL_LINES} lines max):\n{tail}"
    )


def test_jacobian_escalation_uses_separate_opt_in_and_long_timeout(monkeypatch):
    calls = []

    def successful_run(script, timeout_s=DEFAULT_TIMEOUT_S, extra_env=None):
        calls.append((script, timeout_s, extra_env))
        return 0, "escalation completed"

    monkeypatch.setattr(sys.modules[__name__], "run_scenario", successful_run)
    test_jacobian_escalation()
    assert calls == [
        (
            "repro_jacobian.py",
            JACOBIAN_ESCALATION_TIMEOUT_S,
            {JACOBIAN_ESCALATION_ENV: "1"},
        )
    ]
