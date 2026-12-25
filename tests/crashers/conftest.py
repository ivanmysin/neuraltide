"""conftest каталога crasher-сценариев.

Без переменной окружения NT_RUN_CRASHERS=1 каталог целиком исключается из
сбора (collect_ignore_glob) — дефолтный ``pytest -q`` crasher'ы не собирает
и не запускает. С NT_RUN_CRASHERS=1 собирается только test_crashers.py
(обёртки-субпроцессы); repro_*.py — self-contained скрипты, pytest их не
импортирует (не матчат test_*.py).
"""

import os

if os.environ.get("NT_RUN_CRASHERS") != "1":
    collect_ignore_glob = ["test_crashers.py", "repro_*.py"]
