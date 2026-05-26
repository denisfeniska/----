"""Точка входа для калибровки эталонных радиусов монет из папки scripts."""

from __future__ import annotations

import sys
from pathlib import Path


# Добавляем корень репозитория в sys.path, чтобы импорт пакета работал при запуске
# команды вида `python scripts/run_v0_reference_calibration.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coin_counter.v0_baseline.calibration_cli import main


if __name__ == "__main__":
    # Передаем управление CLI-модулю калибровки.
    main()
