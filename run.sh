#!/usr/bin/env bash
# =============================================================================
# ChemicalSimulator — автономный запуск (Linux)
#   ./run.sh                — лаборатория (Vulkan, GTX 1650)
#   ./run.sh --headless     — без окна (проверка/демо)
#   ./run.sh --bench        — профилирование FPS/памяти
#   ./run.sh --tests        — физико-химические тесты
#   ./run.sh --demo         — головной демо-сценарий в консоли
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"

# 1. Виртуальное окружение
if [ ! -d .venv ]; then
    echo "[run.sh] Создаю виртуальное окружение .venv ..."
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 2. Зависимости
if ! python -c "import numpy, wgpu, glfw, PIL, pytest" >/dev/null 2>&1; then
    echo "[run.sh] Устанавливаю зависимости (requirements.txt) ..."
    python -m pip install --quiet --upgrade pip
    python -m pip install --quiet -r requirements.txt
fi

# 3. Запуск
case "${1:-}" in
    --tests)    shift; python -m pytest tests/ "$@" ;;
    --headless) shift; python -m chemisim.lab --headless "$@" ;;
    --bench)    shift; python -m chemisim.lab --bench "$@" ;;
    --demo)     shift; python -m chemisim.lab --demo "$@" ;;
    *)          python -m chemisim.lab "$@" ;;
esac
