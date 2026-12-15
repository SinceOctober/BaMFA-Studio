#!/usr/bin/env bash
# Use only the repository virtual environment; no automatic package changes.
set -euo pipefail
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    echo 'Create .venv with Python 3.11 and install requirements.txt and requirements-import.txt first.' >&2
    exit 1
fi
if [[ "$(uname -s)" == Darwin && "${BAMFA_PYTENSOR_NATIVE:-0}" != 1 ]]; then
    mkdir -p "$HOME/.cache/bamfa-pytensor"
    export PYTENSOR_FLAGS="cxx=,base_compiledir=$HOME/.cache/bamfa-pytensor"
    echo 'macOS compatibility mode: PyTensor C++ compilation disabled for this process.' >&2
    echo 'Set BAMFA_PYTENSOR_NATIVE=1 to use your own PyTensor configuration.' >&2
fi
case "${1:-app}" in
    research) export BAMFA_EXECUTION_MODE=local-research; exec "$PY" -m streamlit run app.py --server.address 127.0.0.1 ;;
    app) export BAMFA_EXECUTION_MODE=online; exec "$PY" -m streamlit run app.py --server.address 127.0.0.1 ;;
    legacy) exec "$PY" -m streamlit run legacy_app.py --server.address 127.0.0.1 ;;
    test)
        export BAMFA_EXECUTION_MODE=online BAMFA_REQUIRE_PYMC=1 BAMFA_RUN_SAMPLER_SMOKE=0
        "$PY" -m pip check
        "$PY" -m unittest discover -s tests -v -f
        "$PY" checks.py --ui
        ;;
    *) echo 'Usage: bash run-local.sh [app|research|legacy|test]' >&2; exit 2 ;;
esac
