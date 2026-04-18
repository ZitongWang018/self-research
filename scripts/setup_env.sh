#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
echo "ROOT=$ROOT"
python3 -m pip install -q -r requirements.txt
if [[ -f requirements-optional.txt ]]; then
  python3 -m pip install -q -r requirements-optional.txt || true
fi
python3 -m pytest -q
if [[ -f input/run.md ]]; then
  python3 -m core bootstrap || true
fi
echo "PYTHONPATH=$ROOT"
echo "完成。若需长期 watch： PYTHONPATH=$ROOT python3 -m core watch"
