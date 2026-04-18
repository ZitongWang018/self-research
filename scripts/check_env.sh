#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
echo "ROOT=$ROOT"
command -v python3 >/dev/null && python3 --version
python3 -c "import yaml; print('PyYAML ok')" 2>/dev/null || echo "请安装: pip install -r requirements.txt"
echo "PYTHONPATH 试跑: PYTHONPATH=$ROOT python3 -m core --help"
