#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
REQ_FILE="${REQ_FILE:-requirements.txt}"

command -v python3 >/dev/null 2>&1 || echo "python3 not found. Install Python 3."


# 1) Create venv if needed
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creatoin of venv in${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
else
  echo "Venv exists already: ${VENV_DIR}"
fi

# 2 ) pip dependencies
echo "Installing dependencies..."
"$VENV_DIR/bin/python" -m pip install -r "$REQ_FILE"



echo ""
echo "Setup done."
echo "Activate with: source $VENV_DIR/bin/activate"