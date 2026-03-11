#!/bin/bash
set -e

EXP=${1:?"Usage: bash scripts/inference.sh <exp_yaml> [--run 128] [--device cpu]"}
shift

echo "Config : $EXP"

python inference.py --exp "$EXP" "$@" 