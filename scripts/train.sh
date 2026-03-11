#!/bin/bash
set -e

EXP=${1:?"Usage: bash scripts/train.sh <exp_yaml> [--run 128] [--device cpu]"}
shift

echo "Config : $EXP"


python train.py --exp "$EXP" "$@"