#!/usr/bin/env bash
set -e

mkdir -p profiles

VENV_PYTHON="$(pwd)/.venv/bin/python3"

NVIDIA_LIBS=$($VENV_PYTHON -c '
import os, nvidia
base = os.path.dirname(nvidia.__file__)
paths = [os.path.join(base, d, "lib") for d in os.listdir(base) if os.path.isdir(os.path.join(base, d, "lib"))]
print(":".join(paths))
')
export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH}"

NSYS_BIN=$(which nsys)
NCU_BIN=$(which ncu)

echo "Używam NSYS: $NSYS_BIN"
echo "Używam NCU:  $NCU_BIN"

echo "=== 1. Nsight Systems: Baseline ==="
"$NSYS_BIN" profile \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o profiles/baseline_demo \
  "$VENV_PYTHON" cnn_baseline.py

echo "=== 2. Nsight Systems: Optimized ==="
"$NSYS_BIN" profile \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o profiles/optimized_demo \
  "$VENV_PYTHON" cnn_optimized.py

echo "=== 3. Nsight Compute: Baseline ==="
"$NCU_BIN" \
  --target-processes all \
  --profile-from-start off \
  --launch-count 15 \
  --set full \
  --force-overwrite \
  -o profiles/ncu_baseline_conv \
  "$VENV_PYTHON" cnn_baseline.py

echo "=== 4. Nsight Compute: Optimized ==="
"$NCU_BIN" \
  --target-processes all \
  --profile-from-start off \
  --kernel-name-base demangled \
  --kernel-name regex:.*conv.* \
  --launch-count 3 \
  --set full \
  --force-overwrite \
  -o profiles/ncu_optimized_conv \
  "$VENV_PYTHON" cnn_optimized.py

echo "=== Gotowe! Wygenerowane raporty: ==="
ls -lh profiles/
