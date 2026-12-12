#!/bin/bash -l
#SBATCH --job-name=gi-selector-audit
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -z "$(git status --porcelain)" ]]
git submodule status --recursive
module load cuda12.8/toolkit/12.8.0
if [[ -d "$PWD/.cuda-build-tools/bin" ]]; then export PATH="$PWD/.cuda-build-tools/bin:$PATH"; fi
python="${PYTHON:-$HOME/werneburg-research/.venv311/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# The native host budget also honors affinity and SLURM_CPUS_PER_TASK.
export HX_RADIUS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
root="${OUTPUT_ROOT:-/vast/projects/gwerneburg-irb2026-00388/analysis}"
run="$(mktemp -d "$root/gi-selector-audit-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
printf 'Synthetic selector run: %s\n' "$run"
trap 'status=$?; printf "%s\n" "$status" > "$run/exit_status.txt"' EXIT
git rev-parse HEAD > "$run/revision.txt"
git submodule status --recursive >> "$run/revision.txt"
printf 'CUDA_VISIBLE_DEVICES=%s\nSLURM_CPUS_PER_TASK=%s\n' \
  "${CUDA_VISIBLE_DEVICES:-unset}" "$SLURM_CPUS_PER_TASK" > "$run/allocation.txt"
nvidia-smi
cmake -S . -B "$run/native" -DHEXCORE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build "$run/native" --parallel 2
ctest --test-dir "$run/native" --output-on-failure
"$python" bench/selector_audit.py --library "$run/native/libgistar.so" --out "$run/audit" \
  --sizes 49 200 2000 20000 100000 --radii .025 .12 \
  --layouts uniform clustered corridor --mode 1 --trials 5 --sample 64 --workers 8 "$@"
printf 'Finished: %s/audit/audit.json\n' "$run"

"$python" bench/calibration_audit.py --library "$run/native/libgistar.so" --out "$run/calibration" --mode 1
