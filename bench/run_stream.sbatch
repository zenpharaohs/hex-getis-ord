#!/bin/bash -l
#SBATCH --job-name=gi-stream-audit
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
module load cuda12.8/toolkit/12.8.0
# Reuse the established environment; do not install packages in batch jobs.
python="${PYTHON:-$HOME/werneburg-research/.venv311/bin/python}"
export PATH="$(dirname "$python"):$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HX_RADIUS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
"$python" -c 'import sys,numpy; print("Python:",sys.executable,sys.version); print("NumPy:",numpy.__version__)'
"$python" -m pip check
cmake --version
root="${OUTPUT_ROOT:-/vast/projects/gwerneburg-irb2026-00388/analysis}"
run="$(mktemp -d "$root/gi-stream-audit-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
printf 'Synthetic stream run: %s\n' "$run"
trap 'status=$?; printf "%s\n" "$status" > "$run/exit_status.txt"' EXIT

git rev-parse HEAD > "$run/revision.txt"
git submodule status --recursive >> "$run/revision.txt"
printf 'CUDA_VISIBLE_DEVICES=%s\nSLURM_CPUS_PER_TASK=%s\n' \
  "${CUDA_VISIBLE_DEVICES:-unset}" "$SLURM_CPUS_PER_TASK" > "$run/allocation.txt"
nvidia-smi > "$run/nvidia.txt"
nvcc --version > "$run/nvcc.txt"
"$python" -c 'import sys,numpy; print(sys.executable,sys.version); print(numpy.__version__)' > "$run/python.txt"
cmake -S . -B "$run/native" -DHEXCORE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build "$run/native" --parallel 2
ctest --test-dir "$run/native" --output-on-failure
"$python" -m unittest discover -s tests -p test_stream_audit.py -v
"$python" bench/stream_audit.py --library "$run/native/libgistar.so" --out "$run/streams" \
    --sizes 2000 20000 --layouts uniform corridor --queries 64 --invalidate-every 8 \
    --repetitions 2 --sample 32 --mode 1 "$@"
printf 'Finished: %s/streams/stream.json\n' "$run"

# A second, focused horizon checks learning beyond the conservative startup prior.
long_queries="${STREAM_LONG_QUERIES:-512}"
[[ "$long_queries" =~ ^[0-9]+$ ]]
if (( long_queries > 0 )); then
    "$python" bench/stream_audit.py --library "$run/native/libgistar.so" --out "$run/streams-long" \
        --sizes 20000 --layouts uniform --scenarios fixed changing --queries "$long_queries" \
        --policies serial parallel gpu stream_unknown stream_unhinted stream_known --repetitions 2 --sample 16 --mode 1
    printf 'Finished long streams: %s/streams-long/stream.json\n' "$run"
fi
