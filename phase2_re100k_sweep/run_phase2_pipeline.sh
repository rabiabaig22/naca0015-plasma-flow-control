#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$HOME/OpenFOAM/naca0015-baseline"
SWEEP_DIR="$REPO_DIR/phase2_re100k_sweep"
DATA_CSV="$SWEEP_DIR/phase2_modeling_dataset.csv"
ART_DIR="$SWEEP_DIR/surrogate_artifacts"

ALLOW_RUNNING=0
if [[ -n "${PY_BIN:-}" ]]; then
  PY_BIN="$PY_BIN"
elif [[ -x "$HOME/venv_nf/bin/python" ]]; then
  PY_BIN="$HOME/venv_nf/bin/python"
else
  PY_BIN="python3"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-running)
      ALLOW_RUNNING=1
      shift
      ;;
    --py)
      PY_BIN="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--allow-running] [--py /path/to/python]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

cd "$REPO_DIR"

echo "[1/5] Extracting forceCoeffs summaries, window deltas, and modeling dataset..."
BUILD_ARGS=(--sweep-dir "$SWEEP_DIR" --out "$DATA_CSV")
TRAIN_ARGS=(--csv "$DATA_CSV" --out-dir "$ART_DIR")
if [[ "$ALLOW_RUNNING" -eq 1 ]]; then
  BUILD_ARGS+=(--include-running)
  TRAIN_ARGS+=(--allow-running)
fi
python3 "$SWEEP_DIR/build_modeling_dataset.py" "${BUILD_ARGS[@]}"

N_ROWS=$(awk -F, 'NR>1 && $1!="" {c++} END {print c+0}' "$DATA_CSV")
if [[ "$N_ROWS" -eq 0 ]]; then
  echo "Dataset has 0 rows (no DONE cases yet). Skipping surrogate training, inference, and plotting; checking Git sync for CSVs..."
else
  echo "[2/5] Training heteroscedastic ensemble surrogate ($N_ROWS cases) using $PY_BIN..."
  "$PY_BIN" "$SWEEP_DIR/train_surrogate.py" "${TRAIN_ARGS[@]}"

  echo "[3/5] Running grid inference and LCB candidate ranking..."
  "$PY_BIN" "$SWEEP_DIR/predict_surrogate.py"     --artifacts-dir "$ART_DIR"     --manifest "$SWEEP_DIR/sweep_manifest.csv"     --out "$ART_DIR/grid_predictions.csv"

  echo "[4/5] Generating aerodynamic polar and uncertainty figures..."
  "$PY_BIN" "$SWEEP_DIR/plot_surrogate_polars.py"     --grid-csv "$ART_DIR/grid_predictions.csv"     --dataset-csv "$DATA_CSV"     --out-dir "$ART_DIR"     --zoom-physical
fi

echo "[5/5] Staging and conditionally pushing artifacts to cgrid-baseline..."
git checkout -q cgrid-baseline

STAGE_PATHS=(
  "phase2_re100k_sweep/phase2_forces_summary.csv"
  "phase2_re100k_sweep/phase2_window_deltas.csv"
  "phase2_re100k_sweep/phase2_modeling_dataset.csv"
  "phase2_re100k_sweep/build_modeling_dataset.py"
  "phase2_re100k_sweep/train_surrogate.py"
  "phase2_re100k_sweep/predict_surrogate.py"
  "phase2_re100k_sweep/plot_surrogate_polars.py"
  "phase2_re100k_sweep/run_phase2_pipeline.sh"
)

if [[ "$N_ROWS" -gt 0 && -d "$ART_DIR" ]]; then
  STAGE_PATHS+=(
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_meta.json"
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_predictions.csv"
    "phase2_re100k_sweep/surrogate_artifacts/grid_predictions.csv"
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars.png"
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars.pdf"
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars_zoomed.png"
    "phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars_zoomed.pdf"
  )
fi

git add -f "${STAGE_PATHS[@]}"

if git diff --cached --quiet; then
  echo "No modified Phase 2 pipeline artifacts; skipping commit and push."
else
  git commit -m "Update Phase 2 pipeline CSVs, surrogate outputs, and polar figures (${N_ROWS} cases)"
  git push origin cgrid-baseline
fi
