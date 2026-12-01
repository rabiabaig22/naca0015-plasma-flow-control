#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$HOME/OpenFOAM/naca0015-baseline"
SWEEP_DIR="$REPO_DIR/phase2_re100k_sweep"
SUM_CSV="$SWEEP_DIR/phase2_forces_summary.csv"
DEL_CSV="$SWEEP_DIR/phase2_window_deltas.csv"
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

echo "[1/6] Generating Phase 2 force summary and window delta CSVs..."
awk -v sum_csv="$SUM_CSV" -v del_csv="$DEL_CSV" -v t0=0.12 -v t1=0.25 -v b0=0.12 -v b1=0.272 '
  function calc_window(log_path, lo, hi, out,    n, sc, sd, sc2, sd2, t, cd, cl, line, arr) {
    n = 0; sc = 0; sd = 0; sc2 = 0; sd2 = 0; t = ""
    while ((getline line < log_path) > 0) {
      if (line ~ /^Time = /) {
        split(line, arr, /[[:space:]]+/)
        t = arr[3] + 0
      } else if (line ~ /^[[:space:]]*Cd:/) {
        split(line, arr, /[[:space:]]+/)
        cd = arr[2] + 0
      } else if (line ~ /^[[:space:]]*Cl:/) {
        split(line, arr, /[[:space:]]+/)
        cl = arr[2] + 0
        if (t != "" && t >= lo && t <= hi) {
          n++
          sc += cl; sd += cd
          sc2 += cl * cl; sd2 += cd * cd
        }
      }
    }
    close(log_path)
    out["n"] = n
    if (n > 0) {
      out["mcl"] = sc / n
      out["mcd"] = sd / n
      vcl = sc2 / n - out["mcl"] * out["mcl"]
      vcd = sd2 / n - out["mcd"] * out["mcd"]
      out["scl"] = (n > 1 && vcl > 0) ? sqrt(vcl) : 0
      out["scd"] = (n > 1 && vcd > 0) ? sqrt(vcd) : 0
    } else {
      out["mcl"] = ""; out["mcd"] = ""; out["scl"] = ""; out["scd"] = ""
    }
  }
  BEGIN {
    print "case_name,t_start_s,t_end_s,n_samples,mean_cl,std_cl,mean_cd,std_cd" > sum_csv
    print "case_name,w1_start_s,w1_end_s,w1_n,w1_mean_cl,w1_mean_cd,w2_start_s,w2_end_s,w2_n,w2_mean_cl,w2_mean_cd,d_cl,d_cd" > del_csv
  }
  {
    case_dir = $0
    sub(/\/DONE$/, "", case_dir)
    n_parts = split(case_dir, parts, "/")
    case_name = parts[n_parts]
    log_file = case_dir "/log.pimpleFoam"

    calc_window(log_file, t0 + 0, t1 + 0, w1)
    calc_window(log_file, b0 + 0, b1 + 0, w2)

    if (w1["n"] > 0) {
      printf "%s,%.2f,%.2f,%d,%.6f,%.6f,%.6f,%.6f\n",
        case_name, t0, t1, w1["n"], w1["mcl"], w1["scl"], w1["mcd"], w1["scd"] >> sum_csv
    } else {
      printf "%s,%.2f,%.2f,0,,,,\n", case_name, t0, t1 >> sum_csv
    }

    if (w1["n"] > 0 && w2["n"] > 0) {
      printf "%s,%.3f,%.3f,%d,%.6f,%.6f,%.3f,%.3f,%d,%.6f,%.6f,%+.6f,%+.6f\n",
        case_name, t0, t1, w1["n"], w1["mcl"], w1["mcd"], b0, b1, w2["n"], w2["mcl"], w2["mcd"], w2["mcl"] - w1["mcl"], w2["mcd"] - w1["mcd"] >> del_csv
    } else {
      printf "%s,%.3f,%.3f,%d,%s,%s,%.3f,%.3f,%d,%s,%s,,\n",
        case_name, t0, t1, w1["n"], w1["mcl"], w1["mcd"], b0, b1, w2["n"], w2["mcl"], w2["mcd"] >> del_csv
    }
    close(sum_csv)
    close(del_csv)
  }
' <(find "$SWEEP_DIR" -maxdepth 2 -name DONE | sort)

echo "[2/6] Building clean modeling dataset..."
BUILD_ARGS=(--sweep-dir "$SWEEP_DIR" --out "$DATA_CSV")
TRAIN_ARGS=(--csv "$DATA_CSV" --out-dir "$ART_DIR" \
    --zoom-physical)
if [[ "$ALLOW_RUNNING" -eq 1 ]]; then
  BUILD_ARGS+=(--include-running)
  TRAIN_ARGS+=(--allow-running)
fi
python3 "$SWEEP_DIR/build_modeling_dataset.py" "${BUILD_ARGS[@]}"

N_ROWS=$(awk -F, 'NR>1 && $1!="" {c++} END {print c+0}' "$DATA_CSV")
if [[ "$N_ROWS" -eq 0 ]]; then
  echo "Dataset has 0 rows (no DONE cases yet). Skipping surrogate training, inference, and plotting; checking Git sync for CSVs..."
else
  echo "[3/6] Training heteroscedastic ensemble surrogate ($N_ROWS cases) using $PY_BIN..."
  "$PY_BIN" "$SWEEP_DIR/train_surrogate.py" "${TRAIN_ARGS[@]}"

  echo "[4/6] Running grid inference and LCB candidate ranking..."
  "$PY_BIN" "$SWEEP_DIR/predict_surrogate.py" \
    --artifacts-dir "$ART_DIR" \
    --manifest "$SWEEP_DIR/sweep_manifest.csv" \
    --out "$ART_DIR/grid_predictions.csv"

  echo "[5/6] Generating aerodynamic polar and uncertainty figures..."
  "$PY_BIN" "$SWEEP_DIR/plot_surrogate_polars.py" \
    --grid-csv "$ART_DIR/grid_predictions.csv" \
    --dataset-csv "$DATA_CSV" \
    --out-dir "$ART_DIR" \
    --zoom-physical
fi

echo "[6/6] Staging and conditionally pushing artifacts to cgrid-baseline..."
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
