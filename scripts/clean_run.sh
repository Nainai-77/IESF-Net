#!/usr/bin/env bash
# Usage: bash scripts/clean_run.sh PYTHON WORKDIR [RAW_DIR]
# Copy only the source release, run tests and prepare a separate smoke dataset.
# An optional authorized RAW_DIR enables fresh empirical preprocessing/audit, not reuse of old results.
set -euo pipefail
PY="$1"; WORK="$2"; RAW="${3:-}"
if [ "$#" -gt 3 ]; then
  echo 'Old encoded/action/checkpoint positional arguments are no longer supported; rebuild from verified inputs.' >&2
  exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "$RAW" ]; then RAW="$(cd "$RAW" && pwd)"; fi
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
DEST="$WORK/IESF-Net"
if [ -e "$DEST" ]; then echo "Choose a new work directory: $DEST exists" >&2; exit 2; fi
mkdir "$DEST"
(cd "$REPO" && tar --exclude='__pycache__' --exclude='.pytest_cache' -cf - configs iesf scripts tests .gitignore README.md DATA.md REVIEW_GUIDE.md REVISION_NOTES.md requirements.txt) | (cd "$DEST" && tar -xf -)
cd "$DEST"
"$PY" -c "import sys, torch, numpy, PyEMD; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__)"
"$PY" -m pytest tests -q -p no:cacheprovider
"$PY" scripts/run_pipeline.py --config configs/smoke.yaml --synthetic --mock-encoders --stages corpus encode pii decompose build
if [ -n "$RAW" ]; then
  "${PY}" scripts/run_pipeline.py --stages corpus encode pii decompose build --set "paths.raw_dir=$RAW"
  "${PY}" scripts/15_point_in_time_audit.py --set "paths.raw_dir=$RAW"
fi
