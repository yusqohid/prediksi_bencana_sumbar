#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/pytest
.venv/bin/python -m bencana.cli panel
.venv/bin/python -m bencana.cli evaluasi
.venv/bin/python -m bencana.cli forecast   # butuh internet
.venv/bin/python scripts/build_notebook.py
MPLBACKEND=Agg .venv/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=900 --output-dir notebooks \
  --output 01_laporan_permodelan_tereksekusi.ipynb notebooks/01_laporan_permodelan.ipynb
echo "selesai: artefak di data/hasil/, laporan di notebooks/"
