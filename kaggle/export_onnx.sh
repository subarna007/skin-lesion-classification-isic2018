#!/usr/bin/env bash
# Export the ConvNeXt-Tiny checkpoint to ONNX for the in-browser demo and check it on the test set.
# Kaggle: CPU is enough, Internet on, input dataset kmader/skin-cancer-mnist-ham10000.
set -euo pipefail
export PYTHONUNBUFFERED=1
pip install -q -r requirements.txt onnx onnxruntime grad-cam
python - <<'PY'
import glob, os, pandas as pd
s = pd.read_csv("results/splits.csv")
files = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True)}
s["path"] = [files[os.path.basename(p)] for p in s["path"]]
s.to_csv("results/splits.csv", index=False)
print("images found:", len(files))
PY
cd src && python export_onnx.py --ckpt_dir ../checkpoints --out ../export && cd ..
mkdir -p /kaggle/working/onnx && cp export/* /kaggle/working/onnx/
rm -f /kaggle/working/onnx/dermassist_fp32.onnx /kaggle/working/onnx/dermassist_int8.onnx
ls -la /kaggle/working/onnx
echo ONNX_DONE
