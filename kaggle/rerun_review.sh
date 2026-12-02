#!/usr/bin/env bash
# Re-run for the paper review: lesion-level bootstrap intervals for both models.
# Kaggle: GPU T4, Internet on, input dataset kmader/skin-cancer-mnist-ham10000.
set -euo pipefail
pip install -q -r requirements.txt
# point the saved split at wherever Kaggle mounted the images (same images, same split)
python - <<'PY'
import glob, os, pandas as pd
s = pd.read_csv("results/splits.csv")
files = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True)}
s["path"] = [files[os.path.basename(p)] for p in s["path"]]
s.to_csv("results/splits.csv", index=False)
print("images found:", len(files))
PY
# ConvNeXt-Tiny: no retraining, use the released checkpoint
python src/predict.py --name convnext_balanced
python src/evaluate.py --name convnext_balanced
# ResNet-50 baseline: no checkpoint was released, so retrain with the same settings and seed
python src/train.py --name baseline_resnet50 --arch resnet50 --img_size 224 --epochs 20 --lr 1e-4 \
  --weight_decay 1e-4 --loss weighted_ce --aug basic --no_tta
python src/evaluate.py --name baseline_resnet50
mkdir -p /kaggle/working/skin && cp results/convnext_balanced.json results/baseline_resnet50.json \
  results/baseline_resnet50_train.json results/*_probs.npz /kaggle/working/skin/
echo SKIN_DONE
