#!/usr/bin/env bash
# One Kaggle session for three of the review re-runs (skin, Nepali, chest X-ray).
# Kaggle: GPU T4, Internet on, inputs kmader/skin-cancer-mnist-ham10000 and
# raddar/chest-xrays-indiana-university. Logs go to /kaggle/working/logs/.
mkdir -p /kaggle/working/logs
cd /tmp
for r in skin-lesion-classification-isic2018 Nepali-Sentiment-finetune-vs-llm tiny-cxr-vlm; do
  echo "===== $r ====="
  rm -rf "$r" && git clone -q --depth 1 "https://github.com/subarna007/$r" "$r"
  (cd "$r" && bash kaggle/rerun_review.sh) > "/kaggle/working/logs/$r.log" 2>&1
  echo "exit code $?"
  tail -n 25 "/kaggle/working/logs/$r.log"
done
echo ALL_DONE
