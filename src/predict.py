"""Re-create the validation / test probabilities of a saved checkpoint, without
training. Writes results/<name>_probs.npz exactly as train.py does, so that
evaluate.py can be run on it.

    python src/predict.py --name convnext_balanced
"""
import argparse
import os

import numpy as np
import timm
import torch

from splits import CLASSES, load_or_build_splits
from train import predict


def load_checkpoint(path):
    if not os.path.exists(path) and os.path.exists(path + ".part1"):     # stored in parts on GitHub
        with open(path, "wb") as out:
            k = 1
            while os.path.exists(f"{path}.part{k}"):
                with open(f"{path}.part{k}", "rb") as fh:
                    out.write(fh.read())
                k += 1
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--no_tta", action="store_true")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    args = ap.parse_args()

    ck = load_checkpoint(os.path.join(args.ckpt_dir, f"{args.name}.pth"))
    args.img_size = ck["img_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.to(device)

    df = load_or_build_splits(args.data_dir, os.path.join(args.out_dir, "splits.csv"), 42)
    val, test = (df[df["split"] == s].reset_index(drop=True) for s in ("val", "test"))
    tta = not args.no_tta
    np.savez(os.path.join(args.out_dir, f"{args.name}_probs.npz"),
             val_probs=predict(model, val, args, device, tta), val_labels=val["label"].values,
             test_probs=predict(model, test, args, device, tta), test_labels=test["label"].values,
             test_images=np.array(test["image"].tolist(), dtype=str))
    print("wrote", f"{args.name}_probs.npz")


if __name__ == "__main__":
    main()
