"""Export the released ConvNeXt-Tiny checkpoint to ONNX for the in-browser DermAssist demo,
and check that the browser model gives the same answers as PyTorch.

The exported graph takes one normalised image (1, 3, 384, 384) and returns
  probs  (1, 7)        class probabilities averaged over the four flips used in the paper
  emb    (1, 768)      L2-normalised pre-logit embedding (for similar-case retrieval)
  cams   (1, 7, 12, 12) Grad-CAM map for every class, computed in closed form

Grad-CAM in closed form: the head is mean-pool -> LayerNorm -> Linear, so the gradient of
logit c with respect to the last feature map F is the same at every position and equals
  g_c = (v - mean(v) - xhat * mean(v * xhat)) / sigma / (H*W),   v = W_c * gamma,
where xhat and sigma come from the LayerNorm. Grad-CAM weights are the spatial mean of that
gradient, so cam_c = ReLU(sum_k g_c[k] F[k]), identical to pytorch-grad-cam on the last
ConvNeXt block (the same layer the paper and the app use). This is checked below.

    python src/export_onnx.py --out export
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image

from data import build_transforms
from predict import load_checkpoint
from splits import CLASSES


class BrowserModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        norm, fc = model.head.norm, model.head.fc
        self.register_buffer("gamma", norm.weight.detach().clone())
        self.register_buffer("beta", norm.bias.detach().clone())
        self.eps = norm.eps
        self.register_buffer("W", fc.weight.detach().clone())
        self.register_buffer("b", fc.bias.detach().clone())

    def head(self, f):
        p = f.mean((2, 3))                                   # (B, C)
        mu = p.mean(1, keepdim=True)
        sigma = torch.sqrt(((p - mu) ** 2).mean(1, keepdim=True) + self.eps)
        xhat = (p - mu) / sigma
        y = xhat * self.gamma + self.beta                    # pre-logits
        return y @ self.W.t() + self.b, y, xhat, sigma

    def forward(self, x):
        views = torch.cat([x, x.flip(3), x.flip(2), x.flip(2).flip(3)], 0)
        f = self.m.forward_features(views)                   # (4, 768, 12, 12)
        logits, y, xhat, sigma = self.head(f)
        probs = torch.softmax(logits, 1).mean(0, keepdim=True)
        emb = y[:1] / y[:1].norm(dim=1, keepdim=True)
        v = self.W * self.gamma                              # (7, C)
        xh, sg = xhat[:1], sigma[:1]                         # original view only
        g = (v - v.mean(1, keepdim=True) - xh * (v * xh).mean(1, keepdim=True)) / sg   # (7, C)
        cams = torch.relu(torch.einsum("kc,chw->khw", g, f[0])).unsqueeze(0)
        return probs, emb, cams


def gradcam_reference(model, x, cls):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    with GradCAM(model=model, target_layers=[model.stages[-1].blocks[-1]]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(cls)])[0]


def f16_storage(src, dst, min_size=1024):
    """Store large float weights as float16 but compute in float32: each weight becomes a
    float16 initializer followed by a Cast to float32. ONNX Runtime folds the casts once at
    load time, so the file is half the size and inference runs at full float32 speed
    (a fully float16 graph is very slow on CPU and WebAssembly, which lack float16 kernels)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(src)
    g = m.graph
    keep, casts = [], []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_size:
            arr = numpy_helper.to_array(init).astype(np.float16)
            keep.append(numpy_helper.from_array(arr, init.name + "__f16"))
            casts.append(helper.make_node("Cast", [init.name + "__f16"], [init.name], to=TensorProto.FLOAT))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def norm01(a):
    a = a - a.min()
    return a / (a.max() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="convnext_balanced")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--out", default="export")
    ap.add_argument("--splits", default="../results/splits.csv")
    ap.add_argument("--n_test", type=int, default=0, help="0 = whole test set")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ck = load_checkpoint(os.path.join(args.ckpt_dir, f"{args.name}.pth"))
    model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    bm = BrowserModel(model).eval()
    tf = build_transforms(ck["img_size"], False)

    # 1. the closed-form head and Grad-CAM must match PyTorch
    s = pd.read_csv(args.splits)
    test = s[s["split"] == "test"].reset_index(drop=True)
    x = tf(Image.open(test.path[0]).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        ref = sum(torch.softmax(model(v), 1) for v in [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]) / 4
        probs, emb, cams = bm(x)
    print("max |probs - reference|:", float((probs - ref).abs().max()))
    cam_corr = []
    for i in range(min(12, len(test))):
        xi = tf(Image.open(test.path[i]).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p, _, c = bm(xi)
        cls = int(p.argmax())
        r = gradcam_reference(model, xi, cls)                          # 384x384, min-max scaled
        mine = torch.nn.functional.interpolate(c[:, cls:cls + 1], size=r.shape, mode="bilinear",
                                               align_corners=False)[0, 0].numpy()
        cam_corr.append(float(np.corrcoef(norm01(mine).ravel(), r.ravel())[0, 1]))
    print("Grad-CAM correlation with pytorch-grad-cam:", np.round(cam_corr, 4))

    # 2. export
    fp32 = os.path.join(args.out, "dermassist_fp32.onnx")
    torch.onnx.export(bm, x, fp32, input_names=["image"], output_names=["probs", "emb", "cams"],
                      opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = os.path.join(args.out, "dermassist_int8.onnx")
    quantize_dynamic(fp32, int8, weight_type=QuantType.QUInt8)
    fp16 = os.path.join(args.out, "dermassist_f16w.onnx")
    f16_storage(fp32, fp16)

    # 3. score every version on the held-out test set with onnxruntime (CPU, as in a browser)
    import onnxruntime as ort
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    rows = test if args.n_test == 0 else test.head(args.n_test)
    y = rows.label.values
    report = {"max_abs_prob_diff_torch_vs_closed_form": float((probs - ref).abs().max()),
              "gradcam_corr": cam_corr, "n_test": int(len(rows)), "versions": {}}
    ref_probs = None
    for name, path in [("fp32", fp32), ("f16w", fp16), ("int8", int8)]:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        P = []
        for pth in rows.path:
            xi = tf(Image.open(pth).convert("RGB")).unsqueeze(0).numpy()
            P.append(sess.run(["probs"], {"image": xi})[0][0])
        P = np.array(P)
        if ref_probs is None:
            ref_probs = P
        mel = CLASSES.index("MEL")
        r = {"size_mb": round(os.path.getsize(path) / 1e6, 1),
             "balanced_accuracy": float(balanced_accuracy_score(y, P.argmax(1))),
             "macro_auc": float(roc_auc_score(y, P, multi_class="ovr")),
             "top1_agreement_with_fp32": float((P.argmax(1) == ref_probs.argmax(1)).mean()),
             "max_abs_prob_diff_vs_fp32": float(np.abs(P - ref_probs).max()),
             "mel_sens_at_0.2165": float((P[y == mel, mel] > 0.21653752028942108).mean()),
             "mel_spec_at_0.2165": float((P[y != mel, mel] <= 0.21653752028942108).mean())}
        report["versions"][name] = r
        print(name, r)
    json.dump(report, open(os.path.join(args.out, "export_check.json"), "w"), indent=2)
    json.dump({"classes": CLASSES, "img_size": ck["img_size"], "mean": [0.485, 0.456, 0.406],
               "std": [0.229, 0.224, 0.225], "melanoma_threshold": 0.21653752028942108},
              open(os.path.join(args.out, "model_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
