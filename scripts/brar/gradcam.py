"""Qualitative Grad-CAM for the BRAR ResNet-18 severity model. Validation images only (no Testing).

Selection rule (fixed in code, not by inspecting maps): for each level, the first N correctly classified
Validation images in sorted file-name order.
"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T


def build_model(n_out):
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(True), nn.Dropout(0.3), nn.Linear(128, n_out))
    return m


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def find_image(root, name):
    direct = Path(root) / name
    if direct.exists():
        return direct
    stem = Path(name).stem.lower()
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem.lower() == stem:
            return p
    return None


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.act, self.grad = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x, loss_kind, target):
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        if loss_kind == "ce":
            score = out[0, target]
        else:
            g = torch.sigmoid(out[0])
            p = torch.stack([1 - g[0], (g[0] - g[1]).clamp(min=0), g[1]])
            score = p[target]
        score.backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1))[0].detach().cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--val-predictions", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, default=Path("datasets/sources/brar/BRAR-anchored multimodal dataset"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--per-level", type=int, default=3)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    loss_kind, h, w = cfg["loss"], int(cfg["height"]), int(cfg["width"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(2 if loss_kind == "ordinal" else 3)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    cam_engine = GradCAM(model, model.layer4)
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    rows = read_csv(a.val_predictions)
    rows.sort(key=lambda r: r["file_name"])
    picks = []
    for lv in (1, 2, 3):
        picks += [r for r in rows if int(r["y_true"]) == lv and int(r["y_pred"]) == lv][:a.per_level]
    summary = []
    for r in picks:
        p = find_image(a.image_root, r["file_name"])
        if p is None:
            print("image not found:", r["file_name"]); continue
        gray = Image.open(p).convert("L").resize((w, h), Image.BILINEAR)
        x = norm(T.ToTensor()(gray).repeat(3, 1, 1))[None].to(device)
        x.requires_grad_(True)
        level = int(r["y_true"])
        cam = cam_engine(x, loss_kind, level - 1)
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        base = np.asarray(gray)
        heat = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(base, cv2.COLOR_GRAY2BGR), 0.55, heat, 0.45, 0)
        panel = np.hstack([cv2.cvtColor(base, cv2.COLOR_GRAY2BGR), overlay])
        name = Path(r["file_name"]).stem
        cv2.imencode(".png", panel)[1].tofile(str(a.out_dir / f"level{level}_{name}.png"))
        top = float(cam_up[: h // 2].sum() / max(cam_up.sum(), 1e-9))
        b = max(1, int(0.05 * min(h, w)))
        border = np.ones_like(cam_up, bool); border[b:-b, b:-b] = False
        summary.append({"file": r["file_name"], "true_level": level, "attention_share_upper_half": top,
                        "attention_share_border_5pct": float(cam_up[border].sum() / max(cam_up.sum(), 1e-9)),
                        "attention_area_above_0.5": float((cam_up >= 0.5).mean())})
    (a.out_dir / "gradcam_summary.json").write_text(json.dumps(
        {"checkpoint": str(a.checkpoint), "loss": loss_kind, "selection_rule": f"first {a.per_level} correctly classified "
         "Validation images per level, sorted by file name", "testing_used": False,
         "caveat": "Qualitative attention maps; not lesion localization.", "images": summary}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
