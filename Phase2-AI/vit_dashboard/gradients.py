"""Reproduce the Grad-CAM++ and gradient maps from Image_box_estiamator.ipynb.

Example: python -B gradients.py --root /path/to/Phase2-AI --out ./data
Optional --images points to the directory containing the relative paths in Test_set.csv.
"""
import argparse
import ast
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageClassification

if __package__:
    from .gradient_geometry import align_gradient_boxes
else:
    from gradient_geometry import align_gradient_boxes


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def load_inputs(root, image_dir):
    data = root / "Data"
    labels = {int(r["id"]): r["label"] for r in read_rows(data / "label_to_id_mapping.csv")}
    anno = {r["id"]: r for r in read_rows(data / "collected_data.csv")}
    rows = read_rows(data / "Test_set.csv")
    truth = np.asarray([int(r["y"]) for r in rows], dtype=np.int64)
    bbox = np.full((len(rows), 4), np.nan, dtype=np.float64)
    images = np.empty((len(rows), 224, 224, 3), dtype=np.uint8)
    for i, row in enumerate(rows):
        rel = Path(row["X"])
        p = image_dir / rel
        if not p.is_file():
            p = root / rel
        with Image.open(p) as im:
            images[i] = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        item = anno.get(rel.stem)
        if item:
            boxes = ast.literal_eval(item["bboxes"])
            names = ast.literal_eval(item["labels"])
            valid = [b for b, label in zip(boxes, names) if label == labels[truth[i]]]
            if len(valid) == 1:
                bbox[i] = np.asarray(valid[0]) * 224
    return torch.from_numpy(images).permute(0, 3, 1, 2), truth, bbox


def layer_maps(activations, gradients):
    """Same channel weights as GradCAMPlusPlus. Both input arrays are B × tokens × channels."""
    a, g = activations.detach()[:, -196:].float(), gradients.detach()[:, -196:].float()
    magnitude = g.abs().mean(-1)
    magnitude = magnitude / magnitude.sum(1, keepdim=True).clamp_min(1e-12)
    g2 = g.square()
    alpha = g2 / (2 * g2 + a.sum(1, keepdim=True) * (g2 * g) + 1e-6)
    weights = (g.clamp_min(0) * alpha).sum(1, keepdim=True)
    cam = (a * weights).sum(-1).clamp_min(0)
    cam = cam - cam.amin(1, keepdim=True)
    cam = cam / (cam.amax(1, keepdim=True) + 1e-7)
    return magnitude.reshape(-1, 14, 14), cam.reshape(-1, 14, 14)


def batch_result(model, features, images):
    # Gradients of the per-image winning logits are independent in evaluation mode.
    features.clear()
    logits = model(pixel_values=images).logits
    conf, pred = logits.detach().softmax(-1).max(1)
    grads = torch.autograd.grad(logits.gather(1, pred[:, None]).sum(), features)
    maps, cams = zip(*(layer_maps(a, g) for a, g in zip(features, grads)))
    features.clear()
    maps = torch.stack(maps, 1)
    avg = maps.mean(1)
    enlarged = F.interpolate(avg[:, None], size=(224, 224), mode="bilinear", align_corners=False)
    peak_idx = F.avg_pool2d(enlarged, 15, stride=1).flatten(1).argmax(1)
    peak = torch.stack([peak_idx % 210, peak_idx // 210], 1).float() + 7
    # Compute the centroid with double precision over the resized 224 × 224 image.
    w = enlarged[:, 0].cpu().numpy().astype(np.float64)
    grid = np.arange(224, dtype=np.float64)
    total = w.sum((1, 2))
    centroid = np.column_stack([w.sum(1) @ grid, w.sum(2) @ grid])
    centroid = centroid / np.where(total > 0, total, np.nan)[:, None]
    result = dict(maps=maps, cam=torch.stack(cams, 1), avg=avg, peak=peak, pred=pred, confidence=conf)
    return {k: v.cpu().numpy() for k, v in result.items()} | {"centroid": centroid}


def extract(name, path, inputs, out, batch, device):
    print(f"Loading {name} on {device}", flush=True)
    model = AutoModelForImageClassification.from_pretrained(
        path / name, local_files_only=True, attn_implementation="eager"
    ).to(device).eval().requires_grad_(False)
    backbone = model.vit if hasattr(model, "vit") else model.deit
    blocks = backbone.layers if hasattr(backbone, "layers") else backbone.encoder.layer
    features = []
    def capture(_m, _in, value):
        features.append(value)
    hooks = [layer.layernorm_before.register_forward_hook(capture) for layer in blocks]
    images, truth, bbox = inputs
    chunks = []
    try:
        for i in range(0, len(images), batch):
            x = images[i:i+batch].to(device).float().div_(255).sub_(0.5).div_(0.5)
            chunks.append(batch_result(model, features, x.requires_grad_()))
            if i % (batch * 10) == 0:
                print(f"{name} {min(i+batch, len(images))}/{len(images)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    result = {key: np.concatenate([r[key] for r in chunks]) for key in chunks[0]}
    result.update(truth=truth, bbox=bbox)
    align_gradient_boxes(result)
    correct = result["pred"] == truth
    print(f"{name} accuracy {correct.sum()}/{len(truth)}", flush=True)
    for key in ("peak", "centroid"):
        dist = result[key + "_dist"]
        print(f"{key} incorrect / correct (px)", np.nanmean(dist[~correct]), np.nanmean(dist[correct]), flush=True)
    for k in ("maps", "cam", "avg", "peak", "centroid", "confidence"):
        if not np.isfinite(result[k]).all():
            raise ValueError(f"{name}: nonfinite {k}")
    np.testing.assert_allclose(result["maps"].sum((-2, -1)), 1, atol=1e-5)
    np.savez_compressed(out / f"grad_{name}.npz", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--models", nargs="+", default=["tiny", "small", "base"], choices=["tiny", "small", "base"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()
    weights = args.weights or root / "job-output/6b16b996544e98e3afe7ed78/best_model"
    inputs = load_inputs(root, args.images or root.parent / "Phase2-NoAI")
    for model in args.models:
        extract(model, weights, inputs, args.out, args.batch, args.device)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
