"""Recompute the dashboard's CLS attention and spatial statistics using local checkpoints."""
from pathlib import Path
import argparse
import ast
import csv

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageClassification

MODELS = ("tiny", "small", "base")
DEFAULT_MODELS = "job-output/6b16b996544e98e3afe7ed78/best_model"
SIDE, PATCH, LAYERS = 224, 16, 12
GRID = SIDE // PATCH


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def dataset(root, image_root):
    data = root / "Data"
    test = list(rows(data / "Test_set.csv"))
    labels = {row["id"]: row["label"] for row in rows(data / "label_to_id_mapping.csv")}
    ids = {Path(row["X"]).stem for row in test}
    annotations = {r["id"]: r for r in rows(data / "collected_data.csv") if r["id"] in ids}
    truth = np.array([int(row["y"]) for row in test], dtype=np.int64)
    bbox = np.full((len(test), 4), np.nan)
    images = np.empty((len(test), SIDE, SIDE, 3), dtype=np.uint8)
    for i, row in enumerate(test):
        path = Path(row["X"])
        ann = annotations.get(path.stem)
        target = labels[row["y"]]
        if ann:
            hands = ast.literal_eval(ann["labels"])
            if hands.count(target) == 1:
                xywh = ast.literal_eval(ann["bboxes"])[hands.index(target)]
                bbox[i] = np.asarray(xywh) * SIDE - np.array([0.5, 0.5, 0, 0])
        with Image.open(image_root / path) as im:
            images[i] = im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    print(f"Loaded {len(images)} images, {np.isfinite(bbox[:, 0]).sum()} matching boxes.", flush=True)
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous(), truth, bbox


def moments(maps, bbox):
    # Pixel centers (0 through 223); x first, then y. Patches cover 16 × 16 pixels.
    y, x = np.indices((GRID, GRID))
    xy = (np.column_stack((x.ravel(), y.ravel())) + 0.5) * PATCH - 0.5
    weights = maps.reshape(*maps.shape[:2], -1).astype(np.float64)
    weights /= weights.sum(axis=-1, keepdims=True).clip(min=1e-12)
    centers = weights @ xy
    delta = xy - centers[:, :, None, :]
    cov = np.swapaxes(delta, -2, -1) @ (weights[..., None] * delta)
    box_center = bbox[:, :2] + bbox[:, 2:] / 2
    dist = np.linalg.norm(centers - box_center[:, None, :], axis=2)
    return dict(centers=centers, cov=cov, box_center=box_center, bbox=bbox, dist=dist)


@torch.inference_mode()
def extract_model(folder, images, truth, bbox, batch_size, device):
    model = AutoModelForImageClassification.from_pretrained(
        folder, local_files_only=True, attn_implementation="eager"
    ).to(device).eval()
    config = model.config
    if (config.image_size, config.patch_size, config.num_hidden_layers) != (SIDE, PATCH, LAYERS):
        raise ValueError(f"{folder} must be a 12-block, 224 × 224, patch-16 model.")
    maps = np.empty((len(images), LAYERS, GRID, GRID), dtype=np.float32)
    pred, confidence = np.empty_like(truth), np.empty(len(images), dtype=np.float32)
    for start in range(0, len(images), batch_size):
        idx = slice(start, start + batch_size)
        pixels = images[idx].to(device=device, dtype=torch.float32)
        output = model(pixel_values=2 * (pixels / 255.0) - 1, output_attentions=True)
        prob, choice = output.logits.softmax(dim=1).max(dim=1)
        pred[idx], confidence[idx] = choice.cpu().numpy(), prob.cpu().numpy()
        # Raw CLS weights averaged over heads. The CLS self-weight is excluded.
        attention = torch.stack([layer[:, :, 0, 1:].mean(1) for layer in output.attentions], dim=1)
        maps[idx] = attention.reshape(len(pixels), LAYERS, GRID, GRID).cpu().numpy()
        del output, attention
    if not (np.isfinite(maps).all() and (maps.sum(axis=(2, 3)) > 0).all()):
        raise ValueError("Invalid attention values")
    return dict(maps=maps, pred=pred, truth=truth, confidence=confidence, **moments(maps, bbox))


def extract_all(root, out, *, models=MODELS, image_root=None, model_dir=None, batch_size=8, device=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(exist_ok=True, parents=True)
    model_dir = Path(model_dir) if model_dir else root / DEFAULT_MODELS
    image_root = Path(image_root) if image_root else root.parent / "Phase2-NoAI"
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}", flush=True)
    images, truth, bbox = dataset(root, image_root)
    valid = np.isfinite(bbox).all(axis=1)
    for name in models:
        result = extract_model(model_dir / name, images, truth, bbox, batch_size, device)
        correct = result["pred"] == truth
        print(f"{name}: {correct.sum()}/{len(images)} correct, "
              f"{correct[valid].sum()}/{valid.sum()} on annotated images.", flush=True)
        np.savez_compressed(out / f"attn_{name}.npz", **result)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Phase2-AI directory")
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    p.add_argument("--image-root", type=Path, help="Parent of the relative paths in Test_set.csv")
    p.add_argument("--model-dir", type=Path, help="Folder containing tiny, small and base")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", help="e.g. cpu or cuda")
    extract_all(**vars(p.parse_args()))

