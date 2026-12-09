"""Reproduce all dashboard data from the Phase2-AI project.

Run from Phase2-AI with the interpreter that contains torch and transformers:
    python vit_dashboard/rebuild.py --root .
The Dash server only needs the four packages in requirements.txt.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SIZES = ("tiny", "small", "base")

def check(root):
    for model in SIZES:
        with np.load(root / f"{model}_layer_activations.npz") as na, np.load(root / f"grad_{model}.npz") as gr, np.load(root / f"attn_{model}.npz") as at:
            for d in (at, gr):
                np.testing.assert_array_equal(na["y_true"], d["truth"])
                np.testing.assert_array_equal(na["y_pred"], d["pred"])
                if d["maps"].shape != (len(d["truth"]), 12, 14, 14):
                    raise ValueError(f"{model}: unexpected map size.")
            np.testing.assert_array_equal(np.isfinite(at["dist"][:,0]), np.isfinite(gr["peak_dist"]))
            # Identical validity masks alone cannot detect half-pixel origin shifts.
            for key in ("bbox", "box_center"):
                np.testing.assert_allclose(at[key], gr[key], rtol=0, atol=1e-6, equal_nan=True)
            for point in ("peak", "centroid"):
                expected = np.linalg.norm(gr[point] - at["box_center"], axis=1)
                np.testing.assert_allclose(gr[point + "_dist"], expected, equal_nan=True)
            print(model, int((na["y_true"] == na["y_pred"]).sum()), "correct predictions.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="Phase2-AI project folder")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--batch", type=int, default=8, help="Gradient and attention batch size")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if not (root/"Data/Test_set.csv").is_file():
        parser.error("Use --root to specify the project folder containing Data/Test_set.csv.")
    from extract_neurons import extract_all
    from prepare import prepare, images_and_history
    extract_all(root, out)
    for script, option in (("gradients.py","--batch"), ("attention.py","--batch-size")):
        subprocess.run([sys.executable, str(HERE / script), "--root", str(root),
                        "--out", str(out), option, str(args.batch)],check=True)
    check(out)
    prepare(out)
    images_and_history(root, out)
    print("Dashboard data ready in", out)

if __name__ == "__main__":
    main()
