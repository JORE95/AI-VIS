"""Prepare the compact dashboard data from the three local model runs."""
from pathlib import Path
import numpy as np
from PIL import Image
import base64, json, csv, shutil
CLASSES = ["Call","Dislike","Fist","Four","Like"]

def prepare(out):
    data = {"classes": CLASSES, "models": []}
    for model in ["Tiny","Small","Base"]:
        with np.load(out/f"{model.lower()}_layer_activations.npz") as d:
            y = d["y_true"]
            data.update(n=len(y), labels=np.bincount(y,minlength=5).tolist())
            result = dict(name=model, width=d["layer_1"].shape[1],
                          correct=int((y==d["y_pred"]).sum()), layers=[])
            for layer in (1,6,12):
                x, spatial = d[f"layer_{layer}"], d[f"spatial_{layer}"]
                means = np.stack([x[y==j].mean(0) for j in range(5)])
                z = (means - x.mean(0)) / (x.std(0) + 1e-8)
                delta = (means-means.mean(0))*1.25
                pref = means.argmax(0)
                def neuron(i):
                    maps = spatial[:,:,i]
                    lo, hi = float(maps.min()), float(maps.max())
                    raw = np.rint((maps-lo)/(hi-lo+1e-12)*255).astype("uint8")
                    return dict(id=int(i), z=z[:,i].tolist(), mean=means[:,i].tolist(),
                                sel=float(delta[:,i].max()),lo=lo,hi=hi,
                                maps=base64.b64encode(raw.tobytes()).decode("ascii"))
                groups = []
                for j in range(5):
                    ids = np.flatnonzero(pref==j)
                    ids = ids[np.argsort(-delta[j,ids])[:30]]
                    groups.append([neuron(i) for i in ids])
                examples = [group[0] for group in groups]
                result["layers"].append(dict(layer=layer, score=float(z.max(0).mean()),
                    counts=np.bincount(pref,minlength=5).tolist(), groups=groups,
                    examples=examples))
                print(model,layer,result["layers"][-1]["score"],[n["id"] for n in examples],flush=True)
            data["models"].append(result)
    (out/"data.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False),encoding="utf-8")

def images_and_history(root, out):
    with (root/"Data/Test_set.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    (out/"images").mkdir(exist_ok=True,parents=True)
    for i,row in enumerate(rows):
        with Image.open(root.parent/"Phase2-NoAI"/row["X"]) as im:
            im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR).save(
                out/"images"/f"{i:03d}.jpg",quality=94,subsampling=0)
    shutil.copyfile(root/"job-output/6b16b996544e98e3afe7ed78/track_best.csv",out/"training.csv")

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    prepare(args.out)
    images_and_history(args.root.resolve(),args.out)
