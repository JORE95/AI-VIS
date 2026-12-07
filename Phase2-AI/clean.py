from pathlib import Path
import pandas as pd

project = Path(__file__).resolve().parent
root = (project / "job-input").resolve(strict=True)
if root != project / "job-input":
    raise ValueError("job-input verweist auf einen anderen Ordner. Abbruch.")
image_dir = root / "hagrid-sample-30k-384p" / "hagrid_30k"

df = pd.read_csv(root / "Data" / "Train_set.csv")

# Benötigte Bilder
keep = {(root / path).resolve() for path in df["X"]}

# Sicherheitsprüfung
if not keep or not all(path.is_file() for path in keep):
    raise ValueError("Trainingsbilder fehlen. Löschung abgebrochen.")

# Überflüssige Bilder entfernen
deleted = 0

for image in image_dir.glob("train_val_*/*.jpg"):
    if not image.resolve().is_relative_to(root):
        continue

    if image.resolve() not in keep:
        image.unlink()
        deleted += 1

print(f"Gelöschte Bilder: {deleted}")
print(f"Behaltene Bilder: {len(keep)}")
