import torch
import pandas as pd
from PIL import Image
from torchvision import transforms
from pathlib import Path

root = Path("job-input")
df = pd.read_csv(root / "Data/Train_set.csv")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.PILToTensor()
])

X = torch.empty((len(df), 3, 224, 224), dtype=torch.uint8)
y = torch.tensor(df["y"].values, dtype=torch.long)

for i, path in enumerate(df["X"]):

    with Image.open(root / path) as image:
        X[i] = transform(image.convert("RGB"))

    if i % 500 == 0:
        print(f"{i}/{len(df)}")

torch.save({"X": X, "y": y}, "dataset.pt")

print(X.shape)
print(y.shape)