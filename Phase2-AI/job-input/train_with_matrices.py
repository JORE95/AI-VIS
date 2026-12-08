# %%
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModelForImageClassification, set_seed


# %% Device und Seed

SEED = 42
set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Verwendetes Gerät:", device)


# %% Verzeichnisse

input_dir = Path(__file__).resolve().parent
output_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))

if os.environ.get("HF_JOB_ID"):
    output_dir = output_dir / "runs" / os.environ["HF_JOB_ID"]


# %% Tensor laden

start = perf_counter()

data = torch.load(
    input_dir / "dataset.pt",
    map_location="cpu",
    weights_only=True
)

X = data["X"]
y = data["y"].long()

label_to_id = pd.read_csv(
    input_dir / "Data/label_to_id_mapping.csv"
).set_index("label")["id"].to_dict()

print(f"Loading time: {perf_counter() - start:.2f} seconds")
print(f"Image Tensor: {X.shape}")
print(f"Label Tensor: {y.shape}")
print(f"Data Type: {X.dtype}")
print(f"Memory: {X.numel() * X.element_size() / 1e6:.2f} MB")


# %% Train Validation Split

train_indices, val_indices = train_test_split(
    np.arange(len(X)),
    test_size=0.2,
    random_state=SEED
)

print(f"Training Samples: {len(train_indices)}")
print(f"Validation Samples: {len(val_indices)}")


# %% Dataset

class TensorImageDataset(Dataset):

    def __init__(self, X, y, indices, transform=None):
        self.X = X
        self.y = y
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        idx = self.indices[index]

        image = self.X[idx]
        label = self.y[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# %% Training Transformation

train_transform = transforms.Compose([

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.9, 1.1),
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15,
        hue=0.03,
    ),

    transforms.ConvertImageDtype(torch.float32),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
    ),
])


# %% Validation Transformation

val_transform = transforms.Compose([

    transforms.ConvertImageDtype(torch.float32),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
    ),
])


# %% Datasets

train_dataset = TensorImageDataset(
    X,
    y,
    train_indices,
    transform=train_transform
)

val_dataset = TensorImageDataset(
    X,
    y,
    val_indices,
    transform=val_transform
)


# %% DataLoader

num_workers = 0 if os.name == "nt" else 3

loader_options = {
    "batch_size": 64,
    "num_workers": num_workers,
    "pin_memory": torch.cuda.is_available(),
}

if num_workers > 0:
    loader_options.update({
        "persistent_workers": True,
        "prefetch_factor": 2
    })

train_loader = DataLoader(
    train_dataset,
    shuffle=True,
    **loader_options
)

val_loader = DataLoader(
    val_dataset,
    shuffle=False,
    **loader_options
)

# %%
def TrainingLoop(model, train_loader, optimizer):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(pixel_values=images, labels=labels)
        loss = output.loss
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        predictions = output.logits.argmax(dim=1)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    train_loss = total_loss / total_samples
    train_acc = total_correct / total_samples
    return train_loss, train_acc


def EvaluateLoop(model, val_loader, matrix_path):
    k = len(label_to_id)
    cm = torch.zeros(k * k, dtype=torch.long, device=device)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(pixel_values=images, labels=labels)
            predictions = output.logits.argmax(dim=1)
            cm += torch.bincount(labels * k + predictions, minlength=k * k)

            batch_size = labels.size(0)
            total_loss += output.loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_samples += batch_size

    np.save(matrix_path, cm.reshape(k, k).cpu().numpy())
    val_loss = total_loss / total_samples
    val_acc = total_correct / total_samples
    return val_loss, val_acc


# %%

models = ["models/tiny", "models/small", "models/base"]
epochs = 12
print(f"Training for {epochs} epochs")

track_best= pd.DataFrame(columns=["model", "best_train_acc", "best_val_acc"])

for checkpoint in models:
    name = Path(checkpoint).name
    best_val_accuracy = -1.0

    model = AutoModelForImageClassification.from_pretrained(
        input_dir / checkpoint,
        num_labels=len(label_to_id),
        ignore_mismatched_sizes=True,
        local_files_only=True,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
        eta_min=1e-6)

    matrix_dir = output_dir / "confusion_matrices" / name
    matrix_dir.mkdir(parents=True, exist_ok=True)
    # Epoch 0 records the model before its first optimizer update.
    EvaluateLoop(model, val_loader, matrix_dir / "epoch_00.npy")

    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        print(f"{name} | Epoche {epoch}/{epochs} | LR: {lr:.2e}")

        train_loss, train_acc = TrainingLoop(model, train_loader, optimizer)
        val_loss, val_acc = EvaluateLoop(
            model, val_loader, matrix_dir / f"epoch_{epoch:02d}.npy"
        )
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            save_path = output_dir / "best_model" / name
            model.save_pretrained(save_path)
            print(f"Gespeichert unter {save_path} | Val Acc: {val_acc:.2%}")
        track_best.loc[len(track_best)] = {
            "model": name,
            "best_train_acc": train_acc,
            "best_val_acc": best_val_accuracy
        }
        scheduler.step()

    track_best.to_csv(output_dir / "track_best.csv", index=False)

    print(f"Best model for {name} saved with Val Acc: {best_val_accuracy:.2%}")

    del scheduler, optimizer, model
    torch.cuda.empty_cache()



