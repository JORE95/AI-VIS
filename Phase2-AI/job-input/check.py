from pathlib import Path
import torch
import torchvision
import transformers
gpu = torch.cuda.is_available()
device = torch.cuda.get_device_name(0) if gpu else "CPU"
report = f"PyTorch {torch.__version__} | Gerät: {device}"
print(report)
Path("/output/check.txt").write_text(report, encoding="utf-8")