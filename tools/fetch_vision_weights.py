"""Fetch pinned upstream model artifacts once. Runtime inference uses local paths."""

from hashlib import sha256
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

base = Path(__file__).resolve().parents[1] / "models"
yolo = "https://huggingface.co/Ultralytics/YOLOv8/resolve/27f858f2dc238503a66ce10248cf7ec71a3ded5d/"
segformer = "https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/489d5cd81a0b59fab9b7ea758d3548ebe99677da/"
artifacts = [
    (base / "object-detection", yolo, "yolov8n.pt", "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95"),
    (
        base / "semantic-segmentation" / "segformer-b0",
        segformer,
        "config.json",
        "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
    ),
    (
        base / "semantic-segmentation" / "segformer-b0",
        segformer,
        "preprocessor_config.json",
        "8039d1d210abaa7117ad78e58cdfd6141a2ec72c03dae891b3cd76737e422c6c",
    ),
    (
        base / "semantic-segmentation" / "segformer-b0",
        segformer,
        "model.safetensors",
        "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
    ),
]
for folder, url, name, digest in artifacts:
    target = folder / name
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
        continue
    folder.mkdir(parents=True, exist_ok=True)
    with urlopen(url + name, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {name}")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, target)
