"""Fine-tune the local COCO YOLOv8n checkpoint on the course's three loose objects."""

import argparse
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "runs/recognition-data/dataset.yaml")
    parser.add_argument("--out", type=Path, default=PROJECT / "runs/recognition-training")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Choose a new training directory: {out}")
    if not args.data.is_file():
        parser.error(f"Dataset configuration missing: {args.data}")
    cache = PROJECT / ".vision-models"
    settings_dir = cache / "settings"
    os.environ["YOLO_CONFIG_DIR"] = str(settings_dir)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")

    from ultralytics import YOLO, settings

    settings.update(
        {
            key: False
            for key in (
                "sync",
                "clearml",
                "comet",
                "dvc",
                "hub",
                "mlflow",
                "neptune",
                "raytune",
                "tensorboard",
                "wandb",
            )
        }
    )
    # Ultralytics checks the plotting font when opening any dataset, even with
    # plots disabled. Resolve it locally on the course laptop.
    fallback = Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf")
    font = settings_dir / "Arial.ttf"
    if fallback.exists() and not font.exists():
        font.symlink_to(fallback)
    model = YOLO(str(PROJECT / "models" / "object-detection" / "yolov8n.pt"))
    model.train(
        data=str(args.data.resolve()),
        project=str(out.parent),
        name=out.name,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        device=args.device,
        workers=2,
        seed=685,
        patience=12,
        optimizer="AdamW",
        lr0=0.001,
        nbs=32,
        warmup_epochs=2,
        close_mosaic=5,
        mosaic=0.35,
        scale=0.30,
        amp=False,
        plots=False,
        cache=False,
        verbose=False,
    )


if __name__ == "__main__":
    main()
