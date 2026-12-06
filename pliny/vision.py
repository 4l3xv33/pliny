"""Local COCO and course-object detection with ADE20K semantic segmentation."""

from hashlib import sha256
import os
from pathlib import Path
import warnings

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
YOLO_REVISION = "27f858f2dc238503a66ce10248cf7ec71a3ded5d"
SEGFORMER_REVISION = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"


def _object_pixels(box):
    """Sample the central half of the box to reduce background depth samples."""
    x0, y0, x1, y1 = box
    xs = np.linspace(x0 + 0.25 * (x1 - x0 - 1), x0 + 0.75 * (x1 - x0 - 1), 5)
    ys = np.linspace(y0 + 0.25 * (y1 - y0 - 1), y0 + 0.75 * (y1 - y0 - 1), 5)
    return [[int(round(x)), int(round(y))] for y in ys for x in xs]


def _detect_objects(detector, rgb, device, threshold, source):
    h, w = rgb.shape[:2]
    boxes = (
        detector.predict(
            np.ascontiguousarray(rgb[:, :, ::-1]),
            imgsz=640,
            conf=threshold,
            device=str(device),
            verbose=False,
            save=False,
        )[0]
        .boxes.cpu()
        .numpy()
    )
    observations = []
    for corners, cls, confidence in zip(boxes.xyxy, boxes.cls, boxes.conf):
        lo = np.maximum(0, np.floor(corners[:2])).astype(int).tolist()
        hi = np.minimum([w, h], np.ceil(corners[2:])).astype(int).tolist()
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            continue
        bbox = lo + hi
        observations.append(
            {
                "source": source,
                "label": detector.names[int(cls)],
                "confidence": round(float(confidence), 4),
                "bbox_xyxy": bbox,
                "pixels_uv": _object_pixels(bbox),
            }
        )
    return observations


def _segments(classes, confidence, names, threshold):
    """Return connected regions with depth sample pixels strictly inside each mask."""
    image_area = classes.size
    observations = []
    for cls in np.unique(classes):
        mask = np.asarray((classes == cls) & (confidence >= threshold), dtype=np.uint8)
        count, regions, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for idx in range(1, count):
            x, y, w, h, area = map(int, stats[idx])
            if area < max(32, int(image_area * 0.001)):
                continue
            roi = regions[y : y + h, x : x + w] == idx
            v, u = np.nonzero(roi)
            samples = np.linspace(0, len(u) - 1, min(len(u), 128), dtype=int)
            pixels = np.column_stack((u[samples] + x, v[samples] + y))
            observations.append(
                {
                    "source": "segformer-b0",
                    "label": names[int(cls)].strip(),
                    "confidence": round(float(confidence[y : y + h, x : x + w][roi].mean()), 4),
                    "bbox_xyxy": [x, y, x + w, y + h],
                    "pixels_uv": pixels.tolist(),
                    "mask_area_px": area,
                }
            )
    return observations


class LocalVision:
    """Run local detectors and the segmenter sequentially on each RGB frame."""

    def __init__(
        self, device="auto", model_dir=None, detection_threshold=0.25, segment_threshold=0.40
    ):
        root = Path(model_dir or os.environ.get("PLINY_MODEL_DIR") or PROJECT / "models")
        detector_path = root / "object-detection" / "yolov8n.pt"
        seg_path = root / "semantic-segmentation" / "segformer-b0"
        # Explicit overrides can still point to an older flat weights directory.
        if (model_dir or os.environ.get("PLINY_MODEL_DIR")) and not detector_path.exists() and (root / "yolov8n.pt").is_file():
            detector_path = root / "yolov8n.pt"
            seg_path = root / "segformer-b0"
        if not detector_path.is_file() or not (seg_path / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"Missing local weights in {root}. Run bash tools/setup_vision.sh"
            )
        os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".vision-models" / "settings"))
        os.environ.setdefault("HF_HOME", str(PROJECT / ".vision-models" / "huggingface"))
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        import torch
        from ultralytics import YOLO
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                # Driver discovery can succeed even when the GPU refuses allocations.
                try:
                    torch.empty(1, device="cuda")
                except RuntimeError as error:
                    warnings.warn(f"CUDA probe failed; using CPU for vision: {error}", RuntimeWarning)
                else:
                    device = "cuda"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but PyTorch cannot access this device.")
        self.detector = YOLO(str(detector_path))
        course_weights = PROJECT / "models" / "object-detection" / "household-yolov8n.pt"
        self.course_detector = YOLO(str(course_weights)) if course_weights.is_file() else None
        self.processor = SegformerImageProcessor.from_pretrained(seg_path, local_files_only=True)
        self.segmenter = (
            SegformerForSemanticSegmentation.from_pretrained(
                seg_path, local_files_only=True, use_safetensors=True
            )
            .to(self.device)
            .eval()
        )
        self.detection_threshold = detection_threshold
        self.segment_threshold = segment_threshold
        self.last_segmentation = None
        self.last_confidence = None
        self.metadata = {
            "device": str(self.device),
            "hardware": (
                torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
            ),
            "detector": "Ultralytics/YOLOv8/yolov8n.pt",
            "detector_revision": YOLO_REVISION,
            "segmenter": "nvidia/segformer-b0-finetuned-ade-512-512",
            "segmenter_revision": SEGFORMER_REVISION,
            "segment_classes": self.segmenter.config.id2label,
            "detection_confidence_min": detection_threshold,
            "segment_pixel_confidence_min": segment_threshold,
        }

        if self.course_detector is not None:
            self.metadata["course_detector"] = {
                "source": "household-yolov8n",
                "weights": course_weights.name,
                "sha256": sha256(course_weights.read_bytes()).hexdigest(),
                "classes": self.course_detector.names,
            }

    def predict(self, rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        native_rgb = rgb
        native_h, native_w = rgb.shape[:2]
        scale = min(1.0, 640 / max(native_h, native_w))
        if scale < 1.0:
            rgb = cv2.resize(
                rgb,
                (round(native_w * scale), round(native_h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        h, w = rgb.shape[:2]
        with self.torch.inference_mode():
            observations = _detect_objects(
                self.detector, rgb, self.device, self.detection_threshold, "yolov8n"
            )
            inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
            scores = self.segmenter(**inputs).logits
            logits = self.torch.nn.functional.interpolate(
                scores, size=(h, w), mode="bilinear", align_corners=False
            )
            confidence, classes = logits.softmax(dim=1)[0].max(dim=0)
            self.last_segmentation = classes.to(self.torch.uint8).cpu().numpy()
            self.last_confidence = (confidence * 255).round().to(self.torch.uint8).cpu().numpy()
            observations.extend(
                _segments(
                    self.last_segmentation,
                    confidence.cpu().numpy(),
                    self.segmenter.config.id2label,
                    self.segment_threshold,
                )
            )
        if (native_h, native_w) != (h, w):
            sx, sy = native_w / w, native_h / h
            for observation in observations:
                box = observation["bbox_xyxy"]
                observation["bbox_xyxy"] = [round(v * s) for v, s in zip(box, (sx, sy, sx, sy))]
                observation["pixels_uv"] = [
                    [round((u + 0.5) * sx - 0.5), round((v + 0.5) * sy - 0.5)]
                    for u, v in observation["pixels_uv"]
                ]
                if "mask_area_px" in observation:
                    observation["mask_area_px"] = round(observation["mask_area_px"] * sx * sy)
            self.last_confidence = cv2.resize(
                self.last_confidence, (native_w, native_h), interpolation=cv2.INTER_NEAREST
            )
            self.last_segmentation = cv2.resize(
                self.last_segmentation, (native_w, native_h), interpolation=cv2.INTER_NEAREST
            )
        if self.course_detector is not None:
            observations.extend(
                _detect_objects(
                    self.course_detector,
                    native_rgb,
                    self.device,
                    self.detection_threshold,
                    "household-yolov8n",
                )
            )
        return observations
