"""Run each network and turn raw tensors into boxes, masks and keypoints.

All functions take an RGB uint8 array and return coordinates in its pixels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from shared import onnx_session, softmax

from .models import ARTIFACTS, model_path

COCO = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass(frozen=True)
class Pose:
    score: float
    keypoints: np.ndarray  # (17, 3): x, y, confidence


def _letterbox(image: np.ndarray, size: int, fill: int = 114) -> tuple[np.ndarray, float]:
    """Resize to fit a square, keeping the aspect ratio and padding right and bottom."""
    scale = size / max(image.shape[:2])
    width, height = round(image.shape[1] * scale), round(image.shape[0] * scale)
    canvas = np.full((size, size, 3), fill, np.uint8)
    canvas[:height, :width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


def _clip(box: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    return (
        int(np.clip(x1, 0, width)),
        int(np.clip(y1, 0, height)),
        int(np.clip(x2, 0, width)),
        int(np.clip(y2, 0, height)),
    )


@lru_cache(maxsize=4)
def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    centres, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        ys, xs = np.mgrid[:n, :n]
        centres.append(np.stack([xs, ys], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(centres).astype(np.float32), np.concatenate(strides).astype(np.float32)


def _suppress(boxes: np.ndarray, scores: np.ndarray, threshold: float, overlap: float) -> list[int]:
    xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
    return [int(i) for i in np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), threshold, overlap)).ravel()]


def detect_objects(image: np.ndarray, threshold: float = 0.35) -> list[Detection]:
    """Find the 80 COCO object types with YOLOX."""
    size = 640
    canvas, scale = _letterbox(image, size)
    # YOLOX expects BGR in the 0-255 range, without normalisation.
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
    output = onnx_session(model_path("yolox_s.onnx")).run(None, {"images": tensor})[0][0]
    centres, strides = _grid(size)
    middle, extent = (output[:, :2] + centres) * strides, np.exp(output[:, 2:4]) * strides
    scores = output[:, 4:5] * output[:, 5:]
    classes, best = scores.argmax(1), scores.max(1)
    keep = best >= threshold
    if not keep.any():
        return []
    boxes = np.concatenate([middle - extent / 2, middle + extent / 2], 1)[keep] / scale
    classes, best = classes[keep], best[keep]
    # Shifting each class to its own region makes one NMS call act per class.
    shifted = boxes + classes[:, None] * 10_000
    chosen = _suppress(shifted, best, threshold, 0.45)
    boxes, classes, best = boxes[chosen], classes[chosen], best[chosen]
    # A second pass over all classes drops near-identical boxes, such as "dog" and "cat" on one animal.
    chosen = _suppress(boxes, best, threshold, 0.85)
    found = [Detection(COCO[classes[i]], float(best[i]), _clip(boxes[i], image.shape)) for i in chosen]
    return sorted(found, key=lambda d: -d.score)


def detect_faces(image: np.ndarray, threshold: float = 0.6) -> list[Detection]:
    """Find faces with YuNet. Large images are also scanned in tiles so small faces are not missed."""
    height, width = image.shape[:2]
    windows = [(0, 0, width, height)]
    if max(height, width) > 480:
        side = max(320, max(height, width) // 2)
        step = side * 3 // 4
        windows += [
            (x, y, min(x + side, width), min(y + side, height))
            for y in range(0, max(height - side, 0) + step, step)
            for x in range(0, max(width - side, 0) + step, step)
            if x < width and y < height
        ]
    boxes, scores = [], []
    for x1, y1, x2, y2 in windows:
        found, confidence = _faces_in(image[y1:y2, x1:x2], threshold)
        boxes.append(found + np.array([x1, y1, x1, y1]))
        scores.append(confidence)
    all_boxes, all_scores = np.concatenate(boxes), np.concatenate(scores)
    if not len(all_boxes):
        return []
    chosen = _suppress(all_boxes, all_scores, threshold, 0.3)
    return [Detection("face", float(all_scores[i]), _clip(all_boxes[i], image.shape)) for i in chosen]


def _faces_in(image: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    size = 320
    canvas, scale = _letterbox(image, size, fill=0)
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
    session = onnx_session(model_path("yunet.onnx"))
    names = [output.name for output in session.get_outputs()]
    raw = dict(zip(names, session.run(None, {"input": tensor}), strict=True))
    centres, strides = _grid(size)
    classes, objects, offsets = (
        np.concatenate([raw[f"{kind}_{stride}"][0] for stride in (8, 16, 32)]) for kind in ("cls", "obj", "bbox")
    )
    scores = np.sqrt(np.clip(classes, 0, 1) * np.clip(objects, 0, 1))[:, 0]
    keep = scores >= threshold
    middle = (centres + offsets[:, :2])[keep] * strides[keep]
    extent = np.exp(offsets[:, 2:])[keep] * strides[keep]
    return np.concatenate([middle - extent / 2, middle + extent / 2], 1) / scale, scores[keep]


def detect_poses(image: np.ndarray, threshold: float = 0.25) -> list[Pose]:
    """Find up to six people and their 17 body keypoints with MoveNet MultiPose."""
    size = 256
    canvas, scale = _letterbox(image, size, fill=0)
    session = onnx_session(model_path("movenet_multipose.onnx"))
    people = session.run(None, {"input": canvas[None].astype(np.int32)})[0][0]
    poses = []
    for person in people:
        if person[55] < threshold:
            continue
        points = person[:51].reshape(17, 3)
        keypoints = np.column_stack([points[:, 1] * size / scale, points[:, 0] * size / scale, points[:, 2]])
        poses.append(Pose(float(person[55]), keypoints))
    return poses


def subject_mask(image: np.ndarray) -> np.ndarray:
    """Soft mask (0-1) of the main subject, from U2-Net."""
    size = 320
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    small /= max(float(small.max()), 1.0)
    small = (small - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = small.transpose(2, 0, 1)[None].astype(np.float32)
    mask = onnx_session(model_path("u2netp.onnx")).run(None, {"input.1": tensor})[0][0, 0]
    low, high = float(mask.min()), float(mask.max())
    mask = (mask - low) / max(high - low, 1e-6)
    return np.clip(cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_LINEAR), 0, 1)


@lru_cache(maxsize=1)
def imagenet_labels() -> list[str]:
    return json.loads((ARTIFACTS / "imagenet_labels.json").read_text())


def classify(image: np.ndarray, top: int = 5) -> list[tuple[str, float, np.ndarray]]:
    """Top ImageNet classes, each with the 7x7 activation map that produced its score."""
    height, width = image.shape[:2]
    scale = 256 / min(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    y, x = (resized.shape[0] - 224) // 2, (resized.shape[1] - 224) // 2
    crop = resized[y : y + 224, x : x + 224].astype(np.float32) / 255
    tensor = ((crop - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None]
    session = onnx_session(ARTIFACTS / "mobilenetv2_cam.onnx")
    logits, features, weights = session.run(None, {"image": tensor.astype(np.float32)})
    probabilities = softmax(logits[0])
    names = imagenet_labels()
    return [
        (names[i], float(probabilities[i]), np.tensordot(weights[i], features[0], axes=1))
        for i in np.argsort(-probabilities)[:top]
    ]
