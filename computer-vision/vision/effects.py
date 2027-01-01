"""The camera modes. Each takes an RGB image and returns a new image plus its findings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .inference import Detection, classify, detect_faces, detect_objects, detect_poses, subject_mask

PALETTE = [(255, 107, 74), (53, 194, 160), (255, 196, 61), (92, 148, 255), (214, 120, 255), (126, 211, 33)]
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]  # fmt: skip


@dataclass(frozen=True)
class Result:
    image: np.ndarray
    findings: list[dict] = field(default_factory=list)


def _thickness(image: np.ndarray) -> int:
    return max(2, round(max(image.shape[:2]) / 400))


def _draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas, line = image.copy(), _thickness(image)
    colours: dict[str, tuple[int, int, int]] = {}
    for item in detections:
        colour = colours.setdefault(item.label, PALETTE[len(colours) % len(PALETTE)])
        x1, y1, x2, y2 = item.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, line)
        text, scale = f"{item.label} {item.score:.0%}", line * 0.25
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, line // 2))
        top = max(y1, height + 3 * line)
        cv2.rectangle(canvas, (x1, top - height - 3 * line), (x1 + width + 2 * line, top), colour, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + line, top - line - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 20, 20),
            max(1, line // 2),
            cv2.LINE_AA,
        )
    return canvas


def _report(detections: list[Detection]) -> list[dict]:
    return [{"label": d.label, "score": round(d.score, 4), "box": list(d.box)} for d in detections]


def objects(image: np.ndarray) -> Result:
    found = detect_objects(image)
    return Result(_draw(image, found), _report(found))


def pose(image: np.ndarray) -> Result:
    canvas, line, findings = image.copy(), _thickness(image), []
    for index, person in enumerate(detect_poses(image)):
        colour = PALETTE[index % len(PALETTE)]
        points = [(int(x), int(y)) for x, y, _ in person.keypoints]
        visible = person.keypoints[:, 2] >= 0.3
        for a, b in SKELETON:
            if visible[a] and visible[b]:
                cv2.line(canvas, points[a], points[b], colour, line, cv2.LINE_AA)
        for i in np.nonzero(visible)[0]:
            cv2.circle(canvas, points[i], line + 1, (255, 255, 255), -1, cv2.LINE_AA)
        findings.append({"label": "person", "score": round(person.score, 4), "keypoints": int(visible.sum())})
    return Result(canvas, findings)


def anonymise(image: np.ndarray) -> Result:
    """Replace every detected face with a coarse mosaic that cannot be sharpened back."""
    canvas, found = image.copy(), detect_faces(image, threshold=0.5)
    height, width = image.shape[:2]
    for face in found:
        x1, y1, x2, y2 = face.box
        pad_x, pad_y = (x2 - x1) // 5, (y2 - y1) // 5
        x1, x2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
        y1, y2 = max(0, y1 - pad_y), min(height, y2 + pad_y)
        if x2 > x1 and y2 > y1:
            tiny = cv2.resize(canvas[y1:y2, x1:x2], (6, 6), interpolation=cv2.INTER_AREA)
            canvas[y1:y2, x1:x2] = cv2.resize(tiny, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return Result(canvas, _report(found))


def _blend(foreground: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = mask[:, :, None].astype(np.float32)
    return (foreground * weight + background * (1 - weight)).round().astype(np.uint8)


def cutout(image: np.ndarray) -> Result:
    return Result(_blend(image, np.full_like(image, 255), subject_mask(image)))


def portrait(image: np.ndarray) -> Result:
    sigma = max(image.shape[:2]) / 60
    return Result(_blend(image, cv2.GaussianBlur(image, (0, 0), sigma), subject_mask(image)))


def hologram(image: np.ndarray) -> Result:
    mask = subject_mask(image)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), 1.2), 40, 110)
    edges = edges.astype(np.float32) / 255 * mask
    glow = cv2.GaussianBlur(edges, (0, 0), _thickness(image) * 1.5)
    light = np.clip(edges + glow * 1.6, 0, 1)[:, :, None] * np.array([70, 255, 190], np.float32)
    dimmed = image * (0.35 - 0.25 * mask[:, :, None])
    canvas = np.clip(dimmed + light, 0, 255).astype(np.uint8)
    canvas[::4] = (canvas[::4] * 0.7).astype(np.uint8)
    return Result(canvas)


def heatmap(image: np.ndarray) -> Result:
    """False colour from brightness. It looks thermal, but a normal camera cannot measure heat."""
    grey = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    coloured = cv2.cvtColor(cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    found = detect_objects(image)
    return Result(_draw(coloured, found), _report(found))


def explain(image: np.ndarray) -> Result:
    """Name the image and highlight the region that produced the top answer."""
    ranked = classify(image)
    height, width = image.shape[:2]
    # The network sees only the central square, so the map is placed there.
    side = round(min(height, width) * 224 / 256)
    y, x = (height - side) // 2, (width - side) // 2
    activation = np.maximum(ranked[0][2], 0).astype(np.float32)
    activation = cv2.resize(
        activation / max(float(activation.max()), 1e-6), (side, side), interpolation=cv2.INTER_CUBIC
    )
    heat = np.zeros((height, width), np.float32)
    heat[y : y + side, x : x + side] = np.clip(activation, 0, 1)
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    canvas = _blend(colour, image, heat * 0.6)
    return Result(canvas, [{"label": name, "score": round(score, 4)} for name, score, _ in ranked])


MODES: dict[str, tuple[str, Callable[[np.ndarray], Result]]] = {
    "objects": ("Object detection", objects),
    "explain": ("Classify and explain", explain),
    "pose": ("Body pose", pose),
    "anonymise": ("Hide faces", anonymise),
    "portrait": ("Portrait blur", portrait),
    "cutout": ("Remove background", cutout),
    "hologram": ("Hologram", hologram),
    "heatmap": ("Heat colours", heatmap),
}
