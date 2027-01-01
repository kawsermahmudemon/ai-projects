"""Command line.

python -m vision image photo.jpg --mode anonymise --out hidden.jpg
python -m vision video clip.mp4 --mode pose --out pose.mp4
python -m vision webcam
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image

from shared import InputError, read_image

from .effects import MODES


def run_image(args: argparse.Namespace) -> None:
    import numpy as np

    result = MODES[args.mode][1](np.asarray(read_image(args.source.read_bytes(), max_side=2560)))
    Image.fromarray(result.image).save(args.out)
    for item in result.findings:
        print(f"{item['label']:<20} {item['score']:.1%}")
    print(f"saved {args.out}")


def run_video(args: argparse.Namespace) -> None:
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise InputError(f"Cannot open video {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise InputError(f"Cannot write video {args.out}")
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = MODES[args.mode][1](cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            writer.write(cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR))
            frames += 1
    finally:
        capture.release()
        writer.release()
    print(f"saved {args.out} ({frames} frames, without sound)")


def run_webcam(args: argparse.Namespace) -> None:
    """Live preview. Keys: 1-8 change mode, S saves a picture, R records, Q quits."""
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise InputError(f"Cannot open camera {args.camera}")
    names, mode, writer, started = list(MODES), args.mode, None, time.perf_counter()
    args.folder.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise InputError("The camera stopped sending pictures.")
            result = MODES[mode][1](cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
            clean = cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR)
            if writer:
                writer.write(clean)
            now = time.perf_counter()
            fps, started = 1 / max(now - started, 1e-6), now
            shown = clean.copy()
            caption = f"{MODES[mode][0]}  {fps:.0f} fps" + ("  REC" if writer else "")
            cv2.putText(shown, caption, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(shown, caption, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("vision", shown)
            key = cv2.waitKey(1) & 0xFF
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if key in (ord("q"), 27):
                break
            if ord("1") <= key < ord("1") + len(names):
                mode = names[key - ord("1")]
            elif key == ord("s"):
                cv2.imwrite(str(args.folder / f"photo_{stamp}.jpg"), clean)
            elif key == ord("r"):
                if writer:
                    writer.release()
                    writer = None
                else:
                    height, width = clean.shape[:2]
                    # Saved at the measured speed so playback is not too fast or too slow.
                    writer = cv2.VideoWriter(
                        str(args.folder / f"video_{stamp}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1.0, min(fps, 30.0)),
                        (width, height),
                    )
    finally:
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(prog="vision", description="Apply AI effects to pictures, videos or a webcam.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler, output in (("image", run_image, "result.jpg"), ("video", run_video, "result.mp4")):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("--mode", choices=MODES, default="objects")
        command.add_argument("--out", type=Path, default=Path(output))
        command.set_defaults(handler=handler)
    webcam = commands.add_parser("webcam")
    webcam.add_argument("--mode", choices=MODES, default="objects")
    webcam.add_argument("--camera", type=int, default=0)
    webcam.add_argument("--folder", type=Path, default=Path("outputs"))
    webcam.set_defaults(handler=run_webcam)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (InputError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    except cv2.error as error:
        parser.exit(2, f"error: OpenCV could not open a window or file ({error.err})\n")


if __name__ == "__main__":
    main()
