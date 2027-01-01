# Vision

Eight effects for photos, videos and your camera.

| Mode | What it does | Model |
| --- | --- | --- |
| `objects` | Finds 80 kinds of objects | YOLOX-S |
| `explain` | Names the picture and highlights the reason | MobileNetV2 |
| `pose` | Marks the joints of up to six people | MoveNet MultiPose |
| `anonymise` | Covers faces with a mosaic | YuNet |
| `portrait` | Blurs the background | U2-Net (small) |
| `cutout` | Replaces the background with white | U2-Net (small) |
| `hologram` | Redraws the subject as glowing lines | U2-Net (small) |
| `heatmap` | Colours the picture by brightness | YOLOX-S for the labels |

## Use it

```bash
python -m vision image photo.jpg --mode anonymise --out hidden.jpg
python -m vision video clip.mp4 --mode pose --out pose.mp4
python -m vision webcam
```

In the webcam window, `1` to `8` change the mode, `S` saves a picture, `R` starts and stops recording and `Q` quits. That
window needs `opencv-python` instead of `opencv-python-headless`. The camera on the web page works without it.

## How it works

The networks are pretrained. The code around them is not: resizing, decoding the raw output into boxes, removing
duplicates and drawing are all in `inference.py` and `effects.py`.

- **Models are verified.** `models.py` lists the source, licence and SHA-256 checksum of each one. A file that does not
  match is deleted.
- **Licences are permissive.** An earlier version used Ultralytics YOLO. Its AGPL licence does not fit an MIT project, so
  it was replaced. The price is 80 object classes instead of 600.
- **Small faces.** Large photos are scanned as a whole and again in overlapping tiles.
- **The highlight in `explain` is real.** It is the class activation map of the network, not an edge filter.

`scripts/export_classifier.py` rebuilds the MobileNetV2 file from the public weights.

## Limits

- **Check hidden faces yourself before you publish a picture.** Faces from the side, in shadow or far away can be missed,
  and clothes or places can still identify a person.
- `heatmap` only looks thermal. An ordinary camera cannot measure temperature.
- Saved videos have no sound.
