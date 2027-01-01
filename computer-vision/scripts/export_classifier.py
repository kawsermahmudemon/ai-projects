"""Rebuild ``mobilenetv2_cam.onnx`` from the public timm weights (needs the ``train`` extra).

    python computer-vision/scripts/export_classifier.py

Besides the logits, the exported graph returns the last feature map and the classifier
weights. That is all that is needed for exact class activation maps. Weights are stored
as float16, which halves the file, and are cast back to float32 when the graph loads.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import timm
import torch
from onnx import TensorProto, helper, numpy_helper
from timm.data import ImageNetInfo

URL = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth"
OUT = Path(__file__).parents[1] / "vision" / "artifacts"


class WithFeatures(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor):
        features = self.model.forward_features(image)
        logits = self.model.classifier(features.mean(dim=(2, 3)))
        return logits, features, self.model.classifier.weight


def store_as_float16(model: onnx.ModelProto) -> None:
    graph, casts = model.graph, []
    for tensor in list(graph.initializer):
        values = numpy_helper.to_array(tensor)
        if values.dtype == np.float32 and values.size > 64:
            graph.initializer.remove(tensor)
            half = tensor.name + "_f16"
            graph.initializer.append(numpy_helper.from_array(values.astype(np.float16), half))
            casts.append(helper.make_node("Cast", [half], [tensor.name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        graph.node.insert(0, node)


def main() -> None:
    state = torch.hub.load_state_dict_from_url(URL, map_location="cpu", check_hash=True)
    network = timm.create_model("mobilenetv2_100", pretrained=False)
    network.load_state_dict(state)
    path = OUT / "mobilenetv2_cam.onnx"
    OUT.mkdir(exist_ok=True)
    torch.onnx.export(
        WithFeatures(network).eval(),
        (torch.zeros(1, 3, 224, 224),),
        str(path),
        input_names=["image"],
        output_names=["logits", "features", "weights"],
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(path)
    store_as_float16(model)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    info = ImageNetInfo()
    names = [info.index_to_description(i).split(",")[0] for i in range(1000)]
    (OUT / "imagenet_labels.json").write_text(json.dumps(names))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
