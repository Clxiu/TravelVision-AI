"""Shared inference for the HTTP and MCP interfaces."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent / "model"
MODEL = ROOT / "vision_model_quantized.onnx"
CHECKSUM = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
INDEX = json.loads((ROOT / "visualIndex.json").read_text(encoding="utf-8"))
VECTORS = np.asarray(INDEX["vectors"], dtype=np.float32) / 10000
LABELS = INDEX["labels"]
LANDMARKS = INDEX["landmarks"]
MAX_BYTES = 2 * 1024 * 1024
_lock = Lock()
_session = None


def session():
    global _session
    if _session is None:
        with MODEL.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
                raise RuntimeError("Unexpected model checksum")
        config = ort.SessionOptions()
        config.intra_op_num_threads = 2
        config.enable_cpu_mem_arena = False
        _session = ort.InferenceSession(str(MODEL), config, providers=["CPUExecutionProvider"])
    return _session


def classify(scores):
    tags = sorted(zip(LABELS, scores[:len(LABELS)]), key=lambda pair: -pair[1])
    categories = [tag for tag, score in tags if score >= max(0.205, tags[0][1] - 0.012)][:2]
    if len(categories) > 1 and "Other" in categories:
        categories.remove("Other")
    generic = scores[len(LABELS)]
    hits = sorted(zip(LANDMARKS, scores[len(LABELS)+1:]), key=lambda pair: -pair[1])
    (name, city, country), best = hits[0]
    runner_up = next(score for (_, c, nation), score in hits if (c, nation) != (city, country))
    landmark = None
    if best >= 0.265 and best > generic + 0.04 and best > runner_up + 0.028 and best >= tags[0][1] + 0.01:
        landmark = dict(name=name, city=city, country=country)
        related = {"City Life", "Art & Culture", "Ocean", "Sunrise & Sunset", "Night Sky"}
        categories = ["Architecture"] + [tag for tag in categories if tag in related]
    return {"categories": categories, "landmark": landmark}


def analyze(data: bytes):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Expected an image of at most 2 MiB")
    with _lock:
        try:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
                if image.width * image.height > 12_000_000:
                    raise ValueError("Image exceeds 12 megapixels")
                crop = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (224, 224))
                pixels = np.asarray(crop, dtype=np.float32) / 255
        except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
            raise ValueError("Use a valid JPEG, PNG or WebP up to 12 megapixels") from exc
        pixels = (pixels - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        tensor = pixels.transpose(2, 0, 1)[None].astype(np.float32)
        vector = session().run(["image_embeds"], {"pixel_values": tensor})[0][0]
        return classify(VECTORS @ (vector / np.linalg.norm(vector)))
