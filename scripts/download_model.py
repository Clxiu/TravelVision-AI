from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

target = Path(__file__).resolve().parents[1] / "model" / "vision_model_quantized.onnx"
url = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx"
digest = sha256()
part = target.with_suffix(".part")
with urlopen(url, timeout=120) as response, part.open("wb") as out:
    while chunk := response.read(1024 * 1024):
        digest.update(chunk)
        out.write(chunk)
if digest.hexdigest() != "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299":
    raise RuntimeError("Model checksum mismatch")
part.replace(target)
