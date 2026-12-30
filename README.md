# TravelVision AI

FastAPI and a local stdio MCP server share a quantized CLIP image encoder and a precomputed text index. The index contains 16 tags and 77 landmarks. It is a closed catalog, not an internet image search. Similar buildings can be confused. Review all suggestions before publishing.

## Run locally

Use Python 3.12. From this directory on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_model.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 7860 --limit-concurrency 16
```

GET /health reports readiness. POST /v1/analyze takes a raw JPEG, PNG or WebP body of at most 2 MiB and 12 MP. Photos are decoded in memory. No input photos are stored. Use a small preview with EXIF stripped.

```sh
curl -H "Content-Type: image/jpeg" --data-binary @preview.jpg http://127.0.0.1:7860/v1/analyze
```

The result has a categories array and a landmark object with name, city and country or null. An empty categories array indicates low confidence. MyWeb handles date, GPS, validation and publication separately.

## MCP

Configure a stdio client with the absolute virtual environment Python executable as command and the absolute path to mcp_server.py as the only argument. Call analyze_travel_photo with image_base64 containing the raw base64 string without a data URI prefix. No HTTP server is needed for MCP.

## Container

```sh
docker build -t travelvision .
docker run --rm -p 127.0.0.1:7860:7860 travelvision
```

For an external deployment set WEB_ORIGINS to the comma-separated allowed website origins, e.g. https://clxiu.github.io. Set REACT_APP_TRAVELVISION_URL in the website build to the HTTPS service base URL. The API has no authentication. Configure TLS, request limits and rate limiting at the hosting gateway before public use. CORS is not authentication.

## Model and index

[CLIP ViT-B/32 ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) is downloaded at setup with a pinned SHA-256. The 89 MB model is excluded from Git. See the [original model card](https://huggingface.co/openai/clip-vit-base-patch32) for limitations.

To regenerate model/visualIndex.json after editing scripts/travel-landmarks.txt, use Node 22, install @huggingface/transformers@3.5.2 under node_modules/.clip-tools with npm install --prefix node_modules/.clip-tools @huggingface/transformers@3.5.2, and place config.json, tokenizer.json, tokenizer_config.json and onnx/text_model_quantized.onnx from the pinned revision under node_modules/.travel-model. Run node scripts/build-travel-index.cjs. Coordinates come from the website city list.
