import asyncio
import json
import base64
import sys
import unittest
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
from api import app
from engine import LANDMARKS, LABELS, MAX_BYTES, classify


def preview():
    out = BytesIO()
    Image.new("RGB", (240, 240), "skyblue").save(out, "JPEG")
    return out.getvalue()


async def mcp_prediction(data):
    server = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("mcp_server.py"))])
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            result = await client.call_tool("analyze_travel_photo", {"image_base64":base64.b64encode(data).decode()})
            assert not result.isError
            return result.structuredContent or json.loads(result.content[0].text)


class Tests(unittest.TestCase):
    def test_interfaces(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            headers = {"Content-Type":"image/jpeg", "Origin":"http://localhost:3000"}
            response = client.post("/v1/analyze", content=preview(), headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["access-control-allow-origin"], headers["Origin"])
            self.assertEqual(response.json(), asyncio.run(mcp_prediction(preview())))
            for payload, status in [(b"not an image",422), (b"0"*(MAX_BYTES+1),413)]:
                self.assertEqual(client.post("/v1/analyze", content=payload, headers=headers).status_code, status)
            self.assertEqual(client.post("/v1/analyze", json={}).status_code, 415)

    def test_web_origins(self):
        with TestClient(app) as client:
            for origin, code in [("https://clxiu.github.io",200), ("https://example.org",400)]:
                response = client.options("/v1/analyze", headers={
                    "Origin":origin, "Access-Control-Request-Method":"POST",
                    "Access-Control-Request-Headers":"content-type"})
                self.assertEqual(response.status_code,code)

    def test_landmark_thresholds(self):
        scores = [0.0]*(len(LABELS)+1+len(LANDMARKS))
        scores[0] = 0.25
        self.assertIsNone(classify(scores)["landmark"])
        scores[len(LABELS)+1] = 0.34
        self.assertEqual(classify(scores)["landmark"]["city"], "Sydney")
        scores[len(LABELS)+3] = 0.33
        self.assertIsNone(classify(scores)["landmark"])


if __name__ == "__main__":
    unittest.main()
