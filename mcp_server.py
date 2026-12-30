import base64
from mcp.server.fastmcp import FastMCP
from engine import MAX_BYTES, analyze

mcp = FastMCP("TravelVision AI")


@mcp.tool()
def analyze_travel_photo(image_base64: str) -> dict:
    """Suggest editable tags and a possible landmark for a base64 JPEG, PNG or WebP (2 MiB max)."""
    if len(image_base64) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Photo exceeds 2 MiB")
    return analyze(base64.b64decode(image_base64, validate=True))


if __name__ == "__main__":
    mcp.run(transport="stdio")
