"""Read-only e2e smoke against Trade's UniFi network (k-cup manifest, e2e.run).

Runs the server in process with render.yaml's API settings (cloud-ea) and
UNIFI_READ_ONLY=true, so no state-changing tool is even registered, and calls
the read-only `list_sites` tool through a FastMCP client against api.ui.com.
Exits 1 when the tool errors (a bad or missing key gives a 401).

    UNIFI_API_TYPE=cloud-ea UNIFI_READ_ONLY=true .venv/bin/python scripts/kcup_e2e_smoke.py
"""

import asyncio
import os
import sys

# Set before src.main is imported: it reads its settings at import time.
os.environ["UNIFI_API_TYPE"] = "cloud-ea"
os.environ["UNIFI_READ_ONLY"] = "true"

from fastmcp import Client  # noqa: E402

from src.main import mcp  # noqa: E402


async def main() -> int:
    async with Client(mcp) as client:
        result = await client.call_tool("list_sites", {}, raise_on_error=False)
    print(str(result.content)[:500])
    return 1 if result.is_error else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
