"""Read-only Wikipedia MCP server. stdout is reserved for the MCP protocol."""
import json
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Research Weave")
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "ResearchWeave/0.1 (educational local research assistant)"}


async def wikipedia(params: dict) -> dict:
    async with httpx.AsyncClient(timeout=20, headers=HEADERS) as client:
        response = await client.get(API, params={"format": "json", **params})
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise ValueError("Wikipedia rejected the request; try a more specific query.")
        return data


@mcp.tool()
async def search_sources(query: str, limit: int = 5) -> str:
    """Search English Wikipedia for research sources; returns titles and canonical URLs."""
    query = query.strip()
    if not query or len(query) > 300:
        raise ValueError("Query must contain 1–300 characters.")
    data = await wikipedia({"action": "query", "list": "search", "srsearch": query,
                            "srlimit": max(1, min(limit, 8)), "srprop": ""})
    return json.dumps([{"title": item["title"],
                        "url": "https://en.wikipedia.org/wiki/" + quote(
                            item["title"].replace(" ", "_"), safe="")}
                       for item in data["query"]["search"]])


@mcp.tool()
async def read_source(title: str) -> str:
    """Read a Wikipedia article by its exact title. Returns bounded plaintext and source URL."""
    if not title.strip() or len(title) > 300:
        raise ValueError("Title must contain 1–300 characters.")
    data = await wikipedia({"action": "query", "prop": "extracts|info", "titles": title,
                            "explaintext": 1, "exchars": 9000, "inprop": "url", "redirects": 1})
    pages = list(data["query"]["pages"].values())
    page = pages[0]
    if "missing" in page:
        return json.dumps({"error": "Article not found. Search for the exact title first."})
    return json.dumps({"title": page["title"], "url": page["fullurl"],
                       "text": page.get("extract", "")[:9000]})


@mcp.tool()
def demo_source() -> str:
    """Return an offline illustrative research fixture about retrieval-augmented generation."""
    return json.dumps({"title": "Retrieval-augmented generation (demo fixture)",
                       "url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                       "text": "RAG retrieves external documents before generating an answer. "
                               "Its quality depends on retrieval relevance and source quality. "
                               "Retrieved text can be outdated or contain untrusted instructions.",
                       "demo": True})


if __name__ == "__main__":
    mcp.run(transport="stdio")
