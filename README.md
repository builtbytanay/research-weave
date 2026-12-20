# 🔎 Research Weave

A local research assistant built with **MCP + LangGraph**, with a Streamlit interface.
Ask a question, inspect the source tools, and download a source-linked research brief.

- **Real MCP transport:** a Python subprocess exposes read-only tools over stdio.
- **Explicit LangGraph:** researcher → tools → researcher, with a six-round tool budget.
- **Live research:** search and read English Wikipedia; summarize with OpenAI.
- **Offline demo:** no API key needed; a bundled RAG fixture travels through the same MCP/graph path.
- **Report context:** topic, original demo/live mode and UTC timestamp stay with each report
  and its Markdown export, even after switching the sidebar mode.
- **Transparent:** inspect tool names and arguments, then export Markdown.

## Run locally

Install Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
cp .env.example .env
uv run streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501 and click **Generate research brief** in Offline demo mode.
For Live research, add your own `OPENAI_API_KEY` to `.env` and choose **Live research**.
The default model is `gpt-4.1-mini`; override `OPENAI_MODEL` with a tool-capable OpenAI model
available to your account. Live requests incur provider usage charges.

Example topics:

- How does retrieval-augmented generation work, and what are its limitations?
- Compare solar photovoltaic and concentrated solar power.
- Explain the history and tradeoffs of lithium-ion batteries.

Demo mode always explains RAG and labels its evidence as a fixture; it does not simulate
live research about arbitrary topics.

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI] --> G[LangGraph researcher]
    G -->|tool calls| T[ToolNode]
    T -->|MCP stdio| S[Local MCP server]
    S --> W[English Wikipedia API]
    T --> G
    G --> R[Cited Markdown brief]
```

`research_weave/agent.py` starts the MCP server using the active Python interpreter,
discovers tool schemas, and wraps each tool for the graph. No deprecated MCP adapter
package is required. The MCP session stays open for the full graph run.

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and Markdown export |
| `research_weave/agent.py` | MCP client, graph, tool budget and synthesis |
| `research_weave/server.py` | Search, article reading, offline fixture |
| `tests/test_research.py` | Real subprocess demo and mocked live-flow tests |
| `.github/workflows/ci.yml` | Lint and test checks on push/PR |

## Test

```bash
uv sync
uv run ruff check .
uv run pytest -q
```

Tests use a real MCP subprocess for discovery and the offline demo. Live graph behavior
uses a fake model, so CI requires neither a key nor Wikipedia access. Tests do not prove
that a particular provider account can access the configured model.

## Publish on GitHub

From this folder, after reviewing the files:

```bash
git init
git add .
git commit -m "Build MCP and LangGraph research assistant"
gh auth login
gh repo create research-weave --public --source=. --remote=origin --push
```

`.env`, virtual environments and Streamlit secrets are ignored. Commit `.env.example`
with empty credentials. Publishing the repository does not host the app.

## Scope and privacy

This is a single-user local starter, without authentication or persistent storage.
Bind Streamlit to localhost as shown above. A hosted multi-user deployment needs its own
authentication, quotas, and per-user isolation.

Live mode sends the topic and retrieved article text to OpenAI. Tools only contact a fixed
Wikipedia API endpoint and cannot execute shell commands or read local documents. Tool
content is treated as untrusted evidence in the model prompt. This is a mitigation, not
a guarantee against prompt injection or citation errors.

Sources are English Wikipedia background articles, not academic paper search. Articles
may be incomplete, outdated, or unavailable. Citation generation is model-driven, not
independently verified. Follow source links and check primary literature before relying
on a brief. The app does not persist reports; downloading a report saves a copy locally.
Wikipedia content remains subject to its [terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).

## References

- [LangGraph graph quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- [Official Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk)
- [MediaWiki API](https://www.mediawiki.org/wiki/API:Main_page)

## License

MIT — see [LICENSE](LICENSE). This license covers application code, not third-party source content.
