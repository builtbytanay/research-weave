import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from research_weave import server
from research_weave.agent import build_graph, connect_tools, research


async def test_real_mcp_demo():
    result = await research("Explain RAG", demo=True)
    assert result["trace"] == [{"tool": "demo_source", "arguments": {}}]
    assert "not a live lookup" in result["report"]
    assert "https://en.wikipedia.org/wiki/" in result["report"]


async def test_tool_discovery():
    async with connect_tools() as tools:
        assert {t.name for t in tools} == {"search_sources", "read_source", "demo_source"}


async def test_live_graph_with_fake_model():
    class FakeModel:
        def bind_tools(self, tools):
            assert "demo_source" not in [t.name for t in tools]
            return self

        async def ainvoke(self, messages):
            if messages[-1].type == "human":
                return AIMessage(content="", tool_calls=[
                    {"name": "search_sources", "args": {"query": "solar"}, "id": "s1"}])
            return AIMessage(content="A cited research brief")

    async def search(query: str):
        return json.dumps({"title": query, "url": "https://en.wikipedia.org/wiki/Solar"})

    tool = StructuredTool.from_function(coroutine=search, name="search_sources",
                                       description="Search")
    result = await build_graph([tool], model=FakeModel()).ainvoke(
        {"messages": [("human", "solar")], "rounds": 0})
    assert result["rounds"] == 2
    assert result["messages"][-1].content == "A cited research brief"


async def test_search_mapping_and_bounds(monkeypatch):
    async def fake(params):
        assert params["srlimit"] == 8
        return {"query": {"search": [{"title": "Solar energy"}]}}
    monkeypatch.setattr(server, "wikipedia", fake)
    result = json.loads(await server.search_sources("solar", limit=100))
    assert result[0]["url"] == "https://en.wikipedia.org/wiki/Solar_energy"


async def test_validation():
    with pytest.raises(ValueError):
        await research(" ", demo=True)
    with pytest.raises(ValueError):
        await server.search_sources("")


async def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        await research("solar")


async def test_tool_budget_forces_synthesis():
    class LoopModel:
        def bind_tools(self, tools):
            class Bound:
                async def ainvoke(self, messages):
                    return AIMessage(content="", tool_calls=[
                        {"name": "search_sources", "args": {"query": "solar"},
                         "id": f"call-{len(messages)}"}])
            return Bound()

        async def ainvoke(self, messages):
            return AIMessage(content="Budget reached; evidence remains limited.")

    async def search(query: str):
        return "No results"

    tool = StructuredTool.from_function(coroutine=search, name="search_sources",
                                       description="Search")
    result = await build_graph([tool], model=LoopModel()).ainvoke(
        {"messages": [("human", "solar")], "rounds": 0}, {"recursion_limit": 18})
    assert result["rounds"] == 7
    assert "Budget reached" in result["messages"][-1].content


def test_streamlit_demo():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Generate research brief").click().run(timeout=30)
    assert not app.exception
    assert "result" in app.session_state
    assert "not a live lookup" in app.session_state["result"]["report"]


async def test_export_preserves_original_run_context():
    from datetime import datetime

    from research_weave.export import export_markdown

    result = await research("An unrelated topic", demo=True)
    assert result["topic"] == "What is retrieval-augmented generation?"
    assert datetime.fromisoformat(result["created_at"]).utcoffset().total_seconds() == 0
    markdown = export_markdown(result)
    assert "Mode: Offline demo" in markdown
    assert result["topic"] in markdown
    assert result["created_at"] in markdown
    assert result["report"] in markdown
