"""Portable report exports with the context of the original research run."""


def export_markdown(result: dict) -> str:
    # Keep a multiline topic together as a Markdown block quote.
    topic = "\n".join("> " + line for line in result["topic"].splitlines())
    return ("# Research Weave brief\n\n"
            f"Topic:\n\n{topic}\n\n"
            f"Mode: {result['mode']}\n\n"
            f"Created (UTC): {result['created_at']}\n\n---\n\n"
            f"{result['report']}\n")
