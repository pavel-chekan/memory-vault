"""Client-side query instruction templates."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QueryInstruction:
    slug: str
    text: str
    template: str = "Instruct: {instruction}\nQuery:{query}"

    def render(self, query: str) -> str:
        return self.template.format(instruction=self.text, query=query)


QUERY_INSTRUCTIONS: Mapping[str, QueryInstruction | None] = {
    "none": None,
    "qwen3-retrieval-v1": QueryInstruction(
        slug="qwen3-retrieval-v1",
        text="Given a web search query, retrieve relevant passages that answer the query",
    ),
}
