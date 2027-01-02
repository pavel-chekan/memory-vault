from memory_vault.content.embeddings import QUERY_INSTRUCTIONS, QueryInstruction


def test_instruction_registry_contains_none_and_qwen() -> None:
    assert QUERY_INSTRUCTIONS["none"] is None
    qwen = QUERY_INSTRUCTIONS["qwen3-retrieval-v1"]
    assert isinstance(qwen, QueryInstruction)
    assert qwen.slug == "qwen3-retrieval-v1"
    assert qwen.text == (
        "Given a web search query, retrieve relevant passages that answer the query"
    )


def test_instruction_render_exact_format() -> None:
    qwen = QUERY_INSTRUCTIONS["qwen3-retrieval-v1"]
    assert qwen is not None
    rendered = qwen.render("what is memory?")
    assert rendered == (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
        "Query:what is memory?"
    )
    assert "Query: what" not in rendered


def test_custom_template_render() -> None:
    instruction = QueryInstruction(slug="custom", text="do it", template="{instruction}|{query}")
    assert instruction.render("q") == "do it|q"
