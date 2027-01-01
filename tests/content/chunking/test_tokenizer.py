import pytest

from memory_vault.content.chunking import Tokenizer, WhitespaceTokenizer
from memory_vault.content.chunking.types import TokenSpan


def test_whitespace_tokenizer_protocol_metadata_and_spans() -> None:
    tokenizer = WhitespaceTokenizer()

    assert isinstance(tokenizer, Tokenizer)
    assert tokenizer.name == "whitespace"
    assert tokenizer.version == 1
    text = "  Hello\tworld\nПривет  мир  "
    spans = tokenizer.token_spans(text)

    assert spans == (
        TokenSpan(2, 7),
        TokenSpan(8, 13),
        TokenSpan(14, 20),
        TokenSpan(22, 25),
    )
    assert [text[span.start : span.end] for span in spans] == [
        "Hello",
        "world",
        "Привет",
        "мир",
    ]
    assert tokenizer.count(text) == len(spans) == 4
    assert spans == tuple(sorted(spans, key=lambda span: span.start))
    for previous, current in zip(spans, spans[1:], strict=False):
        assert previous.end <= current.start


@pytest.mark.parametrize("text", ["", "   ", "\t\n\r", "\u00a0\u00a0"])
def test_whitespace_tokenizer_empty_or_whitespace_only(text: str) -> None:
    tokenizer = WhitespaceTokenizer()

    assert tokenizer.token_spans(text) == ()
    assert tokenizer.count(text) == 0


def test_whitespace_tokenizer_single_character_and_punctuation() -> None:
    tokenizer = WhitespaceTokenizer()

    assert tokenizer.token_spans("x") == (TokenSpan(0, 1),)
    assert tokenizer.count("x") == 1
    assert tokenizer.token_spans("a.b,c!") == (TokenSpan(0, 6),)
    assert tokenizer.count("a.b,c!") == 1
