"""Tests for document readers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from maliga.io.readers import loaders
from maliga.io.readers.loaders import DoclingDocumentReader, DoclingReaderConfig


def test_reader_normalizes_source_paths_and_configures_ocr() -> None:
    """Reader stores normalized paths and explicit OCR configuration."""
    converter = Mock()

    reader = DoclingDocumentReader(
        source_paths=(Path("one.pdf"), "two.pdf"),
        config=DoclingReaderConfig(
            do_ocr=True,
            ocr_languages=("fr", "en"),
        ),
        converter=converter,
    )

    assert reader.source_paths == ("one.pdf", "two.pdf")
    assert reader.pipeline_options.do_ocr is True
    assert reader.pipeline_options.ocr_options.lang == ["fr", "en"]
    assert reader.converter is converter


def test_reader_config_rejects_empty_ocr_languages() -> None:
    """OCR configuration fails fast when no language is specified."""
    with pytest.raises(ValueError):
        DoclingReaderConfig(do_ocr=True, ocr_languages=())


@pytest.mark.parametrize("source_paths", [(), "", "   "])
def test_reader_rejects_empty_source_paths(source_paths: tuple[str, ...] | str) -> None:
    """Reader fails fast when no usable source path is provided."""
    with pytest.raises(ValueError):
        DoclingDocumentReader(
            source_paths=source_paths,
            converter=Mock(),
        )


def test_reader_returns_loaded_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reader returns documents produced by the asynchronous loader."""
    expected = [Document(page_content="content", metadata={"source": "one.pdf"})]

    class FakeDoclingLoader:
        def __init__(self, **_: object) -> None:
            pass

        async def alazy_load(self):
            for document in expected:
                yield document

    monkeypatch.setattr(loaders, "DoclingLoader", FakeDoclingLoader)
    reader = DoclingDocumentReader(
        source_paths="one.pdf",
        converter=Mock(),
    )

    assert asyncio.run(reader.read()) == expected
