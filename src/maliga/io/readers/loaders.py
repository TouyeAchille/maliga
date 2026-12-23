"""Document readers."""

from __future__ import annotations

from collections.abc import Iterable

from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_docling.loader import DoclingLoader, ExportType
from loguru import logger

from maliga.commons.timers import timer
from maliga.io.readers.base import DocumentReader

class DoclingDocumentReader(DocumentReader):
    """Read one or more source files and export them as Markdown documents."""

    def __init__(self, *, source_paths: str | Iterable[str]) -> None:
        """Create a Docling-backed document reader.

        Args:
            source_paths: A path or iterable of paths to read.
        """
        self.converter = DocumentConverter()
        self.source_paths = (
            (source_paths,) if isinstance(source_paths, str) else tuple(source_paths)
        )
        self.export_type = ExportType.MARKDOWN

    @timer(name="load documents")
    async def read(self) -> list[Document]:
        """Load documents asynchronously from the configured source.

        Returns:
            The documents produced by Docling, represented as LangChain
            ``Document`` instances.
        """
        logger.info(
            "Starting document ingestion from {} source(s) with {} export",
            len(self.source_paths),
            self.export_type.value,
        )
        logger.debug("Document ingestion sources: {}", self.source_paths)
        loader = DoclingLoader(
            file_path=self.source_paths,
            export_type=self.export_type,
            converter=self.converter,
        )
        documents = [document async for document in loader.alazy_load()]
        logger.info(
            "Loaded {} document(s) from {} source(s)",
            len(documents),
            len(self.source_paths),
        )
        return documents