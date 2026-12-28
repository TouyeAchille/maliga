
"""Docling document readers."""

from __future__ import annotations


import hashlib
import os

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

from cloudpathlib import CloudPath

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    EasyOcrOptions,
)
from docling.datamodel.accelerator_options import (
    AcceleratorOptions,
    AcceleratorDevice,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
    ConversionResult,
)

from langchain_core.documents import Document
from loguru import logger

from maliga.commons.timers import timer
from maliga.commons.types import DatasetSourcePath
from maliga.io.readers.base import DocumentReader


@dataclass(frozen=True, slots=True)
class DoclingReaderConfig:
    """Configuration for Docling document ingestion."""

    do_ocr: bool = True
    use_gpu: bool | None = None
    confidence_threshold: float = 0.5
    ocr_languages: tuple[str, ...] = ("fr", "en")

    def __post_init__(self) -> None:
        """Validate configuration."""

        if self.do_ocr and not self.ocr_languages:
            raise ValueError(
                "ocr_languages must contain at least one language."
            )

        normalized_languages = tuple(
            language.strip().lower()
            for language in self.ocr_languages
        )

        if any(not language for language in normalized_languages):
            raise ValueError("Invalid OCR language.")

        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError(
                "confidence_threshold must be between 0 and 1."
            )

        object.__setattr__(
            self,
            "ocr_languages",
            normalized_languages,
        )


class DoclingDocumentReader(DocumentReader):
    """Read documents using Docling and EasyOCR."""

    def __init__(
        self,
        *,
        source_paths: DatasetSourcePath.Source_Path,
        config: DoclingReaderConfig | None = None,
    ) -> None:

        self.config = config or DoclingReaderConfig()

        self.source_paths = self._normalize_source_paths(
            source_paths
        )

        self.pipeline_options = PdfPipelineOptions(
            do_ocr=self.config.do_ocr,
            allow_external_plugins=True,
        )

        device = (
            AcceleratorDevice.AUTO
            if self.config.use_gpu is None
            else (
                AcceleratorDevice.CUDA
                if self.config.use_gpu
                else AcceleratorDevice.CPU
            )
        )

        self.pipeline_options.accelerator_options = (
            AcceleratorOptions(device=device)
        )

        if self.config.do_ocr:
            self.pipeline_options.ocr_options = EasyOcrOptions(
                lang=list(self.config.ocr_languages),
                confidence_threshold=(
                    self.config.confidence_threshold
                ),
            )

        self.converter = DocumentConverter(
            show_progress=True,
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=self.pipeline_options
                )
            },
        )

    def read(self) -> list[Document]:
        """Load and convert documents asynchronously."""

        log_context = {
            "source_count": len(self.source_paths),
            "ocr_enabled": self.config.do_ocr,
            "ocr_languages": self.config.ocr_languages,
            "use_gpu": self.config.use_gpu,
        }

        logger.bind(**log_context).info(
            "Starting document ingestion"
        )

        try:
            with timer(name="load documents"):
                results: Iterator[ConversionResult] = self.converter.convert_all(
                    source=list(self.source_paths)
                    )

                documents = [
                    self._to_langchain_document(result, idx)
                    for idx, result in enumerate(results)
                ]

        except Exception:
            logger.exception("Document ingestion failed")
            raise

        if not documents:
            raise RuntimeError(
                "Docling produced no documents from "
                f"{len(self.source_paths)} source(s)."
            )

        logger.bind(
            **log_context,
            document_count=len(documents),
        ).info("Document ingestion completed")

        return documents

    

    def _to_langchain_document(
        self,
        result: ConversionResult,
        idx: int,
    ) -> Document:
        """Convert Docling result into LangChain Document."""

        docling_document = result.document

        markdown = docling_document.export_to_markdown()

        origin = docling_document.origin

        source = (
            origin.uri
            if origin and origin.uri
            else self.source_paths[idx]
        )

        document_id = (
            origin.binary_hash
            if origin and origin.binary_hash
            else hashlib.sha256(
                markdown.encode("utf-8")
            ).hexdigest()
        )

        return Document(
            id=document_id,
            page_content=markdown,
            metadata={
                "source": source,
                "uri": origin.uri if origin else None,
                "filename": (
                    origin.filename
                    if origin
                    else Path(self.source_paths[idx]).name
                ),
                "format": "pdf",
                "reader": "docling",
                "ocr_enabled": self.config.do_ocr,
            },
        )

    @staticmethod
    def _normalize_source_paths(
        source_paths: DatasetSourcePath.Source_Path,
    ) -> tuple[str, ...]:

        if isinstance(
            source_paths,
            (str, Path, CloudPath),
        ):
            raw_paths = (source_paths,)
        else:
            raw_paths = tuple(source_paths)

        if not raw_paths:
            raise ValueError(
                "source_paths must contain at least one path."
            )

        normalized_paths = tuple(
            os.fspath(path)
            for path in raw_paths
        )

        if any(
            not path.strip()
            for path in normalized_paths
        ):
            raise ValueError(
                "source_paths cannot contain empty paths."
            )

        return normalized_paths
