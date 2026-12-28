"""Document chunking strategies with validated configuration."""

from __future__ import annotations

from typing import Literal, Self

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from maliga.chuncking.base import BaseChunker
from maliga.commons.timers import timer


def _chunk_documents(
    docs: list[Document],
    *,
    splitter: RecursiveCharacterTextSplitter,
    chunker_name: str,
    log_context: dict[str, object],
) -> list[Document]:
    """Split documents and emit structured MLOps lifecycle logs.

    Args:
        docs: Documents to split.
        splitter: Configured LangChain text splitter.
        chunker_name: Human-readable name used by the timer and logs.
        log_context: Configuration fields to attach to structured logs.

    Returns:
        The chunks produced by the splitter.

    Raises:
        TypeError: If ``docs`` is not a list.
        Exception: Re-raises any exception raised by the splitter.
    """
    if docs is None:
        raise TypeError("docs must be a list of LangChain Document objects")

    structured_logger = logger.bind(
        chunker=chunker_name,
        **log_context,
    )

    if not docs:
        structured_logger.bind(document_count=0).warning(
            "Document chunking skipped because no documents were provided"
        )
        return []

    document_count = len(docs)
    structured_logger.bind(document_count=document_count).info(
        "Document chunking started"
    )

    try:
        with timer(name=chunker_name):
            chunks = splitter.split_documents(docs)
    except Exception:
        structured_logger.bind(document_count=document_count).exception(
            "Document chunking failed"
        )
        raise

    structured_logger.bind(
        document_count=document_count,
        chunk_count=len(chunks),
    ).info("Document chunking completed")

    return chunks


# ======================================
# Token-based chunking
# ======================================

class SplitByTokenConfig(BaseModel):
    """Configuration for token-count based document chunking.

    Args:
        KIND: Chunking strategy identifier.
        chunk_size: Maximum number of tokens per chunk.
        chunk_overlap: Number of tokens shared between adjacent chunks.
        encoding_name: Tiktoken encoding used to count tokens.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    KIND: Literal["tokens"] = "tokens"
    chunk_size: int = Field(default=1200, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    encoding_name: Literal[*tiktoken.list_encoding_names()] = "cl100k_base"

    @field_validator("encoding_name")
    @classmethod
    def validate_encoding(cls, value: str) -> str:
        """Ensure that the selected encoding can be loaded by Tiktoken.

        Args:
            value: Tiktoken encoding name.

        Returns:
            The validated encoding name.

        Raises:
            ValueError: If Tiktoken cannot load the encoding.
        """
        try:
            tiktoken.get_encoding(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported encoding: {value}") from exc

        return value

    @model_validator(mode="after")
    def validate_chunk_config(self) -> Self:
        """Ensure that overlap is smaller than chunk size.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If overlap is greater than or equal to chunk size.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size "
                "(0 <= chunk_overlap < chunk_size)"
            )

        return self


class TokenChunker(BaseChunker, SplitByTokenConfig):
    """Split documents into chunks bounded by token count.

    Args:
        KIND: Chunking strategy identifier.
        chunk_size: Maximum number of tokens per chunk.
        chunk_overlap: Number of tokens shared between adjacent chunks.
        encoding_name: Tiktoken encoding used to count tokens.
    """

    _token_splitter: RecursiveCharacterTextSplitter = PrivateAttr()

    def __init__(self, **data: object) -> None:
        """Initialize the chunker and create its configured splitter.

        Args:
            **data: Pydantic configuration values.
        """
        super().__init__(**data)
        self._token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=self.encoding_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    @property
    def token_splitter(self) -> RecursiveCharacterTextSplitter:
        """Return the configured token splitter.

        Returns:
            The LangChain token splitter.
        """
        return self._token_splitter

    def chunk(self, docs: list[Document]) -> list[Document]:
        """Split documents according to token count.

        Args:
            docs: Documents to split.

        Returns:
            Token-bounded document chunks.

        Raises:
            TypeError: If ``docs`` is not a list.
            Exception: Re-raises any exception raised by the splitter.
        """
        return _chunk_documents(
            docs,
            splitter=self.token_splitter,
            chunker_name=self.__class__.__name__,
            log_context={
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "encoding_name": self.encoding_name,
            },
        )


# ======================================
# Character-based chunking
# ======================================

class SplitByCharacterConfig(BaseModel):
    """Configuration for character-count based document chunking.

    Args:
        KIND: Chunking strategy identifier.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    KIND: Literal["character"] = "character"
    chunk_size: int = Field(default=1200, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def validate_chunk_config(self) -> Self:
        """Ensure that overlap is smaller than chunk size.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If overlap is greater than or equal to chunk size.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size "
                "(0 <= chunk_overlap < chunk_size)"
            )

        return self


class CharacterChunker(BaseChunker, SplitByCharacterConfig):
    """Split documents into chunks bounded by character count.

    Args:
        KIND: Chunking strategy identifier.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.
    """

    _character_splitter: RecursiveCharacterTextSplitter = PrivateAttr()

    def __init__(self, **data: object) -> None:
        """Initialize the chunker and create its configured splitter.

        Args:
            **data: Pydantic configuration values.
        """
        super().__init__(**data)
        self._character_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    @property
    def character_splitter(self) -> RecursiveCharacterTextSplitter:
        """Return the configured character splitter.

        Returns:
            The LangChain character splitter.
        """
        return self._character_splitter

    def chunk(self, docs: list[Document]) -> list[Document]:
        """Split documents according to character count.

        Args:
            docs: Documents to split.

        Returns:
            Character-bounded document chunks.

        Raises:
            TypeError: If ``docs`` is not a list.
            Exception: Re-raises any exception raised by the splitter.
        """
        return _chunk_documents(
            docs,
            splitter=self.character_splitter,
            chunker_name=self.__class__.__name__,
            log_context={
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            },
        )
