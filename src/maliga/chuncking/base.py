"""x"""

from __future__ import annotations


from abc import ABC, abstractmethod
from langchain_core.documents import Document



class BaseChunker(ABC):
    """"Abstract Base Class for document chunkers."""

    @abstractmethod
    def chunk(self, docs: list[Document]) -> list[Document]:
        """Split a langchain document into chunks."""
        raise NotImplementedError()