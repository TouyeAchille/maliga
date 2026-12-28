"""xx"""

from __future__ import annotations

from abc import ABC, abstractmethod
from langchain_core.documents import Document


class DocumentReader(ABC):
    """Define the interface implemented by document-source readers."""

    @abstractmethod
    def read(self) -> list[Document]:
        """Load source documents and return list of LangChain documents."""