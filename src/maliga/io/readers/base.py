"""xx"""

from __future__ import annotations

from abc import ABC, abstractmethod



class DocumentReader(ABC):
    """Define the interface implemented by document-source readers."""

    @abstractmethod
    async def read(self) -> list[Document]:
        """Load source documents and return LangChain documents."""