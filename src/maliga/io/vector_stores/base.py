"""x"""
from __future__ import annotations

from abc import ABC, abstractmethod
from langchain_core.documents import Document

class VectorDB(ABC):
    """"Abstract Base Class for VectorDB."""

    @abstractmethod
    def create_vector_db(self) -> list[Document]:
        """xx."""
        raise NotImplementedError()

    @abstractmethod
    def delete_vector_db(self, docs: list[Document]) -> list[Document]:
        """x"""
        raise NotImplementedError()


    @abstractmethod
    def add_documents(self, docs: list[Document]) -> list[Document]:
        """List of langchain Document to add to the VectorStore"""
        raise NotImplementedError()

    
    @abstractmethod
    def delete_documents(self, ids: list[Document]) -> list[Document]:
        """Add documents to the vectore stores"""
        raise NotImplementedError()