from qdrant_client.models import Distance, VectorParams, SparseVectorParams
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from maliga.io.vector_stores.base import VectorDB



class VectorDBConfig(BaseModel):
    KIND: Literal['Vector_Store']='Vector_Store'
    url: str 
    collection_name: str = Field(default="legal_knowledge_base", description="dd")
    vector_size: int = Field(default=1536, description="embedding size")
    embedding_model : str =  Field(default="openai-text-embedding-3-small", description="embedding model from mlflow gateway")
    distance: Distance = Distance.COSINE
    model_config = ConfigDict(extra="forbid", 
                              validate_assignment=True,
                              arbitrary_types_allowed=True
                              )


class QdrantVectorDB(VectorDB, VectorDBConfig):
    """x"""

    def __init__(self):
        """x"""
        super().__init__()
        self.client = QdrantClient(url=self.url)

        self.embedding=OpenAIEmbeddings(
            model=self.embedding_model,
            base_url="http://localhost:5050/gateway/openai/v1",
            #api_key=
                 )
    

    def create_vector_db(self) -> QdrantVectorStore:
        """x"""

        if not self.client.collection_exists(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.embedding_model: VectorParams(
                        size=self.vector_size, 
                        distance=self.distance
                        ),
                    # self.bm25:SparseVectorParams()
                        }
                        )
            
        vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            vector_name=self.embedding_model,
            embedding=self.embedding,
)
        return vector_store

    def delete_vector_db(self) -> None:
        """x
        """
        if self.client.collection_exists(collection_name=self.collection_name):
            self.client.delete_collection(collection_name=self.collection_name)
    
        return 
     
    def add_documents(self, docs: list[Document]) -> QdrantVectorStore:
        """x"""

        vector_store = self.create_vector_db()

        vector_store.add_documents(documents=docs)

        return 

