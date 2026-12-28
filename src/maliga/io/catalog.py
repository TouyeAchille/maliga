from typing import Literal
from pydantic import BaseModel
from maliga.chuncking.chunker import (
    TokenChunker, 
    CharacterChunker
    )

class ChunkingCatalog(BaseModel):
    KIND: Literal["Chunk_Catalog"] = "Chunk_Catalog"
    split_by_token: TokenChunker
    split_by_character: CharacterChunker