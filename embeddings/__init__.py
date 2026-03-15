"""
Embeddings module for RAG system.
Provides functional interfaces to all LlamaIndex embeddings with unified API.
"""

from .base import (
    BaseEmbeddingWrapper, 
    EmbeddingFactory, 
    create_embedding_from_config,
    embed_text_functional,
    embed_texts_functional
)
from .implementations import (
    SentenceTransformerEmbeddingWrapper,
    OpenAIEmbeddingWrapper,
    CohereEmbeddingWrapper,
    JinaEmbeddingWrapper,
    GeminiEmbeddingWrapper,
    NomicEmbeddingWrapper,
    VoyageAIEmbeddingWrapper,
    MixedbreadAIEmbeddingWrapper
)

__all__ = [
    "BaseEmbeddingWrapper",
    "EmbeddingFactory",
    "create_embedding_from_config",
    "embed_text_functional",
    "embed_texts_functional",
    "SentenceTransformerEmbeddingWrapper",
    "OpenAIEmbeddingWrapper",
    "CohereEmbeddingWrapper",
    "JinaEmbeddingWrapper",
    "GeminiEmbeddingWrapper",
    "NomicEmbeddingWrapper",
    "VoyageAIEmbeddingWrapper",
    "MixedbreadAIEmbeddingWrapper"
]