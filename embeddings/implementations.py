"""
Implementation of all LlamaIndex embeddings with unified functional interface.
Each wrapper provides a consistent API while leveraging LlamaIndex's capabilities.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.embeddings.jinaai import JinaEmbedding
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.embeddings.nomic import NomicEmbedding
from llama_index.embeddings.voyageai import VoyageEmbedding
from llama_index.embeddings.mixedbreadai import MixedbreadAIEmbedding

from .base import BaseEmbeddingWrapper, EmbeddingResult, EmbeddingFactory



class SentenceTransformerEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's HuggingFaceEmbedding - HuggingFace sentence transformers."""

    def __init__(self, model: str = "BAAI/bge-small-en", **kwargs):
        self.model = model
        self.embedding = HuggingFaceEmbedding(model_name=model, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "sentence_transformer",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "sentence_transformer",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "sentence_transformer",
            "model": self.model,
            "dimension": self.dimension
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class OpenAIEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's OpenAIEmbedding - OpenAI API embeddings."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = OpenAIEmbedding(model=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "openai",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "openai",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "openai",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class CohereEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's CohereEmbedding - Cohere API embeddings."""

    def __init__(self, model: str = "embed-english-v3.0", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = CohereEmbedding(model_name=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "cohere",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "cohere",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "cohere",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class JinaEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's JinaEmbedding - Jina AI embeddings."""

    def __init__(self, model: str = "jina-embeddings-v2-base-en", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = JinaEmbedding(model_name=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "jina",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "jina",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "jina",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class GeminiEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's GoogleGenAIEmbedding - Google Gemini embeddings."""

    def __init__(self, model: str = "models/text-embedding-004", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = GoogleGenAIEmbedding(model_name=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "gemini",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "gemini",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "gemini",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class NomicEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's NomicEmbedding - Fast and efficient embeddings."""

    def __init__(self, model: str = "nomic-embed-text-v1.5", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = NomicEmbedding(model_name=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "nomic",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "nomic",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "nomic",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class VoyageAIEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's VoyageEmbedding - Voyage AI embeddings."""

    def __init__(self, model: str = "voyage-3", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = VoyageEmbedding(model_name=model, voyage_api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "voyage_ai",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "voyage_ai",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "voyage_ai",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


class MixedbreadAIEmbeddingWrapper(BaseEmbeddingWrapper):
    """Wrapper for LlamaIndex's MixedbreadAIEmbedding - High-performance embeddings with Matryoshka support."""

    def __init__(self, model: str = "mixedbread-ai/mxbai-embed-large-v1", api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.embedding = MixedbreadAIEmbedding(model_name=model, api_key=api_key, **kwargs)

    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        embedding = self.embedding.get_text_embedding(text)
        metadata = {
            "embedding_type": "mixedbread_ai",
            "model": self.model,
            "dimension": len(embedding),
            "text_length": len(text)
        }
        return EmbeddingResult(embeddings=embedding, metadata=metadata)

    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        embeddings = self.embedding.get_text_embedding_batch(texts)
        metadata = {
            "embedding_type": "mixedbread_ai",
            "model": self.model,
            "dimension": len(embeddings[0]) if len(embeddings) > 0 else 0,
            "batch_size": len(texts),
            "text_lengths": [len(text) for text in texts]
        }
        return EmbeddingResult(embeddings=embeddings, metadata=metadata)

    def get_embedding_info(self) -> Dict[str, Any]:
        return {
            "type": "mixedbread_ai",
            "model": self.model,
            "dimension": self.dimension,
            "requires_api_key": True
        }

    @property
    def dimension(self) -> int:
        return len(self.embedding.get_text_embedding("test"))


# Register all embeddings with the factory
EmbeddingFactory.register("sentence_transformer", SentenceTransformerEmbeddingWrapper)
EmbeddingFactory.register("openai", OpenAIEmbeddingWrapper)
EmbeddingFactory.register("cohere", CohereEmbeddingWrapper)
EmbeddingFactory.register("jina", JinaEmbeddingWrapper)
EmbeddingFactory.register("gemini", GeminiEmbeddingWrapper)
EmbeddingFactory.register("nomic", NomicEmbeddingWrapper)
EmbeddingFactory.register("voyage_ai", VoyageAIEmbeddingWrapper)
EmbeddingFactory.register("mixedbread_ai", MixedbreadAIEmbeddingWrapper)