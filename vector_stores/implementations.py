"""
Implementation of all LlamaIndex vector stores with unified functional interface.
Each wrapper provides a consistent API while leveraging specific vector store capabilities.
"""

from typing import Dict, Any, List, Optional

import qdrant_client
from llama_index.vector_stores.qdrant import QdrantVectorStore

import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore

import weaviate
from llama_index.vector_stores.weaviate import WeaviateVectorStore

from llama_index.core import StorageContext
from .base import BaseVectorStoreWrapper, VectorStoreFactory


class QdrantVectorStoreWrapper(BaseVectorStoreWrapper):
    """Wrapper for LlamaIndex's QdrantVectorStore - Qdrant vector database."""

    def __init__(self, collection_name: str = "llamaindex_docs",
                 url: Optional[str] = None, host: Optional[str] = None, port: Optional[int] = None,
                 api_key: Optional[str] = None, path: Optional[str] = None, **kwargs):

        self.collection_name = collection_name
        self.url = url
        self.host = host
        self.port = port
        self.api_key = api_key
        self.path = path

        # Initialize Qdrant client
        if path:
            self.client = qdrant_client.QdrantClient(path=path)
        elif url:
            self.client = qdrant_client.QdrantClient(url=url, api_key=api_key)
        elif host and port:
            self.client = qdrant_client.QdrantClient(host=host, port=port, api_key=api_key)
        else:
            # In-memory for testing
            self.client = qdrant_client.QdrantClient(location=":memory:")

        # Initialize LlamaIndex vector store
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            **kwargs
        )

    def create_store_context(self, **kwargs) -> StorageContext:
        """Create StorageContext with Qdrant vector store."""
        return StorageContext.from_defaults(vector_store=self.vector_store, **kwargs)

    def get_vector_store_info(self) -> Dict[str, Any]:
        """Get Qdrant vector store information."""
        return {
            "type": "qdrant",
            "collection_name": self.collection_name,
            "url": self.url,
            "host": self.host,
            "port": self.port,
            "path": self.path,
            "has_api_key": self.api_key is not None
        }


class ChromaVectorStoreWrapper(BaseVectorStoreWrapper):
    """Wrapper for LlamaIndex's ChromaVectorStore - ChromaDB vector database."""

    def __init__(self, collection_name: str = "llamaindex_docs",
                 host: Optional[str] = None, port: Optional[int] = None,
                 path: Optional[str] = None, **kwargs):

        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.path = path

        # Initialize ChromaDB client
        if host and port:
            self.client = chromadb.HttpClient(host=host, port=port)
        elif path:
            self.client = chromadb.PersistentClient(path=path)
        else:
            # In-memory for testing
            self.client = chromadb.EphemeralClient()

        # Get or create collection
        try:
            self.collection = self.client.get_or_create_collection(name=collection_name)
        except Exception:
            # Fallback to create new collection
            self.collection = self.client.create_collection(name=collection_name)

        # Initialize LlamaIndex vector store
        self.vector_store = ChromaVectorStore(chroma_collection=self.collection)

    def create_store_context(self, **kwargs) -> StorageContext:
        """Create StorageContext with Chroma vector store."""
        return StorageContext.from_defaults(vector_store=self.vector_store, **kwargs)

    def get_vector_store_info(self) -> Dict[str, Any]:
        """Get ChromaDB vector store information."""
        return {
            "type": "chroma",
            "collection_name": self.collection_name,
            "host": self.host,
            "port": self.port,
            "path": self.path
        }


class WeaviateVectorStoreWrapper(BaseVectorStoreWrapper):
    """Wrapper for LlamaIndex's WeaviateVectorStore - Weaviate vector database."""

    def __init__(self, index_name: str = "LlamaIndex",
                 url: Optional[str] = None, api_key: Optional[str] = None,
                 username: Optional[str] = None, password: Optional[str] = None, **kwargs):

        self.index_name = index_name
        self.url = url
        self.api_key = api_key
        self.username = username
        self.password = password

        # Initialize Weaviate client (v4)
        if url:
            if api_key:
                self.client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=url,
                    auth_credentials=weaviate.auth.AuthApiKey(api_key)
                )
            elif username and password:
                # For Weaviate Cloud with username/password
                self.client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=url,
                    auth_credentials=weaviate.auth.AuthClientPassword(username, password)
                )
            else:
                # For custom Weaviate instance without auth
                self.client = weaviate.connect_to_custom(
                    http_host=url.split("://")[1].split(":")[0] if "://" in url else url,
                    http_port=int(url.split(":")[-1]) if ":" in url and not url.startswith("http") else 8080,
                    http_secure=url.startswith("https://") if url.startswith("http") else False
                )
        else:
            # Local instance
            self.client = weaviate.connect_to_local()

        # Initialize LlamaIndex vector store
        self.vector_store = WeaviateVectorStore(
            weaviate_client=self.client,
            index_name=index_name,
            **kwargs
        )

    def create_store_context(self, **kwargs) -> StorageContext:
        """Create StorageContext with Weaviate vector store."""
        return StorageContext.from_defaults(vector_store=self.vector_store, **kwargs)

    def get_vector_store_info(self) -> Dict[str, Any]:
        """Get Weaviate vector store information."""
        return {
            "type": "weaviate",
            "index_name": self.index_name,
            "url": self.url,
            "has_api_key": self.api_key is not None,
            "has_credentials": (self.username is not None and self.password is not None)
        }


# Register all vector stores with the factory
VectorStoreFactory.register("qdrant", QdrantVectorStoreWrapper)
VectorStoreFactory.register("chroma", ChromaVectorStoreWrapper)
VectorStoreFactory.register("weaviate", WeaviateVectorStoreWrapper)
