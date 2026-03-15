"""
Configuration classes for all vector stores.
Provides type-safe, immutable configuration for each Chonkie handshake.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List


@dataclass(frozen=True)
class VectorStoreConfig:
    """Configuration for vector store operations."""
    
    type: str  # vector store type: chroma, qdrant, pgvector, pinecone, weaviate, mongodb, turbopuffer
    
    # Common parameters
    collection_name: Optional[str] = None
    index_name: Optional[str] = None
    embedding_model: str = "minishlab/potion-retrieval-32M"
    
    # Connection parameters
    host: Optional[str] = None
    port: Optional[int] = None
    url: Optional[str] = None
    
    # Database-specific parameters  
    database: Optional[str] = None
    user: Optional[str] = None
    password: Optional[str] = None
    connection_string: Optional[str] = None
    
    # File-based parameters
    persist_directory: Optional[str] = None
    
    # API credentials
    api_key: Optional[str] = None
    namespace: Optional[str] = None
    
    # Additional parameters
    extra_params: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering out None values."""
        result = {"type": self.type, "embedding_model": self.embedding_model}
        
        optional_fields = [
            "collection_name", "index_name", "host", "port", "url", "database",
            "user", "password", "connection_string", "persist_directory", 
            "api_key", "namespace", "extra_params"
        ]
        
        for field in optional_fields:
            value = getattr(self, field)
            if value is not None:
                result[field] = value
                
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorStoreConfig":
        """Create config from dictionary."""
        return cls(**data)
    
    def get_store_kwargs(self) -> Dict[str, Any]:
        """Get keyword arguments for vector store initialization."""
        kwargs = {"embedding_model": self.embedding_model}
        
        # Add type-specific parameters based on vector store type
        if self.type == "chroma":
            if self.collection_name:
                kwargs["collection_name"] = self.collection_name
            if self.persist_directory:
                kwargs["persist_directory"] = self.persist_directory
        
        elif self.type == "qdrant":
            if self.collection_name:
                kwargs["collection_name"] = self.collection_name
            if self.url:
                kwargs["url"] = self.url
        
        elif self.type == "pgvector":
            if self.collection_name:
                kwargs["collection_name"] = self.collection_name
            if self.host:
                kwargs["host"] = self.host
            if self.port:
                kwargs["port"] = self.port
            if self.database:
                kwargs["database"] = self.database
            if self.user:
                kwargs["user"] = self.user
            if self.password:
                kwargs["password"] = self.password
        
        elif self.type == "pinecone":
            if self.index_name:
                kwargs["index_name"] = self.index_name
            if self.api_key:
                kwargs["api_key"] = self.api_key
        
        elif self.type == "weaviate":
            if self.url:
                kwargs["url"] = self.url
        
        elif self.type == "mongodb":
            if self.connection_string:
                kwargs["connection_string"] = self.connection_string
            if self.database:
                kwargs["database_name"] = self.database
        
        elif self.type == "turbopuffer":
            if self.namespace:
                kwargs["namespace"] = self.namespace
            if self.api_key:
                kwargs["api_key"] = self.api_key
        
        # Add extra parameters if they exist
        if self.extra_params:
            for key, value in self.extra_params.items():
                if key not in ["description"]:  # Filter out metadata
                    kwargs[key] = value
            
        return kwargs


def create_vector_store_config_from_dict(config_dict: Dict[str, Any]) -> VectorStoreConfig:
    """Functional interface to create vector store config from dictionary."""
    return VectorStoreConfig.from_dict(config_dict)


# Predefined configurations for common vector stores
DEFAULT_VECTOR_STORE_CONFIGS = {
    "chroma_local": VectorStoreConfig(
        type="chroma",
        collection_name="rag_chunks",
        persist_directory="./chroma_db",
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "chroma_memory": VectorStoreConfig(
        type="chroma",
        collection_name="rag_chunks",
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "qdrant_local": VectorStoreConfig(
        type="qdrant",
        collection_name="rag_chunks",
        url="http://localhost:6333",
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "pgvector_local": VectorStoreConfig(
        type="pgvector",
        collection_name="rag_chunks",
        host="localhost",
        port=5432,
        database="rag_db",
        user="postgres",
        password="postgres",  # Use environment variable in production
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "pinecone_cloud": VectorStoreConfig(
        type="pinecone",
        index_name="rag-chunks",
        embedding_model="minishlab/potion-retrieval-32M"
        # api_key should be set via environment variable
    ),
    
    "weaviate_local": VectorStoreConfig(
        type="weaviate",
        url="http://localhost:8080",
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "mongodb_local": VectorStoreConfig(
        type="mongodb",
        connection_string="mongodb://localhost:27017",
        database="rag_db",
        embedding_model="minishlab/potion-retrieval-32M"
    ),
    
    "turbopuffer_cloud": VectorStoreConfig(
        type="turbopuffer",
        namespace="rag-chunks",
        embedding_model="minishlab/potion-retrieval-32M"
        # api_key should be set via environment variable
    )
}


def get_vector_store_config(name: str) -> VectorStoreConfig:
    """Get a predefined vector store configuration."""
    if name not in DEFAULT_VECTOR_STORE_CONFIGS:
        available = ", ".join(DEFAULT_VECTOR_STORE_CONFIGS.keys())
        raise ValueError(f"Unknown vector store config: {name}. Available: {available}")
    return DEFAULT_VECTOR_STORE_CONFIGS[name]


def list_vector_store_configs() -> List[str]:
    """List all available vector store configuration names.""" 
    return list(DEFAULT_VECTOR_STORE_CONFIGS.keys())