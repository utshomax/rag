"""
Configuration classes for all embedding models.
Provides type-safe, immutable configuration for each LlamaIndex embedding.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for embedding operations."""
    
    type: str  # embedding type: sentence_transformer, openai, cohere, jina, gemini, model2vec, voyage_ai, auto
    
    # Common parameters
    model_name: Optional[str] = None  # For sentence_transformer, model2vec, auto
    model: Optional[str] = None  # For API-based models
    
    # API credentials (use environment variables in production)
    api_key: Optional[str] = None
    
    # Model-specific parameters
    extra_params: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering out None values."""
        result = {"type": self.type}
        
        optional_fields = ["model_name", "model", "api_key", "extra_params"]
        
        for field in optional_fields:
            value = getattr(self, field)
            if value is not None:
                result[field] = value
                
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingConfig":
        """Create config from dictionary."""
        return cls(**data)
    
    def get_embedding_kwargs(self) -> Dict[str, Any]:
        """Get keyword arguments for embedding initialization."""
        kwargs = {}
        
        # Add type-specific parameters based on embedding type
        if self.type in ["sentence_transformer", "model2vec", "auto"]:
            # These types use 'model' parameter
            if self.model_name is not None:
                kwargs["model"] = self.model_name
        elif self.type in ["openai", "cohere", "jina", "gemini", "voyage_ai"]:
            # These types use 'model' parameter from config
            if self.model is not None:
                kwargs["model"] = self.model
        
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        
        # Add extra parameters if they exist
        if self.extra_params:
            kwargs.update(self.extra_params)
            
        return kwargs


def create_embedding_config_from_dict(config_dict: Dict[str, Any]) -> EmbeddingConfig:
    """Functional interface to create embedding config from dictionary."""
    return EmbeddingConfig.from_dict(config_dict)


# Predefined configurations for common embedding models
DEFAULT_EMBEDDING_CONFIGS = {
    "sentence_transformer_small": EmbeddingConfig(
        type="sentence_transformer",
        model_name="all-MiniLM-L6-v2"
    ),
    
    "sentence_transformer_large": EmbeddingConfig(
        type="sentence_transformer", 
        model_name="all-mpnet-base-v2"
    ),
    
    "sentence_transformer_multilingual": EmbeddingConfig(
        type="sentence_transformer",
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    ),
    
    "nomic_fast": EmbeddingConfig(
        type="nomic",
        model="nomic-embed-text-v1.5"
    ),

    "nomic_large": EmbeddingConfig(
        type="nomic",
        model="nomic-embed-text-v1.5",
        extra_params={"dimensionality": 768}
    ),
    
    "openai_small": EmbeddingConfig(
        type="openai",
        model="text-embedding-3-small"
    ),
    
    "openai_large": EmbeddingConfig(
        type="openai", 
        model="text-embedding-3-large"
    ),
    
    "cohere_multilingual": EmbeddingConfig(
        type="cohere",
        model="embed-multilingual-v3.0"
    ),
    
    "jina_base": EmbeddingConfig(
        type="jina",
        model="jina-embeddings-v2-base-en"
    ),
    
    "gemini_embedding": EmbeddingConfig(
        type="gemini",
        model="models/embedding-001"
    ),
    
    "voyage_ai_base": EmbeddingConfig(
        type="voyage_ai",
        model="voyage-3"
    ),
    
    "mixedbread_base": EmbeddingConfig(
        type="mixedbread_ai",
        model="mixedbread-ai/mxbai-embed-large-v1"
    )
}


def get_embedding_config(name: str) -> EmbeddingConfig:
    """Get a predefined embedding configuration."""
    if name not in DEFAULT_EMBEDDING_CONFIGS:
        available = ", ".join(DEFAULT_EMBEDDING_CONFIGS.keys())
        raise ValueError(f"Unknown embedding config: {name}. Available: {available}")
    return DEFAULT_EMBEDDING_CONFIGS[name]


def list_embedding_configs() -> List[str]:
    """List all available embedding configuration names."""
    return list(DEFAULT_EMBEDDING_CONFIGS.keys())