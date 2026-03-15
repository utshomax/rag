"""
Configuration classes for all chunking strategies.
Provides type-safe, immutable configuration for each Chonkie chunker.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for chunking operations."""
    
    type: str  # chunker type: token, sentence, recursive, semantic, late, code, neural, slumber
    chunk_size: int = 2048
    
    # Token chunker specific
    chunk_overlap: Optional[int] = None
    
    # Semantic & Late chunker specific  
    embedding_model: Optional[str] = None
    threshold: Optional[float] = None
    
    # Recursive & Late chunker specific
    rules: Optional[Any] = None
    
    # Code chunker specific
    language: Optional[str] = None
    
    # Neural chunker specific
    model_name: Optional[str] = None
    
    # Slumber chunker specific (LLM-based)
    llm_model: Optional[str] = None
    
    # Additional parameters for any chunker
    extra_params: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering out None values."""
        result = {"type": self.type, "chunk_size": self.chunk_size}
        
        optional_fields = [
            "chunk_overlap", "embedding_model", "threshold", "rules", 
            "language", "model_name", "llm_model", "extra_params"
        ]
        
        for field in optional_fields:
            value = getattr(self, field)
            if value is not None:
                result[field] = value
                
        return result
    
    @classmethod 
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkingConfig":
        """Create config from dictionary."""
        return cls(**data)
    
    def get_chunker_kwargs(self) -> Dict[str, Any]:
        """Get keyword arguments for chunker initialization, filtered for the specific chunker type."""
        kwargs = {"chunk_size": self.chunk_size}
        
        # Add type-specific parameters based on chunker type
        if self.type == "token" and self.chunk_overlap is not None:
            kwargs["chunk_overlap"] = self.chunk_overlap
        elif self.type in ["semantic", "late"] and self.embedding_model is not None:
            kwargs["embedding_model"] = self.embedding_model
        elif self.type == "semantic" and self.threshold is not None:
            kwargs["threshold"] = self.threshold
        elif self.type in ["recursive", "late"] and self.rules is not None:
            kwargs["rules"] = self.rules
        elif self.type == "code" and self.language is not None:
            kwargs["language"] = self.language
        elif self.type == "neural" and self.model_name is not None:
            kwargs["model_name"] = self.model_name
        elif self.type == "slumber" and self.llm_model is not None:
            kwargs["llm_model"] = self.llm_model
        
        # Add extra parameters if they exist, but filter out metadata
        if self.extra_params:
            for key, value in self.extra_params.items():
                if key not in ["description"]:  # Filter out metadata
                    kwargs[key] = value
            
        return kwargs


def create_chunking_config_from_dict(config_dict: Dict[str, Any]) -> ChunkingConfig:
    """Functional interface to create chunking config from dictionary."""
    return ChunkingConfig.from_dict(config_dict)


# Predefined configurations for common use cases
DEFAULT_CONFIGS = {
    "token_default": ChunkingConfig(type="token", chunk_size=2048, chunk_overlap=100),
    "sentence_default": ChunkingConfig(type="sentence", chunk_size=2048),
    "recursive_default": ChunkingConfig(type="recursive", chunk_size=2048),
    "semantic_default": ChunkingConfig(
        type="semantic", 
        chunk_size=2048,
        embedding_model="minishlab/potion-base-8M",
        threshold=0.5
    ),
    "late_default": ChunkingConfig(
        type="late",
        chunk_size=2048, 
        embedding_model="all-MiniLM-L6-v2"
    ),
    "code_python": ChunkingConfig(type="code", chunk_size=2048, language="python"),
    "neural_default": ChunkingConfig(type="neural", chunk_size=2048),
    "slumber_default": ChunkingConfig(type="slumber", chunk_size=2048),
}