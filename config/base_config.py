"""
Base configuration classes for the RAG system.
Provides immutable, type-safe configuration objects.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from .chunking_configs import ChunkingConfig
from .embedding_configs import EmbeddingConfig
from .vector_store_configs import VectorStoreConfig
from .visualization_config import VisualizationConfig


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration for a complete RAG experiment."""
    
    name: str
    description: str
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    
    # Visualization configuration
    visualization: Optional[VisualizationConfig] = None
    
    # Future: Add retrieval, LLM configs
    # retrieval: RetrievalConfig
    # llm: Optional[LLMConfig] = None
    
    experiment_params: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        result = {
            "name": self.name,
            "description": self.description,
            "chunking": self.chunking.to_dict(),
            "embedding": self.embedding.to_dict(),
            "vector_store": self.vector_store.to_dict()
        }
        if self.visualization:
            result["visualization"] = self.visualization.to_dict()
        if self.experiment_params:
            result["experiment_params"] = self.experiment_params
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Create config from dictionary."""
        visualization = None
        if "visualization" in data:
            visualization = VisualizationConfig.from_dict(data["visualization"])
        
        return cls(
            name=data["name"],
            description=data["description"],
            chunking=ChunkingConfig.from_dict(data["chunking"]),
            embedding=EmbeddingConfig.from_dict(data["embedding"]),
            vector_store=VectorStoreConfig.from_dict(data["vector_store"]),
            visualization=visualization,
            experiment_params=data.get("experiment_params")
        )