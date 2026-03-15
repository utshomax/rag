"""
Complete RAG pipeline configurations combining chunking, embedding, and vector storage.
Provides predefined configurations for common RAG use cases.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from .chunking_configs import ChunkingConfig
from .embedding_configs import EmbeddingConfig
from .vector_store_configs import VectorStoreConfig
from .visualization_config import VisualizationConfig


@dataclass(frozen=True)
class RAGConfig:
    """Complete RAG pipeline configuration."""
    
    name: str
    description: str
    
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    
    # Optional configurations
    visualization: Optional[VisualizationConfig] = None
    
    # Experiment parameters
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
    def from_dict(cls, data: Dict[str, Any]) -> "RAGConfig":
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
    
    def get_pipeline_config(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration dict for RAGPipeline initialization."""
        return {
            "chunker": self.chunking.to_dict(),
            "embedding": self.embedding.to_dict(),
            "vector_store": self.vector_store.to_dict()
        }


# Predefined RAG configurations for common use cases
RAG_PRESETS = {
    "local_development": RAGConfig(
        name="Local Development Setup",
        description="Fast local setup with minimal dependencies",
        chunking=ChunkingConfig(type="token", chunk_size=1024, chunk_overlap=100),
        embedding=EmbeddingConfig(type="sentence_transformer", model_name="all-MiniLM-L6-v2"),
        vector_store=VectorStoreConfig(type="chroma", collection_name="dev_chunks"),
        experiment_params={"environment": "development"}
    ),
    
    "production_ready": RAGConfig(
        name="Production Ready Configuration",
        description="High-performance setup for production use",
        chunking=ChunkingConfig(type="recursive", chunk_size=2048),
        embedding=EmbeddingConfig(type="sentence_transformer", model_name="all-mpnet-base-v2"),
        vector_store=VectorStoreConfig(
            type="pgvector",
            collection_name="prod_chunks",
            host="localhost",
            database="production_rag"
        ),
        experiment_params={"environment": "production"}
    ),
    
    "research_setup": RAGConfig(
        name="Research and Experimentation",
        description="Comprehensive setup for research with full visualization",
        chunking=ChunkingConfig(type="semantic", chunk_size=1536, 
                              embedding_model="sentence-transformers/all-MiniLM-L12-v2", threshold=0.7),
        embedding=EmbeddingConfig(type="sentence_transformer", model_name="all-MiniLM-L12-v2"),
        vector_store=VectorStoreConfig(type="chroma", collection_name="research_chunks", 
                                     persist_directory="./research_db"),
        visualization=VisualizationConfig(
            enable_terminal_viz=True,
            enable_html_generation=True, 
            generate_comparison_report=True,
            include_chunk_statistics=True
        ),
        experiment_params={"environment": "research", "enable_detailed_logging": True}
    ),
    
    "cloud_scalable": RAGConfig(
        name="Cloud Scalable Setup",
        description="Cloud-based setup with managed services",
        chunking=ChunkingConfig(type="late", chunk_size=2048, 
                              embedding_model="sentence-transformers/all-mpnet-base-v2"),
        embedding=EmbeddingConfig(type="openai", model="text-embedding-3-large"),
        vector_store=VectorStoreConfig(type="pinecone", index_name="rag-production"),
        experiment_params={"environment": "cloud", "auto_scaling": True}
    ),
    
    "multilingual_support": RAGConfig(
        name="Multilingual RAG System",
        description="Optimized for multilingual document processing",
        chunking=ChunkingConfig(type="sentence", chunk_size=1024),
        embedding=EmbeddingConfig(type="sentence_transformer", 
                                model_name="paraphrase-multilingual-MiniLM-L12-v2"),
        vector_store=VectorStoreConfig(type="qdrant", collection_name="multilingual_chunks",
                                     url="http://localhost:6333"),
        experiment_params={"languages": ["en", "es", "fr", "de", "zh"]}
    ),
    
    "fast_prototyping": RAGConfig(
        name="Fast Prototyping",
        description="Quick setup for rapid prototyping and testing",
        chunking=ChunkingConfig(type="token", chunk_size=512, chunk_overlap=50),
        embedding=EmbeddingConfig(type="model2vec", model_name="minishlab/potion-base-8M"),
        vector_store=VectorStoreConfig(type="chroma", collection_name="proto_chunks"),
        visualization=VisualizationConfig(enable_terminal_viz=True, enable_html_generation=False),
        experiment_params={"environment": "prototype", "fast_mode": True}
    ),
    
    "high_accuracy": RAGConfig(
        name="High Accuracy Setup", 
        description="Maximum accuracy configuration with premium models",
        chunking=ChunkingConfig(type="semantic", chunk_size=1024, 
                              embedding_model="sentence-transformers/all-mpnet-base-v2", threshold=0.8),
        embedding=EmbeddingConfig(type="openai", model="text-embedding-3-large"),
        vector_store=VectorStoreConfig(type="pgvector", collection_name="high_accuracy_chunks"),
        experiment_params={"accuracy_mode": "maximum", "cost_optimized": False}
    ),
    
    "cost_optimized": RAGConfig(
        name="Cost Optimized Setup",
        description="Budget-friendly configuration with good performance",
        chunking=ChunkingConfig(type="recursive", chunk_size=2048),
        embedding=EmbeddingConfig(type="model2vec", model_name="minishlab/potion-retrieval-32M"),
        vector_store=VectorStoreConfig(type="chroma", collection_name="budget_chunks", 
                                     persist_directory="./budget_db"),
        experiment_params={"cost_optimized": True, "performance_target": "good"}
    )
}


def get_rag_preset(name: str) -> RAGConfig:
    """Get a predefined RAG configuration."""
    if name not in RAG_PRESETS:
        available = ", ".join(RAG_PRESETS.keys())
        raise ValueError(f"Unknown RAG preset: {name}. Available: {available}")
    return RAG_PRESETS[name]


def list_rag_presets() -> List[str]:
    """List all available RAG preset names."""
    return list(RAG_PRESETS.keys())


def create_custom_rag_config(name: str, description: str,
                           chunker_config: str, embedding_config: str, 
                           vector_store_config: str) -> RAGConfig:
    """
    Create a custom RAG configuration using predefined component configs.
    
    Args:
        name: Configuration name
        description: Configuration description
        chunker_config: Name of predefined chunker config
        embedding_config: Name of predefined embedding config
        vector_store_config: Name of predefined vector store config
        
    Returns:
        Custom RAGConfig instance
    """
    from .chunking_configs import DEFAULT_CONFIGS as CHUNKER_CONFIGS
    from .embedding_configs import DEFAULT_EMBEDDING_CONFIGS
    from .vector_store_configs import DEFAULT_VECTOR_STORE_CONFIGS
    
    return RAGConfig(
        name=name,
        description=description,
        chunking=CHUNKER_CONFIGS[chunker_config],
        embedding=DEFAULT_EMBEDDING_CONFIGS[embedding_config],
        vector_store=DEFAULT_VECTOR_STORE_CONFIGS[vector_store_config]
    )