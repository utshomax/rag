"""
Example configurations for all chunker types.
Demonstrates how to configure each Chonkie chunker for different use cases.
"""

from .chunking_configs import ChunkingConfig
from .base_config import ExperimentConfig


# Example configurations for each chunker type
CHUNKER_EXAMPLES = {
    "token_small": ChunkingConfig(
        type="token",
        chunk_size=512,
        chunk_overlap=50,
        extra_params={"description": "Small token chunks with overlap"}
    ),
    
    "token_large": ChunkingConfig(
        type="token", 
        chunk_size=4096,
        chunk_overlap=200,
        extra_params={"description": "Large token chunks for comprehensive context"}
    ),
    
    "sentence_balanced": ChunkingConfig(
        type="sentence",
        chunk_size=1024,
        extra_params={"description": "Sentence-based chunking with balanced size"}
    ),
    
    "recursive_default": ChunkingConfig(
        type="recursive",
        chunk_size=2048,
        extra_params={"description": "Default recursive chunking with standard separators"}
    ),
    
    "semantic_precise": ChunkingConfig(
        type="semantic",
        chunk_size=1536,
        embedding_model="minishlab/potion-base-8M",
        threshold=0.7,  # Higher threshold = more precise semantic boundaries
        extra_params={"description": "High-precision semantic chunking"}
    ),
    
    "semantic_loose": ChunkingConfig(
        type="semantic",
        chunk_size=2048,
        embedding_model="all-MiniLM-L6-v2", 
        threshold=0.3,  # Lower threshold = more flexible boundaries
        extra_params={"description": "Flexible semantic chunking"}
    ),
    
    "late_optimized": ChunkingConfig(
        type="late",
        chunk_size=1024,
        embedding_model="sentence-transformers/all-MiniLM-L12-v2",
        extra_params={"description": "Late chunking with optimized embeddings"}
    ),
    
    "code_python": ChunkingConfig(
        type="code",
        chunk_size=3072,
        language="python",
        extra_params={"description": "Python code structure-aware chunking"}
    ),
    
    "code_javascript": ChunkingConfig(
        type="code",
        chunk_size=2048, 
        language="javascript",
        extra_params={"description": "JavaScript code structure-aware chunking"}
    ),
    
    "code_generic": ChunkingConfig(
        type="code",
        chunk_size=2048,
        # No language specified - auto-detect
        extra_params={"description": "Generic code chunking with auto-detection"}
    ),
    
    "neural_default": ChunkingConfig(
        type="neural",
        chunk_size=2048,
        extra_params={"description": "Neural model-based chunking"}
    ),
    
    "slumber_intelligent": ChunkingConfig(
        type="slumber", 
        chunk_size=1536,
        llm_model="gpt-3.5-turbo",  # Example LLM
        extra_params={"description": "LLM-driven intelligent chunking (AgenticChunker)"}
    ),
}


# Complete experiment configurations
EXPERIMENT_EXAMPLES = {
    "token_baseline": ExperimentConfig(
        name="Token Baseline",
        description="Simple token-based chunking baseline experiment",
        chunking=CHUNKER_EXAMPLES["token_small"],
        experiment_params={"purpose": "baseline", "expected_performance": "fast"}
    ),
    
    "semantic_comparison": ExperimentConfig(
        name="Semantic Precision Comparison", 
        description="Compare high vs low threshold semantic chunking",
        chunking=CHUNKER_EXAMPLES["semantic_precise"],
        experiment_params={
            "alternative_configs": ["semantic_loose"],
            "metrics": ["chunk_coherence", "retrieval_accuracy"]
        }
    ),
    
    "code_analysis": ExperimentConfig(
        name="Code Chunking Analysis",
        description="Analyze code chunking effectiveness for different languages", 
        chunking=CHUNKER_EXAMPLES["code_python"],
        experiment_params={
            "datasets": ["python_repos", "javascript_repos"],
            "alternative_configs": ["code_javascript", "code_generic"]
        }
    ),
    
    "advanced_chunking": ExperimentConfig(
        name="Advanced Chunking Methods",
        description="Compare Late vs Slumber chunking for complex documents",
        chunking=CHUNKER_EXAMPLES["late_optimized"], 
        experiment_params={
            "alternative_configs": ["slumber_intelligent"],
            "document_types": ["academic", "technical", "narrative"]
        }
    ),
}


def get_chunker_example(name: str) -> ChunkingConfig:
    """Get a chunker configuration example by name."""
    if name not in CHUNKER_EXAMPLES:
        available = ", ".join(CHUNKER_EXAMPLES.keys())
        raise ValueError(f"Unknown chunker example: {name}. Available: {available}")
    return CHUNKER_EXAMPLES[name]


def get_experiment_example(name: str) -> ExperimentConfig:
    """Get an experiment configuration example by name.""" 
    if name not in EXPERIMENT_EXAMPLES:
        available = ", ".join(EXPERIMENT_EXAMPLES.keys())
        raise ValueError(f"Unknown experiment example: {name}. Available: {available}")
    return EXPERIMENT_EXAMPLES[name]


def list_chunker_examples() -> list[str]:
    """List all available chunker configuration examples."""
    return list(CHUNKER_EXAMPLES.keys())


def list_experiment_examples() -> list[str]:
    """List all available experiment configuration examples."""
    return list(EXPERIMENT_EXAMPLES.keys())