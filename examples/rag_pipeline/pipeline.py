"""
Complete RAG pipeline combining chunking, embedding, and vector storage.
Provides a unified class-based interface for full RAG workflows.
"""

from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass

from chunkers import ChunkerFactory, create_chunker_from_config
from embeddings import EmbeddingFactory, create_embedding_from_config  
from vector_stores import VectorStoreFactory, create_vector_store_from_config
from chonkie import Chunk


@dataclass(frozen=True)
class RAGPipelineResult:
    """Immutable result from RAG pipeline operations."""
    success: bool
    message: str
    chunks: Optional[List[Chunk]] = None
    embeddings: Optional[List[List[float]]] = None
    vector_store_result: Optional[Any] = None
    search_results: Optional[List[Chunk]] = None
    metadata: Optional[Dict[str, Any]] = None


class RAGPipeline:
    """
    Complete RAG pipeline combining all components.
    Supports independent usage of each module or complete workflow.
    """
    
    def __init__(self, chunker_config: Dict[str, Any],
                 embedding_config: Dict[str, Any],
                 vector_store_config: Dict[str, Any]):
        """
        Initialize RAG pipeline with configurations.
        
        Args:
            chunker_config: Configuration for chunking strategy
            embedding_config: Configuration for embedding model  
            vector_store_config: Configuration for vector store
        """
        self.chunker_config = chunker_config
        self.embedding_config = embedding_config
        self.vector_store_config = vector_store_config
        
        # Initialize components lazily
        self._chunker = None
        self._embedding = None
        self._vector_store = None
    
    @property
    def chunker(self):
        """Get chunker instance (lazy initialization)."""
        if self._chunker is None:
            self._chunker = create_chunker_from_config(self.chunker_config.copy())
        return self._chunker
    
    @property
    def embedding(self):
        """Get embedding instance (lazy initialization)."""
        if self._embedding is None:
            self._embedding = create_embedding_from_config(self.embedding_config)
        return self._embedding
    
    @property
    def vector_store(self):
        """Get vector store instance (lazy initialization)."""
        if self._vector_store is None:
            self._vector_store = create_vector_store_from_config(self.vector_store_config.copy())
        return self._vector_store
    
    def chunk_text(self, text: str, **kwargs) -> RAGPipelineResult:
        """
        Chunk text using the configured chunker.
        
        Args:
            text: Text to chunk
            **kwargs: Additional chunking parameters
            
        Returns:
            RAGPipelineResult with chunks
        """
        try:
            result = self.chunker.chunk(text, **kwargs)
            
            return RAGPipelineResult(
                success=True,
                message=f"Successfully chunked text into {len(result.chunks)} chunks",
                chunks=result.chunks,
                metadata=result.metadata
            )
        except Exception as e:
            return RAGPipelineResult(
                success=False,
                message=f"Chunking failed: {str(e)}"
            )
    
    def embed_chunks(self, chunks: List[Chunk], **kwargs) -> RAGPipelineResult:
        """
        Embed chunks using the configured embedding model.
        
        Args:
            chunks: List of chunks to embed
            **kwargs: Additional embedding parameters
            
        Returns:
            RAGPipelineResult with embeddings
        """
        try:
            texts = [chunk.text for chunk in chunks]
            result = self.embedding.embed_batch(texts, **kwargs)
            
            # Add embeddings to chunks (if chunks are mutable)
            for i, chunk in enumerate(chunks):
                try:
                    chunk.embedding = result.embeddings[i]
                except (AttributeError, TypeError):
                    # Chunks might be immutable, skip adding embedding attribute
                    pass
            
            return RAGPipelineResult(
                success=True,
                message=f"Successfully embedded {len(chunks)} chunks",
                chunks=chunks,
                embeddings=result.embeddings,
                metadata=result.metadata
            )
        except Exception as e:
            return RAGPipelineResult(
                success=False,
                message=f"Embedding failed: {str(e)}"
            )
    
    def store_chunks(self, chunks: List[Chunk], **kwargs) -> RAGPipelineResult:
        """
        Store chunks in the configured vector store.
        
        Args:
            chunks: List of chunks to store
            **kwargs: Additional storage parameters
            
        Returns:
            RAGPipelineResult with storage result
        """
        try:
            result = self.vector_store.write_chunks(chunks, **kwargs)
            
            return RAGPipelineResult(
                success=result.success,
                message=result.message,
                chunks=chunks,
                vector_store_result=result,
                metadata={"chunk_count": len(chunks), "store_info": self.vector_store.get_store_info()}
            )
        except Exception as e:
            return RAGPipelineResult(
                success=False,
                message=f"Storage failed: {str(e)}"
            )
    
    def search_chunks(self, query: str, limit: int = 5, **kwargs) -> RAGPipelineResult:
        """
        Search for similar chunks in the vector store.
        
        Args:
            query: Query string
            limit: Maximum number of results
            **kwargs: Additional search parameters
            
        Returns:
            RAGPipelineResult with search results
        """
        try:
            result = self.vector_store.search(query, limit=limit, **kwargs)
            
            return RAGPipelineResult(
                success=len(result.chunks) > 0,
                message=f"Found {len(result.chunks)} matching chunks",
                search_results=result.chunks,
                metadata={
                    "query": query,
                    "limit": limit,
                    "scores": result.scores,
                    "search_metadata": result.metadata
                }
            )
        except Exception as e:
            return RAGPipelineResult(
                success=False,
                message=f"Search failed: {str(e)}"
            )
    
    def complete_workflow(self, text: str, **kwargs) -> RAGPipelineResult:
        """
        Run the complete RAG workflow: chunk -> embed -> store.
        
        Args:
            text: Input text to process
            **kwargs: Additional parameters for each step
            
        Returns:
            RAGPipelineResult with complete workflow results
        """
        try:
            # Step 1: Chunk text
            chunk_result = self.chunk_text(text)
            if not chunk_result.success:
                return chunk_result
            
            # Step 2: Embed chunks
            embed_result = self.embed_chunks(chunk_result.chunks)
            if not embed_result.success:
                return embed_result
            
            # Step 3: Store chunks
            store_result = self.store_chunks(embed_result.chunks)
            
            return RAGPipelineResult(
                success=store_result.success,
                message=f"Complete workflow: {chunk_result.message} -> {embed_result.message} -> {store_result.message}",
                chunks=embed_result.chunks,
                embeddings=embed_result.embeddings,
                vector_store_result=store_result.vector_store_result,
                metadata={
                    "workflow": "complete",
                    "chunker_info": self.chunker.get_chunker_info(),
                    "embedding_info": self.embedding.get_embedding_info(),
                    "store_info": self.vector_store.get_store_info()
                }
            )
        except Exception as e:
            return RAGPipelineResult(
                success=False,
                message=f"Complete workflow failed: {str(e)}"
            )
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the pipeline configuration."""
        return {
            "chunker": self.chunker_config,
            "embedding": self.embedding_config,
            "vector_store": self.vector_store_config,
            "available_chunkers": ChunkerFactory.list_available_chunkers(),
            "available_embeddings": EmbeddingFactory.list_available_embeddings(),
            "available_stores": VectorStoreFactory.list_available_stores()
        }
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of all pipeline components."""
        health = {}
        
        try:
            # Test chunker
            test_result = self.chunker.chunk("test")
            health["chunker"] = len(test_result.chunks) > 0
        except:
            health["chunker"] = False
        
        try:
            # Test embedding
            test_result = self.embedding.embed("test")
            health["embedding"] = len(test_result.embeddings) > 0
        except:
            health["embedding"] = False
        
        try:
            # Test vector store
            health["vector_store"] = self.vector_store.health_check()
        except:
            health["vector_store"] = False
        
        return health


def create_rag_pipeline_from_config(pipeline_config: Dict[str, Any]) -> RAGPipeline:
    """
    Functional interface to create RAG pipeline from configuration.
    
    Args:
        pipeline_config: Complete pipeline configuration with chunker, embedding, and vector_store configs
        
    Returns:
        Configured RAGPipeline instance
    """
    return RAGPipeline(
        chunker_config=pipeline_config["chunker"],
        embedding_config=pipeline_config["embedding"], 
        vector_store_config=pipeline_config["vector_store"]
    )