"""
Unified functional interfaces for RAG operations.
Provides standalone functions that can be used independently.
"""

from typing import Dict, Any, List, Union, Tuple
from chunkers import create_chunker_from_config
from embeddings import create_embedding_from_config
from vector_stores import create_vector_store_from_config
from chonkie import Chunk


def chunk_and_embed(text: str, chunker_config: Dict[str, Any], 
                   embedding_config: Dict[str, Any]) -> Tuple[List[Chunk], List[List[float]]]:
    """
    Functional interface to chunk text and generate embeddings.
    
    Args:
        text: Text to process
        chunker_config: Chunker configuration
        embedding_config: Embedding configuration
        
    Returns:
        Tuple of (chunks, embeddings)
    """
    # Chunk text
    chunker = create_chunker_from_config(chunker_config.copy())
    chunk_result = chunker.chunk(text)
    
    # Embed chunks
    embedding = create_embedding_from_config(embedding_config.copy())
    texts = [chunk.text for chunk in chunk_result.chunks]
    embed_result = embedding.embed_batch(texts)
    
    return chunk_result.chunks, embed_result.embeddings


def chunk_embed_and_store(text: str, chunker_config: Dict[str, Any],
                         embedding_config: Dict[str, Any],
                         vector_store_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Functional interface to chunk, embed, and store text.
    
    Args:
        text: Text to process
        chunker_config: Chunker configuration
        embedding_config: Embedding configuration  
        vector_store_config: Vector store configuration
        
    Returns:
        Dictionary with results and metadata
    """
    # Chunk and embed
    chunks, embeddings = chunk_and_embed(text, chunker_config, embedding_config)
    
    # Add embeddings to chunks (if chunks support it)
    for i, chunk in enumerate(chunks):
        if hasattr(chunk, 'embedding'):
            chunk.embedding = embeddings[i]
    
    # Store chunks
    vector_store = create_vector_store_from_config(vector_store_config.copy())
    store_result = vector_store.write_chunks(chunks)
    
    return {
        "chunks": chunks,
        "embeddings": embeddings,
        "store_result": store_result,
        "metadata": {
            "chunk_count": len(chunks),
            "embedding_dimension": len(embeddings[0]) if embeddings else 0,
            "store_success": store_result.success
        }
    }


def search_and_retrieve(query: str, vector_store_config: Dict[str, Any],
                       limit: int = 5) -> Dict[str, Any]:
    """
    Functional interface to search and retrieve chunks.
    
    Args:
        query: Search query
        vector_store_config: Vector store configuration
        limit: Maximum number of results
        
    Returns:
        Dictionary with search results and metadata
    """
    vector_store = create_vector_store_from_config(vector_store_config.copy())
    search_result = vector_store.search(query, limit=limit)
    
    return {
        "chunks": search_result.chunks,
        "scores": search_result.scores,
        "metadata": search_result.metadata
    }


def complete_rag_workflow(text: str, chunker_config: Dict[str, Any],
                         embedding_config: Dict[str, Any], 
                         vector_store_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Functional interface for complete RAG workflow: chunk -> embed -> store.
    
    Args:
        text: Text to process
        chunker_config: Chunker configuration
        embedding_config: Embedding configuration
        vector_store_config: Vector store configuration
        
    Returns:
        Dictionary with complete workflow results
    """
    return chunk_embed_and_store(text, chunker_config, embedding_config, vector_store_config)


def batch_process_texts(texts: List[str], chunker_config: Dict[str, Any],
                       embedding_config: Dict[str, Any],
                       vector_store_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Functional interface to batch process multiple texts.
    
    Args:
        texts: List of texts to process
        chunker_config: Chunker configuration
        embedding_config: Embedding configuration
        vector_store_config: Vector store configuration
        
    Returns:
        Dictionary with batch processing results
    """
    all_chunks = []
    all_embeddings = []
    
    for text in texts:
        chunks, embeddings = chunk_and_embed(text, chunker_config, embedding_config)
        all_chunks.extend(chunks)
        all_embeddings.extend(embeddings)
    
    # Add embeddings to chunks
    for i, chunk in enumerate(all_chunks):
        if hasattr(chunk, 'embedding'):
            chunk.embedding = all_embeddings[i]
    
    # Store all chunks
    vector_store = create_vector_store_from_config(vector_store_config.copy())
    store_result = vector_store.write_chunks(all_chunks)
    
    return {
        "chunks": all_chunks,
        "embeddings": all_embeddings,
        "store_result": store_result,
        "metadata": {
            "text_count": len(texts),
            "chunk_count": len(all_chunks),
            "embedding_dimension": len(all_embeddings[0]) if all_embeddings else 0,
            "store_success": store_result.success
        }
    }


def compare_chunking_strategies(text: str, chunker_configs: List[Dict[str, Any]],
                              embedding_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Functional interface to compare different chunking strategies.
    
    Args:
        text: Text to process
        chunker_configs: List of chunker configurations to compare
        embedding_config: Embedding configuration
        
    Returns:
        Dictionary comparing chunking strategies
    """
    results = {}
    
    for i, chunker_config in enumerate(chunker_configs):
        chunks, embeddings = chunk_and_embed(text, chunker_config, embedding_config)
        
        chunker_type = chunker_config.get('type', f'chunker_{i}')
        results[chunker_type] = {
            "chunks": chunks,
            "embeddings": embeddings,
            "chunk_count": len(chunks),
            "avg_chunk_length": sum(len(chunk.text) for chunk in chunks) / len(chunks),
            "total_tokens": sum(chunk.token_count for chunk in chunks),
            "embedding_dimension": len(embeddings[0]) if embeddings else 0
        }
    
    return results


def compare_embedding_models(text: str, chunker_config: Dict[str, Any],
                            embedding_configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Functional interface to compare different embedding models.
    
    Args:
        text: Text to process
        chunker_config: Chunker configuration
        embedding_configs: List of embedding configurations to compare
        
    Returns:
        Dictionary comparing embedding models
    """
    # Chunk text once
    chunker = create_chunker_from_config(chunker_config.copy())
    chunk_result = chunker.chunk(text)
    texts = [chunk.text for chunk in chunk_result.chunks]
    
    results = {}
    
    for i, embedding_config in enumerate(embedding_configs):
        embedding = create_embedding_from_config(embedding_config.copy())
        embed_result = embedding.embed_batch(texts)
        
        embedding_type = embedding_config.get('type', f'embedding_{i}')
        results[embedding_type] = {
            "embeddings": embed_result.embeddings,
            "metadata": embed_result.metadata,
            "dimension": embed_result.dimension,
            "embedding_info": embedding.get_embedding_info()
        }
    
    return {
        "chunks": chunk_result.chunks,
        "embeddings_comparison": results,
        "chunk_count": len(chunk_result.chunks)
    }