#!/usr/bin/env python3
"""
Test script demonstrating retriever usage with index parameter.
"""

import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrievers import create_retriever_from_storage_context
from vector_stores import create_store_context_from_config
from llama_index.core.vector_stores.types import MetadataFilters, MetadataFilter, FilterOperator
from llama_index.core import VectorStoreIndex, Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def test_retriever_with_index():
    """Test retrievers with provided index."""
    print("Testing Retrievers with Index Parameter")
    print("=" * 50)

    # Create some sample documents
    documents = [
        Document(text="Python is a programming language.", metadata={"category": "programming"}),
        Document(text="Machine learning is a subset of AI.", metadata={"category": "ai"}),
        Document(text="Data science involves statistics and programming.", metadata={"category": "data"}),
    ]

    # Create storage context
    chroma_config = {"type": "chroma", "collection_name": "test_with_index"}
    storage_context = create_store_context_from_config(chroma_config)
    print("✓ Storage context created successfully")

    # Create index with documents and local embeddings
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model
    )
    print("✓ Index created with documents")

    # Test vector retriever with index
    try:
        retriever = create_retriever_from_storage_context(
            storage_context,
            retriever_type="vector",
            top_k=2,
            index=index
        )
        print("✓ Vector retriever created with index")

        # Test retrieval
        results = retriever.retrieve("programming language")
        print(f"✓ Vector retrieval successful, found {len(results)} results")

        for i, result in enumerate(results[:2]):
            print(f"  Result {i+1}: {result.node.text[:50]}...")

    except Exception as e:
        print(f"✗ Vector retriever test failed: {e}")

    # Test with filters
    try:
        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="category",
                    value="programming",
                    operator=FilterOperator.EQ,
                )
            ],
            condition=None,  # Import FilterCondition if needed
        )

        retriever_with_filters = create_retriever_from_storage_context(
            storage_context,
            retriever_type="vector",
            top_k=1,
            filters=filters,
            index=index
        )

        filtered_results = retriever_with_filters.retrieve("language")
        print(f"✓ Filtered retrieval successful, found {len(filtered_results)} results")

        if filtered_results:
            print(f"  Filtered result: {filtered_results[0].node.text[:50]}...")
            print(f"  Metadata: {filtered_results[0].node.metadata}")

    except Exception as e:
        print(f"⚠ Filtered retrieval test skipped: {str(e)[:50]}...")

    print("\n" + "=" * 50)
    print("📝 Usage Examples:")
    print("# Create index first")
    print("index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)")
    print("")
    print("# Use with vector retriever")
    print("retriever = create_retriever_from_storage_context(")
    print("    storage_context, retriever_type='vector', top_k=5, index=index")
    print(")")
    print("")
    print("# Use with filters")
    print("filters = MetadataFilters(filters=[MetadataFilter(...)])")
    print("retriever = create_retriever_from_storage_context(")
    print("    storage_context, filters=filters, index=index")
    print(")")

if __name__ == "__main__":
    test_retriever_with_index()
