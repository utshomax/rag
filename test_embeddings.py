#!/usr/bin/env python3
"""
Test script for the new LlamaIndex embedding implementations.
"""

import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from embeddings.implementations import EmbeddingFactory
from config.embedding_configs import get_embedding_config

def test_sentence_transformer():
    """Test SentenceTransformer embedding."""
    print("Testing SentenceTransformer embedding...")
    try:
        # Test direct creation
        embedding = EmbeddingFactory.create_embedding("sentence_transformer", model="BAAI/bge-small-en")

        result = embedding.embed("Hello world")
        print(f"✓ Single embedding: dimension={result.dimension}, type={type(result.embeddings)}")

        batch_result = embedding.embed_batch(["Hello", "World"])
        print(f"✓ Batch embedding: count={batch_result.count}, dimension={batch_result.dimension}")

        info = embedding.get_embedding_info()
        print(f"✓ Info: {info}")

    except ImportError as e:
        print(f"⚠ SentenceTransformer test skipped: {e}")
        return True  # Skip is OK for missing optional packages
    except Exception as e:
        print(f"✗ SentenceTransformer failed: {e}")
        return False
    return True

def test_factory():
    """Test the embedding factory."""
    print("\nTesting EmbeddingFactory...")
    try:
        available = EmbeddingFactory.list_available_embeddings()
        print(f"✓ Available embeddings: {available}")

        # Test creating from config - this will fail if packages not installed
        try:
            embedding = EmbeddingFactory.create_embedding("sentence_transformer", model="BAAI/bge-small-en")
            print(f"✓ Factory creation successful")
        except ImportError:
            print("⚠ Factory creation skipped: LlamaIndex packages not installed")

    except Exception as e:
        print(f"✗ Factory test failed: {e}")
        return False
    return True

def main():
    print("Testing LlamaIndex embedding implementations...\n")

    success = True
    success &= test_sentence_transformer()
    success &= test_factory()

    if success:
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed!")

    return success

if __name__ == "__main__":
    main()
