"""
Simple example showing how to use the chunker system.
"""

from chunkers import ChunkerFactory
from config.examples import get_chunker_example, list_chunker_examples
from config.chunking_configs import ChunkingConfig

# Example text
text = """
Machine learning is a subset of artificial intelligence that focuses on algorithms 
that can learn from data. Deep learning uses neural networks with multiple layers 
to model complex patterns. Natural language processing applies these techniques to 
human language understanding and generation.
"""

def main():
    print("=== RAG Chunker System Demo ===\n")
    
    # Method 1: Use predefined configurations
    print("1. Using predefined configuration:")
    config = get_chunker_example("token_small")
    chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
    result = chunker.chunk(text.strip())
    
    print(f"   Chunker: {config.type}")
    print(f"   Config: {config.get_chunker_kwargs()}")
    print(f"   Chunks: {len(result.chunks)}")
    print(f"   First chunk: {result.chunks[0].text[:60]}...")
    
    # Method 2: Create configuration directly
    print("\n2. Creating configuration directly:")
    config = ChunkingConfig(type="recursive", chunk_size=1024)
    chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
    result = chunker.chunk(text.strip())
    
    print(f"   Chunker: {config.type}")
    print(f"   Chunks: {len(result.chunks)}")
    print(f"   Metadata: {result.metadata}")
    
    # Method 3: Show all available chunkers
    print(f"\n3. Available chunkers: {ChunkerFactory.list_available_chunkers()}")
    print(f"   Available examples: {list_chunker_examples()}")


if __name__ == "__main__":
    main()