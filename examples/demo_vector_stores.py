"""
Demo script for standalone vector stores module usage.
Shows how to use different vector databases independently.
"""

import sys
from vector_stores import VectorStoreFactory, create_vector_store_from_config
from config import get_vector_store_config, list_vector_store_configs
from chunkers import ChunkerFactory
from chonkie import Chunk


# Sample chunks for testing vector stores
def create_sample_chunks():
    """Create sample chunks for testing."""
    sample_texts = [
        "Machine learning algorithms can automatically improve through experience.",
        "Natural language processing helps computers understand human language.",
        "Deep learning uses artificial neural networks with multiple layers.",
        "Computer vision enables machines to interpret and understand visual information.",
        "Reinforcement learning trains agents through trial and error interactions."
    ]
    
    chunks = []
    for i, text in enumerate(sample_texts):
        chunk = Chunk(
            text=text,
            start_index=i * 100,
            end_index=(i + 1) * 100 - 1,
            token_count=len(text.split())
        )
        chunks.append(chunk)
    
    return chunks


def demo_local_vector_stores():
    """Demonstrate local vector stores that don't require external services."""
    print("=== Local Vector Stores Demo ===\n")
    
    # Test ChromaDB (most reliable local option)
    chunks = create_sample_chunks()
    
    print("Testing ChromaDB (local, in-memory):")
    print("-" * 40)
    
    try:
        # Get configuration
        config = get_vector_store_config("chroma_memory")
        print(f"Config: {config.to_dict()}")
        
        # Create vector store
        store = VectorStoreFactory.create_vector_store(
            config.type, **config.get_store_kwargs()
        )
        
        # Write chunks
        write_result = store.write_chunks(chunks)
        print(f"Write result: {write_result.success} - {write_result.message}")
        
        if write_result.success:
            # Search for similar content
            query = "neural networks and deep learning"
            search_result = store.search(query, limit=3)
            
            print(f"\nSearch query: '{query}'")
            print(f"Found {len(search_result.chunks)} results:")
            
            for i, chunk in enumerate(search_result.chunks, 1):
                score = search_result.scores[i-1] if search_result.scores else "N/A"
                print(f"  {i}. Score: {score}")
                print(f"     Text: {chunk.text}")
            
            print(f"Search metadata: {search_result.metadata}")
        
        print("✅ Success!\n")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}\n")


def demo_vector_store_configs():
    """Demonstrate different vector store configurations."""
    print("=== Vector Store Configurations Demo ===\n")
    
    # Show available configurations
    configs = list_vector_store_configs()
    print(f"Available configurations: {len(configs)}\n")
    
    for config_name in configs[:4]:  # Show first 4 to avoid overwhelming output
        print(f"Configuration: {config_name}")
        print("-" * 30)
        
        try:
            config = get_vector_store_config(config_name)
            print(f"Type: {config.type}")
            print(f"Embedding model: {config.embedding_model}")
            
            # Show type-specific details
            if config.collection_name:
                print(f"Collection: {config.collection_name}")
            if config.host:
                print(f"Host: {config.host}:{config.port or 'default'}")
            if config.url:
                print(f"URL: {config.url}")
            if config.persist_directory:
                print(f"Persist dir: {config.persist_directory}")
            
            # Check if it requires external setup
            requires_setup = []
            if config.type in ["qdrant", "weaviate"]:
                requires_setup.append("external service")
            if config.type in ["pgvector", "mongodb"]:
                requires_setup.append("database setup")
            if config.type in ["pinecone", "turbopuffer"]:
                requires_setup.append("API key")
            
            if requires_setup:
                print(f"Requires: {', '.join(requires_setup)}")
            else:
                print("Ready to use locally")
            
            print()
            
        except Exception as e:
            print(f"Error loading config: {str(e)}\n")


def demo_functional_interface():
    """Demonstrate functional interface for vector operations."""
    print("=== Functional Interface Demo ===\n")
    
    from vector_stores.base import store_chunks_functional, search_chunks_functional
    
    chunks = create_sample_chunks()
    
    # Vector store configuration
    store_config = {
        "type": "chroma",
        "collection_name": "functional_test",
        "embedding_model": "minishlab/potion-retrieval-32M"
    }
    
    print("Using functional interface:")
    print(f"Store config: {store_config}")
    print()
    
    try:
        # Store chunks using functional interface
        store_result = store_chunks_functional(store_config, chunks)
        print(f"Store result: {store_result.success} - {store_result.message}")
        
        if store_result.success:
            # Search using functional interface
            query = "artificial intelligence and learning"
            search_result = search_chunks_functional(store_config, query, limit=2)
            
            print(f"\nSearch query: '{query}'")
            print(f"Found {len(search_result['chunks'])} results")
            
            for i, chunk in enumerate(search_result['chunks'], 1):
                print(f"  {i}. {chunk.text}")
        
        print("✅ Success!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_store_health_checks():
    """Demonstrate vector store health checks."""
    print("\n=== Vector Store Health Checks ===\n")
    
    # Test stores that should work locally
    local_stores = [
        ("chroma_memory", "ChromaDB (Memory)"),
        ("chroma_local", "ChromaDB (Persistent)")
    ]
    
    for config_name, description in local_stores:
        print(f"Testing {description}:")
        
        try:
            config = get_vector_store_config(config_name)
            store = VectorStoreFactory.create_vector_store(
                config.type, **config.get_store_kwargs()
            )
            
            # Health check
            is_healthy = store.health_check()
            store_info = store.get_store_info()
            
            print(f"  Health: {'✅ Healthy' if is_healthy else '❌ Unhealthy'}")
            print(f"  Info: {store_info}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
        
        print()


def demo_complete_workflow():
    """Demonstrate complete workflow: chunk -> embed -> store -> search."""
    print("\n=== Complete Workflow Demo ===\n")
    
    # Step 1: Create chunks from text
    text = """
    Artificial intelligence represents one of the most significant technological 
    advances of our time. Machine learning algorithms enable computers to learn 
    patterns from data without explicit programming. Deep learning, using neural 
    networks with multiple layers, has revolutionized computer vision and natural 
    language processing. These technologies are transforming industries from 
    healthcare to autonomous vehicles.
    """
    
    print("Step 1: Creating chunks from text")
    chunker = ChunkerFactory.create_chunker("token", chunk_size=256, chunk_overlap=50)
    chunk_result = chunker.chunk(text.strip())
    print(f"Created {len(chunk_result.chunks)} chunks")
    
    # Step 2: Store chunks in vector database
    print("\nStep 2: Storing chunks in vector database")
    config = get_vector_store_config("chroma_memory")
    store = VectorStoreFactory.create_vector_store(config.type, **config.get_store_kwargs())
    
    write_result = store.write_chunks(chunk_result.chunks)
    print(f"Store result: {write_result.message}")
    
    if write_result.success:
        # Step 3: Search for relevant chunks
        print("\nStep 3: Searching for relevant content")
        queries = [
            "machine learning algorithms",
            "neural networks and deep learning",
            "AI applications in healthcare"
        ]
        
        for query in queries:
            search_result = store.search(query, limit=2)
            print(f"\nQuery: '{query}'")
            print(f"Results: {len(search_result.chunks)}")
            
            for i, chunk in enumerate(search_result.chunks, 1):
                text_preview = chunk.text[:60] + "..." if len(chunk.text) > 60 else chunk.text
                print(f"  {i}. {text_preview}")
    
    print("\n✅ Complete workflow finished!")


def list_all_vector_stores():
    """List all available vector store types and configurations."""
    print("\n=== Available Vector Stores ===\n")
    
    # Available factory types
    available_types = VectorStoreFactory.list_available_stores()
    print(f"Available vector store types: {available_types}\n")
    
    # Available configurations
    configs = list_vector_store_configs()
    print(f"Predefined configurations:")
    
    for config_name in configs:
        try:
            config = get_vector_store_config(config_name)
            status = "🟢 Local" if config.type == "chroma" else "🟡 External"
            print(f"  • {config_name} ({config.type}) {status}")
        except Exception as e:
            print(f"  • {config_name}: Error ({str(e)})")


def main():
    """Main demo function."""
    print("Vector Stores Module Standalone Demo")
    print("Demonstrates vector database functionality with Chonkie handshakes")
    print("=" * 70)
    
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
        
        if demo_type == "local":
            demo_local_vector_stores()
        elif demo_type == "configs":
            demo_vector_store_configs()
        elif demo_type == "functional":
            demo_functional_interface()
        elif demo_type == "health":
            demo_store_health_checks()
        elif demo_type == "workflow":
            demo_complete_workflow()
        elif demo_type == "list":
            list_all_vector_stores()
        elif demo_type == "all":
            demo_local_vector_stores()
            demo_vector_store_configs()
            demo_functional_interface()
            demo_store_health_checks()
            demo_complete_workflow()
            list_all_vector_stores()
        else:
            print(f"Unknown demo type: {demo_type}")
            print("Available options: local, configs, functional, health, workflow, list, all")
    else:
        # Default: run basic demos
        print("\nRunning basic vector store demos by default.")
        print("Use 'python demo_vector_stores.py [local|configs|functional|health|workflow|list|all]' for specific demos.")
        demo_local_vector_stores()
        demo_vector_store_configs()
    
    print("\n" + "=" * 70)
    print("Vector stores demo completed!")
    print("Try other modes:")
    print("  python demo_vector_stores.py local       # Local vector stores")
    print("  python demo_vector_stores.py configs     # Available configurations")
    print("  python demo_vector_stores.py functional  # Functional interface")
    print("  python demo_vector_stores.py health      # Health checks")
    print("  python demo_vector_stores.py workflow    # Complete workflow")
    print("  python demo_vector_stores.py list        # List available stores")
    print("  python demo_vector_stores.py all         # Run all demos")


if __name__ == "__main__":
    main()