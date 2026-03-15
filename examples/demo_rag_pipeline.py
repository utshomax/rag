"""
Demo script for complete RAG pipeline with all modules integrated.
Shows how to use the unified RAG pipeline with different configurations.
"""

import sys
from rag_pipeline import RAGPipeline, create_rag_pipeline_from_config
from rag_pipeline.unified_interface import (
    chunk_and_embed, 
    chunk_embed_and_store,
    search_and_retrieve,
    complete_rag_workflow,
    compare_chunking_strategies,
    compare_embedding_models
)
from config import get_rag_preset, list_rag_presets


# Sample documents for testing
SAMPLE_DOCUMENTS = [
    """
    Machine Learning Fundamentals
    
    Machine learning is a subset of artificial intelligence that focuses on the development 
    of algorithms and statistical models. These systems can automatically improve their 
    performance on a specific task through experience, without being explicitly programmed 
    for every scenario.
    
    The three main types of machine learning are supervised learning, unsupervised learning, 
    and reinforcement learning. Supervised learning uses labeled data to train models, 
    unsupervised learning finds hidden patterns in unlabeled data, and reinforcement 
    learning learns through interaction with an environment.
    """,
    
    """
    Deep Learning Revolution
    
    Deep learning has revolutionized the field of artificial intelligence by using neural 
    networks with multiple layers to model and understand complex patterns in data. This 
    approach has led to breakthrough advances in computer vision, natural language processing, 
    and speech recognition.
    
    Convolutional Neural Networks (CNNs) excel at image recognition tasks, while Recurrent 
    Neural Networks (RNNs) and Transformers have transformed natural language processing. 
    The attention mechanism, introduced in transformer architectures, has become fundamental 
    to modern AI systems.
    """,
    
    """
    AI Ethics and Responsibility
    
    As artificial intelligence systems become more powerful and widespread, questions of 
    ethics and responsibility become increasingly important. Issues such as algorithmic 
    bias, privacy concerns, and the potential for job displacement require careful 
    consideration from researchers, policymakers, and society as a whole.
    
    Ensuring that AI systems are transparent, fair, and aligned with human values is 
    crucial for their responsible development and deployment. This includes implementing 
    proper oversight mechanisms and establishing clear guidelines for AI development.
    """
]


def demo_basic_rag_pipeline():
    """Demonstrate basic RAG pipeline functionality."""
    print("=== Basic RAG Pipeline Demo ===\n")
    
    # Use a simple preset configuration
    config = get_rag_preset("local_development")
    print(f"Using preset: {config.name}")
    print(f"Description: {config.description}")
    print()
    
    # Create pipeline
    pipeline = RAGPipeline(
        chunker_config=config.chunking.to_dict(),
        embedding_config=config.embedding.to_dict(),
        vector_store_config=config.vector_store.to_dict()
    )
    
    # Test pipeline health
    print("Pipeline health check:")
    health = pipeline.health_check()
    for component, status in health.items():
        print(f"  {component}: {'✅ Healthy' if status else '❌ Unhealthy'}")
    print()
    
    # Process a document
    document = SAMPLE_DOCUMENTS[0]
    print("Processing document:")
    print(f"'{document[:100]}...'\n")
    
    try:
        # Run complete workflow
        result = pipeline.complete_workflow(document)
        
        print(f"Workflow result: {result.success}")
        print(f"Message: {result.message}")
        
        if result.success:
            print(f"Chunks created: {len(result.chunks)}")
            print(f"Embeddings generated: {len(result.embeddings) if result.embeddings else 0}")
            print(f"Vector store result: {result.vector_store_result.success}")
            
            # Test search
            print("\nTesting search functionality:")
            query = "machine learning algorithms"
            search_result = pipeline.search_chunks(query, limit=2)
            
            print(f"Search query: '{query}'")
            print(f"Found {len(search_result.search_results)} results:")
            
            for i, chunk in enumerate(search_result.search_results, 1):
                preview = chunk.text[:80] + "..." if len(chunk.text) > 80 else chunk.text
                print(f"  {i}. {preview}")
        
        print("✅ Success!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_rag_presets():
    """Demonstrate different RAG configuration presets."""
    print("\n=== RAG Configuration Presets Demo ===\n")
    
    presets = list_rag_presets()
    print(f"Available presets: {len(presets)}\n")
    
    # Show details for each preset
    for preset_name in presets[:4]:  # Show first 4 presets
        print(f"Preset: {preset_name}")
        print("-" * 40)
        
        try:
            config = get_rag_preset(preset_name)
            print(f"Description: {config.description}")
            print(f"Chunker: {config.chunking.type} (size: {config.chunking.chunk_size})")
            print(f"Embedding: {config.embedding.type}")
            if config.embedding.model_name:
                print(f"  Model: {config.embedding.model_name}")
            elif config.embedding.model:
                print(f"  Model: {config.embedding.model}")
            print(f"Vector Store: {config.vector_store.type}")
            
            if config.experiment_params:
                print(f"Experiment params: {config.experiment_params}")
            
            print()
            
        except Exception as e:
            print(f"Error loading preset: {str(e)}\n")


def demo_functional_interfaces():
    """Demonstrate functional interfaces for RAG operations."""
    print("\n=== Functional Interfaces Demo ===\n")
    
    # Configuration for functional interface
    chunker_config = {"type": "token", "chunk_size": 512, "chunk_overlap": 50}
    embedding_config = {"type": "sentence_transformer", "model_name": "all-MiniLM-L6-v2"}
    vector_store_config = {"type": "chroma", "collection_name": "functional_test"}
    
    document = SAMPLE_DOCUMENTS[1]
    
    print("Using functional interfaces:")
    print(f"Document: '{document[:60]}...'\n")
    
    try:
        # Step 1: Chunk and embed
        print("1. Chunk and embed text...")
        chunks, embeddings = chunk_and_embed(document, chunker_config, embedding_config)
        print(f"   Created {len(chunks)} chunks with {len(embeddings[0])}D embeddings")
        
        # Step 2: Complete workflow
        print("2. Complete workflow (chunk -> embed -> store)...")
        workflow_result = complete_rag_workflow(
            document, chunker_config, embedding_config, vector_store_config
        )
        print(f"   Store success: {workflow_result['store_result'].success}")
        
        # Step 3: Search and retrieve
        print("3. Search and retrieve...")
        query = "neural networks and deep learning"
        search_result = search_and_retrieve(vector_store_config, query, limit=2)
        print(f"   Found {len(search_result['chunks'])} results for '{query}'")
        
        for i, chunk in enumerate(search_result['chunks'], 1):
            preview = chunk.text[:50] + "..." if len(chunk.text) > 50 else chunk.text
            print(f"     {i}. {preview}")
        
        print("✅ Functional interfaces working!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_pipeline_comparisons():
    """Demonstrate comparison capabilities."""
    print("\n=== Pipeline Comparisons Demo ===\n")
    
    document = SAMPLE_DOCUMENTS[2]
    
    # Compare chunking strategies
    print("Comparing chunking strategies:")
    print("-" * 30)
    
    chunker_configs = [
        {"type": "token", "chunk_size": 512, "chunk_overlap": 50},
        {"type": "sentence", "chunk_size": 512},
        {"type": "recursive", "chunk_size": 512}
    ]
    
    embedding_config = {"type": "sentence_transformer", "model_name": "all-MiniLM-L6-v2"}
    
    try:
        chunking_comparison = compare_chunking_strategies(
            document, chunker_configs, embedding_config
        )
        
        print("Chunking comparison results:")
        for chunker_type, results in chunking_comparison.items():
            print(f"  {chunker_type}:")
            print(f"    Chunks: {results['chunk_count']}")
            print(f"    Avg length: {results['avg_chunk_length']:.1f} chars")
            print(f"    Total tokens: {results['total_tokens']}")
        
        print("✅ Comparison completed!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_batch_processing():
    """Demonstrate batch processing of multiple documents."""
    print("\n=== Batch Processing Demo ===\n")
    
    from rag_pipeline.unified_interface import batch_process_texts
    
    # Configuration
    chunker_config = {"type": "recursive", "chunk_size": 1024}
    embedding_config = {"type": "sentence_transformer", "model_name": "all-MiniLM-L6-v2"}
    vector_store_config = {"type": "chroma", "collection_name": "batch_test"}
    
    print(f"Processing {len(SAMPLE_DOCUMENTS)} documents in batch...")
    print("Documents:")
    for i, doc in enumerate(SAMPLE_DOCUMENTS, 1):
        title = doc.split('\n')[1].strip() if '\n' in doc else f"Document {i}"
        print(f"  {i}. {title}")
    print()
    
    try:
        # Process all documents
        batch_result = batch_process_texts(
            SAMPLE_DOCUMENTS, chunker_config, embedding_config, vector_store_config
        )
        
        print("Batch processing results:")
        print(f"  Documents processed: {batch_result['metadata']['text_count']}")
        print(f"  Total chunks: {batch_result['metadata']['chunk_count']}")
        print(f"  Embedding dimension: {batch_result['metadata']['embedding_dimension']}")
        print(f"  Storage success: {batch_result['metadata']['store_success']}")
        
        # Test search across all documents
        test_queries = [
            "machine learning types",
            "neural network architectures", 
            "AI ethics and responsibility"
        ]
        
        print("\nTesting search across all documents:")
        for query in test_queries:
            search_result = search_and_retrieve(vector_store_config, query, limit=1)
            if search_result['chunks']:
                chunk = search_result['chunks'][0]
                preview = chunk.text[:50] + "..." if len(chunk.text) > 50 else chunk.text
                print(f"  '{query}' -> {preview}")
        
        print("✅ Batch processing completed!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_advanced_pipeline():
    """Demonstrate advanced pipeline features."""
    print("\n=== Advanced Pipeline Features Demo ===\n")
    
    # Use research configuration with advanced features
    config = get_rag_preset("research_setup")
    
    print(f"Using advanced preset: {config.name}")
    print(f"Features: Semantic chunking + comprehensive visualization")
    print()
    
    # Create pipeline from preset
    pipeline_config = config.get_pipeline_config()
    pipeline = create_rag_pipeline_from_config(pipeline_config)
    
    # Get pipeline information
    info = pipeline.get_pipeline_info()
    print("Pipeline information:")
    print(f"  Available chunkers: {len(info['available_chunkers'])}")
    print(f"  Available embeddings: {len(info['available_embeddings'])}")
    print(f"  Available stores: {len(info['available_stores'])}")
    print()
    
    # Process with advanced configuration
    document = SAMPLE_DOCUMENTS[0]
    
    try:
        # Individual steps for better control
        print("Step-by-step processing:")
        
        # Step 1: Chunking
        chunk_result = pipeline.chunk_text(document)
        print(f"  1. Chunking: {chunk_result.message}")
        
        # Step 2: Embedding
        if chunk_result.success:
            embed_result = pipeline.embed_chunks(chunk_result.chunks)
            print(f"  2. Embedding: {embed_result.message}")
            
            # Step 3: Storage
            if embed_result.success:
                store_result = pipeline.store_chunks(embed_result.chunks)
                print(f"  3. Storage: {store_result.message}")
                
                # Step 4: Search testing
                if store_result.success:
                    search_queries = [
                        "artificial intelligence algorithms",
                        "supervised vs unsupervised learning"
                    ]
                    
                    print("  4. Search testing:")
                    for query in search_queries:
                        search_result = pipeline.search_chunks(query, limit=1)
                        success = "✅" if search_result.success else "❌"
                        print(f"     '{query}': {success} {len(search_result.search_results)} results")
        
        print("✅ Advanced pipeline demo completed!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def main():
    """Main demo function."""
    print("Complete RAG Pipeline Demo")
    print("Demonstrates integrated chunking, embedding, and vector storage")
    print("=" * 70)
    
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
        
        if demo_type == "basic":
            demo_basic_rag_pipeline()
        elif demo_type == "presets":
            demo_rag_presets()
        elif demo_type == "functional":
            demo_functional_interfaces()
        elif demo_type == "compare":
            demo_pipeline_comparisons()
        elif demo_type == "batch":
            demo_batch_processing()
        elif demo_type == "advanced":
            demo_advanced_pipeline()
        elif demo_type == "all":
            demo_basic_rag_pipeline()
            demo_rag_presets()
            demo_functional_interfaces()
            demo_pipeline_comparisons()
            demo_batch_processing()
            demo_advanced_pipeline()
        else:
            print(f"Unknown demo type: {demo_type}")
            print("Available options: basic, presets, functional, compare, batch, advanced, all")
    else:
        # Default: run basic demo
        print("\nRunning basic RAG pipeline demo by default.")
        print("Use 'python demo_rag_pipeline.py [basic|presets|functional|compare|batch|advanced|all]' for specific demos.")
        demo_basic_rag_pipeline()
    
    print("\n" + "=" * 70)
    print("RAG pipeline demo completed!")
    print("Try other modes:")
    print("  python demo_rag_pipeline.py basic       # Basic pipeline usage")
    print("  python demo_rag_pipeline.py presets     # Configuration presets")
    print("  python demo_rag_pipeline.py functional  # Functional interfaces")
    print("  python demo_rag_pipeline.py compare     # Component comparisons")
    print("  python demo_rag_pipeline.py batch       # Batch processing")
    print("  python demo_rag_pipeline.py advanced    # Advanced features")
    print("  python demo_rag_pipeline.py all         # Run all demos")


if __name__ == "__main__":
    main()