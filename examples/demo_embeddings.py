"""
Demo script for standalone embeddings module usage.
Shows how to use different embedding models independently.
"""

import sys
from embeddings import EmbeddingFactory, create_embedding_from_config
from config import get_embedding_config, list_embedding_configs


# Sample texts for testing embeddings
SAMPLE_TEXTS = [
    "Machine learning is transforming how we process information.",
    "Natural language processing enables computers to understand human language.",
    "Deep learning uses neural networks to model complex patterns.",
    "Artificial intelligence is reshaping numerous industries worldwide."
]


def demo_single_embedding():
    """Demonstrate single text embedding."""
    print("=== Single Text Embedding Demo ===\n")
    
    # Test different embedding models
    embedding_configs = [
        ("sentence_transformer_small", "Sentence Transformer (Small & Fast)"),
        ("model2vec_fast", "Model2Vec (Ultra Fast)")
    ]
    
    text = SAMPLE_TEXTS[0]
    print(f"Text to embed: '{text}'\n")
    
    for config_name, description in embedding_configs:
        print(f"Testing {description}:")
        print("-" * 40)
        
        try:
            # Get configuration
            config = get_embedding_config(config_name)
            print(f"Config: {config.to_dict()}")
            
            # Create embedding
            embedding = EmbeddingFactory.create_embedding(
                config.type, **config.get_embedding_kwargs()
            )
            
            # Embed text
            result = embedding.embed(text)
            
            print(f"Embedding dimension: {result.dimension}")
            print(f"Embedding preview: {result.embeddings[:5]}...")
            print(f"Metadata: {result.metadata}")
            print("✅ Success!\n")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")


def demo_batch_embedding():
    """Demonstrate batch text embedding."""
    print("=== Batch Text Embedding Demo ===\n")
    
    print(f"Texts to embed ({len(SAMPLE_TEXTS)} items):")
    for i, text in enumerate(SAMPLE_TEXTS, 1):
        print(f"  {i}. {text}")
    print()
    
    # Test with sentence transformer
    config = get_embedding_config("sentence_transformer_small")
    embedding = EmbeddingFactory.create_embedding(
        config.type, **config.get_embedding_kwargs()
    )
    
    print("Using Sentence Transformer (Small):")
    print("-" * 40)
    
    try:
        result = embedding.embed_batch(SAMPLE_TEXTS)
        
        print(f"Batch size: {result.count}")
        print(f"Embedding dimension: {result.dimension}")
        print(f"Metadata: {result.metadata}")
        
        # Show similarity between first two texts
        if len(result.embeddings) >= 2:
            import numpy as np
            emb1 = np.array(result.embeddings[0])
            emb2 = np.array(result.embeddings[1])
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            print(f"Similarity between text 1 & 2: {similarity:.4f}")
        
        print("✅ Success!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_functional_interface():
    """Demonstrate functional interface for embeddings."""
    print("\n=== Functional Interface Demo ===\n")
    
    from embeddings.base import embed_text_functional, embed_texts_functional
    
    # Single text embedding using functional interface
    config_dict = {"type": "sentence_transformer", "model_name": "all-MiniLM-L6-v2"}
    text = "Functional programming makes code more predictable and easier to test."
    
    print("Single text embedding (functional):")
    print(f"Text: '{text}'")
    
    try:
        result = embed_text_functional(config_dict, text)
        print(f"Dimension: {result.dimension}")
        print(f"Embedding preview: {result.embeddings[:3]}...")
        print("✅ Success!")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    print()
    
    # Batch embedding using functional interface
    print("Batch embedding (functional):")
    print(f"Texts: {len(SAMPLE_TEXTS)} items")
    
    try:
        result = embed_texts_functional(config_dict, SAMPLE_TEXTS)
        print(f"Batch size: {result.count}")
        print(f"Dimension: {result.dimension}")
        print("✅ Success!")
    except Exception as e:
        print(f"❌ Error: {str(e)}")


def demo_embedding_comparison():
    """Compare different embedding models."""
    print("\n=== Embedding Model Comparison ===\n")
    
    # Models to compare (only local ones that don't require API keys)
    models_to_test = [
        ("sentence_transformer_small", "SentenceTransformer Small"),
        ("model2vec_fast", "Model2Vec Fast")
    ]
    
    text = "Compare the performance of different embedding models."
    print(f"Text: '{text}'\n")
    
    results = {}
    
    for config_name, description in models_to_test:
        print(f"Testing {description}:")
        
        try:
            config = get_embedding_config(config_name)
            embedding = EmbeddingFactory.create_embedding(
                config.type, **config.get_embedding_kwargs()
            )
            
            result = embedding.embed(text)
            
            results[description] = {
                "dimension": result.dimension,
                "preview": result.embeddings[:3],
                "info": embedding.get_embedding_info()
            }
            
            print(f"  Dimension: {result.dimension}")
            print(f"  Info: {embedding.get_embedding_info()}")
            print("  ✅ Success")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
            results[description] = {"error": str(e)}
        
        print()
    
    # Summary
    print("Comparison Summary:")
    print("-" * 20)
    for model, data in results.items():
        if "error" not in data:
            print(f"{model}: {data['dimension']}D embeddings")
        else:
            print(f"{model}: Failed ({data['error']})")


def list_available_models():
    """List all available embedding configurations."""
    print("\n=== Available Embedding Models ===\n")
    
    configs = list_embedding_configs()
    
    print(f"Total configurations available: {len(configs)}\n")
    
    for config_name in configs:
        try:
            config = get_embedding_config(config_name)
            print(f"• {config_name}")
            print(f"  Type: {config.type}")
            if config.model_name:
                print(f"  Model: {config.model_name}")
            elif config.model:
                print(f"  Model: {config.model}")
            if config.api_key:
                print(f"  Requires API key: Yes")
            print()
        except Exception as e:
            print(f"• {config_name}: Error loading config ({str(e)})")


def main():
    """Main demo function."""
    print("Embeddings Module Standalone Demo")
    print("Demonstrates embedding functionality with Chonkie integration")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
        
        if demo_type == "single":
            demo_single_embedding()
        elif demo_type == "batch":
            demo_batch_embedding()
        elif demo_type == "functional":
            demo_functional_interface()
        elif demo_type == "compare":
            demo_embedding_comparison()
        elif demo_type == "list":
            list_available_models()
        elif demo_type == "all":
            demo_single_embedding()
            demo_batch_embedding()
            demo_functional_interface()
            demo_embedding_comparison()
            list_available_models()
        else:
            print(f"Unknown demo type: {demo_type}")
            print("Available options: single, batch, functional, compare, list, all")
    else:
        # Default: run basic demos
        print("\nRunning basic embedding demos by default.")
        print("Use 'python demo_embeddings.py [single|batch|functional|compare|list|all]' for specific demos.")
        demo_single_embedding()
        demo_batch_embedding()
    
    print("\n" + "=" * 60)
    print("Embeddings demo completed!")
    print("Try other modes:")
    print("  python demo_embeddings.py single      # Single text embedding")
    print("  python demo_embeddings.py batch       # Batch embedding")
    print("  python demo_embeddings.py functional  # Functional interface")
    print("  python demo_embeddings.py compare     # Compare models")
    print("  python demo_embeddings.py list        # List available models")
    print("  python demo_embeddings.py all         # Run all demos")


if __name__ == "__main__":
    main()