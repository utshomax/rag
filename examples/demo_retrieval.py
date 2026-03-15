"""
Demo script for retrieval module using LlamaIndex.
Shows how to use LlamaIndex for semantic retrieval of chunks.
"""

import sys
from chunkers import ChunkerFactory
from retrieval import (
    retrieve_chunks_functional,
    create_retriever_from_chunks,
    retrieve_chunks,
    is_available
)


# Sample documents for testing retrieval
SAMPLE_DOCUMENTS = [
    """
    Machine Learning Fundamentals
    
    Machine learning is a subset of artificial intelligence that focuses on the development 
    of algorithms and statistical models. These systems can automatically improve their 
    performance on a specific task through experience, without being explicitly programmed 
    for every scenario. The three main types are supervised, unsupervised, and reinforcement learning.
    """,
    
    """
    Deep Learning Revolution
    
    Deep learning has revolutionized artificial intelligence by using neural networks with 
    multiple layers to model complex patterns in data. This approach has led to breakthrough 
    advances in computer vision, natural language processing, and speech recognition.
    Convolutional Neural Networks (CNNs) excel at image tasks, while Transformers have 
    transformed natural language processing.
    """,
    
    """
    Natural Language Processing Applications
    
    Natural language processing (NLP) enables computers to understand, interpret, and 
    generate human language. Modern NLP applications include machine translation, 
    sentiment analysis, chatbots, and text summarization. The field has been transformed 
    by transformer architectures and large language models like GPT and BERT.
    """,
    
    """
    Computer Vision Advances
    
    Computer vision allows machines to interpret and understand visual information from 
    the world. Key applications include object detection, image classification, facial 
    recognition, and autonomous vehicle navigation. Convolutional neural networks have 
    been particularly successful in advancing computer vision capabilities.
    """,
    
    """
    AI Ethics and Responsibility
    
    As artificial intelligence systems become more powerful and widespread, questions of 
    ethics and responsibility become increasingly important. Issues include algorithmic 
    bias, privacy concerns, job displacement, and the need for transparency in AI 
    decision-making. Responsible AI development requires careful consideration of these factors.
    """
]


def create_sample_chunks():
    """Create sample chunks for testing retrieval methods."""
    print("Creating sample chunks from documents...")
    
    # Create chunker
    chunker = ChunkerFactory.create_chunker("sentence", chunk_size=2)  # 2 sentences per chunk
    
    all_chunks = []
    for i, doc in enumerate(SAMPLE_DOCUMENTS):
        chunk_result = chunker.chunk(doc.strip())
        print(f"  Document {i+1}: {len(chunk_result.chunks)} chunks")
        all_chunks.extend(chunk_result.chunks)
    
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks


def demo_functional_retrieval():
    """Demonstrate functional retrieval interface."""
    print("\n=== Functional Retrieval Demo ===\n")
    
    if not is_available():
        print("❌ LlamaIndex is not available. Please install it with: pip install llama-index")
        return
    
    # Create sample chunks
    chunks = create_sample_chunks()
    
    # Test queries
    test_queries = [
        "deep learning neural networks",
        "natural language processing applications",
        "computer vision image recognition",
        "AI ethics and responsibility"
    ]
    
    print("\nTesting functional retrieval interface:")
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        
        result = retrieve_chunks_functional(chunks, query, top_k=2)
        
        if result.success:
            print(f"✅ Found {len(result.chunks)} results:")
            for i, chunk in enumerate(result.chunks, 1):
                preview = chunk.text.replace('\n', ' ').strip()[:80] + "..."
                score = result.scores[i-1] if result.scores and len(result.scores) >= i else "N/A"
                print(f"  {i}. Score: {score} - {preview}")
        else:
            print(f"❌ Error: {result.message}")


def demo_retriever_object():
    """Demonstrate retriever object usage."""
    print("\n=== Retriever Object Demo ===\n")
    
    if not is_available():
        print("❌ LlamaIndex is not available.")
        return
    
    # Create sample chunks
    chunks = create_sample_chunks()
    
    # Create retriever
    print("Creating LlamaIndex retriever...")
    retriever = create_retriever_from_chunks(chunks, top_k=3)
    
    if retriever is None:
        print("❌ Failed to create retriever")
        return
    
    print("✅ Retriever created successfully")
    
    # Test different types of queries
    test_queries = [
        "machine learning algorithms and models",
        "transformer architecture in NLP", 
        "ethical concerns in artificial intelligence"
    ]
    
    print("\nTesting retriever object:")
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        
        result = retrieve_chunks(retriever, query)
        
        if result.success:
            print(f"✅ Retrieved {len(result.chunks)} chunks:")
            for i, chunk in enumerate(result.chunks, 1):
                preview = chunk.text.replace('\n', ' ').strip()[:60] + "..."
                print(f"  {i}. {preview}")
        else:
            print(f"❌ Error: {result.message}")


def demo_availability_check():
    """Demonstrate availability checking."""
    print("\n=== Availability Check ===\n")
    
    available = is_available()
    print(f"LlamaIndex available: {'✅ Yes' if available else '❌ No'}")
    
    if available:
        print("Ready to use LlamaIndex for retrieval!")
        
        # Test with minimal example
        chunks = create_sample_chunks()[:5]  # Use just first 5 chunks
        result = retrieve_chunks_functional(chunks, "machine learning", top_k=1)
        
        if result.success and result.chunks:
            print(f"Quick test successful: Found '{result.chunks[0].text[:50]}...'")
        else:
            print("Quick test failed")
    else:
        print("Install LlamaIndex to enable retrieval functionality:")
        print("  pip install llama-index")


def main():
    """Main demo function."""
    print("Retrieval Module with LlamaIndex")
    print("Simple semantic retrieval using LlamaIndex vector similarity")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
        
        if demo_type == "functional":
            demo_functional_retrieval()
        elif demo_type == "object":
            demo_retriever_object()
        elif demo_type == "check":
            demo_availability_check()
        elif demo_type == "all":
            demo_availability_check()
            demo_functional_retrieval() 
            demo_retriever_object()
        else:
            print(f"Unknown demo type: {demo_type}")
            print("Available options: functional, object, check, all")
    else:
        # Default: run availability check and functional demo
        print("\nRunning basic retrieval demos.")
        print("Use 'python demo_retrieval.py [functional|object|check|all]' for specific demos.")
        demo_availability_check()
        if is_available():
            demo_functional_retrieval()
    
    print("\n" + "=" * 60)
    print("Retrieval demo completed!")
    print("Available modes:")
    print("  python demo_retrieval.py functional  # Functional interface")
    print("  python demo_retrieval.py object      # Retriever object usage")
    print("  python demo_retrieval.py check       # Availability check")
    print("  python demo_retrieval.py all         # Run all demos")


if __name__ == "__main__":
    main()