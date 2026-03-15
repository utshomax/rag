"""
Demo script to test all Chonkie chunkers with the unified interface.
Verifies that all chunkers work correctly and shows their capabilities.
"""

import sys
from chunkers import ChunkerFactory
from config.examples import CHUNKER_EXAMPLES, get_chunker_example


# Sample texts for testing different chunkers
SAMPLE_TEXTS = {
    "academic": """
        Artificial intelligence (AI) has become one of the most transformative technologies 
        of the 21st century. Machine learning, a subset of AI, enables computers to learn 
        and improve from experience without being explicitly programmed. Deep learning, 
        which uses neural networks with multiple layers, has revolutionized areas such as 
        computer vision, natural language processing, and speech recognition.
        
        The development of transformer models, particularly attention mechanisms, has led 
        to breakthrough advances in language understanding. Models like GPT and BERT have 
        demonstrated remarkable capabilities in text generation, comprehension, and 
        reasoning tasks. These developments have practical applications in various fields 
        including healthcare, finance, autonomous vehicles, and scientific research.
        """,
    
    "code": """
def calculate_fibonacci(n: int) -> int:
    '''Calculate the nth Fibonacci number using dynamic programming.'''
    if n <= 1:
        return n
    
    # Initialize base cases
    prev_prev = 0
    prev = 1
    
    # Calculate iteratively to avoid recursion overhead
    for i in range(2, n + 1):
        current = prev_prev + prev
        prev_prev = prev
        prev = current
    
    return prev

class MathUtils:
    '''Utility class for mathematical operations.'''
    
    @staticmethod
    def is_prime(num: int) -> bool:
        '''Check if a number is prime.'''
        if num < 2:
            return False
        
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                return False
        return True
    
    @staticmethod
    def factorial(n: int) -> int:
        '''Calculate factorial of n.'''
        if n <= 1:
            return 1
        return n * MathUtils.factorial(n - 1)
    """,
    
    "narrative": """
        The old lighthouse stood sentinel on the rocky coast, its weathered walls bearing 
        witness to countless storms. Sarah approached the heavy wooden door, her footsteps 
        echoing on the wet stones. Inside, dust motes danced in the late afternoon sunlight 
        that streamed through cracked windows.
        
        She climbed the spiral staircase, each step taking her further from the modern world 
        below. At the top, the lens room held secrets of the past - brass instruments, 
        faded logbooks, and the massive Fresnel lens that once guided ships to safety.
        
        As she opened the leather-bound journal on the desk, Sarah discovered her 
        great-grandfather's entries from decades ago. His careful handwriting told stories 
        of rescue missions, fierce gales, and the solitary life of a lighthouse keeper.
        """
}


def test_chunker(chunker_name: str, config_name: str, text_type: str) -> None:
    """Test a specific chunker configuration."""
    print(f"\n{'='*60}")
    print(f"Testing: {chunker_name} ({config_name}) on {text_type} text")
    print('='*60)
    
    try:
        # Get configuration and create chunker
        config = get_chunker_example(config_name)
        chunker_kwargs = config.get_chunker_kwargs()
        chunker = ChunkerFactory.create_chunker(config.type, **chunker_kwargs)
        
        # Get sample text
        text = SAMPLE_TEXTS[text_type]
        
        # Perform chunking
        result = chunker.chunk(text.strip())
        
        # Display results
        print(f"Chunker info: {chunker.get_chunker_info()}")
        print(f"Total chunks: {len(result.chunks)}")
        print(f"Metadata: {result.metadata}")
        
        print(f"\nFirst 3 chunks:")
        for i, chunk in enumerate(result.chunks[:3]):
            print(f"\nChunk {i+1}:")
            print(f"  Text: {chunk.text[:100]}...")
            print(f"  Token count: {chunk.token_count}")
            if hasattr(chunk, 'start_index'):
                print(f"  Start index: {chunk.start_index}")
            if hasattr(chunk, 'end_index'):
                print(f"  End index: {chunk.end_index}")
        
        if len(result.chunks) > 3:
            print(f"\n... and {len(result.chunks) - 3} more chunks")
            
        print("\n✅ Success!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


def run_basic_tests() -> None:
    """Run basic tests for chunkers that should work without external dependencies."""
    basic_tests = [
        ("Token Chunker", "token_small", "academic"),
        ("Sentence Chunker", "sentence_balanced", "narrative"), 
        ("Recursive Chunker", "recursive_default", "academic"),
    ]
    
    print("Running basic chunker tests...")
    print("These chunkers should work without external models/APIs")
    
    for chunker_name, config_name, text_type in basic_tests:
        test_chunker(chunker_name, config_name, text_type)


def run_advanced_tests() -> None:
    """Run tests for chunkers that require external models/APIs.""" 
    advanced_tests = [
        ("Semantic Chunker", "semantic_precise", "academic"),
        ("Late Chunker", "late_optimized", "narrative"),
    ]
    
    print(f"\n{'='*60}")
    print("Running advanced chunker tests...")  
    print("These may require downloading models or API keys")
    print('='*60)
    
    for chunker_name, config_name, text_type in advanced_tests:
        test_chunker(chunker_name, config_name, text_type)


def run_experimental_tests() -> None:
    """Run tests for experimental chunkers that may require special setup."""
    experimental_tests = [
        ("Code Chunker", "code_python", "code"),  # Requires chonkie[code]
        ("Neural Chunker", "neural_default", "academic"),
        # Note: Slumber chunker requires LLM API setup
        # ("Slumber Chunker", "slumber_intelligent", "narrative"),
    ]
    
    print(f"\n{'='*60}")
    print("Running experimental chunker tests...")
    print("These may require special configuration or may not work in all environments") 
    print('='*60)
    
    for chunker_name, config_name, text_type in experimental_tests:
        test_chunker(chunker_name, config_name, text_type)


def list_all_examples() -> None:
    """List all available chunker examples."""
    print("Available chunker configurations:")
    for name, config in CHUNKER_EXAMPLES.items():
        desc = config.extra_params.get('description', 'No description') if config.extra_params else 'No description'
        print(f"  {name}: {desc}")


def main():
    """Main demo function."""
    print("Chonkie Chunkers Demo")
    print("This script demonstrates all available chunkers with example configurations.")
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "list":
            list_all_examples()
            return
        elif mode == "basic":
            run_basic_tests()
            return
        elif mode == "advanced":
            run_advanced_tests()  
            return
        elif mode == "experimental":
            run_experimental_tests()
            return
        elif mode == "all":
            run_basic_tests()
            run_advanced_tests()
            run_experimental_tests()
            return
    
    # Default: run basic tests
    print("\nRunning basic tests by default.")
    print("Use 'python demo_chunkers.py [basic|advanced|experimental|all|list]' for other options.")
    run_basic_tests()
    
    print(f"\n{'='*60}")
    print("Demo completed! Try other modes:")
    print("  python demo_chunkers.py advanced    # Test semantic/late chunkers")
    print("  python demo_chunkers.py experimental # Test neural chunkers") 
    print("  python demo_chunkers.py all         # Test everything")
    print("  python demo_chunkers.py list        # List all configurations")


if __name__ == "__main__":
    main()