"""
Demo script showcasing chunking visualizations using Chonkie's viz module.
Demonstrates terminal output, HTML generation, and experiment comparisons.
"""

import sys
from pathlib import Path

from visualization import ChunkerVisualizer, visualize_chunking_comparison, save_chunking_comparison
from visualization.experiment_viz import ExperimentVisualizer
from config.examples import get_chunker_example, get_experiment_example
from config.chunking_configs import ChunkingConfig


# Sample texts for different visualization scenarios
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
        
        However, the rapid advancement of AI also raises important ethical considerations. 
        Issues such as algorithmic bias, privacy concerns, and the potential for job 
        displacement require careful attention from researchers, policymakers, and society 
        as a whole. Ensuring that AI systems are transparent, fair, and aligned with human 
        values is crucial for their responsible development and deployment.
        """,
    
    "technical": """
        The implementation of a distributed microservices architecture requires careful 
        consideration of service boundaries, data consistency, and inter-service communication. 
        Each microservice should have a single responsibility and own its data, following 
        the database-per-service pattern. This approach ensures loose coupling and high 
        cohesion within the system.
        
        Service discovery mechanisms enable dynamic registration and lookup of service 
        instances. Popular solutions include Consul, Eureka, and Kubernetes native service 
        discovery. Load balancing distributes requests across multiple service instances, 
        improving both performance and reliability.
        
        API gateways serve as entry points to the microservices ecosystem, handling 
        cross-cutting concerns such as authentication, rate limiting, and request routing. 
        They provide a unified interface to clients while abstracting the underlying 
        service complexity. Circuit breakers implement fault tolerance by preventing 
        cascading failures when downstream services become unavailable.
        """,
    
    "narrative": """
        The morning mist clung to the ancient oak trees as Sarah made her way down the 
        winding forest path. Each step brought her deeper into the heart of the woodland, 
        where shafts of golden sunlight pierced through the canopy above. The air was 
        thick with the scent of moss and wild flowers, and somewhere in the distance, 
        a stream bubbled over smooth stones.
        
        She had been walking for nearly an hour when she first heard the sound – a low, 
        melodic humming that seemed to emanate from the very trees themselves. At first, 
        she thought it might be the wind rustling through the leaves, but as she paused 
        to listen more carefully, the melody became clearer and more distinct.
        
        Following the sound, Sarah left the main path and ventured into a grove where 
        the trees grew in perfect circles. In the center of the largest circle stood 
        an ancient stone carved with symbols she had never seen before. The humming 
        grew stronger as she approached, and she realized with wonder that the stone 
        itself was the source of the mysterious music.
        """
}


def demo_basic_visualization():
    """Demonstrate basic chunker visualization."""
    print("\n" + "="*80)
    print("DEMO 1: Basic Chunker Visualization")
    print("="*80)
    
    viz = ChunkerVisualizer(theme="pastel")
    
    # Test with different chunkers
    chunker_configs = [
        ("token_small", "academic"),
        ("sentence_balanced", "narrative"),
        ("recursive_default", "technical")
    ]
    
    for config_name, text_type in chunker_configs:
        config = get_chunker_example(config_name)
        from chunkers import ChunkerFactory
        chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
        
        text = SAMPLE_TEXTS[text_type].strip()
        viz.visualize_chunks(
            chunker, 
            text, 
            title=f"{config_name.title()} on {text_type.title()} Text"
        )


def demo_chunker_comparison():
    """Demonstrate chunker comparison visualization."""
    print("\n" + "="*80)
    print("DEMO 2: Chunker Comparison")
    print("="*80)
    
    # Compare different chunking strategies on the same text
    configs = [
        ChunkingConfig(type="token", chunk_size=1024, chunk_overlap=100),
        ChunkingConfig(type="sentence", chunk_size=1024),
        ChunkingConfig(type="recursive", chunk_size=1024),
    ]
    
    text = SAMPLE_TEXTS["academic"].strip()
    
    print("Comparing chunking strategies on academic text:")
    results = visualize_chunking_comparison(configs, text, theme="pastel")
    
    return results


def demo_html_generation():
    """Demonstrate HTML visualization generation."""
    print("\n" + "="*80)
    print("DEMO 3: HTML Visualization Generation")
    print("="*80)
    
    # Generate HTML files for different chunkers
    configs = [
        get_chunker_example("token_small"),
        get_chunker_example("sentence_balanced"),
        get_chunker_example("recursive_default")
    ]
    
    text = SAMPLE_TEXTS["technical"].strip()
    
    saved_files = save_chunking_comparison(
        configs, 
        text, 
        output_dir="demo_viz_output",
        theme="pastel"
    )
    
    print(f"\nGenerated {len(saved_files)} HTML visualization files:")
    for file_path in saved_files:
        print(f"  - {file_path}")
    
    return saved_files


def demo_experiment_visualization():
    """Demonstrate full experiment visualization."""
    print("\n" + "="*80)
    print("DEMO 4: Full Experiment Visualization")
    print("="*80)
    
    # Create experiment visualizer
    exp_viz = ExperimentVisualizer(
        experiment_name="chunking_comparison_demo",
        output_dir="demo_experiments",
        theme="pastel"
    )
    
    # Run experiment with different configurations
    config = get_experiment_example("semantic_comparison")
    text = SAMPLE_TEXTS["academic"].strip()
    
    # Add alternative configurations to compare
    alternative_configs = ["token_small", "recursive_default", "sentence_balanced"]
    
    result = exp_viz.run_chunking_experiment(
        config, 
        text, 
        alternative_configs=alternative_configs
    )
    
    print(f"\nExperiment completed! Files generated:")
    print(f"  Data file: {result['data_file']}")
    print(f"  Report file: {result['report_file']}")
    print(f"  Visualizations: {len(result['visualization_files'])} HTML files")
    
    # Save experiment summary
    summary_file = exp_viz.save_experiment_summary()
    print(f"  Summary file: {summary_file}")
    
    return result


def demo_custom_experiment():
    """Demonstrate custom experiment setup."""
    print("\n" + "="*80)
    print("DEMO 5: Custom Experiment Setup")
    print("="*80)
    
    # Create custom experiment configuration
    from config.base_config import ExperimentConfig
    
    custom_config = ExperimentConfig(
        name="Custom Chunking Analysis",
        description="Analyzing different chunk sizes with token chunking",
        chunking=ChunkingConfig(type="token", chunk_size=2048, chunk_overlap=200),
        experiment_params={"focus": "chunk_size_analysis"}
    )
    
    exp_viz = ExperimentVisualizer(
        experiment_name="custom_chunk_analysis",
        output_dir="demo_experiments",
        theme="dark"  # Try different theme
    )
    
    # Test with narrative text
    text = SAMPLE_TEXTS["narrative"].strip()
    
    # Compare different chunk sizes
    alternative_configs = ["token_large"]  # This has different chunk size
    
    result = exp_viz.run_chunking_experiment(
        custom_config,
        text,
        alternative_configs=alternative_configs
    )
    
    print(f"\nCustom experiment completed!")
    print(f"Check the generated files in: {Path(result['data_file']).parent.parent}")
    
    return result


def main():
    """Main demo function."""
    print("RAG Chunking Visualization Demo")
    print("This script demonstrates visualization capabilities using Chonkie's viz module.")
    
    if len(sys.argv) > 1:
        demo_type = sys.argv[1].lower()
        
        if demo_type == "basic":
            demo_basic_visualization()
        elif demo_type == "compare":
            demo_chunker_comparison()
        elif demo_type == "html":
            demo_html_generation()
        elif demo_type == "experiment":
            demo_experiment_visualization()
        elif demo_type == "custom":
            demo_custom_experiment()
        elif demo_type == "all":
            demo_basic_visualization()
            demo_chunker_comparison()
            demo_html_generation()
            demo_experiment_visualization()
            demo_custom_experiment()
        else:
            print(f"Unknown demo type: {demo_type}")
            print("Available options: basic, compare, html, experiment, custom, all")
    else:
        # Default: run basic visualization
        print("\nRunning basic visualization demo by default.")
        print("Use 'python demo_visualizations.py [basic|compare|html|experiment|custom|all]' for other options.")
        demo_basic_visualization()
    
    print(f"\n{'='*80}")
    print("Demo completed! Try other modes:")
    print("  python demo_visualizations.py basic      # Terminal visualizations")
    print("  python demo_visualizations.py compare    # Compare multiple chunkers") 
    print("  python demo_visualizations.py html       # Generate HTML files")
    print("  python demo_visualizations.py experiment # Full experiment with reports")
    print("  python demo_visualizations.py custom     # Custom experiment setup")
    print("  python demo_visualizations.py all        # Run all demos")


if __name__ == "__main__":
    main()