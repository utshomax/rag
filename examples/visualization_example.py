"""
Simple example demonstrating chunking visualization workflow.
Shows how to create experiments with visualization configuration.
"""

from config import ExperimentConfig, ChunkingConfig, VisualizationConfig, get_visualization_preset
from visualization import ChunkerVisualizer, ExperimentVisualizer


def main():
    """Demonstrate the complete visualization workflow."""
    
    # Sample text for testing
    text = """
    The rise of artificial intelligence has transformed numerous industries and continues 
    to reshape how we approach complex problems. Machine learning algorithms can now 
    process vast amounts of data to identify patterns that would be impossible for humans 
    to detect manually. Deep learning, in particular, has shown remarkable success in 
    areas such as computer vision, natural language processing, and speech recognition.
    
    However, as AI systems become more sophisticated, questions about transparency, 
    accountability, and bias become increasingly important. Ensuring that these systems 
    are fair, explainable, and aligned with human values is crucial for their widespread 
    adoption and societal benefit.
    """.strip()
    
    print("=== RAG Chunking Visualization Example ===\n")
    
    # Example 1: Simple chunker visualization
    print("1. Simple Chunker Visualization")
    print("-" * 40)
    
    viz = ChunkerVisualizer(theme="pastel")
    
    # Create a simple chunking config
    config = ChunkingConfig(type="token", chunk_size=512, chunk_overlap=50)
    
    from chunkers import ChunkerFactory
    chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
    
    # Visualize in terminal
    result = viz.visualize_chunks(chunker, text, "Token Chunking Example")
    
    # Save as HTML
    html_file = viz.save_chunks_html(chunker, text, "example_token_chunking.html")
    
    print(f"\nSaved HTML visualization: {html_file}\n")
    
    # Example 2: Experiment with visualization configuration
    print("2. Full Experiment with Visualization Config")
    print("-" * 40)
    
    # Create experiment config with visualization
    experiment_config = ExperimentConfig(
        name="Chunking Strategy Comparison",
        description="Compare different chunking strategies with comprehensive visualization",
        chunking=ChunkingConfig(type="recursive", chunk_size=1024),
        visualization=get_visualization_preset("comprehensive"),
        experiment_params={"focus": "strategy_comparison"}
    )
    
    # Run experiment
    exp_viz = ExperimentVisualizer(
        experiment_name="chunking_strategy_demo",
        theme=experiment_config.visualization.theme if experiment_config.visualization else "pastel"
    )
    
    # Run with alternative configurations
    alternatives = ["token_small", "sentence_balanced"]
    
    experiment_result = exp_viz.run_chunking_experiment(
        experiment_config, 
        text, 
        alternative_configs=alternatives
    )
    
    print(f"\nExperiment completed! Check the generated files:")
    print(f"  Report: {experiment_result['report_file']}")
    print(f"  Data: {experiment_result['data_file']}")
    print(f"  Visualizations: {len(experiment_result['visualization_files'])} HTML files")
    
    # Example 3: Different visualization configurations
    print(f"\n3. Different Visualization Configurations")
    print("-" * 40)
    
    # Test minimal vs comprehensive visualization
    configs = [
        ("minimal", "Minimal terminal-only visualization"),
        ("comprehensive", "Full visualization with all features")
    ]
    
    for preset_name, description in configs:
        print(f"\nTesting {preset_name} configuration: {description}")
        
        # Get visualization preset
        viz_config = get_visualization_preset(preset_name)
        
        if viz_config.enable_terminal_viz:
            theme_viz = ChunkerVisualizer(
                theme=viz_config.theme, 
                output_dir=f"viz_output_{preset_name}"
            )
            
            # Simple chunking for demo
            simple_config = ChunkingConfig(type="sentence", chunk_size=800)
            theme_chunker = ChunkerFactory.create_chunker(
                simple_config.type, 
                **simple_config.get_chunker_kwargs()
            )
            
            # Show brief visualization
            if viz_config.enable_terminal_viz:
                theme_result = theme_viz.visualize_chunks(
                    theme_chunker, 
                    text[:200] + "...",  # Shorter text for demo
                    f"Sentence Chunking - {preset_name.title()} Config"
                )
            
            # Save HTML if enabled
            if viz_config.enable_html_generation:
                theme_html = theme_viz.save_chunks_html(
                    theme_chunker, 
                    text[:200] + "...", 
                    f"chunking_{preset_name}_config.html",
                    f"Chunking Visualization - {preset_name.title()} Configuration"
                )
        else:
            print("  (Terminal visualization disabled for this configuration)")
    
    print(f"\n=== Visualization Demo Complete ===")
    print("Check the generated HTML files to see the visual representations!")
    print("Files are saved in:")
    print("  - viz_output/ (default)")
    print("  - viz_output_minimal/")  
    print("  - viz_output_comprehensive/")
    print("  - experiments/chunking_strategy_demo_*/")
    
    print("\nTo view HTML visualizations:")
    print("  - Open any .html file in your web browser")
    print("  - Each file shows chunks color-coded with boundaries and statistics")


if __name__ == "__main__":
    main()