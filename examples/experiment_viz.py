"""
Experiment-level visualization for RAG chunking experiments.
Provides comprehensive visualization and analysis tools.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import json

# Chunker imports are used dynamically via ChunkerFactory
from config.base_config import ExperimentConfig
from .chunker_viz import ChunkerVisualizer


class ExperimentVisualizer:
    """Comprehensive visualizer for chunking experiments."""
    
    def __init__(self, experiment_name: str, output_dir: str = "experiments",
                 theme: str = "pastel"):
        """
        Initialize experiment visualizer.
        
        Args:
            experiment_name: Name of the experiment
            output_dir: Base directory for experiment outputs
            theme: Visualization theme
        """
        self.experiment_name = experiment_name
        self.theme = theme
        
        # Create experiment-specific directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = Path(output_dir) / f"{experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.viz_dir = self.experiment_dir / "visualizations"
        self.data_dir = self.experiment_dir / "data"
        self.reports_dir = self.experiment_dir / "reports"
        
        for subdir in [self.viz_dir, self.data_dir, self.reports_dir]:
            subdir.mkdir(exist_ok=True)
        
        self.chunker_viz = ChunkerVisualizer(theme=theme, output_dir=str(self.viz_dir))
        
        # Track experiment data
        self.experiment_data = {
            "name": experiment_name,
            "timestamp": timestamp,
            "theme": theme,
            "results": []
        }
    
    def run_chunking_experiment(self, config: ExperimentConfig, text: str,
                              alternative_configs: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run a complete chunking experiment with visualization.
        
        Args:
            config: Main experiment configuration
            text: Text to use for the experiment
            alternative_configs: List of alternative config names to compare
            
        Returns:
            Dictionary with experiment results and paths
        """
        from chunkers import ChunkerFactory
        from config.examples import get_chunker_example
        
        print(f"\n{'='*80}")
        print(f"RUNNING EXPERIMENT: {config.name}")
        print('='*80)
        print(f"Description: {config.description}")
        print(f"Text length: {len(text)} characters")
        
        # Main chunker
        main_chunker = ChunkerFactory.create_chunker(
            config.chunking.type, 
            **config.chunking.get_chunker_kwargs()
        )
        
        chunkers_to_test = [main_chunker]
        config_names = [config.chunking.type]
        
        # Add alternative configurations if provided
        if alternative_configs:
            for alt_name in alternative_configs:
                try:
                    alt_config = get_chunker_example(alt_name)
                    alt_chunker = ChunkerFactory.create_chunker(
                        alt_config.type,
                        **alt_config.get_chunker_kwargs()
                    )
                    chunkers_to_test.append(alt_chunker)
                    config_names.append(alt_name)
                except Exception as e:
                    print(f"Warning: Could not load alternative config '{alt_name}': {e}")
        
        # Run comparison
        titles = [f"{name} Chunker" for name in config_names]
        results = self.chunker_viz.compare_chunkers(chunkers_to_test, text, titles)
        
        # Save individual HTML visualizations
        saved_files = []
        for i, (chunker, result, name) in enumerate(zip(chunkers_to_test, results, config_names)):
            filename = f"{config.name.lower().replace(' ', '_')}_{name}_{i+1}.html"
            title = f"{config.name} - {name.title()} Chunker"
            filepath = self.chunker_viz.save_chunks_html(chunker, text, filename, title)
            saved_files.append(filepath)
        
        # Save experiment data
        experiment_result = {
            "config": config.to_dict(),
            "text_length": len(text),
            "alternative_configs": alternative_configs or [],
            "results": [
                {
                    "chunker_type": config_names[i],
                    "total_chunks": len(result.chunks),
                    "metadata": result.metadata,
                    "chunks": [
                        {
                            "text": chunk.text,
                            "token_count": chunk.token_count,
                            "start_index": chunk.start_index,
                            "end_index": chunk.end_index
                        }
                        for chunk in result.chunks
                    ]
                }
                for i, result in enumerate(results)
            ],
            "visualizations": saved_files,
            "timestamp": datetime.now().isoformat()
        }
        
        # Save to JSON
        data_file = self.data_dir / f"{config.name.lower().replace(' ', '_')}_data.json"
        with open(data_file, 'w') as f:
            json.dump(experiment_result, f, indent=2)
        
        # Generate summary report
        report_file = self.generate_experiment_report(experiment_result)
        
        self.experiment_data["results"].append(experiment_result)
        
        return {
            "experiment_result": experiment_result,
            "data_file": str(data_file),
            "report_file": str(report_file),
            "visualization_files": saved_files
        }
    
    def generate_experiment_report(self, experiment_result: Dict[str, Any]) -> str:
        """
        Generate a markdown report for the experiment.
        
        Args:
            experiment_result: Result dictionary from run_chunking_experiment
            
        Returns:
            Path to the generated markdown report
        """
        config_data = experiment_result["config"]
        results = experiment_result["results"]
        
        report_content = f"""# Chunking Experiment Report

## Experiment Details
- **Name**: {config_data["name"]}
- **Description**: {config_data["description"]}
- **Date**: {experiment_result["timestamp"]}
- **Text Length**: {experiment_result["text_length"]} characters

## Configuration
- **Primary Chunker**: {config_data["chunking"]["type"]}
- **Chunk Size**: {config_data["chunking"]["chunk_size"]}
- **Alternative Configs**: {experiment_result.get("alternative_configs", [])}

## Results Summary

| Chunker | Total Chunks | Avg Tokens/Chunk | Token Range |
|---------|--------------|------------------|-------------|
"""
        
        for result in results:
            chunks = result["chunks"]
            avg_tokens = sum(c["token_count"] for c in chunks) / len(chunks)
            token_counts = [c["token_count"] for c in chunks]
            min_tokens = min(token_counts)
            max_tokens = max(token_counts)
            
            report_content += f"| {result['chunker_type']} | {result['total_chunks']} | {avg_tokens:.1f} | {min_tokens}-{max_tokens} |\n"
        
        report_content += f"""
## Detailed Analysis

### Chunk Distribution
"""
        
        for result in results:
            report_content += f"""
#### {result['chunker_type'].title()} Chunker
- **Total Chunks**: {result['total_chunks']}
- **Metadata**: {result['metadata']}

**First 3 chunks preview**:
"""
            for i, chunk in enumerate(result['chunks'][:3]):
                preview = chunk['text'][:100] + "..." if len(chunk['text']) > 100 else chunk['text']
                report_content += f"""
{i+1}. **Tokens**: {chunk['token_count']}, **Range**: {chunk['start_index']}-{chunk['end_index']}  
   *Text*: "{preview}"
"""
        
        report_content += f"""
## Visualizations

The following HTML visualizations were generated:
"""
        
        for viz_file in experiment_result["visualizations"]:
            filename = Path(viz_file).name
            report_content += f"- [{filename}](./{Path(viz_file).relative_to(self.experiment_dir)})\n"
        
        report_content += f"""
## Files Generated

- **Data**: {Path(experiment_result.get('data_file', '')).name}
- **Report**: This file
- **Visualizations**: {len(experiment_result['visualizations'])} HTML files

---
*Generated by RAG Chunking Experiment System*
"""
        
        # Save report
        report_file = self.reports_dir / f"{config_data['name'].lower().replace(' ', '_')}_report.md"
        with open(report_file, 'w') as f:
            f.write(report_content)
        
        print(f"Generated experiment report: {report_file}")
        return str(report_file)
    
    def save_experiment_summary(self) -> str:
        """
        Save overall experiment summary.
        
        Returns:
            Path to summary file
        """
        summary_file = self.experiment_dir / "experiment_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(self.experiment_data, f, indent=2)
        
        return str(summary_file)