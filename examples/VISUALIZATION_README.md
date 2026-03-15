# RAG Chunking Visualization System

A comprehensive visualization system for analyzing and comparing different chunking strategies using Chonkie's viz module.

## Features

### ✅ **Complete Visualization Suite**

1. **Terminal Visualizations**: Rich colored output showing chunk boundaries and statistics
2. **HTML Generation**: Interactive HTML files with color-coded chunks for detailed analysis  
3. **Experiment Reports**: Automated markdown reports with comparison tables and analysis
4. **Configuration-Driven**: Type-safe, immutable configuration for all visualization settings

### ✅ **Visualization Types**

- **Individual Chunker Visualization**: Analyze single chunking strategies
- **Chunker Comparisons**: Side-by-side comparison of multiple chunkers
- **Full Experiments**: Complete experimental workflows with reports and data export
- **Custom Configurations**: Flexible preset system for different use cases

### ✅ **File Structure**

```
rag/
├── visualization/
│   ├── __init__.py           # Main visualization exports
│   ├── chunker_viz.py        # ChunkerVisualizer class and functions
│   └── experiment_viz.py     # ExperimentVisualizer for full experiments
├── config/
│   ├── visualization_config.py  # VisualizationConfig dataclasses
│   └── ...                  # Other config modules
├── demo_visualizations.py   # Comprehensive demo script
├── visualization_example.py # Simple usage examples
└── requirements.txt         # Updated with viz dependencies
```

## Quick Start

### 1. Basic Terminal Visualization

```python
from visualization import ChunkerVisualizer
from chunkers import ChunkerFactory
from config import ChunkingConfig

# Create visualizer
viz = ChunkerVisualizer(theme="pastel")

# Configure chunker
config = ChunkingConfig(type="token", chunk_size=512, chunk_overlap=50)
chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())

# Visualize chunks
text = "Your text here..."
result = viz.visualize_chunks(chunker, text, "Token Chunking Example")
```

### 2. Generate HTML Visualizations

```python
# Save as HTML file
html_file = viz.save_chunks_html(chunker, text, "my_chunking.html")
print(f"Saved: {html_file}")
# Open the HTML file in your browser to see interactive visualization
```

### 3. Compare Multiple Chunkers

```python
from visualization import visualize_chunking_comparison
from config import ChunkingConfig

# Define chunkers to compare
configs = [
    ChunkingConfig(type="token", chunk_size=1024, chunk_overlap=100),
    ChunkingConfig(type="sentence", chunk_size=1024), 
    ChunkingConfig(type="recursive", chunk_size=1024)
]

# Compare them visually
results = visualize_chunking_comparison(configs, text, theme="pastel")
```

### 4. Full Experiment with Reports

```python
from visualization.experiment_viz import ExperimentVisualizer
from config import ExperimentConfig, ChunkingConfig

# Create experiment config
config = ExperimentConfig(
    name="Chunking Analysis",
    description="Compare chunking strategies",
    chunking=ChunkingConfig(type="recursive", chunk_size=1024)
)

# Run experiment
exp_viz = ExperimentVisualizer("my_experiment")
result = exp_viz.run_chunking_experiment(config, text, 
                                       alternative_configs=["token_small", "sentence_balanced"])

# Generates:
# - HTML visualizations for each chunker
# - Markdown report with statistics and analysis  
# - JSON data file with all results
# - Experiment summary
```

## Demo Scripts

### Run Comprehensive Demo
```bash
# Test all visualization features
python demo_visualizations.py all

# Individual demos
python demo_visualizations.py basic       # Terminal visualizations
python demo_visualizations.py compare     # Chunker comparisons 
python demo_visualizations.py html        # HTML file generation
python demo_visualizations.py experiment  # Full experiment workflow
```

### Simple Example
```bash
# Complete workflow example
python visualization_example.py
```

## Configuration Presets

The system includes predefined visualization configurations:

- **`minimal`**: Terminal-only, no HTML generation
- **`standard`**: Terminal + HTML with basic features
- **`comprehensive`**: Full features including statistics and reports
- **`research_mode`**: Enhanced analysis with comparison charts
- **`export_only`**: HTML generation only, no terminal output

```python
from config import get_visualization_preset

# Use predefined configuration
viz_config = get_visualization_preset("comprehensive")
```

## Generated Files

### HTML Visualizations
- Interactive color-coded chunk visualization
- Chunk boundaries and token counts
- Embedded CSS for standalone viewing
- Hippo emoji favicon (courtesy of Chonkie 🦛)

### Experiment Reports  
- Markdown reports with comparison tables
- Chunk statistics and distributions
- Links to all generated visualizations
- Structured analysis of different chunkers

### Data Files
- JSON export of all chunk data
- Complete experiment metadata
- Reproducible experiment configurations

## Example Output Structure

After running experiments, you'll find:
```
experiments/
└── my_experiment_20250913_123456/
    ├── visualizations/           # HTML files for each chunker
    ├── reports/                  # Markdown analysis reports  
    ├── data/                     # JSON data exports
    └── experiment_summary.json   # Overall experiment metadata
```

## Dependencies

Key visualization dependencies (automatically installed):
- `chonkie[viz]` - Core chunking and visualization 
- `rich` - Terminal colored output
- `markdown-it-py` - Markdown processing
- `pygments` - Syntax highlighting

## Visualization Themes

Currently supported themes:
- **`pastel`** - Default soft color scheme (currently the only theme supported by Chonkie)

## Use Cases

Perfect for:
- 🔬 **Research**: Analyzing different chunking strategies
- 📊 **Comparison**: Side-by-side chunker evaluation  
- 📚 **Documentation**: Creating visual guides and examples
- 🧪 **Experimentation**: Testing chunking parameters
- 📈 **Analysis**: Understanding chunk distribution and boundaries

---

**Ready to visualize your chunking experiments!** 🎨📊

Start with `python demo_visualizations.py basic` to see the terminal visualizations, then try `python demo_visualizations.py html` to generate interactive HTML files!