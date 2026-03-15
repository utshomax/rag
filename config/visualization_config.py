"""
Configuration classes for visualization settings.
Provides type-safe configuration for chunking visualizations.
"""

from dataclasses import dataclass
from typing import Optional, List


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuration for visualization settings."""
    
    # Enable/disable visualization features
    enable_terminal_viz: bool = True
    enable_html_generation: bool = True
    generate_comparison_report: bool = True
    
    # Visual styling  
    theme: str = "pastel"  # Currently only "pastel" is supported by Chonkie
    
    # Output settings
    output_dir: str = "viz_output"
    save_individual_chunks: bool = True
    save_comparison_charts: bool = True
    
    # Report settings
    include_chunk_statistics: bool = True
    include_text_preview: bool = True
    preview_length: int = 100
    
    # HTML settings
    html_title_prefix: str = "Chunking Visualization"
    embed_css: bool = True
    
    def to_dict(self):
        """Convert to dictionary for serialization."""
        return {
            "enable_terminal_viz": self.enable_terminal_viz,
            "enable_html_generation": self.enable_html_generation,
            "generate_comparison_report": self.generate_comparison_report,
            "theme": self.theme,
            "output_dir": self.output_dir,
            "save_individual_chunks": self.save_individual_chunks,
            "save_comparison_charts": self.save_comparison_charts,
            "include_chunk_statistics": self.include_chunk_statistics,
            "include_text_preview": self.include_text_preview,
            "preview_length": self.preview_length,
            "html_title_prefix": self.html_title_prefix,
            "embed_css": self.embed_css,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "VisualizationConfig":
        """Create config from dictionary."""
        return cls(**data)


# Predefined visualization configurations
VISUALIZATION_PRESETS = {
    "minimal": VisualizationConfig(
        enable_terminal_viz=True,
        enable_html_generation=False,
        generate_comparison_report=False,
        theme="pastel"
    ),
    
    "standard": VisualizationConfig(
        enable_terminal_viz=True,
        enable_html_generation=True,
        generate_comparison_report=True,
        theme="pastel",
        save_individual_chunks=True
    ),
    
    "comprehensive": VisualizationConfig(
        enable_terminal_viz=True,
        enable_html_generation=True,
        generate_comparison_report=True,
        theme="pastel",
        save_individual_chunks=True,
        save_comparison_charts=True,
        include_chunk_statistics=True,
        include_text_preview=True
    ),
    
    "research_mode": VisualizationConfig(
        theme="pastel",
        enable_terminal_viz=True,
        enable_html_generation=True,
        generate_comparison_report=True,
        include_chunk_statistics=True,
        save_comparison_charts=True
    ),
    
    "export_only": VisualizationConfig(
        enable_terminal_viz=False,
        enable_html_generation=True,
        generate_comparison_report=True,
        save_individual_chunks=True,
        save_comparison_charts=True
    )
}


def get_visualization_preset(name: str) -> VisualizationConfig:
    """Get a predefined visualization configuration."""
    if name not in VISUALIZATION_PRESETS:
        available = ", ".join(VISUALIZATION_PRESETS.keys())
        raise ValueError(f"Unknown visualization preset: {name}. Available: {available}")
    return VISUALIZATION_PRESETS[name]