"""
Enhanced chunker visualization using Chonkie's viz module.
Provides visualization for individual chunkers and comparisons between chunkers.
"""

import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from chonkie import Visualizer
from chunkers.base import BaseChunker, ChunkResult
from config.chunking_configs import ChunkingConfig


class ChunkerVisualizer:
    """Enhanced visualizer for chunking experiments."""
    
    def __init__(self, theme: str = "pastel", output_dir: str = "viz_output"):
        """
        Initialize the chunker visualizer.
        
        Args:
            theme: Visualization theme (pastel, dark, etc.)
            output_dir: Directory to save HTML visualizations
        """
        self.viz = Visualizer(theme=theme)
        self.theme = theme
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def visualize_chunks(self, chunker: BaseChunker, text: str, 
                        title: Optional[str] = None) -> ChunkResult:
        """
        Visualize chunks from a single chunker.
        
        Args:
            chunker: The chunker to use
            text: Text to chunk
            title: Optional title for display
            
        Returns:
            ChunkResult with chunks and metadata
        """
        result = chunker.chunk(text)
        
        if title:
            print(f"\n{'='*60}")
            print(f"{title}")
            print('='*60)
        
        info = chunker.get_chunker_info()
        print(f"Chunker: {info['type']}")
        print(f"Config: {info}")
        print(f"Total chunks: {len(result.chunks)}")
        print(f"Metadata: {result.metadata}")
        
        # Print visual representation
        print(f"\nVisual representation:")
        self.viz.print(result.chunks, text)
        
        return result
    
    def save_chunks_html(self, chunker: BaseChunker, text: str,
                        filename: Optional[str] = None,
                        title: Optional[str] = None) -> str:
        """
        Save chunker visualization as HTML file.
        
        Args:
            chunker: The chunker to use
            text: Text to chunk
            filename: Output filename (auto-generated if None)
            title: Title for the HTML page
            
        Returns:
            Path to saved HTML file
        """
        result = chunker.chunk(text)
        info = chunker.get_chunker_info()
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chunking_{info['type']}_{timestamp}.html"
        
        if title is None:
            title = f"Chunking Visualization - {info['type'].title()} Chunker"
        
        filepath = self.output_dir / filename
        self.viz.save(str(filepath), result.chunks, text, title)
        
        print(f"Saved visualization to: {filepath}")
        return str(filepath)
    
    def compare_chunkers(self, chunkers: List[BaseChunker], text: str,
                        titles: Optional[List[str]] = None) -> List[ChunkResult]:
        """
        Compare multiple chunkers visually.
        
        Args:
            chunkers: List of chunkers to compare
            text: Text to chunk with each chunker
            titles: Optional titles for each chunker
            
        Returns:
            List of ChunkResult objects
        """
        results = []
        
        print(f"\n{'='*80}")
        print(f"CHUNKER COMPARISON")
        print('='*80)
        print(f"Text length: {len(text)} characters")
        
        for i, chunker in enumerate(chunkers):
            title = titles[i] if titles and i < len(titles) else f"Chunker {i+1}"
            result = self.visualize_chunks(chunker, text, title)
            results.append(result)
            
            if i < len(chunkers) - 1:  # Add separator between chunkers
                print(f"\n{'-'*40}")
        
        # Summary comparison
        print(f"\n{'='*80}")
        print("COMPARISON SUMMARY")
        print('='*80)
        
        for i, (chunker, result) in enumerate(zip(chunkers, results)):
            info = chunker.get_chunker_info()
            title = titles[i] if titles and i < len(titles) else f"Chunker {i+1}"
            avg_tokens = sum(chunk.token_count for chunk in result.chunks) / len(result.chunks)
            
            print(f"{title}:")
            print(f"  Type: {info['type']}")
            print(f"  Total chunks: {len(result.chunks)}")
            print(f"  Avg tokens per chunk: {avg_tokens:.1f}")
            
            if result.chunks:
                chunk_sizes = [chunk.token_count for chunk in result.chunks]
                print(f"  Chunk size range: {min(chunk_sizes)} - {max(chunk_sizes)} tokens")
        
        return results


def visualize_chunking_comparison(configs: List[ChunkingConfig], text: str,
                                theme: str = "pastel") -> List[ChunkResult]:
    """
    Functional interface to compare chunking configurations.
    
    Args:
        configs: List of chunking configurations
        text: Text to chunk
        theme: Visualization theme
        
    Returns:
        List of ChunkResult objects
    """
    from chunkers import ChunkerFactory
    
    viz = ChunkerVisualizer(theme=theme)
    chunkers = []
    titles = []
    
    for config in configs:
        chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
        chunkers.append(chunker)
        titles.append(f"{config.type.title()} ({config.chunk_size} tokens)")
    
    return viz.compare_chunkers(chunkers, text, titles)


def save_chunking_comparison(configs: List[ChunkingConfig], text: str,
                           output_dir: str = "viz_output",
                           theme: str = "pastel") -> List[str]:
    """
    Save comparison of chunking configurations as HTML files.
    
    Args:
        configs: List of chunking configurations
        text: Text to chunk
        output_dir: Directory to save HTML files
        theme: Visualization theme
        
    Returns:
        List of paths to saved HTML files
    """
    from chunkers import ChunkerFactory
    
    viz = ChunkerVisualizer(theme=theme, output_dir=output_dir)
    saved_files = []
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for i, config in enumerate(configs):
        chunker = ChunkerFactory.create_chunker(config.type, **config.get_chunker_kwargs())
        filename = f"comparison_{config.type}_{timestamp}_{i+1}.html"
        title = f"Chunking Comparison - {config.type.title()} Chunker"
        
        filepath = viz.save_chunks_html(chunker, text, filename, title)
        saved_files.append(filepath)
    
    return saved_files