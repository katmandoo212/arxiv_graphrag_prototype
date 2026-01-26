#!/usr/bin/env python3
"""
Script 09: Search arXiv papers using vector similarity search.

This script provides a CLI interface for searching papers using
Ollama embeddings and Neo4j vector similarity search.

Usage:
    python scripts/09_search_papers.py "machine learning"
    python scripts/09_search_papers.py "deep learning" --model mxbai-embed-large
    python scripts/09_search_papers.py "neural networks" --category cs.AI
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from neo4j import GraphDatabase

# Import the embedder module we created
import sys
sys.path.insert(0, str(Path(__file__).parent))
from ollama_embedder import OllamaEmbedder


class PaperSearcher:
    """Search papers using vector similarity in Neo4j."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        ollama_url: str = "http://localhost:11434",
        config_path: Optional[str] = None,
    ):
        """
        Initialize the paper searcher.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            ollama_url: Ollama API URL
            config_path: Path to search configuration file
        """
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.ollama = OllamaEmbedder(base_url=ollama_url)

        # Load search configuration
        if config_path:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}

    def close(self):
        """Close Neo4j driver and Ollama session."""
        self.driver.close()
        self.ollama.close()