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
import os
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
        self.logger = logging.getLogger(__name__)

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

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager, ensuring resources are cleaned up."""
        self.close()
        return False

    def embed_query(self, query: str, model_name: str) -> Optional[List[float]]:
        """
        Embed a search query using the specified model.

        Args:
            query: Search query text
            model_name: Model name (key from config, e.g., "nomic-embed-text-v2-moe")

        Returns:
            List of floats representing the embedding, or None on failure
        """
        # Get model configuration
        models = self.config.get("models", {})
        model_key = model_name.split(":")[0]  # Handle :latest suffix

        if model_key not in models:
            self.logger.error(f"Model {model_key} not found in configuration")
            return None

        model_config = models[model_key]
        ollama_model = model_config["name"]
        query_prefix = model_config.get("query_prefix")

        # Generate embedding with prefix
        return self.ollama.get_embedding(query, ollama_model, prefix=query_prefix)

    def search_by_embedding(
        self,
        query_embedding: List[float],
        model_name: str,
        top_k: int = 10,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search for papers using vector similarity.

        Args:
            query_embedding: Query embedding vector
            model_name: Model name (key from config)
            top_k: Number of results to return
            min_similarity: Minimum similarity score (0-1)

        Returns:
            List of result dictionaries with arxiv_id, title, abstract, score
        """
        # Get model configuration
        models = self.config.get("models", {})
        model_key = model_name.split(":")[0]

        if model_key not in models:
            self.logger = logging.getLogger("search")
            self.logger.error(f"Model {model_key} not found in configuration")
            return []

        model_config = models[model_key]
        index_name = model_config["index_name"]

        # Build Neo4j vector search query
        # Neo4j vector query syntax: queryNodes(index_name, k, vector)
        query = f"""
        CALL db.index.vector.queryNodes('{index_name}', $top_k, $embedding)
        YIELD node, score
        RETURN node.arxiv_id AS arxiv_id,
               node.title AS title,
               node.abstract AS abstract,
               node.submission_date AS published,
               node.primary_category AS category,
               score
        ORDER BY score DESC
        """

        params = {
            "embedding": query_embedding,
            "top_k": top_k
        }

        results = []
        with self.driver.session() as session:
            result = session.run(query, params)
            for record in result:
                results.append(dict(record))

        return results

    def search_chunks_by_embedding(
        self,
        query_embedding: List[float],
        model_name: str,
        top_k: int = 10,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search for chunks using vector similarity.

        Args:
            query_embedding: Query embedding vector
            model_name: Model name (key from config)
            top_k: Number of results to return
            min_similarity: Minimum similarity score (0-1)

        Returns:
            List of result dictionaries with chunk content, paper_id, index, score
        """
        # Get model configuration
        models = self.config.get("models", {})
        model_key = model_name.split(":")[0]

        if model_key not in models:
            self.logger = logging.getLogger("search")
            self.logger.error(f"Model {model_key} not found in configuration")
            return []

        model_config = models[model_key]
        chunk_index_name = model_config.get("chunk_index_name")

        if not chunk_index_name:
            self.logger = logging.getLogger("search")
            self.logger.error(f"Model {model_key} does not have a chunk_index_name configured")
            return []

        # Build Neo4j vector search query for chunks
        query = f"""
        CALL db.index.vector.queryNodes('{chunk_index_name}', $top_k, $embedding)
        YIELD node, score
        WITH node, score
        MATCH (p:Paper)-[r:HAS_CHUNK]->(node)
        RETURN node.chunk_id AS chunk_id,
               node.content AS content,
               node.index AS chunk_index,
               p.arxiv_id AS paper_id,
               p.title AS paper_title,
               p.primary_category AS category,
               score
        ORDER BY score DESC
        """

        params = {
            "embedding": query_embedding,
            "top_k": top_k
        }

        results = []
        with self.driver.session() as session:
            result = session.run(query, params)
            for record in result:
                results.append(dict(record))

        return results

    def search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        mode: str = "paper",
        top_k: Optional[int] = None,
        category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for papers or chunks by query.

        Args:
            query: Search query text
            model_name: Model name to use
            mode: Search mode - "paper" (default), "chunk", or "hybrid"
            top_k: Number of results to return (from config if not specified)
            category: Filter by arXiv category

        Returns:
            List of result dictionaries
        """
        # Get configuration values
        search_config = self.config.get("search", {})
        default_top_k = search_config.get("top_k", 10)
        min_similarity = search_config.get("min_similarity", 0.6)

        top_k = top_k if top_k is not None else default_top_k

        # Embed the query
        query_embedding = self.embed_query(query, model_name)
        if query_embedding is None:
            self.logger = logging.getLogger("search")
            self.logger.error("Failed to embed query")
            return []

        # Search based on mode
        if mode == "chunk":
            results = self.search_chunks_by_embedding(
                query_embedding=query_embedding,
                model_name=model_name,
                top_k=top_k,
                min_similarity=min_similarity
            )
        else:  # mode == "paper" (default)
            results = self.search_by_embedding(
                query_embedding=query_embedding,
                model_name=model_name,
                top_k=top_k,
                min_similarity=min_similarity
            )

        # Filter by category if specified
        if category:
            results = [r for r in results if r.get("category") == category]

        return results


def format_results(
    results: List[Dict[str, Any]],
    max_abstract_length: int = 200,
    truncate: bool = True
) -> List[Dict[str, Any]]:
    """
    Format search results for display.

    Args:
        results: List of search result dictionaries
        max_abstract_length: Maximum abstract length before truncation
        truncate: Whether to truncate long abstracts

    Returns:
        Formatted results with truncated abstracts if needed
    """
    formatted = []
    for result in results:
        formatted_result = dict(result)

        abstract = result.get("abstract", "")
        if abstract and truncate and len(abstract) > max_abstract_length:
            formatted_result["original_abstract_length"] = len(abstract)
            formatted_result["abstract"] = abstract[:max_abstract_length - 3] + "..."
        else:
            formatted_result["original_abstract_length"] = len(abstract)

        formatted.append(formatted_result)

    return formatted


def display_results(results: List[Dict[str, Any]], show_scores: bool = True, mode: str = "paper"):
    """
    Display search results to console.

    Args:
        results: List of search result dictionaries
        show_scores: Whether to show similarity scores
        mode: Search mode - "paper" or "chunk"
    """
    if not results:
        print("No results found.")
        return

    print(f"\n{'='*60}")
    print(f"Found {len(results)} result(s) ({mode} mode)")
    print(f"{'='*60}\n")

    if mode == "chunk":
        # Display chunk results
        for i, result in enumerate(results, 1):
            score_text = f" (score: {result['score']:.3f})" if show_scores else ""
            print(f"{i}. Paper: {result.get('paper_title', 'N/A')}{score_text}")
            print(f"   arXiv ID: {result['paper_id']}")
            print(f"   Chunk: {result['chunk_id']}")
            print(f"   Category: {result.get('category', 'N/A')}")
            # Truncate chunk content for display
            content = result.get('content', 'N/A')
            if content and len(content) > 300:
                content = content[:300] + "..."
            print(f"   Content: {content}")
            print()
    else:
        # Display paper results
        for i, result in enumerate(results, 1):
            score_text = f" (score: {result['score']:.3f})" if show_scores else ""
            print(f"{i}. {result['title']}{score_text}")
            print(f"   arXiv ID: {result['arxiv_id']}")
            print(f"   Category: {result.get('category', 'N/A')}")
            print(f"   Published: {result.get('published', 'N/A')}")
            print(f"   Abstract: {result.get('abstract', 'N/A')}")
            print()


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Search arXiv papers using vector similarity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/09_search_papers.py "machine learning"
  python scripts/09_search_papers.py "deep learning" --model mxbai-embed-large
  python scripts/09_search_papers.py "neural networks" --category cs.AI --top-k 5
        """
    )

    parser.add_argument(
        "query",
        help="Search query text"
    )

    parser.add_argument(
        "--model",
        default="nomic-embed-text-v2-moe",
        choices=["nomic-embed-text-v2-moe", "mxbai-embed-large", "bge-m3"],
        help="Embedding model to use (default: nomic-embed-text-v2-moe)"
    )

    parser.add_argument(
        "--mode",
        default="paper",
        choices=["paper", "chunk"],
        help="Search mode: 'paper' (default) for paper-level search, 'chunk' for chunk-level search"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of results to return (default: 10 from config)"
    )

    parser.add_argument(
        "--category",
        help="Filter by arXiv category (e.g., cs.AI, cs.LG)"
    )

    parser.add_argument(
        "--config",
        default="config/search.yaml",
        help="Path to search configuration file (default: config/search.yaml)"
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama API URL (default: http://localhost:11434)"
    )

    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Minimum similarity score (0-1, default: 0.6 from config)"
    )

    return parser.parse_args()


def main():
    """Main entry point for the search script."""
    args = parse_arguments()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s: %(message)s'
    )
    logger = logging.getLogger("search")

    logger.info(f"Searching for: '{args.query}'")
    logger.info(f"Using model: {args.model}")

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        logger.warning(f"Config file not found: {args.config}")
        config = {}
    else:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

    # Get Neo4j credentials from environment or config
    neo4j_config = config.get("neo4j", {})
    neo4j_uri = os.environ.get("NEO4J_URI", neo4j_config.get("uri", "bolt://localhost:7687"))
    neo4j_username = os.environ.get("NEO4J_USERNAME", neo4j_config.get("username", "neo4j"))
    neo4j_password = os.environ.get("NEO4J_PASSWORD", neo4j_config.get("password", ""))

    if not neo4j_password:
        logger.error(
            "Neo4j password not set. Set NEO4J_PASSWORD environment variable "
            "or configure password in config/settings.yaml"
        )
        raise ValueError("Neo4j password not configured")

    # Initialize searcher
    try:
        searcher = PaperSearcher(
            neo4j_uri=neo4j_uri,
            neo4j_username=neo4j_username,
            neo4j_password=neo4j_password,
            ollama_url=args.ollama_url,
            config_path=args.config if config_path.exists() else None
        )
        searcher.config = config

        # Get top_k from args or config
        top_k = args.top_k or config.get("search", {}).get("top_k", 10)
        min_sim = args.min_similarity or config.get("search", {}).get("min_similarity", 0.6)

        # Perform search
        results = searcher.search(
            query=args.query,
            model_name=args.model,
            mode=args.mode,
            top_k=top_k,
            category=args.category
        )

        # Filter by similarity if specified
        if min_sim > 0:
            results = [r for r in results if r.get("score", 0) >= min_sim]

        # Format results
        output_config = config.get("output", {})
        formatted = format_results(
            results,
            max_abstract_length=output_config.get("max_abstract_length", 200),
            truncate=output_config.get("truncate", True)
        )

        # Display results
        display_results(formatted, show_scores=output_config.get("show_scores", True), mode=args.mode)

        searcher.close()

    except Exception as e:
        logger.error(f"Error during search: {e}")
        raise


if __name__ == "__main__":
    main()