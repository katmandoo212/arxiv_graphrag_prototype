#!/usr/bin/env python3
"""
Script 12: Hybrid Search combining vector similarity and citation graph.

This script provides tools for searching papers using a hybrid approach
that combines semantic vector similarity with citation graph relationships.

Features:
- Combine vector similarity + citation graph scores
- Find papers similar to a query, also show papers they cite
- Rank results by combined similarity + graph score
- Configurable weights for similarity vs. graph contribution
- Explain results (why these papers are related)

Usage:
    # Hybrid search with default weights
    python scripts/12_hybrid_search.py "machine learning"

    # Hybrid search with custom weights
    python scripts/12_hybrid_search.py "transformers" --similarity-weight 0.7

    # Find papers similar to X, also show papers they cite
    python scripts/12_hybrid_search.py expand "attention mechanism"

    # Show papers in the citation neighborhood of similar papers
    python scripts/12_hybrid_search.py neighborhood "graph neural networks"

    # Explain why papers are related
    python scripts/12_hybrid_search.py explain "reinforcement learning"
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from neo4j import GraphDatabase

# Import the embedder module
import sys
sys.path.insert(0, str(Path(__file__).parent))
from ollama_embedder import OllamaEmbedder


@dataclass
class HybridResult:
    """Result from hybrid search with explanation."""
    arxiv_id: str
    title: str
    primary_category: str
    year: int
    similarity_score: float
    graph_score: float
    hybrid_score: float
    explanation: List[str]
    abstract: Optional[str] = None


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / "12_hybrid_search.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("hybrid_search")
    logger.setLevel(logging.DEBUG)

    # File handler - detailed logs
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(file_formatter)

    # Console handler - info and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class HybridSearcher:
    """Hybrid search combining vector similarity and citation graph."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        ollama_url: str = "http://localhost:11434",
        config_path: Optional[str] = None,
        similarity_weight: float = 0.7,
        graph_weight: float = 0.3,
    ):
        """
        Initialize the hybrid searcher.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            ollama_url: Ollama API URL
            config_path: Path to search configuration file
            similarity_weight: Weight for similarity score (0-1)
            graph_weight: Weight for graph score (0-1)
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

        # Normalize weights
        total_weight = similarity_weight + graph_weight
        self.similarity_weight = similarity_weight / total_weight
        self.graph_weight = graph_weight / total_weight

        self.logger = logging.getLogger("hybrid_search")
        self.logger.info(f"Hybrid weights: similarity={self.similarity_weight:.2f}, graph={self.graph_weight:.2f}")

    def close(self):
        """Close Neo4j driver and Ollama session."""
        self.driver.close()
        self.ollama.close()

    def embed_query(self, query: str, model_name: str) -> Optional[List[float]]:
        """Embed a search query using the specified model."""
        models = self.config.get("models", {})
        model_key = model_name.split(":")[0]

        if model_key not in models:
            return None

        model_config = models[model_key]
        ollama_model = model_config["name"]
        query_prefix = model_config.get("query_prefix")

        return self.ollama.get_embedding(query, ollama_model, prefix=query_prefix)

    def search_by_embedding(
        self,
        query_embedding: List[float],
        model_name: str,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search for papers using vector similarity."""
        model_key = model_name.split(":")[0]
        model_config = models = self.config.get("models", {}).get(model_key, {})
        index_name = model_config.get("index_name")

        if not index_name:
            return []

        query = f"""
        CALL db.index.vector.queryNodes('{index_name}', $top_k, $embedding)
        YIELD node, score
        RETURN node.arxiv_id AS arxiv_id,
               node.title AS title,
               node.primary_category AS category,
               node.year AS year,
               node.abstract AS abstract,
               score
        ORDER BY score DESC
        """

        params = {"embedding": query_embedding, "top_k": top_k}

        results = []
        with self.driver.session() as session:
            result = session.run(query, params)
            for record in result:
                results.append(dict(record))

        return results

    def calculate_graph_score(
        self,
        arxiv_id: str,
        max_citation_count: int = 10,
    ) -> float:
        """
        Calculate graph score for a paper based on citation network position.

        The graph score considers:
        1. Number of citations the paper receives (authority)
        2. Number of citations the paper makes (coverage)

        Args:
            arxiv_id: arXiv ID of the paper
            max_citation_count: Maximum citations for normalization

        Returns:
            Graph score between 0 and 1
        """
        with self.driver.session() as session:
            # Get incoming citations
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
                RETURN count(DISTINCT citing) AS incoming_citations
            """, arxiv_id=arxiv_id)
            incoming = result.single()["incoming_citations"]

            # Get outgoing citations
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited:Paper)
                RETURN count(DISTINCT cited) AS outgoing_citations
            """, arxiv_id=arxiv_id)
            outgoing = result.single()["outgoing_citations"]

            # Calculate graph score
            # Higher incoming citations (authority) is better
            # Some outgoing citations shows research awareness
            authority_score = min(incoming / max_citation_count, 1.0)
            coverage_score = min(outgoing / 5, 1.0)  # Normalize by typical outgoing citations

            graph_score = 0.7 * authority_score + 0.3 * coverage_score
            return graph_score

    def get_citation_neighbors(
        self,
        arxiv_id: str,
        max_depth: int = 1,
        max_papers: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get papers in the citation neighborhood of a given paper.

        Args:
            arxiv_id: arXiv ID of the seed paper
            max_depth: Maximum depth to traverse (1 = direct citations)
            max_papers: Maximum number of neighbors to return

        Returns:
            List of neighboring papers with their relationship type
        """
        neighbors = []

        with self.driver.session() as session:
            # Get papers that cite this one
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
                RETURN citing.arxiv_id AS arxiv_id,
                       citing.title AS title,
                       citing.primary_category AS category,
                       citing.year AS year,
                       'cited_by' AS relationship
                ORDER BY citing.year DESC
                LIMIT $limit
            """, arxiv_id=arxiv_id, limit=max_papers // 2)
            for r in result:
                neighbors.append(dict(r))

            # Get papers this one cites
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited:Paper)
                RETURN cited.arxiv_id AS arxiv_id,
                       cited.title AS title,
                       cited.primary_category AS category,
                       cited.year AS year,
                       'cites' AS relationship
                ORDER BY cited.year DESC
                LIMIT $limit
            """, arxiv_id=arxiv_id, limit=max_papers - len(neighbors))
            for r in result:
                neighbors.append(dict(r))

        return neighbors

    def hybrid_search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        top_k: int = 10,
        category: Optional[str] = None,
    ) -> List[HybridResult]:
        """
        Perform hybrid search combining similarity and graph scores.

        Args:
            query: Search query text
            model_name: Model name to use
            top_k: Number of results to return
            category: Optional category filter

        Returns:
            List of HybridResult objects
        """
        # Get similarity-based results
        query_embedding = self.embed_query(query, model_name)
        if not query_embedding:
            return []

        vector_results = self.search_by_embedding(
            query_embedding=query_embedding,
            model_name=model_name,
            top_k=top_k * 2,  # Get more for hybrid ranking
        )

        # Calculate hybrid scores
        hybrid_results = []
        for result in vector_results:
            arxiv_id = result["arxiv_id"]
            similarity_score = result["score"]
            graph_score = self.calculate_graph_score(arxiv_id)

            # Calculate hybrid score
            hybrid_score = (
                self.similarity_weight * similarity_score +
                self.graph_weight * graph_score
            )

            # Generate explanation
            explanation = []
            if similarity_score > 0.8:
                explanation.append(f"High semantic similarity ({similarity_score:.2f})")
            elif similarity_score > 0.6:
                explanation.append(f"Moderate semantic similarity ({similarity_score:.2f})")

            if graph_score > 0.5:
                incoming = self._get_citation_count(arxiv_id, incoming=True)
                if incoming > 0:
                    explanation.append(f"Cited by {incoming} papers (influential)")

            hybrid_results.append(HybridResult(
                arxiv_id=arxiv_id,
                title=result["title"],
                primary_category=result.get("category", ""),
                year=result.get("year", 0),
                similarity_score=similarity_score,
                graph_score=graph_score,
                hybrid_score=hybrid_score,
                explanation=explanation,
                abstract=result.get("abstract"),
            ))

        # Filter by category if specified
        if category:
            hybrid_results = [
                r for r in hybrid_results if r.primary_category == category
            ]

        # Sort by hybrid score and return top_k
        hybrid_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        return hybrid_results[:top_k]

    def expand_search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        top_k: int = 5,
        expand_to: int = 10,
    ) -> Dict[str, Any]:
        """
        Find papers similar to a query, plus papers they cite.

        This provides a "more like this" style result that expands the search
        into the citation network of the most relevant papers.

        Args:
            query: Search query text
            model_name: Model name to use
            top_k: Number of primary results
            expand_to: Total results after expansion

        Returns:
            Dictionary with primary and expanded results
        """
        # Get primary results
        query_embedding = self.embed_query(query, model_name)
        if not query_embedding:
            return {"primary": [], "expanded": [], "expanded_from": []}

        vector_results = self.search_by_embedding(
            query_embedding=query_embedding,
            model_name=model_name,
            top_k=top_k,
        )

        primary_results = []
        expanded_results = {}
        expanded_from = []

        for result in vector_results:
            arxiv_id = result["arxiv_id"]
            primary_results.append(result)

            # Get citation neighbors
            neighbors = self.get_citation_neighbors(arxiv_id, max_papers=2)

            for neighbor in neighbors:
                neighbor_id = neighbor["arxiv_id"]
                if neighbor_id not in expanded_results:
                    expanded_results[neighbor_id] = {
                        **neighbor,
                        "expanded_from": arxiv_id,
                        "relationship": neighbor["relationship"],
                    }
                    expanded_from.append({
                        "from": arxiv_id,
                        "to": neighbor_id,
                        "relationship": neighbor["relationship"],
                    })

        # Combine and limit results
        all_results = list(vector_results[:top_k])
        for paper in list(expanded_results.values()):
            all_results.append(paper)

        return {
            "primary": primary_results[:top_k],
            "expanded": all_results[:expand_to],
            "expanded_from": expanded_from,
        }

    def neighborhood_search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        top_k: int = 5,
        neighborhood_size: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Show papers in the citation neighborhood of papers similar to the query.

        This finds papers similar to the query, then shows the citation
        network around those papers.

        Args:
            query: Search query text
            model_name: Model name to use
            top_k: Number of seed papers
            neighborhood_size: Total results to return

        Returns:
            List of papers with their relationship to the query
        """
        # Get seed papers from similarity search
        query_embedding = self.embed_query(query, model_name)
        if not query_embedding:
            return []

        vector_results = self.search_by_embedding(
            query_embedding=query_embedding,
            model_name=model_name,
            top_k=top_k,
        )

        results = []

        # Add seed papers
        for i, result in enumerate(vector_results, 1):
            results.append({
                **result,
                "relationship": "direct_match",
                "relationship_rank": i,
            })

        # Add citation neighbors
        for result in vector_results:
            arxiv_id = result["arxiv_id"]
            neighbors = self.get_citation_neighbors(arxiv_id, max_papers=2)

            for neighbor in neighbors:
                # Check if already in results
                if any(r["arxiv_id"] == neighbor["arxiv_id"] for r in results):
                    continue

                results.append({
                    **neighbor,
                    "relationship": f"citation_neighbor_of_{arxiv_id}",
                    "relationship_rank": 0,
                })

        return results[:neighborhood_size]

    def explain_search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        top_k: int = 5,
    ) -> List[HybridResult]:
        """
        Perform hybrid search with detailed explanations.

        Args:
            query: Search query text
            model_name: Model name to use
            top_k: Number of results to return

        Returns:
            List of HybridResult objects with explanations
        """
        query_embedding = self.embed_query(query, model_name)
        if not query_embedding:
            return []

        vector_results = self.search_by_embedding(
            query_embedding=query_embedding,
            model_name=model_name,
            top_k=top_k,
        )

        hybrid_results = []

        for result in vector_results:
            arxiv_id = result["arxiv_id"]
            similarity_score = result["score"]
            graph_score = self.calculate_graph_score(arxiv_id)

            # Detailed explanation
            explanation = []

            # Similarity explanation
            if similarity_score > 0.85:
                explanation.append(f"Very high semantic match ({similarity_score:.2f}) - paper closely matches your query")
            elif similarity_score > 0.7:
                explanation.append(f"High semantic match ({similarity_score:.2f}) - paper is relevant to your query")
            elif similarity_score > 0.5:
                explanation.append(f"Moderate semantic match ({similarity_score:.2f}) - paper may be tangentially related")
            else:
                explanation.append(f"Low semantic match ({similarity_score:.2f}) - included due to other factors")

            # Graph explanation
            incoming = self._get_citation_count(arxiv_id, incoming=True)
            outgoing = self._get_citation_count(arxiv_id, incoming=False)

            if incoming > 5:
                explanation.append(f"Well-cited paper ({incoming} citations) - indicates community interest")
            elif incoming > 0:
                explanation.append(f"Paper has {incoming} citation(s)")

            if outgoing > 5:
                explanation.append(f"Paper cites {outgoing} other works - shows broad research awareness")

            # Category explanation
            category = result.get("category", "")
            if category:
                if category.startswith("cs."):
                    explanation.append(f"Computer Science paper ({category})")
                elif category.startswith("math."):
                    explanation.append(f"Mathematics paper ({category})")
                elif category.startswith("stat."):
                    explanation.append(f"Statistics paper ({category})")

            # Calculate hybrid score
            hybrid_score = (
                self.similarity_weight * similarity_score +
                self.graph_weight * graph_score
            )

            hybrid_results.append(HybridResult(
                arxiv_id=arxiv_id,
                title=result["title"],
                primary_category=category,
                year=result.get("year", 0),
                similarity_score=similarity_score,
                graph_score=graph_score,
                hybrid_score=hybrid_score,
                explanation=explanation,
                abstract=result.get("abstract"),
            ))

        # Sort by hybrid score
        hybrid_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        return hybrid_results

    def _get_citation_count(self, arxiv_id: str, incoming: bool = True) -> int:
        """Get citation count for a paper."""
        if incoming:
            query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
                RETURN count(DISTINCT citing) AS count
            """
        else:
            query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited:Paper)
                RETURN count(DISTINCT cited) AS count
            """

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return result.single()["count"]


def print_hybrid_results(results: List[HybridResult], show_explanations: bool = True) -> None:
    """Print hybrid search results."""
    if not results:
        print("  No results found.")
        return

    print(f"  Found {len(results)} result(s):\n")

    for i, result in enumerate(results, 1):
        print(f"  {i}. {result.arxiv_id}")
        print(f"     Title: {result.title[:70]}{'...' if len(result.title) > 70 else ''}")
        print(f"     Category: {result.primary_category} | Year: {result.year}")
        print(f"     Similarity: {result.similarity_score:.3f} | Graph: {result.graph_score:.3f} | Hybrid: {result.hybrid_score:.3f}")

        if show_explanations and result.explanation:
            print(f"     Why related:")
            for explanation in result.explanation:
                print(f"       - {explanation}")

        print()


def print_expand_results(results: Dict[str, Any]) -> None:
    """Print expanded search results."""
    primary = results.get("primary", [])
    expanded = results.get("expanded", [])
    expanded_from = results.get("expanded_from", [])

    print(f"\nPrimary Results ({len(primary)}):")
    print("=" * 60)
    for i, result in enumerate(primary, 1):
        print(f"  {i}. {result['arxiv_id']}: {result['title'][:60]}...")
        print(f"     Score: {result.get('score', 0):.3f}")

    print(f"\nExpanded Results ({len(expanded)}):")
    print("=" * 60)
    for i, result in enumerate(expanded[:10], 1):
        rel = result.get("relationship", "expanded")
        print(f"  {i}. {result['arxiv_id']}: {result['title'][:60]}...")
        print(f"     Relationship: {rel}")

    if expanded_from:
        print(f"\nCitation Connections:")
        print("=" * 60)
        for conn in expanded_from[:5]:
            print(f"  {conn['from']} -> {conn['to']} ({conn['relationship']})")


def print_neighborhood_results(results: List[Dict[str, Any]]) -> None:
    """Print neighborhood search results."""
    if not results:
        print("  No results found.")
        return

    print(f"  Found {len(results)} result(s):\n")

    for i, result in enumerate(results, 1):
        rel = result.get("relationship", "unknown")
        rank = result.get("relationship_rank", 0)
        if rank > 0:
            print(f"  {i}. {result['arxiv_id']} (#{rank} direct match)")
        else:
            print(f"  {i}. {result['arxiv_id']} ({rel})")
        print(f"     Title: {result['title'][:60]}...")
        print(f"     Category: {result.get('category', 'N/A')} | Year: {result.get('year', 'N/A')}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid search combining vector similarity and citation graph"
    )
    parser.add_argument(
        "command",
        choices=["search", "expand", "neighborhood", "explain"],
        help="Command to execute"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Search query text"
    )
    parser.add_argument(
        "--config",
        default="config/search.yaml",
        help="Path to search configuration file (default: config/search.yaml)",
    )
    parser.add_argument(
        "--settings",
        default="config/settings.yaml",
        help="Path to settings configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text-v2-moe",
        choices=["nomic-embed-text-v2-moe", "mxbai-embed-large", "bge-m3"],
        help="Embedding model to use (default: nomic-embed-text-v2-moe)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of primary results (default: 10)",
    )
    parser.add_argument(
        "--expand-to",
        type=int,
        default=20,
        help="Total results after expansion (default: 20)",
    )
    parser.add_argument(
        "--category",
        help="Filter by arXiv category (e.g., cs.AI, cs.LG)",
    )
    parser.add_argument(
        "--similarity-weight",
        type=float,
        default=0.7,
        help="Weight for similarity score (0-1, default: 0.7)",
    )
    parser.add_argument(
        "--graph-weight",
        type=float,
        default=0.3,
        help="Weight for graph score (0-1, default: 0.3)",
    )

    args = parser.parse_args()

    # Load settings configuration for Neo4j connection
    settings_path = Path(args.settings)
    with open(settings_path, "r") as f:
        settings_config = yaml.safe_load(f)

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.settings)

    # Initialize hybrid searcher
    searcher = HybridSearcher(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        config_path=args.config,
        similarity_weight=args.similarity_weight,
        graph_weight=args.graph_weight,
    )

    try:
        command = args.command

        if command == "search":
            # Hybrid search
            if not args.query:
                parser.error("query is required for 'search' command")

            results = searcher.hybrid_search(
                query=args.query,
                model_name=args.model,
                top_k=args.top_k,
                category=args.category,
            )
            print(f"\nHybrid Search Results for: '{args.query}'")
            print(f"Weights: similarity={args.similarity_weight}, graph={args.graph_weight}")
            print("=" * 60)
            print_hybrid_results(results, show_explanations=False)

        elif command == "expand":
            # Expand search
            if not args.query:
                parser.error("query is required for 'expand' command")

            results = searcher.expand_search(
                query=args.query,
                model_name=args.model,
                top_k=args.top_k,
                expand_to=args.expand_to,
            )
            print(f"\nExpanded Search for: '{args.query}'")
            print("=" * 60)
            print_expand_results(results)

        elif command == "neighborhood":
            # Neighborhood search
            if not args.query:
                parser.error("query is required for 'neighborhood' command")

            results = searcher.neighborhood_search(
                query=args.query,
                model_name=args.model,
                top_k=args.top_k,
                neighborhood_size=args.expand_to,
            )
            print(f"\nCitation Neighborhood for: '{args.query}'")
            print("=" * 60)
            print_neighborhood_results(results)

        elif command == "explain":
            # Explain search
            if not args.query:
                parser.error("query is required for 'explain' command")

            results = searcher.explain_search(
                query=args.query,
                model_name=args.model,
                top_k=args.top_k,
            )
            print(f"\nExplained Search Results for: '{args.query}'")
            print(f"Weights: similarity={args.similarity_weight}, graph={args.graph_weight}")
            print("=" * 60)
            print_hybrid_results(results, show_explanations=True)

    finally:
        searcher.close()


if __name__ == "__main__":
    main()