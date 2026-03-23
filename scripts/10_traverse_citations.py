#!/usr/bin/env python3
"""
Script 10: Traverse citation relationships between papers.

This script provides tools for exploring the citation graph:
- Find papers that cite a given paper (incoming citations)
- Find papers cited by a given paper (outgoing citations)
- Build citation chains and networks using BFS/DFS
- Find influential papers by citation count

Usage:
    # Find papers citing a given paper
    python scripts/10_traverse_citations.py citing 2601.12345v1

    # Find papers cited by a given paper
    python scripts/10_traverse_citations.py cited 2601.12345v1

    # Build citation network
    python scripts/10_traverse_citations.py network 2601.12345v1 --depth 2

    # Find top cited papers
    python scripts/10_traverse_citations.py influential --limit 20

    # Show citation stats for a paper
    python scripts/10_traverse_citations.py stats 2601.12345v1
"""

import argparse
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from neo4j import GraphDatabase


@dataclass
class PaperInfo:
    """Information about a paper."""
    arxiv_id: str
    title: str
    primary_category: str
    year: int
    citation_count: Optional[int] = None
    cited_count: Optional[int] = None


@dataclass
class CitationPath:
    """A path in the citation graph."""
    papers: List[PaperInfo]
    length: int

    def __str__(self) -> str:
        titles = " -> ".join([p.title[:40] + "..." if len(p.title) > 40 else p.title for p in self.papers])
        return f"Path ({self.length} steps): {titles}"


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / "10_traverse_citations.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("citation_traverser")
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


class CitationTraverser:
    """Traverse citation relationships between papers."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
    ):
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.logger = logging.getLogger("citation_traverser")

    def close(self):
        """Close Neo4j driver."""
        self.driver.close()

    def _paper_from_record(self, record: Dict[str, Any]) -> PaperInfo:
        """Convert a Neo4j record to a PaperInfo object."""
        return PaperInfo(
            arxiv_id=record.get("arxiv_id", ""),
            title=record.get("title", ""),
            primary_category=record.get("primary_category", ""),
            year=record.get("year", 0),
            citation_count=record.get("citation_count"),
            cited_count=record.get("cited_count"),
        )

    def get_paper(self, arxiv_id: str) -> Optional[PaperInfo]:
        """
        Get a paper by arXiv ID.

        Args:
            arxiv_id: arXiv ID of the paper

        Returns:
            PaperInfo object or None if not found
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                       p.primary_category AS primary_category, p.year AS year
            """, arxiv_id=arxiv_id)
            record = result.single()
            if record:
                return self._paper_from_record(dict(record))
        return None

    def get_papers_citing(self, arxiv_id: str, limit: Optional[int] = None) -> List[PaperInfo]:
        """
        Find papers that cite the given paper (incoming citations).

        Args:
            arxiv_id: arXiv ID of the paper
            limit: Optional limit on number of results

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
            OPTIONAL MATCH (citing)-[:CITES]->(others:Paper)
            WITH citing, count(DISTINCT others) AS citation_count
            RETURN citing.arxiv_id AS arxiv_id, citing.title AS title,
                   citing.primary_category AS primary_category, citing.year AS year, citation_count
            ORDER BY citation_count DESC, citing.arxiv_id
        """
        if limit:
            query += f" LIMIT {limit}"

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [self._paper_from_record(dict(r)) for r in result]

    def get_papers_cited_by(self, arxiv_id: str, limit: Optional[int] = None) -> List[PaperInfo]:
        """
        Find papers cited by the given paper (outgoing citations).

        Args:
            arxiv_id: arXiv ID of the paper
            limit: Optional limit on number of results

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited:Paper)
            OPTIONAL MATCH (cited)<-[:CITES]-(citers:Paper)
            WITH cited, count(DISTINCT citers) AS cited_count
            RETURN cited.arxiv_id AS arxiv_id, cited.title AS title,
                   cited.primary_category AS primary_category, cited.year AS year, cited_count
            ORDER BY cited_count DESC, cited.arxiv_id
        """
        if limit:
            query += f" LIMIT {limit}"

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [self._paper_from_record(dict(r)) for r in result]

    def get_citation_stats(self, arxiv_id: str) -> Dict[str, Any]:
        """
        Get citation statistics for a paper.

        Args:
            arxiv_id: arXiv ID of the paper

        Returns:
            Dictionary with citation statistics
        """
        with self.driver.session() as session:
            # Get basic stats
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                OPTIONAL MATCH (p)<-[:CITES]-(citing)
                OPTIONAL MATCH (p)-[:CITES]->(cited)
                RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                       p.primary_category AS primary_category, p.year AS year,
                       count(DISTINCT citing) AS incoming_count,
                       count(DISTINCT cited) AS outgoing_count
            """, arxiv_id=arxiv_id)
            record = result.single()
            if not record:
                return {}

            stats = {
                "arxiv_id": record["arxiv_id"],
                "title": record["title"],
                "primary_category": record["primary_category"],
                "year": record["year"],
                "incoming_citations": record["incoming_count"],
                "outgoing_citations": record["outgoing_count"],
            }

            # Find most cited by this paper
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited)<-[:CITES]-(others)
                RETURN cited.arxiv_id AS arxiv_id, cited.title AS title,
                       count(others) AS total_citations
                ORDER BY total_citations DESC
                LIMIT 5
            """, arxiv_id=arxiv_id)
            stats["most_cited_by_this"] = [
                {"arxiv_id": r["arxiv_id"], "title": r["title"], "citations": r["total_citations"]}
                for r in result
            ]

            # Find top citers of this paper
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
                RETURN citing.arxiv_id AS arxiv_id, citing.title AS title,
                       citing.primary_category AS category
                ORDER BY citing.year DESC
                LIMIT 5
            """, arxiv_id=arxiv_id)
            stats["top_citers"] = [
                {"arxiv_id": r["arxiv_id"], "title": r["title"], "category": r["category"]}
                for r in result
            ]

            return stats

    def build_citation_network(
        self,
        arxiv_id: str,
        direction: str = "both",
        max_depth: int = 2,
        max_nodes: int = 100,
    ) -> Dict[str, Any]:
        """
        Build a citation network around a paper using BFS.

        Args:
            arxiv_id: arXiv ID of the starting paper
            direction: "both", "incoming", or "outgoing"
            max_depth: Maximum depth of traversal
            max_nodes: Maximum number of nodes to include

        Returns:
            Dictionary with nodes and edges of the network
        """
        visited: Set[str] = set()
        queue = deque([(arxiv_id, 0)])  # (paper_id, depth)
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        # Get starting paper info
        start_paper = self.get_paper(arxiv_id)
        if not start_paper:
            return {"error": f"Paper {arxiv_id} not found"}

        visited.add(arxiv_id)
        nodes[arxiv_id] = {
            "arxiv_id": start_paper.arxiv_id,
            "title": start_paper.title,
            "category": start_paper.primary_category,
            "year": start_paper.year,
            "is_start": True,
        }

        while queue and len(nodes) < max_nodes:
            current_id, depth = queue.popleft()

            if depth >= max_depth:
                continue

            # Get connections based on direction
            incoming = []
            outgoing = []

            if direction in ("both", "incoming"):
                incoming = self.get_papers_citing(current_id)
            if direction in ("both", "outgoing"):
                outgoing = self.get_papers_cited_by(current_id)

            # Process incoming citations (papers citing current)
            for paper in incoming[:50]:  # Limit per node to avoid explosion
                if paper.arxiv_id not in visited and len(nodes) < max_nodes:
                    visited.add(paper.arxiv_id)
                    queue.append((paper.arxiv_id, depth + 1))

                    nodes[paper.arxiv_id] = {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "category": paper.primary_category,
                        "year": paper.year,
                        "is_start": False,
                    }

                # Add edge
                edges.append({
                    "source": paper.arxiv_id,
                    "target": current_id,
                    "type": "cites",
                })

            # Process outgoing citations (papers cited by current)
            for paper in outgoing[:50]:  # Limit per node to avoid explosion
                if paper.arxiv_id not in visited and len(nodes) < max_nodes:
                    visited.add(paper.arxiv_id)
                    queue.append((paper.arxiv_id, depth + 1))

                    nodes[paper.arxiv_id] = {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "category": paper.primary_category,
                        "year": paper.year,
                        "is_start": False,
                    }

                # Add edge
                edges.append({
                    "source": current_id,
                    "target": paper.arxiv_id,
                    "type": "cites",
                })

        return {
            "nodes": list(nodes.values()),
            "edges": edges,
            "start_arxiv_id": arxiv_id,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        }

    def find_citation_paths(
        self,
        from_arxiv_id: str,
        to_arxiv_id: str,
        max_length: int = 5,
        max_paths: int = 10,
    ) -> List[CitationPath]:
        """
        Find citation paths between two papers using BFS.

        Args:
            from_arxiv_id: Starting paper arXiv ID
            to_arxiv_id: Target paper arXiv ID
            max_length: Maximum path length
            max_paths: Maximum number of paths to return

        Returns:
            List of CitationPath objects
        """
        paths: List[CitationPath] = []
        visited_paths: Set[Tuple[str, ...]] = set()

        # BFS to find paths
        queue: List[Tuple[str, List[str]]] = [(from_arxiv_id, [from_arxiv_id])]

        while queue and len(paths) < max_paths:
            current_id, path = queue.pop(0)

            if len(path) > max_length:
                continue

            if current_id == to_arxiv_id:
                # Found a complete path
                path_key = tuple(path)
                if path_key not in visited_paths:
                    visited_paths.add(path_key)
                    papers = [self.get_paper(pid) for pid in path if self.get_paper(pid)]
                    paths.append(CitationPath(papers=papers, length=len(papers) - 1))
                continue

            # Explore outgoing citations
            cited = self.get_papers_cited_by(current_id)
            for paper in cited:
                if paper.arxiv_id not in path:
                    queue.append((paper.arxiv_id, path + [paper.arxiv_id]))

        return paths

    def get_influential_papers(
        self,
        limit: int = 20,
        min_citations: int = 1,
        category: Optional[str] = None,
    ) -> List[PaperInfo]:
        """
        Find most influential papers by citation count.

        Args:
            limit: Maximum number of papers to return
            min_citations: Minimum citation count
            category: Optional filter by category

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper)<-[r:CITES]-(citing)
            WITH p, count(r) AS citation_count
            WHERE citation_count >= $min_citations
        """

        if category:
            query += " AND p.primary_category = $category"

        query += """
            RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                   p.primary_category AS primary_category, p.year AS year,
                   citation_count
            ORDER BY citation_count DESC
            LIMIT $limit
        """

        params = {"min_citations": min_citations, "limit": limit}
        if category:
            params["category"] = category

        with self.driver.session() as session:
            result = session.run(query, params)
            return [self._paper_from_record(dict(r)) for r in result]

    def get_global_stats(self) -> Dict[str, Any]:
        """Get global citation statistics."""
        with self.driver.session() as session:
            stats = {}

            # Total papers
            result = session.run("MATCH (p:Paper) RETURN count(p) AS total")
            stats["total_papers"] = result.single()["total"]

            # Total citation relationships
            result = session.run("MATCH ()-[r:CITES]->() RETURN count(r) AS total")
            stats["total_citations"] = result.single()["total"]

            # Papers with citations
            result = session.run("""
                MATCH (p:Paper)
                WHERE (p)-[:CITES]->() OR (p)<-[:CITES]-()
                RETURN count(p) AS total
            """)
            stats["papers_in_citation_graph"] = result.single()["total"]

            # Average outgoing citations
            result = session.run("""
                MATCH (p:Paper)-[r:CITES]->()
                WITH p, count(r) AS out_count
                RETURN avg(out_count) AS avg_outgoing
            """)
            record = result.single()
            stats["avg_outgoing_citations"] = record["avg_outgoing"] if record else 0

            # Average incoming citations
            result = session.run("""
                MATCH (p:Paper)<-[r:CITES]-()
                WITH p, count(r) AS in_count
                RETURN avg(in_count) AS avg_incoming
            """)
            record = result.single()
            stats["avg_incoming_citations"] = record["avg_incoming"] if record else 0

            # Top categories by citation activity
            result = session.run("""
                MATCH (p:Paper)<-[r:CITES]-()
                RETURN p.primary_category AS category, count(r) AS total_citations
                ORDER BY total_citations DESC
                LIMIT 10
            """)
            stats["top_categories"] = [
                {"category": r["category"], "citations": r["total_citations"]}
                for r in result
            ]

            return stats


def print_papers(papers: List[PaperInfo], show_details: bool = True) -> None:
    """Print papers in a formatted table."""
    if not papers:
        print("  No papers found.")
        return

    print(f"  Found {len(papers)} paper(s):\n")

    for i, paper in enumerate(papers, 1):
        print(f"  {i}. {paper.arxiv_id}")
        print(f"     Title: {paper.title[:80]}{'...' if len(paper.title) > 80 else ''}")
        if show_details:
            print(f"     Category: {paper.primary_category} | Year: {paper.year}")
            if paper.citation_count is not None:
                print(f"     Citations: {paper.citation_count}")
            if paper.cited_count is not None:
                print(f"     Times cited: {paper.cited_count}")
        print()


def print_stats(stats: Dict[str, Any]) -> None:
    """Print citation statistics."""
    print(f"\n  Citation Statistics for: {stats.get('arxiv_id', 'N/A')}")
    print("  " + "=" * 60)
    print(f"  Title: {stats.get('title', 'N/A')}")
    print(f"  Category: {stats.get('primary_category', 'N/A')} | Year: {stats.get('year', 'N/A')}")
    print()
    print(f"  Incoming Citations (cited by): {stats.get('incoming_citations', 0)}")
    print(f"  Outgoing Citations (cites): {stats.get('outgoing_citations', 0)}")
    print()

    if stats.get("most_cited_by_this"):
        print("  Most Cited by This Paper:")
        for p in stats["most_cited_by_this"]:
            print(f"    - {p['arxiv_id']}: {p['title'][:50]}... ({p['citations']} total citations)")
        print()

    if stats.get("top_citers"):
        print("  Top Papers Citing This Paper:")
        for p in stats["top_citers"]:
            print(f"    - {p['arxiv_id']}: {p['title'][:50]}... ({p['category']})")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Traverse citation relationships between papers"
    )
    parser.add_argument(
        "command",
        choices=["citing", "cited", "network", "paths", "influential", "stats", "global"],
        help="Command to execute"
    )
    parser.add_argument(
        "arxiv_id",
        nargs="?",
        help="arXiv ID of the paper (for commands that require it)"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of results",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Maximum depth for network/paths traversal (default: 2)",
    )
    parser.add_argument(
        "--to-arxiv-id",
        help="Target arXiv ID for path finding",
    )
    parser.add_argument(
        "--category",
        help="Filter by category (for influential command)",
    )
    parser.add_argument(
        "--direction",
        choices=["both", "incoming", "outgoing"],
        default="both",
        help="Direction for network traversal (default: both)",
    )
    parser.add_argument(
        "--min-citations",
        type=int,
        default=1,
        help="Minimum citation count for influential papers (default: 1)",
    )
    parser.add_argument(
        "--max-paths",
        type=int,
        default=10,
        help="Maximum number of paths to find (default: 10)",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    logger = setup_logger(config)

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(config_path)

    # Initialize traverser
    traverser = CitationTraverser(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
    )

    try:
        command = args.command

        if command == "citing":
            # Find papers that cite the given paper
            if not args.arxiv_id:
                parser.error("arxiv_id is required for 'citing' command")

            papers = traverser.get_papers_citing(args.arxiv_id, args.limit)
            print(f"\nPapers citing {args.arxiv_id}:")
            print("=" * 60)
            print_papers(papers)

        elif command == "cited":
            # Find papers cited by the given paper
            if not args.arxiv_id:
                parser.error("arxiv_id is required for 'cited' command")

            papers = traverser.get_papers_cited_by(args.arxiv_id, args.limit)
            print(f"\nPapers cited by {args.arxiv_id}:")
            print("=" * 60)
            print_papers(papers)

        elif command == "stats":
            # Show citation stats for a paper
            if not args.arxiv_id:
                parser.error("arxiv_id is required for 'stats' command")

            stats = traverser.get_citation_stats(args.arxiv_id)
            if stats:
                print_stats(stats)
            else:
                print(f"\nPaper {args.arxiv_id} not found.")

        elif command == "network":
            # Build citation network
            if not args.arxiv_id:
                parser.error("arxiv_id is required for 'network' command")

            network = traverser.build_citation_network(
                args.arxiv_id,
                direction=args.direction,
                max_depth=args.depth,
            )

            print(f"\nCitation Network for {args.arxiv_id}:")
            print("=" * 60)
            print(f"Direction: {args.direction} | Max Depth: {args.depth}")
            print(f"Nodes: {network.get('total_nodes', 0)} | Edges: {network.get('total_edges', 0)}")
            print()

            if network.get("nodes"):
                print("Nodes in network:")
                for i, node in enumerate(network["nodes"][:20], 1):
                    marker = " (start)" if node.get("is_start") else ""
                    print(f"  {i}. {node['arxiv_id']}{marker}")
                    print(f"     {node['title'][:60]}...")
                if len(network["nodes"]) > 20:
                    print(f"  ... and {len(network['nodes']) - 20} more nodes")
                print()

        elif command == "paths":
            # Find citation paths between papers
            if not args.arxiv_id or not args.to_arxiv_id:
                parser.error("arxiv_id and --to-arxiv-id are required for 'paths' command")

            paths = traverser.find_citation_paths(
                args.arxiv_id,
                args.to_arxiv_id,
                max_length=args.depth,
                max_paths=args.max_paths,
            )

            print(f"\nCitation Paths from {args.arxiv_id} to {args.to_arxiv_id}:")
            print("=" * 60)
            print(f"Max depth: {args.depth} | Max paths: {args.max_paths}")
            print()

            if paths:
                for i, path in enumerate(paths, 1):
                    print(f"Path {i}:")
                    for j, paper in enumerate(path.papers):
                        arrow = " -> " if j < len(path.papers) - 1 else ""
                        print(f"  {paper.arxiv_id}: {paper.title[:50]}...{arrow}")
                    print()
            else:
                print("No citation paths found between these papers.")

        elif command == "influential":
            # Find influential papers
            papers = traverser.get_influential_papers(
                limit=args.limit or 20,
                min_citations=args.min_citations,
                category=args.category,
            )

            category_str = f" in {args.category}" if args.category else ""
            print(f"\nMost Influential Papers{category_str}:")
            print("=" * 60)
            print(f"Minimum citations: {args.min_citations}")
            print()
            print_papers(papers, show_details=True)

        elif command == "global":
            # Show global citation statistics
            stats = traverser.get_global_stats()

            print("\nGlobal Citation Statistics:")
            print("=" * 60)
            print(f"Total papers: {stats['total_papers']}")
            print(f"Papers in citation graph: {stats['papers_in_citation_graph']}")
            print(f"Total citation relationships: {stats['total_citations']}")
            print(f"Average outgoing citations: {stats['avg_outgoing_citations']:.2f}")
            print(f"Average incoming citations: {stats['avg_incoming_citations']:.2f}")
            print()

            if stats.get("top_categories"):
                print("Top Categories by Citation Activity:")
                for i, cat in enumerate(stats["top_categories"], 1):
                    print(f"  {i}. {cat['category']}: {cat['citations']} citations")
                print()

    finally:
        traverser.close()
        logger.info("Citation traversal completed")


if __name__ == "__main__":
    main()