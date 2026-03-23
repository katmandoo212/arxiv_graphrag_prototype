#!/usr/bin/env python3
"""
Script 14: Visualize citation graph using PyVis.

This script provides a CLI interface for creating interactive visualizations
of the arXiv citation network using PyVis (Python library for interactive
network visualization based on vis.js).

Usage:
    python scripts/14_visualize_graph.py network <arxiv_id>
    python scripts/14_visualize_graph.py paths <from> <to>
    python scripts/14_visualize_graph.py influential
    python scripts/14_visualize_graph.py category <code>
    python scripts/14_visualize_graph.py categories
"""

import argparse
import logging
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from neo4j import GraphDatabase

try:
    from pyvis.network import Network
except ImportError:
    raise ImportError(
        "pyvis is required. Install it with: pip install pyvis"
    )


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    viz_config = config.get("visualization", {})
    log_file = Path(viz_config.get("output_dir", "data/logs")) / "14_visualize_graph.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("visualize")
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


class CitationGraphVisualizer:
    """Visualize citation relationships using PyVis."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        config_path: str = "config/viz.yaml",
    ):
        """
        Initialize the citation graph visualizer.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            config_path: Path to visualization configuration file
        """
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )

        # Load visualization configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.viz_config = self.config.get("visualization", {})
        self.colors = self.viz_config.get("colors", {})
        self.physics_config = self.viz_config.get("physics", {})
        self.node_config = self.viz_config.get("node", {})
        self.edge_config = self.viz_config.get("edge", {})
        self.layout_config = self.viz_config.get("layout", {})
        self.interaction_config = self.viz_config.get("interaction", {})
        self.export_config = self.viz_config.get("export", {})

        # Ensure output directory exists
        self.output_dir = Path(self.viz_config.get("output_dir", "data/visualizations"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("visualize")

    def close(self):
        """Close Neo4j driver."""
        self.driver.close()

    def _get_category_color(self, category: Optional[str]) -> str:
        """Get color for a given category."""
        category_colors = self.colors.get("category_colors", {})
        return category_colors.get(category, self.colors.get("default", "#95a5a6"))

    def _get_node_size(self, citation_count: int) -> int:
        """Calculate node size based on citation count."""
        base_size = self.node_config.get("base_size", 10)
        multiplier = self.node_config.get("citation_size_multiplier", 2)
        return base_size + (citation_count * multiplier)

    def _create_pyvis_network(self, height: str = "750px", width: str = "100%") -> Network:
        """Create a PyVis network with configuration."""
        nt = Network(
            height=height,
            width=width,
            bgcolor=self.export_config.get("background_color", "#ffffff"),
            directed=True,
            font_color="#2c3e50",
        )

        # Configure physics
        physics_enabled = self.physics_config.get("enabled", True)
        if physics_enabled:
            nt.set_options(f"""
            {{
              "physics": {{
                "enabled": true,
                "barnesHut": {{
                  "gravitationalConstant": {self.physics_config.get("gravity", -100)},
                  "centralGravity": 0.3,
                  "springLength": {self.physics_config.get("spring_length", 100)},
                  "springConstant": {self.physics_config.get("spring_strength", 0.1)},
                  "damping": 0.09,
                  "avoidOverlap": 0.5
                }},
                "maxVelocity": 50,
                "minVelocity": 0.1,
                "solver": "barnesHut",
                "timestep": 0.5,
                "stabilization": {{
                  "enabled": true,
                  "iterations": 1000,
                  "updateInterval": 50,
                  "onlyDynamicEdges": false,
                  "fit": true
                }}
              }}
            }}
            """)
        else:
            nt.toggle_physics(False)

        return nt

    def create_network_graph(
        self,
        arxiv_id: str,
        depth: int = 2,
        max_nodes: int = 100,
        direction: str = "both",
        output_file: Optional[str] = None,
        open_browser: bool = False,
    ) -> Optional[Network]:
        """
        Build a citation network around a paper.

        Args:
            arxiv_id: arXiv ID of the center paper
            depth: Maximum depth of traversal
            max_nodes: Maximum number of nodes to include
            direction: "both", "incoming", or "outgoing"
            output_file: Optional custom output file path
            open_browser: Whether to open the visualization in browser

        Returns:
            PyVis Network object or None on error
        """
        self.logger.info(f"Building network around {arxiv_id}")

        # Get network data using BFS
        network_data = self._build_network_data(
            arxiv_id, depth=depth, max_nodes=max_nodes, direction=direction
        )

        if "error" in network_data:
            self.logger.error(network_data["error"])
            return None

        nodes = network_data["nodes"]
        edges = network_data["edges"]

        self.logger.info(f"Network: {len(nodes)} nodes, {len(edges)} edges")

        # Create PyVis network
        nt = self._create_pyvis_network()

        # Add nodes
        for node in nodes:
            is_start = node.get("is_start", False)
            citation_count = node.get("citation_count", 0)

            color = self.colors.get("highlight", "#e74c3c") if is_start else self._get_category_color(node.get("category"))
            size = self._get_node_size(citation_count) if citation_count > 0 else self.node_config.get("base_size", 10)

            nt.add_node(
                node["arxiv_id"],
                label=node["title"][:40] + "..." if len(node["title"]) > 40 else node["title"],
                title=f"{node['title']}\nCategory: {node.get('category', 'N/A')}\nYear: {node.get('year', 'N/A')}\nCitations: {citation_count}",
                color=color,
                size=size,
                shape="star" if is_start else "dot",
                border_width=self.node_config.get("border_width", 2),
                font={"size": self.node_config.get("font_size", 12)},
            )

        # Add edges
        for edge in edges:
            nt.add_edge(
                edge["source"],
                edge["target"],
                color=self.colors.get("edge", "#95a5a6"),
                width=self.edge_config.get("width", 1),
                arrows="to",
            )

        # Generate output file
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"network_{arxiv_id.replace('.', '-')}_{timestamp}.html"
        else:
            output_file = Path(output_file)

        nt.save_graph(str(output_file))
        self.logger.info(f"Network saved to: {output_file}")

        if open_browser:
            webbrowser.open(f"file://{output_file.absolute()}")

        return nt

    def create_paths_graph(
        self,
        from_arxiv_id: str,
        to_arxiv_id: str,
        max_paths: int = 10,
        max_length: int = 5,
        output_file: Optional[str] = None,
        open_browser: bool = False,
    ) -> Optional[Network]:
        """
        Visualize citation paths between two papers.

        Args:
            from_arxiv_id: Starting paper arXiv ID
            to_arxiv_id: Target paper arXiv ID
            max_paths: Maximum number of paths to find
            max_length: Maximum path length
            output_file: Optional custom output file path
            open_browser: Whether to open the visualization in browser

        Returns:
            PyVis Network object or None on error
        """
        self.logger.info(f"Finding paths from {from_arxiv_id} to {to_arxiv_id}")

        # Get path data
        paths_data = self._find_paths_data(
            from_arxiv_id, to_arxiv_id, max_paths=max_paths, max_length=max_length
        )

        if "error" in paths_data:
            self.logger.error(paths_data["error"])
            return None

        paths = paths_data["paths"]
        self.logger.info(f"Found {len(paths)} path(s)")

        if not paths:
            self.logger.warning("No paths found between these papers")
            return None

        # Collect all unique nodes and edges
        all_nodes: Dict[str, Dict[str, Any]] = {}
        all_edges: Set[Tuple[str, str]] = set()

        for path in paths:
            for i, paper in enumerate(path["papers"]):
                arxiv_id = paper["arxiv_id"]
                if arxiv_id not in all_nodes:
                    all_nodes[arxiv_id] = {
                        "arxiv_id": arxiv_id,
                        "title": paper["title"],
                        "category": paper["category"],
                        "year": paper["year"],
                        "citation_count": paper.get("citation_count", 0),
                        "in_paths": 1,
                    }
                else:
                    all_nodes[arxiv_id]["in_paths"] += 1

                if i < len(path["papers"]) - 1:
                    edge = (arxiv_id, path["papers"][i + 1]["arxiv_id"])
                    all_edges.add(edge)

        # Create PyVis network
        nt = self._create_pyvis_network()

        # Add nodes
        for arxiv_id, node in all_nodes.items():
            is_start = arxiv_id == from_arxiv_id
            is_end = arxiv_id == to_arxiv_id

            if is_start or is_end:
                color = self.colors.get("highlight", "#e74c3c")
                shape = "star"
            else:
                color = self._get_category_color(node.get("category"))
                shape = "dot"

            size = self._get_node_size(node["in_paths"]) + 5

            nt.add_node(
                arxiv_id,
                label=node["title"][:40] + "..." if len(node["title"]) > 40 else node["title"],
                title=f"{node['title']}\nCategory: {node.get('category', 'N/A')}\nYear: {node.get('year', 'N/A')}\nIn {node['in_paths']} path(s)",
                color=color,
                size=size,
                shape=shape,
                border_width=self.node_config.get("border_width", 2),
                font={"size": self.node_config.get("font_size", 12)},
            )

        # Add edges
        for source, target in all_edges:
            nt.add_edge(
                source,
                target,
                color=self.colors.get("edge", "#95a5a6"),
                width=self.edge_config.get("width", 1),
                arrows="to",
            )

        # Generate output file
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"paths_{from_arxiv_id.replace('.', '-')}_to_{to_arxiv_id.replace('.', '-')}_{timestamp}.html"
        else:
            output_file = Path(output_file)

        nt.save_graph(str(output_file))
        self.logger.info(f"Paths saved to: {output_file}")

        if open_browser:
            webbrowser.open(f"file://{output_file.absolute()}")

        return nt

    def create_influential_graph(
        self,
        limit: int = 20,
        min_citations: int = 1,
        category: Optional[str] = None,
        output_file: Optional[str] = None,
        open_browser: bool = False,
    ) -> Optional[Network]:
        """
        Visualize most influential papers by citation count.

        Args:
            limit: Maximum number of papers to include
            min_citations: Minimum citation count
            category: Optional filter by category
            output_file: Optional custom output file path
            open_browser: Whether to open the visualization in browser

        Returns:
            PyVis Network object or None on error
        """
        self.logger.info(f"Building influential papers graph (limit={limit}, min_citations={min_citations})")

        # Get influential papers
        papers = self._get_influential_papers(limit, min_citations, category)

        if not papers:
            self.logger.warning("No papers found matching criteria")
            return None

        self.logger.info(f"Found {len(papers)} influential papers")

        # Create PyVis network
        nt = self._create_pyvis_network()

        # Add nodes (influential papers)
        for paper in papers:
            citation_count = paper["citation_count"]
            color = self._get_category_color(paper["category"])
            size = self._get_node_size(citation_count) + 10

            nt.add_node(
                paper["arxiv_id"],
                label=paper["title"][:40] + "..." if len(paper["title"]) > 40 else paper["title"],
                title=f"{paper['title']}\nCategory: {paper['category']}\nYear: {paper['year']}\nCitations: {citation_count}",
                color=color,
                size=size,
                shape="dot",
                border_width=self.node_config.get("border_width", 2),
                font={"size": self.node_config.get("font_size", 12)},
            )

        # Add edges between influential papers
        for i, source_paper in enumerate(papers):
            for target_paper in papers[i + 1:]:
                if self._paper_cites(source_paper["arxiv_id"], target_paper["arxiv_id"]):
                    nt.add_edge(
                        source_paper["arxiv_id"],
                        target_paper["arxiv_id"],
                        color=self.colors.get("edge", "#95a5a6"),
                        width=self.edge_config.get("width", 1),
                        arrows="to",
                    )

        # Generate output file
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            category_suffix = f"_{category}" if category else ""
            output_file = self.output_dir / f"influential{category_suffix}_{timestamp}.html"
        else:
            output_file = Path(output_file)

        nt.save_graph(str(output_file))
        self.logger.info(f"Influential graph saved to: {output_file}")

        if open_browser:
            webbrowser.open(f"file://{output_file.absolute()}")

        return nt

    def create_category_graph(
        self,
        category_code: str,
        limit: int = 50,
        output_file: Optional[str] = None,
        open_browser: bool = False,
    ) -> Optional[Network]:
        """
        Visualize papers in a specific category.

        Args:
            category_code: arXiv category code (e.g., cs.AI)
            limit: Maximum number of papers to include
            output_file: Optional custom output file path
            open_browser: Whether to open the visualization in browser

        Returns:
            PyVis Network object or None on error
        """
        self.logger.info(f"Building category graph for {category_code}")

        # Get papers in category
        papers = self._get_papers_by_category(category_code, limit)

        if not papers:
            self.logger.warning(f"No papers found in category {category_code}")
            return None

        self.logger.info(f"Found {len(papers)} papers in {category_code}")

        # Create PyVis network
        nt = self._create_pyvis_network()

        # Add nodes
        for paper in papers:
            citation_count = paper["citation_count"]
            color = self._get_category_color(paper["category"])

            if citation_count == 0:
                color = self.colors.get("no_citations", "#bdc3c7")

            size = self._get_node_size(citation_count) if citation_count > 0 else self.node_config.get("base_size", 10)

            nt.add_node(
                paper["arxiv_id"],
                label=paper["title"][:40] + "..." if len(paper["title"]) > 40 else paper["title"],
                title=f"{paper['title']}\nCategory: {paper['category']}\nYear: {paper['year']}\nCitations: {citation_count}",
                color=color,
                size=size,
                shape="dot",
                border_width=self.node_config.get("border_width", 2),
                font={"size": self.node_config.get("font_size", 12)},
            )

        # Add edges (citations within the category)
        for i, source_paper in enumerate(papers):
            for target_paper in papers[i + 1:]:
                if self._paper_cites(source_paper["arxiv_id"], target_paper["arxiv_id"]):
                    nt.add_edge(
                        source_paper["arxiv_id"],
                        target_paper["arxiv_id"],
                        color=self.colors.get("edge", "#95a5a6"),
                        width=self.edge_config.get("width", 1),
                        arrows="to",
                    )

        # Generate output file
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"category_{category_code.replace('.', '-')}_{timestamp}.html"
        else:
            output_file = Path(output_file)

        nt.save_graph(str(output_file))
        self.logger.info(f"Category graph saved to: {output_file}")

        if open_browser:
            webbrowser.open(f"file://{output_file.absolute()}")

        return nt

    def get_categories(self) -> List[Dict[str, Any]]:
        """
        List all categories with paper counts.

        Returns:
            List of category dictionaries with code and count
        """
        query = """
            MATCH (p:Paper)
            WITH p.primary_category AS category, count(p) AS paper_count
            ORDER BY paper_count DESC
            RETURN category, paper_count
        """

        with self.driver.session() as session:
            result = session.run(query)
            return [{"category": r["category"], "count": r["paper_count"]} for r in result]

    # --- Neo4j query methods ---

    def _build_network_data(
        self,
        arxiv_id: str,
        depth: int,
        max_nodes: int,
        direction: str,
    ) -> Dict[str, Any]:
        """Build network data using BFS traversal."""
        from collections import deque

        visited: Set[str] = set()
        queue = deque([(arxiv_id, 0)])
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        # Get starting paper
        start_paper = self._get_paper(arxiv_id)
        if not start_paper:
            return {"error": f"Paper {arxiv_id} not found"}

        visited.add(arxiv_id)
        nodes[arxiv_id] = {
            "arxiv_id": start_paper["arxiv_id"],
            "title": start_paper["title"],
            "category": start_paper["category"],
            "year": start_paper["year"],
            "citation_count": start_paper.get("citation_count", 0),
            "is_start": True,
        }

        while queue and len(nodes) < max_nodes:
            current_id, d = queue.popleft()

            if d >= depth:
                continue

            # Get citations based on direction
            incoming = []
            outgoing = []

            if direction in ("both", "incoming"):
                incoming = self._get_papers_citing(current_id, limit=50)
            if direction in ("both", "outgoing"):
                outgoing = self._get_papers_cited_by(current_id, limit=50)

            # Process incoming
            for paper in incoming:
                if paper["arxiv_id"] not in visited and len(nodes) < max_nodes:
                    visited.add(paper["arxiv_id"])
                    queue.append((paper["arxiv_id"], d + 1))

                    nodes[paper["arxiv_id"]] = {
                        "arxiv_id": paper["arxiv_id"],
                        "title": paper["title"],
                        "category": paper["category"],
                        "year": paper["year"],
                        "citation_count": paper.get("citation_count", 0),
                        "is_start": False,
                    }

                edges.append({
                    "source": paper["arxiv_id"],
                    "target": current_id,
                })

            # Process outgoing
            for paper in outgoing:
                if paper["arxiv_id"] not in visited and len(nodes) < max_nodes:
                    visited.add(paper["arxiv_id"])
                    queue.append((paper["arxiv_id"], d + 1))

                    nodes[paper["arxiv_id"]] = {
                        "arxiv_id": paper["arxiv_id"],
                        "title": paper["title"],
                        "category": paper["category"],
                        "year": paper["year"],
                        "citation_count": paper.get("citation_count", 0),
                        "is_start": False,
                    }

                edges.append({
                    "source": current_id,
                    "target": paper["arxiv_id"],
                })

        return {
            "nodes": list(nodes.values()),
            "edges": edges,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        }

    def _find_paths_data(
        self,
        from_arxiv_id: str,
        to_arxiv_id: str,
        max_paths: int,
        max_length: int,
    ) -> Dict[str, Any]:
        """Find citation paths between two papers using BFS."""
        paths = []
        visited_paths: Set[Tuple[str, ...]] = set()

        # Check if papers exist
        from_paper = self._get_paper(from_arxiv_id)
        to_paper = self._get_paper(to_arxiv_id)

        if not from_paper:
            return {"error": f"Paper {from_arxiv_id} not found"}
        if not to_paper:
            return {"error": f"Paper {to_arxiv_id} not found"}

        # BFS for paths
        from collections import deque
        queue: List[Tuple[str, List[Dict[str, Any]]]] = [(from_arxiv_id, [from_paper])]

        while queue and len(paths) < max_paths:
            current_id, path = queue.pop(0)

            if len(path) > max_length + 1:
                continue

            if current_id == to_arxiv_id:
                path_key = tuple(p["arxiv_id"] for p in path)
                if path_key not in visited_paths:
                    visited_paths.add(path_key)
                    paths.append({"papers": path, "length": len(path) - 1})
                continue

            # Explore outgoing citations
            cited = self._get_papers_cited_by(current_id, limit=20)
            for paper in cited:
                if not any(p["arxiv_id"] == paper["arxiv_id"] for p in path):
                    queue.append((paper["arxiv_id"], path + [paper]))

        return {"paths": paths}

    def _get_paper(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Get a paper by arXiv ID with citation count."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                OPTIONAL MATCH (p)<-[r:CITES]-()
                RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                       p.primary_category AS category, p.year AS year,
                       count(r) AS citation_count
            """, arxiv_id=arxiv_id)
            record = result.single()
            if record:
                return {
                    "arxiv_id": record["arxiv_id"],
                    "title": record["title"],
                    "category": record["category"],
                    "year": record["year"],
                    "citation_count": record["citation_count"],
                }
        return None

    def _get_papers_citing(self, arxiv_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get papers that cite the given paper."""
        query = """
            MATCH (p:Paper {arxiv_id: $arxiv_id})<-[:CITES]-(citing:Paper)
            OPTIONAL MATCH (citing)<-[r:CITES]-()
            RETURN citing.arxiv_id AS arxiv_id, citing.title AS title,
                   citing.primary_category AS category, citing.year AS year,
                   count(r) AS citation_count
            ORDER BY citation_count DESC
        """
        if limit:
            query += f" LIMIT {limit}"

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [dict(r) for r in result]

    def _get_papers_cited_by(self, arxiv_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get papers cited by the given paper."""
        query = """
            MATCH (p:Paper {arxiv_id: $arxiv_id})-[:CITES]->(cited:Paper)
            OPTIONAL MATCH (cited)<-[r:CITES]-()
            RETURN cited.arxiv_id AS arxiv_id, cited.title AS title,
                   cited.primary_category AS category, cited.year AS year,
                   count(r) AS citation_count
            ORDER BY citation_count DESC
        """
        if limit:
            query += f" LIMIT {limit}"

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [dict(r) for r in result]

    def _get_influential_papers(
        self,
        limit: int,
        min_citations: int,
        category: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Get most influential papers by citation count."""
        query = """
            MATCH (p:Paper)<-[r:CITES]-()
            WITH p, count(r) AS citation_count
            WHERE citation_count >= $min_citations
        """

        params = {"min_citations": min_citations, "limit": limit}

        if category:
            query += " AND p.primary_category = $category"
            params["category"] = category

        query += """
            RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                   p.primary_category AS category, p.year AS year,
                   citation_count
            ORDER BY citation_count DESC
            LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(r) for r in result]

    def _get_papers_by_category(self, category_code: str, limit: int) -> List[Dict[str, Any]]:
        """Get papers in a specific category with citation counts."""
        query = """
            MATCH (p:Paper {primary_category: $category})
            OPTIONAL MATCH (p)<-[r:CITES]-()
            RETURN p.arxiv_id AS arxiv_id, p.title AS title,
                   p.primary_category AS category, p.year AS year,
                   count(r) AS citation_count
            ORDER BY citation_count DESC
            LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(query, category=category_code, limit=limit)
            return [dict(r) for r in result]

    def _paper_cites(self, source_id: str, target_id: str) -> bool:
        """Check if source paper cites target paper."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (s:Paper {arxiv_id: $source_id})-[:CITES]->(t:Paper {arxiv_id: $target_id})
                RETURN count(*) > 0 AS cites
            """, source_id=source_id, target_id=target_id)
            record = result.single()
            return record["cites"] if record else False


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize arXiv citation graph using PyVis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/14_visualize_graph.py network 2301.07041
  python scripts/14_visualize_graph.py network 2301.07041 --depth 2 --max-nodes 50
  python scripts/14_visualize_graph.py paths 2301.07041 2301.08420
  python scripts/14_visualize_graph.py influential --limit 20
  python scripts/14_visualize_graph.py category cs.AI --limit 30
  python scripts/14_visualize_graph.py categories
        """
    )

    parser.add_argument(
        "command",
        choices=["network", "paths", "influential", "category", "categories"],
        help="Command to execute"
    )

    parser.add_argument(
        "arxiv_id",
        nargs="?",
        help="arXiv ID of the paper (for network, paths, category commands)"
    )

    parser.add_argument(
        "--to-arxiv-id",
        help="Target arXiv ID for path finding (required for paths command)"
    )

    parser.add_argument(
        "--config",
        default="config/viz.yaml",
        help="Path to visualization configuration file (default: config/viz.yaml)"
    )

    parser.add_argument(
        "--settings",
        default="config/settings.yaml",
        help="Path to Neo4j settings file (default: config/settings.yaml)"
    )

    parser.add_argument(
        "--depth",
        type=int,
        help="Maximum depth for network traversal (default: from config)"
    )

    parser.add_argument(
        "--max-nodes",
        type=int,
        help="Maximum number of nodes to include (default: from config)"
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of results for influential/category commands"
    )

    parser.add_argument(
        "--min-citations",
        type=int,
        default=1,
        help="Minimum citation count for influential papers (default: 1)"
    )

    parser.add_argument(
        "--max-paths",
        type=int,
        default=10,
        help="Maximum number of paths to find (default: 10)"
    )

    parser.add_argument(
        "--direction",
        choices=["both", "incoming", "outgoing"],
        default="both",
        help="Direction for network traversal (default: both)"
    )

    parser.add_argument(
        "--output",
        help="Custom output file path (default: auto-generated)"
    )

    parser.add_argument(
        "--open",
        action="store_true",
        help="Open visualization in browser after generation"
    )

    return parser.parse_args()


def main():
    """Main entry point for the visualization script."""
    args = parse_arguments()

    # Load Neo4j settings
    settings_path = Path(args.settings)
    if not settings_path.exists():
        print(f"Error: Settings file not found: {args.settings}")
        return 1

    with open(settings_path, "r") as f:
        settings = yaml.safe_load(f)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s: %(message)s'
    )
    logger = logging.getLogger("visualize")

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.settings)

    # Initialize visualizer
    try:
        visualizer = CitationGraphVisualizer(
            neo4j_uri=neo4j_creds["uri"],
            neo4j_username=neo4j_creds["username"],
            neo4j_password=neo4j_creds["password"],
            config_path=args.config,
        )

        command = args.command

        if command == "network":
            if not args.arxiv_id:
                print("Error: arxiv_id is required for 'network' command")
                return 1

            depth = args.depth or visualizer.viz_config.get("default_depth", 2)
            max_nodes = args.max_nodes or visualizer.viz_config.get("max_nodes", 100)

            visualizer.create_network_graph(
                arxiv_id=args.arxiv_id,
                depth=depth,
                max_nodes=max_nodes,
                direction=args.direction,
                output_file=args.output,
                open_browser=args.open,
            )

        elif command == "paths":
            if not args.arxiv_id or not args.to_arxiv_id:
                print("Error: arxiv_id and --to-arxiv-id are required for 'paths' command")
                return 1

            visualizer.create_paths_graph(
                from_arxiv_id=args.arxiv_id,
                to_arxiv_id=args.to_arxiv_id,
                max_paths=args.max_paths,
                max_length=depth if (depth := args.depth) else 5,
                output_file=args.output,
                open_browser=args.open,
            )

        elif command == "influential":
            limit = args.limit or 20

            visualizer.create_influential_graph(
                limit=limit,
                min_citations=args.min_citations,
                category=args.arxiv_id,  # Using arxiv_id arg for category
                output_file=args.output,
                open_browser=args.open,
            )

        elif command == "category":
            if not args.arxiv_id:
                print("Error: arxiv_id (category code) is required for 'category' command")
                return 1

            limit = args.limit or 50

            visualizer.create_category_graph(
                category_code=args.arxiv_id,
                limit=limit,
                output_file=args.output,
                open_browser=args.open,
            )

        elif command == "categories":
            categories = visualizer.get_categories()

            print("\nCategories:")
            print("=" * 50)
            for cat in categories:
                print(f"  {cat['category']}: {cat['count']} papers")
            print()

        visualizer.close()
        logger.info("Visualization completed successfully")

    except Exception as e:
        logger.error(f"Error during visualization: {e}")
        raise

    return 0


if __name__ == "__main__":
    main()