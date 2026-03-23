#!/usr/bin/env python3
"""
Script 11: Entity-Based Search for arXiv papers.

This script provides tools for searching papers using entities, authors,
and other metadata extracted from papers.

Features:
- Search by entity name (methods, concepts, datasets, metrics, tools)
- Search by author name
- Search by category
- Filter by publication date
- Entity co-occurrence analysis
- Find related entities

Usage:
    # Search papers by entity
    python scripts/11_entity_search.py entity "transformer" --type methods

    # Search by author
    python scripts/11_entity_search.py author "Smith"

    # Search by category
    python scripts/11_entity_search.py category cs.AI

    # Entity co-occurrence
    python scripts/11_entity_search.py co-occurrence "transformer" "attention"

    # Find related entities
    python scripts/11_entity_search.py related "transformer"

    # Entity statistics
    python scripts/11_entity_search.py stats
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from neo4j import GraphDatabase


# Available entity types
ENTITY_TYPES = ["methods", "datasets", "metrics", "concepts", "tools"]


@dataclass
class PaperInfo:
    """Information about a paper."""
    arxiv_id: str
    title: str
    primary_category: str
    year: int
    submission_date: Optional[str] = None
    abstract: Optional[str] = None


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / "11_entity_search.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("entity_search")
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


class EntitySearcher:
    """Search for papers using entities and metadata."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
    ):
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.logger = logging.getLogger("entity_search")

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
            submission_date=record.get("submission_date"),
            abstract=record.get("abstract"),
        )

    def search_by_entity(
        self,
        entity_name: str,
        entity_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[PaperInfo]:
        """
        Search for papers that mention a specific entity.

        Args:
            entity_name: Name of the entity to search for
            entity_type: Optional entity type filter (methods, concepts, etc.)
            limit: Optional limit on number of results

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper)-[r:MENTIONS]->(e:Entity)
            WHERE toLower(e.name) CONTAINS toLower($entity_name)
        """

        if entity_type:
            query += " AND e.type = $entity_type"

        query += """
            RETURN DISTINCT p.arxiv_id AS arxiv_id,
                   p.title AS title,
                   p.primary_category AS primary_category,
                   p.year AS year,
                   p.submission_date AS submission_date,
                   p.abstract AS abstract
            ORDER BY p.submission_date DESC
        """

        if limit:
            query += f" LIMIT {limit}"

        params = {"entity_name": entity_name}
        if entity_type:
            params["entity_type"] = entity_type

        with self.driver.session() as session:
            result = session.run(query, params)
            return [self._paper_from_record(dict(r)) for r in result]

    def search_by_author(
        self,
        author_name: str,
        limit: Optional[int] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[PaperInfo]:
        """
        Search for papers by a specific author.

        Args:
            author_name: Name of the author to search for
            limit: Optional limit on number of results
            year_from: Optional minimum publication year
            year_to: Optional maximum publication year

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper)-[r:AUTHORED_BY]->(a:Author)
            WHERE toLower(a.name) CONTAINS toLower($author_name)
        """

        if year_from is not None:
            query += " AND p.year >= $year_from"
        if year_to is not None:
            query += " AND p.year <= $year_to"

        query += """
            RETURN DISTINCT p.arxiv_id AS arxiv_id,
                   p.title AS title,
                   p.primary_category AS primary_category,
                   p.year AS year,
                   p.submission_date AS submission_date,
                   p.abstract AS abstract
            ORDER BY p.year DESC, p.arxiv_id
        """

        if limit:
            query += f" LIMIT {limit}"

        params = {"author_name": author_name}
        if year_from is not None:
            params["year_from"] = year_from
        if year_to is not None:
            params["year_to"] = year_to

        with self.driver.session() as session:
            result = session.run(query, params)
            return [self._paper_from_record(dict(r)) for r in result]

    def search_by_category(
        self,
        category: str,
        limit: Optional[int] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[PaperInfo]:
        """
        Search for papers by category.

        Args:
            category: arXiv category code (e.g., cs.AI, cs.LG)
            limit: Optional limit on number of results
            year_from: Optional minimum publication year
            year_to: Optional maximum publication year

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper)
            WHERE p.primary_category = $category
        """

        if year_from is not None:
            query += " AND p.year >= $year_from"
        if year_to is not None:
            query += " AND p.year <= $year_to"

        query += """
            RETURN p.arxiv_id AS arxiv_id,
                   p.title AS title,
                   p.primary_category AS primary_category,
                   p.year AS year,
                   p.submission_date AS submission_date,
                   p.abstract AS abstract
            ORDER BY p.year DESC, p.arxiv_id
        """

        if limit:
            query += f" LIMIT {limit}"

        params = {"category": category}
        if year_from is not None:
            params["year_from"] = year_from
        if year_to is not None:
            params["year_to"] = year_to

        with self.driver.session() as session:
            result = session.run(query, params)
            return [self._paper_from_record(dict(r)) for r in result]

    def find_co_occurrences(
        self,
        entity1: str,
        entity2: str,
        limit: Optional[int] = None,
    ) -> List[PaperInfo]:
        """
        Find papers that mention both entities (co-occurrence analysis).

        Args:
            entity1: First entity name
            entity2: Second entity name
            limit: Optional limit on number of results

        Returns:
            List of PaperInfo objects
        """
        query = """
            MATCH (p:Paper)-[:MENTIONS]->(e1:Entity)
            MATCH (p)-[:MENTIONS]->(e2:Entity)
            WHERE toLower(e1.name) CONTAINS toLower($entity1)
              AND toLower(e2.name) CONTAINS toLower($entity2)
              AND e1.entity_id <> e2.entity_id
            RETURN DISTINCT p.arxiv_id AS arxiv_id,
                   p.title AS title,
                   p.primary_category AS primary_category,
                   p.year AS year,
                   p.submission_date AS submission_date,
                   p.abstract AS abstract
            ORDER BY p.year DESC, p.arxiv_id
        """

        if limit:
            query += f" LIMIT {limit}"

        with self.driver.session() as session:
            result = session.run(query, {"entity1": entity1, "entity2": entity2})
            return [self._paper_from_record(dict(r)) for r in result]

    def find_related_entities(
        self,
        entity_name: str,
        entity_type: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Find entities that frequently appear together with a given entity.

        Args:
            entity_name: Name of the entity to find related entities for
            entity_type: Optional entity type filter
            limit: Maximum number of related entities to return

        Returns:
            List of dictionaries with entity information and co-occurrence count
        """
        query = """
            MATCH (p:Paper)-[:MENTIONS]->(e1:Entity)
            MATCH (p)-[:MENTIONS]->(e2:Entity)
            WHERE toLower(e1.name) CONTAINS toLower($entity_name)
              AND e1.entity_id <> e2.entity_id
        """

        if entity_type:
            query += " AND e2.type = $entity_type"

        query += """
            RETURN e2.name AS name,
                   e2.type AS type,
                   count(DISTINCT p) AS co_occurrence_count
            ORDER BY co_occurrence_count DESC
            LIMIT $limit
        """

        params = {"entity_name": entity_name, "limit": limit}
        if entity_type:
            params["entity_type"] = entity_type

        with self.driver.session() as session:
            result = session.run(query, params)
            return [
                {"name": r["name"], "type": r["type"], "count": r["co_occurrence_count"]}
                for r in result
            ]

    def find_authors_for_entity(
        self,
        entity_name: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Find authors who have written papers mentioning a specific entity.

        Args:
            entity_name: Name of the entity
            limit: Maximum number of authors to return

        Returns:
            List of dictionaries with author information and paper count
        """
        query = """
            MATCH (a:Author)<-[r:AUTHORED_BY]-(p:Paper)-[:MENTIONS]->(e:Entity)
            WHERE toLower(e.name) CONTAINS toLower($entity_name)
            RETURN a.name AS name,
                   count(DISTINCT p) AS paper_count
            ORDER BY paper_count DESC
            LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(query, {"entity_name": entity_name, "limit": limit})
            return [
                {"name": r["name"], "paper_count": r["paper_count"]}
                for r in result
            ]

    def get_entity_statistics(self) -> Dict[str, Any]:
        """Get statistics on entities and their relationships."""
        stats = {}

        with self.driver.session() as session:
            # Total entities
            result = session.run("MATCH (e:Entity) RETURN count(e) AS total")
            stats["total_entities"] = result.single()["total"]

            # Entities by type
            for entity_type in ENTITY_TYPES:
                result = session.run("""
                    MATCH (e:Entity {type: $type})
                    RETURN count(e) AS total
                """, type=entity_type)
                stats[f"entities_{entity_type}"] = result.single()["total"]

            # Top entities by mentions
            result = session.run("""
                MATCH (e:Entity)<-[r:MENTIONS]-()
                RETURN e.type AS type, e.name AS name, count(r) AS mentions
                ORDER BY mentions DESC
                LIMIT 20
            """)
            stats["top_entities"] = [
                {"type": r["type"], "name": r["name"], "mentions": r["mentions"]}
                for r in result
            ]

            # Total authors
            result = session.run("MATCH (a:Author) RETURN count(a) AS total")
            stats["total_authors"] = result.single()["total"]

            # Top authors by paper count
            result = session.run("""
                MATCH (a:Author)<-[:AUTHORED_BY]-(p:Paper)
                RETURN a.name AS name, count(p) AS paper_count
                ORDER BY paper_count DESC
                LIMIT 20
            """)
            stats["top_authors"] = [
                {"name": r["name"], "paper_count": r["paper_count"]}
                for r in result
            ]

            # Papers by category
            result = session.run("""
                MATCH (p:Paper)
                RETURN p.primary_category AS category, count(p) AS paper_count
                ORDER BY paper_count DESC
            """)
            stats["by_category"] = [
                {"category": r["category"], "paper_count": r["paper_count"]}
                for r in result
            ]

        return stats


def print_papers(papers: List[PaperInfo], show_abstract: bool = False) -> None:
    """Print papers in a formatted table."""
    if not papers:
        print("  No papers found.")
        return

    print(f"  Found {len(papers)} paper(s):\n")

    for i, paper in enumerate(papers, 1):
        print(f"  {i}. {paper.arxiv_id}")
        print(f"     Title: {paper.title[:80]}{'...' if len(paper.title) > 80 else ''}")
        print(f"     Category: {paper.primary_category} | Year: {paper.year}")
        if show_abstract and paper.abstract:
            print(f"     Abstract: {paper.abstract[:150]}...")
        print()


def print_related_entities(entities: List[Dict[str, Any]]) -> None:
    """Print related entities."""
    if not entities:
        print("  No related entities found.")
        return

    print(f"  Found {len(entities)} related entities:\n")

    for i, entity in enumerate(entities, 1):
        print(f"  {i}. [{entity['type']}] {entity['name']}")
        print(f"     Co-occurrences: {entity['count']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Search papers using entities and metadata"
    )
    parser.add_argument(
        "command",
        choices=["entity", "author", "category", "co-occurrence", "related", "stats"],
        help="Command to execute"
    )
    parser.add_argument(
        "value",
        nargs="?",
        help="Value for the command (entity name, author, category, etc.)"
    )
    parser.add_argument(
        "value2",
        nargs="?",
        help="Second value for co-occurrence command"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--type",
        choices=ENTITY_TYPES,
        help="Entity type filter for entity search"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of results"
    )
    parser.add_argument(
        "--year-from",
        type=int,
        help="Minimum publication year filter"
    )
    parser.add_argument(
        "--year-to",
        type=int,
        help="Maximum publication year filter"
    )
    parser.add_argument(
        "--show-abstract",
        action="store_true",
        help="Show abstract for papers"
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
    neo4j_creds = get_neo4j_credentials(args.config)

    # Initialize searcher
    searcher = EntitySearcher(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
    )

    try:
        command = args.command

        if command == "entity":
            # Search papers by entity
            if not args.value:
                parser.error("value is required for 'entity' command")

            papers = searcher.search_by_entity(
                entity_name=args.value,
                entity_type=args.type,
                limit=args.limit,
            )
            print(f"\nPapers mentioning '{args.value}':")
            print("=" * 60)
            print_papers(papers, show_abstract=args.show_abstract)

        elif command == "author":
            # Search papers by author
            if not args.value:
                parser.error("value is required for 'author' command")

            papers = searcher.search_by_author(
                author_name=args.value,
                limit=args.limit,
                year_from=args.year_from,
                year_to=args.year_to,
            )
            print(f"\nPapers by author '{args.value}':")
            print("=" * 60)
            print_papers(papers, show_abstract=args.show_abstract)

        elif command == "category":
            # Search papers by category
            if not args.value:
                parser.error("value is required for 'category' command")

            papers = searcher.search_by_category(
                category=args.value,
                limit=args.limit,
                year_from=args.year_from,
                year_to=args.year_to,
            )
            print(f"\nPapers in category '{args.value}':")
            print("=" * 60)
            print_papers(papers, show_abstract=args.show_abstract)

        elif command == "co-occurrence":
            # Find papers with entity co-occurrence
            if not args.value or not args.value2:
                parser.error("two values are required for 'co-occurrence' command")

            papers = searcher.find_co_occurrences(
                entity1=args.value,
                entity2=args.value2,
                limit=args.limit,
            )
            print(f"\nPapers mentioning both '{args.value}' and '{args.value2}':")
            print("=" * 60)
            print_papers(papers, show_abstract=args.show_abstract)

        elif command == "related":
            # Find related entities
            if not args.value:
                parser.error("value is required for 'related' command")

            entities = searcher.find_related_entities(
                entity_name=args.value,
                entity_type=args.type,
                limit=args.limit or 20,
            )
            print(f"\nEntities related to '{args.value}':")
            print("=" * 60)
            print_related_entities(entities)

            # Also show authors who use this entity
            authors = searcher.find_authors_for_entity(
                entity_name=args.value,
                limit=args.limit or 10,
            )
            if authors:
                print(f"\nAuthors mentioning '{args.value}':")
                print("=" * 60)
                for i, author in enumerate(authors, 1):
                    print(f"  {i}. {author['name']} ({author['paper_count']} papers)")
                print()

        elif command == "stats":
            # Show entity statistics
            stats = searcher.get_entity_statistics()

            print("\nEntity Search Statistics:")
            print("=" * 60)
            print(f"Total entities: {stats['total_entities']}")
            print(f"Total authors: {stats['total_authors']}")
            print()

            # Entities by type
            print("Entities by type:")
            for entity_type in ENTITY_TYPES:
                count = stats.get(f"entities_{entity_type}", 0)
                print(f"  {entity_type}: {count}")
            print()

            # Top entities
            if stats.get("top_entities"):
                print("Top 20 most mentioned entities:")
                for i, entity in enumerate(stats["top_entities"], 1):
                    print(f"  {i}. [{entity['type']}] {entity['name']} ({entity['mentions']} mentions)")
                print()

            # Top authors
            if stats.get("top_authors"):
                print("Top 20 authors by paper count:")
                for i, author in enumerate(stats["top_authors"], 1):
                    print(f"  {i}. {author['name']} ({author['paper_count']} papers)")
                print()

            # Papers by category
            if stats.get("by_category"):
                print("Papers by category:")
                for cat in stats["by_category"]:
                    print(f"  {cat['category']}: {cat['paper_count']} papers")
                print()

    finally:
        searcher.close()
        logger.info("Entity search completed")


if __name__ == "__main__":
    main()