#!/usr/bin/env python3
"""
Script 07: Extract and build citation relationships between papers.

This script parses the full_text of papers to extract citations and creates
CITES relationships between papers in Neo4j.

Citations are extracted using:
1. ArXiv ID patterns (e.g., arXiv:2301.12345v1, 2301.12345, etc.)
2. DOI patterns
3. Reference section parsing

Usage:
    python scripts/07_build_citations.py
    python scripts/07_build_citations.py --paper-id 2301.12345v1
    python scripts/07_build_citations.py --limit 100
"""

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from neo4j import GraphDatabase
from tqdm import tqdm


# Citation extraction patterns
ARXIV_ID_PATTERNS = [
    # Match arXiv IDs like: arXiv:2301.12345v1, arXiv:2301.12345,
    # 2301.12345v1
    r'(?i)(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)',
    # Match old arXiv IDs like: cs/1234567, math-ph/1234567
    r'(?i)(?:arxiv:)?([a-z-]+/\d{7})',
]

DOI_PATTERNS = [
    # Match DOIs
    r'(?:doi:|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[^\s]+)',
]

# Common citation phrase patterns to identify reference section
REFERENCE_SECTION_PATTERNS = [
    r'^\s*(references|bibliography|citations?)\s*$',
    r'^\s*(References|Bibliography|Citations?)\s*$',
]

# Patterns to skip (not citations)
SKIP_PATTERNS = [
    r'(?i)to appear',
    r'(?i)submitted to',
    r'(?i)under review',
    r'(?i)preprint',
    r'(?i)personal communication',
    r'(?i)in preparation',
    r'(?i)forthcoming',
]


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / \
        "07_build_citations.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("citation_builder")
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


class CitationExtractor:
    """Extract citations from paper text."""

    def __init__(self):
        self.logger = logging.getLogger("citation_builder")
        # Compile all patterns
        self.arxiv_patterns = [
            re.compile(p, re.IGNORECASE) for p in ARXIV_ID_PATTERNS
        ]
        self.doi_patterns = [
            re.compile(p, re.IGNORECASE) for p in DOI_PATTERNS
        ]
        self.ref_section_patterns = [
            re.compile(p, re.IGNORECASE) for p in REFERENCE_SECTION_PATTERNS
        ]
        self.skip_patterns = [
            re.compile(p, re.IGNORECASE) for p in SKIP_PATTERNS
        ]

    def extract_arxiv_ids(self, text: str) -> Set[str]:
        """
        Extract arXiv IDs from text.

        Args:
            text: Text to search

        Returns:
            Set of arXiv IDs found
        """
        arxiv_ids = set()
        for pattern in self.arxiv_patterns:
            matches = pattern.findall(text)
            for match in matches:
                arxiv_ids.add(match.lower())
        return arxiv_ids

    def extract_dois(self, text: str) -> Set[str]:
        """
        Extract DOIs from text.

        Args:
            text: Text to search

        Returns:
            Set of DOIs found
        """
        dois = set()
        for pattern in self.doi_patterns:
            matches = pattern.findall(text)
            for match in matches:
                dois.add(match)
        return dois

    def find_reference_section(self, text: str) -> Tuple[int, Optional[int]]:
        """
        Find the reference section in the text.

        Args:
            text: Full text of paper

        Returns:
            Tuple of (start_line, end_line) or (0, None) if not found
        """
        lines = text.split('\n')
        ref_start = None

        for i, line in enumerate(lines):
            for pattern in self.ref_section_patterns:
                if pattern.match(line):
                    ref_start = i
                    break
            if ref_start:
                break

        return (ref_start, None) if ref_start else (0, None)

    def extract_citations_from_paper(
            self, paper: Dict[str, Any]) -> Dict[str, Set[str]]:
        """
        Extract all citations from a paper.

        Args:
            paper: Paper dictionary with full_text

        Returns:
            Dictionary with 'arxiv_ids' and 'dois' sets
        """
        full_text = paper.get("full_text", "")
        if not full_text:
            return {"arxiv_ids": set(), "dois": set()}

        # Try to find and use reference section only
        ref_start, ref_end = self.find_reference_section(full_text)

        if ref_start:
            # Extract from reference section only
            lines = full_text.split('\n')
            if ref_end:
                text_to_search = '\n'.join(lines[ref_start:ref_end])
            else:
                text_to_search = '\n'.join(lines[ref_start:])
            self.logger.debug(
                f"Found reference section at line {ref_start} "
                f"for {paper.get('arxiv_id')}"
            )
        else:
            # Search entire text
            text_to_search = full_text
            self.logger.debug(
                f"No reference section found for {paper.get('arxiv_id')}, "
                f"searching full text"
            )

        # Extract citations
        arxiv_ids = self.extract_arxiv_ids(text_to_search)
        dois = self.extract_dois(text_to_search)

        # Filter out skip patterns
        arxiv_ids = self._filter_skips(arxiv_ids)
        dois = self._filter_skips(dois)

        # Remove self-citations
        self_arxiv_id = paper.get("arxiv_id", "")
        if self_arxiv_id in arxiv_ids:
            arxiv_ids.remove(self_arxiv_id)

        self.logger.debug(
            f"Extracted {len(arxiv_ids)} arXiv IDs and {len(dois)} DOIs "
            f"for {paper.get('arxiv_id')}"
        )

        return {"arxiv_ids": arxiv_ids, "dois": dois}

    def _filter_skips(self, items: Set[str]) -> Set[str]:
        """Filter out items that match skip patterns."""
        filtered = set()
        for item in items:
            skip = False
            for pattern in self.skip_patterns:
                if pattern.search(item):
                    skip = True
                    break
            if not skip:
                filtered.add(item)
        return filtered


class CitationBuilder:
    """Build citation relationships in Neo4j."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
    ):
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.extractor = CitationExtractor()
        self.logger = logging.getLogger("citation_builder")

    def close(self):
        """Close Neo4j driver."""
        self.driver.close()

    def setup_schema(self) -> None:
        """Set up schema for citation relationships."""
        with self.driver.session() as session:
            # Create constraint for CITES relationships to avoid duplicates
            try:
                session.run("""
                    CREATE CONSTRAINT citation_unique IF NOT EXISTS
                    FOR ()-[r:CITES]-()
                    REQUIRE r.source_id IS UNIQUE
                """)
                self.logger.info("Created/verified citation_unique constraint")
            except Exception as e:
                self.logger.warning(
                    f"Could not create citation constraint: {e}")

    def get_papers(self, paper_id: Optional[str] = None,
                   limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get papers from Neo4j.

        Args:
            paper_id: Optional paper ID to get a single paper
            limit: Optional limit on number of papers

        Returns:
            List of paper dictionaries
        """
        if paper_id:
            query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                WHERE p.full_text IS NOT NULL
                RETURN p.arxiv_id AS arxiv_id, p.full_text AS full_text, p.title AS title
            """
            params = {"arxiv_id": paper_id}
        else:
            query = """
                MATCH (p:Paper)
                WHERE p.full_text IS NOT NULL
                RETURN p.arxiv_id AS arxiv_id, p.full_text AS full_text, p.title AS title
                ORDER BY p.arxiv_id
            """
            if limit:
                query += f" LIMIT {limit}"
            params = {}

        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    def lookup_papers_by_arxiv_id(
            self, arxiv_ids: Set[str]) -> Dict[str, Dict[str, Any]]:
        """
        Lookup papers by arXiv ID.

        Args:
            arxiv_ids: Set of arXiv IDs to lookup

        Returns:
            Dictionary mapping arXiv ID to paper data
        """
        if not arxiv_ids:
            return {}

        papers = {}
        with self.driver.session() as session:
            for arxiv_id in arxiv_ids:
                # Try with various formats
                for fmt_id in [arxiv_id, arxiv_id.lower(), arxiv_id.upper()]:
                    result = session.run("""
                        MATCH (p:Paper {arxiv_id: $arxiv_id})
                        RETURN p.arxiv_id AS arxiv_id, p.title AS title
                    """, arxiv_id=fmt_id)
                    record = result.single()
                    if record:
                        papers[arxiv_id] = {
                            "arxiv_id": record["arxiv_id"],
                            "title": record["title"],
                        }
                        break

        return papers

    def lookup_papers_by_doi(
            self, dois: Set[str]) -> Dict[str, Dict[str, Any]]:
        """
        Lookup papers by DOI.

        Args:
            dois: Set of DOIs to lookup

        Returns:
            Dictionary mapping DOI to paper data
        """
        if not dois:
            return {}

        papers = {}
        with self.driver.session() as session:
            for doi in dois:
                result = session.run("""
                    MATCH (p:Paper {doi: $doi})
                    RETURN p.arxiv_id AS arxiv_id, p.title AS title, p.doi AS doi
                """, doi=doi)
                record = result.single()
                if record:
                    papers[doi] = {
                        "arxiv_id": record["arxiv_id"],
                        "title": record["title"],
                        "doi": record["doi"],
                    }

        return papers

    def create_citation_relationships(
        self,
        source_arxiv_id: str,
        cited_papers: Dict[str, Dict[str, Any]],
    ) -> int:
        """
        Create citation relationships for a paper.

        Args:
            source_arxiv_id: arXiv ID of the citing paper
            cited_papers: Dictionary of cited papers

        Returns:
            Number of relationships created
        """
        if not cited_papers:
            return 0

        created = 0
        with self.driver.session() as session:
            for cite_id, cited_paper in cited_papers.items():
                target_arxiv_id = cited_paper["arxiv_id"]

                # Check if relationship already exists
                existing = session.run("""
                    MATCH (s:Paper {arxiv_id: $source_id})-[r:CITES]->(t:Paper {arxiv_id: $target_id})
                    RETURN r
                """, source_id=source_arxiv_id, target_id=target_arxiv_id)

                if not existing.single():
                    # Create relationship
                    session.run("""
                        MATCH (s:Paper {arxiv_id: $source_id})
                        MATCH (t:Paper {arxiv_id: $target_id})
                        CREATE (s)-[r:CITES]->(t)
                        SET r.source_id = $source_id + '_' + $target_id,
                            r.created_at = datetime()
                    """, source_id=source_arxiv_id, target_id=target_arxiv_id)
                    created += 1
                    self.logger.debug(
                        f"Created CITES: {source_arxiv_id} -> {target_arxiv_id}")

        return created

    def process_papers(
        self,
        paper_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Process papers and build citation relationships.

        Args:
            paper_id: Optional paper ID to process a single paper
            limit: Optional limit on number of papers to process

        Returns:
            Summary dictionary with processing statistics
        """
        self.logger.info("Starting citation relationship building")
        self.setup_schema()

        summary = {
            "total_papers": 0,
            "papers_with_citations": 0,
            "total_citations_found": 0,
            "total_relationships_created": 0,
            "not_found": {"arxiv_ids": 0, "dois": 0},
        }

        # Get papers to process
        papers = self.get_papers(paper_id, limit)
        self.logger.info(f"Processing {len(papers)} papers")

        for paper in tqdm(papers, desc="Building citations", unit="paper"):
            arxiv_id = paper["arxiv_id"]
            self.logger.info(f"Processing paper: {arxiv_id}")

            # Extract citations
            citations = self.extractor.extract_citations_from_paper(paper)
            summary["total_citations_found"] += len(
                citations["arxiv_ids"]) + len(citations["dois"])

            if not citations["arxiv_ids"] and not citations["dois"]:
                self.logger.debug(f"No citations found for {arxiv_id}")
                continue

            summary["papers_with_citations"] += 1

            # Lookup cited papers by arXiv ID
            cited_arxiv_papers = self.lookup_papers_by_arxiv_id(
                citations["arxiv_ids"])
            not_found_arxiv = len(
                citations["arxiv_ids"]) - len(cited_arxiv_papers)
            summary["not_found"]["arxiv_ids"] += not_found_arxiv

            # Lookup cited papers by DOI
            cited_doi_papers = self.lookup_papers_by_doi(citations["dois"])
            not_found_doi = len(citations["dois"]) - len(cited_doi_papers)
            summary["not_found"]["dois"] += not_found_doi

            # Combine all cited papers
            all_cited = {**cited_arxiv_papers, **cited_doi_papers}

            if all_cited:
                # Create relationships
                created = self.create_citation_relationships(
                    arxiv_id, all_cited)
                summary["total_relationships_created"] += created

            summary["total_papers"] += 1

        return summary

    def get_citation_stats(self) -> Dict[str, Any]:
        """Get statistics on citation relationships."""
        stats = {}

        with self.driver.session() as session:
            # Total papers
            result = session.run("MATCH (p:Paper) RETURN count(p) AS total")
            stats["total_papers"] = result.single()["total"]

            # Total citation relationships
            result = session.run(
                "MATCH ()-[r:CITES]->() RETURN count(r) AS citations")
            stats["total_citations"] = result.single()["citations"]

            # Papers with outgoing citations
            result = session.run("""
                MATCH (p:Paper)-[r:CITES]->()
                RETURN count(DISTINCT p) AS papers_with_citations
            """)
            stats["papers_with_citations"] = result.single()[
                "papers_with_citations"]

            # Papers with incoming citations
            result = session.run("""
                MATCH (p:Paper)<-[r:CITES]-()
                RETURN count(DISTINCT p) AS papers_with_citations
            """)
            stats["papers_cited"] = result.single()["papers_with_citations"]

            # Top cited papers
            result = session.run("""
                MATCH (p:Paper)<-[r:CITES]-()
                RETURN p.arxiv_id AS arxiv_id, p.title AS title, count(r) AS citation_count
                ORDER BY citation_count DESC
                LIMIT 10
            """)
            stats["top_cited"] = [
                {"arxiv_id": r["arxiv_id"], "title": r["title"],
                    "citations": r["citation_count"]}
                for r in result
            ]

        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Extract and build citation relationships between papers"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--paper-id",
        help="Process a specific paper by arXiv ID (e.g., 2301.12345v1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of papers to process",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only show citation statistics, don't build new relationships",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    logger = setup_logger(config)
    logger.info("Starting citation relationship building")
    logger.info(f"Config file: {config_path}")

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(config_path)

    # Initialize builder
    builder = CitationBuilder(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
    )

    try:
        if args.stats_only:
            # Show statistics only
            stats = builder.get_citation_stats()
            logger.info("=" * 60)
            logger.info("CITATION STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total papers: {stats['total_papers']}")
            logger.info(
                f"Total citation relationships: {
                    stats['total_citations']}")
            logger.info(
                f"Papers with outgoing citations: {
                    stats['papers_with_citations']}")
            logger.info(f"Papers that are cited: {stats['papers_cited']}")
            logger.info("")
            if stats["top_cited"]:
                logger.info("Top 10 most cited papers:")
                for i, paper in enumerate(stats["top_cited"], 1):
                    logger.info(
                        f"  {i}. {paper['arxiv_id']} - {paper['citations']} citations")
                    logger.info(f"     {paper['title'][:60]}...")
        else:
            # Process papers
            summary = builder.process_papers(
                paper_id=args.paper_id,
                limit=args.limit,
            )

            # Print summary
            logger.info("=" * 60)
            logger.info("CITATION BUILDING SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Total papers processed: {summary['total_papers']}")
            logger.info(
                f"Papers with citations: {
                    summary['papers_with_citations']}")
            logger.info(
                f"Total citations found: {
                    summary['total_citations_found']}")
            logger.info(
                f"Relationships created: {
                    summary['total_relationships_created']}")
            logger.info(
                f"Not found - arXiv IDs: {summary['not_found']['arxiv_ids']}")
            logger.info(f"Not found - DOIs: {summary['not_found']['dois']}")
            logger.info("")

            # Show final statistics
            stats = builder.get_citation_stats()
            logger.info("=" * 60)
            logger.info("FINAL CITATION STATISTICS")
            logger.info("=" * 60)
            logger.info(
                f"Total citation relationships: {
                    stats['total_citations']}")
            logger.info(
                f"Papers with outgoing citations: {
                    stats['papers_with_citations']}")

    finally:
        builder.close()
        logger.info("Citation relationship building completed")


if __name__ == "__main__":
    main()
