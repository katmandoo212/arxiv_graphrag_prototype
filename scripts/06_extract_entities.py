#!/usr/bin/env python3
"""
Script 06: Extract named entities from papers for GraphRAG.

This script extracts named entities from papers (methods, datasets,
metrics, etc.) using local Ollama models and stores them in Neo4j.

Entities extracted:
- Methods: Algorithms, models, techniques
- Datasets: Datasets, corpora, benchmarks
- Metrics: Evaluation metrics
- Concepts: Key concepts and terms
- Tools: Software, frameworks, libraries

Usage:
    python scripts/06_extract_entities.py
    python scripts/06_extract_entities.py --paper-id 2301.12345v1
    python scripts/06_extract_entities.py --limit 100 --entities methods \
    datasets
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml
from neo4j import GraphDatabase
from tqdm import tqdm


# Entity type definitions
ENTITY_TYPES = {
    "methods": {
        "description": "Algorithms, models, techniques, approaches",
        "patterns": [
            r'(?:use|using|applies|applied|employs|employed|implements|'
            r'implemented)\s+(?:a\s+)?(?:new\s+)?(?:the\s+)?([A-Z][A-Za-z0-9'
            r'\s\-]+(?:model|algorithm|method|approach|technique|framework|'
            r'architecture|network|transformer|neural\s+network|deep\s+'
            r'learning|machine\s+learning))',
        ],
        "extraction_prompt": (
            """Extract all methods, algorithms, models, techniques,
approaches, frameworks, or architectures mentioned in this text. Return as a
JSON list of strings. Focus on technical terms and capitalized entity names.
Text: {text}
Entities:"""
        ),
    },
    "datasets": {
        "description": "Datasets, corpora, benchmarks",
        "patterns": [
            r'(?:use|using|on|evaluated\s+on|tested\s+on|trained\s+on)(?:'
            r'\s+the)?\s+([A-Z][A-Za-z0-9\s\-]+(?:dataset|corpus|benchmark|'
            r'data\s+set|collection))',
        ],
        "extraction_prompt": (
            """Extract all datasets, corpora, benchmarks, or data
collections mentioned in this text. Return as a JSON list of strings. Focus on
named datasets and standard benchmarks.
Text: {text}
Entities:"""
        ),
    },
    "metrics": {
        "description": "Evaluation metrics",
        "patterns": [
            r'(?:achieve|achieved|reached|obtained|scored|measured)\s+'
            r'(?:a\s+)?([A-Z][A-Za-z0-9\s\-]+(?:accuracy|precision|'
            r'recall|f1|f1-score|bleu|rouge|mrr|map|ndcg|auc|rmse|mae|'
            r'error\s+rate|score|metric))',
        ],
        "extraction_prompt": (
            """Extract all evaluation metrics, performance measures,
or scoring functions mentioned in this text. Return as a JSON list of strings.
Include both standard metrics and custom metric names.
Text: {text}
Entities:"""
        ),
    },
    "concepts": {
        "description": "Key concepts and technical terms",
        "extraction_prompt": (
            """Extract the key technical concepts, research topics,
and domain-specific terminology mentioned in this text. Return as a JSON
list of strings. Focus on the main themes and important technical terms.
Text: {text}
Entities:"""
        ),
    },
    "tools": {
        "description": "Software, frameworks, libraries",
        "extraction_prompt": (
            """Extract all software, frameworks, libraries, tools,
or platforms mentioned in this text. Return as a JSON list of strings.
Include both open-source and commercial tools.
Text: {text}
Entities:"""
        ),
    },
}

# Default entity types to extract
DEFAULT_ENTITY_TYPES = ["methods", "datasets", "metrics", "concepts"]


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / (
        "06_extract_entities.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("entity_extractor")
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


class OllamaEntityExtractor:
    """Client for extracting entities using Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:latest",
        timeout: int = 120
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()
        self.logger = logging.getLogger("entity_extractor")

    def extract_entities(
        self, text: str, entity_type: str, retry_count: int = 2
    ) -> List[str]:
        """
        Extract entities of a given type from text using Ollama.

        Args:
            text: Text to extract entities from
            entity_type: Type of entities to extract
            retry_count: Number of retries on failure

        Returns:
            List of extracted entities
        """
        if entity_type not in ENTITY_TYPES:
            self.logger.warning(f"Unknown entity type: {entity_type}")
            return []

        if not text or not text.strip():
            return []

        # Limit text length to avoid token limits
        text = text.strip()[:8000]

        prompt = ENTITY_TYPES[entity_type][
            "extraction_prompt"
        ].format(text=text)

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temp for consistent extraction
                "max_tokens": 1000,
            }
        }

        for attempt in range(retry_count):
            try:
                response = self.session.post(
                    url, json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                data = response.json()
                response_text = data.get("response", "").strip()

                # Parse JSON response
                entities = self._parse_entity_response(response_text)
                return entities

            except requests.exceptions.Timeout:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    self.logger.warning(
                        f"Timeout extracting {entity_type} entities"
                    )
                    return []
            except json.JSONDecodeError:
                # Try regex extraction as fallback
                return self._extract_via_regex(text, entity_type)
            except requests.exceptions.RequestException as e:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    self.logger.warning(
                        f"Failed to extract {entity_type} entities: {e}"
                    )
                    return []

        return []

    def _parse_entity_response(self, response: str) -> List[str]:
        """Parse the entity extraction response."""
        # Try to extract JSON array
        json_match = re.search(r'\[.*?\]', response, re.DOTALL)
        if json_match:
            try:
                entities = json.loads(json_match.group())
                if isinstance(entities, list):
                    return [
                        e.strip().strip('"\'')
                        for e in entities
                        if e and isinstance(e, str)
                    ]
            except json.JSONDecodeError:
                pass

        # Fallback: extract quoted strings
        quoted = re.findall(r'"([^"]+)"', response)
        if quoted:
            return [q.strip() for q in quoted if q]

        # Fallback: extract bullet points or numbered items
        lines = response.split('\n')
        entities = []
        for line in lines:
            line = line.strip()
            if line.startswith((
                '-', '*', '•', '1.', '2.', '3.', '4.', '5.',
                '6.', '7.', '8.', '9.'
            )):
                entities.append(line[2:].strip())
            elif line and ':' not in line and len(line) < 100:
                entities.append(line)

        return entities

    def _extract_via_regex(self, text: str, entity_type: str) -> List[str]:
        """Fallback regex-based entity extraction."""
        if entity_type not in ENTITY_TYPES:
            return []

        patterns = ENTITY_TYPES[entity_type].get("patterns", [])
        entities = set()

        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities.update(matches)

        return list(entities)

    def check_model_available(self) -> bool:
        """Check if model is available in Ollama."""
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags", timeout=10
            )
            response.raise_for_status()
            data = response.json()
            models = data.get("models", [])
            for m in models:
                if m.get("name") == self.model or m.get("name").split(":")[0] \
                        == self.model.split(":")[0]:
                    return True
            return False
        except Exception:
            return False


class EntityExtractor:
    """Extracts and stores entities from papers."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "qwen3-next:80b-cloud",
    ):
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.ollama = OllamaEntityExtractor(
            base_url=ollama_url, model=ollama_model
        )
        self.logger = logging.getLogger("entity_extractor")

    def close(self):
        """Close Neo4j driver."""
        self.driver.close()

    def setup_schema(self) -> None:
        """Set up schema for entities."""
        with self.driver.session() as session:
            # Drop old constraint if exists (to fix name-only constraint issue)
            try:
                session.run("DROP CONSTRAINT entity_name_unique IF EXISTS")
                self.logger.info("Dropped old entity_name_unique constraint")
            except Exception:
                pass

            # Create unique constraint using composite property
            try:
                session.run("""
                    CREATE CONSTRAINT entity_id_unique IF NOT EXISTS
                    FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE
                """)
                self.logger.info(
                    "Created/verified entity_id_unique constraint"
                )
            except Exception as e:
                self.logger.warning(f"Could not create entity constraint: {e}")

            # Create indexes
            try:
                session.run("""
                    CREATE INDEX entity_type_index IF NOT EXISTS
                    FOR (e:Entity) ON (e.type)
                """)
            except Exception as e:
                self.logger.warning(f"Could not create entity_type index: {e}")

    def get_papers(
        self, paper_id: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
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
                RETURN p.arxiv_id AS arxiv_id, p.full_text AS full_text,
                p.title AS title, p.abstract AS abstract
            """
            params = {"arxiv_id": paper_id}
        else:
            query = """
                MATCH (p:Paper)
                WHERE p.full_text IS NOT NULL
                RETURN p.arxiv_id AS arxiv_id, p.full_text AS full_text,
                p.title AS title, p.abstract AS abstract
                ORDER BY p.arxiv_id
            """
            if limit:
                query += f" LIMIT {limit}"
            params = {}

        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    def get_paper_chunks(self, arxiv_id: str) -> List[Dict[str, Any]]:
        """
        Get chunks for a paper from Neo4j.

        Args:
            arxiv_id: arXiv ID of the paper

        Returns:
            List of chunk dictionaries with content and index
        """
        query = """
            MATCH (p:Paper {arxiv_id: $arxiv_id})-[r:HAS_CHUNK]->(c:Chunk)
            RETURN c.content AS content, c.index AS index
            ORDER BY r.order
        """
        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [dict(record) for record in result]

    def extract_entities_from_paper(
        self,
        paper: Dict[str, Any],
        entity_types: List[str],
        use_chunks: bool = False
    ) -> Dict[str, List[str]]:
        """
        Extract entities from a paper.

        Args:
            paper: Paper dictionary with full_text and abstract
            entity_types: List of entity types to extract
            use_chunks: If True, extract from paper chunks instead of truncated full_text

        Returns:
            Dictionary mapping entity type to list of entities
        """
        entities = {et: [] for et in entity_types}
        arxiv_id = paper["arxiv_id"]

        if use_chunks:
            # Extract entities from chunks
            chunks = self.get_paper_chunks(arxiv_id)
            if not chunks:
                self.logger.warning(f"No chunks found for {arxiv_id}, falling back to abstract")
                use_chunks = False
            else:
                self.logger.debug(f"Processing {len(chunks)} chunks for {arxiv_id}")

                for chunk in chunks:
                    chunk_text = chunk.get("content", "")
                    if not chunk_text or not chunk_text.strip():
                        continue

                    for entity_type in entity_types:
                        self.logger.debug(
                            f"Extracting {entity_type} from chunk {chunk['index']} for {arxiv_id}"
                        )
                        extracted = self.ollama.extract_entities(
                            chunk_text, entity_type
                        )
                        # Append to existing entities (deduplication happens later)
                        entities[entity_type].extend(extracted)

                # Deduplicate entities
                for entity_type in entity_types:
                    entities[entity_type] = list(set(entities[entity_type]))
                    self.logger.debug(f"  Found {len(entities[entity_type])} unique {entity_type}")

                return entities

        # Original behavior: use abstract or truncated full_text
        full_text = paper.get("full_text", "")
        abstract = paper.get("abstract", "")

        # Combine abstract (prioritized) with full text
        text_to_analyze = abstract if abstract else full_text
        if not text_to_analyze:
            return entities

        for entity_type in entity_types:
            self.logger.debug(
                f"Extracting {entity_type} entities for {arxiv_id}"
            )
            extracted = self.ollama.extract_entities(
                text_to_analyze, entity_type
            )
            entities[entity_type] = extracted
            self.logger.debug(f"  Found {len(extracted)} {entity_type}")

        return entities

    def store_entities(
        self,
        paper_arxiv_id: str,
        entities: Dict[str, List[str]]
    ) -> int:
        """
        Store entities for a paper in Neo4j.

        Args:
            paper_arxiv_id: arXiv ID of the paper
            entities: Dictionary mapping entity type to list of entities

        Returns:
            Number of relationships created
        """
        if not entities:
            return 0

        created = 0
        with self.driver.session() as session:
            for entity_type, entity_list in entities.items():
                for entity_name in entity_list:
                    if not entity_name or not entity_name.strip():
                        continue

                    entity_name = entity_name.strip()[:200]  # Limit
                    entity_id = f"{entity_type}:{entity_name}"  # Composite ID

                    # Create or get entity node using composite ID
                    result = session.run(
                        """
                        MERGE (e:Entity {entity_id: $entity_id})
                        SET e.name = $name, e.type = $type
                        RETURN e.name
                    """, entity_id=entity_id,
                        name=entity_name, type=entity_type)

                    # Create relationship between paper and entity
                    result = session.run(
                        """
                        MATCH (p:Paper {arxiv_id: $arxiv_id})
                        MATCH (e:Entity {entity_id: $entity_id})
                        MERGE (p)-[r:MENTIONS]->(e)
                        RETURN r
                    """, arxiv_id=paper_arxiv_id, entity_id=entity_id
                    )

                    if result.consume().counters.relationships_created > 0:
                        created += 1
                        self.logger.debug(
                            f"Created MENTIONS: {paper_arxiv_id} -> "
                            f"{entity_name} ({entity_type})"
                        )

        return created

    def process_papers(
        self,
        entity_types: List[str],
        paper_id: Optional[str] = None,
        limit: Optional[int] = None,
        batch_delay: float = 0.5,
        use_chunks: bool = False,
    ) -> Dict[str, Any]:
        """
        Process papers and extract entities.

        Args:
            entity_types: List of entity types to extract
            paper_id: Optional paper ID to process a single paper
            limit: Optional limit on number of papers to process
            batch_delay: Delay between batches (seconds)
            use_chunks: If True, extract entities from paper chunks instead of truncated full_text

        Returns:
            Summary dictionary with processing statistics
        """
        self.logger.info(
            f"Starting entity extraction for types: {entity_types}"
        )
        self.logger.info(f"Using chunks for extraction: {use_chunks}")
        self.setup_schema()

        # Check model availability
        if not self.ollama.check_model_available():
            self.logger.error(
                f"Ollama model {self.ollama.model} not available"
            )
            return {"error": "Model not available"}

        summary = {
            "total_papers": 0,
            "successful": 0,
            "failed": 0,
            "total_entities_extracted": 0,
            "total_relationships_created": 0,
            "by_entity_type": {
                et: {"extracted": 0, "created": 0}
                for et in entity_types
            },
        }

        # Get papers to process
        papers = self.get_papers(paper_id, limit)
        self.logger.info(f"Processing {len(papers)} papers")

        for paper in tqdm(papers, desc="Extracting entities", unit="paper"):
            arxiv_id = paper["arxiv_id"]
            self.logger.info(f"Processing paper: {arxiv_id}")

            try:
                # Extract entities
                entities = self.extract_entities_from_paper(
                    paper, entity_types, use_chunks=use_chunks
                )

                # Count extracted entities
                total_extracted = sum(len(e) for e in entities.values())
                summary["total_entities_extracted"] += total_extracted

                for et, entity_list in entities.items():
                    summary["by_entity_type"][et][
                        "extracted"
                    ] += len(entity_list)

                # Store entities
                relationships_created = self.store_entities(arxiv_id, entities)
                summary["total_relationships_created"] += relationships_created

                for et, entity_list in entities.items():
                    summary["by_entity_type"][et][
                        "created"
                    ] += len(entity_list)

                summary["successful"] += 1

                # Small delay to avoid overwhelming Ollama
                if batch_delay > 0:
                    time.sleep(batch_delay)

            except Exception as e:
                self.logger.error(f"Failed to process {arxiv_id}: {e}")
                summary["failed"] += 1

            summary["total_papers"] += 1

        return summary

    def get_entity_stats(self) -> Dict[str, Any]:
        """Get statistics on extracted entities."""
        stats = {
            "total_entities": 0,
            "total_relationships": 0,
            "papers_with_entities": 0,
            "by_type": {},
        }

        with self.driver.session() as session:
            # Total entities
            result = session.run("MATCH (e:Entity) RETURN count(e) AS total")
            stats["total_entities"] = result.single()["total"]

            # Total relationships
            result = session.run(
                "MATCH (p:Paper)-[r:MENTIONS]->(e:Entity) "
                "RETURN count(r) AS total"
            )
            stats["total_relationships"] = result.single()["total"]

            # Papers with entities
            result = session.run("""
                MATCH (p:Paper)-[r:MENTIONS]->(e:Entity)
                RETURN count(DISTINCT p) AS total
            """)
            stats["papers_with_entities"] = result.single()["total"]

            # By type
            for entity_type in ENTITY_TYPES.keys():
                result = session.run("""
                    MATCH (e:Entity {type: $type})
                    RETURN count(e) AS total
                """, type=entity_type)
                stats["by_type"][entity_type] = result.single()["total"]

            # Top entities
            result = session.run("""
                MATCH (e:Entity)<-[r:MENTIONS]-()
                RETURN e.type AS type, e.name AS name, count(r) AS mentions
                ORDER BY mentions DESC
                LIMIT 20
            """)
            stats["top_entities"] = [
                {"type": r["type"], "name": r["name"],
                 "mentions": r["mentions"]}
                for r in result
            ]

        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Extract named entities from papers"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--entities",
        nargs="+",
        choices=list(ENTITY_TYPES.keys()),
        default=DEFAULT_ENTITY_TYPES,
        help=(
            f"Entity types to extract "
            f"(default: {' '.join(DEFAULT_ENTITY_TYPES)})"
        ),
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
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama API URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--ollama-model",
        default="qwen3-next:80b-cloud",
        help=(
            "Ollama model to use for entity extraction "
            "(default: qwen3-next:80b-cloud)"
        ),
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only show entity statistics, don't extract new entities",
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=0.5,
        help="Delay between batches in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--use-chunks",
        action="store_true",
        help="Extract entities from paper chunks instead of truncated full_text. Requires chunks to exist (run 07a_chunk_papers.py first).",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    logger = setup_logger(config)
    logger.info("Starting entity extraction")
    logger.info(f"Config file: {config_path}")
    logger.info(f"Entity types: {args.entities}")
    logger.info(f"Ollama model: {args.ollama_model}")

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.config)

    # Initialize extractor
    extractor = EntityExtractor(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
    )

    try:
        if args.stats_only:
            # Show statistics only
            stats = extractor.get_entity_stats()
            logger.info("=" * 60)
            logger.info("ENTITY STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total entities: {stats['total_entities']}")
            logger.info(
                f"Total MENTIONS relationships: {stats['total_relationships']}"
            )
            logger.info(
                f"Papers with entities: {stats['papers_with_entities']}"
            )
            logger.info("")
            logger.info("By entity type:")
            for et, count in stats["by_type"].items():
                logger.info(f"  {et}: {count}")
            logger.info("")
            if stats["top_entities"]:
                logger.info("Top 20 most mentioned entities:")
                for i, entity in enumerate(stats["top_entities"], 1):
                    logger.info(
                        f"  {i}. [{entity['type']}] {entity['name']} - "
                        f"{entity['mentions']} mentions"
                    )
        else:
            # Process papers
            summary = extractor.process_papers(
                entity_types=args.entities,
                paper_id=args.paper_id,
                limit=args.limit,
                batch_delay=args.batch_delay,
                use_chunks=args.use_chunks,
            )

            # Print summary
            logger.info("=" * 60)
            logger.info("ENTITY EXTRACTION SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Total papers processed: {summary['total_papers']}")
            logger.info(f"Successful: {summary['successful']}")
            logger.info(f"Failed: {summary['failed']}")
            logger.info(
                f"Total entities extracted: "
                f"{summary['total_entities_extracted']}"
            )
            logger.info(
                f"Total relationships created: "
                f"{summary['total_relationships_created']}"
            )
            logger.info("")

            for entity_type, type_summary in summary[
                "by_entity_type"
            ].items():
                logger.info(f"{entity_type}:")
                logger.info(f"  Extracted: {type_summary['extracted']}")
                logger.info(f"  Created: {type_summary['created']}")
                logger.info("")

            # Show final statistics
            stats = extractor.get_entity_stats()
            logger.info("=" * 60)
            logger.info("FINAL ENTITY STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total entities: {stats['total_entities']}")
            logger.info(
                f"Total MENTIONS relationships: {stats['total_relationships']}"
            )

    finally:
        extractor.close()
        logger.info("Entity extraction completed")


if __name__ == "__main__":
    main()
