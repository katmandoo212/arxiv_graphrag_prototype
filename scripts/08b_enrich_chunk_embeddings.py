#!/usr/bin/env python3
"""
Script 08b: Enrich chunks with embeddings from local Ollama models.

This script generates embeddings for paper chunks using the same
3 Ollama embedding models used for papers.

Models used:
1. nomic-embed-text-v2-moe - Modern MoE embedding model
2. mxbai-embed-large - High-quality semantic search
3. bge-m3 - Multilingual embedding model

Usage:
    python scripts/08b_enrich_chunk_embeddings.py
    python scripts/08b_enrich_chunk_embeddings.py --models nomic-embed-text-v2-moe:latest
    python scripts/08b_enrich_chunk_embeddings.py --paper-id 2512.24977v1
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml
from neo4j import GraphDatabase
from tqdm import tqdm


# Embedding models configuration (same as 08_enrich_embeddings.py)
EMBEDDING_MODELS: Dict[str, Dict[str, Any]] = {
    "nomic-embed-text-v2-moe": {
        "model": "nomic-embed-text-v2-moe:latest",
        "dimension": 768,
        "description": "Nomic Embed Text v2 MoE - Modern mixture-of-experts",
        "property_suffix": "nomic_v2",
        "document_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "max_content_length": 800,  # Context limit ~1600 chars for chunks
    },
    "mxbai-embed-large": {
        "model": "mxbai-embed-large:latest",
        "dimension": 1024,
        "description": "MXBAI Embed Large - High-quality semantic search",
        "property_suffix": "mxbai_large",
        "max_content_length": 800,  # Safe limit
    },
    "bge-m3": {
        "model": "bge-m3:latest",
        "dimension": 1024,
        "description": "BGE-M3 - Multilingual embedding model",
        "property_suffix": "bge_m3",
        "max_content_length": 800,  # Safe limit
    },
}

# Default models to use
DEFAULT_MODELS = ["nomic-embed-text-v2-moe", "mxbai-embed-large", "bge-m3"]

# Vector index constraints for chunk embeddings
CHUNK_EMBEDDING_CONSTRAINTS: List[str] = [
    # Vector index for nomic embeddings
    """
    CREATE VECTOR INDEX chunk_content_nomic_v2_index IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding_nomic_v2)
    OPTIONS {
        indexConfig: {
            `vector.dimensions`: 768,
            `vector.similarity_function`: 'cosine'
        }
    }
    """,
    # Vector index for mxbai embeddings
    """
    CREATE VECTOR INDEX chunk_content_mxbai_large_index IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding_mxbai_large)
    OPTIONS {
        indexConfig: {
            `vector.dimensions`: 1024,
            `vector.similarity_function`: 'cosine'
        }
    }
    """,
    # Vector index for bge-m3 embeddings
    """
    CREATE VECTOR INDEX chunk_content_bge_m3_index IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding_bge_m3)
    OPTIONS {
        indexConfig: {
            `vector.dimensions`: 1024,
            `vector.similarity_function`: 'cosine'
        }
    }
    """,
]


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = (
        Path(config.get("log_dir", "data/logs")) /
        "08b_enrich_chunk_embeddings.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("chunk_embedding_enricher")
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


class OllamaEmbedder:
    """Client for generating embeddings using Ollama."""

    def __init__(
        self, base_url: str = "http://localhost:11434",
        timeout: int = 120
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def get_embedding(
        self, text: str, model: str, retry_count: int = 3, prefix: Optional[str] = None
    ) -> Optional[List[float]]:
        """
        Get embedding for text using Ollama.

        Args:
            text: Text to embed
            model: Ollama model name
            retry_count: Number of retries on failure
            prefix: Optional prefix to prepend to text (e.g., "search_document: ")

        Returns:
            List of floats representing the embedding, or None on failure
        """
        if not text or not text.strip():
            return None

        url = f"{self.base_url}/api/embeddings"
        # Prepend prefix if provided
        text_to_embed = f"{prefix}{text.strip()}" if prefix else text.strip()
        payload = {"model": model, "prompt": text_to_embed}

        for attempt in range(retry_count):
            try:
                response = self.session.post(
                    url, json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                data = response.json()
                embedding = data.get("embedding")
                if embedding and len(embedding) > 0:
                    return embedding
                return None
            except requests.exceptions.Timeout:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    return None
            except requests.exceptions.RequestException:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    return None
            except Exception:
                return None

        return None

    def check_model_available(self, model: str) -> bool:
        """Check if model is available in Ollama."""
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags", timeout=10
            )
            response.raise_for_status()
            data = response.json()
            models = data.get("models", [])
            for m in models:
                if m.get("name") == model:
                    return True
                # Also check without :latest suffix
                if m.get("name").split(":")[0] == model.split(":")[0]:
                    return True
            return False
        except Exception:
            return False


class ChunkEmbeddingEnricher:
    """Enriches chunks with embeddings from multiple models."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        ollama_url: str = "http://localhost:11434",
    ):
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.ollama = OllamaEmbedder(base_url=ollama_url)
        self.logger = logging.getLogger("chunk_embedding_enricher")

    def close(self):
        """Close Neo4j driver."""
        self.driver.close()

    def setup_vector_indexes(self, models: List[str]) -> int:
        """
        Set up vector indexes for the specified models.

        Args:
            models: List of model names to create indexes for

        Returns:
            Number of indexes created/verified
        """
        created = 0
        with self.driver.session() as session:
            for model in models:
                if model not in EMBEDDING_MODELS:
                    self.logger.warning(
                        f"Model {model} not in configuration, skipping indexes"
                    )
                    continue

                suffix = EMBEDDING_MODELS[model]["property_suffix"]
                self.logger.info(
                    f"Setting up vector indexes for chunk.{suffix} ({model})"
                )

                # Find matching constraints
                matching_constraints = [
                    c for c in CHUNK_EMBEDDING_CONSTRAINTS
                    if suffix in c
                ]

                for constraint in matching_constraints:
                    try:
                        session.run(constraint)
                        created += 1
                        self.logger.debug(f"Created/verified index: chunk_{suffix}")
                    except Exception as e:
                        self.logger.warning(
                            f"Failed to create index for chunk_{suffix}: {e}")

        self.logger.info(f"Created/verified {created} chunk vector indexes")
        return created

    def get_chunks_without_embeddings(
        self, model: str, paper_id: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get chunks that don't have embeddings for the specified model.

        Args:
            model: Model name
            paper_id: Optional paper ID to process chunks for
            limit: Optional limit on number of chunks to process

        Returns:
            List of chunk dictionaries
        """
        suffix = EMBEDDING_MODELS[model]["property_suffix"]
        content_prop = f"embedding_{suffix}"

        if paper_id:
            query = f"""
            MATCH (p:Paper {{arxiv_id: $arxiv_id}})-[r:HAS_CHUNK]->(c:Chunk)
            WHERE c.{content_prop} IS NULL
            RETURN c.chunk_id AS chunk_id, c.content AS content, c.index AS index, p.arxiv_id AS arxiv_id
            ORDER BY r.order
            """
            params = {"arxiv_id": paper_id}
        else:
            query = f"""
            MATCH (c:Chunk)
            WHERE c.{content_prop} IS NULL
            RETURN c.chunk_id AS chunk_id, c.content AS content, c.index AS index
            ORDER BY c.chunk_id
            """
            if limit:
                query += f" LIMIT {limit}"
            params = {}

        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    def generate_embeddings_for_chunk(
        self, chunk: Dict[str, Any], model: str
    ) -> Dict[str, Any]:
        """
        Generate embeddings for a single chunk using a specific model.

        Args:
            chunk: Chunk dictionary with chunk_id, content, index
            model: Model name

        Returns:
            Dictionary with chunk_id and content_embedding
        """
        model_config = EMBEDDING_MODELS[model]
        ollama_model = model_config["model"]

        embeddings = {
            "chunk_id": chunk["chunk_id"],
            "model": model,
            "content_embedding": None,
        }

        # Generate content embedding
        if chunk.get("content"):
            self.logger.debug(
                f"Generating embedding for chunk {chunk.get('chunk_id')}"
            )
            # Get document prefix for this model (if configured)
            doc_prefix = model_config.get("document_prefix")

            # Truncate content to max length for this model
            content_text = chunk["content"]
            max_len = model_config.get("max_content_length")
            if max_len and len(content_text) > max_len:
                content_text = content_text[:max_len]
                self.logger.debug(
                    f"Truncated chunk content from {len(chunk['content'])} to {len(content_text)} chars"
                )

            content_emb = self.ollama.get_embedding(
                content_text, ollama_model, prefix=doc_prefix)
            if content_emb:
                embeddings["content_embedding"] = content_emb
            else:
                self.logger.warning(
                    f"Failed to generate embedding for chunk {chunk['chunk_id']}"
                )

        return embeddings

    def store_embeddings(
        self, embeddings_data: Dict[str, Any], model: str
    ) -> bool:
        """
        Store embeddings for a chunk in Neo4j.

        Args:
            embeddings_data: Dictionary with embeddings
            model: Model name

        Returns:
            True if successful, False otherwise
        """
        suffix = EMBEDDING_MODELS[model]["property_suffix"]
        content_prop = f"embedding_{suffix}"

        set_clauses = []
        params = {"chunk_id": embeddings_data["chunk_id"]}

        if embeddings_data.get("content_embedding"):
            set_clauses.append(f"c.{content_prop} = $content_embedding")
            params["content_embedding"] = embeddings_data["content_embedding"]

        if not set_clauses:
            return False

        query = f"""
        MATCH (c:Chunk {{chunk_id: $chunk_id}})
        SET {', '.join(set_clauses)}
        RETURN c.chunk_id
        """

        try:
            with self.driver.session() as session:
                session.run(query, params)
                return True
        except Exception as e:
            self.logger.error(
                f"Failed to store embeddings for {embeddings_data['chunk_id']}: {e}"
            )
            return False

    def process_chunks(
        self,
        models: List[str],
        paper_id: Optional[str] = None,
        limit: Optional[int] = None,
        batch_delay: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Process chunks and generate embeddings for all specified models.

        Args:
            models: List of model names to use
            paper_id: Optional paper ID to process chunks for
            limit: Optional limit on number of chunks to process
            batch_delay: Delay between batches (seconds)

        Returns:
            Summary dictionary with processing statistics
        """
        self.logger.info(
            f"Starting chunk embedding enrichment with models: {models}")

        # Set up vector indexes
        self.setup_vector_indexes(models)

        summary = {
            "total_chunks": 0,
            "successful": 0,
            "failed": 0,
            "by_model": {},
        }

        # Check model availability
        for model in models:
            if model not in EMBEDDING_MODELS:
                self.logger.warning(
                    f"Model {model} not in configuration, skipping"
                )
                continue

            ollama_model = EMBEDDING_MODELS[model]["model"]
            available = self.ollama.check_model_available(ollama_model)
            summary["by_model"][model] = {
                "available": available,
                "processed": 0,
                "failed": 0,
            }

            if not available:
                self.logger.error(
                    f"Model {ollama_model} not available in Ollama. Skipping.")
                continue

        # Get chunks to process
        all_chunks = {}
        for model in models:
            if model not in summary["by_model"] or not summary["by_model"][
                    model]["available"]:
                continue

            chunks = self.get_chunks_without_embeddings(model, paper_id, limit)
            all_chunks[model] = chunks
            self.logger.info(
                f"Found {len(chunks)} chunks needing embeddings for {model}"
            )

        # Process chunks
        for model in models:
            if model not in summary["by_model"] or not summary["by_model"][
                    model]["available"]:
                continue

            if model not in all_chunks or not all_chunks[model]:
                self.logger.info(f"No chunks to process for {model}")
                continue

            chunks = all_chunks[model]
            self.logger.info(f"Processing {len(chunks)} chunks with {model}")

            for chunk in tqdm(chunks, desc=f"{model}", unit="chunk"):
                self.logger.info(f"Processing chunk: {chunk['chunk_id']}")

                # Generate embeddings
                embeddings_data = self.generate_embeddings_for_chunk(
                    chunk, model)

                # Store embeddings
                if self.store_embeddings(embeddings_data, model):
                    summary["successful"] += 1
                    summary["by_model"][model]["processed"] += 1
                else:
                    summary["failed"] += 1
                    summary["by_model"][model]["failed"] += 1

                summary["total_chunks"] += 1

                # Small delay to avoid overwhelming Ollama
                if batch_delay > 0:
                    time.sleep(batch_delay)

        return summary

    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get statistics on chunk embeddings in the database."""
        stats = {
            "total_chunks": 0,
            "by_model": {},
        }

        with self.driver.session() as session:
            # Count total chunks
            result = session.run("MATCH (c:Chunk) RETURN count(c) AS total")
            stats["total_chunks"] = result.single()["total"]

            # Count embeddings per model
            for model, config in EMBEDDING_MODELS.items():
                suffix = config["property_suffix"]
                content_prop = f"embedding_{suffix}"

                result = session.run(f"""
                    MATCH (c:Chunk)
                    RETURN count(c.{content_prop}) AS content_count
                """)
                record = result.single()
                stats["by_model"][model] = {
                    "content_count": record["content_count"],
                }

        return stats


def main():
    parser = argparse.ArgumentParser(
        description="Enrich chunks with embeddings from Ollama models"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(EMBEDDING_MODELS.keys()),
        default=DEFAULT_MODELS,
        help=f"Embedding models to use (default: {' '.join(DEFAULT_MODELS)})",
    )
    parser.add_argument(
        "--paper-id",
        help="Process chunks for a specific paper by arXiv ID (e.g., 2512.24977v1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of chunks to process",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama API URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only show chunk embedding statistics, don't generate new embeddings",
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=0.5,
        help="Delay between batches in seconds (default: 0.5)",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    logger = setup_logger(config)
    logger.info("Starting chunk embedding enrichment")
    logger.info(f"Config file: {config_path}")
    logger.info(f"Models: {args.models}")
    logger.info(f"Ollama URL: {args.ollama_url}")

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.config)

    # Initialize enricher
    enricher = ChunkEmbeddingEnricher(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        ollama_url=args.ollama_url,
    )

    try:
        if args.stats_only:
            # Show statistics only
            stats = enricher.get_embedding_stats()
            logger.info("=" * 60)
            logger.info("CHUNK EMBEDDING STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total chunks in database: {stats['total_chunks']}")
            logger.info("")
            for model, model_stats in stats["by_model"].items():
                logger.info(f"{model}:")
                logger.info(
                    f"  Content embeddings: {model_stats['content_count']}"
                )
                logger.info(
                    f"  Total: {model_stats['content_count']}"
                )
                logger.info("")
        else:
            # Process chunks
            summary = enricher.process_chunks(
                models=args.models,
                paper_id=args.paper_id,
                limit=args.limit,
                batch_delay=args.batch_delay,
            )

            # Print summary
            logger.info("=" * 60)
            logger.info("CHUNK EMBEDDING ENRICHMENT SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Total chunks processed: {summary['total_chunks']}")
            logger.info(f"Successful: {summary['successful']}")
            logger.info(f"Failed: {summary['failed']}")
            logger.info("")

            for model, model_summary in summary["by_model"].items():
                logger.info(f"{model}:")
                logger.info(f"  Available: {model_summary['available']}")
                logger.info(f"  Processed: {model_summary['processed']}")
                logger.info(f"  Failed: {model_summary['failed']}")
                logger.info("")

            # Show final statistics
            stats = enricher.get_embedding_stats()
            logger.info("=" * 60)
            logger.info("FINAL CHUNK EMBEDDING STATISTICS")
            logger.info("=" * 60)
            for model, model_stats in stats["by_model"].items():
                logger.info(f"{model}:")
                logger.info(
                    f"  Content embeddings: {model_stats['content_count']}"
                )
                logger.info("")

    finally:
        enricher.close()
        logger.info("Chunk embedding enrichment completed")


if __name__ == "__main__":
    main()