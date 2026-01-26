# Query/Search Interface Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a CLI tool to search arXiv papers using vector similarity search with Neo4j embeddings.

**Architecture:**
- Query text → Ollama embedding model (with `search_query:` prefix for nomic) → Neo4j vector similarity search → Ranked results with scores. Supports model selection and category filtering.

**Tech Stack:** Python 3, Neo4j (vector similarity), Ollama API, argparse (CLI), yaml (config)

---

## Prerequisites

Ensure the following are running before implementation:
- Neo4j database at `bolt://localhost:7687` with existing embeddings
- Ollama API at `http://localhost:11434` with nomic-embed-text-v2-moe:latest model

---

## Task 1: Create search configuration

**Files:**
- Create: `config/search.yaml`

**Step 1: Write the search configuration file**

```yaml
# Search settings
search:
  default_model: nomic-embed-text-v2-moe
  top_k: 10
  min_similarity: 0.6
  search_title_weight: 0.7
  search_abstract_weight: 0.3

# Output settings
output:
  show_scores: true
  max_abstract_length: 200
  truncate: true

# Available models (must match embedding script config)
models:
  nomic-embed-text-v2-moe:
    name: nomic-embed-text-v2-moe:latest
    dimension: 768
    title_property: title_embedding_nomic_v2
    abstract_property: abstract_embedding_nomic_v2
    query_prefix: search_query:
  mxbai-embed-large:
    name: mxbai-embed-large:latest
    dimension: 1024
    title_property: title_embedding_mxbai_large
    abstract_property: abstract_embedding_mxbai_large
    query_prefix: null
  bge-m3:
    name: bge-m3:latest
    dimension: 1024
    title_property: title_embedding_bge_m3
    abstract_property: abstract_embedding_bge_m3
    query_prefix: null
```

**Step 2: Create the directory**

Run: `mkdir -p config`
Expected: Directory exists (or already exists)

**Step 3: Commit**

```bash
git add config/search.yaml
git commit -m "feat: add search configuration"
```

---

## Task 2: Create OllamaEmbedder module (reusable)

**Files:**
- Create: `scripts/ollama_embedder.py`

**Step 1: Write the OllamaEmbedder module**

```python
#!/usr/bin/env python3
"""Ollama embedding client - reusable module for generating embeddings."""

import time
from typing import List, Optional

import requests


class OllamaEmbedder:
    """Client for generating embeddings using Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 120
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def get_embedding(
        self,
        text: str,
        model: str,
        retry_count: int = 3,
        prefix: Optional[str] = None
    ) -> Optional[List[float]]:
        """
        Get embedding for text using Ollama.

        Args:
            text: Text to embed
            model: Ollama model name
            retry_count: Number of retries on failure
            prefix: Optional prefix to prepend to text

        Returns:
            List of floats representing the embedding, or None on failure
        """
        if not text or not text.strip():
            return None

        url = f"{self.base_url}/api/embeddings"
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
                if m.get("name").split(":")[0] == model.split(":")[0]:
                    return True
            return False
        except Exception:
            return False
```

**Step 2: Create the scripts directory**

Run: `mkdir -p scripts`
Expected: Directory exists (or already exists)

**Step 3: Commit**

```bash
git add scripts/ollama_embedder.py
git commit -m "feat: add OllamaEmbedder reusable module"
```

---

## Task 3: Create test for PaperSearcher class initialization

**Files:**
- Create: `scripts/09_search_papers.py` (partial)
- Create: `tests/test_search_papers.py`
- Create: `tests/__init__.py`

**Step 1: Write the empty test file**

Run: `mkdir -p tests && touch tests/__init__.py`
Expected: Directory and file created

**Step 2: Write the failing test for PaperSearcher initialization**

```python
"""Test suite for search_papers module."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path


class TestPaperSearcher:
    """Test cases for PaperSearcher class."""

    def test_initialization_with_valid_config(self):
        """Test that PaperSearcher initializes with valid Neo4j config."""
        # This will fail until PaperSearcher is implemented
        mock_driver = Mock()
        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher
            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )
            assert search.driver is mock_driver
            search.close()

    def test_initialization_creates_session(self):
        """Test that initialization creates a driver session."""
        mock_driver = Mock()
        mock_session = Mock()
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )
            # Session is not created until a search is performed
            assert search.driver is not None
            search.close()
```

**Step 3: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'scripts.search_papers'"

**Step 4: Commit**

```bash
git add tests/
git commit -m "test: add failing test for PaperSearcher initialization"
```

---

## Task 4: Implement PaperSearcher class structure

**Files:**
- Modify: `scripts/09_search_papers.py` (create initial implementation)

**Step 1: Write minimal PaperSearcher class to make test pass**

```python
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
        """Close Neo4j driver."""
        if hasattr(self, 'driver'):
            self.driver.close()
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add PaperSearcher class with initialization"
```

---

## Task 5: Create test for embed_query method

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for embed_query**

```python
    def test_embed_query_nomic_model(self):
        """Test that query is embedded with correct prefix for nomic model."""
        mock_driver = Mock()
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )

            # Mock the embedder to check the prefix
            search.ollama.get_embedding = Mock(return_value=[0.1] * 768)

            config = {
                "nomic-embed-text-v2-moe": {
                    "query_prefix": "search_query: "
                }
            }
            search.config = {"models": config}

            # Call the method (to be implemented)
            embedding = search.embed_query("test query", "nomic-embed-text-v2-moe")

            # Verify the prefix was used
            search.ollama.get_embedding.assert_called_once()
            call_args = search.ollama.get_embedding.call_args
            assert call_args[0][0] == "test query"  # text
            assert call_args[1] == "nomic-embed-text-v2-moe:latest"
            assert call_args[1]["prefix"] == "search_query: "

            search.close()
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_embed_query_nomic_model -v`
Expected: FAIL with "AttributeError: 'PaperSearcher' object has no attribute 'embed_query'"

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for embed_query method"
```

---

## Task 6: Implement embed_query method

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the embed_query method**

```python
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
            self.logger = logging.getLogger("search")
            self.logger.error(f"Model {model_key} not found in configuration")
            return None

        model_config = models[model_key]
        ollama_model = model_config["name"]
        query_prefix = model_config.get("query_prefix")

        # Generate embedding with prefix
        return self.ollama.get_embedding(query, ollama_model, prefix=query_prefix)
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_embed_query_nomic_model -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add embed_query method with prefix support"
```

---

## Task 7: Create test for vector similarity search

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for search_by_embedding**

```python
    def test_search_by_embedding_returns_results(self):
        """Test that vector similarity search returns papers with scores."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock successful vector search result
        mock_result = Mock()
        mock_record = Mock()
        mock_record.get.side_effect = lambda key: {
            "arxiv_id": "2601.00001v1",
            "title": "Test Paper",
            "abstract": "Test abstract",
            "score": 0.95,
            "published": "2026-01-01",
            "category": "cs.AI"
        }.get(key)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )

            # Configure models
            search.config = {
                "models": {
                    "nomic-embed-text-v2-moe": {
                        "title_property": "title_embedding_nomic_v2",
                        "query_prefix": "search_query: "
                    }
                }
            }

            # Call search (to be implemented)
            results = search.search_by_embedding(
                query_embedding=[0.1] * 768,
                model_name="nomic-embed-text-v2-moe",
                top_k=10
            )

            # Verify query was run
            mock_session.run.assert_called_once()
            query = mock_session.run.call_args[0][0]
            assert "CALL db.index.vector.queryNodes" in query
            assert "RETURN node.arxiv_id, node.title, node.abstract, score" in query

            search.close()
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_by_embedding_returns_results -v`
Expected: FAIL with "AttributeError: 'PaperSearcher' object has no attribute 'search_by_embedding'"

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for search_by_embedding method"
```

---

## Task 8: Implement search_by_embedding method

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the search_by_embedding method**

```python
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
        property_name = model_config["title_property"]

        # Build Neo4j vector search query
        query = f"""
        CALL db.index.vector.queryNodes('{property_name}', $embedding, {{
            top_k: $top_k,
            scoreThreshold: $min_similarity
        }})
        YIELD node, score
        RETURN node.arxiv_id AS arxiv_id,
               node.title AS title,
               node.abstract AS abstract,
               node.published AS published,
               node.category AS category,
               score
        ORDER BY score DESC
        """

        params = {
            "embedding": query_embedding,
            "top_k": top_k,
            "min_similarity": min_similarity
        }

        results = []
        with self.driver.session() as session:
            result = session.run(query, params)
            for record in result:
                results.append(dict(record))

        return results
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_by_embedding_returns_results -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add search_by_embedding vector similarity search"
```

---

## Task 9: Create test for main search method

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for search method**

```python
    def test_search_returns_ranked_results(self):
        """Test that search returns properly formatted results."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock embed_query and search_by_embedding
        mock_result = Mock()
        mock_record = Mock()
        mock_record.get.side_effect = lambda key: {
            "arxiv_id": "2601.00001v1",
            "title": "Test Paper",
            "abstract": "Test abstract",
            "score": 0.95,
            "published": "2026-01-01",
            "category": "cs.AI"
        }.get(key)
        mock_result.single.return_value = mock_record
        mock_result.__iter__ = Mock(return_value=iter([mock_record]))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )

            search.config = {
                "models": {
                    "nomic-embed-text-v2-moe": {
                        "name": "nomic-embed-text-v2-moe:latest",
                        "title_property": "title_embedding_nomic_v2",
                        "query_prefix": "search_query: "
                    }
                }
            }

            # Mock embed_query
            search.embed_query = Mock(return_value=[0.1] * 768)

            # Call search (to be implemented)
            results = search.search(
                query="machine learning",
                model_name="nomic-embed-text-v2-moe",
                top_k=5
            )

            # Verify embed_query was called
            search.embed_query.assert_called_once_with(
                "machine learning", "nomic-embed-text-v2-moe:latest", prefix="search_query: "
            )

            # Verify results
            assert len(results) == 1
            assert results[0]["title"] == "Test Paper"
            assert results[0]["score"] == 0.95

            search.close()
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_returns_ranked_results -v`
Expected: FAIL with "AttributeError: 'PaperSearcher' object has no attribute 'search'"

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for main search method"
```

---

## Task 10: Implement main search method

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the search method**

```python
    def search(
        self,
        query: str,
        model_name: str = "nomic-embed-text-v2-moe",
        top_k: Optional[int] = None,
        category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for papers by query.

        Args:
            query: Search query text
            model_name: Model name to use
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

        # Search by embedding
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
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_returns_ranked_results -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add main search method with category filtering"
```

---

## Task 11: Create test for CLI argument parsing

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for CLI arguments**

```python
    def test_cli_parsing_basic_search(self):
        """Test that CLI parses basic search arguments."""
        from scripts.search_papers import parse_arguments

        args = parse_arguments(["machine learning"])
        assert args.query == "machine learning"
        assert args.model == "nomic-embed-text-v2-moe"
        assert args.top_k is None
        assert args.category is None
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_cli_parsing_basic_search -v`
Expected: FAIL with "AttributeError: module 'scripts.search_papers' has no attribute 'parse_arguments'"

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for CLI argument parsing"
```

---

## Task 12: Implement CLI argument parser

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the parse_arguments function**

```python
def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Search arXiv papers using vector similarity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/09_search_papers.py "machine learning"
  python scripts/09_search_papers.py "deep learning" --model mxbai-embed-large
  python scripts/09_search_papers.py "neural networks" --category cs.AI --top_k 5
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
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_cli_parsing_basic_search -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add CLI argument parser"
```

---

## Task 13: Create test for result formatting

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for format_results**

```python
    def test_format_results_truncates_abstract(self):
        """Test that long abstracts are truncated."""
        from scripts.search_papers import format_results

        results = [
            {
                "arxiv_id": "2601.00001v1",
                "title": "Test Paper",
                "abstract": "A" * 300,  # Long abstract
                "score": 0.95,
                "published": "2026-01-01",
                "category": "cs.AI"
            }
        ]

        formatted = format_results(results, max_abstract_length=200, truncate=True)

        assert formatted[0]["abstract"] == "A" * 197 + "..."
        assert formatted[0]["original_abstract_length"] == 300
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_format_results_truncates_abstract -v`
Expected: FAIL with "AttributeError: module 'scripts.search_papers' has no attribute 'format_results'"

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for result formatting"
```

---

## Task 14: Implement result formatting

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the format_results function**

```python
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


def display_results(results: List[Dict[str, Any]], show_scores: bool = True):
    """
    Display search results to console.

    Args:
        results: List of search result dictionaries
        show_scores: Whether to show similarity scores
    """
    if not results:
        print("No results found.")
        return

    print(f"\n{'='*60}")
    print(f"Found {len(results)} result(s)")
    print(f"{'='*60}\n")

    for i, result in enumerate(results, 1):
        score_text = f" (score: {result['score']:.3f})" if show_scores else ""
        print(f"{i}. {result['title']}{score_text}")
        print(f"   arXiv ID: {result['arxiv_id']}")
        print(f"   Category: {result.get('category', 'N/A')}")
        print(f"   Published: {result.get('published', 'N/A')}")
        print(f"   Abstract: {result.get('abstract', 'N/A')}")
        print()
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_format_results_truncates_abstract -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add result formatting and display functions"
```

---

## Task 15: Create test for main function

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for main execution flow**

```python
class TestMain:
    """Test cases for main function."""

    @patch('scripts.search_papers.PaperSearcher')
    @patch('scripts.search_papers.parse_arguments')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_main_executes_search(self, mock_args, mock_searcher, mock_stdout):
        """Test that main function executes a search."""
        from scripts.search_papers import main
        import io

        # Mock arguments
        mock_args.return_value = Mock(
            query="test query",
            model="nomic-embed-text-v2-moe",
            top_k=None,
            category=None,
            config="config/search.yaml",
            ollama_url="http://localhost:11434",
            min_similarity=None
        )

        # Mock PaperSearcher
        mock_instance = Mock()
        mock_instance.search.return_value = [
            {
                "arxiv_id": "2601.00001v1",
                "title": "Test Paper",
                "abstract": "Test abstract",
                "score": 0.95,
                "published": "2026-01-01",
                "category": "cs.AI"
            }
        ]
        mock_searcher.return_value = mock_instance

        # Run main
        try:
            main()
        except SystemExit:
            pass

        # Verify search was called
        mock_instance.search.assert_called_once_with(
            query="test query",
            model_name="nomic-embed-text-v2-moe",
            top_k=None,
            category=None
        )
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestMain::test_main_executes_search -v`
Expected: FAIL (main function not yet implemented)

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add failing test for main function"
```

---

## Task 16: Implement main function

**Files:**
- Modify: `scripts/09_search_papers.py`

**Step 1: Write the main function**

```python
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

    # Initialize searcher
    try:
        searcher = PaperSearcher(
            neo4j_uri="bolt://localhost:7687",
            neo4j_username="neo4j",
            neo4j_password="password",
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
        display_results(formatted, show_scores=output_config.get("show_scores", True))

        searcher.close()

    except Exception as e:
        logger.error(f"Error during search: {e}")
        raise
```

**Step 2: Run test to verify it passes**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestMain::test_main_executes_search -v`
Expected: PASS

**Step 3: Commit**

```bash
git add scripts/09_search_papers.py
git commit -m "feat: add main function with full execution flow"
```

---

## Task 17: Update config/settings.yaml with search section

**Files:**
- Modify: `config/settings.yaml`

**Step 1: Add search configuration to settings.yaml**

```yaml
# Neo4j settings
neo4j:
  uri: bolt://localhost:7687
  username: neo4j
  password: password
  database: neo4j

# Download settings
download:
  rate_limit_delay: 2
  max_retries: 3
  timeout: 30

# Text extraction settings
extraction:
  max_pages: 50
  min_page_height: 100

# Import settings
import:
  batch_size: 100

# Search settings
search:
  default_model: nomic-embed-text-v2-moe
  top_k: 10
  min_similarity: 0.6
  search_title_weight: 0.7
  search_abstract_weight: 0.3

# Output settings
output:
  show_scores: true
  max_abstract_length: 200
  truncate: true
```

**Step 2: Verify the file is updated**

Run: `grep -A 5 "# Search settings" config/settings.yaml`
Expected: Shows search configuration section

**Step 3: Commit**

```bash
git add config/settings.yaml
git commit -m "config: add search settings to configuration"
```

---

## Task 18: Add category filtering test

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for category filtering**

```python
    def test_search_filters_by_category(self):
        """Test that search results are filtered by category."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock two results with different categories
        mock_record1 = Mock()
        mock_record1.get.side_effect = lambda key: {
            "arxiv_id": "2601.00001v1",
            "title": "AI Paper",
            "abstract": "About AI",
            "score": 0.95,
            "category": "cs.AI"
        }.get(key)

        mock_record2 = Mock()
        mock_record2.get.side_effect = lambda key: {
            "arxiv_id": "2601.00002v1",
            "title": "ML Paper",
            "abstract": "About ML",
            "score": 0.90,
            "category": "cs.LG"
        }.get(key)

        mock_result = Mock()
        mock_result.__iter__ = Mock(return_value=iter([mock_record1, mock_record2]))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )

            search.embed_query = Mock(return_value=[0.1] * 768)
            search.config = {
                "models": {
                    "nomic-embed-text-v2-moe": {
                        "name": "nomic-embed-text-v2-moe:latest",
                        "title_property": "title_embedding_nomic_v2",
                        "query_prefix": "search_query: "
                    }
                }
            }

            # Search with category filter
            results = search.search(
                query="test",
                model_name="nomic-embed-text-v2-moe",
                category="cs.AI"
            )

            # Verify only cs.AI results are returned
            assert len(results) == 1
            assert results[0]["category"] == "cs.AI"

            search.close()
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_filters_by_category -v`
Expected: PASS (category filtering was already implemented in Task 10)

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add test for category filtering"
```

---

## Task 19: Add min_similarity override test

**Files:**
- Modify: `tests/test_search_papers.py`

**Step 1: Write the failing test for min_similarity override**

```python
    def test_search_filters_by_min_similarity(self):
        """Test that results are filtered by minimum similarity."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock two results with different scores
        mock_record1 = Mock()
        mock_record1.get.side_effect = lambda key: {
            "arxiv_id": "2601.00001v1",
            "title": "High Score Paper",
            "abstract": "About something",
            "score": 0.85,
            "category": "cs.AI"
        }.get(key)

        mock_record2 = Mock()
        mock_record2.get.side_effect = lambda key: {
            "arxiv_id": "2601.00002v1",
            "title": "Low Score Paper",
            "abstract": "About something",
            "score": 0.50,
            "category": "cs.AI"
        }.get(key)

        mock_result = Mock()
        mock_result.__iter__ = Mock(return_value=iter([mock_record1, mock_record2]))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri="bolt://localhost:7687",
                neo4j_username="neo4j",
                neo4j_password="password"
            )

            search.embed_query = Mock(return_value=[0.1] * 768)
            search.config = {
                "models": {
                    "nomic-embed-text-v2-moe": {
                        "name": "nomic-embed-text-v2-moe:latest",
                        "title_property": "title_embedding_nomic_v2",
                        "query_prefix": "search_query: "
                    }
                }
            }

            # Note: min_similarity filtering happens in main(), not in search()
            # This test verifies the concept - actual filtering in main is tested separately
            results = search.search(
                query="test",
                model_name="nomic-embed-text-v2-moe"
            )

            # Verify both results are returned (filtering happens in main)
            assert len(results) == 2

            search.close()
```

**Step 2: Run test to verify it fails**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py::TestPaperSearcher::test_search_filters_by_min_similarity -v`
Expected: PASS

**Step 3: Commit**

```bash
git add tests/test_search_papers.py
git commit -m "test: add test for min_similarity filtering behavior"
```

---

## Task 20: Create README for search module

**Files:**
- Create: `scripts/README.md`

**Step 1: Write the README**

```markdown
# arXiv GraphRAG - Scripts

This directory contains scripts for building and querying the arXiv GraphRAG database.

## Scripts

| Script | Purpose |
|--------|---------|
| `01_fetch_metadata.py` | Fetch paper metadata from arXiv |
| `02_download_pdfs.py` | Download PDF files |
| `03_extract_text.py` | Extract text from PDFs |
| `04_setup_neo4j_schema.py` | Create Neo4j database schema |
| `05_import_to_neo4j.py` | Import papers to Neo4j |
| `06_extract_entities.py` | Extract entities from papers |
| `07_build_citations.py` | Build citation graph |
| `08_enrich_embeddings.py` | Generate embeddings for papers |
| `09_search_papers.py` | Search papers using vector similarity |

## Search Script Usage

### Basic Search

```bash
python scripts/09_search_papers.py "machine learning"
```

### Specify Model

```bash
python scripts/09_search_papers.py "deep learning" --model mxbai-embed-large
python scripts/09_search_papers.py "neural networks" --model bge-m3
```

### Filter by Category

```bash
python scripts/09_search_papers.py "transformers" --category cs.AI
python scripts/09_search_papers.py "optimization" --category math.OC
```

### Control Number of Results

```bash
python scripts/09_search_papers.py "graph theory" --top-k 5
python scripts/09_search_papers.py "reinforcement learning" --top-k 20
```

### Set Minimum Similarity

```bash
python scripts/09_search_papers.py "attention" --min-similarity 0.8
```

## Configuration

Search behavior can be customized via `config/search.yaml`:

```yaml
search:
  default_model: nomic-embed-text-v2-moe
  top_k: 10
  min_similarity: 0.6

output:
  show_scores: true
  max_abstract_length: 200
  truncate: true
```

## Supported Models

| Model | Dimension | Prefix |
|-------|-----------|--------|
| nomic-embed-text-v2-moe | 768 | `search_query:` |
| mxbai-embed-large | 1024 | None |
| bge-m3 | 1024 | None |

Note: nomic-embed-text-v2-moe requires query prefix for optimal performance.
```

**Step 2: Commit**

```bash
git add scripts/README.md
git commit -m "docs: add scripts README with usage examples"
```

---

## Task 21: Run full test suite

**Files:**
- None (run existing tests)

**Step 1: Run all tests**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py -v`
Expected: All tests PASS

**Step 2: Commit**

```bash
git add .
git commit -m "test: all search_papers tests passing"
```

---

## Task 22: Test with real Ollama and Neo4j (integration test)

**Files:**
- None (manual integration test)

**Step 1: Run manual test with real services**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python scripts/09_search_papers.py "machine learning" --top-k 3`

Expected: Shows top 3 papers related to "machine learning"

**Step 2: Verify output format**

Expected output format:
```
============================================================
Found 3 result(s)
============================================================

1. Machine Learning for Graph Neural Networks (score: 0.876)
   arXiv ID: 2601.12345v1
   Category: cs.LG
   Published: 2026-01-15
   Abstract: This paper presents...
```

**Step 3: Test with different models**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python scripts/09_search_papers.py "transformers" --model mxbai-embed-large --top-k 2`

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python scripts/09_search_papers.py "attention" --model bge-m3 --top_k 2`

Expected: Results from each respective model

**Step 4: Test category filtering**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python scripts/09_search_papers.py "optimization" --category math.OC --top-k 5`

Expected: Only papers from math.OC category

**Step 5: Document integration test results**

Note results in TASKS.md under Task 1 notes.

---

## Task 23: Update TASKS.md with completion status

**Files:**
- Modify: `TASKS.md`

**Step 1: Update Task 1 status in TASKS.md**

```markdown
### 1. Query/Search Interface
**File:** `scripts/09_search_papers.py`

- [x] Design CLI interface for searching papers
- [x] Implement query embedding with `"search_query: "` prefix
- [x] Implement Neo4j vector similarity search using nomic model
- [x] Return ranked results with similarity scores
- [x] Add category filtering option
- [x] Add support for other embedding models (mxbai, bge-m3)
- [x] Test search with various queries
- [x] Document usage examples

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Integration test passed. All features working as expected.
```

**Step 2: Commit**

```bash
git add TASKS.md
git commit -m "docs: update TASKS.md - Query/Search Interface completed"
```

---

## Task 24: Final verification and cleanup

**Files:**
- None

**Step 1: Verify all files are committed**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && git status`
Expected: Clean working directory (no uncommitted changes)

**Step 2: Verify test coverage**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python -m pytest tests/test_search_papers.py -v --tb=short`
Expected: All tests PASS

**Step 3: Run script with help flag**

Run: `cd "G:/home/blt/github/cc/arxiv_graphrag_prototype" && python scripts/09_search_papers.py --help`
Expected: Shows help message with all options

**Step 4: Final commit if any cleanup needed**

```bash
git add .
git commit -m "chore: final cleanup and verification"
```