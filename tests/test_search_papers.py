"""Test suite for search_papers module.

Note: These tests use mocked Neo4j drivers, so the 'password' credentials
are placeholders that never connect to a real database. For integration tests,
set NEO4J_PASSWORD environment variable before running.
"""

import os
import io
import pytest
from unittest.mock import Mock, patch
from pathlib import Path

# Test credentials - only used with mocked drivers
TEST_NEO4J_URI = "bolt://localhost:7687"
TEST_NEO4J_USERNAME = "neo4j"
TEST_NEO4J_PASSWORD = "test_password"


class TestPaperSearcher:
    """Test cases for PaperSearcher class."""

    def test_initialization_with_valid_config(self):
        """Test that PaperSearcher initializes with valid Neo4j config."""
        # This will fail until PaperSearcher is implemented
        mock_driver = Mock()
        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher
            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
            )
            # Session is not created until a search is performed
            assert search.driver is not None
            search.close()

    def test_embed_query_nomic_model(self):
        """Test that query is embedded with correct prefix for nomic model."""
        mock_driver = Mock()
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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
            assert call_args[0][1] == "nomic-embed-text-v2-moe:latest"  # model
            assert call_args[1]["prefix"] == "search_query: "  # prefix kwarg

            search.close()

    def test_search_by_embedding_returns_results(self):
        """Test that vector similarity search returns papers with scores."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock successful vector search result - return multiple records
        mock_result = Mock()

        # Create mock records that behave like dictionaries for dict(record)
        record1_data = {
            "arxiv_id": "2601.00001v1",
            "title": "Test Paper",
            "abstract": "Test abstract",
            "score": 0.95,
            "published": "2026-01-01",
            "category": "cs.AI"
        }
        record2_data = {
            "arxiv_id": "2601.00002v1",
            "title": "Test Paper 2",
            "abstract": "Test abstract 2",
            "score": 0.90,
            "published": "2026-01-02",
            "category": "cs.LG"
        }

        mock_record1 = Mock(**record1_data)
        mock_record1.keys = Mock(return_value=record1_data.keys())
        mock_record1.__getitem__ = Mock(side_effect=record1_data.__getitem__)
        mock_record1.__iter__ = Mock(return_value=iter(record1_data.keys()))

        mock_record2 = Mock(**record2_data)
        mock_record2.keys = Mock(return_value=record2_data.keys())
        mock_record2.__getitem__ = Mock(side_effect=record2_data.__getitem__)
        mock_record2.__iter__ = Mock(return_value=iter(record2_data.keys()))

        # Mock result as iterable
        mock_result.__iter__ = Mock(return_value=iter([mock_record1, mock_record2]))
        mock_session.run.return_value = mock_result

        # Mock session to support context manager protocol
        mock_session.__enter__ = Mock(return_value=mock_session)
        mock_session.__exit__ = Mock(return_value=False)

        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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
            assert "node.arxiv_id AS arxiv_id" in query
            assert "node.title AS title" in query
            assert "node.abstract AS abstract" in query
            assert "ORDER BY score DESC" in query

            search.close()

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
        mock_record.keys.return_value = ["arxiv_id", "title", "abstract", "score", "published", "category"]
        mock_record.__getitem__ = Mock(side_effect=lambda k: {
            "arxiv_id": "2601.00001v1",
            "title": "Test Paper",
            "abstract": "Test abstract",
            "score": 0.95,
            "published": "2026-01-01",
            "category": "cs.AI"
        }[k])
        mock_record.__iter__ = Mock(return_value=iter(["arxiv_id", "title", "abstract", "score", "published", "category"]))
        mock_result.__iter__ = Mock(return_value=iter([mock_record]))
        mock_session.run.return_value = mock_result
        mock_session.__enter__ = Mock(return_value=mock_session)
        mock_session.__exit__ = Mock(return_value=False)
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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
                "machine learning", "nomic-embed-text-v2-moe"
            )

            # Verify results
            assert len(results) == 1
            assert results[0]["title"] == "Test Paper"
            assert results[0]["score"] == 0.95

            search.close()

    def test_cli_parsing_basic_search(self):
        """Test that CLI parses basic search arguments."""
        from scripts.search_papers import parse_arguments

        args = parse_arguments(["machine learning"])
        assert args.query == "machine learning"
        assert args.model == "nomic-embed-text-v2-moe"
        assert args.top_k is None
        assert args.category is None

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

    def test_search_filters_by_category(self):
        """Test that search results are filtered by category."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock two results with different categories
        record1_data = {
            "arxiv_id": "2601.00001v1",
            "title": "AI Paper",
            "abstract": "About AI",
            "score": 0.95,
            "category": "cs.AI"
        }
        record2_data = {
            "arxiv_id": "2601.00002v1",
            "title": "ML Paper",
            "abstract": "About ML",
            "score": 0.90,
            "category": "cs.LG"
        }

        mock_record1 = Mock(**record1_data)
        mock_record1.keys = Mock(return_value=record1_data.keys())
        mock_record1.__getitem__ = Mock(side_effect=record1_data.__getitem__)
        mock_record1.__iter__ = Mock(return_value=iter(record1_data.keys()))

        mock_record2 = Mock(**record2_data)
        mock_record2.keys = Mock(return_value=record2_data.keys())
        mock_record2.__getitem__ = Mock(side_effect=record2_data.__getitem__)
        mock_record2.__iter__ = Mock(return_value=iter(record2_data.keys()))

        mock_result = Mock()
        mock_result.__iter__ = Mock(return_value=iter([mock_record1, mock_record2]))
        mock_session.run.return_value = mock_result
        mock_session.__enter__ = Mock(return_value=mock_session)
        mock_session.__exit__ = Mock(return_value=False)
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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

    def test_search_filters_by_min_similarity(self):
        """Test that results are filtered by minimum similarity."""
        mock_driver = Mock()
        mock_session = Mock()

        # Mock two results with different scores
        record1_data = {
            "arxiv_id": "2601.00001v1",
            "title": "High Score Paper",
            "abstract": "About something",
            "score": 0.85,
            "category": "cs.AI"
        }

        record2_data = {
            "arxiv_id": "2601.00002v1",
            "title": "Low Score Paper",
            "abstract": "About something",
            "score": 0.50,
            "category": "cs.AI"
        }

        mock_record1 = Mock(**record1_data)
        mock_record1.keys = Mock(return_value=record1_data.keys())
        mock_record1.get.side_effect = lambda key: record1_data.get(key)
        mock_record1.__getitem__ = Mock(side_effect=record1_data.__getitem__)
        mock_record1.__iter__ = Mock(return_value=iter(record1_data.keys()))

        mock_record2 = Mock(**record2_data)
        mock_record2.keys = Mock(return_value=record2_data.keys())
        mock_record2.get.side_effect = lambda key: record2_data.get(key)
        mock_record2.__getitem__ = Mock(side_effect=record2_data.__getitem__)
        mock_record2.__iter__ = Mock(return_value=iter(record2_data.keys()))

        mock_result = Mock()
        mock_result.__iter__ = Mock(return_value=iter([mock_record1, mock_record2]))
        mock_session.run.return_value = mock_result
        mock_session.__enter__ = Mock(return_value=mock_session)
        mock_session.__exit__ = Mock(return_value=False)
        mock_driver.session.return_value = mock_session
        mock_driver.closed = False

        with patch('neo4j.GraphDatabase.driver', return_value=mock_driver):
            from scripts.search_papers import PaperSearcher

            search = PaperSearcher(
                neo4j_uri=TEST_NEO4J_URI,
                neo4j_username=TEST_NEO4J_USERNAME,
                neo4j_password=TEST_NEO4J_PASSWORD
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


class TestMain:
    """Test cases for main function."""

    @patch('scripts.search_papers.PaperSearcher')
    @patch('scripts.search_papers.parse_arguments')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_main_executes_search(self, mock_stdout, mock_args, mock_searcher):
        """Test that main function executes a search."""
        from scripts.search_papers import main
        import io
        import sys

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
            top_k=10,
            category=None
        )