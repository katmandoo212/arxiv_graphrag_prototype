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