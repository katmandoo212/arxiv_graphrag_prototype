#!/usr/bin/env python3
"""
arXiv GraphRAG Web UI - Streamlit Application

A web interface for searching arXiv papers using vector similarity
and exploring citation relationships.

Usage:
    streamlit run web/streamlit_app.py
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
import yaml
from neo4j import GraphDatabase

# Add parent directory to path for imports
import sys
sys_path = str(Path(__file__).parent.parent)
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from scripts.ollama_embedder import OllamaEmbedder


# Configuration paths
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config"
SEARCH_CONFIG = CONFIG_PATH / "search.yaml"
SETTINGS_CONFIG = CONFIG_PATH / "settings.yaml"


class PaperSearcher:
    """Search papers using vector similarity in Neo4j."""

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

    def close(self):
        """Close Neo4j driver and Ollama session."""
        self.driver.close()
        self.ollama.close()

    def embed_query(self, query: str, model_config: Dict[str, Any]) -> Optional[List[float]]:
        """Embed a search query using the specified model config."""
        ollama_model = model_config["name"]
        query_prefix = model_config.get("query_prefix")
        return self.ollama.get_embedding(query, ollama_model, prefix=query_prefix)

    def search_by_embedding(
        self,
        query_embedding: List[float],
        index_name: str,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search for papers using vector similarity."""
        query = f"""
        CALL db.index.vector.queryNodes('{index_name}', $top_k, $embedding)
        YIELD node, score
        RETURN node.arxiv_id AS arxiv_id,
               node.title AS title,
               node.abstract AS abstract,
               node.submission_date AS published,
               node.primary_category AS category,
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

    def search(
        self,
        query: str,
        model_key: str = "nomic-embed-text-v2-moe",
        top_k: int = 10,
        category: Optional[str] = None,
        models_config: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for papers by query."""
        if not models_config:
            return []

        model_config = models_config.get(model_key)
        if not model_config:
            return []

        index_name = model_config["index_name"]

        # Embed the query
        query_embedding = self.embed_query(query, model_config)
        if query_embedding is None:
            return []

        # Search by embedding
        results = self.search_by_embedding(
            query_embedding=query_embedding,
            index_name=index_name,
            top_k=top_k,
        )

        # Filter by category if specified
        if category:
            results = [r for r in results if r.get("category") == category]

        return results

    def get_paper(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Get a paper by arXiv ID."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                RETURN p.arxiv_id AS arxiv_id, p.title AS title, p.abstract AS abstract,
                       p.submission_date AS published, p.primary_category AS category,
                       p.year AS year, p.doi AS doi
            """, arxiv_id=arxiv_id)
            record = result.single()
            if record:
                return dict(record)
        return None

    def get_papers_citing(self, arxiv_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Find papers that cite the given paper."""
        query = f"""
            MATCH (p:Paper {{arxiv_id: $arxiv_id}})<-[:CITES]-(citing:Paper)
            RETURN citing.arxiv_id AS arxiv_id, citing.title AS title,
                   citing.primary_category AS category, citing.year AS year
            ORDER BY citing.year DESC
            LIMIT {limit}
        """

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [dict(r) for r in result]

    def get_papers_cited_by(self, arxiv_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Find papers cited by the given paper."""
        query = f"""
            MATCH (p:Paper {{arxiv_id: $arxiv_id}})-[:CITES]->(cited:Paper)
            RETURN cited.arxiv_id AS arxiv_id, cited.title AS title,
                   cited.primary_category AS category, cited.year AS year
            ORDER BY cited.year DESC
            LIMIT {limit}
        """

        with self.driver.session() as session:
            result = session.run(query, arxiv_id=arxiv_id)
            return [dict(r) for r in result]


def load_configs() -> Dict[str, Any]:
    """Load configuration files."""
    configs = {}

    # Load search config
    if SEARCH_CONFIG.exists():
        with open(SEARCH_CONFIG, "r") as f:
            configs["search"] = yaml.safe_load(f)

    # Load settings config
    if SETTINGS_CONFIG.exists():
        with open(SETTINGS_CONFIG, "r") as f:
            configs["settings"] = yaml.safe_load(f)

    return configs


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="arXiv GraphRAG Search",
        page_icon="📚",
        layout="wide"
    )

    # Load configurations
    configs = load_configs()
    search_config = configs.get("search", {})
    settings_config = configs.get("settings", {})

    # Sidebar settings
    st.sidebar.title("Settings")

    # Model selection
    models_config = search_config.get("models", {})
    available_models = list(models_config.keys())
    selected_model = st.sidebar.selectbox(
        "Embedding Model",
        options=available_models,
        index=0,
        key="model_selector"
    )

    # Category filter
    categories = ["All", "cs.AI", "cs.LG", "cs.CV", "math.ST", "stat.ML", "cs.CL", "cs.NE"]
    selected_category = st.sidebar.selectbox(
        "Category Filter",
        options=categories,
        index=0,
        key="category_selector"
    )

    # Result count
    top_k = st.sidebar.slider(
        "Number of Results",
        min_value=1,
        max_value=20,
        value=10,
        key="top_k_slider"
    )

    # Title
    st.title("📚 arXiv GraphRAG Search")
    st.markdown("Search for arXiv papers using semantic vector similarity")

    # Search input
    query = st.text_input(
        "Enter your search query:",
        placeholder="e.g., machine learning transformers",
        key="search_query"
    )

    search_button = st.button("Search", type="primary", use_container_width=True)

    # Initialize session state
    neo4j_config = settings_config.get("neo4j", {})
    neo4j_uri = neo4j_config.get("uri", "bolt://localhost:7687")
    neo4j_username = neo4j_config.get("username", "neo4j")
    neo4j_password = neo4j_config.get("password", "password")

    # Reinitialize searcher if not in session state or if driver is closed
    if "searcher" not in st.session_state:
        st.session_state.searcher = PaperSearcher(
            neo4j_uri=neo4j_uri,
            neo4j_username=neo4j_username,
            neo4j_password=neo4j_password,
            ollama_url="http://localhost:11434",
        )
    else:
        # Check if driver is still open
        try:
            with st.session_state.searcher.driver.session() as test_session:
                test_session.run("RETURN 1").consume()
        except Exception:
            # Driver is closed, reinitialize
            st.session_state.searcher = PaperSearcher(
                neo4j_uri=neo4j_uri,
                neo4j_username=neo4j_username,
                neo4j_password=neo4j_password,
                ollama_url="http://localhost:11434",
            )

    # Perform search
    if search_button and query:
        with st.spinner("Searching..."):
            category_filter = None if selected_category == "All" else selected_category

            results = st.session_state.searcher.search(
                query=query,
                model_key=selected_model,
                top_k=top_k,
                category=category_filter,
                models_config=models_config,
            )

            st.subheader(f"Found {len(results)} result(s)")

            for i, result in enumerate(results, 1):
                with st.expander(f"{i}. {result['title']}", expanded=(i == 1)):
                    st.markdown(f"**arXiv ID:** `{result['arxiv_id']}`")
                    st.markdown(f"**Category:** {result.get('category', 'N/A')}")
                    st.markdown(f"**Published:** {result.get('published', 'N/A')}")
                    st.markdown(f"**Similarity Score:** {result['score']:.3f}")
                    st.markdown("---")
                    st.markdown("**Abstract:**")
                    st.markdown(result.get('abstract', 'No abstract available.'))

                    # Citation exploration buttons
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        if st.button(f"View Details", key=f"details_{result['arxiv_id']}"):
                            paper = st.session_state.searcher.get_paper(result['arxiv_id'])
                            if paper:
                                st.markdown(f"### {paper['title']}")
                                st.markdown(f"**arXiv ID:** `{paper['arxiv_id']}`")
                                st.markdown(f"**Category:** {paper.get('category', 'N/A')}")
                                st.markdown(f"**Year:** {paper.get('year', 'N/A')}")
                                st.markdown(f"**Published:** {paper.get('published', 'N/A')}")
                                if paper.get('doi'):
                                    st.markdown(f"**DOI:** [{paper['doi']}](https://doi.org/{paper['doi']})")
                                st.markdown("---")
                                st.markdown("## Abstract")
                                st.markdown(paper.get('abstract', 'No abstract available.'))
                                st.rerun()

                    with col2:
                        if st.button(f"Papers Citing This", key=f"citing_{result['arxiv_id']}"):
                            papers = st.session_state.searcher.get_papers_citing(result['arxiv_id'])
                            if papers:
                                st.markdown(f"### Papers Citing `{result['arxiv_id']}`")
                                for j, p in enumerate(papers, 1):
                                    st.markdown(f"{j}. **{p['title']}**")
                                    st.markdown(f"   - ID: `{p['arxiv_id']}` | Category: {p.get('category', 'N/A')} | Year: {p.get('year', 'N/A')}")
                            else:
                                st.markdown(f"No papers found that cite `{result['arxiv_id']}`.")
                            st.rerun()

                    with col3:
                        if st.button(f"Papers Cited", key=f"cited_{result['arxiv_id']}"):
                            papers = st.session_state.searcher.get_papers_cited_by(result['arxiv_id'])
                            if papers:
                                st.markdown(f"### Papers Cited by `{result['arxiv_id']}`")
                                for j, p in enumerate(papers, 1):
                                    st.markdown(f"{j}. **{p['title']}**")
                                    st.markdown(f"   - ID: `{p['arxiv_id']}` | Category: {p.get('category', 'N/A')} | Year: {p.get('year', 'N/A')}")
                            else:
                                st.markdown(f"`{result['arxiv_id']}` does not cite any papers in the database.")
                            st.rerun()

    elif not query:
        st.info("Enter a search query above to find papers.")

    # Footer
    st.markdown("---")
    st.markdown("""
    **About:** This application uses vector similarity search to find relevant arXiv papers.
    Select different embedding models and filter by category to refine your search.
    """)


if __name__ == "__main__":
    main()