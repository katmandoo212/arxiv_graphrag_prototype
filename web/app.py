#!/usr/bin/env python3
"""
arXiv GraphRAG Web UI - Chainlit Application

A conversational interface for searching arXiv papers using vector similarity
and exploring citation relationships.

Features:
- Semantic search with multiple embedding models
- Category filtering
- Citation exploration (papers citing/cited)
- Paper details with abstracts

Usage:
    chainlit run web/app.py
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chainlit as cl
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
        self.logger = logging.getLogger("search_ui")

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
            self.logger.error(f"Model {model_key} not found in configuration")
            return []

        index_name = model_config["index_name"]

        # Embed the query
        query_embedding = self.embed_query(query, model_config)
        if query_embedding is None:
            self.logger.error("Failed to embed query")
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
                       p.year AS year, p.doi AS doi, p.authors AS authors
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


# Global searcher instance
searcher: Optional[PaperSearcher] = None
search_config: Dict[str, Any] = {}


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


@cl.on_chat_start
async def on_chat_start():
    """Initialize the chat session."""
    global searcher, search_config

    # Load configurations
    configs = load_configs()
    search_config = configs.get("search", {})

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(str(SETTINGS_CONFIG), require_password=True)

    # Initialize searcher
    searcher = PaperSearcher(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        ollama_url="http://localhost:11434",
    )

    # Send welcome message
    welcome = cl.Message(
        content="""# arXiv GraphRAG Search

Welcome! I can help you search and explore arXiv research papers.

## Features:
- **Semantic Search**: Find papers by meaning, not just keywords
- **Citation Exploration**: See which papers cite each other
- **Multiple Models**: Choose from different embedding models

## Available Commands:
- Type a search query to find papers
- Use `/model <name>` to change the embedding model
- Use `/category <code>` to filter by category (e.g., cs.AI, cs.LG)
- Click "Show Citations" on any paper to explore its citation network

Try searching for something like "machine learning" or "neural networks"!
"""
    )
    await welcome.send()

    # Set up initial chat settings
    await cl.ChatSettings(
        [
            cl.input_widget.TextInput(
                id="model",
                label="Embedding Model",
                initial="nomic-embed-text-v2-moe",
                values=["nomic-embed-text-v2-moe", "mxbai-embed-large", "bge-m3"],
            ),
            cl.input_widget.TextInput(
                id="category",
                label="Category Filter (optional)",
                initial="",
                placeholder="e.g., cs.AI, cs.LG, math.ST",
            ),
            cl.input_widget.Slider(
                id="top_k",
                label="Number of Results",
                initial=10,
                min=1,
                max=20,
                step=1,
            ),
        ]
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: cl.ChatSettings):
    """Handle settings updates."""
    await cl.Message(
        content=f"Settings updated:\n- Model: {settings['model']}\n- Category: {settings['category'] or 'None'}\n- Results: {settings['top_k']}"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages."""
    global searcher, search_config

    # Get current settings
    settings = cl.user_session.get("settings", {})

    model = settings.get("model", search_config.get("search", {}).get("default_model", "nomic-embed-text-v2-moe"))
    category = settings.get("category") or None
    top_k = settings.get("top_k", 10)

    query = message.content.strip()

    # Handle empty queries
    if not query:
        await cl.Message(content="Please enter a search query.").send()
        return

    # Show loading message
    msg = cl.Message(content=f"Searching for papers related to: **{query}**...")
    await msg.send()

    try:
        # Perform search
        results = searcher.search(
            query=query,
            model_key=model,
            top_k=top_k,
            category=category,
            models_config=search_config.get("models", {}),
        )

        if not results:
            await cl.Message(content="No results found. Try a different query or adjust your filters.").send()
            return

        # Update message with results
        elements = []

        for i, result in enumerate(results, 1):
            # Create paper card
            paper_content = f"""
### {i}. {result['title']}

**arXiv ID:** `{result['arxiv_id']}`
**Category:** {result.get('category', 'N/A')}
**Published:** {result.get('published', 'N/A')}
**Score:** {result['score']:.3f}

**Abstract:** {result.get('abstract', 'N/A')[:300]}{'...' if len(result.get('abstract', '')) > 300 else ''}
"""

            # Add action buttons for each paper
            elements.append(
                cl.Text(
                    name=f"paper_{i}",
                    content=paper_content,
                    display="inline"
                )
            )

            # Add action buttons
            elements.append(
                cl.Action(
                    name=f"details_{result['arxiv_id']}",
                    value=result['arxiv_id'],
                    label="View Details",
                    description="Show full paper details"
                )
            )
            elements.append(
                cl.Action(
                    name=f"citing_{result['arxiv_id']}",
                    value=result['arxiv_id'],
                    label="Show Papers Citing This",
                    description="Papers that cite this one"
                )
            )
            elements.append(
                cl.Action(
                    name=f"cited_{result['arxiv_id']}",
                    value=result['arxiv_id'],
                    label="Show Papers Cited",
                    description="Papers this paper cites"
                )
            )

        await msg.update(
            content=f"Found {len(results)} paper(s) for: **{query}**",
            elements=elements
        )

    except Exception as e:
        await cl.Message(content=f"Error during search: {str(e)}").send()


@cl.action_callback("details")
async def on_show_details(action: cl.Action):
    """Show full paper details."""
    global searcher

    arxiv_id = action.value
    paper = searcher.get_paper(arxiv_id)

    if not paper:
        await cl.Message(content=f"Paper {arxiv_id} not found.").send()
        return

    details = f"""# {paper['title']}

**arXiv ID:** `{paper['arxiv_id']}`
**Category:** {paper.get('category', 'N/A')}
**Year:** {paper.get('year', 'N/A')}
**Published:** {paper.get('published', 'N/A')}
{f"**DOI:** [{paper['doi']}](https://doi.org/{paper['doi']})" if paper.get('doi') else ""}

## Abstract

{paper.get('abstract', 'No abstract available.')}
"""

    await cl.Message(content=details).send()


@cl.action_callback("citing")
async def on_show_citing(action: cl.Action):
    """Show papers that cite the given paper."""
    global searcher

    arxiv_id = action.value
    papers = searcher.get_papers_citing(arxiv_id)

    if not papers:
        await cl.Message(content=f"No papers found that cite {arxiv_id}.").send()
        return

    content = f"# Papers Citing `{arxiv_id}`\n\n"

    for i, paper in enumerate(papers, 1):
        content += f"### {i}. {paper['title']}\n"
        content += f"**ID:** `{paper['arxiv_id']}` | **Category:** {paper.get('category', 'N/A')} | **Year:** {paper.get('year', 'N/A')}\n\n"

    await cl.Message(content=content).send()


@cl.action_callback("cited")
async def on_show_cited(action: cl.Action):
    """Show papers cited by the given paper."""
    global searcher

    arxiv_id = action.value
    papers = searcher.get_papers_cited_by(arxiv_id)

    if not papers:
        await cl.Message(content=f"{arxiv_id} does not cite any papers in the database.").send()
        return

    content = f"# Papers Cited by `{arxiv_id}`\n\n"

    for i, paper in enumerate(papers, 1):
        content += f"### {i}. {paper['title']}\n"
        content += f"**ID:** `{paper['arxiv_id']}` | **Category:** {paper.get('category', 'N/A')} | **Year:** {paper.get('year', 'N/A')}\n\n"

    await cl.Message(content=content).send()


def main():
    """Main entry point for running the Chainlit app."""
    import chainlit as cl
    cl.run()


if __name__ == "__main__":
    main()