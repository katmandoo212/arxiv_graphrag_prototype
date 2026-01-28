# Key Files by Context

## Context: Data Pipeline Development
**When**: Adding new data processing steps, modifying pipeline, debugging ingestion

Load these files (~12K tokens):
```
scripts/01_fetch_metadata.py       # arXiv API integration
scripts/02_download_pdfs.py        # PDF download handling
scripts/03_extract_text.py         # Text extraction logic
scripts/04_setup_neo4j_schema.py   # Neo4j schema definition
scripts/05_import_to_neo4j.py      # Data import to Neo4j
config/settings.yaml               # Neo4j and download settings
```

## Context: Search & Query Development
**When**: Modifying search logic, adding query features, tuning results

Load these files (~10K tokens):
```
scripts/09_search_papers.py        # Vector search implementation
scripts/12_hybrid_search.py        # Hybrid search (vector + graph)
scripts/ollama_embedder.py         # Ollama embedding wrapper
config/search.yaml                 # Model configs and search params
config/settings.yaml               # Neo4j connection settings
```

## Context: Citation Graph Development
**When**: Modifying citation logic, traversal algorithms, graph queries

Load these files (~8K tokens):
```
scripts/10_traverse_citations.py   # Citation traversal methods
scripts/07_build_citations.py      # Citation graph construction
scripts/11_entity_search.py        # Entity-based search
config/settings.yaml               # Neo4j connection settings
```

## Context: Web UI Development
**When**: Modifying Streamlit/Chainlit UI, adding features, debugging web issues

Load these files (~15K tokens):
```
web/streamlit_app.py               # Main Streamlit application
web/app.py                         # Chainlit alternative UI
scripts/09_search_papers.py        # Search logic (PaperSearcher class)
scripts/ollama_embedder.py         # Embedding utility
config/search.yaml                 # Model selection, search params
config/settings.yaml               # Neo4j configuration
```

## Context: Visualization Development
**When**: Modifying graph visualization, PyVis configuration, styling

Load these files (~15K tokens):
```
scripts/14_visualize_graph.py      # PyVis visualization class
config/viz.yaml                    # Visualization styling, physics, colors
config/settings.yaml               # Neo4j connection settings
```

## Context: Incremental Updates
**When**: Adding new papers, scheduling updates, debugging incremental logic

Load these files (~8K tokens):
```
scripts/13_update_papers.py        # Incremental update logic
scripts/01_fetch_metadata.py       # arXiv API reference
config/settings.yaml               # Neo4j and download settings
```

## Context: Neo4j Schema Changes
**When**: Modifying database schema, adding indexes, schema migrations

Load these files (~5K tokens):
```
scripts/04_setup_neo4j_schema.py   # Current schema definition
scripts/05_import_to_neo4j.py      # Data import patterns
scripts/06_extract_entities.py     # Entity node patterns
scripts/07_build_citations.py      # Relationship patterns
config/settings.yaml               # Neo4j settings
```

## Context: Embedding Management
**When**: Adding new embedding models, updating embeddings, debugging Ollama

Load these files (~6K tokens):
```
scripts/08_enrich_embeddings.py    # Embedding generation logic
scripts/ollama_embedder.py         # Ollama API wrapper
config/search.yaml                 # Model configurations (dimension, prefix)
```

## Context: Configuration Changes
**When**: Modifying any YAML configs, adding new settings

Load these files (~4K tokens):
```
config/settings.yaml               # Main configuration
config/search.yaml                 # Search models and params
config/viz.yaml                    # Visualization settings
config/categories.yaml             # Category mappings
```

## Context: Testing
**When**: Writing tests, debugging test failures

Load these files (~5K tokens):
```
tests/test_search_papers.py        # Search test patterns
scripts/09_search_papers.py        # Code being tested
config/settings.yaml               # Test Neo4j settings
config/search.yaml                 # Test model configs
```

## Context: Full Feature Development
**When**: Building new end-to-end features requiring multiple components

Load these files (~30K tokens):
```
scripts/09_search_papers.py        # Search base
scripts/10_traverse_citations.py   # Graph traversal
scripts/12_hybrid_search.py        # Hybrid search
scripts/14_visualize_graph.py      # Visualization
web/streamlit_app.py               # Web UI
scripts/ollama_embedder.py         # Shared embedder
config/search.yaml                 # Model configs
config/settings.yaml               # Neo4j settings
config/viz.yaml                    # Viz settings
```

## Load-on-Demand Triggers

| Claude detects... | Load additionally |
|-------------------|-------------------|
| "add new embedding model" | `scripts/08_enrich_embeddings.py`, `config/search.yaml` |
| "modify visualization styling" | `config/viz.yaml`, `scripts/14_visualize_graph.py` |
| "add new entity type" | `scripts/06_extract_entities.py`, `scripts/04_setup_neo4j_schema.py` |
| "Ollama connection issue" | `scripts/ollama_embedder.py`, check `http://localhost:11434` |
| "Neo4j query optimization" | `scripts/04_setup_neo4j_schema.py`, `scripts/05_import_to_neo4j.py` |
| "web UI search not working" | `web/streamlit_app.py`, `scripts/09_search_papers.py`, `config/search.yaml` |
| "citation graph traversal" | `scripts/10_traverse_citations.py`, `scripts/07_build_citations.py` |
| "incremental update failing" | `scripts/13_update_papers.py`, `scripts/01_fetch_metadata.py` |

## Quick Reference File Sizes

| File | Lines | Approximate Tokens |
|------|-------|-------------------|
| `scripts/01_fetch_metadata.py` | ~200 | ~4K |
| `scripts/02_download_pdfs.py` | ~150 | ~3K |
| `scripts/03_extract_text.py` | ~200 | ~4K |
| `scripts/04_setup_neo4j_schema.py` | ~150 | ~3K |
| `scripts/05_import_to_neo4j.py` | ~250 | ~5K |
| `scripts/06_extract_entities.py` | ~300 | ~6K |
| `scripts/07_build_citations.py` | ~200 | ~4K |
| `scripts/08_enrich_embeddings.py` | ~300 | ~6K |
| `scripts/09_search_papers.py` | ~350 | ~7K |
| `scripts/10_traverse_citations.py` | ~400 | ~8K |
| `scripts/11_entity_search.py` | ~350 | ~7K |
| `scripts/12_hybrid_search.py` | ~810 | ~16K |
| `scripts/13_update_papers.py` | ~300 | ~6K |
| `scripts/14_visualize_graph.py` | ~1000 | ~20K |
| `scripts/ollama_embedder.py` | ~150 | ~3K |
| `web/streamlit_app.py` | ~350 | ~7K |
| `web/app.py` | ~400 | ~8K |
| `config/settings.yaml` | ~35 | ~1K |
| `config/search.yaml` | ~40 | ~1K |
| `config/viz.yaml` | ~50 | ~1K |