# Workspace Topology

Generated: 2026-01-27T12:30:00Z
Analyzer: claude-bootstrap/workspace-analysis
Workspace Type: Single Repo (Python)

## Overview

```
arxiv_graphrag_prototype (Single Repository)
├── scripts/           # Data processing and CLI tools (14 scripts)
├── web/               # Web UI (Streamlit + Chainlit)
├── lib/               # Frontend library bindings
├── config/            # YAML configuration files
├── data/              # Paper data, extracted text, logs
├── tests/             # Test suite
└── docs/              # Documentation
```

## Project Details

### arxiv_graphrag_prototype
- **Path**: `/`
- **Tech**: Python 3, Neo4j, Ollama, Streamlit, Chainlit, PyVis
- **Role**: GraphRAG (Graph Retrieval Augmented Generation) system for arXiv papers
- **Entry Points**:
  - CLI: `scripts/*.py` (various commands)
  - Web UI: `web/streamlit_app.py`, `web/app.py` (Chainlit)

### Key Directories

| Directory | Purpose | Files |
|-----------|---------|-------|
| `scripts/` | Data processing pipelines | 14 Python scripts |
| `web/` | Web interface | Streamlit + Chainlit apps |
| `lib/` | Frontend JavaScript | 2 lib packages |
| `config/` | Configuration | 4 YAML files |
| `data/` | Storage | Papers, PDFs, embeddings |
| `tests/` | Test suite | Python tests |

## Technology Stack

### Backend
- **Language**: Python 3
- **Graph Database**: Neo4j (bolt://localhost:7687)
- **Embeddings**: Ollama (nomic-embed-text-v2-moe, mxbai-embed-large, bge-m3)
- **Data Processing**: arxiv API, pypdf, jsonlines, langdetect

### Frontend
- **Web UI**: Streamlit, Chainlit
- **Visualization**: PyVis (vis.js based)
- **Static Assets**: vis.js library, tom-select

### Configuration
- **Settings**: YAML-based configuration
  - `config/settings.yaml` - Neo4j, download, extraction settings
  - `config/search.yaml` - Search models and parameters
  - `config/viz.yaml` - Visualization styling and physics
  - `config/categories.yaml` - arXiv category mappings

## Architecture

### Data Flow
```
arXiv API → scripts/01_fetch_metadata.py → JSON metadata
         → scripts/02_download_pdfs.py → PDF files
         → scripts/03_extract_text.py → Extracted text
         → scripts/04_setup_neo4j_schema.py → Neo4j schema
         → scripts/05_import_to_neo4j.py → Paper nodes
         → scripts/06_extract_entities.py → Entity nodes
         → scripts/07_build_citations.py → Citation edges
         → scripts/08_enrich_embeddings.py → Vector embeddings
         → Neo4j Graph Database

Query: scripts/09_search_papers.py
       scripts/10_traverse_citations.py
       scripts/11_entity_search.py
       scripts/12_hybrid_search.py

Visualization: scripts/14_visualize_graph.py → HTML output
```

## Completed Features

| Feature | Script | Status |
|---------|--------|--------|
| Metadata fetching | `01_fetch_metadata.py` | ✅ |
| PDF downloading | `02_download_pdfs.py` | ✅ |
| Text extraction | `03_extract_text.py` | ✅ |
| Neo4j schema | `04_setup_neo4j_schema.py` | ✅ |
| Data import | `05_import_to_neo4j.py` | ✅ |
| Entity extraction | `06_extract_entities.py` | ✅ |
| Citation graph | `07_build_citations.py` | ✅ |
| Embeddings | `08_enrich_embeddings.py` | ✅ |
| Vector search | `09_search_papers.py` | ✅ |
| Citation traversal | `10_traverse_citations.py` | ✅ |
| Entity search | `11_entity_search.py` | ✅ |
| Hybrid search | `12_hybrid_search.py` | ✅ |
| Incremental updates | `13_update_papers.py` | ✅ |
| Graph visualization | `14_visualize_graph.py` | ✅ |
| Streamlit UI | `web/streamlit_app.py` | ✅ |
| Chainlit UI | `web/app.py` | ✅ |

## Database Schema

### Neo4j Nodes
- **Paper**: arXiv papers with title, abstract, metadata, embeddings
- **Entity**: Extracted entities (methods, concepts, datasets, etc.)

### Neo4j Relationships
- **CITES**: Paper → Paper (citation network)
- **HAS_ENTITY**: Paper → Entity (entity linking)

## Token Estimates

| Component | Full | Summarized |
|-----------|------|------------|
| scripts/ (14 files) | ~25K | ~8K |
| web/ (3 files) | ~8K | ~3K |
| config/ (4 files) | ~2K | ~1K |
| docs/ | ~5K | ~2K |
| **Total** | ~40K | ~14K |