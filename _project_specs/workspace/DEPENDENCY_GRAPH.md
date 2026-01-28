# Dependency Graph

Generated: 2026-01-27T12:30:00Z

## Visual Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    arXiv GraphRAG Prototype                   │
│                     (Single Repository)                       │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  External Services                                           │
│  ├── arXiv API (papers)                                      │
│  ├── Neo4j (graph database) ←──────────────────────┐         │
│  ├── Ollama (embeddings)                            │         │
│  └── Streamlit/Chainlit (web UI)                    │         │
│                                                    │         │
│  Data Pipeline                                     │         │
│  ┌────────────────────────────────────────────┐   │         │
│  │ scripts/01_fetch_metadata.py                │   │         │
│  │ scripts/02_download_pdfs.py                 │   │         │
│  │ scripts/03_extract_text.py                  │   │         │
│  │ scripts/04_setup_neo4j_schema.py  ─────────┼───┘         │
│  │ scripts/05_import_to_neo4j.py  ─────────────┤             │
│  │ scripts/06_extract_entities.py             │             │
│  │ scripts/07_build_citations.py              │             │
│  │ scripts/08_enrich_embeddings.py  ──────────┼─────────────┤
│  │                                              │             │
│  │ scripts/ollama_embedder.py (shared)         │             │
│  └──────────────────────────────────────────────┘             │
│                                                               │
│  Query & Search                                    ┌───────────┤
│  ├── scripts/09_search_papers.py  ────────────────┤           │
│  ├── scripts/10_traverse_citations.py              │           │
│  ├── scripts/11_entity_search.py                   │           │
│  ├── scripts/12_hybrid_search.py                   │           │
│  └── scripts/13_update_papers.py                   │           │
│                                                    │           │
│  Visualization                                     │           │
│  └── scripts/14_visualize_graph.py  ───────────────┘           │
│                                                               │
│  Web UI (depends on scripts, Neo4j, Ollama)                   │
│  ├── web/streamlit_app.py                                     │
│  └── web/app.py (Chainlit)                                    │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

## Script Dependency Order

### Data Pipeline (must run in order)
```
01_fetch_metadata.py
    ↓
02_download_pdfs.py (depends on metadata)
    ↓
03_extract_text.py (depends on PDFs)
    ↓
04_setup_neo4j_schema.py (idempotent)
    ↓
05_import_to_neo4j.py (depends on schema)
    ↓
06_extract_entities.py (depends on imported papers)
    ↓
07_build_citations.py (depends on imported papers)
    ↓
08_enrich_embeddings.py (depends on Neo4j, Ollama)
```

### Query Scripts (depend on pipeline completion)
```
09_search_papers.py
    ├── depends: Neo4j (papers + embeddings)
    ├── depends: Ollama (for query embeddings)
    └── uses: config/search.yaml

10_traverse_citations.py
    └── depends: Neo4j (citation edges)

11_entity_search.py
    └── depends: Neo4j (entity nodes)

12_hybrid_search.py
    ├── depends: Neo4j (papers + citations + embeddings)
    ├── depends: Ollama (for query embeddings)
    └── uses: config/search.yaml

13_update_papers.py
    ├── depends: Neo4j (schema)
    ├── uses: arXiv API (for new papers)
    └── optional: re-run pipeline steps
```

### Visualization Script
```
14_visualize_graph.py
    ├── depends: Neo4j (papers + citations)
    ├── uses: config/viz.yaml
    └── output: HTML files (PyVis)
```

## Shared Modules

| Module | Used By | Purpose |
|--------|---------|---------|
| `scripts/ollama_embedder.py` | 08, 09, 12 | Ollama embedding wrapper |
| `config/settings.yaml` | All scripts with Neo4j | Neo4j connection settings |
| `config/search.yaml` | 09, 12, web/streamlit_app.py | Search configuration |
| `config/viz.yaml` | 14_visualize_graph.py | Visualization settings |
| `config/categories.yaml` | Entity extraction | Category mappings |

## External Service Dependencies

| Service | Used By | Purpose |
|---------|---------|---------|
| arXiv API | 01, 13 | Fetch paper metadata |
| Neo4j | 04-13, web | Graph database storage |
| Ollama | 08, 09, 12, web | Vector embeddings |
| Streamlit | web/streamlit_app.py | Web UI framework |
| Chainlit | web/app.py | Alternative web UI |
| PyVis | 14_visualize_graph.py | Graph visualization |

## Configuration File Dependencies

```
config/settings.yaml
    ├── neo4j settings (uri, username, password)
    ├── download settings (rate limits, retries)
    ├── extraction settings (page limits)
    └── import settings (batch sizes)

config/search.yaml
    ├── search parameters (top_k, min_similarity)
    ├── model definitions (3 models with configs)
    └── output formatting settings

config/viz.yaml
    ├── color schemes
    ├── physics configuration
    ├── node/edge styling
    ├── layout options
    └── export settings
```

## File Dependencies

### scripts/09_search_papers.py
- Imports: `scripts/ollama_embedder.py`
- Config: `config/search.yaml`, `config/settings.yaml`
- External: Neo4j, Ollama

### web/streamlit_app.py
- Imports: `scripts/ollama_embedder.py`
- Config: `config/search.yaml`, `config/settings.yaml`
- External: Neo4j, Ollama, Streamlit

### scripts/12_hybrid_search.py
- Imports: `scripts/ollama_embedder.py`
- Config: `config/search.yaml`, `config/settings.yaml`
- External: Neo4j, Ollama

### scripts/14_visualize_graph.py
- Config: `config/viz.yaml`, `config/settings.yaml`
- External: Neo4j, PyVis
- Output: HTML files to `data/visualizations/`

## Data Store Dependencies

```
Neo4j Database
├── Nodes
│   ├── Paper (with 3 embedding models)
│   └── Entity (various types)
└── Relationships
    └── CITES (directed, Paper → Paper)

File System
├── data/raw/metadata/          # JSON metadata
├── data/raw/pdfs/              # PDF files
├── data/processed/extracted_text/  # Extracted text
├── data/visualizations/        # PyVis HTML output
└── data/logs/                  # Script logs
```