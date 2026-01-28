# Capability Index

Generated: 2026-01-27T12:30:00Z
Project: arXiv GraphRAG Prototype

## Capabilities by Domain

### Data Ingestion
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Fetch arXiv metadata | `scripts/01_fetch_metadata.py` | CLI | Fetch paper metadata by category/date |
| Download PDFs | `scripts/02_download_pdfs.py` | CLI | Download paper PDFs from arXiv |
| Extract text from PDF | `scripts/03_extract_text.py` | CLI | Extract text using pypdf |
| Setup Neo4j schema | `scripts/04_setup_neo4j_schema.py` | CLI | Create graph schema and indexes |
| Import to Neo4j | `scripts/05_import_to_neo4j.py` | CLI | Import papers to graph database |
| Extract entities | `scripts/06_extract_entities.py` | CLI | Extract and link entities |

### Citation Graph
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Build citation edges | `scripts/07_build_citations.py` | CLI | Create CITES relationships |
| Find citing papers | `scripts/10_traverse_citations.py` | CLI | Find papers that cite a given paper |
| Find cited papers | `scripts/10_traverse_citations.py` | CLI | Find papers cited by a given paper |
| Build citation network | `scripts/10_traverse_citations.py` | CLI | BFS traversal of citation graph |
| Find citation paths | `scripts/10_traverse_citations.py` | CLI | Find paths between papers |
| Find influential papers | `scripts/10_traverse_citations.py` | CLI | Find papers by citation count |

### Search & Query
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Vector similarity search | `scripts/09_search_papers.py` | CLI | Search by semantic similarity |
| Entity search | `scripts/11_entity_search.py` | CLI | Search by entity type/name |
| Author search | `scripts/11_entity_search.py` | CLI | Search by author name |
| Category search | `scripts/11_entity_search.py` | CLI | Filter by arXiv category |
| Hybrid search | `scripts/12_hybrid_search.py` | CLI | Combine vector + graph scores |
| Expand search | `scripts/12_hybrid_search.py` | CLI | Search + citation neighborhood |
| Neighborhood search | `scripts/12_hybrid_search.py` | CLI | Papers in citation network |
| Explain search | `scripts/12_hybrid_search.py` | CLI | Search with explanations |

### Embeddings
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Generate embeddings | `scripts/08_enrich_embeddings.py` | CLI | Generate for all papers |
| Ollama wrapper | `scripts/ollama_embedder.py` | Module | Reusable embedder class |
| Query embedding | `scripts/ollama_embedder.py` | Module | Embed search queries |
| 3 embedding models | `config/search.yaml` | Config | Nomic, MXBAI, BGE-M3 |

### Visualization
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Network visualization | `scripts/14_visualize_graph.py` | CLI | Build network around paper |
| Path visualization | `scripts/14_visualize_graph.py` | CLI | Visualize citation paths |
| Influential papers | `scripts/14_visualize_graph.py` | CLI | Visualize by citations |
| Category visualization | `scripts/14_visualize_graph.py` | CLI | Papers by category |
| List categories | `scripts/14_visualize_graph.py` | CLI | Show all categories |

### Web UI
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Search interface | `web/streamlit_app.py` | Web | Streamlit search UI |
| Model selection | `web/streamlit_app.py` | Web | Choose embedding model |
| Category filter | `web/streamlit_app.py` | Web | Filter by category |
| Citation exploration | `web/streamlit_app.py` | Web | View citing/cited papers |
| Paper details | `web/streamlit_app.py` | Web | Full paper information |
| Chainlit UI | `web/app.py` | Web | Alternative Chainlit interface |

### Updates & Maintenance
| Capability | Location | Type | Description |
|------------|----------|------|-------------|
| Incremental updates | `scripts/13_update_papers.py` | CLI | Fetch and add new papers |
| Database statistics | `scripts/13_update_papers.py` | CLI | Check database state |
| Dry-run mode | `scripts/13_update_papers.py` | CLI | Test without changes |
| Skip flags | `scripts/13_update_papers.py` | CLI | Skip pipeline steps |

## Search Index

### Common Questions

**Q: How do I search for papers?**
A: Use `scripts/09_search_papers.py "query text"` or the Streamlit UI at `web/streamlit_app.py`

**Q: How do I add a new embedding model?**
A: Add model config to `config/search.yaml`, then run `scripts/08_enrich_embeddings.py`

**Q: How do I find papers that cite a specific paper?**
A: Use `scripts/10_traverse_citations.py citing <arxiv_id>`

**Q: How do I run the web UI?**
A: `streamlit run web/streamlit_app.py` or `chainlit run web/app.py`

**Q: How do I update the database with new papers?**
A: Run `scripts/13_update_papers.py` or specific pipeline scripts

**Q: How do I visualize the citation graph?**
A: Use `scripts/14_visualize_graph.py network <arxiv_id>`

**Q: Where are configuration settings?**
A: `config/settings.yaml` (Neo4j, download), `config/search.yaml` (models), `config/viz.yaml` (visualization)

**Q: How do I reset the database?**
A: Clear Neo4j database and re-run pipeline starting from `scripts/04_setup_neo4j_schema.py`

## Command Reference

### Data Pipeline
```bash
# Fetch metadata by category
python scripts/01_fetch_metadata.py --category cs.AI --max-papers 100

# Download PDFs
python scripts/02_download_pdfs.py

# Extract text
python scripts/03_extract_text.py

# Setup Neo4j schema
python scripts/04_setup_neo4j_schema.py

# Import to Neo4j
python scripts/05_import_to_neo4j.py

# Extract entities
python scripts/06_extract_entities.py

# Build citations
python scripts/07_build_citations.py

# Generate embeddings
python scripts/08_enrich_embeddings.py
```

### Search
```bash
# Vector search
python scripts/09_search_papers.py "machine learning" --model nomic-embed-text-v2-moe --top-k 10

# Citation traversal
python scripts/10_traverse_citations.py citing 2301.07041

# Entity search
python scripts/11_entity_search.py entity "transformers" --type method

# Hybrid search
python scripts/12_hybrid_search.py search "attention mechanism" --similarity-weight 0.7
```

### Updates
```bash
# Incremental update
python scripts/13_update_papers.py --category cs.AI

# Check statistics
python scripts/13_update_papers.py stats

# Dry-run
python scripts/13_update_papers.py --dry-run
```

### Visualization
```bash
# Network graph
python scripts/14_visualize_graph.py network 2301.07041 --depth 2 --max-nodes 50

# Citation paths
python scripts/14_visualize_graph.py paths 2301.07041 2301.08420

# Influential papers
python scripts/14_visualize_graph.py influential --limit 20

# By category
python scripts/14_visualize_graph.py category cs.AI --limit 30

# List categories
python scripts/14_visualize_graph.py categories
```

### Web UI
```bash
# Streamlit
streamlit run web/streamlit_app.py

# Chainlit
chainlit run web/app.py
```

## Model Reference

### Nomic Embed Text v2 MoE
- Model: `nomic-embed-text-v2-moe:latest`
- Dimension: 768
- Index: `paper_title_nomic_v2_index`
- Query Prefix: `"search_query:"`
- Best for: General semantic search

### MXBAI Embed Large
- Model: `mxbai-embed-large:latest`
- Dimension: 1024
- Index: `paper_title_mxbai_large_index`
- Query Prefix: None
- Best for: High-quality embeddings

### BGE-M3
- Model: `bge-m3:latest`
- Dimension: 1024
- Index: `paper_title_bge_m3_index`
- Query Prefix: None
- Best for: Multilingual tasks

## Neo4j Schema Summary

**Nodes:**
- `Paper`: arXiv papers with metadata and embeddings
- `Entity`: Extracted entities (methods, concepts, datasets, etc.)

**Relationships:**
- `:CITES` - Directed citation between papers
- `:HAS_ENTITY` - Entity extraction from paper

**Vector Indexes:**
- `paper_title_nomic_v2_index` (768 dims)
- `paper_title_mxbai_large_index` (1024 dims)
- `paper_title_bge_m3_index` (1024 dims)

## Configuration Locations

| Setting | File | Key |
|---------|------|-----|
| Neo4j URI | `config/settings.yaml` | `neo4j.uri` |
| Neo4j username | `config/settings.yaml` | `neo4j.username` |
| Neo4j password | `config/settings.yaml` | `neo4j.password` |
| Default model | `config/search.yaml` | `search.default_model` |
| Top K results | `config/search.yaml` | `search.top_k` |
| Min similarity | `config/search.yaml` | `search.min_similarity` |
| Viz output dir | `config/viz.yaml` | `visualization.output_dir` |