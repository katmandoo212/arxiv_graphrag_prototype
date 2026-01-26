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