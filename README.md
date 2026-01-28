# arXiv GraphRAG Prototype

A GraphRAG (Graph Retrieval Augmented Generation) system for exploring arXiv research papers using vector similarity search and citation graph traversal.

## Features

- **Data Pipeline**: Fetch arXiv papers, download PDFs, extract text, build graph database
- **Configurable Chunking**: 15 chunking strategies for paper text processing
- **Vector Search**: Semantic similarity search using multiple embedding models
- **Citation Graph**: Explore citation relationships between papers
- **Entity Extraction**: Extract and search by methods, datasets, metrics, concepts
- **Hybrid Search**: Combine vector similarity with graph relationships
- **Interactive Visualization**: Graph visualization using PyVis
- **Web UI**: Streamlit-based search interface

## Architecture

```
arXiv API → Metadata → PDFs → Extracted Text
                                  ↓
Neo4j Graph Database ← Ollama Embeddings
                                  ↓
Search / Citation Traversal / Visualization
```

## Prerequisites

- **Python 3.8+**
- **Neo4j 5.0+** with vector search enabled
- **Ollama** for embeddings (optional, for web UI)

## Installation

```bash
# Clone repository
git clone <repo-url>
cd arxiv_graphrag_prototype

# Install Python dependencies
pip install -r requirements.txt

# Pull Ollama embedding models (optional)
ollama pull nomic-embed-text-v2-moe
ollama pull mxbai-embed-large
ollama pull bge-m3
```

## Configuration

Edit `config/settings.yaml` to configure Neo4j connection:

```yaml
neo4j:
  uri: bolt://localhost:7687
  username: neo4j
  password: password
  database: neo4j
```

Edit `config/categories.yaml` to configure which arXiv categories to fetch:

```yaml
arxiv_categories:
  cs.AI:
    name: Artificial Intelligence
    description: CS.AI covers artificial intelligence topics
  cs.LG:
    name: Machine Learning
    description: CS.LG covers machine learning topics
  # ... add more categories
```

---

## Data Pipeline Scripts

### 1. Fetch Metadata (`scripts/01_fetch_metadata.py`)

Fetch metadata from arXiv for research papers.

```bash
python scripts/01_fetch_metadata.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration YAML file | `config/categories.yaml` |
| `--output` | Path to output JSONL file | `data/raw/metadata/papers_metadata.jsonl` |
| `--log` | Path to log file | `data/logs/fetch_metadata.log` |
| `--papers-per-category` | Override papers per category | From config |

**Examples:**
```bash
# Use default settings
python scripts/01_fetch_metadata.py

# Fetch 100 papers per category
python scripts/01_fetch_metadata.py --papers-per-category 100

# Use custom config file
python scripts/01_fetch_metadata.py --config my_categories.yaml
```

---

### 2. Download PDFs (`scripts/02_download_pdfs.py`)

Download PDF files from arXiv for research papers.

```bash
python scripts/02_download_pdfs.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration YAML file | `config/settings.yaml` |
| `--metadata` | Path to metadata JSONL file | `data/raw/metadata/papers_metadata.jsonl` |
| `--output-dir` | Directory to save PDF files | `data/raw/pdfs` |
| `--log` | Path to log file | `data/logs/download_pdfs.log` |

**Examples:**
```bash
# Use default settings
python scripts/02_download_pdfs.py

# Download to custom directory
python scripts/02_download_pdfs.py --output-dir my_pdfs
```

---

### 3. Extract Text (`scripts/03_extract_text.py`)

Extract clean text content from downloaded PDFs.

```bash
python scripts/03_extract_text.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration YAML file | `config/settings.yaml` |
| `--pdf-dir` | Directory containing PDF files | `data/raw/pdfs` |
| `--output-dir` | Directory to save extracted text | `data/processed/extracted_text` |
| `--log` | Path to log file | `data/logs/extract_text.log` |

**Examples:**
```bash
# Use default settings
python scripts/03_extract_text.py

# Extract from custom PDF directory
python scripts/03_extract_text.py --pdf-dir my_pdfs
```

---

### 4. Setup Neo4j Schema (`scripts/04_setup_neo4j_schema.py`)

Set up the Neo4j graph schema for the arXiv GraphRAG system.

```bash
python scripts/04_setup_neo4j_schema.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration YAML file | `config/settings.yaml` |
| `--log` | Path to log file | `data/logs/setup_neo4j_schema.log` |
| `--no-clean` | Don't drop existing schema before setup | False (clean mode) |
| `--verify-only` | Only verify existing schema without changes | False |

**Examples:**
```bash
# Set up fresh schema (drops existing)
python scripts/04_setup_neo4j_schema.py

# Verify existing schema without changes
python scripts/04_setup_neo4j_schema.py --verify-only

# Add to existing schema
python scripts/04_setup_neo4j_schema.py --no-clean
```

---

### 5. Import to Neo4j (`scripts/05_import_to_neo4j.py`)

Import metadata and extracted text into Neo4j.

```bash
python scripts/05_import_to_neo4j.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration YAML file | `config/settings.yaml` |
| `--categories-config` | Path to categories YAML file | `config/categories.yaml` |
| `--metadata` | Path to metadata JSONL file | `data/raw/metadata/papers_metadata.jsonl` |
| `--text-dir` | Directory containing extracted text files | `data/processed/extracted_text` |
| `--batch-size` | Override batch size from config | From config |
| `--log` | Path to log file | `data/logs/import_to_neo4j.log` |

**Examples:**
```bash
# Use default settings
python scripts/05_import_to_neo4j.py

# Use custom batch size
python scripts/05_import_to_neo4j.py --batch-size 50
```

---

### 6. Extract Entities (`scripts/06_extract_entities.py`)

Extract named entities from papers using Ollama.

```bash
python scripts/06_extract_entities.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration file | `config/settings.yaml` |
| `--entities` | Entity types to extract (space-separated) | `methods datasets metrics concepts` |
| `--paper-id` | Process a specific paper by arXiv ID | None |
| `--limit` | Limit number of papers to process | None |
| `--ollama-url` | Ollama API URL | `http://localhost:11434` |
| `--ollama-model` | Ollama model to use | `qwen3-next:80b-cloud` |
| `--stats-only` | Only show entity statistics | False |
| `--batch-delay` | Delay between batches (seconds) | `0.5` |
| `--use-chunks` | Extract entities from paper chunks (full paper coverage) | False |

**Entity Types:**
- `methods`: Algorithms, models, techniques
- `datasets`: Datasets, corpora, benchmarks
- `metrics`: Evaluation metrics
- `concepts`: Key concepts and technical terms
- `tools`: Software, frameworks, libraries

**Examples:**
```bash
# Extract default entity types
python scripts/06_extract_entities.py

# Extract only methods and datasets
python scripts/06_extract_entities.py --entities methods datasets

# Process specific paper
python scripts/06_extract_entities.py --paper-id 2301.12345v1

# Show statistics only
python scripts/06_extract_entities.py --stats-only

# Use different Ollama model
python scripts/06_extract_entities.py --ollama-model llama3.2:latest

# Extract entities from chunks (full paper coverage, no 8000 char limit)
python scripts/06_extract_entities.py --use-chunks
```

---

### 7a. Chunk Papers (`scripts/07a_chunk_papers.py`)

Chunk paper full_text using configurable strategies.

```bash
python scripts/07a_chunk_papers.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration file | `config/settings.yaml` |
| `--paper-id` | Process a specific paper by arXiv ID | None |
| `--limit` | Limit number of papers to process | None |
| `--strategy` | Override strategy for all papers | From config |
| `--stats-only` | Only show chunk statistics | False |

**Available Strategies:**
- `paragraph`: Splits by paragraphs (double newlines)
- `fixed-size`: Fixed character size with optional overlap
- `sliding-window`: Sliding window with stride
- `token-based`: Splits based on tiktoken token count
- `recursive`: Recursively splits using separator priority
- `semantic`: Groups sentences by semantic similarity (requires sklearn/nltk)
- `sentence-based`: Groups sentences into chunks
- `hierarchical`: Multi-level chunking with hierarchy
- `content-type-aware`: Auto-detects and delegates to specialized strategy
- `markdown`: Handles Markdown headers
- `code`: Chunks code by functions/classes
- `page-based`: Splits by form feed/page markers
- `keyword-based`: Splits on specific keywords/headers
- `structured`: Preserves JSON/XML structure
- `agentic`: Simulates LLM-based boundaries

**Configuration:**
```yaml
# config/settings.yaml
chunking:
  enabled: true
  default_strategy: "paragraph"
  strategy_per_category:
    cs.AI: "semantic"
    cs.LG: "token-based"
  strategies:
    fixed-size:
      chunk_size: 1000
      overlap: 200
```

**Examples:**
```bash
# Chunk all papers with default configuration
python scripts/07a_chunk_papers.py

# Chunk a single paper with semantic strategy
python scripts/07a_chunk_papers.py --paper-id 2301.12345v1 --strategy semantic

# Chunk 50 papers with fixed-size strategy
python scripts/07a_chunk_papers.py --limit 50 --strategy fixed-size

# View chunk statistics
python scripts/07a_chunk_papers.py --stats-only
```

---

### 7. Build Citations (`scripts/07_build_citations.py`)

Extract and build citation relationships between papers.

```bash
python scripts/07_build_citations.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration file | `config/settings.yaml` |
| `--paper-id` | Process a specific paper by arXiv ID | None |
| `--limit` | Limit number of papers to process | None |
| `--stats-only` | Only show citation statistics | False |

**Examples:**
```bash
# Build citations for all papers
python scripts/07_build_citations.py

# Process specific paper
python scripts/07_build_citations.py --paper-id 2301.12345v1

# Limit to 100 papers
python scripts/07_build_citations.py --limit 100

# Show statistics only
python scripts/07_build_citations.py --stats-only
```

---

### 8. Enrich Embeddings (`scripts/08_enrich_embeddings.py`)

Generate embeddings for papers using Ollama models.

```bash
python scripts/08_enrich_embeddings.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration file | `config/settings.yaml` |
| `--models` | Embedding models to use (space-separated) | `nomic-embed-text-v2-moe mxbai-embed-large bge-m3` |
| `--paper-id` | Process a specific paper by arXiv ID | None |
| `--limit` | Limit number of papers to process | None |
| `--ollama-url` | Ollama API URL | `http://localhost:11434` |
| `--stats-only` | Only show embedding statistics | False |
| `--batch-delay` | Delay between batches (seconds) | `0.5` |

**Embedding Models:**
- `nomic-embed-text-v2-moe`: 768 dimensions, requires "search_query:" prefix for queries
- `mxbai-embed-large`: 1024 dimensions, no prefix required
- `bge-m3`: 1024 dimensions, no prefix required

**Examples:**
```bash
# Generate embeddings for all models
python scripts/08_enrich_embeddings.py

# Use only nomic model
python scripts/08_enrich_embeddings.py --models nomic-embed-text-v2-moe

# Process specific paper
python scripts/08_enrich_embeddings.py --paper-id 2601.12345v1

# Show statistics only
python scripts/08_enrich_embeddings.py --stats-only
```

---

## Search & Query Scripts

### 9. Search Papers (`scripts/09_search_papers.py`)

Search papers using vector similarity.

```bash
python scripts/09_search_papers.py <QUERY> [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `QUERY` | Search query text (required) | - |
| `--config` | Path to search configuration file | `config/search.yaml` |
| `--settings` | Path to Neo4j settings file | `config/settings.yaml` |
| `--model` | Embedding model to use | `nomic-embed-text-v2-moe` |
| `--top-k` | Number of results to return | `10` |
| `--category` | Filter by arXiv category | None |
| `--min-similarity` | Minimum similarity threshold | `0.6` |

**Models Available:**
- `nomic-embed-text-v2-moe`: General semantic search
- `mxbai-embed-large`: High-quality embeddings
- `bge-m3`: Multilingual support

**Examples:**
```bash
# Search with default settings
python scripts/09_search_papers.py "machine learning transformers"

# Use different model
python scripts/09_search_papers.py "attention mechanism" --model mxbai-embed-large

# Filter by category
python scripts/09_search_papers.py "neural networks" --category cs.AI

# More results, lower threshold
python scripts/09_search_papers.py "deep learning" --top-k 20 --min-similarity 0.5
```

---

### 10. Traverse Citations (`scripts/10_traverse_citations.py`)

Explore citation relationships between papers.

```bash
python scripts/10_traverse_citations.py <COMMAND> [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `citing` | Find papers that cite a given paper |
| `cited` | Find papers cited by a given paper |
| `network` | Build citation network around a paper |
| `paths` | Find citation paths between papers |
| `stats` | Show citation statistics |

**Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `--arxiv-id` | arXiv ID of the paper | Required |
| `--to-arxiv-id` | Target paper for path finding | Required for `paths` |
| `--depth` | Maximum traversal depth | `2` |
| `--limit` | Maximum number of papers | `10` |
| `--config` | Path to configuration file | `config/settings.yaml` |

**Examples:**
```bash
# Find papers citing a specific paper
python scripts/10_traverse_citations.py citing 2301.12345v1

# Find papers cited by a specific paper
python scripts/10_traverse_citations.py cited 2301.12345v1 --limit 20

# Build citation network with depth 3
python scripts/10_traverse_citations.py network 2301.12345v1 --depth 3

# Find paths between two papers
python scripts/10_traverse_citations.py paths 2301.12345v1 --to-arxiv-id 2301.08420

# Show global statistics
python scripts/10_traverse_citations.py stats
```

---

### 11. Entity Search (`scripts/11_entity_search.py`)

Search papers by extracted entities.

```bash
python scripts/11_entity_search.py <COMMAND> [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `entity` | Search papers by entity name |
| `author` | Search papers by author name |
| `category` | Filter papers by category |
| `cooccurrence` | Find entities co-occurring with a given entity |
| `stats` | Show entity statistics |

**Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `--query` | Search query text | Required for most commands |
| `--type` | Entity type to filter by | None |
| `--limit` | Maximum number of results | `10` |
| `--config` | Path to configuration file | `config/settings.yaml` |

**Examples:**
```bash
# Search by method name
python scripts/11_entity_search.py entity "transformer" --type methods

# Search by author
python scripts/11_entity_search.py author "Geoffrey Hinton"

# Filter by category
python scripts/11_entity_search.py category cs.AI --limit 20

# Find related entities
python scripts/11_entity_search.py cooccurrence --query "attention" --type methods

# Show entity statistics
python scripts/11_entity_search.py stats
```

---

### 12. Hybrid Search (`scripts/12_hybrid_search.py`)

Combine vector similarity with citation graph scores.

```bash
python scripts/12_hybrid_search.py <COMMAND> <QUERY> [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `search` | Hybrid search with combined scores |
| `expand` | Search + expand into citation neighborhood |
| `neighborhood` | Show papers in citation network of results |
| `explain` | Search with detailed explanations |

**Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `QUERY` | Search query text | Required |
| `--config` | Path to search configuration | `config/search.yaml` |
| `--settings` | Path to Neo4j settings | `config/settings.yaml` |
| `--model` | Embedding model to use | `nomic-embed-text-v2-moe` |
| `--top-k` | Number of primary results | `10` |
| `--expand-to` | Total results after expansion | `20` |
| `--category` | Filter by arXiv category | None |
| `--similarity-weight` | Weight for similarity score | `0.7` |
| `--graph-weight` | Weight for graph score | `0.3` |

**Examples:**
```bash
# Hybrid search
python scripts/12_hybrid_search.py search "graph neural networks"

# Custom weights
python scripts/12_hybrid_search.py search "attention" --similarity-weight 0.6 --graph-weight 0.4

# Expand search
python scripts/12_hybrid_search.py expand "transformers" --top-k 5 --expand-to 15

# Neighborhood search
python scripts/12_hybrid_search.py neighborhood "reinforcement learning" --top-k 5

# Explained search
python scripts/12_hybrid_search.py explain "large language models"
```

---

### 13. Update Papers (`scripts/13_update_papers.py`)

Incrementally update database with new arXiv papers.

```bash
python scripts/13_update_papers.py [COMMAND] [OPTIONS]
```

| Command | Description |
|---------|-------------|
| (none) | Fetch and import new papers |
| `stats` | Show database statistics |

**Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Path to configuration file | `config/categories.yaml` |
| `--settings` | Path to Neo4j settings | `config/settings.yaml` |
| `--category` | arXiv category to fetch | None (all categories) |
| `--max-papers` | Maximum papers to fetch | From config |
| `--skip-download` | Skip PDF download step | False |
| `--skip-extract` | Skip text extraction step | False |
| `--skip-import` | Skip Neo4j import step | False |
| `--skip-citations` | Skip citation building step | False |
| `--skip-embeddings` | Skip embedding generation step | False |
| `--dry-run` | Test without making changes | False |

**Examples:**
```bash
# Update with default settings
python scripts/13_update_papers.py

# Fetch from specific category
python scripts/13_update_papers.py --category cs.AI --max-papers 50

# Skip PDF download (use existing)
python scripts/13_update_papers.py --skip-download

# Dry-run test
python scripts/13_update_papers.py --dry-run

# Show database statistics
python scripts/13_update_papers.py stats
```

---

## Visualization Script

### 14. Visualize Graph (`scripts/14_visualize_graph.py`)

Create interactive graph visualizations using PyVis.

```bash
python scripts/14_visualize_graph.py <COMMAND> [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `network` | Build citation network around a paper |
| `paths` | Visualize citation paths between papers |
| `influential` | Visualize most influential papers |
| `category` | Visualize papers in a category |
| `categories` | List all categories with paper counts |

**Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `arxiv-id` | arXiv ID or category code (for network, paths, category) | Required |
| `--to-arxiv-id` | Target arXiv ID for paths | Required for `paths` |
| `--config` | Path to visualization config | `config/viz.yaml` |
| `--settings` | Path to Neo4j settings | `config/settings.yaml` |
| `--depth` | Maximum traversal depth | From config (2) |
| `--max-nodes` | Maximum nodes to include | From config (100) |
| `--limit` | Limit results (influential, category) | `20` |
| `--min-citations` | Minimum citation count | `1` |
| `--max-paths` | Maximum paths to find | `10` |
| `--direction` | Direction for network traversal | `both` |
| `--output` | Custom output file path | Auto-generated |
| `--open` | Open visualization in browser | False |

**Examples:**
```bash
# Network around a paper
python scripts/14_visualize_graph.py network 2301.12345v1

# Network with custom depth and nodes
python scripts/14_visualize_graph.py network 2301.12345v1 --depth 3 --max-nodes 50

# Find paths between papers
python scripts/14_visualize_graph.py paths 2301.12345v1 --to-arxiv-id 2301.08420

# Show influential papers
python scripts/14_visualize_graph.py influential --limit 20 --min-citations 5

# Visualize a category
python scripts/14_visualize_graph.py category cs.AI --limit 30

# List all categories
python scripts/14_visualize_graph.py categories

# Open in browser after generation
python scripts/14_visualize_graph.py network 2301.12345v1 --open
```

---

## Web UI

### Streamlit UI

Run the Streamlit web interface:

```bash
streamlit run web/streamlit_app.py
```

The Streamlit UI provides:
- Semantic search with model selection
- Category filtering
- Result count control
- Paper details view
- Citation exploration (papers citing/cited)

### Chainlit UI

Run the Chainlit alternative interface:

```bash
chainlit run web/app.py
```

---

## Quick Start

### Complete Pipeline

Run the complete data pipeline to build the graph database:

```bash
# 1. Setup Neo4j schema
python scripts/04_setup_neo4j_schema.py

# 2. Fetch metadata
python scripts/01_fetch_metadata.py

# 3. Download PDFs
python scripts/02_download_pdfs.py

# 4. Extract text
python scripts/03_extract_text.py

# 5. Import to Neo4j
python scripts/05_import_to_neo4j.py

# 6. Chunk papers (optional, for full paper entity extraction)
python scripts/07a_chunk_papers.py

# 7. Extract entities (optional)
python scripts/06_extract_entities.py

# 8. Build citations
python scripts/07_build_citations.py

# 9. Generate embeddings
python scripts/08_enrich_embeddings.py
```

### Start Using

After pipeline completion:

```bash
# Search for papers
python scripts/09_search_papers.py "machine learning"

# Explore citations
python scripts/10_traverse_citations.py citing 2301.12345v1

# Run web UI
streamlit run web/streamlit_app.py
```

---

## Troubleshooting

### Neo4j Connection Issues
- Ensure Neo4j is running: `neo4j start`
- Check credentials in `config/settings.yaml`
- Verify bolt protocol is enabled

### Ollama Connection Issues
- Ensure Ollama is running: `ollama serve`
- Pull required models: `ollama pull nomic-embed-text-v2-moe`
- Check Ollama URL (default: `http://localhost:11434`)

### Memory Issues
- Reduce `--batch-size` for import scripts
- Reduce `--limit` for search scripts
- Reduce `--max-nodes` for visualization

---

## Project Structure

```
arxiv_graphrag_prototype/
├── scripts/                # Data processing and CLI tools
├── web/                    # Web UI (Streamlit + Chainlit)
├── lib/                    # Frontend library bindings
├── config/                 # YAML configuration files
├── data/                   # Paper data, extracted text, logs
├── tests/                  # Test suite
├── docs/                   # Documentation
├── CHUNKING.md             # Chunking strategies documentation
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## License

MIT License