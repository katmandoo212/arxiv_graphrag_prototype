# Internal Contracts

Generated: 2026-01-27T12:30:00Z

## Data Models

### Paper (Neo4j Node)

| Property | Type | Description |
|----------|------|-------------|
| arxiv_id | string | arXiv identifier (e.g., "2301.07041v1") |
| title | string | Paper title |
| abstract | string | Paper abstract |
| primary_category | string | arXiv category (e.g., "cs.AI") |
| year | int | Publication year |
| submission_date | date | Submission date |
| doi | string | DOI (optional) |
| title_embedding_nomic_v2 | vector[768] | Nomic title embedding |
| abstract_embedding_nomic_v2 | vector[768] | Nomic abstract embedding |
| title_embedding_mxbai_large | vector[1024] | MXBAI title embedding |
| abstract_embedding_mxbai_large | vector[1024] | MXBAI abstract embedding |
| title_embedding_bge_m3 | vector[1024] | BGE-M3 title embedding |
| abstract_embedding_bge_m3 | vector[1024] | BGE-M3 abstract embedding |

### Entity (Neo4j Node)

| Property | Type | Description |
|----------|------|-------------|
| name | string | Entity name |
| type | string | Entity type (method, concept, dataset, metric, tool) |
| arxiv_id | string | Source paper ID (optional) |

### Relationships

| Relationship | From | To | Description |
|--------------|------|-----|-------------|
| CITES | Paper | Paper | Citation relationship |
| HAS_ENTITY | Paper | Entity | Entity extracted from paper |

## API Contracts

### Search API

**Vector Search** (`scripts/09_search_papers.py`)
```python
def search(query: str, model: str = "nomic-embed-text-v2-moe", top_k: int = 10, category: str = None)
    -> List[Dict]
```

**Returns:**
```python
{
    "arxiv_id": str,
    "title": str,
    "abstract": str,
    "published": str,
    "category": str,
    "score": float
}
```

**Available Models:**
| Model | Dimension | Index Name | Query Prefix |
|-------|-----------|------------|--------------|
| nomic-embed-text-v2-moe | 768 | paper_title_nomic_v2_index | "search_query:" |
| mxbai-embed-large | 1024 | paper_title_mxbai_large_index | None |
| bge-m3 | 1024 | paper_title_bge_m3_index | None |

### Hybrid Search API

**Hybrid Search** (`scripts/12_hybrid_search.py`)
```python
def hybrid_search(
    query: str,
    model: str = "nomic-embed-text-v2-moe",
    top_k: int = 10,
    category: str = None,
    similarity_weight: float = 0.7,
    graph_weight: float = 0.3
) -> List[HybridResult]
```

**HybridResult:**
```python
{
    "arxiv_id": str,
    "title": str,
    "primary_category": str,
    "year": int,
    "similarity_score": float,
    "graph_score": float,
    "hybrid_score": float,
    "explanation": List[str],
    "abstract": Optional[str]
}
```

### Citation Traversal API

**Get Papers Citing** (`scripts/10_traverse_citations.py`)
```python
def get_papers_citing(arxiv_id: str, limit: int = 10) -> List[Dict]
```

**Get Papers Cited By**
```python
def get_papers_cited_by(arxiv_id: str, limit: int = 10) -> List[Dict]
```

### Entity Search API

**Search by Entity** (`scripts/11_entity_search.py`)
```python
def search_by_entity(
    entity_name: str,
    entity_type: str = None,
    limit: int = 10
) -> List[Dict]
```

**Search by Author**
```python
def search_by_author(author_name: str, limit: int = 10) -> List[Dict]
```

## Configuration Contracts

### Neo4j Settings (`config/settings.yaml`)
```yaml
neo4j:
  uri: bolt://localhost:7687
  username: neo4j
  password: password
  database: neo4j
```

### Search Settings (`config/search.yaml`)
```yaml
search:
  default_model: nomic-embed-text-v2-moe
  top_k: 10
  min_similarity: 0.6
  search_title_weight: 0.7
  search_abstract_weight: 0.3
```

## Web UI Contracts

### Streamlit UI (`web/streamlit_app.py`)

**PaperSearcher Class Methods:**
- `search(query, model_key, top_k, category, models_config)` - Main search
- `get_paper(arxiv_id)` - Get single paper details
- `get_papers_citing(arxiv_id, limit)` - Get citations
- `get_papers_cited_by(arxiv_id, limit)` - Get cited papers

**Streamlit State:**
- `st.session_state.searcher` - Active PaperSearcher instance

## Vector Indexes

Neo4j vector indexes must be created:
```cypher
// Title indexes
CREATE VECTOR INDEX paper_title_nomic_v2_index FOR (p:Paper) ON p.title_embedding_nomic_v2 OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: `cosine`}}
CREATE VECTOR INDEX paper_title_mxbai_large_index FOR (p:Paper) ON p.title_embedding_mxbai_large OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: `cosine`}}
CREATE VECTOR INDEX paper_title_bge_m3_index FOR (p:Paper) ON p.title_embedding_bge_m3 OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: `cosine`}}
```

## Ollama API Contract

**Embedding Endpoint:**
```python
POST http://localhost:11434/api/embeddings
{
    "model": "nomic-embed-text-v2-moe:latest",
    "prompt": "search query with prefix",
    "options": {"num_ctx": 2048}
}
```

**Response:**
```python
{
    "embedding": [float, ...],  // 768 or 1024 dimensions
    "model": "nomic-embed-text-v2-moe:latest"
}
```