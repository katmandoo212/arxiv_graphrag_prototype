# arXiv GraphRAG Prototype - Development Plan

## Current Status

- **Completed**:
  - Query/Search Interface (`scripts/09_search_papers.py`)
  - Graph Traversal (`scripts/10_traverse_citations.py`)
    - Find papers that cite a given paper
    - Find papers cited by a given paper
    - Build citation networks (BFS traversal)
    - Find citation paths between papers
    - Find influential papers by citation count
    - Global citation statistics
  - User Interface (`web/streamlit_app.py`) - Streamlit web UI
    - Semantic search with model selection
    - Category filtering
    - Citation exploration (papers citing/cited)
    - Paper details view
  - Entity-Based Search (`scripts/11_entity_search.py`)
    - Search papers by entity (methods, concepts, datasets, metrics, tools)
    - Search papers by author
    - Search papers by category
    - Filter by publication date
    - Entity co-occurrence analysis
    - Find related entities
    - Entity statistics
  - Hybrid Search (`scripts/12_hybrid_search.py`)
    - Combine vector similarity + citation graph scores
    - Expand search into citation neighborhood
    - Explain why papers are related
    - Configurable similarity vs. graph weights
  - Incremental Updates (`scripts/13_update_papers.py`)
    - Track last fetched date in database
    - Fetch new papers from arXiv based on latest date
    - Incremental processing: fetch → import → download → extract → embed → update
    - Optional skip flags for each step
    - Dry-run mode for testing
    - Statistics command for checking database state
  - Graph Visualization (`scripts/14_visualize_graph.py`) - PyVis-based interactive visualization
    - Build citation networks around papers
    - Visualize citation paths between papers
    - Show most influential papers
    - Visualize papers by category
    - List categories with paper counts
    - Configurable styling (node size by citations, color by category)
    - Physics simulation for automatic layout
    - Standalone HTML output files
  - All 934 papers with embeddings for all 3 models:
    - nomic-embed-text-v2-moe: 934 titles, 934 abstracts
    - mxbai-embed-large: 934 titles, 934 abstracts
    - bge-m3: 934 titles, 934 abstracts
  - Git repository initialized with .gitignore (data/ and PDFs excluded)

---

## Immediate Next Steps

### 1. Query/Search Interface
Create a script to search papers using the embeddings.

**Requirements:**
- Embed user queries with `"search_query: "` prefix for nomic model
- Use Neo4j vector similarity search to find relevant papers
- Return ranked results with similarity scores
- Support filtering by category

**File to create:** `scripts/09_search_papers.py`

---

### 2. Complete Remaining Embeddings
Finish embeddings for all models.

**Tasks:**
- Complete bge-m3 embeddings for remaining ~435 papers
- Regenerate mxbai-embed-large abstract embeddings (1 missing)
- Verify all embeddings are correctly stored

---

## Feature Development

### 3. Graph Traversal
Leverage citation relationships for paper discovery.

**Features:**
- Find papers that cite a given paper
- Find papers cited by a given paper
- Build citation chains/networks
- Find influential papers (high citation count)

**File to create:** `scripts/10_traverse_citations.py`

---

### 4. Entity-Based Search
Search papers by extracted entities.

**Features:**
- Search by author name
- Search by institution/organization
- Filter by publication date
- Entity co-occurrence analysis

**File to create:** `scripts/11_entity_search.py`

---

### 5. Hybrid Search
Combine vector similarity with graph relationships.

**Features:**
- "Find papers similar to X, also show papers they cite"
- Rank results by combined similarity + graph score
- Explain results (why these papers are related)

**File to create:** `scripts/12_hybrid_search.py`

---

## Infrastructure

### 6. Incremental Updates
Add functionality to fetch new arXiv papers daily.

**Features:**
- Track last fetched date in database
- Only process new papers
- Update embeddings incrementally
- Update citation graph

**File to create:** `scripts/13_update_papers.py`

---

### 7. User Interface
Create a web UI for querying.

**Options:**
- Chainlit (already available in environment)
- Streamlit
- Simple Flask/FastAPI

**Features:**
- Search bar for queries
- Display paper results
- Show citation relationships
- Filter by category

**Directory to create:** `web/`

---

### 8. Visualization ~~(In Progress)~~ **COMPLETED**
Graph visualization of papers and citations.

**Chosen Tool:** PyVis

**Files Created:**
- `config/viz.yaml` - Visualization configuration (colors, physics, styling)
- `scripts/14_visualize_graph.py` - Visualization script with CitationGraphVisualizer class

**Features Implemented:**
- [x] Interactive graph view with PyVis
- [x] Highlight paths between papers
- [x] Filter by category (time filter deferred for future)
- [x] Node size based on citation count
- [x] Node color by category (configurable)
- [x] Physics simulation for layout
- [x] Standalone HTML output
- [x] Browser auto-open option

**Commands:**
```bash
python scripts/14_visualize_graph.py network <arxiv_id> [--depth N] [--max-nodes N]
python scripts/14_visualize_graph.py paths <from> <to> [--max-paths N]
python scripts/14_visualize_graph.py influential [--limit N] [--min-citations N]
python scripts/14_visualize_graph.py category <code> [--limit N]
python scripts/14_visualize_graph.py categories
```

---

## Configuration Changes Needed

### Update `config/settings.yaml`
```yaml
# Add search settings
search:
  top_k: 10
  min_similarity: 0.7
  default_model: nomic-embed-text-v2-moe

# Add update settings
update:
  enabled: true
  schedule: daily  # or manual
  last_run: null
```

---

## Database Schema Enhancements

### Consider Adding:
- `last_updated` timestamp on Paper nodes
- Citation count property for faster queries
- Index on publication date
- Full-text search indexes (if Neo4j supports)

---

## Priority Order

1. **High Priority:** Query/Search Interface (enables basic usage)
2. **High Priority:** Complete Remaining Embeddings (ensures consistency)
3. **Medium Priority:** Graph Traversal (leverages citation graph)
4. **Medium Priority:** User Interface (makes it usable)
5. **Low Priority:** Entity-Based Search (additional filtering)
6. **Low Priority:** Hybrid Search (advanced features)
7. **Low Priority:** Visualization (nice-to-have)
8. **Low Priority:** Incremental Updates (maintenance feature)