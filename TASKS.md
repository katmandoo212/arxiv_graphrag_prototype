# arXiv GraphRAG Prototype - Task Tracker

## Progress Overview

| Category | Completed | In Progress | Pending |
|----------|-----------|------------|---------|
| Immediate | 2 | 0 | 0 |
| Feature Development | 5 | 0 | 0 |
| Infrastructure | 1 | 0 | 0 |
| **Total** | **8** | **0** | **0** |

---

## Immediate Next Steps (High Priority)

### 1. Query/Search Interface
**File:** `scripts/09_search_papers.py`

- [x] Design CLI interface for searching papers
- [x] Implement query embedding with `"search_query: "` prefix
- [x] Implement Neo4j vector similarity search using nomic model
- [x] Return ranked results with similarity scores
- [x] Add category filtering option
- [x] Add support for other embedding models (mxbai, bge-m3)
- [x] Test search with various queries
- [x] Document usage examples

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26

---

### 2. Complete Remaining Embeddings

- [x] Complete bge-m3 embeddings for remaining ~435 papers
  - [x] Identify which papers need embeddings
  - [x] Run embedding generation
  - [x] Verify count: target 934/934 papers
- [x] Regenerate mxbai-embed-large abstract embeddings (1 missing)
  - [x] Identify paper with missing abstract embedding
  - [x] Regenerate embedding
  - [x] Verify all 934/934 papers have abstract embeddings
- [x] Verify all embeddings are correctly stored
  - [x] Run `--stats-only` check for all models
  - [x] Fix any inconsistencies found

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Fixed issue with long abstracts exceeding nomic model context limit by adding max_abstract_length config (1500 chars) and truncation logic.

---

## Feature Development (Medium/Low Priority)

### 3. Graph Traversal
**File:** `scripts/10_traverse_citations.py`

- [x] Find papers that cite a given paper
  - [x] Implement `get_citing_papers(arxiv_id)` function
  - [x] Add CLI command
- [x] Find papers cited by a given paper
  - [x] Implement `get_cited_papers(arxiv_id)` function
  - [x] Add CLI command
- [x] Build citation chains/networks
  - [x] Implement BFS/DFS traversal
  - [x] Add depth limit option
- [x] Find influential papers (high citation count)
  - [x] Calculate citation counts
  - [x] Add ranking by citations
- [x] Test traversal functions
- [x] Document usage

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Added commands: citing, cited, network, paths, influential, stats, global. Note: Citation extraction requires full_text, so only 7 papers currently have citations.

---

### 4. Entity-Based Search
**File:** `scripts/11_entity_search.py`

- [x] Search by author name
  - [x] Implement author name matching
  - [x] Return papers by author
- [x] Search by entity (methods, concepts, datasets, metrics, tools)
  - [x] Implement entity name matching
  - [x] Return papers by entity
- [x] Search by category
- [x] Filter by publication date
  - [x] Add date range filters
  - [x] Support date comparisons
- [x] Entity co-occurrence analysis
  - [x] Find papers that mention multiple entities
  - [x] Find related entities (entities that appear together)
  - [x] Find authors for a given entity
- [x] Test entity search
- [x] Document usage

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Created `scripts/11_entity_search.py` with commands:
- `entity <name> [--type TYPE]` - Search papers by entity name
- `author <name>` - Search papers by author
- `category <code>` - Search papers by category
- `co-occurrence <entity1> <entity2>` - Find papers with both entities
- `related <entity>` - Find related entities and authors
- `stats` - Show entity statistics

Current database stats: 305 entities (100 methods, 205 concepts), 3967 authors, 10 categories.

#### Task 5: Hybrid Search - Completed 2026-01-26

Created `scripts/12_hybrid_search.py` with full hybrid search functionality:

**Implemented commands:**
- `search <query>` - Hybrid search combining similarity and graph scores
- `expand <query>` - Find papers similar to query, also show papers they cite
- `neighborhood <query>` - Show papers in citation neighborhood of similar papers
- `explain <query>` - Hybrid search with detailed explanations

**Scoring algorithm:**
- Similarity score: Vector similarity from embeddings (0-1)
- Graph score: Based on citation authority (incoming citations) and coverage (outgoing citations)
- Hybrid score: Weighted combination (default: 70% similarity, 30% graph)
- Configurable weights via `--similarity-weight` and `--graph-weight` options

**Note:** Citation graph currently has only 7 papers, so graph scores are mostly 0. More papers will be added as full_text extraction continues.

---

### 5. Hybrid Search
**File:** `scripts/12_hybrid_search.py`

- [x] "Find papers similar to X, also show papers they cite"
  - [x] Combine vector similarity + citation graph
  - [x] Implement result fusion
- [x] Rank results by combined similarity + graph score
  - [x] Define scoring algorithm
  - [x] Tune weights for similarity vs. graph
- [x] Explain results (why these papers are related)
  - [x] Generate explanations
  - [x] Show citation paths
- [x] Test hybrid search
- [x] Document usage

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Created `scripts/12_hybrid_search.py` with commands:
- `search <query>` - Hybrid search combining similarity and graph
- `expand <query>` - Find papers similar to query, also show papers they cite
- `neighborhood <query>` - Show papers in citation neighborhood of similar papers
- `explain <query>` - Hybrid search with detailed explanations

**Scoring algorithm:**
- Similarity score: Vector similarity from embeddings (0-1)
- Graph score: Based on citation authority and coverage (0-1)
- Hybrid score: Weighted combination (default: 70% similarity, 30% graph)
- Configurable weights via `--similarity-weight` and `--graph-weight` options

**Note:** Citation graph currently has only 7 papers, so graph scores are mostly 0. More papers will be added as full_text extraction continues.

---

---

## Infrastructure (Medium/Low Priority)

### 6. Incremental Updates
**File:** `scripts/13_update_papers.py`

- [x] Track last fetched date in database
  - [x] Add property to configuration or DB
  - [x] Save/update after fetch
- [x] Only process new papers
  - [x] Query papers newer than last fetch date
  - [x] Skip existing papers
- [x] Update embeddings incrementally
  - [x] Only generate embeddings for new papers
  - [x] Update vector indexes
- [x] Update citation graph
  - [x] Re-extract citations for new papers
  - [x] Update citation relationships
- [x] Test incremental update
- [x] Document usage

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Created `scripts/13_update_papers.py` with features:
- Track last fetch date in `config/update_config.yaml`
- Fetch new papers from arXiv based on latest date in database
- Incremental processing: fetch → import → download PDFs → extract text → generate embeddings → update citations
- Optional steps can be skipped with flags: `--skip-download`, `--skip-text`, `--skip-embeddings`, `--skip-citations`
- Dry-run mode for testing: `--dry-run`
- Statistics command: `--stats-only`

**Usage:**
```bash
python scripts/13_update_papers.py
python scripts/13_update_papers.py --days 7 --max-results 100
python scripts/13_update_papers.py --stats-only
python scripts/13_update_papers.py --dry-run
```

---

---

### 7. User Interface
**Directory:** `web/`

- [x] Choose UI framework (Chainlit/Streamlit/Flask)
- [x] Create basic UI structure
- [x] Implement search bar for queries
- [x] Display paper results with formatting
- [x] Show citation relationships
  - [x] Visualize citation graph
  - [x] Link to cited papers
- [x] Add category filtering
- [x] Add model selection (nomic/mxbai/bge)
- [x] Test UI end-to-end
- [x] Document setup/running instructions

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-26. Built Chainlit-based web UI with:
- Semantic search using vector embeddings
- Model selection (nomic, mxbai, bge-m3)
- Category filtering
- Citation exploration (papers citing/cited)
- Paper details view
- Run with: `chainlit run web/app.py` or `python web/run.py`

---

### 8. Visualization
- [x] Choose visualization tool (Neo4j Bloom/Cytoscape.js/PyVis) - Selected PyVis
- [x] Set up visualization environment
  - [x] Create `config/viz.yaml` configuration file
  - [x] Add `pyvis>=0.3.0` to requirements.txt
- [x] Create interactive graph view
  - [x] Create `scripts/14_visualize_graph.py` with CitationGraphVisualizer class
  - [x] Load paper nodes and citation edges
  - [x] Implement node/edge styling based on citation count and category
- [x] Highlight paths between papers
  - [x] Add path finding algorithm (BFS)
  - [x] Visual highlighting with different colors/shapes
- [x] Filter by category
  - [x] Add category color coding (configurable in viz.yaml)
  - [x] Filter controls (category command)
- [ ] Filter by time
  - [ ] Add time slider or range (deferred - can be added later)
- [x] Test visualization
- [x] Document usage

**Status:** `[x]` Completed
**Assigned:**
**Notes:** Completed 2026-01-27. Created `scripts/14_visualize_graph.py` with PyVis-based interactive graph visualization.

**Implemented commands:**
- `network <arxiv_id>` - Build citation network around a paper
  - `--depth N` - Set traversal depth (default: 2)
  - `--max-nodes N` - Maximum nodes to include (default: 100)
  - `--direction both|incoming|outgoing` - Traversal direction
- `paths <from> <to>` - Visualize citation paths between papers
  - `--max-paths N` - Maximum paths to find (default: 10)
- `influential` - Visualize most influential papers
  - `--limit N` - Number of papers (default: 20)
  - `--min-citations N` - Minimum citation count (default: 1)
  - `[<category>]` - Filter by category
- `category <code>` - Visualize papers by category
  - `--limit N` - Number of papers (default: 50)
- `categories` - List all categories with paper counts

**Features:**
- Node size based on citation count (larger = more influential)
- Node color by category (configurable in viz.yaml)
- Star shape for start/path endpoint nodes
- Edge arrows showing citation direction
- Tooltips with paper details (title, category, year, citations)
- Physics simulation for automatic layout (configurable)
- Standalone HTML output files
- Browser auto-open with `--open` flag

**Usage examples:**
```bash
# Network around a paper
python scripts/14_visualize_graph.py network 2301.07041 --depth 2

# Paths between papers
python scripts/14_visualize_graph.py paths 2301.07041 2301.08420

# Top influential papers
python scripts/14_visualize_graph.py influential --limit 20

# Papers in a category
python scripts/14_visualize_graph.py category cs.AI

# List categories
python scripts/14_visualize_graph.py categories
```

**Note:** Time filter (time slider/range) deferred - can be added as future enhancement. Current visualization focuses on citation relationships and category-based filtering.

---

## Configuration Tasks

### Update `config/settings.yaml`

- [ ] Add search settings section
  ```yaml
  search:
    top_k: 10
    min_similarity: 0.7
    default_model: nomic-embed-text-v2-moe
  ```
- [ ] Add update settings section
  ```yaml
  update:
    enabled: true
    schedule: daily
    last_run: null
  ```

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

## Database Schema Tasks

- [ ] Add `last_updated` timestamp on Paper nodes
- [ ] Add citation count property for faster queries
- [ ] Create index on publication date
- [ ] Evaluate full-text search support

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

## Task Legend

- `[ ]` - Not Started
- `[.]` - In Progress (started but not complete)
- `[o]` - On Hold (blocked, waiting for something)
- `[x]` - Completed

---

## Task Notes

### Completed Tasks

#### Task 22: Integration Test (Real Ollama and Neo4j) - Completed 2026-01-26

Fixed bugs in `scripts/09_search_papers.py`:
1. Added `index_name` to `config/search.yaml` models (Neo4j index names differ from property names)
2. Updated `search_by_embedding()` to use `index_name` instead of `title_property`
3. Fixed Neo4j vector query syntax: `queryNodes(index_name, k, vector)` (not with options object)
4. Updated query to use correct Paper node properties: `submission_date` (not `published`) and `primary_category` (not `category`)

Integration Test Results:
- Step 1: Basic search test PASSED - Returns ranked results with similarity scores
- Step 3a: mxbai-embed-large model test PASSED - Returns results from mxbai model
- Step 3b: bge-m3 model test PASSED - Returns results from bge-m3 model
- Step 4: Category filtering test PASSED - Returns only papers from specified category

All tests passed successfully with real Ollama and Neo4j services.

#### Tasks 1-21: Query/Search Interface Implementation - Completed 2026-01-26

All subtasks completed including:
- CLI interface design and implementation
- Query embedding with prefix support
- Neo4j vector similarity search
- Category filtering
- Support for multiple embedding models
- Test suite with full coverage

#### Task 3: Graph Traversal - Completed 2026-01-26

Created `scripts/10_traverse_citations.py` with full citation traversal functionality:

Implemented commands:
- `citing <arxiv_id>` - Find papers that cite a given paper (incoming citations)
- `cited <arxiv_id>` - Find papers cited by a given paper (outgoing citations)
- `stats <arxiv_id>` - Show citation statistics for a paper
- `network <arxiv_id>` - Build citation network using BFS
- `paths <from_id> --to-arxiv-id <to_id>` - Find citation paths between papers
- `influential` - Find most influential papers by citation count
- `global` - Show global citation statistics

Note: Citation extraction requires full_text, so only 7 papers currently have citations. More papers will be added to the citation graph as full_text extraction continues.

#### Task 7: User Interface - Completed 2026-01-26

Created `web/` directory with Chainlit-based web UI:

**Files created:**
- `web/app.py` - Main Chainlit application
- `web/run.py` - Launch script
- `web/README.md` - Documentation
- `web/streamlit_app.py` - Streamlit version (more stable)

**Features:**
- Semantic search using vector embeddings
- Model selection (nomic-embed-text-v2-moe, mxbai-embed-large, bge-m3)
- Category filtering (e.g., cs.AI, cs.LG, math.ST)
- Paper result display with formatted abstracts
- Citation exploration via action buttons
- Settings panel for model, category, and result count

**Running the UI:**
```bash
chainlit run web/app.py
# or
streamlit run web/streamlit_app.py
```

#### Task 4: Entity-Based Search - Completed 2026-01-26

Created `scripts/11_entity_search.py` with full entity-based search functionality:

**Implemented commands:**
- `entity <name> [--type TYPE]` - Search papers by entity name
- `author <name> [--year-from YEAR] [--year-to YEAR]` - Search papers by author
- `category <code> [--year-from YEAR] [--year-to YEAR]` - Search papers by category
- `co-occurrence <entity1> <entity2>` - Find papers mentioning both entities
- `related <entity> [--type TYPE]` - Find related entities and authors
- `stats` - Show entity and author statistics

**Database stats:**
- 305 entities (100 methods, 205 concepts)
- 3967 authors
- 10 categories
- 42 venues

---

### Blocked Tasks

None yet.

---

### Dependencies

| Task | Depends On |
|------|------------|
| 4. Entity-Based Search | 3. Graph Traversal (optional) |
| 5. Hybrid Search | 1. Query/Search Interface, 3. Graph Traversal |
| 6. Incremental Updates | All embedding tasks complete |
| 7. User Interface | 1. Query/Search Interface |
| 8. Visualization | 3. Graph Traversal |

---

## Sprint Planning

### Current Sprint: Sprint 1 - Core Functionality
**Goal:** Enable basic paper search via embeddings

| Task | Estimate | Priority |
|------|----------|----------|
| 1. Query/Search Interface | 4-6 hours | High |
| 2. Complete Remaining Embeddings | 2-3 hours | High |

### Future Sprints

**Sprint 2 - Graph Features**
- Task 3: Graph Traversal

**Sprint 3 - Search Enhancement**
- Tasks 4, 5: Entity Search, Hybrid Search

**Sprint 4 - User Experience**
- Tasks 7, 8: UI, Visualization

**Sprint 5 - Maintenance**
- Task 6: Incremental Updates