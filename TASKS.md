# arXiv GraphRAG Prototype - Task Tracker

## Progress Overview

| Category | Completed | In Progress | Pending |
|----------|-----------|------------|---------|
| Immediate | 0 | 0 | 2 |
| Feature Development | 0 | 0 | 3 |
| Infrastructure | 0 | 0 | 3 |
| **Total** | **0** | **0** | **8** |

---

## Immediate Next Steps (High Priority)

### 1. Query/Search Interface
**File:** `scripts/09_search_papers.py`

- [ ] Design CLI interface for searching papers
- [ ] Implement query embedding with `"search_query: "` prefix
- [ ] Implement Neo4j vector similarity search using nomic model
- [ ] Return ranked results with similarity scores
- [ ] Add category filtering option
- [ ] Add support for other embedding models (mxbai, bge-m3)
- [ ] Test search with various queries
- [ ] Document usage examples

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

### 2. Complete Remaining Embeddings

- [ ] Complete bge-m3 embeddings for remaining ~435 papers
  - [ ] Identify which papers need embeddings
  - [ ] Run embedding generation
  - [ ] Verify count: target 934/934 papers
- [ ] Regenerate mxbai-embed-large abstract embeddings (1 missing)
  - [ ] Identify paper with missing abstract embedding
  - [ ] Regenerate embedding
  - [ ] Verify all 934/934 papers have abstract embeddings
- [ ] Verify all embeddings are correctly stored
  - [ ] Run `--stats-only` check for all models
  - [ ] Fix any inconsistencies found

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

## Feature Development (Medium/Low Priority)

### 3. Graph Traversal
**File:** `scripts/10_traverse_citations.py`

- [ ] Find papers that cite a given paper
  - [ ] Implement `get_citing_papers(arxiv_id)` function
  - [ ] Add CLI command
- [ ] Find papers cited by a given paper
  - [ ] Implement `get_cited_papers(arxiv_id)` function
  - [ ] Add CLI command
- [ ] Build citation chains/networks
  - [ ] Implement BFS/DFS traversal
  - [ ] Add depth limit option
- [ ] Find influential papers (high citation count)
  - [ ] Calculate citation counts
  - [ ] Add ranking by citations
- [ ] Test traversal functions
- [ ] Document usage

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

### 4. Entity-Based Search
**File:** `scripts/11_entity_search.py`

- [ ] Search by author name
  - [ ] Implement author name matching
  - [ ] Return papers by author
- [ ] Search by institution/organization
  - [ ] Implement institution matching
  - [ ] Return papers by institution
- [ ] Filter by publication date
  - [ ] Add date range filters
  - [ ] Support date comparisons
- [ ] Entity co-occurrence analysis
  - [ ] Find authors who co-author
  - [ ] Find institutions that collaborate
- [ ] Test entity search
- [ ] Document usage

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

### 5. Hybrid Search
**File:** `scripts/12_hybrid_search.py`

- [ ] "Find papers similar to X, also show papers they cite"
  - [ ] Combine vector similarity + citation graph
  - [ ] Implement result fusion
- [ ] Rank results by combined similarity + graph score
  - [ ] Define scoring algorithm
  - [ ] Tune weights for similarity vs. graph
- [ ] Explain results (why these papers are related)
  - [ ] Generate explanations
  - [ ] Show citation paths
- [ ] Test hybrid search
- [ ] Document usage

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

## Infrastructure (Medium/Low Priority)

### 6. Incremental Updates
**File:** `scripts/13_update_papers.py`

- [ ] Track last fetched date in database
  - [ ] Add property to configuration or DB
  - [ ] Save/update after fetch
- [ ] Only process new papers
  - [ ] Query papers newer than last fetch date
  - [ ] Skip existing papers
- [ ] Update embeddings incrementally
  - [ ] Only generate embeddings for new papers
  - [ ] Update vector indexes
- [ ] Update citation graph
  - [ ] Re-extract citations for new papers
  - [ ] Update citation relationships
- [ ] Test incremental update
- [ ] Document usage

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

### 7. User Interface
**Directory:** `web/`

- [ ] Choose UI framework (Chainlit/Streamlit/Flask)
- [ ] Create basic UI structure
- [ ] Implement search bar for queries
- [ ] Display paper results with formatting
- [ ] Show citation relationships
  - [ ] Visualize citation graph
  - [ ] Link to cited papers
- [ ] Add category filtering
- [ ] Add model selection (nomic/mxbai/bge)
- [ ] Test UI end-to-end
- [ ] Document setup/running instructions

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

---

### 8. Visualization
- [ ] Choose visualization tool (Neo4j Bloom/Cytoscape.js/PyVis)
- [ ] Set up visualization environment
- [ ] Create interactive graph view
  - [ ] Load paper nodes and citation edges
  - [ ] Implement node/edge styling
- [ ] Highlight paths between papers
  - [ ] Add path finding algorithm
  - [ ] Visual highlighting
- [ ] Filter by category
  - [ ] Add category color coding
  - [ ] Filter controls
- [ ] Filter by time
  - [ ] Add time slider or range
- [ ] Test visualization
- [ ] Document usage

**Status:** `[ ]` Not Started
**Assigned:**
**Notes:**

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