# Chunking Integration Documentation

## Overview

The arXiv GraphRAG prototype now supports configurable chunking of paper full_text using 15 different strategies. Chunks are stored as `Chunk` nodes in Neo4j with `HAS_CHUNK` relationships to `Paper` nodes.

## Architecture

### Schema Changes

```
(:Paper)-[:HAS_CHUNK {order: integer}]->(:Chunk)
(:Chunk)-[:NEXT]->(:Chunk)
```

**Chunk Node Properties:**
- `chunk_id`: string (unique, composite: "{arxiv_id}:chunk_{index}")
- `content`: string - Chunk text content
- `index`: integer - Chunk index within paper
- `paper_id`: string - Parent paper arxiv_id
- `parent_strategy`: string - Chunking strategy used
- `metadata`: map - Additional chunk metadata (JSON)
- `created_at`: datetime - Chunk creation timestamp

## Configuration

Chunking is configured in `config/settings.yaml`:

```yaml
chunking:
  enabled: true
  default_strategy: "paragraph"

  # Strategy per category (optional - overrides default for specific categories)
  strategy_per_category:
    cs.AI: "semantic"
    cs.LG: "token-based"
    cs.CL: "paragraph"
    cs.CV: "fixed-size"

  # Strategy-specific parameters
  strategies:
    fixed-size:
      chunk_size: 1000
      overlap: 200
    sliding-window:
      window_size: 1000
      stride: 500
    token-based:
      max_tokens: 512
      model: "cl100k_base"
    sentence-based:
      sentences_per_chunk: 5
    semantic:
      max_chunk_size: 5
      similarity_threshold: 0.7
    page-based:
      page_marker: "\f"
    keyword-based:
      keywords: ["Chapter", "Section", "Introduction", "Conclusion", "References"]
    hierarchical:
      max_level: 2
```

## Available Chunking Strategies

| Strategy | Description | Best For | Parameters |
|----------|-------------|----------|------------|
| `sentence-based` | Groups sentences into chunks | Maintaining sentence boundaries | `sentences_per_chunk` |
| `paragraph` | Splits by paragraphs (double newlines) | Natural text flow | None |
| `page-based` | Splits by form feed/page markers | Multi-page documents | `page_marker` |
| `fixed-size` | Fixed character size with optional overlap | Simple, predictable chunks | `chunk_size`, `overlap` |
| `sliding-window` | Sliding window with stride | Overlapping context | `window_size`, `stride` |
| `token-based` | Splits based on tiktoken token count | LLM token limits | `max_tokens`, `model` |
| `recursive` | Recursively splits using separator priority | Adaptive text structure | `max_size` |
| `keyword-based` | Splits on specific keywords/headers | Structured documents | `keywords` |
| `structured` | Preserves JSON/XML structure | Code/data files | None |
| `semantic` | Groups sentences by semantic similarity | Topic coherence | `max_chunk_size`, `similarity_threshold` |
| `hierarchical` | Multi-level chunking with hierarchy | Document navigation | None |
| `content-type-aware` | Auto-detects and delegates | Mixed content | None |
| `markdown` | Handles Markdown headers | Markdown docs | None |
| `code` | Chunks code by functions/classes | Source code | `language` |
| `agentic` | Simulates LLM-based boundaries | Research optimization | None |

## Usage Examples

### 1. Chunk All Papers with Default Configuration

```bash
python scripts/07a_chunk_papers.py
```

### 2. Chunk a Single Paper

```bash
python scripts/07a_chunk_papers.py --paper-id 2301.12345v1
```

### 3. Override Strategy for All Papers

```bash
python scripts/07a_chunk_papers.py --strategy semantic --limit 50
```

### 4. View Chunk Statistics

```bash
python scripts/07a_chunk_papers.py --stats-only
```

### 5. Use Chunks for Entity Extraction

```bash
# First ensure papers are chunked
python scripts/07a_chunk_papers.py --limit 100

# Then extract entities from chunks (no 8000 char limit)
python scripts/06_extract_entities.py --limit 100 --use-chunks
```

## Integration with Existing Pipeline

### Entity Extraction Enhancement

The entity extraction script (`06_extract_entities.py`) now supports a `--use-chunks` flag:

```bash
# Original: Uses abstract or first 8000 chars of full_text
python scripts/06_extract_entities.py --paper-id 2301.12345v1

# New: Extracts from all chunks (full paper coverage)
python scripts/06_extract_entities.py --paper-id 2301.12345v1 --use-chunks
```

When `--use-chunks` is enabled:
1. For each paper, all chunks are retrieved from Neo4j
2. Entities are extracted from each chunk
3. Entities are deduplicated across chunks
4. Full paper text is used without token limits

### Querying Chunks

```cypher
-- Get all chunks for a paper
MATCH (p:Paper {arxiv_id: '2301.12345v1'})-[r:HAS_CHUNK]->(c:Chunk)
RETURN c.chunk_id, c.content, r.order
ORDER BY r.order

-- Navigate sequential chunks
MATCH (c:Chunk {chunk_id: '2301.12345v1:chunk_0'})-[:NEXT*]->(next:Chunk)
RETURN next.chunk_id, next.content

-- Get chunks by strategy
MATCH (c:Chunk {parent_strategy: 'semantic'})
RETURN c.paper_id, c.content
LIMIT 10
```

## Verification

### 1. Verify Schema

```bash
python scripts/04_setup_neo4j_schema.py --verify-only
```

Look for:
- `chunk_id_unique` constraint
- `chunk_paper_id_index` index
- Chunk node counts

### 2. Test Chunking on Sample Paper

```bash
# Test with different strategies
python scripts/chunking_strategies.py

# Chunk a single paper
python scripts/07a_chunk_papers.py --paper-id <PAPER_ID> --strategy semantic

# View results
python scripts/07a_chunk_papers.py --stats-only
```

### 3. Verify Entity Extraction with Chunks

```bash
# Extract entities using chunks
python scripts/06_extract_entities.py --paper-id <PAPER_ID> --use-chunks

# Verify results
python scripts/06_extract_entities.py --stats-only
```

## Troubleshooting

### No Chunks Created

**Problem:** Chunking runs but no chunks are created.

**Solutions:**
1. Verify papers have `full_text` property:
   ```cypher
   MATCH (p:Paper) WHERE p.full_text IS NOT NULL RETURN count(p)
   ```
2. Check chunking is enabled in config: `chunking.enabled: true`
3. Verify strategy is available:
   ```python
   from scripts.chunking_strategies import ChunkingRegistry
   print(ChunkingRegistry.list_strategies())
   ```

### Entity Extraction with --use-chunks Fails

**Problem:** `--use-chunks` flag causes entity extraction to skip papers.

**Solutions:**
1. Verify chunks exist:
   ```cypher
   MATCH (c:Chunk) RETURN count(c)
   ```
2. Run chunking first:
   ```bash
   python scripts/07a_chunk_papers.py
   ```

### Strategy Not Found

**Problem:** "Strategy 'xyz' not found" error.

**Solution:**
Check available strategies:
```python
from scripts.chunking_strategies import ChunkingRegistry
print(ChunkingRegistry.list_strategies())
```

## Performance Considerations

### Chunk Creation

- **Fixed-size**: Fastest, simple splits
- **Semantic**: Slower, requires embeddings (TF-IDF)
- **Token-based**: Requires tiktoken library
- **Recursive**: Moderate, multiple separator attempts

### Storage Impact

- Typical chunk size: 500-2000 characters
- 10,000 papers × ~10 chunks = ~100,000 Chunk nodes
- NEXT relationships double the relationship count

### Entity Extraction with Chunks

- Full paper coverage vs 8000 char limit
- Multiple Ollama calls per paper (one per chunk)
- Higher quality entity extraction for long papers

## Future Enhancements

1. **Chunk Embeddings**: Generate embeddings for chunks to enable chunk-level search
2. **Chunk-Level Search**: Add `--mode chunk` to search scripts
3. **Hybrid Search**: Combine paper and chunk embeddings
4. **Chunking Pipeline**: Chain strategies (e.g., semantic → keyword refinement)
5. **Chunk Summaries**: Generate LLM summaries for chunks