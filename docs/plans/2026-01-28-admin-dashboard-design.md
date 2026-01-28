# Admin Dashboard Design

**Date**: 2026-01-28
**Target**: System Administrator Dashboard for arXiv GraphRAG
**Technology**: Plotly Dash

---

## Overview

A Plotly Dash-based dashboard for system administrators to monitor and manage the arXiv GraphRAG system. Provides database statistics, pipeline monitoring, system health indicators, and centralized log viewing.

---

## Architecture

### Tech Stack
- **Framework**: Plotly Dash (Python-native, low-code dashboard widgets)
- **Database**: Neo4j (via existing configuration)
- **Port**: 8051 (avoid conflict with Streamlit on 8501)
- **Auto-refresh**: Configurable intervals (default 30 seconds)

### File Structure
```
arxiv_graphrag_prototype/
├── web/
│   ├── dash_app.py          # Main Dash application
│   └── dashboard/
│       ├── __init__.py
│       ├── layout.py        # Tab layouts
│       ├── callbacks.py     # Dash callbacks
│       └── styles.py        # Dashboard CSS
├── lib/
│   └── dashboard_queries.py # Cypher queries for dashboard
└── config/
    └── dashboard.yaml       # Dashboard configuration
```

### Data Flow
```
Neo4j ← lib/dashboard_queries.py ← dash_callbacks.py ← dash_app.py
Ollama  ────────────────────────────────────────────┘
Logs    ────────────────────────────────────────────┘
```

---

## Layout: Tabbed Interface

The dashboard uses a tabbed navigation with the following tabs:
- Overview
- Database
- Pipeline
- System Health
- Logs

---

## Tab 1: Overview

### Key Metrics Row
- Total Papers (with % change)
- Total Citations
- Entities Extracted (methods, datasets, metrics, concepts)
- Papers with Embeddings
- Pipeline Status (Running/Idle/Errored)

### Charts Row (2-column)
- **Left**: Recent Activity Timeline (line chart, 30-day window)
- **Right**: Category Distribution (donut chart)

### Quick Actions Row
- Trigger paper fetch (with category selector)
- Refresh statistics
- View detailed logs

---

## Tab 2: Database

### Graph Schema Overview
- Node counts by type (Paper, Author, Entity, Chunk)
- Relationship counts (CITES, HAS_AUTHOR, USES_METHOD, HAS_ENTITY, CONTAINS_CHUNK)
- Sankey diagram visualization

### Category Breakdown
- Sortable table: category, paper count, avg citations, most influential paper
- Clickable rows for filtering

### Entity Statistics
- Bar chart: entity counts by type
- Category filter dropdown
- Top-10 entities table

### Embedding Coverage
- Stacked bar chart: papers with all/partial/no embeddings
- Grouped by category

### Citation Network Stats
- Max citation count
- Average citations
- Papers with 0 citations
- Citation outliers

---

## Tab 3: Pipeline

### Pipeline Visualization
Flow diagram showing stages with status icons:
```
Fetch Metadata → Download PDFs → Extract Text → Chunk Papers →
Import to Neo4j → Extract Entities → Build Citations → Generate Embeddings
```

Each stage shows: status, paper count, last run timestamp.

### Current Job
- Progress bar with percentage
- Current stage name
- Papers remaining, estimated time
- Cancel button

### Job History
- Table: Run ID, date/time, categories, papers, duration, status
- Expandable rows for stage breakdown and errors

### Manual Controls
- Category selector (multi-select)
- Papers per category input
- Stage skip checkboxes
- Run Pipeline button

### Pipeline Health
- Gauge chart: success/failure rate
- Alerts for recurring failures

---

## Tab 4: System Health

### Health Cards Grid

**Neo4j Connection**
- Connection status, response time (ms)
- Database size, available memory
- Test Connection button
- Active queries count

**Ollama Service**
- Service status, loaded models
- Model memory usage
- Refresh Models button
- API response time gauge

**Disk Usage**
- Circular progress: raw data, processed data, Neo4j data
- Warning thresholds: 80% (yellow), 90% (red)

**API Endpoints**
- arXiv API: availability, rate limit status

**System Resources**
- CPU usage sparkline (1 hour)
- Memory usage sparkline (1 hour)
- Network I/O sparkline

### Recent Alerts
- List of critical alerts with timestamps and severity
- Connection failures, high disk, rate limits, model unload events

---

## Tab 5: Logs

### Log Viewer
- Filtered table: timestamp, level, source, message
- Color-coded rows (red=error, yellow=warning, blue=info)
- Auto-scroll toggle
- Download Logs button
- Pagination (100 entries/page)

### Filters Panel (Sidebar)
- Log level checkboxes
- Source script dropdown
- Time range selector (1h, 6h, 24h, custom)
- Keyword search input
- Apply/Reset buttons

### Error Summary
- Total errors in time range
- Top 5 error types
- Most frequent failing scripts
- Trend line (errors over time)

### Log Files List
- Tree view of `data/logs/` directory
- File size, last modified timestamp
- Click to view specific file

### Real-time Toggle
- Switch to enable 5-second polling for new logs

---

## Configuration

### config/dashboard.yaml
```yaml
app:
  title: "arXiv GraphRAG Admin"
  port: 8051
  debug: false

refresh:
  overview: 60      # seconds
  database: 120
  pipeline: 10
  health: 30
  logs: 5           # real-time mode

thresholds:
  disk_warning: 80  # percent
  disk_critical: 90 # percent
  health_good: 95   # percent success rate
  health_warning: 80
  health_critical: 60

pagination:
  job_history: 50
  log_entries: 100
  category_papers: 20
```

---

## Implementation Notes

### Reused Components
- Neo4j connection from `config/settings.yaml`
- Category config from `config/categories.yaml`
- Log files from `data/logs/`

### New Dependencies
```bash
pip install dash dash-bootstrap-components plotly
```

### Dashboard Queries (lib/dashboard_queries.py)
- `get_paper_counts()`
- `get_citation_stats()`
- `get_entity_counts()`
- `get_embedding_coverage()`
- `get_category_stats()`
- `get_pipeline_status()`
- `get_node_relationship_counts()`

### Callback Strategy
- Use `dcc.Interval` for auto-refresh
- Server-side callbacks for expensive queries
- Client-side callbacks for UI-only updates

---

## Success Criteria

1. Dashboard loads within 3 seconds
2. All tabs display data correctly
3. Auto-refresh works without page reloads
4. Pipeline status updates in real-time
5. System health alerts trigger appropriately
6. Log filtering and search work as expected
7. Dashboard is responsive on common screen sizes (1920x1080+)