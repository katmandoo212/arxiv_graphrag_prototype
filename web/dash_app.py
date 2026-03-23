"""
arXiv GraphRAG Admin Dashboard

A Plotly Dash-based dashboard for system administrators to monitor and manage
the arXiv GraphRAG system.

Features:
- Database statistics and graph schema overview
- Pipeline monitoring and manual controls
- System health indicators (Neo4j, Ollama, disk usage)
- Centralized log viewing with filters

Usage:
    python web/dash_app.py

Then open http://localhost:8051 in your browser.
"""

import os
import sys
import logging
import yaml
from datetime import datetime
import dash
import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table
import plotly.graph_objects as go
import psutil

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.dashboard_queries import DashboardQueries
from web.dashboard.layout import (
    create_app_layout,
    create_overview_layout,
    create_database_layout,
    create_pipeline_layout,
    create_system_health_layout,
    create_logs_layout,
    create_pipeline_step_display,
    create_empty_graph
)


# ============ Configuration ============

def load_config() -> dict:
    """Load dashboard configuration from YAML file."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "dashboard.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_categories() -> list:
    """Load arXiv categories configuration."""
    categories_path = os.path.join(os.path.dirname(__file__), "..", "config", "categories.yaml")
    with open(categories_path, "r") as f:
        config = yaml.safe_load(f)
        return list(config.get("arxiv_categories", {}).keys())


# ============ Initialize App ============

config = load_config()
categories = load_categories()

app = dash.Dash(
    __name__,
    title=config["app"]["title"],
    suppress_callback_exceptions=True
)

app.layout = create_app_layout(config, categories)


# ============ Query Handler ============

# Global query handler instance
queries = DashboardQueries()


# ============ Tab Navigation Callback ============

@app.callback(
    dash.Output("tab-content", "children"),
    dash.Input("main-tabs", "value")
)
def render_tab_content(active_tab):
    """Render the appropriate tab content based on active tab."""
    if active_tab == "tab-overview":
        return create_overview_layout()
    elif active_tab == "tab-database":
        return create_database_layout()
    elif active_tab == "tab-pipeline":
        return create_pipeline_layout(categories)
    elif active_tab == "tab-health":
        return create_system_health_layout()
    elif active_tab == "tab-logs":
        return create_logs_layout()
    return html.Div("Tab not found")


# ============ Overview Tab Callbacks ============

@app.callback(
    [
        dash.Output("metric-total-papers", "children"),
        dash.Output("metric-papers-change", "children"),
        dash.Output("entity-breakdown", "children"),
        dash.Output("chart-activity-timeline", "figure"),
        dash.Output("chart-category-distribution", "figure"),
    ],
    [dash.Input("interval-overview", "n_intervals")]
)
def update_overview_metrics(n):
    """Update overview tab metrics and charts."""
    try:
        # Get paper counts
        paper_counts_result = queries.get_paper_counts()
        paper_counts = paper_counts_result.get("data", {})
        if not paper_counts_result.get("success", False):
            logging.warning(f"get_paper_counts error: {paper_counts_result.get('error')}")
        total = paper_counts.get("total", 0)

        # Get entity counts
        entity_counts_result = queries.get_entity_counts()
        entity_counts = entity_counts_result.get("data", {})
        if not entity_counts_result.get("success", False):
            logging.warning(f"get_entity_counts error: {entity_counts_result.get('error')}")
        entities_total = entity_counts.get("total", 0)
        entity_text = f"Methods: {entity_counts.get('methods', 0)} | Datasets: {entity_counts.get('datasets', 0)} | Concepts: {entity_counts.get('concepts', 0)}"

        # Get recent activity
        activity_result = queries.get_recent_activity(days=30)
        activity_data = activity_result.get("data", [])
        if not activity_result.get("success", False):
            logging.warning(f"get_recent_activity error: {activity_result.get('error')}")

        # Activity timeline chart
        if activity_data:
            dates = [row["date"] for row in activity_data]
            counts = [row["count"] for row in activity_data]
            fig_activity = go.Figure()
            fig_activity.add_trace(go.Scatter(
                x=dates, y=counts,
                mode="lines+markers",
                name="Papers Added",
                line=dict(color="#007bff", width=2),
                marker=dict(size=6)
            ))
            fig_activity.update_layout(
                title="Papers Added (Last 30 Days)",
                xaxis_title="Date",
                yaxis_title="Count",
                margin=dict(l=0, r=0, t=30, b=0),
                height=250
            )
        else:
            fig_activity = create_empty_graph("No activity data")

        # Category distribution chart
        category_data = paper_counts.get("by_category", [])
        if category_data:
            fig_category = go.Figure(data=[go.Pie(
                labels=[row["category"] for row in category_data],
                values=[row["count"] for row in category_data],
                hole=0.4
            )])
            fig_category.update_layout(
                title="Papers by Category",
                margin=dict(l=0, r=0, t=30, b=0),
                height=250,
                showlegend=True
            )
        else:
            fig_category = create_empty_graph("No category data")

        return str(total), "", entity_text, fig_activity, fig_category

    except Exception as e:
        logging.error(f"update_overview_metrics error: {str(e)}")
        return "--", "--", "--", create_empty_graph(f"Error: {str(e)}"), create_empty_graph(f"Error: {str(e)}")


@app.callback(
    [
        dash.Output("metric-total-citations", "children"),
        dash.Output("metric-entities", "children"),
        dash.Output("metric-embeddings", "children"),
        dash.Output("embedding-progress", "children"),
    ],
    [dash.Input("interval-overview", "n_intervals")]
)
def update_overview_secondary_metrics(n):
    """Update secondary overview metrics."""
    try:
        # Get citation stats
        citation_stats_result = queries.get_citation_stats()
        citation_stats = citation_stats_result.get("data", {})
        if not citation_stats_result.get("success", False):
            logging.warning(f"get_citation_stats error: {citation_stats_result.get('error')}")
        total_citations = citation_stats.get("total", 0)

        # Get entity counts
        entity_counts_result = queries.get_entity_counts()
        entity_counts = entity_counts_result.get("data", {})
        if not entity_counts_result.get("success", False):
            logging.warning(f"get_entity_counts error: {entity_counts_result.get('error')}")
        entities_total = entity_counts.get("total", 0)

        # Get embedding coverage
        embedding_result = queries.get_embedding_coverage()
        embedding_data = embedding_result.get("data", {})
        if not embedding_result.get("success", False):
            logging.warning(f"get_embedding_coverage error: {embedding_result.get('error')}")
        total_papers = embedding_data.get("total", 0)
        papers_with_embeddings = total_papers - embedding_data.get("none", 0)
        if total_papers > 0:
            progress = round((papers_with_embeddings / total_papers) * 100, 1)
        else:
            progress = 0

        return (
            str(total_citations),
            str(entities_total),
            str(papers_with_embeddings),
            f"{progress}% complete"
        )
    except Exception as e:
        logging.error(f"update_overview_secondary_metrics error: {str(e)}")
        return "--", "--", "--", "Error"


# ============ Database Tab Callbacks ============

@app.callback(
    [
        dash.Output("node-counts-display", "children"),
        dash.Output("relationship-counts-display", "children"),
    ],
    [dash.Input("interval-database", "n_intervals")]
)
def update_database_schema(n):
    """Update graph schema overview."""
    try:
        schema_result = queries.get_node_relationship_counts()
        schema_data = schema_result.get("data", {})
        if not schema_result.get("success", False):
            logging.warning(f"get_node_relationship_counts error: {schema_result.get('error')}")

        # Node counts display
        node_rows = []
        for node in schema_data.get("nodes", []):
            node_rows.append(html.Tr([
                html.Td(node["label"]),
                html.Td(str(node["count"]), style={"textAlign": "right"})
            ]))

        nodes_display = html.Table([
            html.Thead([html.Tr([html.Th("Node Type"), html.Th("Count", style={"textAlign": "right"})])]),
            html.Tbody(node_rows)
        ], className="table table-sm")

        # Relationship counts display
        rel_rows = []
        for rel in schema_data.get("relationships", []):
            rel_rows.append(html.Tr([
                html.Td(rel["type"]),
                html.Td(str(rel["count"]), style={"textAlign": "right"})
            ]))

        rels_display = html.Table([
            html.Thead([html.Tr([html.Th("Relationship Type"), html.Th("Count", style={"textAlign": "right"})])]),
            html.Tbody(rel_rows)
        ], className="table table-sm")

        return nodes_display, rels_display

    except Exception as e:
        logging.error(f"update_database_schema error: {str(e)}")
        return html.Div(f"Error: {str(e)}"), html.Div(f"Error: {str(e)}")


@app.callback(
    [
        dash.Output("stat-max-citations", "children"),
        dash.Output("stat-avg-citations", "children"),
        dash.Output("stat-zero-citations", "children"),
        dash.Output("stat-total-papers", "children"),
    ],
    [dash.Input("interval-database", "n_intervals")]
)
def update_citation_stats(n):
    """Update citation network statistics."""
    try:
        citation_result = queries.get_citation_stats()
        citation_stats = citation_result.get("data", {})
        paper_result = queries.get_paper_counts()
        paper_counts = paper_result.get("data", {})

        return (
            str(citation_stats.get("max", 0)),
            str(citation_stats.get("avg", 0)),
            str(citation_stats.get("zero_citations", 0)),
            str(paper_counts.get("total", 0))
        )
    except Exception as e:
        logging.error(f"update_citation_stats error: {str(e)}")
        return "--", "--", "--", "--"


@app.callback(
    dash.Output("chart-entity-counts", "figure"),
    [dash.Input("interval-database", "n_intervals")]
)
def update_entity_chart(n):
    """Update entity counts chart."""
    try:
        entity_result = queries.get_entity_counts()
        entity_counts = entity_result.get("data", {})

        entity_types = ["methods", "datasets", "metrics", "concepts", "tools"]
        counts = [entity_counts.get(t, 0) for t in entity_types]

        fig = go.Figure(data=[go.Bar(
            x=entity_types,
            y=counts,
            marker=dict(color="#007bff")
        )])
        fig.update_layout(
            title="Entity Counts by Type",
            xaxis_title="Entity Type",
            yaxis_title="Count",
            margin=dict(l=0, r=0, t=30, b=0),
            height=200
        )
        return fig
    except Exception as e:
        return create_empty_graph(f"Error: {str(e)}")


@app.callback(
    dash.Output("top-entities-table", "children"),
    [dash.Input("interval-database", "n_intervals")]
)
def update_top_entities(n):
    """Update top entities table."""
    try:
        entities_result = queries.get_top_entities(limit=10)
        top_entities = entities_result.get("data", [])
        if not entities_result.get("success", False):
            logging.warning(f"get_top_entities error: {entities_result.get('error')}")

        rows = []
        for entity in top_entities:
            rows.append(html.Tr([
                html.Td(entity["name"]),
                html.Td(entity["type"]),
                html.Td(str(entity["paper_count"]))
            ]))

        return html.Table([
            html.Thead([html.Tr([html.Th("Entity"), html.Th("Type"), html.Th("Papers")])]),
            html.Tbody(rows)
        ], className="table table-sm")
    except Exception as e:
        logging.error(f"update_top_entities error: {str(e)}")
        return html.Div(f"Error: {str(e)}")


@app.callback(
    dash.Output("chart-embedding-coverage", "figure"),
    [dash.Input("interval-database", "n_intervals")]
)
def update_embedding_coverage_chart(n):
    """Update embedding coverage chart."""
    try:
        embedding_result = queries.get_embedding_coverage()
        embedding_data = embedding_result.get("data", {})
        if not embedding_result.get("success", False):
            logging.warning(f"get_embedding_coverage error: {embedding_result.get('error')}")

        fig = go.Figure(data=[go.Bar(
            x=["All Models", "Partial", "None"],
            y=[embedding_data.get("all_models", 0),
               embedding_data.get("partial", 0),
               embedding_data.get("none", 0)],
            marker=dict(color=["#28a745", "#ffc107", "#dc3545"])
        )])
        fig.update_layout(
            title="Embedding Coverage",
            yaxis_title="Number of Papers",
            margin=dict(l=0, r=0, t=30, b=0),
            height=250
        )
        return fig
    except Exception as e:
        logging.error(f"update_embedding_coverage_chart error: {str(e)}")
        return create_empty_graph(f"Error: {str(e)}")


@app.callback(
    dash.Output("category-table-container", "children"),
    [dash.Input("interval-database", "n_intervals")]
)
def update_category_table(n):
    """Update category breakdown table."""
    try:
        category_result = queries.get_category_stats()
        category_stats = category_result.get("data", [])
        if not category_result.get("success", False):
            logging.warning(f"get_category_stats error: {category_result.get('error')}")

        rows = []
        for cat in category_stats:
            influential = cat.get("most_influential", {})
            rows.append(html.Tr([
                html.Td(cat["category"]),
                html.Td(str(cat["paper_count"])),
                html.Td(str(cat["avg_citations"])),
                html.Td(influential.get("title", "--")[:50])
            ]))

        return html.Table([
            html.Thead([html.Tr([
                html.Th("Category"),
                html.Th("Papers"),
                html.Th("Avg Citations"),
                html.Th("Most Influential")
            ])]),
            html.Tbody(rows)
        ], className="table table-sm")
    except Exception as e:
        logging.error(f"update_category_table error: {str(e)}")
        return html.Div(f"Error: {str(e)}")


# ============ Pipeline Tab Callbacks ============

@app.callback(
    [
        dash.Output("pipeline-steps-display", "children"),
        dash.Output("current-job-display", "children"),
        dash.Output("job-history-table", "children"),
    ],
    [dash.Input("interval-pipeline", "n_intervals")]
)
def update_pipeline_status(n):
    """Update pipeline status display."""
    try:
        pipeline_result = queries.get_pipeline_status()
        pipeline_data = pipeline_result.get("data", {})
        if not pipeline_result.get("success", False):
            logging.warning(f"get_pipeline_status error: {pipeline_result.get('error')}")

        # Pipeline steps display
        steps = [
            {"name": "Fetch Metadata", "status": "completed", "count": 0, "timestamp": ""},
            {"name": "Download PDFs", "status": "completed", "count": 0, "timestamp": ""},
            {"name": "Extract Text", "status": "completed", "count": 0, "timestamp": ""},
            {"name": "Chunk Papers", "status": "pending", "count": 0, "timestamp": ""},
            {"name": "Import to Neo4j", "status": "pending", "count": 0, "timestamp": ""},
            {"name": "Extract Entities", "status": "pending", "count": 0, "timestamp": ""},
            {"name": "Build Citations", "status": "pending", "count": 0, "timestamp": ""},
            {"name": "Generate Embeddings", "status": "pending", "count": 0, "timestamp": ""},
        ]

        steps_display = create_pipeline_step_display(steps)

        # Current job display
        active_jobs = pipeline_data.get("active_jobs", [])
        if active_jobs:
            current_job = active_jobs[0]
            current_display = html.Div([
                html.Strong(f"Job {current_job['job_id']}"),
                html.Br(),
                html.Small(f"Stage: {current_job.get('stage', 'unknown')}"),
                html.Br(),
                html.Small(f"Processed: {current_job.get('processed', 0)} papers"),
            ])
        else:
            current_display = html.Div("No active job", className="text-muted")

        # Job history table
        history = pipeline_data.get("job_history", [])
        history_rows = []
        for job in history[:50]:
            status_badge = dbc.Badge(
                job["status"].title(),
                color="success" if job["status"] == "completed" else "danger"
            )
            history_rows.append(html.Tr([
                html.Td(job["job_id"]),
                html.Td(str(job.get("categories", []))),
                html.Td(str(job["total_papers"])),
                html.Td(status_badge),
                html.Td(str(job.get("duration", "--")))
            ]))

        history_table = html.Table([
            html.Thead([html.Tr([
                html.Th("Job ID"),
                html.Th("Categories"),
                html.Th("Papers"),
                html.Th("Status"),
                html.Th("Duration")
            ])]),
            html.Tbody(history_rows)
        ], className="table table-sm")

        return steps_display, current_display, history_table

    except Exception as e:
        logging.error(f"update_pipeline_status error: {str(e)}")
        return (
            html.Div(f"Error: {str(e)}"),
            html.Div(f"Error: {str(e)}"),
            html.Div(f"Error: {str(e)}")
        )


@app.callback(
    dash.Output("gauge-pipeline-health", "figure"),
    [dash.Input("interval-pipeline", "n_intervals")]
)
def update_pipeline_health_gauge(n):
    """Update pipeline health gauge."""
    try:
        health_result = queries.get_pipeline_health()
        health_data = health_result.get("data", {})
        if not health_result.get("success", False):
            logging.warning(f"get_pipeline_health error: {health_result.get('error')}")
        success_rate = health_data.get("success_rate", 100)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=success_rate,
            title={"text": "Success Rate (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#28a745" if success_rate >= 80 else "#ffc107" if success_rate >= 60 else "#dc3545"},
                "steps": [
                    {"range": [0, 60], "color": "#dc3545"},
                    {"range": [60, 80], "color": "#ffc107"},
                    {"range": [80, 100], "color": "#28a745"},
                ],
            }
        ))
        fig.update_layout(height=200, margin=dict(l=0, r=0, t=30, b=0))
        return fig
    except Exception as e:
        return create_empty_graph(f"Error: {str(e)}")


# ============ System Health Tab Callbacks ============

@app.callback(
    [
        dash.Output("health-neo4j-status", "children"),
        dash.Output("health-neo4j-time", "children"),
        dash.Output("health-neo4j-size", "children"),
    ],
    [dash.Input("interval-health", "n_intervals")]
)
def update_neo4j_health(n):
    """Update Neo4j health status."""
    try:
        result = queries.test_neo4j_connection()

        if result["connected"]:
            status = "Connected"
            response_time = f"{result['response_time_ms']} ms"
            db_info = result.get("database_info", [])
            size_str = "Unknown"
            for info in db_info:
                if info["name"] == "storeSize":
                    size_str = info["value"]

            card_style = {"borderLeft": "4px solid #28a745"}
        else:
            status = "Disconnected"
            response_time = "--"
            size_str = "--"
            card_style = {"borderLeft": "4px solid #dc3545"}

        return status, response_time, size_str

    except Exception as e:
        return "Error", "--", "--"


@app.callback(
    [
        dash.Output("health-ollama-status", "children"),
        dash.Output("health-ollama-models", "children"),
    ],
    [dash.Input("interval-health", "n_intervals")]
)
def update_ollama_health(n):
    """Update Ollama service health."""
    try:
        # Placeholder for Ollama health check
        # In production, this would call Ollama API
        status = "Connected"
        models = "3 models loaded"
        return status, models

    except Exception as e:
        return "Error", "--"


@app.callback(
    dash.Output("chart-disk-usage", "figure"),
    [dash.Input("interval-health", "n_intervals")]
)
def update_disk_usage(n):
    """Update disk usage chart."""
    try:
        # Get disk usage for current drive
        disk = psutil.disk_usage("/")
        used_percent = disk.percent

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=used_percent,
            title={"text": "Disk Usage (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {
                    "color": "#28a745" if used_percent < 80 else "#ffc107" if used_percent < 90 else "#dc3545"
                },
            }
        ))
        fig.update_layout(height=180, margin=dict(l=0, r=0, t=30, b=0))
        return fig
    except Exception as e:
        return create_empty_graph(f"Error: {str(e)}")


@app.callback(
    [
        dash.Output("sparkline-cpu", "figure"),
        dash.Output("sparkline-memory", "figure"),
        dash.Output("sparkline-network", "figure"),
    ],
    [dash.Input("interval-health", "n_intervals")]
)
def update_system_resources(n):
    """Update system resource sparklines."""
    try:
        cpu_percent = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory()
        net = psutil.net_io_counters()

        # CPU sparkline
        cpu_fig = go.Figure()
        cpu_fig.add_trace(go.Scatter(
            y=[cpu_percent],
            mode="lines+markers",
            line=dict(color="#007bff", width=2),
            marker=dict(size=6)
        ))
        cpu_fig.update_layout(
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(range=[0, 100], showgrid=True, gridcolor="#e9ecef"),
            margin=dict(l=0, r=0, t=0, b=0),
            height=80
        )

        # Memory sparkline
        mem_fig = go.Figure()
        mem_fig.add_trace(go.Scatter(
            y=[mem.percent],
            mode="lines+markers",
            line=dict(color="#28a745", width=2),
            marker=dict(size=6)
        ))
        mem_fig.update_layout(
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(range=[0, 100], showgrid=True, gridcolor="#e9ecef"),
            margin=dict(l=0, r=0, t=0, b=0),
            height=80
        )

        # Network sparkline
        net_fig = go.Figure()
        net_fig.add_trace(go.Scatter(
            y=[net.bytes_sent / 1024 / 1024],
            mode="lines+markers",
            line=dict(color="#17a2b8", width=2),
            marker=dict(size=6)
        ))
        net_fig.update_layout(
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(showgrid=False, showticklabels=False),
            margin=dict(l=0, r=0, t=0, b=0),
            height=80
        )

        return cpu_fig, mem_fig, net_fig

    except Exception as e:
        empty = create_empty_graph()
        return empty, empty, empty


@app.callback(
    [
        dash.Output("health-arxiv-status", "children"),
        dash.Output("health-arxiv-limit", "children"),
        dash.Output("card-api", "style"),
    ],
    [dash.Input("interval-health", "n_intervals")]
)
def update_api_health(n):
    """Update API endpoint health."""
    try:
        # Placeholder for API health check
        status = "Available"
        limit_str = "OK"
        card_style = {"borderLeft": "4px solid #28a745"}

        return status, limit_str, card_style

    except Exception as e:
        return "Error", "--", {"borderLeft": "4px solid #dc3545"}


# ============ Logs Tab Callbacks ============

@app.callback(
    dash.Output("interval-logs", "disabled"),
    dash.Input("checklog-realtime", "value")
)
def toggle_log_refresh(realtime_value):
    """Enable/disable real-time log refresh."""
    return "realtime" not in realtime_value


@app.callback(
    [
        dash.Output("log-entries-container", "children"),
        dash.Output("error-summary-container", "children"),
        dash.Output("log-files-list", "children"),
    ],
    [dash.Input("interval-logs", "n_intervals"),
     dash.Input("btn-apply-log-filters", "n_clicks"),
     dash.Input("btn-refresh-logs", "n_clicks")],
    prevent_initial_call=False
)
def update_log_viewer(n, apply_clicks, refresh_clicks):
    """Update log viewer with filtered entries."""
    try:
        log_dir = os.path.join(os.path.dirname(__file__), "..", "data", "logs")

        if not os.path.exists(log_dir):
            return html.Div("No logs directory"), html.Div("No logs"), html.Div("No logs")

        # Get list of log files
        log_files = []
        for f in os.listdir(log_dir):
            if f.endswith(".log"):
                file_path = os.path.join(log_dir, f)
                stat = os.stat(file_path)
                log_files.append({
                    "name": f,
                    "size": round(stat.st_size / 1024, 1),  # KB
                    "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                })

        # Sort by modification time
        log_files.sort(key=lambda x: x["modified"], reverse=True)

        # Build log files list
        files_rows = []
        for lf in log_files[:20]:  # Show top 20
            files_rows.append(html.Tr([
                html.Td(lf["name"]),
                html.Td(f"{lf['size']} KB"),
                html.Td(lf["modified"])
            ]))

        files_list = html.Table([
            html.Thead([html.Tr([html.Th("File"), html.Th("Size"), html.Th("Modified")])]),
            html.Tbody(files_rows)
        ], className="table table-sm")

        # Read sample log entries from most recent file
        if log_files:
            latest_file = os.path.join(log_dir, log_files[0]["name"])
            try:
                with open(latest_file, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()[-100:]  # Last 100 lines
            except (IOError, OSError, UnicodeDecodeError) as e:
                logging.warning(f"Could not read log file {latest_file}: {e}")
                lines = []
        else:
            lines = []

        # Parse and display log entries
        log_entries = []
        error_count = 0
        warning_count = 0

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Simple log parsing (customize based on your log format)
            level = "INFO"
            row_class = "border-start border-info"

            if "ERROR" in line.upper():
                level = "ERROR"
                row_class = "border-start border-danger bg-light"
                error_count += 1
            elif "WARNING" in line.upper():
                level = "WARNING"
                row_class = "border-start border-warning bg-light"
                warning_count += 1

            log_entries.append(
                html.Div(line, className=f"p-1 mb-1 {row_class}", style={"fontFamily": "monospace", "fontSize": "11px"})
            )

        # Error summary
        error_summary = html.Div([
            html.Strong(f"Errors: {error_count}"),
            html.Br(),
            html.Strong(f"Warnings: {warning_count}")
        ])

        return (
            html.Div(log_entries, id="log-entries-scroll"),
            error_summary,
            files_list
        )

    except Exception as e:
        return (
            html.Div(f"Error: {str(e)}"),
            html.Div(f"Error: {str(e)}"),
            html.Div(f"Error: {str(e)}")
        )


# ============ Cross-tab Callbacks ============

@app.callback(
    dash.Output("last-updated", "children"),
    [dash.Input("interval-overview", "n_intervals"),
     dash.Input("interval-database", "n_intervals"),
     dash.Input("interval-pipeline", "n_intervals"),
     dash.Input("interval-health", "n_intervals")]
)
def update_last_updated(*args):
    """Update the last updated timestamp."""
    return datetime.now().strftime("%H:%M:%S")


@app.callback(
    [
        dash.Output("metric-pipeline-status", "children"),
        dash.Output("pipeline-last-run", "children"),
    ],
    [dash.Input("interval-pipeline", "n_intervals")]
)
def update_pipeline_status_overview(n):
    """Update pipeline status in overview tab."""
    try:
        pipeline_data = queries.get_pipeline_status()
        active_jobs = pipeline_data.get("active_jobs", [])

        if active_jobs:
            status = "Running"
            last_run = "In progress"
        else:
            status = "Idle"
            history = pipeline_data.get("job_history", [])
            if history:
                last_run = f"Last completed: {history[0].get('completed_at', '--')}"
            else:
                last_run = "No runs yet"

        return status, last_run
    except Exception as e:
        return "Error", "--"


@app.callback(
    dash.Output("metric-system-health", "children"),
    [dash.Input("interval-health", "n_intervals")]
)
def update_system_health_overview(n):
    """Update system health in overview tab."""
    try:
        neo4j_result = queries.test_neo4j_connection()

        if neo4j_result["connected"]:
            health_percent = 100
        else:
            health_percent = 0

        return f"{health_percent}%"
    except Exception as e:
        return "--%"


# ============ Main ============

if __name__ == "__main__":
    print(f"Starting {config['app']['title']}...")
    print(f"Open http://localhost:{config['app']['port']} in your browser")

    try:
        app.run(
            host="0.0.0.0",
            port=config["app"]["port"],
            debug=config["app"]["debug"]
        )
    finally:
        queries.close()