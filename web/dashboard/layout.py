"""
Dashboard layout definitions for arXiv GraphRAG Admin Dashboard.

Provides layouts for all 5 tabs: Overview, Database, Pipeline, System Health, Logs.
"""

from dash import dcc, html
import plotly.graph_objects as go


# ============ Common Styles ============

def get_card_style():
    """Get common card style."""
    return {
        "backgroundColor": "#ffffff",
        "borderRadius": "8px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.1)",
        "padding": "15px",
        "marginBottom": "15px"
    }

def get_header_style():
    """Get header style."""
    return {
        "backgroundColor": "#343a40",
        "color": "#ffffff",
        "padding": "15px 20px",
        "marginBottom": "20px"
    }

def get_metric_card_style():
    """Get metric card style."""
    return {
        "backgroundColor": "#ffffff",
        "borderRadius": "8px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.1)",
        "padding": "20px",
        "textAlign": "center"
    }


# ============ Main Layout ============

def create_app_layout(config: dict, categories: list) -> html.Div:
    """
    Create the main application layout.

    Args:
        config: Dashboard configuration dictionary.
        categories: List of arXiv categories.

    Returns:
        Dash HTML Div with complete layout.
    """
    return html.Div([
        # Header
        html.Div([
            html.H1(
                config["app"]["title"],
                style={"color": "#ffffff", "margin": "0", "fontSize": "24px"}
            ),
            html.Div(
                [
                    html.Span("● ", style={"marginRight": "5px"}),
                    html.Span("System Online", id="global-status-text")
                ],
                id="global-status-indicator",
                style={
                    "display": "inline-block",
                    "marginLeft": "15px",
                    "padding": "5px 15px",
                    "borderRadius": "20px",
                    "backgroundColor": "#28a745",
                    "color": "#ffffff"
                }
            ),
            html.Div([
                html.Div("Last updated: ", style={"color": "#adb5bd", "fontSize": "14px", "display": "inline"}),
                html.Div("--:--:--", id="last-updated", style={"color": "#ffffff", "fontSize": "14px", "fontWeight": "600", "display": "inline", "marginLeft": "10px"})
            ], style={"float": "right", "marginTop": "10px"})
        ], style=get_header_style()),

        # Tabs
        dcc.Tabs(
            id="main-tabs",
            value="tab-overview",
            children=[
                dcc.Tab(label="Overview", value="tab-overview"),
                dcc.Tab(label="Database", value="tab-database"),
                dcc.Tab(label="Pipeline", value="tab-pipeline"),
                dcc.Tab(label="System Health", value="tab-health"),
                dcc.Tab(label="Logs", value="tab-logs"),
            ],
            style={"marginBottom": "20px"}
        ),

        # Tab Content
        html.Div(id="tab-content", style={"padding": "20px"}),

        # Auto-refresh intervals
        dcc.Interval(id="interval-overview", interval=config["refresh"]["overview"] * 1000),
        dcc.Interval(id="interval-database", interval=config["refresh"]["database"] * 1000),
        dcc.Interval(id="interval-pipeline", interval=config["refresh"]["pipeline"] * 1000),
        dcc.Interval(id="interval-health", interval=config["refresh"]["health"] * 1000),
        dcc.Interval(id="interval-logs", interval=config["refresh"]["logs"] * 1000, disabled=True),
    ])


# ============ Overview Tab Layout ============

def create_overview_layout() -> html.Div:
    """Create the Overview tab layout."""
    return html.Div([
        # Key Metrics Row
        html.Div([
            html.Div([
                html.Div("Total Papers", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-total-papers", children="--", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Div(id="metric-papers-change", children="", style={"fontSize": "11px", "color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "borderTop": "4px solid #007bff"}),
            html.Div([
                html.Div("Total Citations", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-total-citations", children="--", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Small("Cross-paper references", style={"color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderTop": "4px solid #28a745"}),
            html.Div([
                html.Div("Entities", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-entities", children="--", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Div(id="entity-breakdown", children="", style={"fontSize": "11px", "color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderTop": "4px solid #ffc107"}),
            html.Div([
                html.Div("Embeddings", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-embeddings", children="--", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Div(id="embedding-progress", children="", style={"fontSize": "11px", "color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderTop": "4px solid #17a2b8"}),
            html.Div([
                html.Div("Pipeline Status", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-pipeline-status", children="Idle", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Div(id="pipeline-last-run", children="", style={"fontSize": "11px", "color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderTop": "4px solid #6c757d"}),
            html.Div([
                html.Div("System Health", style={"color": "#6c757d", "fontSize": "12px", "textTransform": "uppercase"}),
                html.H3(id="metric-system-health", children="--%", style={"margin": "5px 0", "color": "#212529", "fontSize": "28px"}),
                html.Small("Overall status", style={"color": "#6c757d"})
            ], style={**get_metric_card_style(), "width": "16.66%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderTop": "4px solid #dc3545"}),
        ], style={"marginBottom": "20px"}),

        # Charts Row
        html.Div([
            html.Div([
                html.H5("Recent Activity (30 Days)", style={"marginBottom": "15px"}),
                dcc.Graph(id="chart-activity-timeline", style={"height": "300px"})
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H5("Category Distribution", style={"marginBottom": "15px"}),
                dcc.Graph(id="chart-category-distribution", style={"height": "300px"})
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
        ], style={"marginBottom": "20px"}),

        # Quick Actions Row
        html.Div([
            html.Div([
                html.H5("Quick Actions", style={"marginBottom": "15px"}),
                html.Div([
                    html.Button("Refresh Statistics", id="btn-refresh-stats", style={"marginRight": "10px"}),
                    html.Button("View Detailed Logs", id="btn-view-logs")
                ])
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),
    ])


# ============ Database Tab Layout ============

def create_database_layout() -> html.Div:
    """Create the Database tab layout."""
    return html.Div([
        html.H3("Database Overview", style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Graph Schema", style={"marginBottom": "15px"}),
                html.Div(id="node-counts-display"),
                html.Hr(style={"margin": "20px 0"}),
                html.H5("Relationship Counts", style={"marginBottom": "15px"}),
                html.Div(id="relationship-counts-display")
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H5("Category Statistics", style={"marginBottom": "15px"}),
                html.Div(id="category-table-container")
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Entity Statistics", style={"marginBottom": "15px"}),
                dcc.Graph(id="chart-entity-counts", style={"height": "250px"}),
                html.H5("Top 10 Entities", style={"marginTop": "20px", "marginBottom": "10px"}),
                html.Div(id="top-entities-table")
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Embedding Coverage", style={"marginBottom": "15px"}),
                dcc.Graph(id="chart-embedding-coverage", style={"height": "300px"})
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H5("Citation Network Stats", style={"marginBottom": "15px"}),
                html.Div([
                    html.Strong("Max Citations: ", style={"display": "block"}),
                    html.H3(id="stat-max-citations", children="--", style={"fontSize": "24px", "marginTop": "5px"}),
                    html.Strong("Avg Citations: ", style={"display": "block", "marginTop": "15px"}),
                    html.H3(id="stat-avg-citations", children="--", style={"fontSize": "24px", "marginTop": "5px"}),
                    html.Strong("Zero Citations: ", style={"display": "block", "marginTop": "15px"}),
                    html.H3(id="stat-zero-citations", children="--", style={"fontSize": "24px", "marginTop": "5px"}),
                    html.Strong("Total Papers: ", style={"display": "block", "marginTop": "15px"}),
                    html.H3(id="stat-total-papers", children="--", style={"fontSize": "24px", "marginTop": "5px"}),
                ])
            ], style={**get_card_style(), "width": "49%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
        ], style={"marginBottom": "20px"}),
    ])


# ============ Pipeline Tab Layout ============

def create_pipeline_layout(categories: list) -> html.Div:
    """Create the Pipeline tab layout."""
    return html.Div([
        html.H3("Pipeline Status", style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Pipeline Visualization", style={"marginBottom": "15px"}),
                html.Div(id="pipeline-steps-display")
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Current Job", style={"marginBottom": "15px"}),
                html.Div(id="current-job-display", children="No active job")
            ], style={**get_card_style(), "width": "66%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H5("Pipeline Health", style={"marginBottom": "15px"}),
                dcc.Graph(id="gauge-pipeline-health", style={"height": "150px"})
            ], style={**get_card_style(), "width": "32%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Manual Pipeline Run", style={"marginBottom": "15px"}),
                html.Div("Use scripts/13_update_papers.py to run the pipeline from command line.")
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Job History", style={"marginBottom": "15px"}),
                html.Div(id="job-history-table")
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),
    ])


# ============ System Health Tab Layout ============

def create_system_health_layout() -> html.Div:
    """Create the System Health tab layout."""
    return html.Div([
        html.H3("System Health", style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Neo4j Connection", style={"marginBottom": "10px"}),
                html.Div([
                    html.Span("Status: ", style={"color": "#6c757d"}),
                    html.Span(id="health-neo4j-status", children="--", style={"fontWeight": "600"}),
                ]),
                html.Div([
                    html.Span("Response Time: ", style={"color": "#6c757d", "display": "inline-block"}),
                    html.Span(id="health-neo4j-time", children="--", style={"display": "inline-block", "marginLeft": "10px"}),
                ], style={"marginTop": "10px"}),
                html.Div([
                    html.Span("Database Size: ", style={"color": "#6c757d", "display": "inline-block"}),
                    html.Span(id="health-neo4j-size", children="--", style={"display": "inline-block", "marginLeft": "10px"}),
                ], style={"marginTop": "10px"}),
            ], style={**get_card_style(), "width": "24%", "display": "inline-block", "verticalAlign": "top", "borderLeft": "4px solid #6c757d"}),
            html.Div([
                html.H5("Ollama Service", style={"marginBottom": "10px"}),
                html.Div([
                    html.Span("Status: ", style={"color": "#6c757d"}),
                    html.Span(id="health-ollama-status", children="--", style={"fontWeight": "600"}),
                ]),
                html.Div([
                    html.Span("Loaded Models: ", style={"color": "#6c757d", "display": "inline-block"}),
                    html.Span(id="health-ollama-models", children="--", style={"display": "inline-block", "marginLeft": "10px"}),
                ], style={"marginTop": "10px"}),
            ], style={**get_card_style(), "width": "24%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderLeft": "4px solid #6c757d"}),
            html.Div([
                html.H5("Disk Usage", style={"marginBottom": "10px"}),
                dcc.Graph(id="chart-disk-usage", style={"height": "150px"})
            ], style={**get_card_style(), "width": "24%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderLeft": "4px solid #6c757d"}),
            html.Div([
                html.H5("System Resources (Last Hour)", style={"marginBottom": "10px"}),
                html.Div([
                    html.H6("CPU Usage", style={"textAlign": "center", "fontSize": "12px"}),
                    dcc.Graph(id="sparkline-cpu", style={"height": "100px"}, config={"displayModeBar": False})
                ], style={"marginBottom": "15px"}),
                html.Div([
                    html.H6("Memory Usage", style={"textAlign": "center", "fontSize": "12px"}),
                    dcc.Graph(id="sparkline-memory", style={"height": "100px"}, config={"displayModeBar": False})
                ], style={"marginBottom": "15px"}),
                html.Div([
                    html.H6("Network I/O", style={"textAlign": "center", "fontSize": "12px"}),
                    dcc.Graph(id="sparkline-network", style={"height": "100px"}, config={"displayModeBar": False})
                ]),
            ], style={**get_card_style(), "width": "24%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "1%", "borderLeft": "4px solid #6c757d"}),
        ], style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Recent Alerts", style={"marginBottom": "15px"}),
                html.Div(id="alerts-container", children="No recent alerts")
            ], style=get_card_style()),
        ], style={"marginBottom": "20px"}),
    ])


# ============ Logs Tab Layout ============

def create_logs_layout() -> html.Div:
    """Create the Logs tab layout."""
    return html.Div([
        html.H3("Log Viewer", style={"marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.H5("Filters", style={"marginBottom": "15px"}),
                html.Div([
                    html.Label("Log Level: ", style={"display": "block", "marginBottom": "5px"}),
                    html.Div([
                        html.Label(style={"display": "inline-block", "marginRight": "10px"}),
                        html.Input(type="checkbox", id="checklog-error", style={"display": "inline-block"}),
                        " ERROR ",
                        html.Label(style={"display": "inline-block", "marginRight": "10px", "marginLeft": "10px"}),
                        html.Input(type="checkbox", id="checklog-warning", style={"display": "inline-block"}),
                        " WARNING ",
                        html.Label(style={"display": "inline-block", "marginRight": "10px", "marginLeft": "10px"}),
                        html.Input(type="checkbox", id="checklog-info", style={"display": "inline-block"}),
                        " INFO ",
                    ]),
                ]),
                html.Hr(),
                html.Div([
                    html.Button("Apply Filters", id="btn-apply-log-filters", style={"marginRight": "10px"}),
                    html.Button("Refresh Logs", id="btn-refresh-logs"),
                ]),
            ], style={**get_card_style(), "width": "20%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H5("Log Entries", style={"marginBottom": "15px"}),
                html.Div([
                    html.Label(style={"display": "inline-block", "marginRight": "10px"}),
                    html.Input(type="checkbox", id="checklog-autoscroll"),
                    " Auto-scroll ",
                    html.Label(style={"display": "inline-block", "marginRight": "10px", "marginLeft": "20px"}),
                    html.Input(type="checkbox", id="checklog-realtime"),
                    " Real-time (5s) ",
                ], style={"marginBottom": "15px"}),
                html.Div(
                    id="log-entries-container",
                    style={
                        "maxHeight": "500px",
                        "overflowY": "auto",
                        "fontFamily": "monospace",
                        "fontSize": "12px",
                        "backgroundColor": "#f8f9fa",
                        "padding": "15px",
                        "borderRadius": "4px"
                    }
                ),
            ], style={**get_card_style(), "width": "55%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
            html.Div([
                html.H5("Error Summary", style={"marginBottom": "15px"}),
                html.Div(id="error-summary-container"),
                html.Hr(style={"margin": "20px 0"}),
                html.H5("Log Files", style={"marginBottom": "10px"}),
                html.Div(id="log-files-list", style={"maxHeight": "250px", "overflowY": "auto"})
            ], style={**get_card_style(), "width": "20%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "2%"}),
        ], style={"marginBottom": "20px"}),
    ])


# ============ Utility Functions ============

def create_pipeline_step_display(steps: list) -> html.Div:
    """
    Create a visual display of pipeline steps.

    Args:
        steps: List of step dicts with 'name', 'status', 'count', 'timestamp'.

    Returns:
        HTML Div with step visualization.
    """
    step_elements = []
    for i, step in enumerate(steps):
        status_color = {
            "completed": "#28a745",
            "running": "#007bff",
            "pending": "#6c757d",
            "failed": "#dc3545"
        }.get(step["status"], "#6c757d")

        step_elements.append(
            html.Div([
                html.Strong(step["name"]),
                html.Br(),
                html.Small(f"Status: {step['status']}", style={"color": status_color}),
                html.Br(),
                html.Small(f"Count: {step.get('count', '--')} papers")
            ], className="p-2 mb-2", style={
                "backgroundColor": "#f8f9fa" if step["status"] != "completed" else "#d4edda",
                "borderLeft": f"4px solid {status_color}",
                "borderRadius": "4px"
            })
        )

        if i < len(steps) - 1:
            step_elements.append(html.Div("↓", className="text-center text-muted my-1"))

    return html.Div(step_elements)


def create_empty_graph(message: str = "No data available") -> go.Figure:
    """
    Create an empty placeholder graph.

    Args:
        message: Message to display.

    Returns:
        Plotly Figure object.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color="#6c757d")
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False),
        margin=dict(l=0, r=0, t=0, b=0)
    )
    return fig