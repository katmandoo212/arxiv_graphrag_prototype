"""
Dashboard CSS styles for arXiv GraphRAG Admin Dashboard.

Provides styling for tabs, metric cards, charts, and health indicators.
"""

def get_dashboard_styles() -> dict:
    """
    Get CSS styles for the dashboard.

    Returns:
        Dictionary of CSS style definitions.
    """
    return {
        "": {
            "font-family": "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
            "background-color": "#f8f9fa",
        },
        "header": {
            "background-color": "#1a1a2e",
            "color": "#ffffff",
            "padding": "15px 20px",
            "border-bottom": "3px solid #16213e",
        },
        "title": {
            "color": "#ffffff",
            "margin": "0",
            "font-size": "24px",
            "font-weight": "600",
        },
        "status-badge": {
            "display": "inline-block",
            "padding": "5px 15px",
            "border-radius": "20px",
            "font-size": "12px",
            "font-weight": "600",
        },
        "status-success": {
            "background-color": "#28a745",
        },
        "status-warning": {
            "background-color": "#ffc107",
            "color": "#212529",
        },
        "status-error": {
            "background-color": "#dc3545",
        },
        "metric-card": {
            "background-color": "#ffffff",
            "border-radius": "10px",
            "box-shadow": "0 2px 4px rgba(0,0,0,0.1)",
            "padding": "20px",
            "transition": "transform 0.2s, box-shadow 0.2s",
        },
        "metric-card-hover": {
            "transform": "translateY(-5px)",
            "box-shadow": "0 4px 8px rgba(0,0,0,0.15)",
        },
        "metric-value": {
            "font-size": "32px",
            "font-weight": "700",
            "color": "#1a1a2e",
            "margin": "10px 0",
        },
        "metric-label": {
            "font-size": "14px",
            "color": "#6c757d",
            "text-transform": "uppercase",
            "letter-spacing": "0.5px",
        },
        "metric-change": {
            "font-size": "12px",
            "margin-top": "5px",
        },
        "metric-change-positive": {
            "color": "#28a745",
        },
        "metric-change-negative": {
            "color": "#dc3545",
        },
        "chart-container": {
            "background-color": "#ffffff",
            "border-radius": "10px",
            "box-shadow": "0 2px 4px rgba(0,0,0,0.1)",
            "padding": "20px",
            "margin-bottom": "20px",
        },
        "chart-title": {
            "font-size": "18px",
            "font-weight": "600",
            "color": "#1a1a2e",
            "margin-bottom": "15px",
        },
        "tab-container": {
            "padding": "20px",
        },
        "health-card": {
            "background-color": "#ffffff",
            "border-radius": "10px",
            "padding": "20px",
            "box-shadow": "0 2px 4px rgba(0,0,0,0.1)",
            "border-left": "4px solid",
        },
        "health-good": {
            "border-left-color": "#28a745",
        },
        "health-warning": {
            "border-left-color": "#ffc107",
        },
        "health-critical": {
            "border-left-color": "#dc3545",
        },
        "health-label": {
            "font-size": "14px",
            "color": "#6c757d",
            "margin-bottom": "5px",
        },
        "health-value": {
            "font-size": "20px",
            "font-weight": "600",
            "color": "#1a1a2e",
        },
        "log-table": {
            "background-color": "#ffffff",
            "border-radius": "10px",
            "overflow": "hidden",
        },
        "log-entry-error": {
            "background-color": "#fff5f5",
            "border-left": "3px solid #dc3545",
        },
        "log-entry-warning": {
            "background-color": "#fffbf0",
            "border-left": "3px solid #ffc107",
        },
        "log-entry-info": {
            "background-color": "#f0f8ff",
            "border-left": "3px solid #17a2b8",
        },
        "alert-item": {
            "padding": "10px 15px",
            "border-radius": "5px",
            "margin-bottom": "10px",
        },
        "alert-critical": {
            "background-color": "#dc3545",
            "color": "#ffffff",
        },
        "alert-warning": {
            "background-color": "#ffc107",
            "color": "#212529",
        },
        "pipeline-step": {
            "display": "flex",
            "align-items": "center",
            "padding": "10px",
            "margin": "5px 0",
            "background-color": "#f8f9fa",
            "border-radius": "5px",
        },
        "pipeline-step-completed": {
            "border-left": "4px solid #28a745",
        },
        "pipeline-step-running": {
            "border-left": "4px solid #007bff",
        },
        "pipeline-step-pending": {
            "border-left": "4px solid #6c757d",
        },
        "pipeline-step-failed": {
            "border-left": "4px solid #dc3545",
        },
        "filter-sidebar": {
            "background-color": "#f8f9fa",
            "padding": "20px",
            "border-radius": "10px",
            "height": "100%",
        },
        "data-table": {
            "width": "100%",
            "border-collapse": "collapse",
        },
        "data-table-header": {
            "background-color": "#1a1a2e",
            "color": "#ffffff",
            "padding": "12px",
            "text-align": "left",
        },
        "data-table-row": {
            "padding": "10px 12px",
            "border-bottom": "1px solid #dee2e6",
        },
        "data-table-row-hover": {
            "background-color": "#f8f9fa",
        },
    }


def get_metric_color(value: float, thresholds: dict) -> str:
    """
    Get color for a metric based on thresholds.

    Args:
        value: The metric value.
        thresholds: Dictionary with 'warning' and 'critical' thresholds.

    Returns:
        Color hex code or name.
    """
    if value >= thresholds.get("critical", 90):
        return "#dc3545"  # red
    elif value >= thresholds.get("warning", 80):
        return "#ffc107"  # yellow
    return "#28a745"  # green


def get_health_status(value: float, thresholds: dict) -> str:
    """
    Get health status label based on value and thresholds.

    Args:
        value: The metric value.
        thresholds: Dictionary with 'good', 'warning', and 'critical' thresholds.

    Returns:
        Status label: 'good', 'warning', or 'critical'.
    """
    if value >= thresholds.get("good", 95):
        return "good"
    elif value >= thresholds.get("warning", 80):
        return "warning"
    return "critical"