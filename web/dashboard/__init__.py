"""
Admin Dashboard Package for arXiv GraphRAG.

Provides tabbed interface for system administration:
- Overview: Key metrics and activity summary
- Database: Graph schema and statistics
- Pipeline: Pipeline monitoring and controls
- System Health: Service and resource monitoring
- Logs: Centralized log viewing
"""

from .layout import create_app_layout

__all__ = ["create_app_layout"]