#!/usr/bin/env python3
"""
Launch script for the arXiv GraphRAG Web UI.

Run this script to start the Chainlit application.

Usage:
    python web/run.py
    python web/run.py --port 8500
    python web/run.py --host 0.0.0.0
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import chainlit as cl


def main():
    """Launch the Chainlit app."""
    app_path = Path(__file__).parent / "app.py"

    print(f"Starting arXiv GraphRAG Web UI...")
    print(f"App: {app_path}")
    print(f"Access at: http://localhost:8000")
    print("")

    cl.run(str(app_path))


if __name__ == "__main__":
    main()