"""
Configuration and credential loading utility.

Provides centralized, secure credential management for Neo4j and other services.
Credentials are loaded from environment variables with fallback to config file.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def get_neo4j_credentials(
    config_path: str = "config/settings.yaml",
    require_password: bool = True
) -> Dict[str, str]:
    """
    Get Neo4j credentials from environment variables or config file.

    Credentials are loaded in order of precedence:
    1. Environment variables: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE
    2. Configuration file (config/settings.yaml)
    3. Default values

    Args:
        config_path: Path to configuration file
        require_password: If True, raise error if password not set

    Returns:
        Dictionary with keys: uri, username, password, database

    Raises:
        ValueError: If require_password=True and password is not set
    """
    config = load_config(config_path)
    neo4j_config = config.get("neo4j", {})

    credentials = {
        "uri": os.environ.get("NEO4J_URI", neo4j_config.get("uri", "bolt://localhost:7687")),
        "username": os.environ.get("NEO4J_USERNAME", neo4j_config.get("username", "neo4j")),
        "password": os.environ.get("NEO4J_PASSWORD", neo4j_config.get("password", "")),
        "database": os.environ.get("NEO4J_DATABASE", neo4j_config.get("database", "neo4j")),
    }

    if require_password and not credentials["password"]:
        raise ValueError(
            "Neo4j password not configured. Set NEO4J_PASSWORD environment variable "
            "or configure 'password' in the 'neo4j' section of config/settings.yaml"
        )

    return credentials


def get_neo4j_driver(
    config_path: str = "config/settings.yaml",
    require_password: bool = True
):
    """
    Create a Neo4j driver with credentials from environment or config.

    Args:
        config_path: Path to configuration file
        require_password: If True, raise error if password not set

    Returns:
        Neo4j GraphDatabase driver instance

    Raises:
        ValueError: If require_password=True and password is not set
        ImportError: If neo4j package is not installed
    """
    from neo4j import GraphDatabase

    creds = get_neo4j_credentials(config_path, require_password)

    return GraphDatabase.driver(
        creds["uri"],
        auth=(creds["username"], creds["password"]),
        database=creds["database"]
    )


def get_ollama_url(config_path: str = "config/settings.yaml") -> str:
    """
    Get Ollama API URL from environment or config.

    Args:
        config_path: Path to configuration file

    Returns:
        Ollama API URL string
    """
    config = load_config(config_path)
    return os.environ.get(
        "OLLAMA_URL",
        config.get("ollama", {}).get("url", "http://localhost:11434")
    )