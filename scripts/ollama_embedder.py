#!/usr/bin/env python3
"""Ollama embedding client - reusable module for generating embeddings."""

import json
import time
from typing import List, Optional

import requests


class OllamaEmbedder:
    """Client for generating embeddings using Ollama.

    Example:
        with OllamaEmbedder() as embedder:
            embedding = embedder.get_embedding("Hello world", "nomic-embed-text")
            print(embedding[:5])
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 120
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def get_embedding(
        self,
        text: str,
        model: str,
        retry_count: int = 3,
        prefix: Optional[str] = None
    ) -> Optional[List[float]]:
        """
        Get embedding for text using Ollama.

        Args:
            text: Text to embed
            model: Ollama model name
            retry_count: Number of retries on failure
            prefix: Optional prefix to prepend to text

        Returns:
            List of floats representing the embedding, or None on failure
        """
        if not text or not text.strip():
            return None

        url = f"{self.base_url}/api/embeddings"
        text_to_embed = f"{prefix}{text.strip()}" if prefix else text.strip()
        payload = {"model": model, "prompt": text_to_embed}

        for attempt in range(retry_count):
            try:
                response = self.session.post(
                    url, json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                data = response.json()
                embedding = data.get("embedding")
                if embedding:
                    return embedding
                return None
            except requests.exceptions.Timeout:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    return None
            except requests.exceptions.RequestException:
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                else:
                    return None

        return None

    def check_model_available(self, model: str) -> bool:
        """Check if model is available in Ollama."""
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags", timeout=10
            )
            response.raise_for_status()
            data = response.json()
            models = data.get("models", [])
            for m in models:
                name = m.get("name")
                if name == model:
                    return True
                if name and name.split(":")[0] == model.split(":")[0]:
                    return True
            return False
        except (requests.exceptions.RequestException, json.JSONDecodeError):
            return False

    def close(self) -> None:
        """Close the HTTP session."""
        self.session.close()

    def __enter__(self):
        """Support context manager protocol."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Support context manager protocol."""
        self.close()
        return False