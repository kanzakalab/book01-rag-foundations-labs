"""Real backends for the optional track: a local model server (Ollama) and PostgreSQL with pgvector.

Every setting comes from an environment variable whose default matches labs/real/docker-compose.yml,
so the same code runs against a hosted provider or a managed database by changing the variables.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch01.client import ClientConfig, ModelClient  # noqa: E402
from ch04.search import Embedder, ollama_embedder  # noqa: E402

MODEL_URL = os.environ.get("POLICYDESK_MODEL_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("POLICYDESK_CHAT_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.environ.get("POLICYDESK_EMBED_MODEL", "bge-m3")
PG_DSN = os.environ.get("POLICYDESK_PG", "postgresql://policydesk:policydesk@localhost:55432/policydesk")


def models_available() -> set[str]:
    """Names of the models the server has pulled; empty when the server is not running."""
    try:
        with urllib.request.urlopen(f"{MODEL_URL}/api/tags", timeout=3) as resp:
            return {m["name"].removesuffix(":latest") for m in json.loads(resp.read())["models"]}
    except OSError:
        return set()


def postgres_available() -> bool:
    try:
        import psycopg
        with psycopg.connect(PG_DSN, connect_timeout=3):
            return True
    except Exception:   # ImportError or any connection failure: the track is simply unavailable
        return False


def chat_client(max_tokens: int = 400) -> ModelClient:
    return ModelClient(ClientConfig(base_url=MODEL_URL, model=CHAT_MODEL, flavor="ollama",
                                    timeout_s=120, max_tokens=max_tokens))


def chat(max_tokens: int = 400):
    """A `chat(messages) -> str` function, the shape Chapter 6's CheckedGenerator takes."""
    client = chat_client(max_tokens)
    return lambda messages: client.chat(messages).text


def embedder() -> Embedder:
    return ollama_embedder(EMBED_MODEL, MODEL_URL)
