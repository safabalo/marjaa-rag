import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES_FILE = ROOT / "data" / "sources.json"
RAW_DIR = ROOT / "data" / "raw"
INDEX_FILE = ROOT / "data" / "index" / "vectors.json"
WEB_DIR = ROOT / "web"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
LLM_MODEL = os.getenv("MARJAA_MODEL", "gemma3:4b")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 3