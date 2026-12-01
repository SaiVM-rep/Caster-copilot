import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
SQLITE_PATH = DATA_DIR / "caster_copilot.sqlite"
QDRANT_PATH = str(DATA_DIR / "qdrant_local")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_FLASH_MODEL = os.environ.get("GEMINI_FLASH_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-flash-lite-latest")
# Per model: timeout per attempt and retries on transient errors. Kept small because
# the chain tries two models before falling back to quoting sources.
GEMINI_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "15"))
GEMINI_MAX_RETRIES = int(os.environ.get("GEMINI_MAX_RETRIES", "1"))

OPENDOTA_BASE_URL = "https://api.opendota.com/api"
LIQUIPEDIA_BASE_URL = "https://liquipedia.net"
LIQUIPEDIA_API_PATH = "/dota2/api.php"
LIQUIPEDIA_USER_AGENT = os.environ.get(
    "LIQUIPEDIA_USER_AGENT",
    "CasterCopilot/1.0 (https://github.com/example/caster-copilot; you@example.com)",
)

EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
REFUSAL_SCORE_THRESHOLD = float(os.environ.get("REFUSAL_SCORE_THRESHOLD", "0.35"))

CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
