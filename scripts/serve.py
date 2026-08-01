"""Convenience launcher for the Caster Copilot API server.

Equivalent to `uvicorn caster_copilot.main:app --reload`, but importable
without needing the package on PATH first (see ingest_all.py for the same
sys.path pattern).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Caster Copilot API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-reload", action="store_true", help="Disable auto-reload (use for production-like runs)"
    )
    args = parser.parse_args()

    uvicorn.run(
        "caster_copilot.main:app",
        host=args.host,
        port=args.port,
        reload=not args.no_reload,
    )


if __name__ == "__main__":
    main()
