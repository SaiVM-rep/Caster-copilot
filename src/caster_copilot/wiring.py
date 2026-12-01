import json

from caster_copilot import config
from caster_copilot.generate import GeminiClient
from caster_copilot.index import stats_db
from caster_copilot.index.chunk import Chunk
from caster_copilot.index.embed import Embedder
from caster_copilot.index.qdrant_store import QdrantStore
from caster_copilot.pipeline import PipelineDeps
from caster_copilot.retrieve.hybrid import BM25Index
from caster_copilot.router import KnownEntities


def build_default_deps() -> PipelineDeps:
    conn = stats_db.get_connection(config.SQLITE_PATH)
    embedder = Embedder(config.EMBED_MODEL_NAME)
    qdrant_store = QdrantStore(config.QDRANT_PATH, dimension=embedder.dimension)
    llm_client = GeminiClient(
        api_key=config.GEMINI_API_KEY,
        model_name=config.GEMINI_FLASH_MODEL,
        max_retries=config.GEMINI_MAX_RETRIES,
        timeout_seconds=config.GEMINI_TIMEOUT_SECONDS,
        fallback_models=[config.GEMINI_FALLBACK_MODEL],
    )

    known = KnownEntities(
        heroes=stats_db.list_hero_names(conn),
        teams=stats_db.list_team_names(conn),
        players=stats_db.list_player_names(conn),
    )

    # BM25 needs the same chunk objects that were embedded into Qdrant; scripts/ingest_all.py
    # persists them alongside the sqlite/qdrant data so wiring can rebuild the lexical index
    # without re-fetching from the network. See Task 14.
    chunks_path = config.DATA_DIR / "chunks.jsonl"
    chunks: list[Chunk] = []
    if chunks_path.exists():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            chunks.append(Chunk(**row))
    bm25_index = BM25Index.build(chunks)

    return PipelineDeps(
        conn=conn,
        embedder=embedder,
        qdrant_store=qdrant_store,
        bm25_index=bm25_index,
        llm_client=llm_client,
        known=known,
        score_threshold=config.REFUSAL_SCORE_THRESHOLD,
    )
