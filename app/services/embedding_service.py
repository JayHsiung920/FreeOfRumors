"""Single source of truth for the RAG embedding contract.

Both sides of the pipeline MUST embed through this module:
  - the corpus side (scripts/reembed_fact_checks.py, backfilling fact_checks)
  - the query side (rag_service.search_similar_claims)

Why this module exists: in 2026-05 the query side was migrated to text-embedding-004
while the corpus side kept an older model. The vectors still had 768 dimensions, so the
vector(768) column accepted them and PostgreSQL raised nothing -- but they lived in a
different vector space, leaving all 43,336 rows unreachable. Dimensionality is enforced
by the database; model identity is not. Keeping both sides on these shared constants is
what makes that contract explicit.

Document and query embeddings deliberately use different task types. That is the
recommended asymmetric setup for retrieval: RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY are
trained to be compared against each other, so a query vector will NOT be identical to the
document vector of the same text -- it will merely rank it first.

Model choice: gemini-embedding-001. The previous text-embedding-004 (and the whole gecko
generation: text-embedding-005, text-multilingual-embedding-002) was retired by Google,
with migration due by the end of October 2025. Retired gecko models no longer fail loudly
-- they return a fixed placeholder vector for every input, which looks structurally valid
(768 dimensions, unit norm) while carrying no information at all. health_check() exists to
catch exactly that.
"""

import asyncio
import math
import random

import vertexai
from google.api_core import exceptions as gapi_exceptions
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

from app.core.config import GCP_PROJECT_ID, VERTEX_AI_LOCATION

vertexai.init(project=GCP_PROJECT_ID, location=VERTEX_AI_LOCATION)

EMBEDDING_MODEL = "gemini-embedding-001"

# gemini-embedding-001 is natively 3072-dimensional. 768 is requested via Matryoshka
# reduction so the vectors fit the existing vector(768) column and stay under pgvector's
# 2000-dimension ceiling for HNSW indexes.
EMBEDDING_DIM = 768

TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"

# gemini-embedding-001 accepts 2048 input tokens. Truncate explicitly rather than relying
# on the API's auto_truncate, so the corpus and query sides cut at exactly the same point.
MAX_INPUT_CHARS = 2000

# Vertex caps one request at 250 instances or 20k tokens, whichever binds first. With
# rag_text averaging ~717 characters the token cap binds, so batches stay small.
MAX_BATCH = 25

_RETRYABLE = (
    gapi_exceptions.ResourceExhausted,      # 429, the online_prediction quota
    gapi_exceptions.ServiceUnavailable,     # 503
    gapi_exceptions.DeadlineExceeded,
    gapi_exceptions.InternalServerError,
    asyncio.TimeoutError,
)

_MAX_ATTEMPTS = 8
_BASE_BACKOFF_SECONDS = 4.0
_MAX_BACKOFF_SECONDS = 90.0
_REQUEST_TIMEOUT_SECONDS = 60.0

# The gemini-embedding online-prediction quota is 5 requests per minute PER REGION, which
# alone would put the 43k-row backfill at roughly six hours. The same model is served from
# many regions out of independent quota buckets, so requests round-robin across regions and
# the effective ceiling becomes 5/min x len(_REGIONS). Serving region does not affect the
# vectors -- the same model produces the same embedding wherever it runs.
_REGIONS = (
    VERTEX_AI_LOCATION,
    "us-east1",
    "us-west1",
    "europe-west4",
    "asia-east1",
    "asia-northeast1",
)

# 5 requests/minute per region, plus a little headroom.
_PER_REGION_INTERVAL = 13.0
_MAX_REGION_INTERVAL = 60.0


_models: dict[str, TextEmbeddingModel] = {}
_unavailable: set[str] = set()

_pace_lock = asyncio.Lock()
# Earliest loop-time each region may be called again, and its current spacing.
_region_next_free: dict[str, float] = {r: 0.0 for r in _REGIONS}
_region_interval: dict[str, float] = {r: _PER_REGION_INTERVAL for r in _REGIONS}


def _get_model(region: str) -> TextEmbeddingModel | None:
    """Build a region's client on first use, caching it.

    Built lazily rather than at import: each client costs ~0.8s to construct, so eagerly
    building all six added ~4s to Cloud Run cold start for no benefit. Serving one
    fact-check needs a single embedding, comfortably inside one region's quota -- only a
    bulk backfill ever cycles through every region.

    vertexai.init() sets global state, but the model object captures its endpoint at
    construction time, so each cached client stays pinned to the region it was built under.
    Callers hold _pace_lock, which keeps that global mutation serialized.
    """
    cached = _models.get(region)
    if cached is not None:
        return cached
    if region in _unavailable:
        return None
    try:
        vertexai.init(project=GCP_PROJECT_ID, location=region)
        _models[region] = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    except Exception as e:  # a region may not serve this model
        print(f"[EMBED] region {region} unavailable: {type(e).__name__}")
        _unavailable.add(region)
        return None
    finally:
        vertexai.init(project=GCP_PROJECT_ID, location=VERTEX_AI_LOCATION)
    return _models[region]


async def _acquire_region() -> tuple[str, TextEmbeddingModel]:
    """Wait for whichever region becomes available first, and reserve it."""
    async with _pace_lock:
        candidates = [r for r in _region_next_free if r not in _unavailable]
        if not candidates:
            raise RuntimeError(f"no region can serve {EMBEDDING_MODEL}")

        region = min(candidates, key=lambda r: _region_next_free[r])
        wait = _region_next_free[region] - asyncio.get_running_loop().time()
        if wait > 0:
            await asyncio.sleep(wait)

        model = _get_model(region)
        if model is None:
            # Region just proved unusable; fall back to the primary one.
            region = VERTEX_AI_LOCATION
            model = _get_model(region)
            if model is None:
                raise RuntimeError(f"no region can serve {EMBEDDING_MODEL}")

        _region_next_free[region] = (
            asyncio.get_running_loop().time() + _region_interval[region]
        )
        return region, model


def _widen_region(region: str) -> None:
    _region_interval[region] = min(
        _region_interval[region] * 1.5 + 1.0, _MAX_REGION_INTERVAL
    )


def _relax_region(region: str) -> None:
    _region_interval[region] = max(
        _region_interval[region] * 0.95, _PER_REGION_INTERVAL
    )


def _truncate(text: str) -> str:
    return text[:MAX_INPUT_CHARS]


def _normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length.

    Required, not cosmetic: when output_dimensionality reduces the native 3072 dimensions,
    the API returns the vector UNNORMALIZED (norm ~0.586 at 768). Storing it as-is is how
    the original corpus ended up with norms of 0.5688-0.5908 and an uninterpretable
    "1 - distance" similarity. Normalizing here keeps cosine similarity meaningful and
    lets the stored vectors be compared with any pgvector operator.
    """
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


async def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed one batch, retrying quota/transient errors with exponential backoff.

    Raises after _MAX_ATTEMPTS rather than returning empty vectors: a silent empty result
    is exactly how the original defect stayed invisible for three months.
    """
    inputs = [TextEmbeddingInput(text=_truncate(t), task_type=task_type) for t in texts]

    for attempt in range(_MAX_ATTEMPTS):
        region, model = await _acquire_region()
        try:
            embeddings = await asyncio.wait_for(
                model.get_embeddings_async(inputs, output_dimensionality=EMBEDDING_DIM),
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            _relax_region(region)
            return [_normalize(e.values) for e in embeddings]
        except _RETRYABLE as e:
            _widen_region(region)
            if attempt == _MAX_ATTEMPTS - 1:
                raise
            # Full jitter: quota errors arrive in bursts, so spread the retries out.
            delay = random.uniform(
                0, min(_BASE_BACKOFF_SECONDS * (2 ** attempt), _MAX_BACKOFF_SECONDS)
            )
            print(f"[EMBED] {type(e).__name__} in {region} on attempt {attempt + 1}, "
                  f"interval={_region_interval[region]:.0f}s, retrying in {delay:.1f}s")
            await asyncio.sleep(delay)

    raise RuntimeError("unreachable")


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed corpus documents for storage in fact_checks.embedding_v2."""
    out: list[list[float]] = []
    for i in range(0, len(texts), MAX_BATCH):
        out.extend(await _embed_batch(texts[i:i + MAX_BATCH], TASK_DOCUMENT))
    return out


async def embed_query(text: str) -> list[float]:
    """Embed a user message for similarity search against fact_checks.embedding_v2."""
    return (await _embed_batch([text], TASK_QUERY))[0]


# Two sentences with no topical overlap. A working model separates them; a retired model
# serving a placeholder vector returns the same vector for both.
_PROBE_A = "微波爐加熱food會產生致癌物質，長期食用可能罹癌"
_PROBE_B = "台北捷運今天延長營運時間到凌晨兩點"

# A retired gecko model scored exactly 1.0000 here. A working gemini-embedding-001 scores
# around 0.7 for unrelated Chinese sentences, so this only fires on genuine degeneracy.
_DEGENERATE_THRESHOLD = 0.999


async def health_check() -> None:
    """Fail loudly if the embedding model is not actually embedding.

    Run this before any bulk backfill. Both incidents this module guards against were
    silent: the 2026-05 model mismatch (corpus and queries in different vector spaces) and
    the 2026-09 gecko retirement (one placeholder vector returned for every input). Neither
    raised an error; both produced vectors of the right shape carrying no information.
    """
    vectors = await _embed_batch([_PROBE_A, _PROBE_B], TASK_DOCUMENT)
    similarity = sum(a * b for a, b in zip(vectors[0], vectors[1]))

    if similarity > _DEGENERATE_THRESHOLD:
        raise RuntimeError(
            f"{EMBEDDING_MODEL} returned near-identical vectors for unrelated text "
            f"(cosine={similarity:.4f}). The model is degenerate -- most likely retired "
            f"and serving a placeholder. Do not write these vectors to the database."
        )

    print(f"[HEALTH] {EMBEDDING_MODEL} ok: dim={len(vectors[0])} "
          f"unrelated_cosine={similarity:.4f}")
