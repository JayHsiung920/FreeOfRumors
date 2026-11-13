"""Guard the contract that both RAG incidents broke.

Neither incident raised an error. Both produced vectors of the right shape carrying no
usable information, so the only symptom was "no results", indistinguishable from "no
rumour matched":

  2026-05  the corpus and the query path drifted onto different embedding models. The
           vectors still had 768 dimensions so the vector(768) column accepted them.
  2026-09  the gecko generation (text-embedding-004/005) was retired and began returning
           one fixed placeholder vector for every input.

These tests hit the live Vertex AI endpoint, so they need application default credentials
and they consume embedding quota. Without credentials (e.g. in CI) the requires_gcp marker
makes conftest.py skip them. Run them before any bulk backfill and after any change
to the embedding model or dimensionality:

    python3 -m pytest tests/test_embedding_contract.py -v
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.embedding_service import (  # noqa: E402
    EMBEDDING_DIM,
    embed_documents,
    embed_query,
    health_check,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.requires_gcp]


async def test_model_is_not_degenerate():
    """Unrelated text must not produce identical vectors (the 2026-09 retirement)."""
    await health_check()


async def test_documents_have_expected_shape_and_norm():
    vectors = await embed_documents(["這是一段測試用的謠言文字", "另一段完全不同的測試文字"])

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == EMBEDDING_DIM
        norm = math.sqrt(sum(v * v for v in vector))
        # Reduced-dimensionality output arrives unnormalized (~0.586); embedding_service
        # must normalize it before storage or "1 - distance" stops being a similarity.
        assert norm == pytest.approx(1.0, abs=1e-3)


async def test_query_and_document_share_a_vector_space():
    """A document must be retrievable by its own text (the 2026-05 model mismatch).

    Query and document vectors use different task types by design, so this is not an
    equality check -- but a related pair must score far above an unrelated one.
    """
    text = "微波爐加熱食物會產生致癌物質，長期食用可能罹癌"
    unrelated = "台北捷運今天延長營運時間到凌晨兩點"

    doc_vectors = await embed_documents([text, unrelated])
    query_vector = await embed_query(text)

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    matching = cosine(query_vector, doc_vectors[0])
    mismatching = cosine(query_vector, doc_vectors[1])

    # Under the 2026-05 defect this was ~0.02 -- a document could not retrieve itself.
    assert matching > 0.8, f"query cannot reach its own document (cosine={matching:.3f})"
    assert matching > mismatching + 0.1, (
        f"unrelated text scores nearly as high (match={matching:.3f}, "
        f"mismatch={mismatching:.3f}) -- the vectors carry no topical signal"
    )
