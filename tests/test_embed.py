import math

import pytest

from caster_copilot.index.embed import Embedder


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


@pytest.mark.model
def test_dimension_matches_model_output():
    embedder = Embedder()
    vec = embedder.embed_query("hero win rate this patch")
    assert len(vec) == embedder.dimension
    assert embedder.dimension > 0


@pytest.mark.model
def test_similar_texts_score_higher_than_unrelated_texts():
    embedder = Embedder()
    a, a2, b = embedder.embed_texts(
        [
            "Anti-Mage deals magic damage and burns mana.",
            "Anti-Mage burns enemy mana and deals magic damage.",
            "The weather today is sunny with light wind.",
        ]
    )
    assert _cosine(a, a2) > _cosine(a, b)
