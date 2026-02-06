"""Tests for jobfinder.embeddings.engine."""

import numpy as np
import pytest

from jobfinder.embeddings.engine import EmbeddingEngine, get_engine


@pytest.fixture
def engine():
    """Get the embedding engine (singleton)."""
    return get_engine()


def test_embed_text(engine):
    """Test single text embedding."""
    vec = engine.embed_text("Python backend developer")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (384,)
    # Should be approximately unit length (normalized)
    assert abs(np.linalg.norm(vec) - 1.0) < 0.01


def test_embed_texts(engine):
    """Test batch text embedding."""
    texts = ["Python developer", "Java developer", "Chef cook"]
    vecs = engine.embed_texts(texts)
    assert vecs.shape == (3, 384)


def test_cosine_similarity(engine):
    """Test cosine similarity computation."""
    a = engine.embed_text("Python backend developer")
    b = engine.embed_text("Python software engineer")
    c = engine.embed_text("Italian pasta recipe")

    sim_ab = engine.cosine_similarity(a, b)
    sim_ac = engine.cosine_similarity(a, c)

    # Related terms should be more similar than unrelated
    assert sim_ab > sim_ac
    # Similarity should be between -1 and 1
    assert -1 <= sim_ab <= 1
    assert -1 <= sim_ac <= 1


def test_batch_cosine_similarity(engine):
    """Test batch similarity computation."""
    query = engine.embed_text("Python developer")
    corpus = engine.embed_texts(["Python engineer", "Java developer", "Cooking recipes"])

    scores = engine.batch_cosine_similarity(query, corpus)
    assert scores.shape == (3,)
    # Python engineer should be most similar to Python developer
    assert scores[0] > scores[2]


def test_profile_to_text():
    """Test profile dict to text conversion."""
    profile_dict = {
        "desired_roles": ["Backend Engineer"],
        "skills": ["Python", "Go"],
        "preferred_locations": ["Remote"],
        "remote_preference": "remote_only",
        "industries": ["fintech"],
        "experience_years": 5,
    }
    text = EmbeddingEngine.profile_to_text(profile_dict)
    assert "Backend Engineer" in text
    assert "Python" in text
    assert "Go" in text
    assert "Remote" in text
    assert "remote_only" in text
    assert "5 years" in text


def test_build_and_load_profile_embedding(engine, tmp_path, monkeypatch):
    """Test profile embedding persistence."""
    embedding_path = tmp_path / "profile.npy"
    monkeypatch.setattr("jobfinder.embeddings.engine.settings.profile_embedding_path", embedding_path)

    text = "I am a Python backend developer with 5 years experience"
    emb = engine.build_profile_embedding(text)

    assert embedding_path.exists()

    loaded = engine.load_profile_embedding()
    assert loaded is not None
    np.testing.assert_array_almost_equal(emb, loaded)
