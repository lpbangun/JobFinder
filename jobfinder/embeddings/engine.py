"""Local embedding engine using sentence-transformers."""

import logging
from pathlib import Path

import numpy as np

from jobfinder.config import settings

log = logging.getLogger(__name__)

_engine_instance = None


class EmbeddingEngine:
    """Singleton embedding engine using all-MiniLM-L6-v2 (384-dim)."""

    MODEL_NAME = "all-MiniLM-L6-v2"
    DIMENSION = 384

    def __init__(self) -> None:
        self._model = None  # Lazy loaded

    def _load_model(self):
        """Lazy-load the sentence-transformer model on first use."""
        if self._model is None:
            log.info("Loading embedding model: %s", self.MODEL_NAME)
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.MODEL_NAME)
            log.info("Embedding model loaded")

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string into a 384-dim vector."""
        self._load_model()
        return self._model.encode(text, normalize_embeddings=True)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts. Returns shape (n, 384)."""
        self._load_model()
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors.

        Since we normalize embeddings, this is just the dot product.
        """
        return float(np.dot(a, b))

    @staticmethod
    def batch_cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between a query vector and a corpus matrix.

        Args:
            query: shape (384,)
            corpus: shape (n, 384)

        Returns:
            ndarray of shape (n,) with similarity scores

        Since embeddings are normalized, this is matrix-vector multiplication.
        """
        return corpus @ query

    def build_profile_embedding(self, text: str) -> np.ndarray:
        """Build and save profile embedding to disk.

        Embeds the text, saves to settings.profile_embedding_path as .npy file.
        Returns the embedding.
        """
        embedding = self.embed_text(text)
        np.save(str(settings.profile_embedding_path), embedding)
        log.info("Profile embedding saved to %s", settings.profile_embedding_path)
        return embedding

    def load_profile_embedding(self) -> np.ndarray | None:
        """Load profile embedding from disk, or None if not found."""
        path = settings.profile_embedding_path
        if not path.exists():
            return None
        return np.load(str(path))

    @staticmethod
    def profile_to_text(profile_dict: dict) -> str:
        """Convert a profile dict to natural language for embedding.

        Produces something like:
        "I am looking for Backend Engineer, Python Developer roles.
         My skills include Python, FastAPI, PostgreSQL, Docker.
         I prefer working in Remote locations.
         I am interested in fintech, SaaS industries.
         I have 5 years of experience."

        Only includes non-empty fields.
        """
        parts = []

        roles = profile_dict.get("desired_roles", [])
        if roles:
            parts.append(f"I am looking for {', '.join(roles)} roles.")

        skills = profile_dict.get("skills", [])
        if skills:
            parts.append(f"My skills include {', '.join(skills)}.")

        locations = profile_dict.get("preferred_locations", [])
        if locations:
            parts.append(f"I prefer working in {', '.join(locations)}.")

        remote = profile_dict.get("remote_preference", "")
        if remote and remote != "flexible":
            parts.append(f"My remote work preference is {remote}.")

        industries = profile_dict.get("industries", [])
        if industries:
            parts.append(f"I am interested in {', '.join(industries)} industries.")

        exp = profile_dict.get("experience_years")
        if exp:
            parts.append(f"I have {exp} years of experience.")

        return " ".join(parts)


def get_engine() -> EmbeddingEngine:
    """Get or create the singleton EmbeddingEngine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = EmbeddingEngine()
    return _engine_instance
