"""Sentence embedding instrument using sentence-transformers."""

import logging
from typing import List, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from intrinsic_tests.instruments.base import Instrument

logger = logging.getLogger(__name__)


class EmbeddingInstrument(Instrument):
    """Sentence embedding and similarity measurement."""

    def initialize(self) -> None:
        """Load embedding model."""
        model_name = self.config['model_name']
        model_revision = self.config.get('model_revision')
        device = self.config.get('device', 'cpu')

        logger.info(f"Loading embedding model: {model_name} (revision: {model_revision})")

        self.model = SentenceTransformer(
            model_name,
            revision=model_revision,
            device=device
        )

        logger.info("Embedding model loaded successfully")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.

        Args:
            texts: List of text strings

        Returns:
            Array of embeddings (n_texts x embedding_dim)
        """
        self.ensure_initialized()
        batch_size = self.config.get('batch_size', 32)
        return self.model.encode(texts, batch_size=batch_size)

    def measure(self, text1: str, text2: str) -> float:
        """Measure cosine similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Cosine similarity (0 to 1)
        """
        embeddings = self.embed([text1, text2])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(similarity)

    def measure_batch(self, texts1: List[str], texts2: List[str]) -> List[float]:
        """Measure cosine similarity for batches of text pairs.

        Args:
            texts1: First list of texts
            texts2: Second list of texts

        Returns:
            List of cosine similarities
        """
        if len(texts1) != len(texts2):
            raise ValueError("Text lists must have same length")

        embeddings1 = self.embed(texts1)
        embeddings2 = self.embed(texts2)

        similarities = []
        for emb1, emb2 in zip(embeddings1, embeddings2):
            sim = cosine_similarity([emb1], [emb2])[0][0]
            similarities.append(float(sim))

        return similarities

    def get_version(self) -> str:
        """Get model version."""
        return f"{self.config['model_name']}@{self.config.get('model_revision', 'latest')}"
