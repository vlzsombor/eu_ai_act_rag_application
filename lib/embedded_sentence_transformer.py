import os
import numpy as np

from openai import OpenAI


EMBED_MODEL = "openai/text-embedding-3-small"

class SentenceTransformer:

    def __init__(self, str) -> None:

        self.client = OpenAI(
            base_url="https://openrouter.ait/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"]
        )

        pass

    def encode_simple(self, texts: str, normalize_embeddings=True, batch_size=128):
        return self.encode([texts], normalize_embeddings, batch_size)[0]

    def encode(self, texts: list[str], normalize_embeddings=True, batch_size=128):
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(model=EMBED_MODEL, input=batch)
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        arr = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
        return arr
