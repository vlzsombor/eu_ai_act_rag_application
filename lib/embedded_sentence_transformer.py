import os
import numpy as np
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


class SentenceTransformer:
    def __init__(
        self, model_name: str = "sentence-transformers/all-minilm-l6-v2"
    ) -> None:
        # Map HF-style IDs ("sentence-transformers/all-MiniLM-L6-v2" or "all-MiniLM-L6-v2")
        # to OpenRouter's lowercase IDs.
        name = model_name.lower()
        if "/" not in name:
            name = f"sentence-transformers/{name}"
        self.model_name = name

    def encode_simple(self, text: str, normalize_embeddings=True, batch_size=128):
        return self.encode([text], normalize_embeddings, batch_size)[0]

    def encode(self, texts: list[str], normalize_embeddings=True, batch_size=128):
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=self.model_name, input=batch)
            vectors.extend(
                d.embedding for d in sorted(resp.data, key=lambda d: d.index)
            )
        arr = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
        return arr
