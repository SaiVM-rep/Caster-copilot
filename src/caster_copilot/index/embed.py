from fastembed import TextEmbedding

from caster_copilot import config


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL_NAME) -> None:
        self._model = TextEmbedding(model_name=model_name)
        self._dimension = len(next(self._model.embed(["dimension probe"])))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    @property
    def dimension(self) -> int:
        return self._dimension
