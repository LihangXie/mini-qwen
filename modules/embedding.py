"""Token embeddings, output projection, and optional weight tying."""

from torch import Tensor, nn


VOCAB_SIZE = 4096
HIDDEN_SIZE = 1024
INIT_STD = 0.002


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=INIT_STD)

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.embedding(input_ids)


class LMHead(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        embedding: TokenEmbedding | None = None,
    ):
        super().__init__()
        if (
            embedding is not None
            and (embedding.vocab_size, embedding.hidden_size) != (vocab_size, hidden_size)
        ):
            raise ValueError("LMHead dimensions must match the supplied TokenEmbedding")

        self.projection = nn.Linear(hidden_size, vocab_size, bias=False)
        if embedding is None:
            nn.init.normal_(self.projection.weight, mean=0.0, std=INIT_STD)
        else:
            # Share the exact same Parameter, so gradients and updates are tied too.
            self.projection.weight = embedding.weight

    @property
    def weight(self) -> nn.Parameter:
        return self.projection.weight

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.projection(hidden_states)
