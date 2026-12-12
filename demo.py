"""Run the educational Qwen1 model with random weights on CPU."""

import torch

from models.qwen1 import Qwen1
from modules.bpe import BPE


def main():
    torch.manual_seed(42)
    tokenizer = BPE().fit(["hello", "world", "hello world"], num_merges=4)
    model = Qwen1(len(tokenizer.vocab), 32, 4, 96, 4).eval()
    prompt = "hello"
    ids = torch.tensor([tokenizer.encode_word(prompt)])
    print("Prompt:", prompt)
    print("Input IDs:", ids.tolist())
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    with torch.inference_mode():
        print("Logits shape:", tuple(model(ids).shape))
        for _ in range(5):
            next_id = model(ids)[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
            print("Next token ID:", next_id.item())
    inverse = {i: token for token, i in tokenizer.vocab.items()}
    print("Decoded:", b"".join(inverse[i] for i in ids[0].tolist()).decode("utf-8", errors="replace"))
    print("Random weights: output has no learned meaning.")


if __name__ == "__main__":
    main()
