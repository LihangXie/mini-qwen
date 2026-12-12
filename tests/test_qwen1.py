import unittest

import torch

from models.qwen1 import Qwen1, Qwen1DecoderLayer
from modules.bpe import BPE
from modules.rope import RotaryEmbedding


class TestQwen1(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Qwen1(4096, 32, 4, 96, 4).eval()

    def test_bpe_roundtrip(self):
        bpe = BPE().fit(["hello", "hello", "你好"], 8)
        inverse = {i: token for token, i in bpe.vocab.items()}
        for text in ("hello", "你好", "未知字符🙂"):
            self.assertEqual(b"".join(inverse[i] for i in bpe.encode_word(text)).decode(), text)

    def test_rope_preserves_norm(self):
        x = torch.randn(2, 4, 8, 8)
        y = RotaryEmbedding(8)(x, torch.arange(8).expand(2, 8))
        torch.testing.assert_close(x.norm(dim=-1), y.norm(dim=-1))
        torch.testing.assert_close(x[:, :, 0], y[:, :, 0])

    def test_layer_residual(self):
        layer = Qwen1DecoderLayer(32, 4, 96)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 13376)
        with torch.no_grad():
            for p in layer.parameters():
                p.zero_()
            x = torch.randn(2, 8, 32)
            torch.testing.assert_close(layer(x), x)

    def test_model_shape_and_weight_tying(self):
        with torch.inference_mode():
            y = self.model(torch.randint(0, 4096, (2, 8)))
        self.assertEqual(tuple(y.shape), (2, 8, 4096))
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertIs(self.model.token_embedding.weight, self.model.lm_head.weight)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 184608)
        self.assertIsNot(self.model.layers[0].self_attn.q_proj.weight, self.model.layers[1].self_attn.q_proj.weight)

    def test_causal_prefix(self):
        ids = torch.randint(0, 4096, (2, 8))
        with torch.inference_mode():
            full = self.model(ids)
            prefix = self.model(ids[:, :4])
        torch.testing.assert_close(full[:, :4], prefix, atol=1e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
