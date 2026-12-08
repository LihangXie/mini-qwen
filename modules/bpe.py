class BPE:
    def __init__(self):
        # 固定基础词表：256 种可能的单字节，ID 为 0～255。
        self.vocab = {bytes([i]): i for i in range(256)}
        self.merges = []

    def fit(self, words, num_merges=10):
        # 每个词编码为 UTF-8，再拆成单字节 token。
        sequences = [
            [bytes([byte]) for byte in word.encode("utf-8")]
            for word in words
            if word
        ]

        # 每次训练都从完整的单字节词表开始。
        self.vocab = {bytes([i]): i for i in range(256)}
        self.merges = []

        for _ in range(num_merges):
            pair_counts = {}

            for sequence in sequences:
                for pair in zip(sequence, sequence[1:]):
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break

            # 选择出现次数最多的相邻 token 对。
            pair = max(pair_counts, key=pair_counts.get)
            merged_token = pair[0] + pair[1]
            self.merges.append(pair)

            if merged_token not in self.vocab:
                self.vocab[merged_token] = len(self.vocab)

            sequences = [
                self._merge_pair(sequence, pair, merged_token)
                for sequence in sequences
            ]

        return self

    def encode_word(self, word):
        tokens = [
            bytes([byte])
            for byte in word.encode("utf-8")
        ]

        # 编码时按训练时的顺序重放合并规则。
        for pair in self.merges:
            tokens = self._merge_pair(tokens, pair, pair[0] + pair[1])

        return [self.vocab[token] for token in tokens]

    @staticmethod
    def _merge_pair(tokens, pair, merged_token):
        result = []
        i = 0

        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and (tokens[i], tokens[i + 1]) == pair
            ):
                result.append(merged_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1

        return result


if __name__ == "__main__":
    corpus = (
        ["low"] * 8
        + ["lower"] * 5
        + ["lowest"] * 3
        + ["new"] * 4
        + ["newer"] * 2
    )

    bpe = BPE().fit(corpus, num_merges=10)

    assert len(bpe.merges) == 10

    id_to_token = {token_id: token for token, token_id in bpe.vocab.items()}
    token_ids = bpe.encode_word("lowest")
    tokens = [id_to_token[token_id] for token_id in token_ids]

    # 未出现在训练语料中的中文也能编码：UTF-8 的每个字节都有基础 ID。
    chinese_ids = bpe.encode_word("你")
    assert len(chinese_ids) == 3
    assert all(token_id in id_to_token for token_id in chinese_ids)

    print("合并规则：", bpe.merges)
    print("lowest 的 tokens：", tokens)
    print("lowest 的 token IDs：", token_ids)
    print("你 的 byte token IDs：", chinese_ids)
