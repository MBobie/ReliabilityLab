"""Tests for frozen MiniLM mean-pooling behavior."""

import numpy as np
import torch

from scripts.run_minilm_frozen_baseline import encode_texts, mean_pool_embeddings


def test_mean_pooling_ignores_padding_and_normalizes():
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    pooled = mean_pool_embeddings(hidden, mask)
    expected = torch.tensor([[2 ** -0.5, 2 ** -0.5]])
    assert torch.allclose(pooled, expected, atol=1e-6)


def test_encode_texts_batches_and_returns_float32_embeddings():
    class DummyTokenizer:
        def __call__(self, texts, **kwargs):
            size = len(texts)
            return {
                "input_ids": torch.ones((size, 2), dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1]] * size),
            }

    class DummyEncoder:
        class Config:
            hidden_size = 2

        config = Config()

        def __call__(self, input_ids, attention_mask):
            hidden = torch.stack(
                [input_ids.float(), input_ids.float() * 2.0],
                dim=-1,
            )
            return type("Output", (), {"last_hidden_state": hidden})()

    embeddings = encode_texts(
        ["one", "two", "three"],
        DummyTokenizer(),
        DummyEncoder(),
        "cpu",
        batch_size=2,
        max_length=8,
    )
    assert embeddings.shape == (3, 2)
    assert embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)
