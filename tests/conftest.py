"""Tiny random Qwen2.5-Omni Thinker for CPU tests. Geometry mirrors the 7B host where it matters:
head_dim 64 -> 32 pairs, mrope_section [16, 8, 8] (t-band = 16 pairs, so the 8+8 split applies unchanged)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")


@pytest.fixture(scope="session")
def tiny_thinker():
    from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration

    torch.manual_seed(0)
    hidden = 256
    cfg = Qwen2_5OmniThinkerConfig(
        audio_config=dict(
            num_mel_bins=128, encoder_layers=1, encoder_attention_heads=4, encoder_ffn_dim=128, d_model=64,
            n_window=100, output_dim=hidden, max_source_positions=1500,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=hidden, window_size=112,
            fullatt_block_indexes=[0],
        ),
        text_config=dict(
            vocab_size=1024, hidden_size=hidden, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=4096,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0, "mrope_section": [16, 8, 8]},
        ),
        audio_token_index=1000, image_token_index=1001, video_token_index=1002,
        audio_start_token_id=1003, audio_end_token_id=1004,
    )
    # the real checkpoint's config.json carries these; get_rope_index reads them
    cfg.vision_start_token_id = 1005
    cfg.vision_end_token_id = 1006
    cfg.text_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"
    model = Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@pytest.fixture
def dc_cfg():
    from dcrope.config import DCRoPEConfig

    c = DCRoPEConfig(mode="bias")
    c.compressor.kind = "none"
    c.compressor.threshold_range = None
    return c


def random_audio_feats(T: int, D: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # piecewise-constant + noise so the similarity compressor has something to merge
    base = torch.randn(max(T // 5, 1), D, generator=g).repeat_interleave(5, 0)[:T]
    return base + 0.05 * torch.randn(T, D, generator=g)
