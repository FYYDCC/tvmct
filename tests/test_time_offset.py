"""A clip cut at absolute time s: tau shifts by s everywhere; host-time positions shift by s x 25, ordinal ones do not."""

import pytest
import torch

from dcrope.config import DCRoPEConfig
from dcrope.model import DCRoPEThinker
from dcrope.patch import remove_dcrope
from dcrope.positions import KIND_TEXT
from tests.conftest import random_audio_feats


def _av_pieces(cfg, g):
    prefix = torch.randint(5, 900, (5,), generator=g)
    suffix = torch.randint(5, 900, (4,), generator=g)
    av_bos = torch.tensor([cfg.vision_start_token_id, cfg.audio_start_token_id])
    av_eos = torch.tensor([cfg.audio_end_token_id, cfg.vision_end_token_id])
    pieces = [
        {"type": "text", "ids": prefix, "labels": None},
        {"type": "text", "ids": av_bos, "labels": None, "parallel_position": True},
    ]
    for video_chunk, audio_chunk in zip([(0, 4), (4, 8), (8, 12)], [(0, 50), (50, 100), (100, 150)]):
        pieces.append({"type": "vision", "video_idx": 0, "start": video_chunk[0], "end": video_chunk[1], "group": 0})
        pieces.append({"type": "audio", "audio_idx": 0, "start": audio_chunk[0], "end": audio_chunk[1], "group": 0})
    pieces += [
        {"type": "text", "ids": av_eos, "labels": None, "parallel_position": True},
        {"type": "text", "ids": suffix, "labels": suffix},
    ]
    return pieces


@pytest.mark.parametrize("mode", ["off", "split"])
def test_time_offset_shifts_tau_and_only_host_positions(tiny_thinker, mode):
    cfg = DCRoPEConfig(mode=mode)
    model = DCRoPEThinker(tiny_thinker, cfg, strict_version=False)
    hidden = tiny_thinker.config.text_config.hidden_size
    g = torch.Generator().manual_seed(5)
    pieces = _av_pieces(tiny_thinker.config, g)
    audio = random_audio_feats(150, hidden, 5)
    video = torch.randn(12, hidden, generator=g)
    grid, spg, offset = torch.tensor([3, 4, 4]), 2.0, 312.0

    def encode(time_offset):
        return model.encode_sample(pieces, [audio], [video], [grid], [spg], view="full", time_offset=time_offset).pack

    base, shifted = encode(0.0), encode(offset)
    remove_dcrope(tiny_thinker)
    media = base.kind != KIND_TEXT
    first_media = int(media.nonzero()[0])
    assert torch.allclose(shifted.tau[first_media:], base.tau[first_media:] + offset)
    assert torch.allclose(shifted.tau_prime[first_media:], base.tau_prime[first_media:] + offset)
    # the prompt before the media is the session-start anchor: RoPE sees the offset only relative to it
    assert torch.equal(shifted.tau[:first_media], base.tau[:first_media])
    assert torch.equal(shifted.tau_prime[:first_media], base.tau_prime[:first_media])
    delta = shifted.position_ids - base.position_ids
    if mode == "off":
        assert torch.equal(delta[0, first_media:], torch.full_like(delta[0, first_media:], round(offset * 25)))
        assert torch.equal(delta[:, :first_media], torch.zeros_like(delta[:, :first_media]))
    else:
        assert torch.equal(delta, torch.zeros_like(delta)), "split keeps clip-relative ordinals"


def test_clip_start_adds_virtual_timeline_shift():
    from dcrope.data.dataset import clip_start

    assert clip_start({"videos": [{"path": "a.mp4"}]}) == 0.0
    assert clip_start({"videos": [{"path": "a.mp4", "video_start": 12.5}]}) == 12.5
    assert clip_start({"videos": [{"path": "a.mp4", "video_start": 12.5, "time_shift": 600.0}]}) == 612.5


def test_session_anchor_is_identity_at_zero_offset_and_unwarped_across_the_jump():
    from dcrope.config import TauWarpConfig
    from dcrope.positions import Segment, build_positions

    warp = TauWarpConfig()
    tau = torch.arange(10).float() + 0.5

    def pack(**kw):
        start = kw.get("tau_start", 0.0)
        segs = [
            Segment("text", 4),
            Segment("audio", 10, tau=tau + start, dur=torch.ones(10)),
            Segment("text", 3),
        ]
        return build_positions(segs, warp, vision_t="ordinal", **kw)

    legacy, anchored = pack(), pack(session_start=0.0)
    assert torch.equal(legacy.tau, anchored.tau) and torch.allclose(legacy.tau_prime, anchored.tau_prime)
    far = pack(session_start=0.0, tau_start=900.0)
    assert torch.equal(far.tau_prime[:4], torch.zeros(4))
    assert torch.allclose(far.tau_prime[4:], legacy.tau_prime[4:] + 900.0)
