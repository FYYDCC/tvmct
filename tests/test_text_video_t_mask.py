"""text_video_t_mask: text queries x video keys drop the t-section; every other pair is the host."""

import pytest
import torch

from dcrope.attention import route_tau
from dcrope.config import DCRoPEConfig
from dcrope.context import DCContext
from dcrope.generate import ReusablePrefixDecoder
from dcrope.patch import remove_dcrope
from dcrope.positions import KIND_AUDIO, KIND_TEXT, KIND_VISION
from tests.test_av_host_clock import _logits
from tests.test_tau_route import BASE, _full_forward, _rot
from tests.test_tau_variants import _encode

TV = {**BASE, "split_vision_t": "host", "tau_route": "host", "text_video_t_mask": True}


def test_config():
    DCRoPEConfig.from_dict(TV)
    for bad in ({"tau_route": "all"}, {"split_vision_t": "ordinal"}):
        with pytest.raises(ValueError):
            DCRoPEConfig.from_dict({**TV, **bad})


@pytest.mark.parametrize("scale", [1.0, 0.4])
def test_route_scores_match_pairwise_reference(scale):
    torch.manual_seed(0)
    B, H, Hkv, L, D, nt = 1, 4, 2, 9, 64, 8
    ctx = DCContext(DCRoPEConfig.from_dict(TV))
    kind = torch.tensor([[KIND_TEXT, KIND_VISION, KIND_AUDIO, KIND_VISION, KIND_TEXT, KIND_AUDIO, KIND_VISION,
                          KIND_TEXT, KIND_TEXT]], dtype=torch.int8)
    ang = torch.rand(B, L, D // 2) * 50
    q0, k0, v = torch.randn(B, H, L, D), torch.randn(B, Hkv, L, D), torch.randn(B, Hkv, L, D)
    q_h, k_h = _rot(q0, ang[:, None]), _rot(k0, ang[:, None])
    ctx.q_kind = kind
    ctx.q_mask_scale = scale
    ctx.extra["mrope_section"] = [nt, 12, 12]
    ctx.extra["route_cur"] = (torch.zeros(B, L, 8), torch.zeros(B, L))
    q, k, vp = route_tau(ctx, 0, q_h, k_h, v)
    rep = lambda x: x.repeat_interleave(H // Hkv, 1)  # noqa: E731
    got = q @ rep(k).transpose(-1, -2)
    tb = list(range(nt)) + list(range(D // 2, D // 2 + nt))
    full = q_h @ rep(k_h).transpose(-1, -2)
    t_only = q_h[..., tb] @ rep(k_h)[..., tb].transpose(-1, -2)
    kd = kind[0]
    tv = ((kd == KIND_TEXT)[:, None] & (kd == KIND_VISION)[None, :]).float()
    assert torch.allclose(got, full - scale * tv * t_only, atol=1e-4)
    assert torch.equal(vp[..., :D], v) and not vp[..., D:].any()


def test_starts_at_the_host_and_only_moves_text_after_video(tiny_thinker):
    host = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    model, enc = _encode(tiny_thinker, DCRoPEConfig.from_dict(TV), full=True)
    try:
        packed = model.collate_encoded([enc])
        packed.pop("labels")
        out = {}
        for scale in (0.0, 1.0):
            model.ctx.q_mask_scale = scale
            with torch.no_grad():
                out[scale] = model.run_text_model(dict(packed)).logits[0]
    finally:
        remove_dcrope(tiny_thinker)
    assert torch.allclose(out[0.0], host, atol=1e-5)
    kind = enc.pack.kind
    first_video = int((kind == KIND_VISION).nonzero().min())
    later_text = (kind == KIND_TEXT) & (torch.arange(len(kind)) > first_video)
    assert later_text.any()
    assert torch.allclose(out[1.0][~later_text], host[~later_text], atol=1e-5)
    assert not torch.allclose(out[1.0][later_text], host[later_text], atol=1e-3)


def test_decode_matches_full_forward(tiny_thinker):
    model, enc = _encode(tiny_thinker, DCRoPEConfig.from_dict(TV), full=True)
    try:
        dec = ReusablePrefixDecoder(model, enc)
        suf = torch.tensor([11, 12, 13])
        toks = dec.decode(suf, max_new_tokens=3, eos_token_ids={-1}).tokens
        full = _full_forward(model, enc, torch.cat([suf, torch.tensor(toks[:-1])]))
        assert full[-len(toks):].argmax(-1).tolist() == toks
    finally:
        remove_dcrope(tiny_thinker)
