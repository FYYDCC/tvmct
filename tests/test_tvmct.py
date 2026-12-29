"""End-to-end checks for the published YAML configurations, without model downloads."""

from pathlib import Path

import pytest
import torch
import yaml

from dcrope.attention import route_tau
from dcrope.config import DCRoPEConfig
from dcrope.context import DCContext
from dcrope.generate import ReusablePrefixDecoder
from dcrope.patch import remove_dcrope
from dcrope.positions import KIND_AUDIO, KIND_TEXT, KIND_VISION
from tests.test_tau_route import _full_forward
from tests.test_tau_variants import _encode


def config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    return DCRoPEConfig.from_dict(yaml.safe_load(path.read_text(encoding="utf-8"))["dcrope"])


@pytest.mark.parametrize("name,mask,kernel", [
    ("rf_off_host", False, False),
    ("rf_split_host_TVM", True, False),
    ("rf_split_host_ACT", False, True),
    ("rf_split_host_TVMCT", True, True),
])
def test_configs(name, mask, kernel):
    cfg = config(name)
    assert cfg.vision_clock == "host" and cfg.audio_pos == "time"
    assert cfg.text_video_t_mask == mask
    assert tuple(cfg.cotime_periods) == (tuple(2**i for i in range(1, 11)) if kernel else ())


@pytest.mark.parametrize("strength", [0., 0.5, 1.])
def test_joint_score_and_gradient(strength):
    torch.manual_seed(7)
    cfg = config("rf_split_host_TVMCT")
    ctx = DCContext(cfg)
    t, a, v = KIND_TEXT, KIND_AUDIO, KIND_VISION
    kinds = torch.tensor([t, a, v, v, a, t])
    seconds = torch.tensor([0., 0., 0., 4., 4.12, 5.])
    length = len(kinds)
    q = torch.randn(1, 4, length, 128)
    k = torch.randn(1, 2, length, 128)
    coef = torch.randn(1, 4, 2, 10, 2, requires_grad=True)
    ctx.q_kind = kinds[None]
    ctx.q_mask_scale = strength
    ctx.extra.update(mrope_section=[16, 24, 24],
                     route_cur=(torch.zeros(1, length, 8), seconds[None]),
                     param={"dc_cotime": coef}.__getitem__)
    qr, kr, _ = route_tau(ctx, 0, q, k, k)

    def scores(x, y):
        return (x @ y.repeat_interleave(2, dim=1).transpose(-2, -1)) / 128**0.5

    def pair(src, dst):
        return (kinds[:, None] == src) & (kinds[None, :] == dst)

    temporal = [*range(16), *range(64, 80)]
    expected = scores(q, k) - strength * pair(t, v) * scores(q[..., temporal], k[..., temporal])
    delta = seconds[:, None] - seconds[None, :]
    for d, (src, dst) in enumerate(((a, v), (v, a))):
        for f, period in enumerate(cfg.cotime_periods):
            angle = delta * (2 * torch.pi / period)
            x, y = coef[0, :, d, f].detach().unbind(-1)
            expected += pair(src, dst) * (x[:, None, None] * angle.cos() - y[:, None, None] * angle.sin())
    actual = scores(qr, kr)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    actual.square().sum().backward()
    assert (coef.grad.abs().sum(dim=(0, 1, 3, 4)) > 0).all()


def test_tvmct_cached_decode(tiny_thinker):
    model, enc = _encode(tiny_thinker, config("rf_split_host_TVMCT"), full=True)
    try:
        with torch.no_grad():
            assert not model.text_model.dc_cotime.any()
            model.text_model.dc_cotime.normal_(std=0.1)
            decoder = ReusablePrefixDecoder(model, enc)
            suffix = torch.tensor([11, 12, 13])
            tokens = decoder.decode(suffix, max_new_tokens=3, eos_token_ids={-1}).tokens
            full = _full_forward(model, enc, torch.cat([suffix, torch.tensor(tokens[:-1])]))
            assert full[-len(tokens):].argmax(-1).tolist() == tokens
    finally:
        remove_dcrope(tiny_thinker)
