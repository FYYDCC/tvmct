"""tau_route: only the routed (query kind, key kind) pairs see tau' on the split band; all others see the host."""

import types

import pytest
import torch

from dcrope.attention import route_tau
from dcrope.config import DCRoPEConfig
from dcrope.context import DCContext
from dcrope.generate import ReusablePrefixDecoder
from dcrope.positions import KIND_AUDIO, KIND_TEXT, KIND_VISION
from tests.test_tau_variants import _encode

TAU = {"num_bands": 8, "min_period_sec": 30.0, "max_segment_sec": 0.64, "max_session_sec": 1800.0}
BASE = {"mode": "split", "audio_pos": "time", "split_vision_t": "host", "split_band_start": 8, "tau_freq": TAU}


def _rot(x, ang):
    """Rotate pairs (j, j + D/2) of x [..., D] by ang [..., D/2]."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x2 * ang.cos() + x1 * ang.sin()], -1)


@pytest.mark.parametrize("route", ["text_media", "text_query"])
def test_route_scores_match_pairwise_reference(route):
    torch.manual_seed(0)
    B, H, L, D, s, K = 1, 2, 7, 64, 8, 8
    cfg = DCRoPEConfig.from_dict({**BASE, "tau_route": route})
    ctx = DCContext(cfg)
    kind = torch.tensor([[KIND_TEXT, KIND_VISION, KIND_AUDIO, KIND_TEXT, KIND_AUDIO, KIND_TEXT, KIND_TEXT]], dtype=torch.int8)
    host = torch.rand(B, L, D // 2) * 50
    tau = host.clone()
    tau[..., s : s + K] = torch.rand(B, L, K) * 9
    q0, k0, v = torch.randn(B, H, L, D), torch.randn(B, H, L, D), torch.randn(B, H, L, D)
    q_h, k_h = _rot(q0, host[:, None]), _rot(k0, host[:, None])
    q_t, k_t = _rot(q0, tau[:, None]), _rot(k0, tau[:, None])
    ctx.q_kind = kind
    ctx.extra["route_cur"] = (tau[..., s : s + K] - host[..., s : s + K], torch.zeros(B, L))
    q, k, vp = route_tau(ctx, 0, q_h, k_h, v)
    got = q @ k.transpose(-1, -2)
    text = kind[0] == KIND_TEXT
    use_tau = text[:, None] & (~text[None, :] if route == "text_media" else torch.ones(L, dtype=torch.bool)[None, :])
    ref = torch.where(use_tau, q_t @ k_t.transpose(-1, -2), q_h @ k_h.transpose(-1, -2))
    assert torch.allclose(got, ref, atol=1e-4)
    assert use_tau.any() and (~use_tau).any()
    assert torch.equal(vp[..., :D], v) and not vp[..., D:].any()


PERIODS = [2.0, 8.0, 64.0]


@pytest.mark.parametrize("route", ["host", "add_text_media"])
def test_additive_scores_match_pairwise_reference(route):
    torch.manual_seed(0)
    B, H, Hkv, L, D, s, K = 1, 4, 2, 8, 64, 8, 8
    cfg = DCRoPEConfig.from_dict({**BASE, "tau_route": route, "cotime_periods": PERIODS})
    ctx = DCContext(cfg)
    kind = torch.tensor([[KIND_TEXT, KIND_VISION, KIND_AUDIO, KIND_AUDIO, KIND_VISION, KIND_AUDIO, KIND_TEXT, KIND_TEXT]],
                        dtype=torch.int8)
    host = torch.rand(B, L, D // 2) * 50
    tau = host.clone()
    tau[..., s : s + K] = torch.rand(B, L, K) * 9
    sec = torch.rand(B, L) * 40
    q0, k0, v = torch.randn(B, H, L, D), torch.randn(B, Hkv, L, D), torch.randn(B, Hkv, L, D)
    q_h, k_h = _rot(q0, host[:, None]), _rot(k0, host[:, None])
    band = list(range(s, s + K)) + list(range(D // 2 + s, D // 2 + s + K))
    q_t, k_t = _rot(q0, tau[:, None])[..., band], _rot(k0, tau[:, None])[..., band]
    params = {"dc_gate": torch.randn(1, H), "dc_cotime": torch.randn(1, H, 2, len(PERIODS), 2)}
    ctx.q_kind = kind
    ctx.extra["route_cur"] = (tau[..., s : s + K] - host[..., s : s + K], sec)
    ctx.extra["param"] = params.__getitem__
    q, k, vp = route_tau(ctx, 0, q_h, k_h, v)
    rep = lambda x: x.repeat_interleave(H // Hkv, 1)  # noqa: E731
    got = q @ rep(k).transpose(-1, -2)
    ref = q_h @ rep(k_h).transpose(-1, -2)
    kd = kind[0]
    if route == "add_text_media":
        tm = ((kd == KIND_TEXT)[:, None] & (kd != KIND_TEXT)[None, :]).float()
        ref = ref + params["dc_gate"][0].view(1, H, 1, 1) * tm * (q_t @ rep(k_t).transpose(-1, -2))
    dt = sec[0][:, None] - sec[0][None, :]
    for d, (qk, kk) in enumerate(((KIND_AUDIO, KIND_VISION), (KIND_VISION, KIND_AUDIO))):
        on = ((kd == qk)[:, None] & (kd == kk)[None, :]).float()
        for f, p in enumerate(PERIODS):
            a, b = params["dc_cotime"][0, :, d, f, 0], params["dc_cotime"][0, :, d, f, 1]
            w = 2 * torch.pi / p
            kern = a.view(H, 1, 1) * torch.cos(w * dt) - b.view(H, 1, 1) * torch.sin(w * dt)
            ref = ref + D**0.5 * on * kern
    assert torch.allclose(got, ref, atol=1e-3)
    assert torch.equal(vp[..., :D], v) and not vp[..., D:].any()


def test_route_needs_plain_split():
    for extra in ({"mode": "off"}, {"tau_text_q_mask": True}, {"tau_audio_q_mask": True}, {"diag_tau_mask": "ak"}):
        with pytest.raises(ValueError):
            DCRoPEConfig.from_dict({**BASE, "tau_route": "text_media", **extra})
    with pytest.raises(ValueError):
        DCRoPEConfig.from_dict({**BASE, "cotime_periods": PERIODS})


ADDITIVE = [{"tau_route": "host", "cotime_periods": PERIODS}, {"tau_route": "add_text_media"},
            {"tau_route": "add_text_media", "cotime_periods": PERIODS}]


@pytest.mark.parametrize("extra", ADDITIVE)
def test_additive_starts_at_the_host_and_learns(tiny_thinker, extra):
    from dcrope.patch import remove_dcrope

    off, _, _ = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    remove_dcrope(tiny_thinker)
    model, enc = _encode(tiny_thinker, DCRoPEConfig.from_dict({**BASE, **extra}), full=True)
    try:
        packed = model.collate_encoded([enc])
        packed.pop("labels")
        logits = model.run_text_model(packed).logits[0]
        assert torch.allclose(logits, off, atol=1e-5)
        logits.float().logsumexp(-1).sum().backward()
        names = ["dc_gate"] * (extra["tau_route"] == "add_text_media") + ["dc_cotime"] * ("cotime_periods" in extra)
        for name in names:
            grad = getattr(model.text_model, name).grad
            assert grad is not None and grad.abs().sum() > 0, name
    finally:
        remove_dcrope(tiny_thinker)


def test_additive_dc_state_roundtrip(tiny_thinker, tmp_path):
    from dcrope.patch import remove_dcrope

    cfg = DCRoPEConfig.from_dict({**BASE, **ADDITIVE[2]})
    model, enc = _encode(tiny_thinker, cfg, full=True)
    try:
        with torch.no_grad():
            model.text_model.dc_gate.normal_()
            model.text_model.dc_cotime.normal_()
        saved = {n: getattr(model.text_model, n).clone() for n in ("dc_gate", "dc_cotime")}
        model.save_dc_state(str(tmp_path / "dc_state.pt"))
        with torch.no_grad():
            model.text_model.dc_gate.zero_()
            model.text_model.dc_cotime.zero_()
        state = torch.load(tmp_path / "dc_state.pt")
        assert DCRoPEConfig.from_dict(state["cfg"]) == cfg
        model.load_dc_state(str(tmp_path / "dc_state.pt"))
        for n, t in saved.items():
            assert torch.equal(getattr(model.text_model, n), t)
    finally:
        remove_dcrope(tiny_thinker)


def _logits(tiny_thinker, cfg):
    model, enc = _encode(tiny_thinker, cfg, full=True)
    packed = model.collate_encoded([enc])
    packed.pop("labels")
    with torch.no_grad():
        return model.run_text_model(packed).logits[0], enc.pack, model


def test_text_media_route_keeps_host_before_the_last_media_token(tiny_thinker):
    from dcrope.patch import remove_dcrope

    off, pack, m = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    remove_dcrope(tiny_thinker)
    routed, _, m = _logits(tiny_thinker, DCRoPEConfig.from_dict({**BASE, "tau_route": "text_media"}))
    remove_dcrope(tiny_thinker)
    plain, _, m = _logits(tiny_thinker, DCRoPEConfig.from_dict(BASE))
    remove_dcrope(tiny_thinker)
    media = (pack.kind != KIND_TEXT).nonzero().flatten()
    last = int(media.max())
    assert last + 1 < pack.length, "fixture needs text after the media"
    assert torch.allclose(routed[: last + 1], off[: last + 1], atol=1e-5)
    assert not torch.allclose(routed[last + 1 :], off[last + 1 :], atol=1e-3)
    assert not torch.allclose(plain[: last + 1], off[: last + 1], atol=1e-3)


def test_host_route_with_ordinal_vision_starts_at_off_visord(tiny_thinker):
    from dcrope.patch import remove_dcrope

    off, _, _ = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time", off_vision_t="ordinal"))
    remove_dcrope(tiny_thinker)
    host, _, _ = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    remove_dcrope(tiny_thinker)
    cfg = {**BASE, "split_vision_t": "ordinal", "tau_route": "host", "cotime_periods": PERIODS}
    routed, _, _ = _logits(tiny_thinker, DCRoPEConfig.from_dict(cfg))
    remove_dcrope(tiny_thinker)
    assert torch.allclose(routed, off, atol=1e-5)
    assert not torch.allclose(off, host, atol=1e-3)


@pytest.mark.parametrize("extra", [{"tau_route": "all"}, {"tau_route": "all", "cotime_periods": PERIODS}])
def test_all_route_starts_at_the_plain_split(tiny_thinker, extra):
    from dcrope.patch import remove_dcrope

    plain, _, _ = _logits(tiny_thinker, DCRoPEConfig.from_dict(BASE))
    remove_dcrope(tiny_thinker)
    model, enc = _encode(tiny_thinker, DCRoPEConfig.from_dict({**BASE, **extra}), full=True)
    try:
        packed = model.collate_encoded([enc])
        packed.pop("labels")
        logits = model.run_text_model(packed).logits[0]
        assert torch.allclose(logits, plain, atol=1e-5)
        if "cotime_periods" in extra:
            logits.float().logsumexp(-1).sum().backward()
            assert model.text_model.dc_cotime.grad.abs().sum() > 0
    finally:
        remove_dcrope(tiny_thinker)


@pytest.mark.parametrize("extra", [{"tau_route": "text_media"}, {"tau_route": "text_query"}, ADDITIVE[2],
                                   {"tau_route": "all", "cotime_periods": PERIODS}])
def test_route_decode_matches_full_forward(tiny_thinker, extra):
    from dcrope.patch import remove_dcrope

    cfg = DCRoPEConfig.from_dict({**BASE, **extra})
    model, enc = _encode(tiny_thinker, cfg, full=True)
    try:
        torch.manual_seed(1)
        with torch.no_grad():
            for name in ("dc_gate", "dc_cotime"):
                if hasattr(model.text_model, name):
                    getattr(model.text_model, name).normal_()
        dec = ReusablePrefixDecoder(model, enc)
        eos = {-1}
        suffixes = [torch.tensor([11, 12, 13]), torch.tensor([21, 22])]
        firsts = []
        for suf in suffixes + suffixes[:1]:
            r = dec.decode(suf, max_new_tokens=3, eos_token_ids=eos)
            firsts.append(r.tokens)
        assert firsts[0] == firsts[2], "decoding a suffix again after another one must give the same tokens"
        for suf, toks in zip(suffixes, firsts):
            full = _full_forward(model, enc, torch.cat([suf, torch.tensor(toks[:-1])]))
            assert full[-len(toks):].argmax(-1).tolist() == toks
    finally:
        remove_dcrope(tiny_thinker)


def _full_forward(model, enc, text_ids):
    """One cache-free forward over prefix + text_ids with the positions the decoder uses."""
    from dcrope.positions import Segment, build_positions

    pre = model.collate_encoded([enc])
    pre.pop("labels")
    p = enc.pack
    suf = build_positions([Segment("text", text_ids.numel())], model.cfg.tau_warp, vision_t=model.vision_t,
                          n_start=p.next_n, tau_start=float(p.tau[-1]), tau_prime_start=float(p.tau_prime[-1]))
    dev = model.device
    packed = {
        "inputs_embeds": torch.cat([pre["inputs_embeds"], model.embed_text(text_ids.to(dev))[None]], 1),
        "position_ids": torch.cat([pre["position_ids"], suf.position_ids[:, None].to(dev)], 2),
        "tau": torch.cat([pre["tau"], suf.tau[None].to(dev)], 1),
        "tau_prime": torch.cat([pre["tau_prime"], suf.tau_prime[None].to(dev)], 1),
        "kind": torch.cat([pre["kind"], torch.full((1, text_ids.numel()), KIND_TEXT, dtype=pre["kind"].dtype, device=dev)], 1),
        "attention_mask": None,
    }
    with torch.no_grad():
        return model.run_text_model(packed).logits[0]
