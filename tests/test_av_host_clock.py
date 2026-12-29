"""av_host_clock: audio x video pairs score the t-band at the video's host timestamp, every other pair keeps the
ordinal vision clock."""

import dataclasses

import pytest
import torch

from dcrope.attention import route_tau
from dcrope.config import DCRoPEConfig
from dcrope.context import DCContext
from dcrope.diag import apply_clock_diag
from dcrope.generate import ReusablePrefixDecoder
from dcrope.patch import remove_dcrope
from dcrope.positions import KIND_AUDIO, KIND_TEXT, KIND_VISION, Segment, build_positions
from tests.test_tau_route import BASE, PERIODS, _rot
from tests.test_tau_variants import _encode

AV = {**BASE, "split_vision_t": "ordinal", "tau_route": "host", "cotime_periods": PERIODS, "av_host_clock": True}


def test_config_needs_ordinal_host_route():
    DCRoPEConfig.from_dict(AV)
    for bad in ({"tau_route": "all"}, {"split_vision_t": "host"}, {"audio_pos": "ordinal"}):
        with pytest.raises(ValueError):
            DCRoPEConfig.from_dict({**AV, **bad})


def test_route_scores_match_pairwise_reference():
    torch.manual_seed(0)
    B, H, Hkv, L, D, nt = 1, 4, 2, 9, 64, 8
    cfg = DCRoPEConfig.from_dict({**AV, "cotime_periods": ()})
    ctx = DCContext(cfg)
    kind = torch.tensor([[KIND_TEXT, KIND_VISION, KIND_AUDIO, KIND_VISION, KIND_AUDIO, KIND_AUDIO, KIND_VISION,
                          KIND_TEXT, KIND_TEXT]], dtype=torch.int8)
    ang = torch.rand(B, L, D // 2) * 50
    extra = torch.zeros(B, L, D // 2)
    extra[..., :nt] = torch.rand(B, L, nt) * 30 * (kind == KIND_VISION)[..., None]
    q0, k0, v = torch.randn(B, H, L, D), torch.randn(B, Hkv, L, D), torch.randn(B, Hkv, L, D)
    ctx.q_kind = kind
    ctx.extra["route_cur"] = (torch.zeros(B, L, 8), torch.zeros(B, L), extra[..., :nt])
    q, k, vp = route_tau(ctx, 0, _rot(q0, ang[:, None]), _rot(k0, ang[:, None]), v)
    rep = lambda x: x.repeat_interleave(H // Hkv, 1)  # noqa: E731
    got = q @ rep(k).transpose(-1, -2)
    kd = kind[0]
    cross = ((kd == KIND_AUDIO)[:, None] & (kd == KIND_VISION)[None, :]) | ((kd == KIND_VISION)[:, None] & (kd == KIND_AUDIO)[None, :])
    plain = _rot(q0, ang[:, None]) @ rep(_rot(k0, ang[:, None])).transpose(-1, -2)
    host = _rot(q0, (ang + extra)[:, None]) @ rep(_rot(k0, (ang + extra)[:, None])).transpose(-1, -2)
    ref = torch.where(cross, host, plain)
    assert torch.allclose(got, ref, atol=1e-4)
    assert cross.any() and not torch.allclose(host[..., cross], plain[..., cross], atol=1e-2)
    assert torch.equal(vp[..., :D], v) and not vp[..., D:].any()


def test_av_dt_is_host_minus_ordinal(tiny_thinker):
    host = _encode(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    av = _encode(tiny_thinker, DCRoPEConfig.from_dict(AV))
    vis = av.pack.kind == KIND_VISION
    aud = av.pack.kind == KIND_AUDIO
    assert vis.any() and aud.any() and av.pack.av_dt[vis].abs().sum() > 0
    assert not av.pack.av_dt[~vis].any()
    assert torch.equal(av.pack.position_ids[:, aud], host.pack.position_ids[:, aud])
    assert torch.equal(av.pack.position_ids[0, vis].float() + av.pack.av_dt[vis], host.pack.position_ids[0, vis].float())


def test_vision_stretch_moves_both_video_clocks(tiny_thinker):
    enc = _encode(tiny_thinker, DCRoPEConfig.from_dict(AV))
    cfg = DCRoPEConfig.from_dict({**AV, "diag_vision_stretch": 0.8, "diag_vision_shift_sec": 2.0})
    p = enc.pack
    rate = torch.where(p.kind == KIND_VISION, 1.0 / 2.0, 0.0)
    q = apply_clock_diag(p, rate, cfg)
    vis = p.kind == KIND_VISION
    host0 = p.position_ids[0, vis].double() + p.av_dt[vis].double()
    host1 = q.position_ids[0, vis].double() + q.t_frac[vis].double() + q.av_dt[vis].double()
    assert torch.allclose(host1, host0.min() + 0.8 * (host0 - host0.min()) + 2.0 * 25, atol=1e-3)


def _logits(tiny_thinker, cfg, drop=None):
    model, enc = _encode(tiny_thinker, cfg, full=True)
    try:
        if drop is not None:
            keep = enc.pack.kind != drop
            enc = dataclasses.replace(enc, embeds=enc.embeds[keep], labels=enc.labels[keep], pack=dataclasses.replace(
                enc.pack, **{f: getattr(enc.pack, f)[..., keep] for f in ("position_ids", "tau", "dur", "tau_prime", "kind")},
                av_dt=enc.pack.av_dt[keep] if enc.pack.av_dt is not None else None))
        packed = model.collate_encoded([enc])
        packed.pop("labels")
        with torch.no_grad():
            return model.run_text_model(packed).logits[0]
    finally:
        remove_dcrope(tiny_thinker)


def test_starts_at_off_visord_without_cross_modal_pairs(tiny_thinker):
    visord = DCRoPEConfig(mode="off", audio_pos="time", off_vision_t="ordinal")
    av = DCRoPEConfig.from_dict(AV)
    for drop in (KIND_AUDIO, KIND_VISION):
        assert torch.allclose(_logits(tiny_thinker, av, drop), _logits(tiny_thinker, visord, drop), atol=1e-5)
    assert not torch.allclose(_logits(tiny_thinker, av), _logits(tiny_thinker, visord), atol=1e-3)


def test_decode_matches_full_forward(tiny_thinker):
    model, enc = _encode(tiny_thinker, DCRoPEConfig.from_dict(AV), full=True)
    try:
        torch.manual_seed(1)
        with torch.no_grad():
            model.text_model.dc_cotime.normal_()
        dec = ReusablePrefixDecoder(model, enc)
        suf = torch.tensor([11, 12, 13])
        toks = dec.decode(suf, max_new_tokens=3, eos_token_ids={-1}).tokens
        text_ids = torch.cat([suf, torch.tensor(toks[:-1])])
        pre = model.collate_encoded([enc])
        pre.pop("labels")
        p = enc.pack
        sp = build_positions([Segment("text", text_ids.numel())], model.cfg.tau_warp, vision_t=model.vision_t,
                             n_start=p.next_n, tau_start=float(p.tau[-1]), tau_prime_start=float(p.tau_prime[-1]))
        dev, n = model.device, text_ids.numel()
        packed = {
            "inputs_embeds": torch.cat([pre["inputs_embeds"], model.embed_text(text_ids.to(dev))[None]], 1),
            "position_ids": torch.cat([pre["position_ids"], sp.position_ids[:, None].to(dev)], 2),
            "tau": torch.cat([pre["tau"], sp.tau[None].to(dev)], 1),
            "tau_prime": torch.cat([pre["tau_prime"], sp.tau_prime[None].to(dev)], 1),
            "kind": torch.cat([pre["kind"], torch.full((1, n), KIND_TEXT, dtype=pre["kind"].dtype, device=dev)], 1),
            "av_dt": torch.cat([pre["av_dt"], torch.zeros(1, n, device=dev)], 1),
            "attention_mask": None,
        }
        with torch.no_grad():
            full = model.run_text_model(packed).logits[0]
        assert full[-len(toks):].argmax(-1).tolist() == toks
    finally:
        remove_dcrope(tiny_thinker)
