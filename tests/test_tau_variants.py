"""tau' variants (A: audio off the tau' band, B: video band limit + span, C: text queries off the tau' band) and the
order / stretch / desync diagnostics. Defaults must reproduce the rf model exactly."""

import math
import types

import pytest
import torch

from dcrope.attention import dcrope_sdpa_attention_forward, mask_tau_key, mask_tau_query, tau_band_dims
from dcrope.config import DCRoPEConfig, TauFreqConfig
from dcrope.context import DCContext
from dcrope.diag import desync_mel, media_order
from dcrope.model import DCRoPEThinker
from dcrope.patch import remove_dcrope
from dcrope.positions import KIND_AUDIO, KIND_TEXT, KIND_VISION
from dcrope.rotary import dc_freqs
from dcrope.tau import tau_inv_freq
from tests.conftest import random_audio_feats
from tests.test_time_offset import _av_pieces

SPG = 2.0
CLOCK = {"mode": "split", "audio_pos": "time", "split_vision_t": "scaled", "vision_t_sec": 4.0}


def _encode(tiny_thinker, cfg, full=False):
    model = DCRoPEThinker(tiny_thinker, cfg, strict_version=False)
    hidden = tiny_thinker.config.text_config.hidden_size
    g = torch.Generator().manual_seed(5)
    pieces = _av_pieces(tiny_thinker.config, g)
    audio = random_audio_feats(150, hidden, 5)
    video = torch.randn(12, hidden, generator=g)
    enc = model.encode_sample(pieces, [audio], [video], [torch.tensor([3, 4, 4])], [SPG], view="full")
    if full:
        return model, enc
    remove_dcrope(tiny_thinker)
    return enc


def _logits(tiny_thinker, cfg, scale=1.0):
    model, enc = _encode(tiny_thinker, cfg, full=True)
    try:
        packed = model.collate_encoded([enc])
        packed.pop("labels")
        model.ctx.q_mask_scale = scale
        with torch.no_grad():
            return model.run_text_model(packed).logits[0], enc.pack
    finally:
        remove_dcrope(tiny_thinker)


# ------------------------------------------------------------------------------------------- defaults = rf
def test_defaults_match_rf(tiny_thinker):
    a, pa = _logits(tiny_thinker, DCRoPEConfig(**CLOCK))
    assert pa.vision_spg is None
    cfg = DCRoPEConfig(**CLOCK)
    cfg.tau_q_mask_ramp_steps = 7  # inert without tau_text_q_mask
    b, _ = _logits(tiny_thinker, cfg, scale=0.3)
    assert torch.equal(a, b)


def test_variants_need_split():
    for kw in ({"tau_prime_scope": "vision_text"}, {"tau_video_band_limit": True}, {"tau_video_span": True},
               {"tau_text_q_mask": True}, {"tau_audio_q_mask": True}):
        with pytest.raises(ValueError):
            DCRoPEConfig(mode="off", **kw)
    with pytest.raises(AssertionError):
        DCRoPEConfig(**CLOCK, tau_prime_scope="audio")


# ------------------------------------------------------------------------------------------- A
def test_scope_vision_text_zeroes_audio_only(tiny_thinker):
    base = _encode(tiny_thinker, DCRoPEConfig(**CLOCK)).pack
    got = _encode(tiny_thinker, DCRoPEConfig(**CLOCK, tau_prime_scope="vision_text")).pack
    aud = base.kind == KIND_AUDIO
    assert torch.count_nonzero(got.tau_prime[aud]) == 0
    assert torch.equal(got.tau_prime[~aud], base.tau_prime[~aud])
    assert torch.equal(got.position_ids, base.position_ids)
    assert bool(base.tau_prime[base.kind == KIND_TEXT].max() > 0)  # text after the media keeps the media's end


# ------------------------------------------------------------------------------------------- B
def _freqs(tau_prime, spg, band_limit, span, start=8):
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
    inv_tau = tau_inv_freq(TauFreqConfig())
    pos = torch.zeros(3, 1, tau_prime.numel(), dtype=torch.long)
    return dc_freqs(inv, pos, tau_prime[None], inv_tau, start, True, vision_spg=spg[None],
                    video_band_limit=band_limit, video_span=span)[0, 0, :, start : start + 8], inv_tau


def test_band_limit_and_span_rotary():
    tau_prime = torch.tensor([3.0, 3.0, 5.0])
    spg = torch.tensor([0.0, 4.0, 2.0])  # text, video at 0.5 fps (4 s per grid), video at 1 fps
    plain, inv_tau = _freqs(tau_prime, spg, False, False)
    assert torch.allclose(plain, tau_prime[:, None] * inv_tau[None])
    period = 2 * math.pi / inv_tau
    lim, _ = _freqs(tau_prime, spg, True, False)
    for i in range(3):
        kill = (spg[i] > 0) & (period < 2 * spg[i])
        assert torch.all(lim[i][kill] == 0) and torch.equal(lim[i][~kill], plain[i][~kill])
    # 1 fps and 0.5 fps (2 / 4 s per grid) lose the 1.28 and 3.6 s bands, 0.25 fps (8 s) also the 10.2 s band
    assert int((period < 4.0).sum()) == 2 and int((period < 8.0).sum()) == 2 and int((period < 16.0).sum()) == 3
    sp, _ = _freqs(tau_prime, spg, False, True)
    odd = torch.arange(8) % 2 == 1
    assert torch.allclose(sp[:, ~odd], plain[:, ~odd])
    assert torch.allclose(sp[:, odd], plain[:, odd] + spg[:, None] * inv_tau[None, odd])
    both, _ = _freqs(tau_prime, spg, True, True)
    assert torch.all(both[1, :2] == 0) and torch.allclose(both[1, 3], plain[1, 3] + 4.0 * inv_tau[3])


def test_band_limit_pack_and_forward(tiny_thinker):
    cfg = DCRoPEConfig(**CLOCK, tau_video_band_limit=True, tau_video_span=True)
    pack = _encode(tiny_thinker, cfg).pack
    vis = pack.kind == KIND_VISION
    assert torch.all(pack.vision_spg[vis] == SPG) and torch.all(pack.vision_spg[~vis] == 0)
    a, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK))
    b, _ = _logits(tiny_thinker, cfg)
    assert not torch.allclose(a, b)


# ------------------------------------------------------------------------------------------- C
def test_band_dims_layout():
    ctx = DCContext(DCRoPEConfig(**CLOCK))
    assert tau_band_dims(ctx, 128).tolist() == list(range(8, 16)) + list(range(72, 80))


def _attn_case(scale, kind):
    ctx = DCContext(DCRoPEConfig(**CLOCK, tau_text_q_mask=True))
    ctx.q_mask_scale = scale
    ctx.q_kind = kind
    module = types.SimpleNamespace(dc_ctx=ctx, layer_idx=0, is_causal=True, num_key_value_groups=2, training=False)
    return ctx, module


def test_text_query_mask_kills_band_score():
    g = torch.Generator().manual_seed(0)
    B, H, L, D = 1, 4, 6, 64
    kind = torch.tensor([[KIND_TEXT, KIND_AUDIO, KIND_VISION, KIND_TEXT, KIND_AUDIO, KIND_TEXT]], dtype=torch.int8)
    q = torch.randn(B, H, L, D, generator=g)
    k = torch.randn(B, H // 2, L, D, generator=g)
    v = torch.randn(B, H // 2, L, D, generator=g)
    ctx, module = _attn_case(1.0, kind)
    band = tau_band_dims(ctx, D)
    mq = mask_tau_query(ctx, q)
    text = (kind[0] == KIND_TEXT)
    assert torch.all(mq[:, :, text][..., band] == 0)
    assert torch.equal(mq[:, :, ~text], q[:, :, ~text])
    other = torch.ones(D, dtype=torch.bool)
    other[band] = False
    assert torch.equal(mq[..., other], q[..., other])
    # changing the band of the keys cannot change any text query's output
    k2 = k.clone()
    k2[..., band] = torch.randn(B, H // 2, L, band.numel(), generator=g)
    o1, _ = dcrope_sdpa_attention_forward(module, q, k, v, None)
    o2, _ = dcrope_sdpa_attention_forward(module, q, k2, v, None)
    assert torch.allclose(o1[:, text], o2[:, text], atol=1e-6)
    assert not torch.allclose(o1[:, ~text], o2[:, ~text])
    # decode steps carry no kinds: every query is text
    ctx.q_kind = None
    assert torch.all(mask_tau_query(ctx, q)[..., band] == 0)
    # ramp
    ctx.q_mask_scale = 0.25
    ctx.q_kind = kind
    assert torch.allclose(mask_tau_query(ctx, q)[:, :, text][..., band], 0.75 * q[:, :, text][..., band])


def test_audio_query_mask():
    g = torch.Generator().manual_seed(1)
    B, H, L, D = 1, 4, 6, 64
    kind = torch.tensor([[KIND_TEXT, KIND_AUDIO, KIND_VISION, KIND_TEXT, KIND_AUDIO, KIND_VISION]], dtype=torch.int8)
    q = torch.randn(B, H, L, D, generator=g)
    k = torch.randn(B, H // 2, L, D, generator=g)
    v = torch.randn(B, H // 2, L, D, generator=g)
    ctx = DCContext(DCRoPEConfig(**CLOCK, tau_audio_q_mask=True))
    ctx.q_kind = kind
    module = types.SimpleNamespace(dc_ctx=ctx, layer_idx=0, is_causal=True, num_key_value_groups=2, training=False)
    band = tau_band_dims(ctx, D)
    aud = kind[0] == KIND_AUDIO
    mq = mask_tau_query(ctx, q)
    assert torch.all(mq[:, :, aud][..., band] == 0)
    assert torch.equal(mq[:, :, ~aud], q[:, :, ~aud])
    k2 = k.clone()
    k2[..., band] = torch.randn(B, H // 2, L, band.numel(), generator=g)
    o1, _ = dcrope_sdpa_attention_forward(module, q, k, v, None)
    o2, _ = dcrope_sdpa_attention_forward(module, q, k2, v, None)
    assert torch.allclose(o1[:, aud], o2[:, aud], atol=1e-6)
    assert not torch.allclose(o1[:, ~aud][:, 1:], o2[:, ~aud][:, 1:])
    ctx.q_kind = None  # decode: text queries are not masked by the audio mask
    assert torch.equal(mask_tau_query(ctx, q), q)
    with pytest.raises(ValueError):
        DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_prime_scope="vision_text")


def test_audio_query_mask_bands_and_layers():
    g = torch.Generator().manual_seed(2)
    B, H, L, D = 1, 4, 6, 64
    kind = torch.tensor([[KIND_TEXT, KIND_AUDIO, KIND_VISION, KIND_TEXT, KIND_AUDIO, KIND_VISION]], dtype=torch.int8)
    aud, text = kind[0] == KIND_AUDIO, kind[0] == KIND_TEXT
    q = torch.randn(B, H, L, D, generator=g)
    ctx = DCContext(DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_audio_q_mask_bands=3,
                                 tau_audio_q_mask_min_layer=14))
    ctx.q_kind = kind
    assert tau_band_dims(ctx, D, 3).tolist() == [8, 9, 10, 40, 41, 42]
    assert torch.equal(mask_tau_query(ctx, q, 13), q)
    mq = mask_tau_query(ctx, q, 14)
    short, rest = tau_band_dims(ctx, D, 3), torch.ones(D, dtype=torch.bool)
    rest[short] = False
    assert torch.all(mq[:, :, aud][..., short] == 0)
    assert torch.equal(mq[:, :, aud][..., rest], q[:, :, aud][..., rest])
    assert torch.equal(mq[:, :, ~aud], q[:, :, ~aud])
    # C + D: text loses the whole band in every layer, audio only its 3 short pairs from layer 14
    ctx = DCContext(DCRoPEConfig(**CLOCK, tau_text_q_mask=True, tau_audio_q_mask=True, tau_audio_q_mask_bands=3,
                                 tau_audio_q_mask_min_layer=14))
    ctx.q_kind = kind
    band = tau_band_dims(ctx, D)
    for layer in (0, 20):
        mq = mask_tau_query(ctx, q, layer)
        assert torch.all(mq[:, :, text][..., band] == 0)
    assert torch.equal(mask_tau_query(ctx, q, 0)[:, :, aud], q[:, :, aud])
    assert torch.all(mask_tau_query(ctx, q, 20)[:, :, aud][..., short] == 0)
    for kw in ({"tau_audio_q_mask_bands": 3}, {"tau_audio_q_mask_min_layer": 14}):
        with pytest.raises(ValueError):
            DCRoPEConfig(**CLOCK, **kw)
    with pytest.raises(AssertionError):
        DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_audio_q_mask_bands=9)


def test_diag_key_mask_prefill_and_decode():
    g = torch.Generator().manual_seed(3)
    B, Hkv, L, D = 1, 2, 6, 64
    kind = torch.tensor([[KIND_TEXT, KIND_AUDIO, KIND_VISION, KIND_TEXT, KIND_AUDIO, KIND_VISION]], dtype=torch.int8)
    ctx = DCContext(DCRoPEConfig(**CLOCK, diag_tau_mask="ak"))
    band, aud = tau_band_dims(ctx, D), kind[0] == KIND_AUDIO
    rest = torch.ones(D, dtype=torch.bool)
    rest[band] = False
    k = torch.randn(B, Hkv, L, D, generator=g)
    ctx.q_kind = kind
    mk = mask_tau_key(ctx, k, L)
    assert torch.all(mk[:, :, aud][..., band] == 0)
    assert torch.equal(mk[:, :, aud][..., rest], k[:, :, aud][..., rest]) and torch.equal(mk[:, :, ~aud], k[:, :, ~aud])
    ctx.q_kind = None  # decode: the cached prefix keeps its kinds, the new keys are text
    k2 = torch.cat([k, torch.randn(B, Hkv, 2, D, generator=g)], dim=2)
    mk2 = mask_tau_key(ctx, k2, 1)
    assert torch.equal(mk2[:, :, :L], mk) and torch.equal(mk2[:, :, L:], k2[:, :, L:])
    assert torch.equal(mask_tau_key(DCContext(DCRoPEConfig(**CLOCK)), k, L), k)
    with pytest.raises(AssertionError):
        DCRoPEConfig(**CLOCK, diag_tau_mask="xq")


def test_diag_query_mask_matches_trained_mask(tiny_thinker):
    trained, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, tau_audio_q_mask=True))
    diag, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, diag_tau_mask="aq"))
    assert torch.equal(trained, diag)
    base, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK))
    for m in ("ak", "vk", "vq", "aq,vk"):
        got, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, diag_tau_mask=m))
        assert torch.isfinite(got).all() and not torch.allclose(base, got)


def test_audio_query_mask_forward(tiny_thinker):
    base, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK))
    cfg = DCRoPEConfig(**CLOCK, tau_audio_q_mask=True)
    assert torch.equal(base, _logits(tiny_thinker, cfg, scale=0.0)[0])
    full, _ = _logits(tiny_thinker, cfg, scale=1.0)
    assert not torch.allclose(base, full) and torch.isfinite(full).all()
    n_layers = tiny_thinker.config.text_config.num_hidden_layers
    late = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_audio_q_mask_min_layer=n_layers - 1))[0]
    assert not torch.allclose(late, base) and not torch.allclose(late, full)
    none = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_audio_q_mask_min_layer=n_layers))[0]
    assert torch.equal(none, base)
    short = _logits(tiny_thinker, DCRoPEConfig(**CLOCK, tau_audio_q_mask=True, tau_audio_q_mask_bands=3))[0]
    assert not torch.allclose(short, base) and not torch.allclose(short, full)


def test_w_section_band_forward(tiny_thinker):
    w = {"mode": "split", "audio_pos": "time", "split_vision_t": "host", "split_band_start": 28,
         "tau_freq": {"num_bands": 4, "min_period_sec": 30.0, "max_segment_sec": 0.64, "max_session_sec": 1800.0}}
    off, _ = _logits(tiny_thinker, DCRoPEConfig(mode="off", audio_pos="time"))
    plain, _ = _logits(tiny_thinker, DCRoPEConfig.from_dict(w))
    masked, _ = _logits(tiny_thinker, DCRoPEConfig.from_dict({**w, "tau_audio_q_mask": True}))
    assert torch.isfinite(plain).all() and torch.isfinite(masked).all()
    assert not torch.allclose(off, plain) and not torch.allclose(plain, masked)


def test_text_query_mask_forward(tiny_thinker):
    base, _ = _logits(tiny_thinker, DCRoPEConfig(**CLOCK))
    cfg = DCRoPEConfig(**CLOCK, tau_text_q_mask=True)
    ramp0, _ = _logits(tiny_thinker, cfg, scale=0.0)
    assert torch.equal(base, ramp0)
    full, _ = _logits(tiny_thinker, cfg, scale=1.0)
    assert not torch.allclose(base, full)
    assert torch.isfinite(full).all()


# ------------------------------------------------------------------------------------------- diagnostics
@pytest.mark.parametrize("which,kind", [("vision", KIND_VISION), ("audio", KIND_AUDIO)])
def test_stretch(tiny_thinker, which, kind):
    base = _encode(tiny_thinker, DCRoPEConfig(**CLOCK)).pack
    got = _encode(tiny_thinker, DCRoPEConfig(**CLOCK, **{f"diag_{which}_stretch": 0.8})).pack
    sel = base.kind == kind

    def t(p):
        frac = p.t_frac[sel].double() if p.t_frac is not None else 0.0
        return p.position_ids[0, sel].double() + frac

    tb, tg = t(base), t(got)
    expect = tb.min() + 0.8 * (tb - tb.min())
    assert torch.allclose(tg, expect.round() if which == "audio" else expect, atol=1e-5)
    tp = base.tau_prime[sel]
    assert torch.allclose(got.tau_prime[sel], tp.min() + 0.8 * (tp - tp.min()), atol=1e-5)
    assert torch.equal(got.position_ids[:, ~sel], base.position_ids[:, ~sel])
    assert torch.equal(got.tau_prime[~sel], base.tau_prime[~sel])
    assert got.next_n == base.next_n


def test_media_order_rules():
    kinds = ["text", "vision", "audio", "audio", "vision", "audio", "audio", "text"]
    lens = [3, 4, 5, 5, 4, 5, 5, 2]
    tau0 = [0, 0, 0, 2, 4, 4, 6, 8]
    cfg = DCRoPEConfig(**CLOCK, diag_order="swap")
    assert media_order(kinds, lens, tau0, cfg) == [0, 2, 1, 3, 5, 4, 6, 7]
    cfg = DCRoPEConfig(**CLOCK, diag_order="shuffle", diag_order_window_sec=4.0)
    new = media_order(kinds, lens, tau0, cfg)
    assert new[0] == 0 and new[-1] == 7
    assert sorted(new[1:4]) == [1, 2, 3] and sorted(new[4:7]) == [4, 5, 6]
    cfg.diag_order_window_sec = 100.0
    assert sorted(media_order(kinds, lens, tau0, cfg)) == list(range(8))
    assert media_order(kinds, lens, tau0, DCRoPEConfig(**CLOCK, diag_order="block_va")) == [0, 1, 4, 2, 3, 5, 6, 7]
    assert media_order(kinds, lens, tau0, DCRoPEConfig(**CLOCK, diag_order="block_av")) == [0, 2, 3, 5, 6, 1, 4, 7]


@pytest.mark.parametrize("mode", ["swap", "shuffle", "block_va", "block_av"])
def test_order_keeps_every_token_record(tiny_thinker, mode):
    base = _encode(tiny_thinker, DCRoPEConfig(**CLOCK))
    got = _encode(tiny_thinker, DCRoPEConfig(**CLOCK, diag_order=mode, diag_order_window_sec=4.0))
    bp, gp = base.pack, got.pack
    assert gp.length == bp.length and gp.next_n == bp.next_n

    def records(enc):
        p = enc.pack
        frac = p.t_frac if p.t_frac is not None else torch.zeros(p.length)
        return {(tuple(p.position_ids[:, i].tolist()), float(p.tau_prime[i]), float(frac[i]), int(p.kind[i])):
                enc.embeds[i] for i in range(p.length)}

    rb, rg = records(base), records(got)
    assert rb.keys() == rg.keys()
    assert all(torch.equal(rb[k], rg[k]) for k in rb)
    text = bp.kind == KIND_TEXT
    assert torch.equal(gp.kind == KIND_TEXT, text)
    assert torch.equal(gp.position_ids[:, text], bp.position_ids[:, text])
    assert not torch.equal(gp.kind, bp.kind) or mode == "shuffle"
    media = (~text).nonzero().flatten()
    if mode == "swap":
        assert int(gp.kind[media[0]]) == KIND_AUDIO
    if mode.startswith("block"):
        first, second = (KIND_VISION, KIND_AUDIO) if mode == "block_va" else (KIND_AUDIO, KIND_VISION)
        mk = gp.kind[media]
        n_first = int((mk == first).sum())
        assert torch.all(mk[:n_first] == first) and torch.all(mk[n_first:] == second)
        for kind in (KIND_VISION, KIND_AUDIO):  # each modality keeps its own order
            tb, tg = bp.tau[bp.kind == kind], gp.tau[gp.kind == kind]
            assert torch.equal(tb, tg)


def test_desync_mel():
    n_mels, T, n = 4, 12, 10
    feats = torch.arange(n_mels * T, dtype=torch.float32).view(n_mels, T) / 10
    mask = torch.zeros(T, dtype=torch.long)
    mask[:n] = 1
    floor = feats[:, :n].max() - 2.0
    late = desync_mel(feats, mask, 0.03)
    assert torch.equal(late[:, 3:n], feats[:, : n - 3]) and torch.all(late[:, :3] == floor)
    early = desync_mel(feats, mask, -0.03)
    assert torch.equal(early[:, : n - 3], feats[:, 3:n]) and torch.all(early[:, n - 3 : n] == floor)
    assert torch.equal(late[:, n:], feats[:, n:]) and torch.equal(desync_mel(feats, mask, 0.0), feats)
