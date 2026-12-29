"""Bias variant (DC-RoPE-B): score(i,j) = <R(n_i)q_i, R(n_j)k_j>/sqrt(d) - lam[l,h] * log1p(|tau_i - tau_j| / delta_g).

Registered as a custom HF attention interface (``dcrope_sdpa`` / ``dcrope_flex``) so no modeling file is edited.
softmax(score) = original attention * (1 + |dtau|/delta_g)^(-lam): a per-head power-law time kernel, lam=0 => bit-identical
to the host.

Notes
-----
* SDPA backend: the [B, H, Lq, Lk] additive mask is materialized per layer (transient; ~1 GB bf16 at L=4k, H=28). Fine for
  training at L<=4-6k with gradient checkpointing; decode is O(Lk).
* Flex backend: ``score_mod`` closure, no materialization; needs torch>=2.5 (we pin 2.14). Experimental.
* FlashAttention-2/3 cannot take an arbitrary additive bias -> not available in bias mode. Split-band mode has no bias and
  may use any backend.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward as hf_sdpa_attention_forward

from .context import DCContext
from .positions import KIND_AUDIO, KIND_TEXT, KIND_VISION

_REGISTERED = False


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, l, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, l, d).reshape(b, h * n_rep, l, d)


def _additive_base_mask(
    attention_mask: torch.Tensor | None, B: int, Lq: int, Lk: int, dtype: torch.dtype, device
) -> torch.Tensor:
    """Turn whatever HF handed us (None / bool [B,1,Lq,Lk] / float [B,1,Lq,Lk]) into an additive float mask [B,1,Lq,Lk]."""
    neg = torch.finfo(dtype).min
    if attention_mask is None:
        # causal with cache offset: key j visible to query i iff j <= i + (Lk - Lq)
        q_idx = torch.arange(Lq, device=device)[:, None]
        k_idx = torch.arange(Lk, device=device)[None, :]
        allowed = k_idx <= q_idx + (Lk - Lq)
        return torch.where(allowed, 0.0, neg).to(dtype)[None, None].expand(B, 1, Lq, Lk)
    if attention_mask.dtype == torch.bool:
        return torch.where(attention_mask, 0.0, neg).to(dtype)
    return attention_mask.to(dtype)


def time_bias(ctx: DCContext, layer_idx: int, dtype: torch.dtype) -> torch.Tensor | None:
    """[B, H, Lq, Lk] = -lam[layer, h] * log1p(|tau_q - tau_kv| / delta_g); None if the bias is inactive."""
    if not (ctx.enabled and ctx.cfg.use_bias) or ctx.tau_q is None or ctx.tau_kv is None:
        return None
    lam_all = ctx.lam()
    if lam_all is None:
        return None
    lam = lam_all[layer_idx].to(torch.float32)  # [H]
    # Preserve the host kernel for inference identity. During training the
    # additive path must remain active at lam=0 so lambda receives gradients.
    if not torch.is_grad_enabled() and torch.count_nonzero(lam).item() == 0:
        return None
    dtau = (ctx.tau_q.float()[:, :, None] - ctx.tau_kv.float()[:, None, :]).abs()  # [B, Lq, Lk]
    g = torch.log1p(dtau / ctx.cfg.delta_g)  # [B, Lq, Lk]
    bias = -lam.view(1, -1, 1, 1) * g.unsqueeze(1)  # [B, H, Lq, Lk]
    return bias.to(dtype)


def mass_bias(ctx: DCContext, Lk: int, dtype: torch.dtype) -> torch.Tensor | None:
    """[B, 1, 1, Lk] = log m_j. A key that stands for m identical source keys then receives exactly their summed mass."""
    log_mass = ctx.log_mass_kv
    if log_mass is None:
        return None
    if log_mass.shape[-1] != Lk:
        raise ValueError(f"log_mass_kv covers {log_mass.shape[-1]} keys, attention sees {Lk}")
    return log_mass.float()[:, None, None, :].to(dtype)


def tau_band_dims(ctx: DCContext, head_dim: int, num_pairs: int | None = None) -> torch.Tensor:
    """Head dims of the first ``num_pairs`` (default all K) tau' pairs, shortest period first: pairs [s, s+n) sit at
    dims [s, s+n) and [D/2+s, D/2+s+n) (rotate-half layout)."""
    s, half = ctx.cfg.split_band_start, head_dim // 2
    n = ctx.cfg.tau_freq.num_bands if num_pairs is None else num_pairs
    return torch.cat([torch.arange(s, s + n), torch.arange(half + s, half + s + n)])


def mask_tau_query(ctx: DCContext, query: torch.Tensor, layer_idx: int = 0) -> torch.Tensor:
    """Scale the tau'-band dims of masked-kind queries (text and / or audio) by (1 - q_mask_scale); keys untouched."""
    cfg = ctx.cfg
    audio_on = cfg.tau_audio_q_mask and layer_idx >= cfg.tau_audio_q_mask_min_layer
    rules = [(k, n) for k, n, on in ((KIND_TEXT, None, cfg.tau_text_q_mask),
                                     (KIND_AUDIO, cfg.tau_audio_q_mask_bands or None, audio_on)) if on]
    rules += [(k, None) for k in diag_mask_kinds(cfg, "q")]
    if not (ctx.enabled and cfg.use_split and rules) or ctx.q_mask_scale == 0:
        return query
    B, H, Lq, D = query.shape
    if ctx.q_kind is None:  # decode steps: every query is text
        q_kind = torch.full((B, Lq), KIND_TEXT, dtype=torch.int8, device=query.device)
    else:
        q_kind = ctx.q_kind[:, -Lq:]
    drop = torch.zeros(B, Lq, D, dtype=query.dtype, device=query.device)
    for kind, n in rules:
        band = torch.zeros(D, dtype=query.dtype, device=query.device)
        band[tau_band_dims(ctx, D, n).to(query.device)] = 1
        drop = torch.maximum(drop, (q_kind == kind).to(query.dtype)[..., None] * band)
    return query * (1 - float(ctx.q_mask_scale) * drop[:, None])  # [B, 1, Lq, D]


def diag_mask_kinds(cfg, side: str) -> list[int]:
    """Token kinds whose queries (side "q") or keys (side "k") drop the tau' band under cfg.diag_tau_mask."""
    kinds = {"t": KIND_TEXT, "a": KIND_AUDIO, "v": KIND_VISION}
    return [kinds[s[0]] for s in cfg.diag_tau_mask.split(",") if s and s[1] == side]


def mask_tau_key(ctx: DCContext, key: torch.Tensor, q_len: int) -> torch.Tensor:
    """Evaluation diagnostic: zero the tau'-band dims of keys of the kinds in cfg.diag_tau_mask (e.g. "ak").

    The prefill forward (q_len == key length) records every token's kind; decode steps reuse it for the cached
    prefix and treat the newly generated keys as text.
    """
    kinds = diag_mask_kinds(ctx.cfg, "k")
    if not (ctx.enabled and ctx.cfg.use_split and kinds):
        return key
    B, _, Lk, D = key.shape
    if ctx.q_kind is not None and q_len == Lk:
        ctx.extra["k_kind"] = ctx.q_kind
    prefix = ctx.extra["k_kind"].to(key.device)
    assert prefix.shape[-1] <= Lk, "key-side tau' mask: cached prefix longer than the keys"
    k_kind = torch.cat([prefix, torch.full((B, Lk - prefix.shape[-1]), KIND_TEXT, dtype=prefix.dtype,
                                           device=key.device)], dim=1)
    band = torch.zeros(D, dtype=key.dtype, device=key.device)
    band[tau_band_dims(ctx, D).to(key.device)] = 1
    hit = torch.zeros(B, Lk, dtype=torch.bool, device=key.device)
    for kind in kinds:
        hit |= k_kind == kind
    return key * (1 - hit.to(key.dtype)[..., None] * band)[:, None]


def _rotate_band(x: torch.Tensor, delta: torch.Tensor, s: int) -> torch.Tensor:
    """Rotate pairs [s, s+K) of x [B, H, L, D] (rotate-half layout) by delta [B, L, K]; returns the 2K band dims."""
    k, half = delta.shape[-1], x.shape[-1] // 2
    x1, x2 = x[..., s : s + k].float(), x[..., half + s : half + s + k].float()
    c, sn = delta.cos()[:, None], delta.sin()[:, None]
    return torch.cat([x1 * c - x2 * sn, x2 * c + x1 * sn], dim=-1).to(x.dtype)


def cotime_features(tau: torch.Tensor, periods: tuple[float, ...], coef: torch.Tensor | None, scale: float) -> torch.Tensor:
    """Co-time kernel features: key side (coef None) [B, 1, L, 2F] = scale (cos w tau, sin w tau); query side with
    coef [H, F, 2] = (a, b): [B, H, L, 2F] = scale R(w tau)(a, b), so <query, key> = scale^2 (a cos w dtau - b sin w dtau)
    with dtau = tau_q - tau_k."""
    w = 2.0 * math.pi / torch.tensor(periods, dtype=torch.float32, device=tau.device)
    ang = tau.float()[:, None, :, None] * w  # [B, 1, L, F]
    c, s = ang.cos(), ang.sin()
    if coef is None:
        return scale * torch.cat([c, s], -1)
    a, b = coef[None, :, None, :, 0].float(), coef[None, :, None, :, 1].float()
    return scale * torch.cat([a * c - b * s, a * s + b * c], -1)


def route_tau(ctx: DCContext, layer_idx: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
    """cfg.tau_route: q, k arrive host-rotated; the routed (query kind, key kind) pairs score the split band with tau'.

    Extra head dims carry gated copies of the band, so one SDPA call computes
      all:             rest + tau' (the plain split mode, so the co-time kernel can be added to it)
      text_media:      rest + [text q][media k] tau' + [text q][text k] host + [media q] host
      text_query:      rest + [text q] tau' + [media q] host
      host:            host
      add_text_media:  host + g[layer, head] [text q][media k] tau'
    plus, with cfg.cotime_periods, the co-time kernel of :func:`cotime_features` for [audio q][video k] and
    [video q][audio k] (coefficients dc_cotime[layer, head, direction]), with the original 1/sqrt(D) scale
    (the caller passes it). Values are zero-padded to the new width.
    Per-key band angles, tau' and kinds of the cached prefix come from the last full forward (layer 0 extends them),
    so a decoder that crops its cache back to a prefix stays aligned.
    """
    cfg = ctx.cfg
    B, H, Lq, D = query.shape
    Lk = key.shape[-2]
    cur_kind = ctx.q_kind if ctx.q_kind is not None else torch.full((B, Lq), KIND_TEXT, dtype=torch.int8)
    cur_kind = cur_kind[:, -Lq:].to(query.device)
    route_cur = [x.to(query.device) for x in ctx.extra["route_cur"]]
    if layer_idx == 0:
        cur = (route_cur[0], route_cur[1], cur_kind, *route_cur[2:])
        n_prev = Lk - Lq
        if n_prev:
            hist = ctx.extra["route_hist"]
            assert hist[0].shape[1] >= n_prev, "tau_route: cached prefix longer than the recorded history"
            assert len(hist) == len(cur), "tau_route: history and current tokens carry different fields"
            cur = tuple(torch.cat([h[:, :n_prev].to(c), c], 1) for h, c in zip(hist, cur))
        ctx.extra["route_hist"] = cur
    k_delta, k_tau_t, k_kind = ctx.extra["route_hist"][:3]
    assert k_delta.shape[1] == Lk, "tau_route: band history does not match the keys"
    q_kind = k_kind[:, -Lq:]
    q_text = (q_kind == KIND_TEXT).to(query.dtype)[:, None, :, None]
    k_text = (k_kind == KIND_TEXT).to(key.dtype)[:, None, :, None]
    s, n = cfg.split_band_start, k_delta.shape[-1]
    if cfg.tau_route in ("all", "text_media", "text_query"):
        band = torch.cat([torch.arange(s, s + n), torch.arange(D // 2 + s, D // 2 + s + n)]).to(query.device)
        q_host, k_host = query[..., band], key[..., band]
        q_tau, k_tau = _rotate_band(query, k_delta[:, -Lq:], s), _rotate_band(key, k_delta, s)
        rest = torch.ones(D, dtype=query.dtype, device=query.device)
        rest[band] = 0
        q_rest, k_rest = query * rest, key * rest
        if cfg.tau_route == "all":
            qs, ks = [q_rest, q_tau], [k_rest, k_tau]
        elif cfg.tau_route == "text_media":
            qs = [q_rest, q_tau * q_text, q_host * q_text, q_host * (1 - q_text)]
            ks = [k_rest, k_tau * (1 - k_text), k_host * k_text, k_host]
        else:
            qs = [q_rest, q_tau * q_text, q_host * (1 - q_text)]
            ks = [k_rest, k_tau, k_host]
    elif cfg.av_host_clock:
        k_av = ctx.extra["route_hist"][3]  # [B, Lk, nt] extra t-band angle of video tokens (0 elsewhere)
        nt = k_av.shape[-1]
        tb = torch.cat([torch.arange(nt), torch.arange(D // 2, D // 2 + nt)]).to(query.device)
        q_t, k_t = query[..., tb], key[..., tb]
        q_av, k_av = _rotate_band(query, k_av[:, -Lq:], 0), _rotate_band(key, k_av, 0)
        rest = torch.ones(D, dtype=query.dtype, device=query.device)
        rest[tb] = 0
        on = lambda kind, x: (kind == x).to(query.dtype)[:, None, :, None]  # noqa: E731
        q_a, q_v, k_a, k_v = on(q_kind, KIND_AUDIO), on(q_kind, KIND_VISION), on(k_kind, KIND_AUDIO), on(k_kind, KIND_VISION)
        qs = [query * rest, q_t * (1 - q_a - q_v), q_t * q_a, q_av * q_v, q_t * q_v]
        ks = [key * rest, k_t, k_av * k_v + k_t * (1 - k_v), k_t * k_a, k_t * (1 - k_a)]
    elif cfg.text_video_t_mask:
        nt = ctx.extra["mrope_section"][0]
        tb = torch.cat([torch.arange(nt), torch.arange(D // 2, D // 2 + nt)]).to(query.device)
        rest = torch.ones(D, dtype=query.dtype, device=query.device)
        rest[tb] = 0
        k_v = (k_kind == KIND_VISION).to(key.dtype)[:, None, :, None]
        q_t, k_t = query[..., tb], key[..., tb]
        m = float(ctx.q_mask_scale)
        if cfg.av_t_mask:
            on = lambda kind, x: (kind == x).to(query.dtype)[:, None, :, None]  # noqa: E731
            q_v, k_a = on(q_kind, KIND_VISION), on(k_kind, KIND_AUDIO)
            qs = [query * rest, q_t * (1 - q_v), q_t * q_v]
            ks = [key * rest, k_t * (1 - m * k_v), k_t * (1 - m * k_a)]
        else:
            qs = [query * rest, q_t * q_text, q_t * (1 - q_text)]
            ks = [key * rest, k_t * (1 - m * k_v), k_t]
    else:
        qs, ks = [query], [key]
        if cfg.tau_route == "add_text_media":
            gate = ctx.extra["param"]("dc_gate")[layer_idx].to(query.dtype).view(1, H, 1, 1)
            qs.append(_rotate_band(query, k_delta[:, -Lq:], s) * q_text * gate)
            ks.append(_rotate_band(key, k_delta, s) * (1 - k_text))
    if cfg.cotime_periods:
        coef = ctx.extra["param"]("dc_cotime")[layer_idx]  # [H, 2, F, 2]
        scale = D ** 0.25
        k_feat = cotime_features(k_tau_t, cfg.cotime_periods, None, scale)
        for d, (qk, kk) in enumerate(((KIND_AUDIO, KIND_VISION), (KIND_VISION, KIND_AUDIO))):
            q_on = (q_kind == qk).float()[:, None, :, None]
            k_on = (k_kind == kk).float()[:, None, :, None]
            qs.append((cotime_features(k_tau_t[:, -Lq:], cfg.cotime_periods, coef[:, d], scale) * q_on).to(query.dtype))
            ks.append((k_feat * k_on).to(key.dtype).expand(B, key.shape[1], Lk, -1))
    q, k = torch.cat(qs, -1), torch.cat(ks, -1)
    v = F.pad(value, (0, q.shape[-1] - D))
    return q, k, v


def probe_qk(ctx: DCContext, layer_idx: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
             scaling: float | None):
    """The (query, key, scaling) whose softmax :func:`dcrope_sdpa_attention_forward` computes, for attention probes on
    a full forward (evaluation masks, tau' routing and the co-time kernel included; additive biases unsupported)."""
    if scaling is None:
        scaling = 1.0 / math.sqrt(query.shape[-1])
    query = mask_tau_query(ctx, query, layer_idx)
    key = mask_tau_key(ctx, key, query.shape[-2])
    if time_bias(ctx, layer_idx, query.dtype) is not None or mass_bias(ctx, key.shape[-2], query.dtype) is not None:
        raise NotImplementedError("attention probes do not reproduce the time / mass biases")
    if ctx.enabled and ctx.cfg.use_split and ctx.cfg.tau_route != "none":
        query, key, _ = route_tau(ctx, layer_idx, query, key, value)
    return query, key, scaling


def dcrope_sdpa_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
):
    """HF attention-interface signature. query [B,H,Lq,D]; key/value [B,Hkv,Lk,D]. Returns ([B,Lq,H,D], None)."""
    ctx: DCContext = module.dc_ctx
    query = mask_tau_query(ctx, query, module.layer_idx)
    key = mask_tau_key(ctx, key, query.shape[-2])
    bias = time_bias(ctx, module.layer_idx, query.dtype)
    mass = mass_bias(ctx, key.shape[-2], query.dtype)
    if ctx.enabled and ctx.cfg.use_split and ctx.cfg.tau_route != "none":
        D = query.shape[-1]
        if scaling is None:
            scaling = 1.0 / math.sqrt(D)
        if mass is not None:
            raise NotImplementedError("tau_route does not support mass-preserving attention")
        query, key, value = route_tau(ctx, module.layer_idx, query, key, value)
        out, w = hf_sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                           scaling=scaling, **kwargs)
        return out[..., :D].contiguous(), w
    if bias is None and mass is None:
        # Preserve HF's native GQA, causal masking, and exact kernel selection.
        return hf_sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )

    B, H, Lq, D = query.shape
    Lk = key.shape[-2]
    n_rep = H // key.shape[1]
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)
    if scaling is None:
        scaling = 1.0 / math.sqrt(D)
    mask = _additive_base_mask(attention_mask, B, Lq, Lk, query.dtype, query.device)
    if mass is not None:
        mask = mask + mass  # [B, 1, Lq, Lk]
    if bias is not None:
        mask = mask + bias  # [B, H, Lq, Lk]
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling, is_causal=False
    )
    return out.transpose(1, 2).contiguous(), None


def dcrope_flex_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
):
    """FlexAttention backend with a ``score_mod`` closure (no L x L materialization). Prefill only; decode falls back to sdpa."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    ctx: DCContext = module.dc_ctx
    B, H, Lq, D = query.shape
    Lk = key.shape[-2]
    if (
        Lq == 1
        or attention_mask is not None
        or ctx.log_mass_kv is not None
        or not (ctx.enabled and ctx.cfg.use_bias)
    ):
        return dcrope_sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)

    lam = ctx.lam()[module.layer_idx].float()
    tau_q, tau_kv = ctx.tau_q.float(), ctx.tau_kv.float()
    delta_g = ctx.cfg.delta_g
    offset = Lk - Lq

    def score_mod(score, b, h, q_idx, kv_idx):
        dt = (tau_q[b, q_idx] - tau_kv[b, kv_idx]).abs()
        return score - lam[h] * torch.log1p(dt / delta_g)

    def causal(b, h, q_idx, kv_idx):
        return kv_idx <= q_idx + offset

    block_mask = create_block_mask(causal, B, None, Lq, Lk, device=query.device)
    fn = flex_attention
    if ctx.cfg.flex_compile:
        fn = _compiled_flex()
    out = fn(query, key, value, score_mod=score_mod, block_mask=block_mask, scale=scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


_FLEX_COMPILED = None


def _compiled_flex():
    global _FLEX_COMPILED
    if _FLEX_COMPILED is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX_COMPILED = torch.compile(flex_attention, dynamic=True)
    return _FLEX_COMPILED


def register_attention_interfaces() -> None:
    """Register ``dcrope_sdpa`` / ``dcrope_flex`` with HF so ``config._attn_implementation`` can select them.

    HF also needs a mask function for unknown implementation names; we reuse the sdpa mask builder, which yields
    bool/None masks that :func:`_additive_base_mask` understands.
    """
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("dcrope_sdpa", dcrope_sdpa_attention_forward)
    AttentionInterface.register("dcrope_flex", dcrope_flex_attention_forward)
    AttentionMaskInterface.register("dcrope_sdpa", sdpa_mask)
    AttentionMaskInterface.register("dcrope_flex", sdpa_mask)
    _REGISTERED = True
