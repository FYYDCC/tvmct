"""Split-band rotary: the t-band of TM-RoPE is 16 frequency pairs = cos/sin dims [0,16) (mrope_section[0]).

DC-RoPE-S keeps pairs [0, 8) rotating the ordinal ``n`` (= the host's t-axis position) and re-purposes pairs
[8, 16) -- the 8 *lowest-frequency* t-pairs -- to rotate the warped physical time tau' with a purpose-built
frequency ladder (periods 1.28 s ... 30 min).

Implementation trick: the host's ``apply_multimodal_rotary_pos_emb`` takes dims [0,16) from axis 0 of the
[3, B, L, 128] cos/sin tensors. So it suffices to overwrite ``freqs[0][..., 8:16]`` with ``tau' * inv_freq_tau``
inside the rotary module's forward. ``mrope_section`` and the attention code stay untouched, and position_ids
stay [3, B, L] (avoiding the ``shape[0] == 4`` packing special-case in the text model).

The tau' band is written on all three axes, so ``split_band_start`` may place it inside any one mrope section
(e.g. pairs [60, 64) of the w-section); for a band inside the t-section only axis 0 is read.
"""

from __future__ import annotations

import torch

from .context import DCContext


def dc_freqs(
    inv_freq: torch.Tensor,  # [D/2]
    position_ids: torch.Tensor,  # [3, B, L] (t, h, w)
    tau_prime: torch.Tensor | None,  # [B, L] or None
    inv_freq_tau: torch.Tensor | None,  # [K] or None
    split_start: int,
    use_split: bool,
    audio_extent: torch.Tensor | None = None,  # [B, L] or None
    extent_mode: str = "span",
    t_frac: torch.Tensor | None = None,  # [B, L] or None: fractional part of the t position (axis 0 only)
    vision_spg: torch.Tensor | None = None,  # [B, L] or None: seconds per grid of video tokens, 0 elsewhere
    video_band_limit: bool = False,
    video_span: bool = False,
) -> torch.Tensor:
    """Return freqs [3, B, L, D/2] in float32; every axis has its tau' band overwritten when split is active.

    ``audio_extent`` (audio_pos "span"/"center") shifts each token by its extent on every axis -- audio has t = h = w,
    other tokens have extent 0: "span" shifts the odd pairs by the whole extent, "center" every pair by half of it.
    ``video_span``: the odd tau' pairs (counted within the band) of a video token rotate by tau' + seconds per grid.
    ``video_band_limit``: a video token's tau' pairs with period < 2 x seconds per grid do not rotate.
    """
    inv = inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
    pos = position_ids[:, :, None, :].float()
    freqs = (inv @ pos).transpose(2, 3)  # [3, B, L, D/2]
    if audio_extent is not None:
        shift = audio_extent.float()[None, :, :, None] * inv_freq.float()[None, None, None, :]  # [1, B, L, D/2]
        if extent_mode == "span":
            freqs = freqs.clone()
            freqs[..., 1::2] += shift[..., 1::2]
        elif extent_mode == "center":
            freqs = freqs + 0.5 * shift
        else:
            raise ValueError(f"unknown extent_mode {extent_mode!r}")
    if t_frac is not None:
        freqs = freqs.clone()
        freqs[0] += t_frac.float()[:, :, None] * inv_freq.float()[None, None, :]
    if use_split and tau_prime is not None:
        assert inv_freq_tau is not None
        k = inv_freq_tau.numel()
        tau_freqs = tau_prime.float()[:, :, None] * inv_freq_tau.float()[None, None, :]  # [B, L, K]
        if vision_spg is not None and (video_span or video_band_limit):
            spg = vision_spg.float()[:, :, None]  # [B, L, 1]
            if video_span:
                odd = (torch.arange(k, device=tau_freqs.device) % 2 == 1).float()
                tau_freqs = tau_freqs + spg * inv_freq_tau.float()[None, None, :] * odd
            if video_band_limit:
                period = 2.0 * torch.pi / inv_freq_tau.float()
                kill = (spg > 0) & (period[None, None, :] < 2.0 * spg)
                tau_freqs = tau_freqs.masked_fill(kill, 0.0)
        freqs = freqs.clone()
        freqs[:, :, :, split_start : split_start + k] = tau_freqs
    return freqs


def route_delta(freqs: torch.Tensor, tau_prime: torch.Tensor, inv_freq_tau: torch.Tensor, split_start: int,
                mrope_section: list[int]) -> torch.Tensor:
    """[B, L, K] float32: tau' angle minus host angle on the split band (pairs [split_start, split_start + K)).

    ``freqs`` is the host [3, B, L, D/2]; the band lies in one mrope section, whose axis supplies the host angle."""
    k = inv_freq_tau.numel()
    bounds = [sum(mrope_section[:i]) for i in range(len(mrope_section) + 1)]
    axis = next(i for i in range(len(mrope_section)) if bounds[i] <= split_start < bounds[i + 1])
    host = freqs[axis, :, :, split_start : split_start + k]
    return tau_prime.float()[:, :, None] * inv_freq_tau.float()[None, None, :] - host


def dc_rotary_forward(self, x, position_ids):
    """Drop-in replacement for ``Qwen2_5OmniRotaryEmbedding.forward`` (bound as a method by ``patch.apply_dcrope``)."""
    ctx: DCContext = self.dc_ctx
    use_split = ctx.enabled and ctx.cfg.use_split
    routed = use_split and ctx.cfg.tau_route != "none"
    device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = dc_freqs(
            self.inv_freq,
            position_ids,
            ctx.tau_prime if use_split and not routed else None,
            getattr(self, "inv_freq_tau", None),
            ctx.cfg.split_band_start,
            use_split and not routed,
            ctx.audio_extent if ctx.enabled and ctx.cfg.audio_extent_rotary else None,
            ctx.cfg.audio_pos,
            ctx.t_frac if ctx.enabled else None,
            ctx.vision_spg if use_split else None,
            ctx.cfg.tau_video_band_limit,
            ctx.cfg.tau_video_span,
        )
        if routed:
            cur = (route_delta(freqs, ctx.tau_prime, self.inv_freq_tau, ctx.cfg.split_band_start,
                               ctx.extra["mrope_section"]), ctx.tau_prime.float())
            if ctx.cfg.av_host_clock:
                nt = ctx.extra["mrope_section"][0]
                av = ctx.av_dt if ctx.av_dt is not None else torch.zeros_like(ctx.tau_prime)
                cur = cur + (av.float().to(freqs.device)[:, :, None] * self.inv_freq[:nt].float()[None, None, :],)
            ctx.extra["route_cur"] = cur
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# --------------------------------------------------------------------------------------------------------------
# Helpers shared with Telescoping KV (exact rotate / un-rotate of cached keys)
# --------------------------------------------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def merge_sections(cos: torch.Tensor, sin: torch.Tensor, mrope_section: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """[3, B, L, D] -> [B, L, D] following the host's section interleave (dims from axis i%3)."""
    sec = list(mrope_section) * 2
    cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1)
    sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1)
    return cos_m, sin_m


def rotate_keys(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """k: [B, H, L, D]; cos/sin: [B, L, D] (already section-merged)."""
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return k * c + rotate_half(k) * s


def unrotate_keys(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse of :func:`rotate_keys` (rotation by -theta: cos unchanged, sin negated)."""
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return k * c - rotate_half(k) * s


@torch.no_grad()
def cos_sin_for(
    rotary_module,
    position_ids: torch.Tensor,  # [3, B, L]
    tau_prime: torch.Tensor | None,  # [B, L]
    mrope_section: list[int],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Section-merged cos/sin [B, L, D] for arbitrary (possibly fractional) positions, honoring the split band."""
    ctx: DCContext = rotary_module.dc_ctx
    if ctx.cfg.audio_extent_rotary:
        raise NotImplementedError("Telescoping re-rotation does not track audio_pos 'span'/'center' extents")
    if ctx.cfg.vision_clock == "scaled":
        raise NotImplementedError("Telescoping re-rotation does not track fractional 'scaled' vision positions")
    if ctx.cfg.tau_route != "none":
        raise NotImplementedError("Telescoping re-rotation does not track the routed tau' band")
    use_split = ctx.enabled and ctx.cfg.use_split
    freqs = dc_freqs(
        rotary_module.inv_freq,
        position_ids,
        tau_prime if use_split else None,
        getattr(rotary_module, "inv_freq_tau", None),
        ctx.cfg.split_band_start,
        use_split,
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * rotary_module.attention_scaling).to(dtype)
    sin = (emb.sin() * rotary_module.attention_scaling).to(dtype)
    return merge_sections(cos, sin, mrope_section)
