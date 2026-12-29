"""Build the dual-clock positions for a sequence assembled from text / audio / vision segments.

Output per sample:
  * ``position_ids`` [3, L] long  -- the ordinal clock n on (t, h, w) exactly like the host for text & audio
    (all three axes equal), vision handled per ``vision_t`` (see below)
  * ``tau``          [L] float32  -- physical time (s): audio = span center; vision = frame timestamp; text = frozen to
    the previous multimodal token's tau (0 at sequence start)
  * ``dur``          [L] float32  -- span length (audio) / 0 (text, vision)
  * ``tau_prime``    [L] float32  -- warped cumulative time for the split band
  * ``kind``         [L] int8     -- 0 text, 1 audio, 2 vision (used by Telescoping to skip text entries)

Vision ``t`` axis: ``"host"`` keeps TM-RoPE's timestamp*25 grid (required for bit-identity in bias-only mode);
``"ordinal"`` uses one ordinal step per frame (the tau clock takes over the timestamp role; used in split mode);
``"scaled"`` is seconds / vision_t_sec, integer part in ``position_ids`` and the rest in ``t_frac``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

from .config import TauWarpConfig
from .tau import tau_to_tau_prime

KIND_TEXT, KIND_AUDIO, KIND_VISION = 0, 1, 2


@dataclass
class Segment:
    kind: Literal["text", "audio", "vision"]
    length: int  # number of LLM tokens
    tau: torch.Tensor | None = None  # audio: [length]; vision: [grid_t] frame timestamps (s)
    dur: torch.Tensor | None = None  # audio: [length]
    n_span: torch.Tensor | None = None  # audio: [length] ordinals per token (aged-view merges -> gaps {2,4,8}); default 1
    grid_thw: tuple[int, int, int] | None = None  # vision: (t, h, w) after spatial merge
    position_ids: torch.Tensor | None = None  # optional local [3, length] positions, before the current/group offset
    pos_max: int | None = None  # audio/vision with position_ids: local max position of the unpruned piece
    tau_tail: float | None = None  # tau of the unpruned piece's last token (frozen into the text that follows)
    group: int | None = None  # audio/video pieces in one native video share the same host position origin
    t_frac: torch.Tensor | None = None  # vision with position_ids: [length] fractional part of t ("scaled" clock)
    meta: dict = field(default_factory=dict)


@dataclass
class PositionPack:
    position_ids: torch.Tensor  # [3, L]
    tau: torch.Tensor  # [L]
    dur: torch.Tensor  # [L]
    tau_prime: torch.Tensor  # [L]
    kind: torch.Tensor  # [L]
    t_frac: torch.Tensor | None = None  # [L]; None when every t position is an integer
    n_next: int | None = None  # pinned next_n (diagnostic clock shifts must not move the text that follows)
    vision_spg: torch.Tensor | None = None  # [L] seconds per grid of video tokens, 0 elsewhere (tau' video variants)
    av_dt: torch.Tensor | None = None  # [L] host t minus ordinal t of video tokens, 0 elsewhere (av_host_clock)

    @property
    def length(self) -> int:
        return self.tau.shape[0]

    @property
    def next_n(self) -> int:
        if self.n_next is not None:
            return self.n_next
        return int(self.position_ids.max().item()) + 1


def build_positions(
    segments: list[Segment],
    warp: TauWarpConfig,
    vision_t: Literal["host", "ordinal", "scaled"] = "host",
    position_id_per_seconds: float = 25.0,
    n_start: int = 0,
    tau_start: float = 0.0,
    tau_prime_start: float | None = None,
    session_start: float | None = None,
) -> PositionPack:
    """``session_start``: tau (and tau') of the text before the first media segment. RoPE only sees tau
    differences, so a clip starting at ``tau_start`` > 0 is distinguishable from one starting at 0 only against
    such an anchor. The jump from the anchor to the clip is elapsed recording time, not a gap, so tau' is not
    warped across it."""
    if session_start is not None and tau_prime_start is not None:
        raise ValueError("session_start anchors a fresh prompt; it cannot continue a stream")
    pos_list, tau_list, dur_list, kind_list, frac_list = [], [], [], [], []
    n_anchor = None
    n = n_start
    last_tau = float(tau_start)
    active_group = None
    group_base = group_max = None

    def close_group() -> None:
        nonlocal n, active_group, group_base, group_max
        if active_group is not None:
            n = int(group_max) + 1
            active_group = group_base = group_max = None

    for seg in segments:
        L = seg.length
        if n_anchor is None and seg.kind != "text":
            n_anchor = sum(t.numel() for t in tau_list)
        if seg.group is None:
            close_group()
            base = n
        else:
            if active_group != seg.group:
                close_group()
                active_group = seg.group
                group_base = n
                group_max = n - 1
            base = int(group_base)
        if seg.kind == "text":
            if seg.group is not None:
                raise ValueError("text segments cannot belong to a multimodal position group")
            if seg.position_ids is not None:
                assert seg.position_ids.shape == (3, L)
                p = seg.position_ids.long().cpu() + base
                if L:
                    n = int(p.max()) + 1
            else:
                p = torch.arange(n, n + L).view(1, -1).expand(3, -1)
                n += L
            anchored = session_start is not None and n_anchor is None
            tau = torch.full((L,), float(session_start) if anchored else last_tau)
            dur = torch.zeros(L)
            kind = torch.full((L,), KIND_TEXT, dtype=torch.int8)
        elif seg.kind == "audio":
            assert seg.tau is not None and seg.tau.shape[0] == L
            if seg.position_ids is not None:
                assert seg.position_ids.shape == (3, L)
                p = seg.position_ids.long().cpu() + base
                if seg.pos_max is not None:
                    top = base + int(seg.pos_max)
                    if seg.group is None:
                        n = top + 1
                    else:
                        group_max = max(int(group_max), top)
                elif seg.group is None and L:
                    n = int(p.max()) + 1
            else:
                if seg.n_span is None:
                    ords = torch.arange(L)
                    span_total = L
                else:
                    span = seg.n_span.long().cpu()
                    ords = torch.cumsum(span, 0) - span
                    span_total = int(span.sum())
                p = (ords + base).view(1, -1).expand(3, -1)
                if seg.group is None:
                    n += span_total
            tau = seg.tau.float().cpu()
            dur = seg.dur.float().cpu() if seg.dur is not None else torch.zeros(L)
            kind = torch.full((L,), KIND_AUDIO, dtype=torch.int8)
            if L > 0:
                last_tau = float(tau[-1])
        elif seg.kind == "vision":
            if seg.position_ids is not None:
                assert seg.position_ids.shape == (3, L)
                p = seg.position_ids.long().cpu() + base
                assert seg.tau is not None
                if seg.tau.shape[0] == L:
                    tau = seg.tau.float().cpu()
                else:
                    gt, gh, gw = seg.grid_thw
                    assert gt * gh * gw == L and seg.tau.shape[0] == gt
                    tau = seg.tau.float().cpu().view(-1, 1).expand(gt, gh * gw).flatten()
            else:
                if vision_t == "scaled":
                    raise NotImplementedError("the 'scaled' vision clock needs precomputed position_ids and t_frac")
                gt, gh, gw = seg.grid_thw
                assert gt * gh * gw == L
                ts = seg.tau.float().cpu() if seg.tau is not None else torch.arange(gt).float()
                if vision_t == "host":
                    t_idx = (ts * position_id_per_seconds).long()
                else:
                    t_idx = torch.arange(gt)
                t_pos = t_idx.view(-1, 1, 1).expand(gt, gh, gw).flatten()
                h_pos = torch.arange(gh).view(1, -1, 1).expand(gt, gh, gw).flatten()
                w_pos = torch.arange(gw).view(1, 1, -1).expand(gt, gh, gw).flatten()
                p = torch.stack([t_pos, h_pos, w_pos]) + base
                tau = ts.view(-1, 1).expand(gt, gh * gw).flatten()
            dur = torch.zeros(L)
            kind = torch.full((L,), KIND_VISION, dtype=torch.int8)
            top = int(p.max().item()) if seg.pos_max is None else base + int(seg.pos_max)
            if seg.group is None:
                n = top + 1
            elif seg.pos_max is not None:
                group_max = max(int(group_max), top)
            if L > 0:
                last_tau = float(tau[-1])
        else:
            raise ValueError(seg.kind)
        if seg.group is not None and L > 0:
            group_max = max(int(group_max), int(p.max()))
        if seg.tau_tail is not None:
            last_tau = float(seg.tau_tail)
        if seg.t_frac is not None:
            assert seg.kind == "vision" and seg.t_frac.shape[0] == L
            frac_list.append(seg.t_frac.float().cpu())
        else:
            frac_list.append(torch.zeros(L))
        pos_list.append(p)
        tau_list.append(tau)
        dur_list.append(dur)
        kind_list.append(kind)

    close_group()
    t_frac = torch.cat(frac_list) if any(s.t_frac is not None for s in segments) else None

    position_ids = torch.cat(pos_list, dim=1) if pos_list else torch.zeros(3, 0, dtype=torch.long)
    tau = torch.cat(tau_list) if tau_list else torch.zeros(0)
    dur = torch.cat(dur_list) if dur_list else torch.zeros(0)
    kind = torch.cat(kind_list) if kind_list else torch.zeros(0, dtype=torch.int8)
    if session_start is not None:
        m = n_anchor if n_anchor is not None else tau.numel()
        tau_prime = torch.cat(
            [
                torch.full((m,), float(session_start)),
                tau_to_tau_prime(tau[m:], warp, prev_tau=tau_start, prev_tau_prime=tau_start),
            ]
        )
    elif tau_prime_start is None:
        tau_prime = tau_to_tau_prime(tau, warp)
    else:
        tau_prime = tau_to_tau_prime(tau, warp, prev_tau=tau_start, prev_tau_prime=tau_prime_start)
    return PositionPack(position_ids, tau, dur, tau_prime, kind, t_frac)


def pad_and_stack(packs: list[PositionPack], pad_to: int | None = None) -> dict[str, torch.Tensor]:
    """Right-pad a batch of packs. Padded positions get n=0 (masked anyway), tau = last tau, kind = text."""
    L = pad_to or max(p.length for p in packs)
    B = len(packs)
    position_ids = torch.zeros(3, B, L, dtype=torch.long)
    tau = torch.zeros(B, L)
    dur = torch.zeros(B, L)
    tau_prime = torch.zeros(B, L)
    kind = torch.zeros(B, L, dtype=torch.int8)
    attention_mask = torch.zeros(B, L, dtype=torch.long)
    for b, p in enumerate(packs):
        n = p.length
        position_ids[:, b, :n] = p.position_ids
        tau[b, :n] = p.tau
        dur[b, :n] = p.dur
        tau_prime[b, :n] = p.tau_prime
        kind[b, :n] = p.kind
        attention_mask[b, :n] = 1
        if n < L and n > 0:
            tau[b, n:] = p.tau[-1]
            tau_prime[b, n:] = p.tau_prime[-1]
    out = dict(
        position_ids=position_ids, tau=tau, dur=dur, tau_prime=tau_prime, kind=kind, attention_mask=attention_mask
    )
    if any(p.t_frac is not None for p in packs):
        t_frac = torch.zeros(B, L)
        for b, p in enumerate(packs):
            if p.t_frac is not None:
                t_frac[b, : p.length] = p.t_frac
        out["t_frac"] = t_frac
    if any(p.vision_spg is not None for p in packs):
        spg = torch.zeros(B, L)
        for b, p in enumerate(packs):
            if p.vision_spg is not None:
                spg[b, : p.length] = p.vision_spg
        out["vision_spg"] = spg
    if any(p.av_dt is not None for p in packs):
        av_dt = torch.zeros(B, L)
        for b, p in enumerate(packs):
            if p.av_dt is not None:
                av_dt[b, : p.length] = p.av_dt
        out["av_dt"] = av_dt
    return out
