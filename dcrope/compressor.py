"""Causal streaming compressor over audio-tower outputs.

Input: per-utterance encoder features ``[T, D]`` at a fixed native rate (Qwen2.5-Omni: 25 Hz, 40 ms/frame).
Output: merged tokens ``[M, D]`` with per-token time spans ``[t_s, t_e)`` -- the *only* thing DC-RoPE needs from
the compressor is those spans (tau = span center, dur = span length) and the promise ``t_e - t_s <= max_segment``.

Three kinds:
  * ``none``        identity (baseline / uncompressed view)
  * ``fixed``       merge every ``fixed_factor`` frames (constant-rate baseline)
  * ``similarity``  causal variable-rate: start a new segment when cos(frame_t, frame_{t-1}) < thr
                    (``adjacent``) or cos(frame_t, running_mean) < thr (``running_mean``); every segment is hard-capped
                    at ``max_frames`` so the spectral budget of the tau' band holds by construction.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import CompressorConfig


@dataclass
class CompressedAudio:
    feats: torch.Tensor  # [M, D]
    t_s: torch.Tensor  # [M] seconds (float32)
    t_e: torch.Tensor  # [M] seconds
    sizes: torch.Tensor  # [M] native frames merged into each token
    n_span: torch.Tensor | None = None  # [M] ordinals each token stands for (1 unless aged; see aging.py)

    @property
    def tau(self) -> torch.Tensor:
        return 0.5 * (self.t_s + self.t_e)

    @property
    def dur(self) -> torch.Tensor:
        return self.t_e - self.t_s

    @property
    def ordinal_span(self) -> torch.Tensor:
        return self.n_span if self.n_span is not None else torch.ones_like(self.sizes)

    def __len__(self) -> int:
        return self.feats.shape[0]


def _pool_by_segment(feats: torch.Tensor, seg: torch.Tensor, frame_sec: float, t_offset: float) -> CompressedAudio:
    T, D = feats.shape
    M = int(seg.max().item()) + 1 if T > 0 else 0
    counts = torch.zeros(M, device=feats.device, dtype=feats.dtype).index_add_(0, seg, torch.ones(T, device=feats.device, dtype=feats.dtype))
    pooled = torch.zeros(M, D, device=feats.device, dtype=feats.dtype).index_add_(0, seg, feats) / counts[:, None]
    idx = torch.arange(T, device=feats.device)
    first = torch.full((M,), T, device=feats.device, dtype=torch.long).scatter_reduce(0, seg, idx, reduce="amin")
    last = torch.full((M,), -1, device=feats.device, dtype=torch.long).scatter_reduce(0, seg, idx, reduce="amax")
    t_s = first.float() * frame_sec + t_offset
    t_e = (last.float() + 1.0) * frame_sec + t_offset
    return CompressedAudio(pooled, t_s, t_e, counts.long())


def _enforce_cap(new_seg: torch.Tensor, max_frames: int) -> torch.Tensor:
    """Given boundary flags [T] (True = a new segment starts here), add boundaries so no segment exceeds max_frames."""
    T = new_seg.shape[0]
    idx = torch.arange(T, device=new_seg.device)
    seg = torch.cumsum(new_seg.long(), 0) - 1
    first = torch.full((int(seg.max()) + 1,), T, device=new_seg.device, dtype=torch.long).scatter_reduce(
        0, seg, idx, reduce="amin"
    )
    within = idx - first[seg]
    return new_seg | (within % max_frames == 0)


class StreamingCompressor:
    """Stateless per-utterance API (``__call__``) plus a stateful chunk API (``feed``) for the streaming simulator."""

    def __init__(self, cfg: CompressorConfig):
        self.cfg = cfg
        self.reset()

    # ---------------------------------------------------------------- utterance API
    @torch.no_grad()
    def __call__(
        self, feats: torch.Tensor, threshold: float | None = None, t_offset: float = 0.0, kind: str | None = None
    ) -> CompressedAudio:
        """``kind`` overrides ``cfg.kind`` for this call (e.g. "none" for the full-resolution training view)."""
        cfg = self.cfg
        kind = kind or cfg.kind
        T = feats.shape[0]
        dev = feats.device
        if T == 0:
            z = torch.zeros(0, device=dev)
            return CompressedAudio(feats, z, z, z.long())
        if kind == "none":
            seg = torch.arange(T, device=dev)
        elif kind == "fixed":
            seg = torch.arange(T, device=dev) // cfg.fixed_factor
        elif kind == "similarity":
            thr = self.sample_threshold() if threshold is None else threshold
            if cfg.mode == "adjacent":
                x = F.normalize(feats.float(), dim=-1)
                sims = (x[1:] * x[:-1]).sum(-1)  # [T-1]
                new_seg = torch.cat([torch.ones(1, dtype=torch.bool, device=dev), sims < thr])
            else:
                new_seg = self._running_mean_boundaries(feats.float(), thr)
            new_seg = _enforce_cap(new_seg, cfg.max_frames)
            seg = torch.cumsum(new_seg.long(), 0) - 1
        else:
            raise ValueError(kind)
        return _pool_by_segment(feats, seg, cfg.frame_sec, t_offset)

    def _running_mean_boundaries(self, feats: torch.Tensor, thr: float) -> torch.Tensor:
        """Sequential (causal) variant: compare each frame to the open segment's running mean."""
        T = feats.shape[0]
        new_seg = torch.zeros(T, dtype=torch.bool, device=feats.device)
        new_seg[0] = True
        acc = feats[0].clone()
        n = 1
        for t in range(1, T):
            sim = F.cosine_similarity(feats[t], acc / n, dim=0)
            if sim < thr or n >= self.cfg.max_frames:
                new_seg[t] = True
                acc = feats[t].clone()
                n = 1
            else:
                acc += feats[t]
                n += 1
        return new_seg

    def sample_threshold(self) -> float:
        if self.cfg.target_ratio_range is not None:
            return self.cfg.threshold_for_ratio(self.cfg.draw_target_ratio(random))
        return self.cfg.draw_threshold(random)

    # ---------------------------------------------------------------- streaming API
    def reset(self) -> None:
        self._carry: torch.Tensor | None = None  # frames of the still-open trailing segment
        self._carry_t0 = 0.0
        self._t_next = 0.0

    @torch.no_grad()
    def feed(self, feats: torch.Tensor, threshold: float | None = None, final: bool = False) -> CompressedAudio:
        """Feed a chunk of frames; returns tokens that are *closed* (causal). The open tail is carried to the next call.

        Segments never look at future frames; the adjacent/running-mean rule and the hard cap make the decision at each
        frame using only past frames, so chunk-wise output == utterance-wise output for the same stream.
        """
        if self._carry is not None:
            feats = torch.cat([self._carry, feats], 0)
            t0 = self._carry_t0
        else:
            t0 = self._t_next
        out = self(feats, threshold=threshold, t_offset=t0)
        if final or len(out) == 0:
            self._carry = None
            self._t_next = t0 + feats.shape[0] * self.cfg.frame_sec
            return out
        # hold back the last (open) segment
        last_size = int(out.sizes[-1].item())
        self._carry = feats[-last_size:]
        self._carry_t0 = float(out.t_s[-1].item())
        self._t_next = t0 + feats.shape[0] * self.cfg.frame_sec
        return CompressedAudio(out.feats[:-1], out.t_s[:-1], out.t_e[:-1], out.sizes[:-1])

    def flush(self) -> CompressedAudio:
        if self._carry is None:
            z = torch.zeros(0)
            return CompressedAudio(torch.zeros(0, 0), z, z, z.long())
        return self.feed(self._carry[:0], final=True)


@torch.no_grad()
def calibrate_threshold(
    feats_list: list[torch.Tensor], target_ratio: float, cfg: CompressorConfig, iters: int = 25
) -> float:
    """Bisection on the cosine threshold so that sum(T) / sum(M) ~= target_ratio over a calibration set."""
    comp = StreamingCompressor(cfg)
    lo, hi = -1.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        tot_T = sum(f.shape[0] for f in feats_list)
        tot_M = sum(len(comp(f, threshold=mid)) for f in feats_list)
        ratio = tot_T / max(tot_M, 1)
        if ratio > target_ratio:  # too aggressive -> raise threshold (more boundaries)
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
