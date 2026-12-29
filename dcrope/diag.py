"""Evaluation-only interventions on the media clocks and the media order, with text left in place.

  shift vision by d seconds: t += d * (t steps per second of the vision clock: 25 host, 1 / vision_t_sec scaled,
                             1 / seconds_per_grid ordinal); tau, tau' += d
  shift audio  by d seconds: t = h = w += round(d * 25); tau, tau' += d
  stretch a modality by s:   x = x0 + s * (x - x0) on the same channels, x0 = the modality's first value
                             (vision t keeps its fractional part in t_frac; audio positions are rounded)
  channels "t" moves only the position ids (+ t_frac), "tau" only tau / tau', "both" moves both.
  tau_zero "audio" / "vision": that modality's tau' = 0, i.e. no rotation on the tau' band (split mode only).
  order "swap": inside every chunk whose video piece is followed by an audio piece, the audio piece goes first.
  order "shuffle": media pieces are shuffled within windows of diag_order_window_sec (by the piece's first tau).
  order "block_va" / "block_av": no interleaving, all video pieces then all audio pieces (or the reverse), each
    modality in its own original order.
  Order changes move tokens in the sequence only; every token keeps its positions, tau and tau'.
Text positions, tau and tau' never change and next_n is pinned, so the query and the answer sit exactly where they
would without the intervention.
"""

from __future__ import annotations

import dataclasses
import math
import random

import torch

from .config import DCRoPEConfig
from .positions import KIND_AUDIO, KIND_VISION, PositionPack


def clock_diag_active(cfg: DCRoPEConfig) -> bool:
    return bool(
        cfg.diag_vision_shift_sec
        or cfg.diag_audio_shift_sec
        or cfg.diag_tau_zero != "none"
        or cfg.diag_vision_stretch != 1.0
        or cfg.diag_audio_stretch != 1.0
    )


def order_diag_active(cfg: DCRoPEConfig) -> bool:
    return cfg.diag_order != "none"


def _stretch(x: torch.Tensor, s: float) -> torch.Tensor:
    x0 = x.min()
    return x0 + s * (x - x0)


def apply_clock_diag(pack: PositionPack, vision_rate: torch.Tensor, cfg: DCRoPEConfig, audio_rate: float = 25.0) -> PositionPack:
    """vision_rate: [L] t steps per second for vision tokens (ignored elsewhere)."""
    if not clock_diag_active(cfg):
        return pack
    move_t = cfg.diag_shift_channels in ("both", "t")
    move_tau = cfg.diag_shift_channels in ("both", "tau")
    pos = pack.position_ids.clone()
    tau = pack.tau.clone()
    tau_prime = pack.tau_prime.clone()
    frac = pack.t_frac.clone() if pack.t_frac is not None else torch.zeros(pack.length)
    vis = pack.kind == KIND_VISION
    aud = pack.kind == KIND_AUDIO
    d_v, d_a = float(cfg.diag_vision_shift_sec), float(cfg.diag_audio_shift_sec)
    s_v, s_a = float(cfg.diag_vision_stretch), float(cfg.diag_audio_stretch)
    av_dt = pack.av_dt.clone() if pack.av_dt is not None else None
    if (d_v or s_v != 1.0) and vis.any():
        if move_t:
            real = pos[0, vis].double() + frac[vis].double()
            host = real + av_dt[vis].double() if av_dt is not None else None
            if s_v != 1.0:
                real = _stretch(real, s_v)
                host = _stretch(host, s_v) if host is not None else None
            real = real + d_v * vision_rate[vis].double()
            whole = real.floor()
            pos[0, vis] = whole.long()
            frac[vis] = (real - whole).float()
            if host is not None:
                av_dt[vis] = (host + d_v * audio_rate - real).float()
        if move_tau:
            if s_v != 1.0:
                tau[vis] = _stretch(tau[vis], s_v)
                tau_prime[vis] = _stretch(tau_prime[vis], s_v)
            tau[vis] += d_v
            tau_prime[vis] += d_v
    if (d_a or s_a != 1.0) and aud.any():
        if move_t:
            if s_a != 1.0:
                pos[:, aud] = _stretch(pos[:, aud].double(), s_a).round().long()
            pos[:, aud] += round(d_a * audio_rate)
        if move_tau:
            if s_a != 1.0:
                tau[aud] = _stretch(tau[aud], s_a)
                tau_prime[aud] = _stretch(tau_prime[aud], s_a)
            tau[aud] += d_a
            tau_prime[aud] += d_a
    if cfg.diag_tau_zero == "audio":
        tau_prime[aud] = 0.0
    elif cfg.diag_tau_zero == "vision":
        tau_prime[vis] = 0.0
    t_frac = frac if (pack.t_frac is not None or bool(frac.ne(0).any())) else None
    return dataclasses.replace(pack, position_ids=pos, tau=tau, tau_prime=tau_prime, t_frac=t_frac, av_dt=av_dt,
                               n_next=pack.next_n)


def desync_mel(features: torch.Tensor, mask: torch.Tensor, delta_sec: float, frames_per_sec: float = 100.0) -> torch.Tensor:
    """Delay the audio content of one utterance by delta_sec (negative = earlier) at the log-mel level.

    features [n_mels, T], mask [T]. Within the valid frames the content moves by round(delta * 100) frames and the
    vacated frames get the silence value: Whisper features are (max(log10 S, max log10 S - 8) + 4) / 4 per utterance,
    so digital silence sits at (feature max) - 2. The length, hence every position and tau, is unchanged.
    """
    n = int(mask.sum())
    d = int(round(delta_sec * frames_per_sec))
    if d == 0 or n == 0:
        return features
    out = features.clone()
    valid = features[:, :n]
    floor = valid.max() - 2.0
    d = max(-n, min(n, d))
    if d > 0:
        out[:, d:n] = valid[:, : n - d]
        out[:, :d] = floor
    else:
        out[:, : n + d] = valid[:, -d:]
        out[:, n + d : n] = floor
    return out


def media_order(seg_kinds: list[str], seg_lengths: list[int], seg_tau0: list[float], cfg: DCRoPEConfig, seed: int = 0) -> list[int]:
    """New segment order. Only runs of consecutive non-empty media segments are permuted; text never moves."""
    order = list(range(len(seg_kinds)))
    runs, run = [], []
    for i, (kind, n) in enumerate(zip(seg_kinds, seg_lengths)):
        if kind == "text":
            if run:
                runs.append(run)
            run = []
        elif n > 0:
            run.append(i)
    if run:
        runs.append(run)
    for run in runs:
        new = list(run)
        if cfg.diag_order == "swap":
            j = 0
            while j + 1 < len(new):
                if seg_kinds[new[j]] == "vision" and seg_kinds[new[j + 1]] == "audio":
                    new[j], new[j + 1] = new[j + 1], new[j]
                    j += 2
                else:
                    j += 1
        elif cfg.diag_order == "shuffle":
            w = float(cfg.diag_order_window_sec)
            windows: dict[int, list[int]] = {}
            for i in run:
                windows.setdefault(math.floor(seg_tau0[i] / w), []).append(i)
            new = []
            for wid in sorted(windows):
                block = list(windows[wid])
                random.Random(f"{seed}:{wid}").shuffle(block)
                new.extend(block)
            assert sorted(new) == sorted(run)
        elif cfg.diag_order in ("block_va", "block_av"):
            vis = [i for i in run if seg_kinds[i] == "vision"]
            aud = [i for i in run if seg_kinds[i] != "vision"]
            new = vis + aud if cfg.diag_order == "block_va" else aud + vis
        for slot, i in zip(sorted(run), new):
            order[slot] = i
    return order


def apply_order_diag(
    embeds: torch.Tensor, labels: torch.Tensor, pack: PositionPack, seg_kinds: list[str], seg_lengths: list[int],
    cfg: DCRoPEConfig, seed: int = 0,
):
    """Permute media segments (tokens and their position records together). Returns (embeds, labels, pack)."""
    if not order_diag_active(cfg):
        return embeds, labels, pack
    starts = [0]
    for n in seg_lengths:
        starts.append(starts[-1] + n)
    tau0 = [float(pack.tau[s]) if n else 0.0 for s, n in zip(starts, seg_lengths)]
    order = media_order(seg_kinds, seg_lengths, tau0, cfg, seed)
    perm = torch.cat([torch.arange(starts[i], starts[i] + seg_lengths[i]) for i in order]) if order else torch.zeros(0, dtype=torch.long)
    assert perm.numel() == pack.length

    def take(x):
        return None if x is None else x[..., perm]

    new_pack = dataclasses.replace(
        pack,
        position_ids=pack.position_ids[:, perm],
        tau=take(pack.tau),
        dur=take(pack.dur),
        tau_prime=take(pack.tau_prime),
        kind=take(pack.kind),
        t_frac=take(pack.t_frac),
        vision_spg=take(pack.vision_spg),
        av_dt=take(pack.av_dt),
        n_next=pack.next_n,
    )
    dev = perm.to(embeds.device)
    return embeds[dev], labels[dev], new_pack
