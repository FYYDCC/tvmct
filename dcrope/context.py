"""Per-forward runtime state shared between the wrapper, the patched rotary module and the attention interface.

Why a context object instead of kwargs: HF forwards ``**kwargs`` down into audio/vision towers too, and a
``tau_ids`` kwarg would leak into places that do not understand it. Attaching one shared object to the
rotary module and every attention module is version-robust and FSDP-safe (plain Python attributes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from .config import DCRoPEConfig


@dataclass
class DCContext:
    cfg: DCRoPEConfig
    # bias variant: tau of the query tokens and of *all* key tokens (cache entries first, then current).
    tau_q: torch.Tensor | None = None  # [B, Lq] float32 seconds
    tau_kv: torch.Tensor | None = None  # [B, Lk] float32 seconds
    # split-band variant: warped time of the *current* tokens (the rotary sees only current positions).
    tau_prime: torch.Tensor | None = None  # [B, Lq] float32
    # mass-preserving attention: log of the number of source tokens each key stands for (0 = unmerged).
    log_mass_kv: torch.Tensor | None = None  # [B, Lk] float32
    # audio_pos "span"/"center": native frames - 1 covered by each *current* token (0 for text, vision, unmerged audio).
    audio_extent: torch.Tensor | None = None  # [B, Lq] float32
    # vision clock "scaled": fractional part of each *current* token's t position (0 elsewhere).
    t_frac: torch.Tensor | None = None  # [B, Lq] float32
    # tau' video band limit / span: seconds per grid of each *current* video token (0 elsewhere).
    vision_spg: torch.Tensor | None = None  # [B, Lq] float32
    # av_host_clock: host t minus ordinal t of each *current* video token (0 elsewhere).
    av_dt: torch.Tensor | None = None  # [B, Lq] float32
    # tau' text query mask: token kind of each *current* token; None means all text (decode steps).
    q_kind: torch.Tensor | None = None  # [B, Lq] int8
    q_mask_scale: float = 1.0  # set by the training loop during the ramp
    # provider for the per-(layer, head) lambda table; resolved lazily so FSDP unsharding is respected.
    lam_provider: Callable[[], torch.Tensor] | None = None
    # bookkeeping
    enabled: bool = True
    extra: dict = field(default_factory=dict)

    def set_batch(
        self,
        tau_q: torch.Tensor | None,
        tau_kv: torch.Tensor | None = None,
        tau_prime: torch.Tensor | None = None,
        log_mass_kv: torch.Tensor | None = None,
        audio_extent: torch.Tensor | None = None,
        t_frac: torch.Tensor | None = None,
        vision_spg: torch.Tensor | None = None,
        q_kind: torch.Tensor | None = None,
        av_dt: torch.Tensor | None = None,
    ) -> None:
        self.tau_q = tau_q
        self.tau_kv = tau_kv if tau_kv is not None else tau_q
        self.tau_prime = tau_prime
        self.log_mass_kv = log_mass_kv
        self.audio_extent = audio_extent
        self.t_frac = t_frac
        self.vision_spg = vision_spg
        self.q_kind = q_kind
        self.av_dt = av_dt

    def clear(self) -> None:
        self.tau_q = self.tau_kv = self.tau_prime = self.log_mass_kv = self.audio_extent = self.t_frac = None
        self.vision_spg = self.q_kind = self.av_dt = None

    def lam(self) -> torch.Tensor | None:
        return self.lam_provider() if self.lam_provider is not None else None
