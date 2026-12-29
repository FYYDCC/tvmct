"""The tau clock: physical-time coordinates, the tau -> tau' warp, and the tau' frequency ladder."""

from __future__ import annotations

import torch

from .config import TauFreqConfig, TauWarpConfig


def tau_inv_freq(cfg: TauFreqConfig, device=None, dtype=torch.float32) -> torch.Tensor:
    """[K] angular frequencies (rad/s), fastest first. Slot m rotates by tau' * inv_freq[m]."""
    return torch.tensor(cfg.inv_freq(), device=device, dtype=dtype)


def warp_increment(dt: torch.Tensor, cfg: TauWarpConfig) -> torch.Tensor:
    """w(dt) = sign(dt) * min(|dt|, delta_w + beta * log1p(|dt| / delta_w)).

    Identity for |dt| <= ~4.4s (with defaults), logarithmic beyond -> bounded phase advance for arbitrarily
    long silences while short pauses are preserved exactly. Sign is kept so non-monotone interleavings
    (audio-in-video) stay well defined.
    """
    a = dt.abs()
    w = torch.minimum(a, cfg.delta_w + cfg.beta * torch.log1p(a / cfg.delta_w))
    return torch.sign(dt) * w


def tau_to_tau_prime(
    tau: torch.Tensor,
    cfg: TauWarpConfig,
    prev_tau: torch.Tensor | float | None = None,
    prev_tau_prime: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Cumulative warped time along the last dim.

    tau: [..., L] seconds.  Returns tau' with the same shape.
    If ``prev_tau``/``prev_tau_prime`` are given (streaming continuation), the first increment is measured from
    ``prev_tau`` and accumulated on top of ``prev_tau_prime``; otherwise tau'[0] = tau[0] (so that for an
    uncompressed, warp-free stream tau' == tau exactly).
    """
    if prev_tau is None:
        first = tau[..., :1]
        base = first
    else:
        prev_tau_t = torch.as_tensor(prev_tau, dtype=tau.dtype, device=tau.device).expand_as(tau[..., :1])
        prev_tp_t = torch.as_tensor(prev_tau_prime, dtype=tau.dtype, device=tau.device).expand_as(tau[..., :1])
        first = prev_tau_t
        base = prev_tp_t
    shifted = torch.cat([first, tau[..., :-1]], dim=-1)
    inc = warp_increment(tau - shifted, cfg)
    if prev_tau is None:
        inc = inc.clone()
        inc[..., 0] = 0.0
    return base + torch.cumsum(inc, dim=-1)


def check_spectral_budget(tau_prime: torch.Tensor, inv_freq: torch.Tensor, band: str = "fastest", tol: float = 1e-6) -> None:
    """Adjacent-token aliasing check (proposal §3.4). Debug/validation helper.

    band="fastest": |dtau'| * theta_max <= pi  -- the *guarantee route*: holds by construction for merge-type
                    compressors (segment cap 0.64 s -> dtau' <= 0.64 s, theta_max = 2pi/1.28 s).
    band="slowest": |dtau'| * theta_min <= pi  -- the *insurance route*: for drop-type sources (VAD cuts, long
                    silences) the warp bounds dtau' (10 min -> 13.8 s) so at least the slowest band stays unambiguous
                    while the fast bands wrap by design (multi-scale clock).
    """
    d = tau_prime[..., 1:] - tau_prime[..., :-1]
    theta = inv_freq.max() if band == "fastest" else inv_freq.min()
    worst = (d.abs() * theta).max().item() if d.numel() else 0.0
    if worst > torch.pi + tol:
        raise ValueError(f"spectral budget violated ({band} band): max |dtau'|*theta = {worst:.4f} > pi")
