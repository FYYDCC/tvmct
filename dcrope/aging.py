"""Age-tiered merge scheduling shared by Telescoping KV (inference, on the cache) and aged-view (training, on the input).

The two must agree exactly: the aged-view is the training-time picture of what the cache will look like at inference.
Both call :func:`plan_pairs` and merge consecutive same-level pairs, so ordinal gaps land in the closed set {1,2,4,8}
and tau is duration-weighted in the same way.

aged-view (input side):  embeddings are averaged, spans are unioned, and the merged token carries ``n_span`` = number of
original ordinals it stands for, so ``build_positions`` reproduces the cache's ordinal gaps.
"""

from __future__ import annotations

import torch

from .compressor import CompressedAudio
from .config import TelescopingConfig


def target_level(age: torch.Tensor, cfg: TelescopingConfig) -> torch.Tensor:
    """Merge factor (1,2,4,8,...) each entry should reach given its age in seconds."""
    lvl = torch.ones_like(age, dtype=torch.long)
    for b in cfg.tier_boundaries_sec:
        lvl = torch.where(age >= b, lvl * 2, lvl)
    return lvl.clamp(max=cfg.max_level)


def plan_pairs(
    tau: torch.Tensor,  # [L]
    level: torch.Tensor,  # [L] current merge level
    eligible_kind: torch.Tensor,  # [L] bool
    tau_now: float,
    cfg: TelescopingConfig,
) -> list[tuple[int, int]]:
    """Consecutive (i, i+1) pairs to merge in one round: same level, both below target, within the tau-spacing guard."""
    L = tau.shape[0]
    if L < 2:
        return []
    target = target_level(tau_now - tau, cfg)
    elig = (eligible_kind & (level < target)).tolist()
    lvl, t = level.tolist(), tau.tolist()
    pairs: list[tuple[int, int]] = []
    i = 0
    while i < L - 1:
        j = i + 1
        if elig[i] and elig[j] and lvl[i] == lvl[j] and (t[j] - t[i]) <= cfg.spacing_guard_sec_per_level * lvl[i]:
            pairs.append((i, j))
            i += 2
        else:
            i += 1
    return pairs


@torch.no_grad()
def age_compressed(comp: CompressedAudio, tau_now: float, cfg: TelescopingConfig, max_rounds: int = 4) -> CompressedAudio:
    """Input-side simulation of Telescoping merges on one compressed utterance.

    Returns a new ``CompressedAudio`` whose tokens are merged by age relative to ``tau_now``:
    feats = mean over the group (== the cache's value/content average), span = union, ``n_span`` = #compressed tokens merged.
    """
    feats, t_s, t_e, sizes = comp.feats, comp.t_s, comp.t_e, comp.sizes
    n_span = comp.n_span.clone() if comp.n_span is not None else torch.ones_like(sizes)
    level = torch.ones_like(sizes)
    kind_ok = torch.ones(len(comp), dtype=torch.bool, device=sizes.device)
    for _ in range(max_rounds):
        tau = 0.5 * (t_s + t_e)
        pairs = plan_pairs(tau.cpu(), level.cpu(), kind_ok.cpu(), tau_now, cfg)
        if not pairs:
            break
        L = len(sizes)
        idx_i = torch.tensor([p[0] for p in pairs], device=sizes.device)
        idx_j = torch.tensor([p[1] for p in pairs], device=sizes.device)
        keep = torch.ones(L, dtype=torch.bool, device=sizes.device)
        keep[idx_j] = False
        # duration-weighted content average (== equal weights when segments are equal; matches value averaging in
        # the cache up to the weighting, which is what telescoping.py uses: 0.5/0.5 on entries of equal level)
        f = feats.clone()
        f[idx_i] = 0.5 * (feats[idx_i] + feats[idx_j])
        te = t_e.clone()
        te[idx_i] = t_e[idx_j]
        sz = sizes.clone()
        sz[idx_i] = sizes[idx_i] + sizes[idx_j]
        ns = n_span.clone()
        ns[idx_i] = n_span[idx_i] + n_span[idx_j]
        lv = level.clone()
        lv[idx_i] = level[idx_i] * 2
        feats, t_s, t_e, sizes, n_span, level, kind_ok = (
            f[keep], t_s[keep], te[keep], sz[keep], ns[keep], lv[keep], kind_ok[keep]
        )
    return CompressedAudio(feats, t_s, t_e, sizes, n_span=n_span)
