"""TauCache (model-level per-entry time metadata) and TelescopingCache (age-tiered, time-faithful KV merging).

Merging rule for a pair of consecutive same-level entries (i, j=i+1), per layer:

    k~ = R(n~, tau'~) . mean( R(n_i, tau'_i)^-1 k_i , R(n_j, tau'_j)^-1 k_j )      (exact: RoPE rotations are orthogonal)
    v~ = mean(v_i, v_j)
    tau~ = (d_i tau_i + d_j tau_j) / (d_i + d_j),   d~ = d_i + d_j,   tau'~ likewise duration-weighted
    n~ = n_i (first ordinal of the group)  -> after merging, ordinal gaps stay in the closed set {1,2,4,8}

Only entries whose ``kind`` is in ``cfg.merge_kinds`` (default: audio) are merged; text entries are barriers.
Merge levels are decided by token *age* a = tau_now - tau via ``cfg.tier_boundaries_sec`` (T0 1x, T1 2x, T2 4x, T3 8x).
Batch size 1 only (streaming).
"""

from __future__ import annotations

import torch
from transformers import DynamicCache

from .aging import plan_pairs, target_level
from .config import TelescopingConfig
from .positions import KIND_TEXT, PositionPack
from .rotary import cos_sin_for, rotate_keys, unrotate_keys


class TauCache:
    """1-D metadata arrays, index-synchronized with the KV entries (B=1)."""

    def __init__(self, device="cpu"):
        self.device = device
        self.pos = torch.zeros(3, 0, dtype=torch.long, device=device)
        self.tau = torch.zeros(0, device=device)
        self.dur = torch.zeros(0, device=device)
        self.tau_prime = torch.zeros(0, device=device)
        self.kind = torch.zeros(0, dtype=torch.int8, device=device)
        self.level = torch.zeros(0, dtype=torch.long, device=device)

    def __len__(self) -> int:
        return self.tau.shape[0]

    def append_pack(self, pack: PositionPack) -> None:
        d = self.device
        self.pos = torch.cat([self.pos, pack.position_ids.to(d)], dim=1)
        self.tau = torch.cat([self.tau, pack.tau.to(d)])
        self.dur = torch.cat([self.dur, pack.dur.to(d)])
        self.tau_prime = torch.cat([self.tau_prime, pack.tau_prime.to(d)])
        self.kind = torch.cat([self.kind, pack.kind.to(d)])
        self.level = torch.cat([self.level, torch.ones(pack.length, dtype=torch.long, device=d)])

    def append_single(self, n: int, tau: float, dur: float, tau_prime: float, kind: int = KIND_TEXT) -> None:
        d = self.device
        self.pos = torch.cat([self.pos, torch.full((3, 1), n, dtype=torch.long, device=d)], dim=1)
        self.tau = torch.cat([self.tau, torch.tensor([tau], device=d)])
        self.dur = torch.cat([self.dur, torch.tensor([dur], device=d)])
        self.tau_prime = torch.cat([self.tau_prime, torch.tensor([tau_prime], device=d)])
        self.kind = torch.cat([self.kind, torch.tensor([kind], dtype=torch.int8, device=d)])
        self.level = torch.cat([self.level, torch.ones(1, dtype=torch.long, device=d)])

    def tau_kv_for(self, tau_q: torch.Tensor) -> torch.Tensor:
        """[1, L_cache + L_q]: tau of every key the current queries will see."""
        return torch.cat([self.tau.view(1, -1), tau_q.view(1, -1).to(self.device)], dim=1)

    @property
    def next_n(self) -> int:
        return int(self.pos.max().item()) + 1 if len(self) else 0

    def stats(self) -> dict:
        lv = self.level
        return {
            "entries": len(self),
            "frames_represented": int(lv.sum().item()),
            "level_hist": {int(k): int((lv == k).sum().item()) for k in lv.unique().tolist()} if len(self) else {},
        }


class TelescopingCache(DynamicCache):
    """DynamicCache + Telescoping merges. Construct with the wrapper's rotary module so keys can be (un)rotated exactly."""

    def __init__(self, rotary_module, mrope_section: list[int], cfg: TelescopingConfig, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.rotary = rotary_module
        self.mrope_section = list(mrope_section)
        self.tcfg = cfg
        self.meta = TauCache(device=device)
        self.merge_log: list[dict] = []

    # ------------------------------------------------------------------------------------- layer access (HF 5.x)
    def _kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self.layers[layer_idx]
        return layer.keys, layer.values

    def _set_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        layer = self.layers[layer_idx]
        layer.keys, layer.values = k, v

    def num_layers(self) -> int:
        return len(self.layers)

    # ------------------------------------------------------------------------------------- scheduling
    def target_level(self, age: torch.Tensor) -> torch.Tensor:
        return target_level(age, self.tcfg)

    def plan(self, tau_now: float) -> list[tuple[int, int]]:
        """Same scheduler as the training-time aged-view (aging.plan_pairs), applied to the cache metadata."""
        m = self.meta
        if len(m) < 2:
            return []
        from .positions import KIND_AUDIO, KIND_VISION

        codes = {"audio": KIND_AUDIO, "vision": KIND_VISION, "text": KIND_TEXT}
        kind_ok = torch.zeros(len(m), dtype=torch.bool, device=m.device)
        for k in self.tcfg.merge_kinds:
            kind_ok |= m.kind == codes[k]
        return plan_pairs(m.tau.cpu(), m.level.cpu(), kind_ok.cpu(), tau_now, self.tcfg)

    # ------------------------------------------------------------------------------------- merging
    @torch.no_grad()
    def merge_pairs(self, pairs: list[tuple[int, int]]) -> None:
        if not pairs:
            return
        m = self.meta
        L = len(m)
        dev = m.device
        idx_i = torch.tensor([p[0] for p in pairs], device=dev)
        idx_j = torch.tensor([p[1] for p in pairs], device=dev)
        keep = torch.ones(L, dtype=torch.bool, device=dev)
        keep[idx_j] = False

        # ---- new metadata
        d_i, d_j = m.dur[idx_i], m.dur[idx_j]
        w_i = torch.where(d_i + d_j > 0, d_i / (d_i + d_j).clamp_min(1e-9), torch.full_like(d_i, 0.5))
        w_j = 1.0 - w_i
        tau_new = w_i * m.tau[idx_i] + w_j * m.tau[idx_j]
        tp_new = w_i * m.tau_prime[idx_i] + w_j * m.tau_prime[idx_j]
        dur_new = d_i + d_j
        pos_new = m.pos[:, idx_i]  # n~ = first ordinal
        level_new = m.level[idx_i] * 2

        # ---- per-layer key/value surgery
        k0, _ = self._kv(0)
        dtype = k0.dtype
        kdev = k0.device
        cos_i, sin_i = cos_sin_for(self.rotary, m.pos[:, idx_i].to(kdev)[:, None], m.tau_prime[idx_i].to(kdev)[None], self.mrope_section, dtype)
        cos_j, sin_j = cos_sin_for(self.rotary, m.pos[:, idx_j].to(kdev)[:, None], m.tau_prime[idx_j].to(kdev)[None], self.mrope_section, dtype)
        cos_n, sin_n = cos_sin_for(self.rotary, pos_new.to(kdev)[:, None], tp_new.to(kdev)[None], self.mrope_section, dtype)
        keep_dev = keep.to(kdev)
        ii, jj = idx_i.to(kdev), idx_j.to(kdev)
        for l in range(self.num_layers()):
            K, V = self._kv(l)  # [1, Hkv, L, D]
            ki = unrotate_keys(K[:, :, ii], cos_i, sin_i)
            kj = unrotate_keys(K[:, :, jj], cos_j, sin_j)
            k_new = rotate_keys(0.5 * (ki + kj), cos_n, sin_n)
            v_new = 0.5 * (V[:, :, ii] + V[:, :, jj])
            K2, V2 = K.clone(), V.clone()
            K2[:, :, ii] = k_new.to(K.dtype)
            V2[:, :, ii] = v_new.to(V.dtype)
            self._set_kv(l, K2[:, :, keep_dev].contiguous(), V2[:, :, keep_dev].contiguous())

        # ---- commit metadata
        m.tau[idx_i], m.tau_prime[idx_i], m.dur[idx_i], m.level[idx_i] = tau_new, tp_new, dur_new, level_new
        m.pos[:, idx_i] = pos_new
        m.pos = m.pos[:, keep]
        m.tau, m.dur, m.tau_prime = m.tau[keep], m.dur[keep], m.tau_prime[keep]
        m.kind, m.level = m.kind[keep], m.level[keep]

    @torch.no_grad()
    def telescope(self, tau_now: float, max_rounds: int = 4) -> int:
        """Run merge rounds until no pair is eligible (a token may climb several tiers in one call). Returns #merges."""
        total = 0
        for _ in range(max_rounds):
            pairs = self.plan(tau_now)
            if not pairs:
                break
            self.merge_pairs(pairs)
            total += len(pairs)
        if total:
            self.merge_log.append({"tau_now": tau_now, "merges": total, **self.meta.stats()})
        return total

    def compression_ratio(self) -> float:
        s = self.meta.stats()
        return s["frames_represented"] / max(s["entries"], 1)
