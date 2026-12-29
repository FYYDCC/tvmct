"""Batch assembly: pad audios, re-index pieces, and sample compression/view parameters per sample."""

from __future__ import annotations

import random

import torch

from ..config import DCRoPEConfig

MEL_HOP_SEC = 0.01  # Whisper feature extractor: 100 mel frames / s


class DCRoPECollator:
    def __init__(self, dc_cfg: DCRoPEConfig | None = None, sample_thresholds: bool = True, sample_views: bool = True, seed: int | None = None):
        self.cfg = dc_cfg
        self.sample_thresholds = sample_thresholds
        self.sample_views = sample_views
        self.base_seed = seed
        self.rng = random.Random(seed)
        # video ratios on their own stream, so the audio draws match runs trained without video compression
        self.video_rng = random.Random(seed)
        self._rng_context: int | None = None

    def _ensure_worker_rng(self) -> None:
        """Give every DataLoader worker/process an independent reproducible random stream."""
        info = torch.utils.data.get_worker_info()
        context = -1 if info is None else info.id
        if context == self._rng_context:
            return
        if info is None:
            seed = self.base_seed
        else:
            base = 0 if self.base_seed is None else self.base_seed
            seed = (info.seed + (base + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        self.rng.seed(seed)
        self.video_rng.seed(None if seed is None else seed ^ 0x5F3759DF)
        self._rng_context = context

    def _compression_params(self) -> tuple[float | None, float | None]:
        c = self.cfg.compressor if self.cfg is not None else None
        if c is None or c.kind != "similarity" or not self.sample_thresholds:
            return None, None
        if c.target_ratio_range is not None:
            target_ratio = c.draw_target_ratio(self.rng)
            return c.threshold_for_ratio(target_ratio), target_ratio
        if c.threshold_range is not None:
            return c.draw_threshold(self.rng), None
        return None, None

    def _video_params(self, view: str) -> tuple[bool, float | None, float | None]:
        """(compress, threshold, target ratio) for one video; the full view keeps video uncompressed too."""
        v = self.cfg.video_compressor if self.cfg is not None else None
        if v is None or not v.active or view == "full":
            return False, None, None
        if v.method == "similarity" and v.target_ratio_range is not None:
            ratio = v.draw_target_ratio(self.video_rng)
            return True, v.threshold_for_ratio(ratio), ratio
        return True, None, None

    def _view(self, audio_sec: float) -> str:
        if self.cfg is None or not self.sample_views:
            return "compressed"
        return self.cfg.views.sample(self.rng, audio_sec)

    def __call__(self, items: list[dict]) -> dict:
        self._ensure_worker_rng()
        feats, masks, samples, thresholds, target_ratios, views = [], [], [], [], [], []
        video_values, video_grids, video_seconds_per_grid = [], [], []
        video_compress, video_thresholds, video_target_ratios = [], [], []
        for it in items:
            base = len(feats)
            video_base = len(video_values)
            pieces = []
            for p in it["pieces"]:
                if p["type"] == "audio":
                    pieces.append({**p, "audio_idx": base + p["audio_idx"]})
                elif p["type"] == "vision":
                    pieces.append({**p, "video_idx": video_base + p["video_idx"]})
                else:
                    pieces.append(p)
            feats.extend(it["audio_features"])
            masks.extend(it["audio_masks"])
            video_values.extend(it.get("video_values", []))
            video_grids.extend(it.get("video_grids", []))
            video_seconds_per_grid.extend(it.get("video_seconds_per_grid", []))
            audio_sec = sum(int(m.sum()) for m in it["audio_masks"]) * MEL_HOP_SEC
            samples.append(
                {
                    "id": it["id"],
                    "pieces": pieces,
                    "meta": it.get("meta", {}),
                    "audio_sec": audio_sec,
                    "time_offset": float(it.get("time_offset", 0.0)),
                }
            )
            view = self._view(audio_sec)
            threshold, target_ratio = self._compression_params() if view != "full" else (None, None)
            thresholds.append(threshold)
            target_ratios.append(target_ratio)
            views.append(view)
            for _ in it.get("video_values", []):
                compress, v_threshold, v_ratio = self._video_params(view)
                video_compress.append(compress)
                video_thresholds.append(v_threshold)
                video_target_ratios.append(v_ratio)
        if feats:
            T = max(f.shape[-1] for f in feats)
            mel = torch.zeros(len(feats), feats[0].shape[0], T)
            am = torch.zeros(len(feats), T, dtype=torch.long)
            for k, (f, m) in enumerate(zip(feats, masks)):
                mel[k, :, : f.shape[-1]] = f
                am[k, : m.shape[-1]] = m
        else:
            mel, am = None, None
        if video_values:
            pixels = torch.cat(video_values, dim=0)
            grids = torch.stack(video_grids)
            seconds_per_grid = torch.tensor(video_seconds_per_grid, dtype=torch.float32)
        else:
            pixels = grids = seconds_per_grid = None
        return {
            "input_features": mel,
            "feature_attention_mask": am,
            "pixel_values_videos": pixels,
            "video_grid_thw": grids,
            "video_second_per_grid": seconds_per_grid,
            "samples": samples,
            "thresholds": thresholds,
            "target_ratios": target_ratios,
            "views": views,
            "video_compress": video_compress,
            "video_thresholds": video_thresholds,
            "video_target_ratios": video_target_ratios,
        }
