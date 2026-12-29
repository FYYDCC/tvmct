"""DCRoPEThinker: training / inference wrapper around the patched Qwen2.5-Omni Thinker.

Pipeline per batch (all on the ``inputs_embeds`` path -- no ``<|AUDIO|>`` placeholder counting, so a content-dependent
compression ratio is never a problem):

    mel -> [frozen audio tower] -> 25 Hz features -> [causal compressor] -> (feats, t_s, t_e)
    text ids -> embed_tokens
    concat pieces in order -> inputs_embeds [B, L, D], labels [B, L]
    Segment list -> build_positions -> position_ids [3,B,L], tau, dur, tau', kind
    ctx.set_batch(tau, tau, tau') -> thinker(inputs_embeds, position_ids, attention_mask, labels) -> loss
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .aging import age_compressed
from .compressor import CompressedAudio, StreamingCompressor
from .config import DCRoPEConfig
from .diag import apply_clock_diag, apply_order_diag, clock_diag_active, order_diag_active
from .omnizip import AudioAttnProbe, OmniZipConfig, omnizip_sample
from .patch import DC_PARAMS, apply_dcrope
from .positions import KIND_AUDIO, KIND_TEXT, PositionPack, Segment, build_positions, pad_and_stack
from .video_compress import LastBlockProbe, compress_video, merged_token_stats

IGNORE_INDEX = -100


@dataclass
class EncodedSample:
    embeds: torch.Tensor  # [L, D]
    labels: torch.Tensor  # [L]
    pack: PositionPack
    audio_tokens: int
    audio_frames: int
    video_tokens: int = 0
    view: str = "compressed"


class DCRoPEThinker(nn.Module):
    def __init__(self, thinker, cfg: DCRoPEConfig, freeze_audio_tower: bool = True, strict_version: bool = True):
        super().__init__()
        self.thinker = thinker
        self.cfg = cfg
        self.ctx = apply_dcrope(thinker, cfg, strict_version=strict_version)
        self.compressor = StreamingCompressor(cfg.compressor)
        self.freeze_audio_tower = freeze_audio_tower
        self.dc_stats: dict | None = None
        self.max_sequence_tokens: int | None = None  # None -> the host's max_position_embeddings
        if freeze_audio_tower:
            for p in thinker.audio_tower.parameters():
                p.requires_grad_(False)
        for p in thinker.visual.parameters():
            p.requires_grad_(False)
        self.vision_t = cfg.vision_clock
        self.video_compressor = cfg.video_compressor
        self.omnizip = OmniZipConfig()

    # ------------------------------------------------------------------------------------------------ helpers
    @property
    def text_model(self):
        return self.thinker.model

    @property
    def device(self):
        return self.thinker.model.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.thinker.model.embed_tokens.weight.dtype

    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.thinker.get_input_embeddings()(ids.to(self.device))

    def encode_audio(self, input_features: torch.Tensor, feature_attention_mask: torch.Tensor, return_attn: bool = False):
        """Run the audio tower on a padded mel batch; return a list of per-utterance features [T_i, D] (25 Hz).

        return_attn: also return per-utterance OmniZip audio importance [T_i] (None when OmniZip is inactive);
        pass it to ``encode_sample(audio_attn=...)``."""
        ctx_mgr = torch.no_grad() if self.freeze_audio_tower else torch.enable_grad()
        attn = None
        with ctx_mgr:
            input_features = input_features.to(self.device, self.thinker.audio_tower.dtype)
            feature_attention_mask = feature_attention_mask.to(self.device)
            cnn_lens, out_lens = self.thinker.audio_tower._get_feat_extract_output_lengths(feature_attention_mask.sum(-1))
            if self.omnizip.active:
                with AudioAttnProbe(self.thinker.audio_tower) as probe:
                    out = self.thinker.get_audio_features(input_features, feature_attention_mask, return_dict=True)
                attn = probe.importance(cnn_lens.tolist())
            else:
                out = self.thinker.get_audio_features(input_features, feature_attention_mask, return_dict=True)
            feats = out.last_hidden_state.to(self.dtype)  # [sum_T, D]
        feats = list(torch.split(feats, out_lens.tolist(), dim=0))
        if return_attn:
            return feats, attn
        if self.omnizip.active:
            raise ValueError("OmniZip is active: call encode_audio(..., return_attn=True)")
        return feats

    def encode_video(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, return_keep: bool = False,
                     thresholds: list[float | None] | None = None, enabled: list[bool] | None = None):
        """Run the frozen visual tower and split its pooled LLM features per video.

        return_keep: also return per-video token spans of ``self.video_compressor`` (0 = dropped, k = stands for k
        temporal grids; None entries when inactive); pass them to ``encode_sample(video_keep=...)``.
        thresholds: per-video similarity thresholds (training draws them per sample), else the config's.
        enabled: per-video switch (training leaves full-view samples uncompressed); default all."""
        visual = self.thinker.visual
        cfg = self.video_compressor
        merge = int(getattr(visual, "spatial_merge_size", 2))
        lengths = (grid_thw.prod(-1) // (merge * merge)).tolist()
        thresholds = thresholds or [None] * len(lengths)
        probe_attn = cfg.active and cfg.method == "visionzip"
        with torch.no_grad():
            grid_dev = grid_thw.to(self.device)
            if probe_attn:
                with LastBlockProbe(visual) as probe:
                    out = self.thinker.get_video_features(pixel_values.to(self.device), grid_dev, return_dict=True)
            else:
                out = self.thinker.get_video_features(pixel_values.to(self.device), grid_dev, return_dict=True)
            feats = list(torch.split(out.pooler_output.to(self.dtype), lengths, dim=0))
            keeps: list[torch.Tensor | None] = [None] * len(feats)
            if cfg.active:
                if probe_attn:
                    attn, keys = merged_token_stats(visual, grid_dev, probe.received, probe.keys)
                    stats = list(zip(attn.split(lengths), keys.split(lengths)))
                else:
                    stats = [(None, None)] * len(feats)
                for i, (a, k) in enumerate(stats):
                    if enabled is not None and not enabled[i]:
                        continue
                    keeps[i], feats[i] = compress_video(
                        feats[i], grid_thw[i].tolist(), merge, a, k, cfg, threshold=thresholds[i]
                    )
        if return_keep:
            return feats, keeps
        if cfg.active:
            raise ValueError("video compressor is active: call encode_video(..., return_keep=True)")
        return feats

    def compress(self, feats: torch.Tensor, threshold: float | None = None, t_offset: float = 0.0, kind: str | None = None) -> CompressedAudio:
        return self.compressor(feats, threshold=threshold, t_offset=t_offset, kind=kind)

    # ------------------------------------------------------------------------------------------------ assembly
    def encode_sample(
        self,
        pieces: list[dict],
        audio_feats: list[torch.Tensor],
        video_feats: list[torch.Tensor] | None = None,
        video_grids: list[torch.Tensor] | None = None,
        video_seconds_per_grid: list[float] | None = None,
        threshold: float | None = None,
        view: str = "compressed",
        time_offset: float = 0.0,
        video_keep: list[torch.Tensor | None] | None = None,
        audio_attn: list[torch.Tensor] | None = None,
    ) -> EncodedSample:
        """pieces: ordered list of {"type": "text", "ids": LongTensor, "labels": LongTensor} |
        {"type": "audio", "audio_idx": int}. Audio tokens are never supervised.

        view: "full" (no compression), "compressed" (compressor as configured), "aged" (compressed, then age-tiered
        merges relative to tau_now = end of the last audio -- the training-time picture of the Telescoping cache).
        Several audio pieces in one sample are placed on one session timeline (each starts where the previous ended).
        time_offset: absolute start (seconds) of a clip cut from a longer recording. It shifts tau for every media
        token and everything after it; the prompt text before the media stays at the session start (tau = 0) as the
        anchor that makes the offset visible to relative RoPE. Host-time positions (vision_t="host") shift by the
        same amount on the t x 25 grid, while ordinal vision positions (split_vision_t="ordinal") still start at the
        clip, so n and tau no longer advance in lockstep.
        video_keep: per-video keep masks from ``encode_video(..., return_keep=True)``; dropped tokens leave their slots
        empty, so kept tokens and everything after the video sit exactly where they would without compression.
        audio_attn: per-utterance importance from ``encode_audio(..., return_attn=True)``. With OmniZip active, audio
        stays uncompressed (native frames) and OmniZip prunes audio and video tokens, again leaving slots empty.
        """
        if self.video_compressor.active and video_feats and video_keep is None:
            raise ValueError("video compressor is active: pass video_keep from encode_video(..., return_keep=True)")
        omni = self.omnizip.active
        if omni:
            if self.video_compressor.active:
                raise ValueError("OmniZip and the video compressor are mutually exclusive")
            if view == "aged" or self.cfg.compressor.kind != "none":
                raise ValueError("OmniZip runs on uncompressed audio: use compressor 'none' and no aged view")
            if audio_feats and audio_attn is None:
                raise ValueError("OmniZip is active: pass audio_attn from encode_audio(..., return_attn=True)")
        # pass 1: compress every audio piece on a shared timeline
        video_feats = video_feats or []
        video_grids = video_grids or []
        video_seconds_per_grid = video_seconds_per_grid or []
        comps: dict[int, CompressedAudio] = {}
        audio_offsets: dict[int, float] = {}
        t_cursor = float(time_offset)
        position_id_per_seconds = getattr(self.thinker.config, "position_id_per_seconds", 25)
        host_shift = round(float(time_offset) * position_id_per_seconds) if self.vision_t == "host" else 0
        for piece in pieces:
            if piece["type"] == "audio" and piece["audio_idx"] not in comps:
                feats = audio_feats[piece["audio_idx"]]
                audio_offsets[piece["audio_idx"]] = t_cursor
                kind = "none" if view == "full" or omni else None
                comp = self.compress(feats, threshold=threshold, t_offset=t_cursor, kind=kind)
                comps[piece["audio_idx"]] = comp
                if len(comp):
                    t_cursor = float(comp.t_e[-1])
        if view == "aged":
            for k, comp in comps.items():
                comps[k] = age_compressed(comp, tau_now=t_cursor, cfg=self.cfg.telescoping)
        omni_keep = (
            omnizip_sample(
                pieces, audio_feats, audio_attn, video_feats, video_grids, video_seconds_per_grid, self.omnizip,
                frame_sec=self.cfg.compressor.frame_sec,
            )
            if omni
            else None
        ) or {}

        # pass 2: assemble
        embeds, labels, segments = [], [], []
        vision_rate = []  # per token: t steps per second of the vision clock (0 for text / audio)
        vision_spg = []  # per token: seconds per grid (0 for text / audio)
        av_dt = []  # per token: host t minus ordinal t (video only; av_host_clock)
        n_audio_tokens = n_audio_frames = n_video_tokens = 0
        for piece_idx, piece in enumerate(pieces):
            if piece["type"] == "text":
                ids = piece["ids"].to(self.device)
                embeds.append(self.embed_text(ids))
                lab = piece.get("labels")
                labels.append(lab.to(self.device) if lab is not None else torch.full_like(ids, IGNORE_INDEX))
                local_pos = torch.zeros(3, ids.shape[0], dtype=torch.long) if piece.get("parallel_position") else None
                segments.append(Segment("text", ids.shape[0], position_ids=local_pos))
                vision_rate.append(torch.zeros(ids.shape[0]))
                vision_spg.append(torch.zeros(ids.shape[0]))
                av_dt.append(torch.zeros(ids.shape[0]))
            elif piece["type"] == "audio":
                comp = comps[piece["audio_idx"]]
                native_start = (
                    (comp.t_s - audio_offsets[piece["audio_idx"]]) / self.cfg.compressor.frame_sec
                ).round().long()
                n_native = audio_feats[piece["audio_idx"]].shape[0]
                if self.cfg.audio_pos != "ordinal":
                    comp_ord = native_start
                else:
                    comp_ord = torch.cumsum(comp.ordinal_span.long(), 0) - comp.ordinal_span.long()
                if "start" in piece or "end" in piece:
                    start = int(piece.get("start", 0))
                    end = int(piece.get("end", n_native))
                    keep = (native_start >= start) & (native_start < end)
                else:
                    keep = torch.ones(len(comp), dtype=torch.bool, device=comp.feats.device)
                feats = comp.feats[keep]
                tau = comp.tau[keep]
                dur = comp.dur[keep]
                ords = comp_ord[keep]
                local_pos = (ords + host_shift).view(1, -1).expand(3, -1)
                pos_max = tau_tail = None
                if self.cfg.audio_pos != "ordinal" and len(feats):
                    last_native = (end if "start" in piece or "end" in piece else n_native) - 1
                    pos_max = last_native + host_shift
                if piece_idx in omni_keep:
                    sel, feats = omni_keep[piece_idx]
                    pos_max = int(local_pos.max()) if len(sel) else None
                    tau_tail = float(tau[-1]) if len(sel) else None
                    feats = feats[sel]
                    sel = sel.to(tau.device)
                    tau, dur, local_pos = tau[sel], dur[sel], local_pos[:, sel.to(local_pos.device)]
                embeds.append(feats.to(self.dtype))
                labels.append(torch.full((len(feats),), IGNORE_INDEX, dtype=torch.long, device=self.device))
                segments.append(
                    Segment(
                        "audio",
                        len(feats),
                        tau=tau,
                        dur=dur,
                        position_ids=local_pos,
                        pos_max=pos_max,
                        tau_tail=tau_tail,
                        group=piece.get("group"),
                    )
                )
                vision_rate.append(torch.zeros(len(feats)))
                vision_spg.append(torch.zeros(len(feats)))
                av_dt.append(torch.zeros(len(feats)))
                n_audio_tokens += len(feats)
                n_audio_frames += end - start if "start" in piece or "end" in piece else audio_feats[piece["audio_idx"]].shape[0]
            elif piece["type"] == "vision":
                video_idx = piece["video_idx"]
                grid = video_grids[video_idx].long().cpu()
                gt, raw_h, raw_w = map(int, grid.tolist())
                merge = int(getattr(self.thinker.visual, "spatial_merge_size", 2))
                gh, gw = raw_h // merge, raw_w // merge
                spatial = gh * gw
                total = gt * spatial
                start = int(piece.get("start", 0))
                end = int(piece.get("end", total))
                frame_idx = torch.arange(gt)
                seconds_per_grid = float(video_seconds_per_grid[video_idx])
                frame_tau = frame_idx.float() * seconds_per_grid + float(time_offset)
                t_frac = None
                if self.vision_t == "host":
                    t_idx = (frame_tau * position_id_per_seconds).long()
                elif self.vision_t == "scaled":
                    t_real = frame_idx.double() * seconds_per_grid / self.cfg.vision_t_sec
                    t_idx = t_real.floor().long()
                    t_frac = (t_real - t_idx.double()).float().repeat_interleave(spatial)[start:end]
                else:
                    t_idx = frame_idx
                t_pos = t_idx.view(-1, 1, 1).expand(gt, gh, gw).flatten()
                h_pos = torch.arange(gh).view(1, -1, 1).expand(gt, gh, gw).flatten()
                w_pos = torch.arange(gw).view(1, 1, -1).expand(gt, gh, gw).flatten()
                local_pos = torch.stack([t_pos, h_pos, w_pos])[:, start:end]
                # audio sits at its native frame from the clip start (no host_shift off the host clock)
                host_t = (frame_idx.float() * seconds_per_grid * position_id_per_seconds).long()
                dt = (host_t - t_idx).float().repeat_interleave(spatial)[start:end]
                tau = frame_tau.repeat_interleave(spatial)[start:end]
                feats = video_feats[video_idx][start:end]
                keep = video_keep[video_idx][start:end] if video_keep is not None and video_keep[video_idx] is not None else None
                pos_max = tau_tail = None
                if piece_idx in omni_keep:
                    keep, feats = omni_keep[piece_idx]
                if keep is not None:
                    span = keep.long().cpu()
                    keep = span > 0
                    pos_max = int(local_pos.max()) if local_pos.numel() else None
                    tau_tail = float(tau[-1]) if tau.numel() else None
                    local_pos = local_pos[:, keep]
                    dt = dt[keep]
                    if t_frac is not None:
                        t_frac = t_frac[keep]
                    tau = tau[keep] + (span[keep] - 1).float() * (0.5 * seconds_per_grid)
                    feats = feats[keep.to(feats.device)]
                embeds.append(feats.to(self.dtype))
                labels.append(torch.full((len(feats),), IGNORE_INDEX, dtype=torch.long, device=self.device))
                segments.append(
                    Segment(
                        "vision",
                        len(feats),
                        tau=tau,
                        position_ids=local_pos,
                        pos_max=pos_max,
                        tau_tail=tau_tail,
                        group=piece.get("group"),
                        t_frac=t_frac,
                    )
                )
                rate = {"host": float(position_id_per_seconds), "scaled": 1.0 / self.cfg.vision_t_sec}.get(
                    self.vision_t, 1.0 / seconds_per_grid
                )
                vision_rate.append(torch.full((len(feats),), rate))
                vision_spg.append(torch.full((len(feats),), seconds_per_grid))
                av_dt.append(dt)
                n_video_tokens += len(feats)
            else:
                raise ValueError(piece["type"])
        pack = build_positions(
            segments,
            self.cfg.tau_warp,
            vision_t=self.vision_t,
            position_id_per_seconds=position_id_per_seconds,
            tau_start=float(time_offset),
            session_start=0.0,
        )
        if self.cfg.tau_prime_scope == "vision_text":
            tau_prime = pack.tau_prime.clone()
            tau_prime[pack.kind == KIND_AUDIO] = 0.0
            pack = dataclasses.replace(pack, tau_prime=tau_prime)
        if self.cfg.tau_video_band_limit or self.cfg.tau_video_span:
            pack = dataclasses.replace(pack, vision_spg=torch.cat(vision_spg))
        if self.cfg.av_host_clock and self.ctx.enabled:
            pack = dataclasses.replace(pack, av_dt=torch.cat(av_dt))
        if clock_diag_active(self.cfg):
            pack = apply_clock_diag(pack, torch.cat(vision_rate), self.cfg, audio_rate=float(position_id_per_seconds))
        all_embeds, all_labels = torch.cat(embeds, 0), torch.cat(labels, 0)
        if order_diag_active(self.cfg):
            all_embeds, all_labels, pack = apply_order_diag(
                all_embeds, all_labels, pack, [s.kind for s in segments], [s.length for s in segments], self.cfg
            )
        return EncodedSample(
            all_embeds,
            all_labels,
            pack,
            n_audio_tokens,
            n_audio_frames,
            n_video_tokens,
            view,
        )

    def collate_encoded(self, samples: list[EncodedSample]) -> dict[str, torch.Tensor]:
        L = max(s.embeds.shape[0] for s in samples)
        limit = self.max_sequence_tokens or int(
            getattr(
                self.thinker.config,
                "max_position_embeddings",
                getattr(self.thinker.config.text_config, "max_position_embeddings", 0),
            )
            or 0
        )
        if limit and L > limit:
            raise ValueError(f"assembled sequence length {L} exceeds the {limit}-token limit")
        B = len(samples)
        D = samples[0].embeds.shape[-1]
        embeds = torch.zeros(B, L, D, dtype=self.dtype, device=self.device)
        labels = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=self.device)
        for b, s in enumerate(samples):
            n = s.embeds.shape[0]
            embeds[b, :n] = s.embeds
            labels[b, :n] = s.labels
        packed = pad_and_stack([s.pack for s in samples], pad_to=L)
        packed = {k: v.to(self.device) for k, v in packed.items()}
        packed["inputs_embeds"] = embeds
        packed["labels"] = labels
        return packed

    # ------------------------------------------------------------------------------------------------ forward
    def forward(self, batch: dict):
        """batch: {"input_features", "feature_attention_mask", "samples": [ {"pieces": [...]}, ... ], "thresholds"?}"""
        audio_feats: list[torch.Tensor] = []
        if batch.get("input_features") is not None and batch["input_features"].shape[0] > 0:
            audio_feats = self.encode_audio(batch["input_features"], batch["feature_attention_mask"])
        video_feats: list[torch.Tensor] = []
        video_grids: list[torch.Tensor] = []
        video_seconds_per_grid: list[float] = []
        video_keep = None
        if batch.get("pixel_values_videos") is not None and batch["pixel_values_videos"].shape[0] > 0:
            video_grids = list(batch["video_grid_thw"])
            video_seconds_per_grid = batch["video_second_per_grid"].tolist()
            video_feats, video_keep = self.encode_video(
                batch["pixel_values_videos"],
                batch["video_grid_thw"],
                return_keep=True,
                thresholds=batch.get("video_thresholds") or None,
                enabled=batch.get("video_compress") if "video_compress" in batch else None,
            )
        n = len(batch["samples"])
        thresholds = batch.get("thresholds") or [None] * n
        target_ratios = batch.get("target_ratios") or [None] * n
        views = batch.get("views") or ["compressed"] * n
        encoded = [
            self.encode_sample(
                s["pieces"],
                audio_feats,
                video_feats,
                video_grids,
                video_seconds_per_grid,
                thr,
                view=v,
                time_offset=s.get("time_offset", 0.0),
                video_keep=video_keep,
            )
            for s, thr, v in zip(batch["samples"], thresholds, views)
        ]
        packed = self.collate_encoded(encoded)
        out = self.run_text_model(packed)
        self.dc_stats = {
            "audio_tokens": sum(e.audio_tokens for e in encoded),
            "audio_frames": sum(e.audio_frames for e in encoded),
            "video_tokens": sum(e.video_tokens for e in encoded),
            "seq_len": packed["labels"].shape[1],
            "views": [e.view for e in encoded],
            "target_ratios": target_ratios,
            "video_raw_tokens": sum(int(f.shape[0]) for f in video_feats),
            "video_target_ratios": batch.get("video_target_ratios") or [],
        }
        # Keep this for direct (non-Accelerate) callers. Accelerate may rebuild
        # ModelOutput during mixed-precision conversion and drop custom fields,
        # so the training loop reads the authoritative copy from the module.
        out.dc_stats = self.dc_stats
        return out

    def run_text_model(
        self,
        packed: dict,
        past_key_values=None,
        use_cache: bool = False,
        tau_kv: torch.Tensor | None = None,
        log_mass_kv: torch.Tensor | None = None,
    ):
        """Set the dual-clock context and call the host Thinker on ``inputs_embeds``.

        ``tau_kv`` (streaming): tau of all cache entries followed by the current tokens; defaults to the current tau.
        ``log_mass_kv``: optional [B, Lk] log source-token count per key, added to every attention logit.
        """
        if self.ctx.enabled and self.cfg.content_clock_periods and packed.get("kind") is not None:
            packed = {**packed, "inputs_embeds": self.add_content_clock(packed["inputs_embeds"], packed["tau_prime"],
                                                                        packed["kind"])}
        audio_extent = None
        if self.cfg.audio_extent_rotary and "kind" in packed and "dur" in packed:
            frames = (packed["dur"].float() / self.cfg.compressor.frame_sec).round()
            audio_extent = torch.where(packed["kind"] == KIND_AUDIO, (frames - 1).clamp_min(0), torch.zeros_like(frames))
        self.ctx.set_batch(
            tau_q=packed["tau"], tau_kv=tau_kv, tau_prime=packed["tau_prime"], log_mass_kv=log_mass_kv,
            audio_extent=audio_extent, t_frac=packed.get("t_frac"), vision_spg=packed.get("vision_spg"),
            q_kind=packed.get("kind"), av_dt=packed.get("av_dt"),
        )
        keep_context_for_backward = (
            self.training
            and torch.is_grad_enabled()
            and bool(getattr(self.thinker.model, "gradient_checkpointing", False))
        )
        labels = packed.get("labels")
        try:
            if labels is not None and not use_cache:
                out = self._answer_only_loss(packed, labels)
            else:
                out = self.thinker(
                    inputs_embeds=packed["inputs_embeds"],
                    attention_mask=packed.get("attention_mask"),
                    position_ids=packed["position_ids"],
                    labels=labels,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )
        finally:
            # Checkpointed decoder layers are recomputed during backward and
            # still need tau/tau_kv. The training loop clears this afterwards.
            if not keep_context_for_backward:
                self.ctx.clear()
        return out

    def add_content_clock(self, embeds: torch.Tensor, tau_prime: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """embeds [B, L, hidden] + dc_clock (cos, sin)(2 pi tau' / T) on audio / video tokens (text unchanged)."""
        w = self.text_model.dc_clock  # [hidden, 2F]
        periods = torch.tensor(self.cfg.content_clock_periods, dtype=torch.float32, device=embeds.device)
        ang = tau_prime.float().to(embeds.device)[..., None] * (2.0 * math.pi / periods)  # [B, L, F]
        phi = torch.cat([ang.cos(), ang.sin()], -1) * (kind.to(embeds.device) != KIND_TEXT)[..., None]
        return embeds + (phi @ w.float().t()).to(embeds.dtype)

    def _answer_only_loss(self, packed: dict, labels: torch.Tensor):
        """Causal-LM loss identical to the Thinker's, but ``lm_head`` runs only where a label is supervised.

        Full-sequence logits cost L x vocab (about 20 GB in bf16 at 64K tokens, doubled by the fp32 loss);
        supervised answers are a few hundred tokens.
        """
        from transformers.modeling_outputs import CausalLMOutputWithPast

        hidden = self.thinker.model(
            inputs_embeds=packed["inputs_embeds"],
            attention_mask=packed.get("attention_mask"),
            position_ids=packed["position_ids"],
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != IGNORE_INDEX
        logits = self.thinker.lm_head(hidden[:, :-1][keep])
        loss = F.cross_entropy(logits.float(), targets[keep], reduction="sum") / keep.sum().clamp(min=1)
        return CausalLMOutputWithPast(loss=loss, logits=None)

    # ------------------------------------------------------------------------------------------------ io
    def save_dc_state(self, path: str) -> None:
        state = {"cfg": self.cfg.to_dict()}
        for name in DC_PARAMS:
            if hasattr(self.text_model, name):
                state[name] = getattr(self.text_model, name).detach().cpu()
        torch.save(state, path)

    def load_dc_state(self, path: str) -> None:
        state = torch.load(path, map_location="cpu")
        saved_cfg = state.get("cfg")
        if saved_cfg is not None:
            saved_mode = saved_cfg.get("mode")
            if saved_mode is not None and saved_mode != self.cfg.mode:
                raise ValueError(
                    f"dc_state mode mismatch: checkpoint uses {saved_mode!r}, "
                    f"but the model was initialized with {self.cfg.mode!r}"
                )
        for name in DC_PARAMS:
            if hasattr(self.text_model, name):
                if state.get(name) is None:
                    if name != "dc_lam":
                        raise KeyError(f"dc_state has no {name} but the config creates it")
                    continue
                with torch.no_grad():
                    getattr(self.text_model, name).copy_(state[name].to(getattr(self.text_model, name).device))
        for name in filter(None, self.cfg.diag_zero_dc.split(",")):
            if not hasattr(self.text_model, name):
                raise ValueError(f"diag_zero_dc: the config creates no {name}")
            with torch.no_grad():
                getattr(self.text_model, name).zero_()


def load_thinker(model_path: str, dtype=torch.bfloat16, attn_implementation: str = "sdpa", device_map=None):
    """Load only the Thinker (audio tower + vision + LLM) from the full Qwen2.5-Omni checkpoint; the Talker is not needed."""
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    return Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path, dtype=dtype, attn_implementation=attn_implementation, device_map=device_map
    )
