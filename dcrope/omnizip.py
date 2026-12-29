"""OmniZip (training-free audio-guided audio-video token compression) as an external baseline.

The selection itself is the official ``omnizip`` (``third_party/omnizip_core.py``, unmodified). This module supplies its
inputs the way the official Qwen2.5-Omni hook does:

  * audio importance = attention received in the last audio-encoder layer, softmax over the whole utterance (the
    official code ignores the encoder's windowed ``cu_seqlens`` here), summed over heads and queries, divided by
    heads x length, then averaged over the stride-2 pooling pairs;
  * a media sequence of time chunks [video grids of chunk c][audio of their time span][separator], the audio after
    the last chunk start going to the last chunk. The official code detects chunks as runs of consecutive tokens in
    ``input_ids``; at its 2 fps a 2 s processor chunk holds two whole grids, so the interleaved pruning alternates a
    spatial (even) and a temporal (odd) grid. At our 0.5 fps a grid spans 4 s and the processor's chunker splits
    every grid after the first into 1 + (S - 1) tokens around a 2 s audio run, so the prompt's own runs hold no whole
    frame and the official per-frame pruning would keep every token. Chunks of ``grids_per_chunk`` = 2 whole grids
    keep the official chunk structure (8 s of audio guidance instead of 2 s). Masks map back to the prompt pieces by
    video-token / audio-frame index.

Kept tokens keep their original positions and tau (``DCRoPEThinker.encode_sample``); merged audio anchors carry the
official cross-modal weighted features. Like the official hook, it acts only when a sample has both audio and video.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .third_party.omnizip_core import omnizip

AUDIO_ID, VIDEO_ID, TEXT_ID = 1, 2, 0


@dataclass
class OmniZipConfig:
    enabled: bool = False
    rho_audio: float = 0.4
    rho_video: float = 0.7
    g: int = 3
    contextual_ratio: float = 0.05

    @property
    def active(self) -> bool:
        return self.enabled


def add_omnizip_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("OmniZip baseline")
    group.add_argument("--omnizip", action="store_true", help="compress audio and video tokens with OmniZip")
    group.add_argument("--omnizip_rho_audio", type=float, default=0.4, help="fraction of audio tokens not kept by top-k")
    group.add_argument("--omnizip_rho_video", type=float, default=0.7, help="fraction of video tokens dropped")
    group.add_argument("--omnizip_g", type=int, default=3)
    group.add_argument("--omnizip_contextual_ratio", type=float, default=0.05)


def omnizip_from_args(args) -> OmniZipConfig:
    return OmniZipConfig(
        enabled=bool(args.omnizip),
        rho_audio=args.omnizip_rho_audio,
        rho_video=args.omnizip_rho_video,
        g=args.omnizip_g,
        contextual_ratio=args.omnizip_contextual_ratio,
    )


def received_attention(q: torch.Tensor, k: torch.Tensor, head_chunk: int = 4, seq_chunk: int = 512) -> torch.Tensor:
    """q, k: [H, T, Dh] -> [T] attention received, summed over heads and queries, / (H x T)."""
    scale = q.shape[-1] ** -0.5
    num_heads, T = q.shape[0], q.shape[1]
    importance = torch.zeros(T, device=q.device)
    for h in range(0, num_heads, head_chunk):
        q_h, k_h = q[h : h + head_chunk], k[h : h + head_chunk]
        for i in range(0, T, seq_chunk):
            attn = F.softmax(torch.matmul(q_h[:, i : i + seq_chunk], k_h.transpose(-1, -2)) * scale, dim=-1)
            importance += attn.sum(dim=(0, 1))
    return importance / (num_heads * T)


def pool_pairs(x: torch.Tensor) -> torch.Tensor:
    """Average consecutive pairs, dropping an odd tail (the audio tower's stride-2 pooling)."""
    n = x.shape[0] // 2 * 2
    return x[:n].view(-1, 2).mean(dim=-1)


class AudioAttnProbe:
    """Capture q / k at the last audio-encoder attention; ``importance(lengths)`` splits per utterance."""

    def __init__(self, audio_tower):
        self.attn = audio_tower.layers[-1].self_attn
        self.hidden = None
        self.handle = None

    def __enter__(self):
        def hook(module, args, kwargs):
            self.hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

        self.handle = self.attn.register_forward_pre_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        return False

    @torch.no_grad()
    def importance(self, aftercnn_lens: list[int]) -> list[torch.Tensor]:
        if self.hidden is None:
            raise RuntimeError("the last audio-encoder layer did not run")
        T, _ = self.hidden.shape
        H = self.attn.num_heads
        q = self.attn.q_proj(self.hidden).reshape(T, H, -1).permute(1, 0, 2)
        k = self.attn.k_proj(self.hidden).reshape(T, H, -1).permute(1, 0, 2)
        out, start = [], 0
        for n in aftercnn_lens:
            out.append(pool_pairs(received_attention(q[:, start : start + n], k[:, start : start + n])))
            start += n
        return out


def omnizip_sample(
    pieces: list[dict],
    audio_feats: list[torch.Tensor],
    audio_attn: list[torch.Tensor],
    video_feats: list[torch.Tensor],
    video_grids: list[torch.Tensor],
    video_seconds_per_grid: list[float],
    cfg: OmniZipConfig,
    frame_sec: float = 0.04,
    grids_per_chunk: int = 2,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
    """Return {piece index: (keep [n], feats [n, D])} for every audio / vision piece, or None when the sample lacks
    audio or video. Audio pieces must be uncompressed native frames; ``start`` / ``end`` slice like encode_sample."""
    media = [p for p in pieces if p["type"] in ("audio", "vision")]
    videos = {p["video_idx"] for p in media if p["type"] == "vision"}
    audios = {p["audio_idx"] for p in media if p["type"] == "audio"}
    if not videos or not audios:
        return None
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError(f"OmniZip handles one video and one audio per sample, got {len(videos)} and {len(audios)}")
    video_idx, audio_idx = videos.pop(), audios.pop()
    video, audio, importance = video_feats[video_idx], audio_feats[audio_idx], audio_attn[audio_idx]
    if importance.shape[0] != audio.shape[0]:
        raise ValueError(f"audio importance length {importance.shape[0]} != features {audio.shape[0]}")
    grid = video_grids[video_idx].long().view(1, 3)
    gt, per = int(grid[0, 0]), int(grid[0, 1] // 2) * int(grid[0, 2] // 2)
    if video.shape[0] != gt * per:
        raise ValueError(f"video features {video.shape[0]} != grid tokens {gt * per}")
    n_audio = audio.shape[0]
    spg = float(video_seconds_per_grid[video_idx])
    starts = list(range(0, gt, grids_per_chunk))
    edges = [min(n_audio, round(k * spg / frame_sec)) for k in starts] + [n_audio]
    grid_edges = starts + [gt]

    device = video.device
    audio = audio.to(device, video.dtype)
    rows, ids = [], []
    for c in range(len(starts)):
        v = video[grid_edges[c] * per : grid_edges[c + 1] * per]
        rows += [v, audio[edges[c] : edges[c + 1]], video.new_zeros(1, video.shape[-1])]
        ids += [VIDEO_ID] * v.shape[0] + [AUDIO_ID] * (edges[c + 1] - edges[c]) + [TEXT_ID]
    input_ids = torch.tensor(ids, device=device)
    embeds, keep = omnizip(
        input_embeds=torch.cat(rows, 0),
        attn_logits=importance.to(device),
        input_ids=input_ids,
        audio_token_id=AUDIO_ID,
        video_token_id=VIDEO_ID,
        video_grid_thw=grid,
        audio_tokens_per_sec=25,
        merging_ratio_audio=cfg.rho_audio,
        merging_ratio_v=cfg.rho_video,
        contextual_ratio=cfg.contextual_ratio,
        g=cfg.g,
    )
    is_video, is_audio = input_ids == VIDEO_ID, input_ids == AUDIO_ID
    by_kind = {"vision": (keep[is_video], embeds[is_video]), "audio": (keep[is_audio], embeds[is_audio])}
    out = {}
    for i, piece in enumerate(pieces):
        if piece["type"] in by_kind:
            mask, feats = by_kind[piece["type"]]
            start, end = int(piece.get("start", 0)), int(piece.get("end", mask.shape[0]))
            out[i] = (mask[start:end], feats[start:end])
    return out
