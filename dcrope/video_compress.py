"""Video token compression on the frozen Qwen2.5-Omni vision tower.

Compression selects LLM video tokens and rewrites some of them (VisionZip contextual tokens, cross-grid segment means);
every kept token keeps its first grid's (t, h, w) position, so the 0.5 fps frame grid is untouched. A token's span is
the number of temporal grids it stands for (0 = dropped); a token spanning k grids takes tau = the mean of their
timestamps (``DCRoPEThinker.encode_sample``), like a merged audio segment.

Cross-grid merging (``similarity`` / ``fixed``) works per spatial location (h, w) on consecutive temporal grids:
``similarity`` starts a new segment when cos(token_t, token_{t-1}) < threshold or the segment holds ``max_grids``
grids (the audio compressor's adjacent rule and cap); ``fixed`` cuts every ``fixed_factor`` grids.

VisionZip (Yang et al., CVPR 2025) follows the official Qwen2.5-VL port (dvlab-research/VisionZip,
``Qwen2_5_VL/qwen2_5vl_visionzip.py``):
  * importance = softmax(q k^T / sqrt(d)) of the last vision block, mean over heads, summed over queries, averaged
    over the 4 patches of a merged token; keys = last-block keys averaged the same way and over heads;
  * dominant tokens = top-k importance; contextual tokens = uniformly strided targets among the rest, every other
    remaining token assigned to its most key-similar target, contextual = target + mean(assigned), placed at the
    target's slot.
The official code runs on one image. For video the selection is done per temporal grid: the last block is a
full-attention block whose ``cu_seqlens`` already restrict attention to one grid, and the dominant/contextual
budget is split 54:10 as in the paper's 64-token setting.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import VIDEO_COMPRESSORS as METHODS
from .config import VideoCompressorConfig


def add_video_compressor_args(parser) -> None:
    parser.add_argument("--video_compressor", choices=METHODS, default=None,
                        help="default: the checkpoint's training setting (none for older checkpoints)")
    parser.add_argument("--video_retention", type=float, default=1.0, help="visionzip: kept fraction per temporal grid")
    parser.add_argument("--video_threshold", type=float, default=None, help="similarity: cosine threshold")
    parser.add_argument("--video_target_ratio", type=float, default=None,
                        help="similarity: threshold from the checkpoint's calibration anchors for this ratio")
    parser.add_argument("--video_fixed_factor", type=int, default=1, help="fixed: grids merged per token")
    parser.add_argument("--video_max_grids", type=int, default=4, help="similarity: segment cap in grids")


def video_compressor_from_args(args, trained: VideoCompressorConfig) -> VideoCompressorConfig:
    """Eval setting: the checkpoint's own when --video_compressor is not given, else the flags (anchors kept)."""
    if args.video_compressor is None:
        method = trained.method
        if trained.target_ratio_range is not None and args.video_target_ratio is None and args.video_threshold is None:
            raise SystemExit("this checkpoint trained with random video ratios: pass --video_target_ratio or --video_threshold")
    else:
        method = args.video_compressor
    threshold = args.video_threshold
    if method == "similarity" and threshold is None and args.video_target_ratio is not None:
        if not trained.ratio_threshold_anchors:
            raise SystemExit("--video_target_ratio needs calibration anchors in the checkpoint; pass --video_threshold")
        threshold = trained.threshold_for_ratio(args.video_target_ratio)
    if args.video_compressor is None and threshold is None:
        threshold = trained.threshold
    return VideoCompressorConfig(
        method=method,
        retention=args.video_retention if args.video_compressor is not None else trained.retention,
        threshold=threshold,
        fixed_factor=args.video_fixed_factor if args.video_compressor is not None else trained.fixed_factor,
        max_grids=args.video_max_grids if args.video_compressor is not None else trained.max_grids,
        ratio_threshold_anchors=trained.ratio_threshold_anchors,
    )


def last_block_attention(attn: nn.Module, hidden: torch.Tensor, cu_seqlens: torch.Tensor, freqs: torch.Tensor | None):
    """Received attention [L] and head-averaged keys [L, Dh] of one vision attention module, per cu_seqlens chunk."""
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import apply_rotary_pos_emb_vision

    L = hidden.shape[0]
    q = attn.q(hidden).reshape(L, attn.num_heads, -1)
    k = attn.k(hidden).reshape(L, attn.num_heads, -1)
    if freqs is not None:
        q = apply_rotary_pos_emb_vision(q.unsqueeze(0), freqs).squeeze(0)
        k = apply_rotary_pos_emb_vision(k.unsqueeze(0), freqs).squeeze(0)
    received = torch.empty(L, dtype=torch.float32, device=hidden.device)
    bounds = cu_seqlens.tolist()
    for s, e in zip(bounds[:-1], bounds[1:]):
        qc = q[s:e].transpose(0, 1).float()
        kc = k[s:e].transpose(0, 1).float()
        probs = torch.softmax(qc @ kc.transpose(1, 2) / (qc.shape[-1] ** 0.5), dim=-1)
        received[s:e] = probs.mean(0).sum(0)
    return received, k.float().mean(1)


class LastBlockProbe:
    """Context manager that records VisionZip statistics from the last block of a Qwen2.5-Omni vision encoder."""

    def __init__(self, visual: nn.Module):
        self.module = visual.blocks[-1].attn
        self.received: torch.Tensor | None = None
        self.keys: torch.Tensor | None = None

    def _hook(self, module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        freqs = kwargs.get("position_embeddings", kwargs.get("rotary_pos_emb"))
        with torch.no_grad():
            self.received, self.keys = last_block_attention(module, hidden, kwargs["cu_seqlens"], freqs)

    def __enter__(self):
        self.handle = self.module.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def merged_token_stats(visual: nn.Module, grid_thw: torch.Tensor, received: torch.Tensor, keys: torch.Tensor):
    """Patch-level (window order) statistics -> per merged LLM token, in the encoder's output order."""
    from transformers.vision_utils import get_vision_window_index

    window_index, _ = get_vision_window_index(
        grid_thw, spatial_merge_size=visual.spatial_merge_size, window_size=visual.window_size, patch_size=visual.patch_size
    )
    reverse = torch.argsort(window_index.to(received.device))
    unit = visual.spatial_merge_size**2
    attn = received.view(-1, unit).mean(-1)[reverse]
    key = keys.view(-1, unit, keys.shape[-1]).mean(1)[reverse]
    return attn, key


def frame_budget(spatial: int, retention: float, dominant_share: float) -> tuple[int, int]:
    keep = min(spatial, max(1, round(retention * spatial)))
    dominant = min(keep, max(1, round(keep * dominant_share)))
    return dominant, keep - dominant


def visionzip_select(hidden: torch.Tensor, attn: torch.Tensor, keys: torch.Tensor, dominant_num: int, contextual_num: int):
    """One temporal grid. hidden [S, D], attn [S], keys [S, Dk] -> (kept slot indices ascending, hidden with contextual
    tokens written into their target slots)."""
    S = hidden.shape[0]
    device = hidden.device
    topk_indices = torch.topk(attn, dominant_num).indices
    mask = torch.zeros(S, dtype=torch.bool, device=device)
    mask[topk_indices] = True
    contextual_mask = ~mask
    false_pos = contextual_mask.nonzero(as_tuple=True)[0]
    select_mask = mask.clone()
    out = hidden
    n_rem = false_pos.numel()
    if contextual_num > 0 and n_rem > 0:
        metric_filtered = keys[contextual_mask].float()
        metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)
        step = max(1, n_rem // contextual_num)
        target_indices = torch.arange(0, n_rem, step, device=device)[:contextual_num]
        target_tokens = metric_normalized[target_indices]
        is_target = torch.isin(torch.arange(n_rem, device=device), target_indices)
        tokens_to_merge = metric_normalized[~is_target]
        similarity = tokens_to_merge @ target_tokens.T
        assign_one_hot = torch.zeros(tokens_to_merge.shape[0], target_indices.numel(), dtype=torch.float32, device=device)
        assign_one_hot.scatter_(1, similarity.argmax(dim=1).unsqueeze(-1), 1)
        counts = assign_one_hot.sum(dim=0).clamp(min=1).unsqueeze(-1)
        hidden_filtered = hidden[contextual_mask]
        hidden_to_merge = hidden_filtered[~is_target].float()
        aggregated_hidden = (assign_one_hot.T @ hidden_to_merge) / counts
        contextual_tokens = hidden_filtered[target_indices].float() + aggregated_hidden
        slots = false_pos[target_indices]
        select_mask[slots] = True
        out = hidden.clone()
        out[slots] = contextual_tokens.to(hidden.dtype)
    return select_mask.nonzero(as_tuple=True)[0], out


def temporal_segments(feats: torch.Tensor, threshold: float | None, fixed_factor: int, max_grids: int) -> torch.Tensor:
    """feats [T, S, D] -> segment start flags [T, S] bool. ``threshold`` None = fixed-rate cuts."""
    T, S, _ = feats.shape
    t = torch.arange(T, device=feats.device).view(-1, 1).expand(T, S)
    if threshold is None:
        return t % fixed_factor == 0
    sim = torch.nn.functional.cosine_similarity(feats[1:].float(), feats[:-1].float(), dim=-1)
    starts = torch.ones(T, S, dtype=torch.bool, device=feats.device)
    starts[1:] = sim < threshold
    run = torch.zeros(S, dtype=torch.long, device=feats.device)
    for k in range(T):
        run = torch.where(starts[k] | (run >= max_grids), torch.zeros_like(run), run)
        starts[k] |= run == 0
        run = run + 1
    return starts


def merge_segments(feats: torch.Tensor, starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """feats [T, S, D], starts [T, S] -> (span [T, S]: grids per segment at its first grid, else 0; feats with each
    segment's mean written into its first grid)."""
    T, S, D = feats.shape
    seg = torch.cumsum(starts.long(), 0) - 1  # segment index within each location
    span = torch.zeros(T, S, dtype=torch.long, device=feats.device)
    total = torch.zeros(T, S, D, dtype=torch.float32, device=feats.device)
    span.scatter_add_(0, seg, torch.ones_like(seg))
    total.scatter_add_(0, seg.unsqueeze(-1).expand(T, S, D), feats.float())
    first = torch.where(starts)
    out = feats.clone()
    out[first] = (total[seg[first], first[1]] / span[seg[first], first[1]].unsqueeze(-1)).to(feats.dtype)
    spans = torch.zeros(T, S, dtype=torch.long, device=feats.device)
    spans[first] = span[seg[first], first[1]]
    return spans, out


def compress_video(feats: torch.Tensor, grid_thw, merge: int, attn, keys, cfg: VideoCompressorConfig, threshold=None):
    """One video. feats [N, D] in (t, h, w) order -> (span [N] long, feats with merged / contextual tokens written in).
    ``attn`` / ``keys`` are VisionZip's last-block statistics (unused otherwise); ``threshold`` overrides cfg's."""
    gt, raw_h, raw_w = (int(x) for x in grid_thw)
    spatial = (raw_h // merge) * (raw_w // merge)
    assert feats.shape[0] == gt * spatial
    if cfg.method in ("similarity", "fixed"):
        grid = feats.view(gt, spatial, -1)
        thr = (cfg.threshold if threshold is None else threshold) if cfg.method == "similarity" else None
        starts = temporal_segments(grid, thr, cfg.fixed_factor, cfg.max_grids)
        span, out = merge_segments(grid, starts)
        return span.view(-1), out.view_as(feats)
    assert attn.shape[0] == keys.shape[0] == feats.shape[0]
    keep = torch.zeros(feats.shape[0], dtype=torch.bool, device=feats.device)
    out = feats.clone()
    dominant, contextual = frame_budget(spatial, cfg.retention, cfg.dominant_share)
    for t in range(gt):
        sl = slice(t * spatial, (t + 1) * spatial)
        idx, new = visionzip_select(feats[sl], attn[sl], keys[sl], dominant, contextual)
        keep[t * spatial + idx] = True
        out[sl] = new
    return keep.long(), out
