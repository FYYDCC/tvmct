"""LongVALE temporal-grounding evaluation with native Qwen2.5-Omni video/audio inputs.

The benchmark contains many event queries per video. We therefore decode each video once,
prefill its interleaved audio-visual prefix once, and reuse that immutable KV prefix for all
queries belonging to the video.
"""

from __future__ import annotations

import dataclasses

import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor

from .config import DCRoPEConfig
from .data.dataset import ManifestDataset
from .diag import desync_mel
from .generate import MASS_MODES, ReusablePrefixDecoder
from .model import DCRoPEThinker, load_thinker
from .omnizip import add_omnizip_args, omnizip_from_args
from .video_compress import add_video_compressor_args, video_compressor_from_args

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
INTERVAL_PATTERNS = (
    re.compile(
        rf"\bfrom\s*({NUMBER})\s*(?:seconds?|secs?|s)?\s*(?:to|until|through|-)\s*"
        rf"({NUMBER})\s*(?:seconds?|secs?|s)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bbetween\s*({NUMBER})\s*(?:seconds?|secs?|s)?\s*and\s*"
        rf"({NUMBER})\s*(?:seconds?|secs?|s)?\b",
        re.IGNORECASE,
    ),
    re.compile(rf"[\[(]\s*({NUMBER})\s*[,;-]\s*({NUMBER})\s*[\])]"),
)


def parse_interval(text: str, duration: float, time_unit: str = "seconds") -> list[float] | None:
    """Parse one generated interval and convert it to clipped seconds."""
    match = None
    for pattern in INTERVAL_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            break
    if match is None:
        return None
    start, end = map(float, match.groups())
    unit = time_unit
    if unit == "auto":
        unit = "percent" if "%" in match.group(0) else "seconds"
    if unit == "percent":
        start, end = start * duration / 100.0, end * duration / 100.0
    if not (0 <= start < end):
        return None
    return [min(start, duration), min(end, duration)]


def temporal_iou(prediction: list[float] | None, target: list[float]) -> float:
    if prediction is None:
        return 0.0
    ps, pe = prediction
    ts, te = map(float, target)
    intersection = max(0.0, min(pe, te) - max(ps, ts))
    union = max(pe, te) - min(ps, ts)
    return intersection / union if union > 0 else 0.0


def official_interval(prediction_seconds: list[float] | None, duration: float) -> list[int] | None:
    """Convert seconds to the official two-digit 00--99 timeline."""
    if prediction_seconds is None:
        return None
    return [min(round(value / duration * 100), 99) for value in prediction_seconds]


def official_iou(
    prediction_00_99: list[int] | None,
    target_seconds: list[float],
    duration: float,
) -> float:
    if prediction_00_99 is None:
        return 0.0
    prediction = [value / 100.0 for value in prediction_00_99]
    target = [float(value) / duration for value in target_seconds]
    return temporal_iou(prediction, target)


def grounding_metrics(
    rows: list[dict],
    official_round_iou: bool = True,
    protocol: str = "official_exact",
) -> dict:
    """LongVALE R@1 thresholds and mIoU under one explicitly named protocol."""
    if protocol == "official_exact":
        raw = [
            float(
                row.get(
                    "official_iou_raw",
                    official_iou(
                        official_interval(row.get("prediction_seconds"), float(row["duration"])),
                        row["target_seconds"],
                        float(row["duration"]),
                    ),
                )
            )
            for row in rows
        ]
    elif protocol == "continuous_seconds":
        raw = [float(row.get("continuous_iou_raw", row.get("iou_raw", 0.0))) for row in rows]
    else:
        raise ValueError(f"unknown LongVALE scoring protocol: {protocol}")
    ious = [round(value, 2) for value in raw] if official_round_iou else raw
    n = len(ious)
    return {
        "mIoU": 100.0 * sum(ious) / max(n, 1),
        "R1@0.3": 100.0 * sum(value >= 0.3 for value in ious) / max(n, 1),
        "R1@0.5": 100.0 * sum(value >= 0.5 for value in ious) / max(n, 1),
        "R1@0.7": 100.0 * sum(value >= 0.7 for value in ious) / max(n, 1),
        "n": n,
        "parsed": sum(row.get("prediction_seconds") is not None for row in rows),
        "official_round_iou": official_round_iou,
        "protocol": protocol,
    }


def choose_fps(duration: float, requested: str) -> float:
    if requested != "auto":
        value = float(requested)
        if value <= 0:
            raise ValueError("fps must be positive")
        return value
    # This follows the training distribution: 0.5 fps for most videos and 0.25 fps
    # near the 10-minute upper bound to remain below Qwen's 32K position limit.
    return 0.5 if duration <= 450.0 else 0.25


def grounding_prompt(sentence: str) -> str:
    event = sentence.strip()
    if event.endswith("."):
        event = event[:-1]
    return (
        f"At which time interval in the video can we see {event} occurring? "
        "Answer in the format: From X.XX seconds to Y.YY seconds."
    )


def make_sample(video_path: str | None, duration: float, fps: float, prompt: str, annotation: dict | None = None) -> dict:
    """``annotation`` with ``segments`` describes a window of a spliced timeline starting at ``time_offset``;
    without ``segments``, ``time_offset`` places the whole recording at that point of a virtual timeline."""
    video = {"use_audio_in_video": True, "fps": fps, "resized_height": 224, "resized_width": 392}
    time_offset = float(annotation.get("time_offset", 0.0)) if annotation is not None else 0.0
    if annotation is not None and "segments" in annotation:
        video.update({"segments": annotation["segments"], "time_shift": time_offset})
    else:
        video["path"] = video_path
        if time_offset:
            video["time_shift"] = time_offset
    return {
        "id": Path(video_path).stem if video_path else "timeline",
        "duration": duration,
        "videos": [video],
        "turns": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "index": 0},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }


def media_prefix_pieces(pieces: list[dict], vision_eos_id: int) -> list[dict]:
    """Retain the chat prefix through Qwen's parallel audio/video end markers."""
    for index, piece in enumerate(pieces):
        ids = piece.get("ids")
        if piece.get("parallel_position") and ids is not None and vision_eos_id in ids.tolist():
            return pieces[: index + 1]
    raise ValueError("could not find the audio-video end marker in processed prompt")


def query_suffix_ids(processor, messages: list[dict]) -> torch.Tensor:
    """Tokenize only the query tail following the unexpanded <|vision_eos|> marker."""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
    vision_eos_id = processor.tokenizer.convert_tokens_to_ids(processor.vision_eos_token)
    positions = [index for index, token in enumerate(ids) if token == vision_eos_id]
    if not positions:
        raise ValueError("rendered query has no vision end marker")
    suffix = ids[positions[-1] + 1 :]
    if not suffix:
        raise ValueError("rendered query has an empty suffix")
    return torch.tensor(suffix, dtype=torch.long)


def index_videos(root: Path, wanted_ids: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}:
            if path.stem in wanted_ids:
                if path.stem in found:
                    raise ValueError(f"duplicate video id {path.stem}: {found[path.stem]} and {path}")
                found[path.stem] = str(path)
    return found


def load_existing(path: Path) -> dict[tuple[str, int], dict]:
    rows: dict[tuple[str, int], dict] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[(str(row["video_id"]), int(row["sentence_id"]))] = row
    return rows


def load_config(args) -> tuple[DCRoPEConfig, str | None]:
    dc_state = args.dc_state
    if dc_state is None:
        candidate = Path(args.model) / "dc_state.pt"
        dc_state = str(candidate) if candidate.is_file() else None
    if dc_state:
        state = torch.load(dc_state, map_location="cpu")
        cfg = DCRoPEConfig.from_dict(state["cfg"])
    else:
        cfg = DCRoPEConfig(mode=args.mode)
    if getattr(args, "diag_force_split", False):
        if cfg.mode != "off":
            raise ValueError("--diag_force_split needs an off-mode checkpoint")
        cfg.mode, cfg.split_vision_t = "split", cfg.off_vision_t
        dc_state = None  # an off checkpoint's dc_state holds only its config
    cfg.compressor.kind = args.compressor
    cfg.compressor.similarity_threshold = args.threshold
    cfg.compressor.threshold_range = None
    cfg.compressor.fixed_factor = args.fixed_factor
    if getattr(args, "audio_pos", None):
        cfg.audio_pos = args.audio_pos
    if getattr(args, "vision_t", None):
        if cfg.use_split:
            cfg.split_vision_t = args.vision_t
        else:
            cfg.off_vision_t = args.vision_t
    if getattr(args, "vision_t_sec", None):
        cfg.vision_t_sec = args.vision_t_sec
    cfg.diag_vision_shift_sec = float(getattr(args, "diag_vision_shift", 0.0) or 0.0)
    cfg.diag_audio_shift_sec = float(getattr(args, "diag_audio_shift", 0.0) or 0.0)
    cfg.diag_shift_channels = getattr(args, "diag_shift_channels", None) or "both"
    cfg.diag_tau_zero = getattr(args, "diag_tau_zero", None) or "none"
    cfg.diag_vision_stretch = float(getattr(args, "diag_vision_stretch", 1.0) or 1.0)
    cfg.diag_audio_stretch = float(getattr(args, "diag_audio_stretch", 1.0) or 1.0)
    cfg.diag_order = getattr(args, "diag_order", None) or "none"
    cfg.diag_order_window_sec = float(getattr(args, "diag_order_window", 8.0) or 8.0)
    cfg.diag_tau_mask = getattr(args, "diag_tau_mask", "") or ""
    if cfg.diag_tau_mask and not cfg.use_split:
        raise ValueError("--diag_tau_mask needs a split-mode checkpoint")
    if not all(s in ("tq", "aq", "vq", "tk", "ak", "vk") for s in cfg.diag_tau_mask.split(",") if s):
        raise ValueError(f"--diag_tau_mask: unknown item in {cfg.diag_tau_mask!r}")
    cfg.diag_zero_dc = getattr(args, "diag_zero_dc", "") or ""
    if not all(s in ("dc_gate", "dc_cotime", "dc_clock") for s in cfg.diag_zero_dc.split(",") if s):
        raise ValueError(f"--diag_zero_dc: unknown item in {cfg.diag_zero_dc!r}")
    if cfg.diag_zero_dc and not dc_state:
        raise ValueError("--diag_zero_dc needs a checkpoint with a dc_state")
    if cfg.diag_tau_zero != "none" and not cfg.use_split:
        raise ValueError("--diag_tau_zero needs a split-mode checkpoint (no tau' band otherwise)")
    t_mask = getattr(args, "diag_t_mask", "") or ""
    if t_mask:
        if not (cfg.use_split and cfg.tau_route == "host" and cfg.split_vision_t == "host" and not cfg.av_host_clock):
            raise ValueError("--diag_t_mask needs a split checkpoint with tau_route 'host' and split_vision_t 'host'")
        cfg.text_video_t_mask, cfg.av_t_mask = t_mask in ("tv", "tva"), t_mask == "tva"
    return cfg, dc_state


def write_summary(path: Path, rows: list[dict], args, cfg: DCRoPEConfig, elapsed: float) -> dict:
    official = grounding_metrics(
        rows,
        official_round_iou=not args.no_official_round_iou,
        protocol="official_exact",
    )
    continuous = grounding_metrics(
        rows,
        official_round_iou=False,
        protocol="continuous_seconds",
    )
    summary = {
        **{key: official[key] for key in ("mIoU", "R1@0.3", "R1@0.5", "R1@0.7", "n", "parsed")},
        "primary_protocol": "official_exact",
        "official_exact": official,
        "continuous_seconds": continuous,
    }
    videos: dict[str, dict] = {}
    for row in rows:
        videos.setdefault(str(row["video_id"]), row)
    total_frames = sum(int(row.get("audio_frames", 0)) for row in videos.values())
    total_tokens = sum(int(row.get("audio_tokens", 0)) for row in videos.values())
    total_entries = sum(
        int(row.get("audio_cache_entries", row.get("audio_tokens", 0))) for row in videos.values()
    )
    summary.update(
        {
            "videos": len(videos),
            "errors": sum(bool(row.get("error")) for row in rows),
            "compression_ratio": total_frames / max(total_tokens, 1),
            "kv_compression_ratio": total_frames / max(total_entries, 1),
            "telescoping": bool(getattr(args, "telescoping", False)),
            "mass": getattr(args, "mass", "none"),
            "elapsed_sec": elapsed,
            "sec_per_query": elapsed / max(len(rows), 1),
            "peak_memory_gb": (
                torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
            ),
            "mode": cfg.mode,
            "compressor": args.compressor,
            "video_compressor": args.video_compressor,
            "video_retention": args.video_retention,
            "video_compressor_config": getattr(args, "video_compressor_config", None),
            "omnizip": vars(omnizip_from_args(args)) if args.omnizip else None,
            "threshold": args.threshold,
            "fixed_factor": args.fixed_factor,
            "audio_pos": cfg.audio_pos,
            "vision_clock": cfg.vision_clock,
            "diag": {
                "vision_shift_sec": cfg.diag_vision_shift_sec,
                "audio_shift_sec": cfg.diag_audio_shift_sec,
                "shift_channels": cfg.diag_shift_channels,
                "tau_zero": cfg.diag_tau_zero,
                "vision_stretch": cfg.diag_vision_stretch,
                "audio_stretch": cfg.diag_audio_stretch,
                "order": cfg.diag_order,
                "order_window_sec": cfg.diag_order_window_sec,
                "audio_desync_sec": float(getattr(args, "audio_desync", 0.0) or 0.0),
                "force_split": bool(getattr(args, "diag_force_split", False)),
                "tau_mask": cfg.diag_tau_mask,
                "zero_dc": cfg.diag_zero_dc,
                "t_mask": ("tva" if cfg.av_t_mask else "tv" if cfg.text_video_t_mask else "none"),
            },
            "model": args.model,
            "dc_state": args.dc_state,
            "time_unit": args.output_time_unit,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
        }
    )
    summary_path = path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LongVALE temporal grounding with native videos.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dc_state", default=None)
    parser.add_argument("--mode", choices=["off", "bias", "split", "both"], default="off")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--video_root", required=True)
    parser.add_argument("--out", required=True, help="append-only per-query JSONL output")
    parser.add_argument("--compressor", choices=["none", "fixed", "similarity"], default="similarity")
    parser.add_argument("--threshold", type=float, default=0.625402)
    parser.add_argument("--fixed_factor", type=int, default=2)
    parser.add_argument("--audio_pos", choices=["ordinal", "time", "center", "span"], default=None,
                        help="audio ordinal positions; default: the checkpoint's setting")
    parser.add_argument("--vision_t", choices=["host", "ordinal", "scaled"], default=None,
                        help="vision t clock of the checkpoint's mode; default: the checkpoint's setting")
    parser.add_argument("--vision_t_sec", type=float, default=None, help="seconds per t step of the 'scaled' clock")
    add_diag_args(parser)
    parser.add_argument(
        "--telescoping",
        action="store_true",
        help="age-merge the audio KV of each video prefix (relative to its audio end) before querying",
    )
    parser.add_argument(
        "--mass",
        choices=list(MASS_MODES),
        default="none",
        help="mass-preserving attention: add log(merge factor) or log(source audio frames) to key logits",
    )
    parser.add_argument("--fps", default="auto", help="'auto' or a positive sampled FPS")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--output_time_unit", choices=["seconds", "percent", "auto"], default="seconds")
    parser.add_argument("--no_official_round_iou", action="store_true")
    parser.add_argument("--video_ids", nargs="*", default=None, help="optional explicit video-id subset")
    parser.add_argument("--video_ids_file", default=None, help="whitespace-separated video ids (ids may start with '-')")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--limit_videos", type=int, default=None)
    parser.add_argument("--limit_queries", type=int, default=None)
    add_video_compressor_args(parser)
    add_omnizip_args(parser)
    parser.add_argument("--max_sequence_tokens", type=int, default=65536,
                        help="assembled-sequence cap; the host default (32768) truncates uncompressed long videos")
    parser.add_argument("--fail_fast", action="store_true")
    return parser.parse_args()


def add_diag_args(parser: argparse.ArgumentParser) -> None:
    """Evaluation-only clock / order / desync interventions (dcrope/diag.py), shared by every native-video eval."""
    parser.add_argument("--diag_vision_shift", type=float, default=0.0,
                        help="diagnostic: move the vision clock by this many seconds (text stays in place)")
    parser.add_argument("--diag_audio_shift", type=float, default=0.0,
                        help="diagnostic: move the audio clock by this many seconds (text stays in place)")
    parser.add_argument("--diag_shift_channels", choices=["both", "t", "tau"], default="both",
                        help="what the shifts move: position ids, tau/tau', or both")
    parser.add_argument("--diag_tau_zero", choices=["none", "audio", "vision"], default="none",
                        help="diagnostic: zero that modality's tau' (no rotation on the tau' band; split mode)")
    parser.add_argument("--diag_vision_stretch", type=float, default=1.0,
                        help="diagnostic: scale the vision clock about its first token (0.8 = compressed)")
    parser.add_argument("--diag_audio_stretch", type=float, default=1.0,
                        help="diagnostic: scale the audio clock about its first token")
    parser.add_argument("--diag_order", choices=["none", "swap", "shuffle", "block_va", "block_av"], default="none",
                        help="diagnostic: reorder media pieces in the sequence, positions and tau' unchanged")
    parser.add_argument("--diag_order_window", type=float, default=8.0, help="window (s) for --diag_order shuffle")
    parser.add_argument("--diag_tau_mask", default="",
                        help="diagnostic: comma-joined (t|a|v)(q|k), queries / keys of that kind drop the tau' band "
                             "(split mode), e.g. ak or aq,vk")
    parser.add_argument("--diag_zero_dc", default="",
                        help="diagnostic: comma-joined learned DC parameters zeroed after loading, e.g. dc_cotime "
                             "or dc_gate,dc_cotime")
    parser.add_argument("--diag_t_mask", choices=["", "none", "tv", "tva"], default="",
                        help="diagnostic: replace the t-section masks of a host-route checkpoint (TVM / TVMA family): "
                             "none = plain host attention, tv = text x video masked, tva = also audio x video")
    parser.add_argument("--diag_force_split", action="store_true",
                        help="diagnostic: run an off-mode checkpoint in split mode (tau' on the split band, no "
                             "training), keeping its vision clock")
    parser.add_argument("--audio_desync", type=float, default=0.0,
                        help="diagnostic: delay the audio content by this many seconds relative to the video "
                             "(negative = earlier); silence fills the gap, the length is unchanged")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("LongVALE native-video evaluation requires a CUDA GPU")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require num_shards > 0 and 0 <= shard_index < num_shards")
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    selected = list(annotations.items())
    if args.video_ids_file:
        args.video_ids = (args.video_ids or []) + Path(args.video_ids_file).read_text(encoding="utf-8").split()
    if args.video_ids:
        requested = set(args.video_ids)
        unknown = sorted(requested - set(annotations))
        if unknown:
            raise ValueError(f"unknown video ids: {unknown[:5]}")
        selected = [(video_id, value) for video_id, value in selected if video_id in requested]
    selected = selected[args.shard_index :: args.num_shards]
    if args.limit_videos is not None:
        selected = selected[: args.limit_videos]
    video_paths = index_videos(Path(args.video_root), {video_id for video_id, value in selected if "segments" not in value})
    missing = sorted(set(video_id for video_id, value in selected if "segments" not in value) - set(video_paths))
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} test videos under {args.video_root}; first: {missing[:5]}")

    cfg, dc_state = load_config(args)
    args.dc_state = dc_state
    thinker = load_thinker(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    thinker.eval()
    model = DCRoPEThinker(thinker, cfg)
    model.max_sequence_tokens = args.max_sequence_tokens
    model.video_compressor = video_compressor_from_args(args, model.cfg.video_compressor)
    args.video_compressor_config = dataclasses.asdict(model.video_compressor)
    model.omnizip = omnizip_from_args(args)
    if args.omnizip and args.telescoping:
        raise SystemExit("--omnizip is a standalone baseline; do not combine it with --telescoping")
    if dc_state:
        model.load_dc_state(dc_state)
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    eos = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id}
    vision_eos_id = tokenizer.convert_tokens_to_ids(processor.vision_eos_token)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_key = load_existing(out_path)
    successful = {key for key, row in rows_by_key.items() if not row.get("error")}
    query_budget = args.limit_queries
    started = time.time()

    with out_path.open("a", encoding="utf-8") as output:
        for video_id, annotation in tqdm(selected, desc="videos"):
            pending = [
                sentence_id
                for sentence_id in range(len(annotation["sentences"]))
                if (video_id, sentence_id) not in successful
            ]
            if query_budget is not None:
                pending = pending[:query_budget]
            if not pending:
                continue

            duration = float(annotation["duration"])
            fps = float(annotation["fps"]) if "fps" in annotation and args.fps == "auto" else choose_fps(duration, args.fps)
            clip_end = float(annotation.get("time_offset", 0.0)) + duration
            base_sample = make_sample(video_paths.get(video_id), duration, fps, "", annotation)
            dataset = item = audio_features = video_features = prefix = decoder = None
            try:
                dataset = ManifestDataset(
                    None,
                    tokenizer,
                    processor.feature_extractor,
                    processor=processor,
                    add_generation_prompt=True,
                    samples=[base_sample],
                )
                item = dataset[0]
                if args.audio_desync:
                    item["audio_features"][0] = desync_mel(item["audio_features"][0], item["audio_masks"][0], args.audio_desync)
                audio_features, audio_attn = model.encode_audio(
                    torch.stack(item["audio_features"]),
                    torch.stack(item["audio_masks"]), return_attn=True,
                )
                video_grids = item["video_grids"]
                video_seconds = item["video_seconds_per_grid"]
                video_features, video_keep = model.encode_video(
                    torch.cat(item["video_values"], dim=0),
                    torch.stack(video_grids),
                    return_keep=True,
                )
                prefix = model.encode_sample(
                    media_prefix_pieces(item["pieces"], vision_eos_id),
                    audio_features,
                    video_features,
                    video_grids,
                    video_seconds,
                    threshold=args.threshold,
                    time_offset=item["time_offset"],
                    video_keep=video_keep,
                    audio_attn=audio_attn,
                )
                decoder = ReusablePrefixDecoder(model, prefix, telescoping=args.telescoping, mass=args.mass)

                for sentence_id in tqdm(pending, desc=video_id, leave=False):
                    query_started = time.time()
                    if "queries" in annotation:
                        prompt = annotation["queries"][sentence_id]
                    else:
                        prompt = grounding_prompt(annotation["sentences"][sentence_id])
                    query_sample = make_sample(video_paths.get(video_id), duration, fps, prompt, annotation)
                    messages, _ = dataset._video_messages(query_sample)
                    suffix_ids = query_suffix_ids(processor, messages)
                    result = decoder.decode(suffix_ids, args.max_new_tokens, eos)
                    answer = tokenizer.decode(
                        [token for token in result.tokens if token not in eos],
                        skip_special_tokens=True,
                    ).strip()
                    prediction = parse_interval(answer, clip_end, args.output_time_unit)
                    target = [float(value) for value in annotation["timestamps"][sentence_id]]
                    iou = temporal_iou(prediction, target)
                    prediction_official = official_interval(prediction, duration)
                    iou_official = official_iou(prediction_official, target, duration)
                    row = {
                        "video_id": video_id,
                        "sentence_id": sentence_id,
                        "task": "grounding",
                        "query": prompt,
                        "answer": answer,
                        "prediction_seconds": prediction,
                        "prediction_00_99": prediction_official,
                        "official_answer": (
                            f"From {prediction_official[0]:02d} to {prediction_official[1]:02d}."
                            if prediction_official is not None
                            else None
                        ),
                        "target_seconds": target,
                        "continuous_iou_raw": iou,
                        "continuous_iou_rounded": round(iou, 2),
                        "official_iou_raw": iou_official,
                        "official_iou": round(iou_official, 2),
                        # Legacy aliases retained for old result readers.
                        "iou_raw": iou,
                        "iou_official": round(iou_official, 2),
                        "duration": duration,
                        "fps": fps,
                        "audio_frames": prefix.audio_frames,
                        "audio_tokens": prefix.audio_tokens,
                        "video_tokens": prefix.video_tokens,
                        "prefix_tokens": prefix.pack.length,
                        "audio_cache_entries": decoder.audio_entries,
                        "prefix_cache_entries": decoder.prefix_length,
                        "telescope_merges": decoder.merges,
                        "generated_tokens": result.steps,
                        "stop_reason": "eos" if result.tokens and result.tokens[-1] in eos else "max_new_tokens",
                        "sec": time.time() - query_started,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows_by_key[(video_id, sentence_id)] = row
                    successful.add((video_id, sentence_id))
                    if query_budget is not None:
                        query_budget -= 1
                        if query_budget == 0:
                            break
            except Exception as error:
                if args.fail_fast:
                    raise
                failures = 0
                for sentence_id in pending:
                    key = (video_id, sentence_id)
                    if key in successful:
                        continue
                    row = {
                        "video_id": video_id,
                        "sentence_id": sentence_id,
                        "task": "grounding",
                        "answer": "",
                        "prediction_seconds": None,
                        "prediction_00_99": None,
                        "official_answer": None,
                        "target_seconds": annotation["timestamps"][sentence_id],
                        "continuous_iou_raw": 0.0,
                        "continuous_iou_rounded": 0.0,
                        "official_iou_raw": 0.0,
                        "official_iou": 0.0,
                        "iou_raw": 0.0,
                        "iou_official": 0.0,
                        "duration": duration,
                        "fps": fps,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows_by_key[key] = row
                    failures += 1
                if query_budget is not None:
                    query_budget -= failures
            finally:
                del decoder, prefix, video_features, audio_features, item, dataset
                gc.collect()
                torch.cuda.empty_cache()
            if query_budget == 0:
                break

    selected_ids = {video_id for video_id, _ in selected}
    rows = [
        row
        for (video_id, _), row in sorted(rows_by_key.items())
        if video_id in selected_ids
    ]
    summary = write_summary(out_path, rows, args, cfg, time.time() - started)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
