"""ChronusAV T2V/T2A/V2A/A2V open-ended description on native videos.

Annotations come from scripts/build_chronusav_caption.py. Each video is encoded once (placed at its
``time_offset`` on the virtual timeline, if any) and the KV prefix is reused for all of its queries.
"""

from __future__ import annotations

import dataclasses

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor

from .data.dataset import ManifestDataset
from .diag import desync_mel
from .eval_longvale import (add_diag_args, index_videos, load_config, load_existing, make_sample, media_prefix_pieces,
                            query_suffix_ids)
from .generate import ReusablePrefixDecoder
from .model import DCRoPEThinker, load_thinker
from .omnizip import add_omnizip_args, omnizip_from_args
from .video_compress import add_video_compressor_args, video_compressor_from_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ChronusAV description tasks with native videos.")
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
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--limit_videos", type=int, default=None)
    add_video_compressor_args(parser)
    add_omnizip_args(parser)
    parser.add_argument("--max_sequence_tokens", type=int, default=65536,
                        help="assembled-sequence cap; the host default (32768) truncates uncompressed long videos")
    parser.add_argument("--fail_fast", action="store_true")
    parser.add_argument("--tasks", default=None, help="comma-separated subset of tasks to run, e.g. v2a,a2v")
    parser.add_argument("--ban_timestamp_start", action="store_true",
                        help="diagnostic: forbid 'From' as the first answer token (the grounding answer format)")
    add_diag_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ChronusAV native-video evaluation requires a CUDA GPU")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require num_shards > 0 and 0 <= shard_index < num_shards")
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    selected = list(annotations.items())[args.shard_index :: args.num_shards]
    if args.limit_videos is not None:
        selected = selected[: args.limit_videos]
    explicit = {video_id: annotation["video_path"] for video_id, annotation in selected if annotation.get("video_path")}
    video_paths = index_videos(Path(args.video_root), {video_id for video_id, _ in selected} - set(explicit))
    for video_id, path in explicit.items():
        candidate = Path(path) if Path(path).is_absolute() else Path(args.video_root) / path
        if candidate.is_file():
            video_paths[video_id] = str(candidate)
    missing = sorted({video_id for video_id, _ in selected} - set(video_paths))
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
    if dc_state:
        model.load_dc_state(dc_state)
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    eos = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id}
    vision_eos_id = tokenizer.convert_tokens_to_ids(processor.vision_eos_token)
    task_filter = set(args.tasks.split(",")) if args.tasks else None
    banned_first = frozenset()
    if args.ban_timestamp_start:
        banned_first = frozenset(i for i in range(len(tokenizer)) if tokenizer.decode([i]).strip().lower() == "from")
        print(f"banned first tokens: {sorted(banned_first)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_key = load_existing(out_path)
    successful = {key for key, row in rows_by_key.items() if not row.get("error")}
    started = time.time()

    with out_path.open("a", encoding="utf-8") as output:
        for video_id, annotation in tqdm(selected, desc="videos"):
            pending = [i for i in range(len(annotation["tasks"])) if (video_id, i) not in successful
                       and (task_filter is None or annotation["tasks"][i] in task_filter)]
            if not pending:
                continue
            duration = float(annotation["duration"])
            fps = float(annotation["fps"])
            base_sample = make_sample(video_paths[video_id], duration, fps, "", annotation)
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
                audio_features, audio_attn = model.encode_audio(torch.stack(item["audio_features"]), torch.stack(item["audio_masks"]), return_attn=True)
                video_grids = item["video_grids"]
                video_features, video_keep = model.encode_video(
                    torch.cat(item["video_values"], dim=0), torch.stack(video_grids), return_keep=True
                )
                prefix = model.encode_sample(
                    media_prefix_pieces(item["pieces"], vision_eos_id),
                    audio_features,
                    video_features,
                    video_grids,
                    item["video_seconds_per_grid"],
                    threshold=args.threshold,
                    time_offset=item["time_offset"],
                    video_keep=video_keep,
                    audio_attn=audio_attn,
                )
                decoder = ReusablePrefixDecoder(model, prefix)
                for index in tqdm(pending, desc=video_id, leave=False):
                    query_started = time.time()
                    prompt = annotation["queries"][index]
                    query_sample = make_sample(video_paths[video_id], duration, fps, prompt, annotation)
                    messages, _ = dataset._video_messages(query_sample)
                    result = decoder.decode(query_suffix_ids(processor, messages), int(annotation["max_new_tokens"][index]), eos,
                                            banned_first)
                    answer = tokenizer.decode([t for t in result.tokens if t not in eos], skip_special_tokens=True).strip()
                    row = {
                        "video_id": video_id,
                        "sentence_id": index,
                        "task": annotation["tasks"][index],
                        "query": prompt,
                        "answer": answer,
                        "reference": annotation["references"][index],
                        "target_seconds": annotation["timestamps"][index],
                        "time_offset": float(annotation.get("time_offset", 0.0)),
                        "duration": duration,
                        "fps": fps,
                        "audio_frames": prefix.audio_frames,
                        "audio_tokens": prefix.audio_tokens,
                        "video_tokens": prefix.video_tokens,
                        "prefix_tokens": prefix.pack.length,
                        "generated_tokens": result.steps,
                        "stop_reason": "eos" if result.tokens and result.tokens[-1] in eos else "max_new_tokens",
                        "sec": time.time() - query_started,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows_by_key[(video_id, index)] = row
                    successful.add((video_id, index))
            except Exception as error:
                if args.fail_fast:
                    raise
                for index in pending:
                    if (video_id, index) in successful:
                        continue
                    row = {
                        "video_id": video_id,
                        "sentence_id": index,
                        "task": annotation["tasks"][index],
                        "query": annotation["queries"][index],
                        "answer": "",
                        "reference": annotation["references"][index],
                        "duration": duration,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows_by_key[(video_id, index)] = row
            finally:
                del decoder, prefix, video_features, audio_features, item, dataset
                gc.collect()
                torch.cuda.empty_cache()

    selected_ids = {video_id for video_id, _ in selected}
    rows = [row for (video_id, _), row in rows_by_key.items() if video_id in selected_ids]
    summary = {
        "rows": len(rows),
        "videos": len({row["video_id"] for row in rows}),
        "errors": sum(bool(row.get("error")) for row in rows),
        "elapsed_sec": time.time() - started,
        "mode": cfg.mode,
        "compressor": args.compressor,
        "video_compressor": args.video_compressor,
        "video_retention": args.video_retention,
        "video_compressor_config": getattr(args, "video_compressor_config", None),
        "omnizip": vars(omnizip_from_args(args)) if args.omnizip else None,
        "threshold": args.threshold,
        "audio_pos": cfg.audio_pos,
        "vision_t": cfg.split_vision_t if cfg.use_split else cfg.off_vision_t,
        "vision_t_sec": cfg.vision_t_sec,
        "diag": {
            "vision_shift_sec": cfg.diag_vision_shift_sec,
            "audio_shift_sec": cfg.diag_audio_shift_sec,
            "shift_channels": cfg.diag_shift_channels,
            "tau_zero": cfg.diag_tau_zero,
            "vision_stretch": cfg.diag_vision_stretch,
            "audio_stretch": cfg.diag_audio_stretch,
            "order": cfg.diag_order,
            "order_window_sec": cfg.diag_order_window_sec,
            "audio_desync_sec": args.audio_desync,
            "force_split": args.diag_force_split,
            "tau_mask": cfg.diag_tau_mask,
            "zero_dc": cfg.diag_zero_dc,
            "t_mask": ("tva" if cfg.av_t_mask else "tv" if cfg.text_video_t_mask else "none"),
        },
        "model": args.model,
        "dc_state": args.dc_state,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
