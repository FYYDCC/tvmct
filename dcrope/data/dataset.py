"""Manifest dataset for audio and audio-in-video Qwen2.5-Omni samples."""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .templates import render_pieces, tokenize_pieces

SR = 16000


def load_audio(path: str, sr: int = SR, offset: float | None = None, duration: float | None = None) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=sr, mono=True, offset=offset or 0.0, duration=duration)
    return wav.astype(np.float32)


def clip_start(sample: dict) -> float:
    """Absolute start (seconds) of the clip on the sample's timeline.

    ``time_shift`` places the clip later on a virtual timeline than in its source recording (the text
    timestamps are shifted by the same amount when the manifest is built).
    """
    videos = sample.get("videos") or ([sample["video"]] if "video" in sample else [])
    cfg = videos[0] if videos and isinstance(videos[0], dict) else {}
    start = float(cfg.get("video_start", cfg.get("offset", 0.0)) or 0.0)
    return start + float(cfg.get("time_shift", 0.0) or 0.0)


class ManifestDataset(Dataset):
    """One line of jsonl per sample (see ``templates.py`` for the schema).

    ``max_audio_sec``: samples with longer total audio are skipped at load time (long-context data should be built
    offline by the data pipeline, not truncated here).
    """

    MAX_MEDIA_RETRIES = 8

    def __init__(
        self,
        manifest_path: str | None,
        tokenizer,
        feature_extractor,
        audio_root: str | None = None,
        max_audio_sec: float | None = 1800.0,
        add_generation_prompt: bool = False,
        shuffle_seed: int | None = None,
        processor=None,
        video_root: str | None = None,
        min_estimated_tokens: int | None = None,
        max_estimated_tokens: int | None = None,
        max_samples: int | None = None,
        samples: list[dict] | None = None,
        skip_unreadable: bool = False,
    ):
        if (manifest_path is None) == (samples is None):
            raise ValueError("provide exactly one of manifest_path or samples")
        self.tok = tokenizer
        self.fe = feature_extractor
        self.processor = processor
        self.audio_root = audio_root
        self.video_root = video_root if video_root is not None else audio_root
        self.add_generation_prompt = add_generation_prompt
        self.skip_unreadable = skip_unreadable
        self.samples: list[dict] = []
        if samples is None:
            def manifest_samples():
                with open(manifest_path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)

            candidates = manifest_samples()
        else:
            candidates = samples
        for s in candidates:
            if max_audio_sec is not None and s.get("duration") and s["duration"] > max_audio_sec:
                continue
            estimated = s.get("meta", {}).get("estimated_total_tokens_1x")
            if min_estimated_tokens is not None and (estimated is None or estimated < min_estimated_tokens):
                continue
            if max_estimated_tokens is not None and (estimated is None or estimated > max_estimated_tokens):
                continue
            self.samples.append(s)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.samples)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise ValueError("manifest filters removed every sample")

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve(self, p: str) -> str:
        return p if (os.path.isabs(p) or self.audio_root is None) else os.path.join(self.audio_root, p)

    def _resolve_video(self, p: str) -> str:
        return p if (os.path.isabs(p) or self.video_root is None) else os.path.join(self.video_root, p)

    def _video_messages(self, sample: dict) -> tuple[list[dict], bool]:
        """Resolve manifest video indices into the official Qwen message schema."""
        videos = sample.get("videos") or ([sample["video"]] if "video" in sample else [])
        if len(videos) != 1:
            raise ValueError("the initial audio-video training path requires exactly one video per sample")
        video_cfg = videos[0] if isinstance(videos[0], dict) else {"path": videos[0]}
        use_audio = bool(video_cfg.get("use_audio_in_video", True))
        messages = []
        if sample.get("system"):
            messages.append({"role": "system", "content": [{"type": "text", "text": sample["system"]}]})
        for turn in sample["turns"]:
            content = []
            for piece in turn["content"]:
                if piece["type"] == "text":
                    content.append({"type": "text", "text": piece["text"]})
                elif piece["type"] == "video":
                    if piece.get("index", 0) != 0:
                        raise ValueError("only video index 0 is supported")
                    path = video_cfg["segments"][0]["path"] if "segments" in video_cfg else video_cfg["path"]
                    resolved = {
                        "type": "video",
                        "video": self._resolve_video(path),
                    }
                    for key in ("fps", "resized_height", "resized_width", "min_pixels", "max_pixels"):
                        if key in video_cfg:
                            resolved[key] = video_cfg[key]
                    if "video_start" in video_cfg:
                        resolved["video_start"] = video_cfg["video_start"]
                    elif "offset" in video_cfg:
                        resolved["video_start"] = video_cfg["offset"]
                    if "video_end" in video_cfg:
                        resolved["video_end"] = video_cfg["video_end"]
                    elif "duration" in video_cfg:
                        resolved["video_end"] = resolved.get("video_start", 0.0) + video_cfg["duration"]
                    content.append(resolved)
                else:
                    raise ValueError(f"unsupported video-sample content type {piece['type']}")
            messages.append({"role": turn["role"], "content": content})
        return messages, use_audio

    def _assistant_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Supervise the final assistant answer while keeping its role prefix masked."""
        prefix = self.tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        prefix = torch.tensor(prefix, dtype=input_ids.dtype)
        matches = [
            start
            for start in range(input_ids.numel() - prefix.numel() + 1)
            if torch.equal(input_ids[start : start + prefix.numel()].cpu(), prefix)
        ]
        if not matches:
            raise ValueError("video sample has no assistant turn")
        target_start = matches[-1] + prefix.numel()
        labels = torch.full_like(input_ids, -100)
        labels[target_start:] = input_ids[target_start:]
        return labels

    @staticmethod
    def _media_pieces(
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        audio_token_id: int,
        video_token_id: int,
        av_bos_ids: tuple[int, int] | None = None,
        av_eos_ids: tuple[int, int] | None = None,
    ) -> list[dict]:
        """Split official interleaved placeholders into text/audio/vision runs."""
        pieces = []
        audio_offset = video_offset = 0
        start = 0
        while start < input_ids.numel():
            pair = tuple(input_ids[start : start + 2].tolist())
            if len(pair) == 2 and pair in (av_bos_ids, av_eos_ids):
                pieces.append(
                    {
                        "type": "text",
                        "ids": input_ids[start : start + 2],
                        "labels": labels[start : start + 2],
                        "parallel_position": True,
                    }
                )
                start += 2
                continue
            token = int(input_ids[start])
            kind = "audio" if token == audio_token_id else "vision" if token == video_token_id else "text"
            end = start + 1
            while end < input_ids.numel():
                pair = tuple(input_ids[end : end + 2].tolist())
                if len(pair) == 2 and pair in (av_bos_ids, av_eos_ids):
                    break
                next_token = int(input_ids[end])
                next_kind = (
                    "audio" if next_token == audio_token_id else "vision" if next_token == video_token_id else "text"
                )
                if next_kind != kind:
                    break
                end += 1
            if kind == "text":
                pieces.append({"type": "text", "ids": input_ids[start:end], "labels": labels[start:end]})
            elif kind == "audio":
                pieces.append(
                    {
                        "type": "audio",
                        "audio_idx": 0,
                        "start": audio_offset,
                        "end": audio_offset + end - start,
                        "group": 0,
                    }
                )
                audio_offset += end - start
            else:
                pieces.append(
                    {
                        "type": "vision",
                        "video_idx": 0,
                        "start": video_offset,
                        "end": video_offset + end - start,
                        "group": 0,
                    }
                )
                video_offset += end - start
            start = end
        return pieces

    def _concat_segments(self, video_cfg: dict) -> tuple[list[np.ndarray], list[torch.Tensor], dict]:
        """Decode ``segments`` (source clips in timeline order) into one frame stream and one audio track.

        Every segment but the last must span a whole number of 2-frame temporal grids (2 / fps seconds);
        otherwise per-segment frame rounding would misplace later frames on the timeline. Each segment's
        audio is trimmed or zero-padded to its nominal length for the same reason.
        """
        from qwen_omni_utils import process_mm_info

        fps = float(video_cfg["fps"])
        grid = 2.0 / fps
        frames, audio = [], []
        segments = video_cfg["segments"]
        for k, seg in enumerate(segments):
            length = float(seg["end"]) - float(seg["start"])
            grids = length / grid
            if k < len(segments) - 1 and abs(grids - round(grids)) > 1e-3:
                raise ValueError(f"segment {k} spans {length:.3f}s, not a multiple of the {grid:.1f}s grid")
            element = {
                "type": "video",
                "video": self._resolve_video(seg["path"]),
                "video_start": float(seg["start"]),
                "video_end": float(seg["end"]),
                "nframes": max(2, 2 * round(grids)),
            }
            for key in ("resized_height", "resized_width", "min_pixels", "max_pixels"):
                if key in video_cfg:
                    element[key] = video_cfg[key]
            auds, _, vids = process_mm_info([{"role": "user", "content": [element]}], use_audio_in_video=True)
            n = int(round(length * SR))
            wav = auds[0][:n]
            audio.append(np.pad(wav, (0, n - wav.shape[0])) if wav.shape[0] < n else wav)
            frames.append(vids[0])
        return [np.concatenate(audio)], [torch.cat(frames, dim=0)], {"fps": [fps]}

    def _video_item(self, sample: dict, i: int) -> dict:
        if self.processor is None:
            raise ValueError("video manifests require the full Qwen2.5-Omni processor")
        from qwen_omni_utils import process_mm_info

        messages, use_audio = self._video_messages(sample)
        if not use_audio:
            raise ValueError("the initial DC-RoPE video path requires use_audio_in_video=true")
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=self.add_generation_prompt,
        )
        video_cfg = (sample.get("videos") or [sample.get("video")])[0]
        if isinstance(video_cfg, dict) and "segments" in video_cfg:
            audios, videos, video_kwargs = self._concat_segments(video_cfg)
            images = None
        else:
            audios, images, videos, video_kwargs = process_mm_info(
                messages,
                use_audio_in_video=True,
                return_video_kwargs=True,
            )
        if audios is None or videos is None or len(audios) != 1 or len(videos) != 1:
            raise ValueError("one video with exactly one native audio track is required")
        sample_fps = video_kwargs.get("fps", [2.0])
        if isinstance(sample_fps, (list, tuple)):
            if len(sample_fps) != 1:
                raise ValueError("one sampled FPS value is required")
            sample_fps = sample_fps[0]
        processed = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
            audio_kwargs={"truncation": False},
            videos_kwargs={
                "do_sample_frames": False,
                "fps": float(sample_fps),
                "use_audio_in_video": True,
            },
        )
        input_ids = processed["input_ids"][0]
        labels = (
            torch.full_like(input_ids, -100)
            if self.add_generation_prompt
            else self._assistant_labels(input_ids)
        )
        audio_token_id = self.tok.convert_tokens_to_ids(self.processor.audio_token)
        video_token_id = self.tok.convert_tokens_to_ids(self.processor.video_token)
        pieces = self._media_pieces(
            input_ids,
            labels,
            audio_token_id,
            video_token_id,
            (
                self.tok.convert_tokens_to_ids(self.processor.vision_bos_token),
                self.tok.convert_tokens_to_ids(self.processor.audio_bos_token),
            ),
            (
                self.tok.convert_tokens_to_ids(self.processor.audio_eos_token),
                self.tok.convert_tokens_to_ids(self.processor.vision_eos_token),
            ),
        )

        grids = processed["video_grid_thw"]
        merge = int(self.processor.video_processor.merge_size)
        video_lengths = (grids.prod(-1) // (merge * merge)).tolist()
        video_values = list(torch.split(processed["pixel_values_videos"], grids.prod(-1).tolist(), dim=0))
        if sum(p["end"] - p["start"] for p in pieces if p["type"] == "audio") != int(
            ((processed["feature_attention_mask"][0].sum() - 1) // 2 + 1 - 2) // 2 + 1
        ):
            raise ValueError("official audio placeholders do not match the extracted audio length")
        if sum(p["end"] - p["start"] for p in pieces if p["type"] == "vision") != sum(video_lengths):
            raise ValueError("official video placeholders do not match the extracted video length")
        return {
            "id": sample.get("id", i),
            "pieces": pieces,
            "audio_features": [processed["input_features"][0]],
            "audio_masks": [processed["feature_attention_mask"][0]],
            "video_values": video_values,
            "video_grids": [grid.clone() for grid in grids],
            "video_seconds_per_grid": [float(x) for x in processed["video_second_per_grid"]],
            "time_offset": clip_start(sample),
            "meta": sample.get("meta", {}),
        }

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        if s.get("videos") or s.get("video"):
            if not self.skip_unreadable:
                return self._video_item(s, i)
            rng = random.Random(i)
            for _ in range(self.MAX_MEDIA_RETRIES):
                try:
                    return self._video_item(s, i)
                except Exception as error:  # decoders raise library-specific types
                    print(f"[dataset] skip {s.get('id', i)}: {type(error).__name__}: {str(error)[:160]}", flush=True)
                    i = rng.randrange(len(self.samples))
                    s = self.samples[i]
            raise RuntimeError(f"{self.MAX_MEDIA_RETRIES} consecutive video samples failed to decode")
        pieces = tokenize_pieces(render_pieces(s, self.tok, add_generation_prompt=self.add_generation_prompt), self.tok)
        audios = s.get("audios") or ([s["audio"]] if "audio" in s else [])
        feats, masks = [], []
        for a in audios:
            if isinstance(a, dict):  # {"path":..., "offset":..., "duration":...}
                wav = load_audio(self._resolve(a["path"]), offset=a.get("offset"), duration=a.get("duration"))
            else:
                wav = load_audio(self._resolve(a))
            # Match Qwen2.5-OmniProcessor exactly. Short clips must retain the model's
            # native 30-second padding context; "longest" with one waveform changes
            # audio-tower representations relative to the official processor path.
            out = self.fe(
                wav,
                sampling_rate=SR,
                return_attention_mask=True,
                padding="max_length",
                truncation=False,
                return_tensors="pt",
            )
            feats.append(out["input_features"][0])  # [128, T]
            masks.append(out["attention_mask"][0])  # [T]
        return {"id": s.get("id", i), "pieces": pieces, "audio_features": feats, "audio_masks": masks, "meta": s.get("meta", {})}
