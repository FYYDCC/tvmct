"""Qwen2.5-Omni chat template rendered as an ordered list of text / audio *pieces* (no <|AUDIO|> placeholders).

A manifest sample:
    {"id": "...", "audios": ["a.flac", ...],
     "turns": [ {"role": "user", "content": [{"type": "audio", "index": 0}, {"type": "text", "text": "Transcribe."}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hello world"}]} ]}
Shorthand also accepted: {"audio": "a.flac", "prompt": "Transcribe.", "response": "hello world"}.

Rendering (matches the official template incl. the default system prompt):
    <|im_start|>system\n{system}<|im_end|>\n
    <|im_start|>user\n{text}<|audio_bos|>[audio 0]<|audio_eos|><|im_end|>\n
    <|im_start|>assistant\n{response}<|im_end|>\n
Only assistant text (+ its <|im_end|>) is supervised.
"""

from __future__ import annotations

DEFAULT_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and "
    "visual inputs, as well as generating text and speech."
)
ASR_SYSTEM = "You are a speech recognition model."
ASR_PROMPT = "Transcribe the English audio into text without any punctuation marks."
ASR_TASKS = {"asr", "asr_long"}

AUDIO_BOS = "<|audio_bos|>"
AUDIO_EOS = "<|audio_eos|>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def normalize_sample(sample: dict) -> dict:
    if "turns" in sample:
        return sample
    audios = sample.get("audios") or ([sample["audio"]] if "audio" in sample else [])
    user_content = []
    task = sample.get("meta", {}).get("task")
    prompt = sample.get("prompt")
    if task in ASR_TASKS and prompt == "Transcribe the audio.":
        prompt = ASR_PROMPT
    if prompt:
        user_content.append({"type": "text", "text": prompt})
    for i in range(len(audios)):
        user_content.append({"type": "audio", "index": i})
    turns = [{"role": "user", "content": user_content}]
    if sample.get("response") is not None:
        turns.append({"role": "assistant", "content": [{"type": "text", "text": sample["response"]}]})
    return {"id": sample.get("id"), "audios": audios, "turns": turns, "system": sample.get("system"), "meta": sample.get("meta", {})}


def render_pieces(sample: dict, tokenizer, add_generation_prompt: bool = False, supervise_assistant: bool = True) -> list[dict]:
    """Return [{"type": "text", "text": str, "supervised": bool} | {"type": "audio", "audio_idx": int}] in order."""
    sample = normalize_sample(sample)
    task = sample.get("meta", {}).get("task")
    system = sample.get("system") or (ASR_SYSTEM if task in ASR_TASKS else DEFAULT_SYSTEM)
    pieces: list[dict] = [{"type": "text", "text": f"{IM_START}system\n{system}{IM_END}\n", "supervised": False}]
    buf = ""
    turns = sample["turns"]
    # A shorthand manifest's final assistant turn is the training target/reference.
    # At generation time it must not be included in the prompt.
    if add_generation_prompt and turns and turns[-1]["role"] == "assistant":
        turns = turns[:-1]
    for turn in turns:
        role = turn["role"]
        buf += f"{IM_START}{role}\n"
        sup = supervise_assistant and role == "assistant"
        if sup:
            pieces.append({"type": "text", "text": buf, "supervised": False})
            buf = ""
        for c in turn["content"]:
            if c["type"] == "text":
                buf += c["text"]
            elif c["type"] == "audio":
                buf += AUDIO_BOS
                pieces.append({"type": "text", "text": buf, "supervised": sup})
                buf = ""
                pieces.append({"type": "audio", "audio_idx": c["index"]})
                buf += AUDIO_EOS
            elif c["type"] == "video":
                raise ValueError(
                    "video samples require ManifestDataset's official Qwen2.5-Omni processor path; "
                    "render_pieces is only the standalone-audio renderer"
                )
            else:
                raise ValueError(f"unsupported content type {c['type']}")
        buf += f"{IM_END}\n"
        if sup:
            pieces.append({"type": "text", "text": buf, "supervised": True})
            buf = ""
    if add_generation_prompt:
        buf += f"{IM_START}assistant\n"
    if buf:
        pieces.append({"type": "text", "text": buf, "supervised": False})
    return _merge_adjacent_text(pieces)


def _merge_adjacent_text(pieces: list[dict]) -> list[dict]:
    out: list[dict] = []
    for p in pieces:
        if p["type"] == "text" and out and out[-1]["type"] == "text" and out[-1]["supervised"] == p["supervised"]:
            out[-1]["text"] += p["text"]
        elif p["type"] == "text" and not p["text"]:
            continue
        else:
            out.append(dict(p))
    return out


def tokenize_pieces(pieces: list[dict], tokenizer) -> list[dict]:
    """Text pieces -> {"type": "text", "ids": LongTensor, "labels": LongTensor}; audio pieces pass through."""
    import torch

    out = []
    for p in pieces:
        if p["type"] == "audio":
            out.append({"type": "audio", "audio_idx": p["audio_idx"]})
            continue
        ids = torch.tensor(tokenizer(p["text"], add_special_tokens=False)["input_ids"], dtype=torch.long)
        labels = ids.clone() if p["supervised"] else torch.full_like(ids, -100)
        out.append({"type": "text", "ids": ids, "labels": labels})
    return out
