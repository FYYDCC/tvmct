"""Greedy decoding and a streaming session that keep the dual clocks and the Telescoping cache in sync.

We deliberately do not go through ``GenerationMixin.generate``: the host's ``prepare_inputs_for_generation`` /
``rope_deltas`` machinery knows nothing about tau, and a 60-line explicit loop is easier to trust and to instrument
(cache size, merge events, per-step latency).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from .model import DCRoPEThinker, EncodedSample
from .positions import KIND_AUDIO, KIND_TEXT, PositionPack, Segment, build_positions
from .telescoping import TauCache, TelescopingCache


@dataclass
class DecodeResult:
    tokens: list[int]
    steps: int
    cache_entries_final: int
    merge_log: list[dict] = field(default_factory=list)


def _new_cache(wrapper: DCRoPEThinker, telescoping: bool):
    if telescoping:
        return TelescopingCache(
            wrapper.text_model.rotary_emb,
            wrapper.ctx.extra["mrope_section"],
            wrapper.cfg.telescoping,
            device=wrapper.device,
            config=wrapper.text_model.config,
        )
    return DynamicCache(config=wrapper.text_model.config)


@torch.no_grad()
def greedy_decode(
    wrapper: DCRoPEThinker,
    encoded: EncodedSample,
    max_new_tokens: int,
    eos_token_ids: set[int],
    telescoping: bool = False,
) -> DecodeResult:
    """Prefill one encoded prompt (B=1), then decode greedily. Generated text tokens: n += 1, tau frozen at the last tau."""
    cache = _new_cache(wrapper, telescoping)
    meta = cache.meta if telescoping else TauCache(device=wrapper.device)

    packed = wrapper.collate_encoded([encoded])
    packed.pop("labels", None)
    out = wrapper.run_text_model(packed, past_key_values=cache, use_cache=True, tau_kv=packed["tau"])
    meta.append_pack(encoded.pack)

    n = encoded.pack.next_n
    tau_last = float(encoded.pack.tau[-1])
    tp_last = float(encoded.pack.tau_prime[-1])
    next_tok = int(out.logits[0, -1].argmax())
    tokens = [next_tok]
    steps = 1
    merge_every = wrapper.cfg.telescoping.merge_every_n_steps
    while next_tok not in eos_token_ids and steps < max_new_tokens:
        step = _text_step_batch(wrapper, next_tok, n, tau_last, tp_last)
        out = wrapper.run_text_model(step, past_key_values=cache, use_cache=True, tau_kv=meta.tau_kv_for(step["tau"]))
        meta.append_single(n, tau_last, 0.0, tp_last, KIND_TEXT)
        n += 1
        next_tok = int(out.logits[0, -1].argmax())
        tokens.append(next_tok)
        steps += 1
        if telescoping and steps % merge_every == 0:
            cache.telescope(tau_now=tau_last)
    return DecodeResult(tokens, steps, len(meta), getattr(cache, "merge_log", []))


class ReusablePrefixDecoder:
    """Prefill an immutable multimodal prefix once, then branch many text queries from its KV cache.

    Each call appends a text-only suffix, decodes greedily, and crops the cache back to the
    prefix. This is intended for benchmarks such as LongVALE that ask many questions about
    the same long video.

    With ``telescoping=True`` the prefix KV is merged once by age relative to the end of its
    audio, then reused. Every query arrives after the whole video and tau is frozen while
    decoding, so ages never change and no further merges would fire: this equals telescoping
    each query independently.

    ``mass`` adds log m_j to every attention logit (mass-preserving attention):
      * ``"merge"``: m = Telescoping merge factor; zero at prefill, so it only restores the
        attention mass that merging removed relative to what the prefill saw.
      * ``"frames"``: m = source audio frames per token (dur / frame_sec), also at prefill, so
        input-compressed tokens are weighted by the frames they cover.
    """

    @torch.no_grad()
    def __init__(
        self,
        wrapper: DCRoPEThinker,
        prefix: EncodedSample,
        telescoping: bool = False,
        mass: str = "none",
    ):
        if prefix.pack.length == 0:
            raise ValueError("reusable prefix must not be empty")
        if mass not in MASS_MODES:
            raise ValueError(f"mass must be one of {MASS_MODES}, got {mass!r}")
        self.wrapper = wrapper
        self.prefix = prefix
        self.telescoping = telescoping
        self.mass = mass
        self.cache = _new_cache(wrapper, telescoping)
        packed = wrapper.collate_encoded([prefix])
        packed.pop("labels", None)
        frame_sec = wrapper.cfg.compressor.frame_sec
        self.prefix_log_mass = None
        if mass == "frames":
            self.prefix_log_mass = frames_log_mass(prefix.pack.kind, prefix.pack.dur, frame_sec).to(wrapper.device)
        wrapper.run_text_model(
            packed,
            past_key_values=self.cache,
            use_cache=True,
            tau_kv=packed["tau"],
            log_mass_kv=None if self.prefix_log_mass is None else self.prefix_log_mass[None],
        )
        if self.cache.get_seq_length() != prefix.pack.length:
            raise RuntimeError(
                f"prefix cache has {self.cache.get_seq_length()} entries, expected {prefix.pack.length}"
            )
        self.prefix_tau = prefix.pack.tau.to(wrapper.device)
        self.audio_entries = int((prefix.pack.kind == KIND_AUDIO).sum())
        self.merges = 0
        if telescoping:
            self.cache.meta.append_pack(prefix.pack)
            self.merges = self.cache.telescope(tau_now=audio_end_tau(prefix.pack))
            meta = self.cache.meta
            self.prefix_tau = meta.tau.clone()
            self.audio_entries = int((meta.kind == KIND_AUDIO).sum())
            if mass == "merge" and self.merges:
                self.prefix_log_mass = meta.level.float().log().to(wrapper.device)
            elif mass == "frames":
                self.prefix_log_mass = frames_log_mass(meta.kind, meta.dur, frame_sec).to(wrapper.device)
        self.prefix_length = self.cache.get_seq_length()
        if self.prefix_length != self.prefix_tau.numel():
            raise RuntimeError("prefix KV and tau metadata are out of sync")
        if self.prefix_log_mass is not None and self.prefix_log_mass.numel() != self.prefix_length:
            raise RuntimeError("prefix KV and mass metadata are out of sync")

    @torch.no_grad()
    def decode(
        self,
        suffix_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_ids: set[int],
        banned_first_ids: frozenset[int] = frozenset(),
    ) -> DecodeResult:
        """Decode one text suffix while retaining the prefetched multimodal prefix; banned_first_ids never start the answer."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        suffix_ids = suffix_ids.view(-1)
        if suffix_ids.numel() == 0:
            raise ValueError("query suffix must not be empty")

        prefix_pack = self.prefix.pack
        suffix_pack = build_positions(
            [Segment("text", suffix_ids.numel())],
            self.wrapper.cfg.tau_warp,
            vision_t=self.wrapper.vision_t,
            n_start=prefix_pack.next_n,
            tau_start=float(prefix_pack.tau[-1]),
            tau_prime_start=float(prefix_pack.tau_prime[-1]),
        )
        dev = self.wrapper.device
        packed = {
            "inputs_embeds": self.wrapper.embed_text(suffix_ids)[None],
            "position_ids": suffix_pack.position_ids[:, None].to(dev),
            "tau": suffix_pack.tau[None].to(dev),
            "tau_prime": suffix_pack.tau_prime[None].to(dev),
            "attention_mask": None,
        }
        all_tau = torch.cat([self.prefix_tau, suffix_pack.tau.to(dev)])
        all_mass = None
        if self.prefix_log_mass is not None:
            all_mass = torch.cat([self.prefix_log_mass, torch.zeros(suffix_pack.length, device=dev)])
        try:
            out = self.wrapper.run_text_model(
                packed,
                past_key_values=self.cache,
                use_cache=True,
                tau_kv=all_tau[None],
                log_mass_kv=None if all_mass is None else all_mass[None],
            )
            n = suffix_pack.next_n
            tau_last = float(suffix_pack.tau[-1])
            tp_last = float(suffix_pack.tau_prime[-1])
            first = out.logits[0, -1]
            if banned_first_ids:
                first = first.clone()
                first[list(banned_first_ids)] = float("-inf")
            next_tok = int(first.argmax())
            tokens = [next_tok]
            steps = 1
            while next_tok not in eos_token_ids and steps < max_new_tokens:
                step = _text_step_batch(self.wrapper, next_tok, n, tau_last, tp_last)
                all_tau = torch.cat([all_tau, step["tau"].view(-1)])
                if all_mass is not None:
                    all_mass = torch.cat([all_mass, all_mass.new_zeros(1)])
                out = self.wrapper.run_text_model(
                    step,
                    past_key_values=self.cache,
                    use_cache=True,
                    tau_kv=all_tau[None],
                    log_mass_kv=None if all_mass is None else all_mass[None],
                )
                n += 1
                next_tok = int(out.logits[0, -1].argmax())
                tokens.append(next_tok)
                steps += 1
            cache_entries = self.cache.get_seq_length()
            return DecodeResult(tokens, steps, cache_entries)
        finally:
            self.cache.crop(self.prefix_length)


MASS_MODES = ("none", "merge", "frames")


def frames_log_mass(kind: torch.Tensor, dur: torch.Tensor, frame_sec: float) -> torch.Tensor:
    """log(source audio frames) per entry; non-audio entries count as one token."""
    frames = (dur.float() / frame_sec).round().clamp_min(1.0)
    return torch.where(kind == KIND_AUDIO, frames.log(), torch.zeros_like(frames))


def audio_end_tau(pack: PositionPack) -> float:
    """End of the last audio token (tau is the span center); the training-time aged view uses the same reference."""
    audio = pack.kind == KIND_AUDIO
    if not bool(audio.any()):
        return float(pack.tau[-1])
    return float((pack.tau[audio] + 0.5 * pack.dur[audio]).max())


def _text_step_batch(wrapper: DCRoPEThinker, tok: int, n: int, tau: float, tau_prime: float) -> dict:
    dev = wrapper.device
    ids = torch.tensor([[tok]], device=dev)
    return {
        "inputs_embeds": wrapper.embed_text(ids),
        "position_ids": torch.full((3, 1, 1), n, dtype=torch.long, device=dev),
        "tau": torch.tensor([[tau]], device=dev),
        "tau_prime": torch.tensor([[tau_prime]], device=dev),
        "attention_mask": None,
    }


class StreamingSession:
    """Chunk-wise audio ingestion with a live compressor, live tau clocks and periodic telescoping.

    Usage:
        s = StreamingSession(wrapper, telescoping=True)
        s.push_text(system_and_user_prefix_ids)
        for mel_chunk, mask in chunks:           # e.g. 2 s chunks (the audio tower is 2 s block-causal anyway)
            s.push_audio(mel_chunk, mask)
        s.push_text(suffix_ids)                  # e.g. <|audio_eos|> ... <|im_start|>assistant\n
        toks = s.generate(max_new_tokens=64, eos_token_ids={...})
    """

    def __init__(self, wrapper: DCRoPEThinker, telescoping: bool = True, threshold: float | None = None):
        if wrapper.cfg.tau_prime_scope != "all":
            raise NotImplementedError("StreamingSession builds its own positions and does not apply tau_prime_scope")
        self.w = wrapper
        self.telescoping = telescoping
        self.threshold = threshold
        self.cache = _new_cache(wrapper, telescoping)
        self.meta = self.cache.meta if telescoping else TauCache(device=wrapper.device)
        self.n = 0
        self.tau_last = 0.0
        self.tp_last = 0.0
        self.tau_now = 0.0  # wall clock = end of the last audio frame seen
        self.comp = wrapper.compressor
        self.comp.reset()
        self.step_count = 0
        self._last_logits: torch.Tensor | None = None  # logits of the most recently ingested token

    def _ingest(self, embeds: torch.Tensor, pack: PositionPack) -> torch.Tensor:
        packed = {
            "inputs_embeds": embeds[None],
            "position_ids": pack.position_ids[:, None].to(self.w.device),
            "tau": pack.tau[None].to(self.w.device),
            "tau_prime": pack.tau_prime[None].to(self.w.device),
            "kind": pack.kind[None].to(self.w.device),
            "dur": pack.dur[None].to(self.w.device),
            "attention_mask": None,
        }
        if pack.t_frac is not None:
            packed["t_frac"] = pack.t_frac[None].to(self.w.device)
        if pack.vision_spg is not None:
            packed["vision_spg"] = pack.vision_spg[None].to(self.w.device)
        out = self.w.run_text_model(packed, past_key_values=self.cache, use_cache=True, tau_kv=self.meta.tau_kv_for(packed["tau"]))
        self.meta.append_pack(pack)
        self.n = pack.next_n
        if pack.length:
            self.tau_last = float(pack.tau[-1])
            self.tp_last = float(pack.tau_prime[-1])
        self._last_logits = out.logits[0, -1]
        return self._last_logits

    def _pack(self, segments: list[Segment]) -> PositionPack:
        return build_positions(
            segments, self.w.cfg.tau_warp, vision_t=self.w.vision_t, n_start=self.n,
            tau_start=self.tau_last, tau_prime_start=self.tp_last,
        )

    @torch.no_grad()
    def push_text(self, ids: torch.Tensor) -> None:
        ids = ids.view(-1)
        if ids.numel() == 0:
            return
        pack = self._pack([Segment("text", ids.numel())])
        self._ingest(self.w.embed_text(ids), pack)

    @torch.no_grad()
    def push_audio(self, input_features: torch.Tensor, feature_attention_mask: torch.Tensor, final: bool = False) -> int:
        """Run the audio tower on one chunk, push its frames through the causal compressor, ingest closed tokens."""
        feats = self.w.encode_audio(input_features[None] if input_features.ndim == 2 else input_features,
                                    feature_attention_mask[None] if feature_attention_mask.ndim == 1 else feature_attention_mask)[0]
        comp = self.comp.feed(feats, threshold=self.threshold, final=final)
        self.tau_now = self.comp._t_next
        if len(comp) == 0:
            return 0
        pack = self._pack([Segment("audio", len(comp), tau=comp.tau, dur=comp.dur)])
        self._ingest(comp.feats.to(self.w.dtype), pack)
        if self.telescoping:
            self.cache.telescope(tau_now=self.tau_now)
        return len(comp)

    @torch.no_grad()
    def generate(self, max_new_tokens: int, eos_token_ids: set[int]) -> list[int]:
        """Greedy continuation from the current state (the prompt must end with push_text, e.g. the assistant header)."""
        if self._last_logits is None:
            raise RuntimeError("push a prompt first")
        logits = self._last_logits
        tokens: list[int] = []
        merge_every = self.w.cfg.telescoping.merge_every_n_steps
        for _ in range(max_new_tokens):
            tok = int(logits.argmax())
            tokens.append(tok)
            if tok in eos_token_ids:
                break
            step = _text_step_batch(self.w, tok, self.n, self.tau_last, self.tp_last)
            out = self.w.run_text_model(step, past_key_values=self.cache, use_cache=True, tau_kv=self.meta.tau_kv_for(step["tau"]))
            self.meta.append_single(self.n, self.tau_last, 0.0, self.tp_last, KIND_TEXT)
            self.n += 1
            self.step_count += 1
            logits = out.logits[0, -1]
            if self.telescoping and self.step_count % merge_every == 0:
                self.cache.telescope(tau_now=self.tau_now)
        self._last_logits = logits
        return tokens

    def cache_stats(self) -> dict:
        s = self.meta.stats()
        s["compression_ratio"] = s["frames_represented"] / max(s["entries"], 1)
        return s
