"""Hyper-parameters of DC-RoPE. Everything derivable is derived here, once, with the derivation spelled out."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

Mode = Literal["off", "bias", "split", "both"]


@dataclass
class TauFreqConfig:
    """Frequency ladder for the tau' (physical-time) rotation bands (split-band variant).

    Derivation (proposal §3.4):
      * the causal compressor promises a segment length <= ``max_segment_sec``;
      * adjacent tokens then have |delta tau'| <= max_segment_sec, so the fastest band must satisfy
        theta_max * max_segment_sec <= pi  ->  T_min = 2 * max_segment_sec  (Nyquist);
      * the slowest band must not wrap within one session -> T_max = max_session_sec;
      * K bands laid out geometrically between them, r = (T_max / T_min) ** (1 / (K - 1)).
    """

    num_bands: int = 8  # K: lowest-frequency 8 of the 16 t-pairs of TM-RoPE
    max_segment_sec: float = 0.64  # compressor discipline: 16 native 40ms frames
    max_session_sec: float = 1800.0  # 30 min
    min_period_sec: float | None = None  # override T_min (must be >= the Nyquist bound 2 * max_segment_sec)

    def __post_init__(self) -> None:
        if self.min_period_sec is not None and self.min_period_sec < 2.0 * self.max_segment_sec - 1e-9:
            raise ValueError("tau_freq.min_period_sec must be >= 2 * max_segment_sec (Nyquist)")

    @property
    def t_min(self) -> float:
        return self.min_period_sec if self.min_period_sec is not None else 2.0 * self.max_segment_sec

    @property
    def t_max(self) -> float:
        return self.max_session_sec

    @property
    def ratio(self) -> float:
        return (self.t_max / self.t_min) ** (1.0 / (self.num_bands - 1))

    def periods(self) -> list[float]:
        """Periods in seconds, fastest first (matches RoPE's descending inv_freq ordering)."""
        return [self.t_min * self.ratio**m for m in range(self.num_bands)]

    def inv_freq(self) -> list[float]:
        """Angular frequencies (rad / second), fastest first."""
        return [2.0 * math.pi / T for T in self.periods()]


@dataclass
class TauWarpConfig:
    """tau -> tau' per-step log warp (proposal §3.2):  w(dt) = min(dt, delta_w + beta * log(1 + dt / delta_w))."""

    delta_w: float = 1.0  # seconds; pauses shorter than this are linguistically meaningful -> identity
    beta: float = 2.0  # seconds; saturation speed of the log branch


@dataclass
class TelescopingConfig:
    """Age-tiered KV merging schedule (proposal §3.3). Tier k merges 2**k consecutive entries."""

    tier_boundaries_sec: tuple[float, ...] = (10.0, 60.0, 240.0)  # T0 <10s, T1 10s-1min, T2 1-4min, T3 beyond
    max_level: int = 8  # deepest merge factor (matches max_segment 0.64s -> +-0.32s worst-case error)
    spacing_guard_sec_per_level: float = 2.0  # do not merge two entries whose tau gap > level * this
    merge_kinds: tuple[str, ...] = ("audio",)  # never merge text entries
    merge_every_n_steps: int = 50  # how often the decode loop triggers a merge pass


@dataclass
class CompressorConfig:
    """Causal streaming compressor over audio-tower outputs (25 Hz for Qwen2.5-Omni)."""

    kind: Literal["none", "fixed", "similarity"] = "similarity"
    frame_sec: float = 0.04  # Qwen2.5-Omni audio token duration (100fps mel -> conv/2 -> pool/2)
    max_frames: int = 16  # 16 * 40ms = 640ms hard cap (must equal TauFreqConfig.max_segment_sec)
    # Calibrated on 1,000 seeded random LibriSpeech dev-clean utterances using
    # the official Qwen2.5-Omni max-length audio preprocessing.
    # threshold 0.625402 gives about 1.5x aggregate compression; 0.433130 gives 3x.
    similarity_threshold: float = 0.625402
    fixed_factor: int = 2  # for kind="fixed"
    # Backward-compatible threshold-space curriculum. New training configs use target_ratio_range
    # below because a uniform threshold does not produce a controlled compression-ratio distribution.
    threshold_range: tuple[float, float] | None = (0.579406, 1.000001)
    threshold_sampling: Literal["uniform", "triangular_high"] = "triangular_high"
    # Preferred curriculum: sample a requested ratio, then map it to
    # a causal global threshold using aggregate LibriSpeech calibration anchors. Per-utterance
    # achieved ratios still vary with content, but no future frames are used by the compressor.
    target_ratio_range: tuple[float, float] | None = None
    target_ratio_sampling: Literal["uniform", "triangular_low", "triangular_high"] = "triangular_low"
    ratio_threshold_anchors: tuple[tuple[float, float], ...] = (
        (1.0, 1.000001),
        (1.1, 0.761857),
        (1.25, 0.693292),
        (1.5, 0.625402),
        (1.75, 0.579406),
        (2.0, 0.541901),
        (2.5, 0.481983),
        (3.0, 0.433130),
    )
    mode: Literal["adjacent", "running_mean"] = "adjacent"

    def draw_threshold(self, rng) -> float:
        if self.threshold_range is None:
            return self.similarity_threshold
        lo, hi = self.threshold_range
        if self.threshold_sampling == "uniform":
            return rng.uniform(lo, hi)
        if self.threshold_sampling == "triangular_high":
            return rng.triangular(lo, hi, hi)
        raise ValueError(f"unknown threshold_sampling: {self.threshold_sampling}")

    def draw_target_ratio(self, rng) -> float:
        if self.target_ratio_range is None:
            raise ValueError("target_ratio_range is disabled")
        lo, hi = self.target_ratio_range
        if self.target_ratio_sampling == "uniform":
            return rng.uniform(lo, hi)
        if self.target_ratio_sampling == "triangular_low":
            return rng.triangular(lo, hi, lo)
        if self.target_ratio_sampling == "triangular_high":
            return rng.triangular(lo, hi, hi)
        raise ValueError(f"unknown target_ratio_sampling: {self.target_ratio_sampling}")

    def threshold_for_ratio(self, ratio: float) -> float:
        """Linearly interpolate aggregate calibration anchors; lower thresholds mean more compression."""
        anchors = sorted((float(r), float(t)) for r, t in self.ratio_threshold_anchors)
        if ratio <= anchors[0][0]:
            return anchors[0][1]
        if ratio >= anchors[-1][0]:
            return anchors[-1][1]
        for (r0, t0), (r1, t1) in zip(anchors, anchors[1:]):
            if ratio <= r1:
                alpha = (ratio - r0) / (r1 - r0)
                return t0 + alpha * (t1 - t0)
        raise AssertionError("unreachable")


@dataclass
class ViewConfig:
    """Training views per sample (proposal §5): full-resolution / compressed / aged (compressed + age-tiered merges).

    The aged view is the training-time picture of the Telescoping cache: it uses the same scheduler
    (:mod:`dcrope.aging`), so the model sees ordinal gaps {2,4,8}, averaged content and duration-weighted tau
    before it ever meets them at inference. ``tau_now`` for aging = end of the last audio in the sample.
    """

    probs: tuple[float, float, float] = (0.3, 0.4, 0.3)  # (full, compressed, aged)
    aged_min_audio_sec: float = 10.0  # shorter samples have nothing older than tier 0 -> fall back to "compressed"
    # 25 Hz uncompressed audio hits the host's 32k context at ~21 min; longer samples cannot have a full view
    # (the proposal's "D-tier has no 0 % compression version") -> fall back to "compressed".
    full_max_audio_sec: float = 1000.0

    names = ("full", "compressed", "aged")

    def sample(self, rng, audio_sec: float) -> str:
        r = rng.random()
        acc = 0.0
        for name, p in zip(self.names, self.probs):
            acc += p
            if r < acc:
                if name == "aged" and audio_sec < self.aged_min_audio_sec:
                    return "compressed"
                if name == "full" and audio_sec > self.full_max_audio_sec:
                    return "compressed"
                return name
        return "compressed"


VIDEO_COMPRESSORS = ("none", "visionzip", "similarity", "fixed")


@dataclass
class VideoCompressorConfig:
    """Video token compression on the frozen vision tower's LLM tokens (``dcrope/video_compress.py``).

    The 0.5 fps grid is kept: no frame is removed, and every kept token stays at its first grid's (t, h, w) slot.
      * ``visionzip``   per temporal grid, keep ``retention`` of the tokens (spatial, training-free method)
      * ``similarity``  per (h, w), merge consecutive grids while cos(token_t, token_{t-1}) >= threshold, at most
                        ``max_grids`` per segment; the merged token is the segment mean with tau = mean grid time
      * ``fixed``       per (h, w), merge every ``fixed_factor`` consecutive grids (constant-rate control)
    """

    method: str = "none"
    retention: float = 1.0
    dominant_share: float = 54 / 64
    threshold: float | None = None
    fixed_factor: int = 1
    max_grids: int = 4
    # training: per-video target ratio -> threshold through aggregate calibration anchors, as for audio
    target_ratio_range: tuple[float, float] | None = None
    target_ratio_sampling: Literal["uniform", "triangular_low", "triangular_high"] = "triangular_low"
    ratio_threshold_anchors: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.method not in VIDEO_COMPRESSORS:
            raise ValueError(f"unknown video compressor {self.method!r}; choose from {VIDEO_COMPRESSORS}")
        if not 0.0 < self.retention <= 1.0:
            raise ValueError("video retention must be in (0, 1]")
        if self.fixed_factor < 1 or self.max_grids < 1:
            raise ValueError("fixed_factor and max_grids must be >= 1")
        if self.method == "similarity" and self.target_ratio_range is not None and not self.ratio_threshold_anchors:
            raise ValueError("video target_ratio_range needs calibrated ratio_threshold_anchors")

    @property
    def active(self) -> bool:
        if self.method == "visionzip":
            return self.retention < 1.0
        if self.method == "similarity":
            return self.threshold is not None or self.target_ratio_range is not None
        if self.method == "fixed":
            return self.fixed_factor > 1
        return False

    def draw_target_ratio(self, rng) -> float:
        return CompressorConfig.draw_target_ratio(self, rng)

    def threshold_for_ratio(self, ratio: float) -> float:
        return CompressorConfig.threshold_for_ratio(self, ratio)


@dataclass
class DCRoPEConfig:
    mode: Mode = "bias"
    views: ViewConfig = field(default_factory=ViewConfig)
    # ---- bias variant ----
    delta_g: float = 1.0  # seconds; scale inside log1p(|dtau| / delta_g)
    lam_init: float = 0.0  # MUST be exactly 0 for the identity gate
    attn_backend: Literal["sdpa", "flex"] = "sdpa"
    flex_compile: bool = True
    # ---- split-band variant ----
    tau_freq: TauFreqConfig = field(default_factory=TauFreqConfig)
    tau_warp: TauWarpConfig = field(default_factory=TauWarpConfig)
    split_band_start: int = 8  # replace t-band pairs [8, 16) (the 8 lowest-frequency pairs of the 16 t-pairs)
    # which (query, key) pairs see tau' on the split band; all others see the host rotation there:
    # "none" every pair (plain split); "all" every pair through the routed path (same scores, takes the co-time kernel);
    # "text_media" text queries x audio / video keys; "text_query" text queries x any key;
    # "host" no pair (the host rotation everywhere, for the co-time kernel alone); "add_text_media" the host rotation
    # everywhere plus, for text queries x audio / video keys, g[layer, head] x the band score with tau' (g starts at 0)
    tau_route: Literal["none", "all", "text_media", "text_query", "host", "add_text_media"] = "none"
    # co-time kernel (needs tau_route != "none"): audio queries x video keys and video queries x audio keys add
    # sum_f a cos(w_f dtau') - b sin(w_f dtau') over these periods (seconds), with (a, b) learned per layer, head,
    # direction and period from 0; empty = off
    cotime_periods: tuple[float, ...] = ()
    # audio-video host clock (tau_route "host", split_vision_t "ordinal", audio_pos "time"): audio queries x video keys
    # and video queries x audio keys score the whole t-band with the video token at its host timestamp*25 position,
    # every other pair keeps the ordinal vision clock (text and video never see video timestamps)
    av_host_clock: bool = False
    # text-video temporal decoupling (tau_route "host", split_vision_t "host"): text queries x video keys drop the whole
    # t-section (periods <= 6.4 s, an aliased clock over long videos), so text can rely more on audio, whose h / w
    # sections carry the long periods; every other pair is the host. Ramped in over tau_q_mask_ramp_steps.
    text_video_t_mask: bool = False
    # with text_video_t_mask: audio x video pairs (both directions) drop the t-section as well, so video's
    # timestamps only order video against video
    av_t_mask: bool = False
    # content clock: every audio / video token's input embedding gets W phi(tau'), phi = (cos, sin)(2 pi tau' / T)
    # over these periods (seconds), W [hidden, 2F] learned from 0 at train.clock_lr; text tokens get nothing;
    # empty = off
    content_clock_periods: tuple[float, ...] = ()
    # the band [split_band_start, split_band_start + K) may sit in any one mrope section, e.g. 60 with K = 4 takes
    # the 4 slowest w-section pairs and leaves the whole t-band at the host
    # vision t on the untouched t-pairs in split mode: "host" keeps TM-RoPE's timestamp*25 grid (those pairs stay
    # bit-identical to the host for every modality); "ordinal" is one step per temporal grid
    # "scaled" is t = (frame time from the clip start) / vision_t_sec: equal to "ordinal" when a temporal grid spans
    # vision_t_sec seconds (0.5 fps x 2-frame grids = 4 s), proportional to seconds at any other fps (fractional
    # part rotated through ``t_frac``)
    split_vision_t: Literal["ordinal", "host", "scaled"] = "ordinal"
    # vision t outside split mode; "ordinal" is the no-tau ablation of split's vision clock (bias mode needs "host")
    off_vision_t: Literal["host", "ordinal", "scaled"] = "host"
    vision_t_sec: float = 4.0
    # audio t on the ordinal clock: "ordinal" numbers kept tokens consecutively (merged audio drifts ahead of host
    # video time by a factor of the compression ratio); "time" puts each token at its first native frame (25/s, the
    # uncompressed host position), leaving gaps where frames were merged. "span" and "center" keep the "time"
    # position ids and add the token's extent e = frames - 1 inside the rotary: "span" rotates the odd frequency pairs
    # by the last native frame (start + e) and the even pairs by the first, so a merged token encodes its interval;
    # "center" rotates every pair by start + e/2. Both equal "time" for unmerged tokens (e = 0).
    audio_pos: Literal["ordinal", "time", "center", "span"] = "ordinal"
    # tau' variants (split mode). Scope "vision_text": audio tokens get tau' = 0, i.e. no rotation on the tau' band, so
    # only text and video meet there. Video band limit: a video token does not rotate the tau' bands whose period is
    # below 2 x its grid spacing. Video span: the odd tau' pairs of a video token rotate by the end of its grid
    # (start + seconds per grid), the even pairs by the start. Query masks: tokens of the listed kinds, as queries, drop
    # their tau'-band dimensions (as keys they keep them). "text": the band only acts between media tokens; "audio":
    # audio cannot look up co-timed tokens through tau', while video and text still find co-timed audio. Ramped from
    # 0 to 1 over the first ``tau_q_mask_ramp_steps`` optimizer steps (always 1 at inference). The audio mask can be
    # narrowed to the ``tau_audio_q_mask_bands`` shortest-period tau' pairs (0 = all) and to layers
    # >= ``tau_audio_q_mask_min_layer``; elsewhere audio queries keep the band.
    tau_prime_scope: Literal["all", "vision_text"] = "all"
    tau_video_band_limit: bool = False
    tau_video_span: bool = False
    tau_text_q_mask: bool = False
    tau_audio_q_mask: bool = False
    tau_audio_q_mask_bands: int = 0
    tau_audio_q_mask_min_layer: int = 0
    tau_q_mask_ramp_steps: int = 100
    # ---- evaluation-only interventions (dcrope/diag.py); never set for training ----
    diag_vision_shift_sec: float = 0.0
    diag_audio_shift_sec: float = 0.0
    diag_shift_channels: Literal["both", "t", "tau"] = "both"
    diag_tau_zero: Literal["none", "audio", "vision"] = "none"
    diag_vision_stretch: float = 1.0  # about the first video token, on the channels of diag_shift_channels
    diag_audio_stretch: float = 1.0
    # media token order; positions and tau' unchanged
    diag_order: Literal["none", "swap", "shuffle", "block_va", "block_av"] = "none"
    diag_order_window_sec: float = 8.0
    # comma-joined (t|a|v)(q|k): queries / keys of that kind drop the tau' band at evaluation, e.g. "ak" or "aq,vk"
    diag_tau_mask: str = ""
    # comma-joined learned DC parameters (dc_gate, dc_cotime, dc_clock) zeroed after loading the dc_state
    diag_zero_dc: str = ""
    # ---- shared ----
    telescoping: TelescopingConfig = field(default_factory=TelescopingConfig)
    compressor: CompressorConfig = field(default_factory=CompressorConfig)
    video_compressor: VideoCompressorConfig = field(default_factory=VideoCompressorConfig)

    def __post_init__(self) -> None:
        assert self.mode in ("off", "bias", "split", "both")
        assert self.split_vision_t in ("ordinal", "host", "scaled")
        assert self.off_vision_t in ("ordinal", "host", "scaled")
        assert self.vision_t_sec > 0
        assert self.audio_pos in ("ordinal", "time", "center", "span")
        assert self.diag_shift_channels in ("both", "t", "tau")
        assert self.diag_tau_zero in ("none", "audio", "vision")
        assert self.diag_order in ("none", "swap", "shuffle", "block_va", "block_av")
        assert all(s in ("tq", "aq", "vq", "tk", "ak", "vk") for s in self.diag_tau_mask.split(",") if s)
        assert all(s in ("dc_gate", "dc_cotime", "dc_clock") for s in self.diag_zero_dc.split(",") if s)
        assert self.diag_vision_stretch > 0 and self.diag_audio_stretch > 0 and self.diag_order_window_sec > 0
        assert self.tau_prime_scope in ("all", "vision_text")
        assert self.tau_q_mask_ramp_steps >= 0
        assert self.tau_route in ("none", "all", "text_media", "text_query", "host", "add_text_media")
        assert all(p > 0 for p in self.cotime_periods) and all(p > 0 for p in self.content_clock_periods)
        if self.cotime_periods and self.tau_route == "none":
            raise ValueError("cotime_periods needs a tau_route other than 'none'")
        if self.av_host_clock and not (
            self.tau_route == "host" and self.split_vision_t == "ordinal" and self.audio_pos == "time"
        ):
            raise ValueError("av_host_clock needs tau_route 'host', split_vision_t 'ordinal' and audio_pos 'time'")
        if self.text_video_t_mask and not (
            self.tau_route == "host" and self.split_vision_t == "host" and not self.av_host_clock
        ):
            raise ValueError("text_video_t_mask needs tau_route 'host' and split_vision_t 'host' (no av_host_clock)")
        if self.av_t_mask and not self.text_video_t_mask:
            raise ValueError("av_t_mask needs text_video_t_mask")
        if self.tau_route != "none" and (
            not self.use_split or self.attn_backend != "sdpa" or self.tau_prime_scope != "all"
            or self.tau_video_band_limit or self.tau_video_span or self.tau_text_q_mask or self.tau_audio_q_mask
            or self.diag_tau_mask
        ):
            raise ValueError("tau_route needs plain split mode on sdpa (no tau' scope / video / query-mask variants)")
        q_mask = self.tau_text_q_mask or self.tau_audio_q_mask
        if not self.use_split and (
            self.tau_prime_scope != "all" or self.tau_video_band_limit or self.tau_video_span or q_mask
        ):
            raise ValueError("tau' variants need split mode")
        if q_mask and self.attn_backend != "sdpa":
            raise ValueError("tau' query masks are implemented for the sdpa backend only")
        if self.tau_audio_q_mask and self.tau_prime_scope == "vision_text":
            raise ValueError("tau_audio_q_mask is redundant when audio has no tau' (tau_prime_scope vision_text)")
        assert 0 <= self.tau_audio_q_mask_bands <= self.tau_freq.num_bands and self.tau_audio_q_mask_min_layer >= 0
        if (self.tau_audio_q_mask_bands or self.tau_audio_q_mask_min_layer) and not self.tau_audio_q_mask:
            raise ValueError("tau_audio_q_mask_bands / _min_layer need tau_audio_q_mask")
        if self.use_bias and self.off_vision_t != "host":
            raise ValueError("bias mode is bit-identical to the host only with off_vision_t='host'")
        if abs(self.compressor.max_frames * self.compressor.frame_sec - self.tau_freq.max_segment_sec) > 1e-6:
            raise ValueError(
                "compressor.max_frames * frame_sec must equal tau_freq.max_segment_sec "
                "(the frequency ladder is derived from the compressor's segment cap)."
            )

    @property
    def vision_clock(self) -> str:
        return self.split_vision_t if self.use_split else self.off_vision_t

    @property
    def audio_extent_rotary(self) -> bool:
        return self.audio_pos in ("center", "span")

    @property
    def use_bias(self) -> bool:
        return self.mode in ("bias", "both")

    @property
    def use_split(self) -> bool:
        return self.mode in ("split", "both")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DCRoPEConfig":
        d = dict(d)
        for key, sub in (
            ("views", ViewConfig),
            ("tau_freq", TauFreqConfig),
            ("tau_warp", TauWarpConfig),
            ("telescoping", TelescopingConfig),
            ("compressor", CompressorConfig),
            ("video_compressor", VideoCompressorConfig),
        ):
            if key in d and isinstance(d[key], dict):
                sd = dict(d[key])
                for k, v in sd.items():
                    if isinstance(v, list):
                        sd[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
                d[key] = sub(**sd)
        for key in ("cotime_periods", "content_clock_periods"):
            if isinstance(d.get(key), list):
                d[key] = tuple(float(p) for p in d[key])
        return cls(**d)
