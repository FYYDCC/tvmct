"""Install DC-RoPE on a loaded ``Qwen2_5OmniThinkerForConditionalGeneration`` without editing transformers.

What gets patched (all reversible, all on the *text model* only; audio/vision towers untouched):
  1. ``thinker.model.rotary_emb.forward`` -> :func:`dcrope.rotary.dc_rotary_forward` (+ ``inv_freq_tau`` buffer)
  2. every ``layer.self_attn`` gets a ``dc_ctx`` attribute; ``text_config._attn_implementation`` -> ``dcrope_sdpa``/``dcrope_flex``
  3. ``thinker.model.dc_lam`` = nn.Parameter zeros[num_layers, num_heads]  (bias variant only)
  4. ``thinker.model.dc_gate`` zeros[num_layers, num_heads] (tau_route "add_text_media"), ``thinker.model.dc_cotime``
     zeros[num_layers, num_heads, 2, len(cotime_periods), 2] (co-time kernel) and ``thinker.model.dc_clock``
     zeros[hidden, 2 len(content_clock_periods)] (content clock)

Pinned to transformers 5.14.x: the patch relies on (a) ``Qwen2_5OmniRotaryEmbedding.forward(x, position_ids)`` producing
[3,B,L,D] cos/sin consumed by ``apply_multimodal_rotary_pos_emb`` with ``mrope_section=[16,24,24]``, and (b) the
``ALL_ATTENTION_FUNCTIONS`` interface signature.
"""

from __future__ import annotations

import types

import torch
from torch import nn

from .attention import register_attention_interfaces
from .config import DCRoPEConfig
from .context import DCContext
from .rotary import dc_rotary_forward
from .tau import tau_inv_freq

# zero-initialised DC-RoPE parameters on the text model: bias lambda, tau' gate, co-time kernel coefficients,
# content-clock projection
DC_PARAMS = ("dc_lam", "dc_gate", "dc_cotime", "dc_clock")
# projections from hidden states, learned at train.clock_lr instead of lam_lr
CLOCK_PARAMS = ("dc_clock",)


def _check_transformers_version() -> None:
    import transformers

    if not transformers.__version__.startswith("5.14"):
        raise RuntimeError(
            f"dcrope patches are written against transformers==5.14.*, found {transformers.__version__}. "
            "Pin the version (or re-verify rotary/attention signatures before lifting this guard)."
        )


def check_tau_band(cfg: DCRoPEConfig, mrope_section: list[int]) -> None:
    s, e = cfg.split_band_start, cfg.split_band_start + cfg.tau_freq.num_bands
    bounds = [sum(mrope_section[:i]) for i in range(len(mrope_section) + 1)]
    if not any(lo <= s and e <= hi for lo, hi in zip(bounds, bounds[1:])):
        raise ValueError(f"tau' pairs [{s}, {e}) must lie inside one mrope section {mrope_section}")


def apply_dcrope(thinker, cfg: DCRoPEConfig, strict_version: bool = True) -> DCContext:
    """Patch ``thinker`` in place and return the shared :class:`DCContext`.

    ``thinker``: ``Qwen2_5OmniThinkerForConditionalGeneration`` (or anything exposing ``.model`` = the text model with
    ``.rotary_emb``, ``.layers[i].self_attn``, ``.config``).
    """
    if strict_version:
        _check_transformers_version()

    text_model = thinker.model
    tcfg = text_model.config
    ctx = DCContext(cfg)

    # ---- sanity on the host geometry the patch assumes ---------------------------------------------------------
    mrope_section = list(tcfg.rope_parameters["mrope_section"])
    check_tau_band(cfg, mrope_section)
    ctx.extra["mrope_section"] = mrope_section
    ctx.extra["head_dim"] = getattr(tcfg, "head_dim", tcfg.hidden_size // tcfg.num_attention_heads)

    # ---- 1. rotary ----------------------------------------------------------------------------------------------
    rot = text_model.rotary_emb
    rot.dc_ctx = ctx
    inv_freq_tau = tau_inv_freq(cfg.tau_freq, device=rot.inv_freq.device)
    # non-persistent buffer: derived from config, never learned, never saved
    if hasattr(rot, "inv_freq_tau") and rot.inv_freq_tau.shape == inv_freq_tau.shape:
        rot.inv_freq_tau.copy_(inv_freq_tau)
    else:
        rot.register_buffer("inv_freq_tau", inv_freq_tau, persistent=False)
    if not getattr(rot, "_dc_patched", False):
        rot._dc_original_forward = rot.forward
        rot.forward = types.MethodType(dc_rotary_forward, rot)
        rot._dc_patched = True

    # ---- 2. attention -------------------------------------------------------------------------------------------
    register_attention_interfaces()
    for layer in text_model.layers:
        layer.self_attn.dc_ctx = ctx
    impl = "dcrope_flex" if cfg.attn_backend == "flex" else "dcrope_sdpa"
    ctx.extra["original_attn_implementation"] = tcfg._attn_implementation
    tcfg._attn_implementation = impl

    # ---- 3. lambda table (bias variant) --------------------------------------------------------------------------
    if cfg.use_bias:
        if not hasattr(text_model, "dc_lam"):
            lam = torch.full(
                (tcfg.num_hidden_layers, tcfg.num_attention_heads),
                float(cfg.lam_init),
                dtype=torch.float32,
                device=rot.inv_freq.device,
            )
            text_model.dc_lam = nn.Parameter(lam)  # kept fp32 even under bf16 weights (tiny)
        ctx.lam_provider = lambda: text_model.dc_lam
    else:
        ctx.lam_provider = None

    # ---- 4. tau' gate and co-time kernel (routed split variants), zero-initialised ------------------------------
    shapes = {"dc_gate": (tcfg.num_hidden_layers, tcfg.num_attention_heads) if cfg.tau_route == "add_text_media" else None,
              "dc_cotime": (tcfg.num_hidden_layers, tcfg.num_attention_heads, 2, len(cfg.cotime_periods), 2)
              if cfg.cotime_periods and cfg.use_split else None,
              "dc_clock": (tcfg.hidden_size, 2 * len(cfg.content_clock_periods)) if cfg.content_clock_periods else None}
    for name, shape in shapes.items():
        if shape is None:
            continue
        if not hasattr(text_model, name) or tuple(getattr(text_model, name).shape) != shape:
            init = torch.zeros(shape, dtype=torch.float32)
            setattr(text_model, name, nn.Parameter(init.to(rot.inv_freq.device)))
    ctx.extra["param"] = lambda name: getattr(text_model, name)

    thinker.dc_ctx = ctx
    thinker.dc_cfg = cfg
    return ctx


def remove_dcrope(thinker) -> None:
    """Undo :func:`apply_dcrope` (used by the identity tests)."""
    text_model = thinker.model
    rot = text_model.rotary_emb
    if getattr(rot, "_dc_patched", False):
        rot.forward = rot._dc_original_forward
        rot._dc_patched = False
    ctx: DCContext | None = getattr(thinker, "dc_ctx", None)
    if ctx is not None and "original_attn_implementation" in ctx.extra:
        text_model.config._attn_implementation = ctx.extra["original_attn_implementation"]
    for layer in text_model.layers:
        if hasattr(layer.self_attn, "dc_ctx"):
            del layer.self_attn.dc_ctx
    for name in DC_PARAMS:
        if hasattr(text_model, name):
            delattr(text_model, name)
    for attr in ("dc_ctx", "dc_cfg"):
        if hasattr(thinker, attr):
            delattr(thinker, attr)


def trainable_parameter_groups(thinker, lr: float, lam_lr: float, weight_decay: float = 0.0, clock_lr: float = 1e-4):
    """Full-parameter Thinker post-training: text model + lm_head (+ lam / gate / co-time at lam_lr, the content clock
    at clock_lr); encoders frozen."""
    for p in thinker.audio_tower.parameters():
        p.requires_grad_(False)
    for p in thinker.visual.parameters():
        p.requires_grad_(False)
    lam_params, clock_params, decay, no_decay = [], [], [], []
    for name, p in thinker.named_parameters():
        if not p.requires_grad:
            continue
        if name.rsplit(".", 1)[-1] in CLOCK_PARAMS:
            clock_params.append(p)
        elif name.rsplit(".", 1)[-1] in DC_PARAMS:
            lam_params.append(p)
        elif p.ndim < 2 or "norm" in name or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]
    if lam_params:
        groups.append({"params": lam_params, "lr": lam_lr, "weight_decay": 0.0})
    if clock_params:
        groups.append({"params": clock_params, "lr": clock_lr, "weight_decay": 0.0})
    return groups
