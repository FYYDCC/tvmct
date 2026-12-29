"""DC-RoPE: Dual-Clock Decoupled Rotary Position Embedding + Telescoping KV.

Host model: Qwen2.5-Omni-7B Thinker (HF transformers 5.14.x).

Public entry points
-------------------
- :class:`dcrope.config.DCRoPEConfig`      -- all hyper-parameters (mode, tau frequency ladder, warp, tiers)
- :func:`dcrope.patch.apply_dcrope`        -- installs the rotary / attention patches on a loaded Thinker
- :class:`dcrope.model.DCRoPEThinker`      -- training/inference wrapper (audio encode -> compress -> embeds -> LM)
- :class:`dcrope.telescoping.TelescopingCache` -- KV cache with time-faithful hierarchical merging
"""

from .config import DCRoPEConfig  # noqa: F401
from .context import DCContext  # noqa: F401

__version__ = "0.1.0"
