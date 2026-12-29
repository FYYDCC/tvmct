import math

import pytest
import torch

from dcrope.config import TauFreqConfig, TauWarpConfig
from dcrope.tau import check_spectral_budget, tau_inv_freq, tau_to_tau_prime, warp_increment


def test_frequency_ladder_matches_derivation():
    c = TauFreqConfig()
    per = c.periods()
    assert len(per) == 8
    assert math.isclose(per[0], 1.28) and math.isclose(per[-1], 1800.0)
    assert math.isclose(c.ratio, (1800 / 1.28) ** (1 / 7))  # ~2.82
    inv = tau_inv_freq(c)
    assert torch.all(inv[:-1] > inv[1:])  # descending, like RoPE's inv_freq
    # Nyquist: fastest band rotates <= pi over one max segment
    assert inv[0].item() * c.max_segment_sec <= math.pi + 1e-6


def test_warp_identity_then_log():
    w = TauWarpConfig()
    dt = torch.tensor([0.3, 2.6, 4.0, 10.0, 600.0])
    out = warp_increment(dt, w)
    assert torch.allclose(out[:3], dt[:3])  # linear branch
    assert math.isclose(out[3].item(), 1 + 2 * math.log(11), rel_tol=1e-5)
    assert math.isclose(out[4].item(), 1 + 2 * math.log(601), rel_tol=1e-5)
    assert torch.all(out <= dt + 1e-6)
    assert torch.allclose(warp_increment(-dt, w), -out)


def test_tau_prime_equals_tau_for_short_gaps_and_streams():
    w = TauWarpConfig()
    tau = torch.tensor([0.12, 0.36, 0.8, 1.44, 2.32, 3.0])
    tp = tau_to_tau_prime(tau, w)
    assert torch.allclose(tp, tau)  # all gaps < 4.4s -> identity
    # streaming continuation == batch computation
    tp_a = tau_to_tau_prime(tau[:3], w)
    tp_b = tau_to_tau_prime(tau[3:], w, prev_tau=tau[2], prev_tau_prime=tp_a[-1])
    assert torch.allclose(torch.cat([tp_a, tp_b]), tp)


def test_long_silence_is_bounded():
    w = TauWarpConfig()
    tau = torch.tensor([0.0, 0.5, 601.0, 601.5])
    tp = tau_to_tau_prime(tau, w)
    assert tp[2] - tp[1] < 15.0
    inv = tau_inv_freq(TauFreqConfig())
    # drop-type gap: fast bands wrap (by design), slowest band must not
    with pytest.raises(ValueError):
        check_spectral_budget(tp, inv, band="fastest")
    check_spectral_budget(tp, inv, band="slowest")
    # merge-type stream (gaps <= 0.64 s): the guarantee route holds on the fastest band
    merged = torch.tensor([0.12, 0.36, 0.80, 1.44, 2.08])
    check_spectral_budget(tau_to_tau_prime(merged, w), inv, band="fastest")
