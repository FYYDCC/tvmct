from collections import Counter

import pytest

from dcrope.train import _build_task_sampler


def _samples(task: str, n: int) -> list[dict]:
    return [{"meta": {"task": task}} for _ in range(n)]


def test_task_sampler_is_reproducible_and_rebalances_aggregate_tasks():
    samples = _samples("asr", 9000)
    for task in ("asr_long", "locate_start", "gap_duration", "order", "recall_at"):
        samples.extend(_samples(task, 200))
    target = {
        "asr": 0.25,
        "asr_long": 0.15,
        "locate_start": 0.15,
        "gap_duration": 0.15,
        "order": 0.15,
        "recall_at": 0.15,
    }

    first = list(_build_task_sampler(samples, target, seed=7))
    second = list(_build_task_sampler(samples, target, seed=7))
    assert first == second

    drawn = Counter(samples[index]["meta"]["task"] for index in first)
    for task, expected in target.items():
        assert drawn[task] / len(first) == pytest.approx(expected, abs=0.02)


def test_task_sampler_rejects_task_removed_by_duration_filter():
    with pytest.raises(ValueError, match="absent after filtering"):
        _build_task_sampler(_samples("asr", 2), {"asr": 0.5, "asr_long": 0.5}, seed=0)
