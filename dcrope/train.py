"""Full-parameter Thinker post-training with DC-RoPE (accelerate + FSDP2, bf16).

    accelerate launch --config_file configs/accelerate_fsdp.yaml -m dcrope.train --config configs/rf_split_host_TVMCT.yaml

Trainable: text model (attention/FFN/embeddings/norms) + lm_head + dc_lam.  Frozen: audio tower, vision tower.
The compressor and the tau' frequency ladder are not parameters.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import time

import torch
import torch.distributed as dist
import yaml
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin, set_seed
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
from transformers import AutoTokenizer, Qwen2_5OmniProcessor, get_cosine_schedule_with_warmup

from .config import DCRoPEConfig
from .data import DCRoPECollator, ManifestDataset
from .model import DCRoPEThinker, load_thinker
from .patch import DC_PARAMS, trainable_parameter_groups


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="accelerate save_state dir")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a yaml field, dotted path, e.g. --set train.max_steps=20 --set output_dir=runs/debug")
    return ap.parse_args()


def _apply_overrides(cfg: dict, overrides: list[str]) -> None:
    for kv in overrides:
        key, _, raw = kv.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)


def _build_task_sampler(samples: list[dict], task_weights: dict[str, float] | None, seed: int):
    """Sample tasks at configured aggregate probabilities without duplicating manifest rows."""
    if not task_weights:
        return None
    weights = {str(task): float(weight) for task, weight in task_weights.items()}
    if any(weight < 0 for weight in weights.values()) or not any(weight > 0 for weight in weights.values()):
        raise ValueError("train.task_sampling weights must be non-negative with at least one positive value")
    tasks = [sample.get("meta", {}).get("task", "unknown") for sample in samples]
    counts = Counter(tasks)
    missing = sorted(task for task, weight in weights.items() if weight > 0 and counts[task] == 0)
    if missing:
        raise ValueError(f"train.task_sampling references tasks absent after filtering: {missing}")
    per_sample = [weights.get(task, 0.0) / counts[task] for task in tasks]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(per_sample, num_samples=len(samples), replacement=True, generator=generator)


class MixLengthGroupedSampler(Sampler[int]):
    """Task-mixture sampling without replacement inside each task, grouped by length across ranks.

    Tasks are drawn at the configured probabilities (all rows equally likely when no weights are given); each task
    walks its own shuffled permutation and reshuffles only once exhausted. The stream is cut into windows of
    `window` indices, each window is sorted by estimated tokens and split into groups of `group_size`
    (= num_processes * batch_size: the indices that accelerate dispatches to the ranks in one micro-step), and the
    groups are shuffled, so the ranks of one micro-step get samples of similar length. Every rank must build it with
    the same seed.
    """

    def __init__(self, samples: list[dict], task_weights: dict[str, float] | None, group_size: int, window: int, seed: int):
        tasks = [sample.get("meta", {}).get("task", "unknown") for sample in samples]
        counts = Counter(tasks)
        if task_weights:
            weights = {str(task): float(weight) for task, weight in task_weights.items()}
            if any(w < 0 for w in weights.values()) or not any(w > 0 for w in weights.values()):
                raise ValueError("train.task_sampling weights must be non-negative with at least one positive value")
            missing = sorted(t for t, w in weights.items() if w > 0 and counts[t] == 0)
            if missing:
                raise ValueError(f"train.task_sampling references tasks absent after filtering: {missing}")
        else:
            weights = {t: float(n) for t, n in counts.items()}
        self.task_names = sorted(t for t, w in weights.items() if w > 0)
        self.task_probs = torch.tensor([weights[t] for t in self.task_names], dtype=torch.float64)
        self.rows = {t: [i for i, task in enumerate(tasks) if task == t] for t in self.task_names}
        self.lengths = [int(sample.get("meta", {}).get("estimated_total_tokens_1x", 0)) for sample in samples]
        self.group_size = int(group_size)
        self.window = max(self.group_size, int(window) // self.group_size * self.group_size)
        self.num_samples = len(samples) // self.group_size * self.group_size
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + 1_000_003 * self.epoch)
        self.epoch += 1
        order = {t: [] for t in self.task_names}

        def take(t: str) -> int:
            if not order[t]:
                perm = torch.randperm(len(self.rows[t]), generator=g).tolist()
                order[t] = [self.rows[t][j] for j in perm]
            return order[t].pop()

        emitted = 0
        while emitted < self.num_samples:
            n = min(self.window, self.num_samples - emitted)
            draws = torch.multinomial(self.task_probs, n, replacement=True, generator=g).tolist()
            idx = sorted((take(self.task_names[k]) for k in draws), key=lambda i: self.lengths[i])
            groups = [idx[j:j + self.group_size] for j in range(0, n, self.group_size)]
            for k in torch.randperm(len(groups), generator=g).tolist():
                yield from groups[k]
            emitted += n


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _apply_overrides(cfg, args.set)
    tcfg = cfg["train"]
    dc_cfg = DCRoPEConfig.from_dict(cfg.get("dcrope", {}))

    accumulation = GradientAccumulationPlugin(
        num_steps=tcfg.get("grad_accum", 1),
        sync_each_batch=tcfg.get("sync_each_batch", False),
    )
    accelerator = Accelerator(
        gradient_accumulation_plugin=accumulation,
        mixed_precision="bf16",
        log_with="tensorboard",
        project_dir=cfg["output_dir"],
        # total_steps and warmup_steps are optimizer-update counts. Accelerate's
        # default advances schedulers once per process when batches are sharded.
        step_scheduler_with_optimizer=False,
    )
    set_seed(tcfg.get("seed", 0))
    is_main = accelerator.is_main_process
    if is_main:
        os.makedirs(cfg["output_dir"], exist_ok=True)
        with open(os.path.join(cfg["output_dir"], "resolved_config.json"), "w", encoding="utf-8") as f:
            json.dump({"train_config": cfg, "dcrope": dc_cfg.to_dict()}, f, indent=2, ensure_ascii=False)
        accelerator.init_trackers("dcrope")

    # ---- model ----------------------------------------------------------------------------------------------------
    thinker = load_thinker(cfg["model_path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = DCRoPEThinker(thinker, dc_cfg, freeze_audio_tower=True)
    model.max_sequence_tokens = tcfg.get("max_sequence_tokens")
    if tcfg.get("grad_checkpointing", True):
        thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        thinker.config.use_cache = False
    if cfg.get("init_dc_state"):
        model.load_dc_state(cfg["init_dc_state"])

    # ---- data -----------------------------------------------------------------------------------------------------
    processor = Qwen2_5OmniProcessor.from_pretrained(cfg["model_path"])
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else AutoTokenizer.from_pretrained(cfg["model_path"])
    ds = ManifestDataset(
        cfg["train_manifest"], tokenizer, processor.feature_extractor,
        audio_root=cfg.get("audio_root"), max_audio_sec=tcfg.get("max_audio_sec", 1800.0), shuffle_seed=tcfg.get("seed", 0),
        processor=processor, video_root=cfg.get("video_root"),
        min_estimated_tokens=tcfg.get("min_estimated_tokens"),
        max_estimated_tokens=tcfg.get("max_estimated_tokens"),
        max_samples=tcfg.get("max_samples"),
        skip_unreadable=tcfg.get("skip_unreadable_media", True),
    )
    collator = DCRoPECollator(dc_cfg, sample_thresholds=True, sample_views=True, seed=tcfg.get("seed", 0) + accelerator.process_index)
    if tcfg.get("length_group_window"):
        task_sampler = MixLengthGroupedSampler(
            ds.samples, tcfg.get("task_sampling"), group_size=accelerator.num_processes * tcfg.get("batch_size", 1),
            window=tcfg["length_group_window"], seed=tcfg.get("seed", 0),
        )
    else:
        task_sampler = _build_task_sampler(ds.samples, tcfg.get("task_sampling"), tcfg.get("seed", 0))
    dl = DataLoader(
        ds, batch_size=tcfg.get("batch_size", 1), shuffle=task_sampler is None, sampler=task_sampler, collate_fn=collator,
        num_workers=tcfg.get("num_workers", 4), pin_memory=True, drop_last=True, persistent_workers=tcfg.get("num_workers", 4) > 0,
    )
    task_names = sorted({sample.get("meta", {}).get("task", "unknown") for sample in ds.samples})

    # ---- optim ----------------------------------------------------------------------------------------------------
    groups = trainable_parameter_groups(thinker, lr=float(tcfg["lr"]), lam_lr=float(tcfg.get("lam_lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 0.0)),
                                        clock_lr=float(tcfg.get("clock_lr", 1e-4)))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    steps_per_epoch = math.ceil(len(dl) / tcfg.get("grad_accum", 1))
    total_steps = tcfg.get("max_steps") or steps_per_epoch * tcfg.get("epochs", 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, tcfg.get("warmup_steps", 100), total_steps)

    model, optimizer, dl, scheduler = accelerator.prepare(model, optimizer, dl, scheduler)
    if args.resume:
        accelerator.load_state(args.resume)

    # ---- loop -----------------------------------------------------------------------------------------------------
    model.train()
    step, t0 = 0, time.time()
    log_every, save_every = tcfg.get("log_every", 10), tcfg.get("save_every", 500)
    ratio_range = dc_cfg.compressor.target_ratio_range
    target_ratio_midpoint = 0.5 * (ratio_range[0] + ratio_range[1]) if ratio_range is not None else None

    def fresh():
        return {
            "loss": 0.0,
            "n": 0,
            "audio_tokens": 0,
            "audio_frames": 0,
            "video_tokens": 0,
            "video_raw_tokens": 0,
            "seq_len": 0,
            "target_ratio_sum": 0.0,
            "target_ratio_n": 0,
            "target_ratio_upper_n": 0,
            "view_loss": {},
            "view_n": {},
            "task_n": {},
        }

    running = fresh()
    done = False
    micro_step = 0
    for epoch in range(tcfg.get("epochs", 1)):
        for batch in dl:
            with accelerator.accumulate(model):
                micro_step += 1
                rows = []
                for sample, view, target_ratio in zip(
                    batch["samples"], batch["views"], batch["target_ratios"]
                ):
                    meta = sample.get("meta", {})
                    target = "none" if target_ratio is None else f"{target_ratio:.3f}"
                    rows.append(
                        f"id={sample['id']} task={meta.get('task', 'unknown')} "
                        f"bucket={meta.get('bucket', '-')} audio_sec={sample.get('audio_sec', 0.0):.2f} "
                        f"view={view} target_ratio={target}"
                    )
                print(
                    f"[batch/start rank={accelerator.process_index} epoch={epoch + 1} "
                    f"micro_step={micro_step} optimizer_step={step}] " + " | ".join(rows),
                    flush=True,
                )
                ramp = dc_cfg.tau_q_mask_ramp_steps
                accelerator.unwrap_model(model).ctx.q_mask_scale = 1.0 if ramp == 0 else min(1.0, step / ramp)
                out = model(batch)
                unwrapped = accelerator.unwrap_model(model)
                stats = unwrapped.dc_stats
                if stats is None:
                    raise RuntimeError("DCRoPEThinker did not record dc_stats during forward")
                try:
                    accelerator.backward(out.loss)
                finally:
                    # Gradient-checkpoint recomputation is complete; release
                    # references to this micro-batch's dual-clock tensors.
                    unwrapped.ctx.clear()
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), tcfg.get("max_grad_norm", 1.0))
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_val = out.loss.detach().float().item()
            running["loss"] += loss_val
            running["n"] += 1
            running["audio_tokens"] += stats["audio_tokens"]
            running["audio_frames"] += stats["audio_frames"]
            running["video_tokens"] += stats.get("video_tokens", 0)
            running["video_raw_tokens"] += stats.get("video_raw_tokens", 0)
            running["seq_len"] += stats["seq_len"]
            target_ratios = [r for r in stats.get("target_ratios", []) if r is not None]
            running["target_ratio_sum"] += sum(target_ratios)
            running["target_ratio_n"] += len(target_ratios)
            if target_ratio_midpoint is not None:
                running["target_ratio_upper_n"] += sum(r > target_ratio_midpoint for r in target_ratios)
            views = set(stats["views"])
            if len(views) == 1:  # per-view loss is exact when the micro-batch is homogeneous (batch_size 1 per GPU)
                v = views.pop()
                running["view_loss"][v] = running["view_loss"].get(v, 0.0) + loss_val
                running["view_n"][v] = running["view_n"].get(v, 0) + 1
            for sample in batch["samples"]:
                task = sample.get("meta", {}).get("task", "unknown")
                running["task_n"][task] = running["task_n"].get(task, 0) + 1
            if accelerator.sync_gradients:
                step += 1
                if step % log_every == 0:
                    # Every rank must participate in reductions involving FSDP2
                    # parameters. Reducing dc_lam on rank 0 alone desynchronizes
                    # the next parameter all-gather and eventually times out.
                    unwrapped = accelerator.unwrap_model(model)
                    dc_params = {name: getattr(unwrapped.text_model, name) for name in DC_PARAMS
                                 if hasattr(unwrapped.text_model, name)}

                    values = [
                        running["loss"],
                        running["n"],
                        running["audio_tokens"],
                        running["audio_frames"],
                        running["video_tokens"],
                        running["video_raw_tokens"],
                        running["seq_len"],
                        running["target_ratio_sum"],
                        running["target_ratio_n"],
                        running["target_ratio_upper_n"],
                    ]
                    for view_name in dc_cfg.views.names:
                        values.extend(
                            [
                                running["view_loss"].get(view_name, 0.0),
                                running["view_n"].get(view_name, 0),
                            ]
                        )
                    values.extend(running["task_n"].get(task, 0) for task in task_names)
                    reduced = torch.tensor(values, dtype=torch.float64, device=accelerator.device)
                    if dist.is_initialized():
                        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
                    values = reduced.tolist()

                    dc_logs = {}
                    for name, lam in dc_params.items():
                        lam_f = lam.detach()
                        if hasattr(lam_f, "to_local"):
                            lam_f = lam_f.to_local()
                        lam_f = lam_f.float()
                        lam_sum_count = torch.tensor(
                            [lam_f.sum().item(), lam_f.numel()],
                            dtype=torch.float64,
                            device=accelerator.device,
                        )
                        # FSDP may assign an empty local shard when dc_lam has
                        # fewer elements than ranks. Zero is the neutral value
                        # for the global maximum of absolute values.
                        lam_max = (
                            lam_f.abs().max().to(dtype=torch.float64)
                            if lam_f.numel()
                            else torch.zeros((), dtype=torch.float64, device=accelerator.device)
                        )
                        if dist.is_initialized():
                            dist.all_reduce(lam_sum_count, op=dist.ReduceOp.SUM)
                            dist.all_reduce(lam_max, op=dist.ReduceOp.MAX)
                        short = name[len("dc_"):]
                        dc_logs[f"{short}/mean"] = (lam_sum_count[0] / lam_sum_count[1].clamp_min(1)).item()
                        dc_logs[f"{short}/absmax"] = lam_max.item()

                    if is_main:
                        (
                            loss_sum,
                            n,
                            audio_tokens,
                            audio_frames,
                            video_tokens,
                            video_raw_tokens,
                            seq_len,
                            target_sum,
                            target_n,
                            target_upper,
                        ) = values[:10]
                        logs = {
                            "loss": loss_sum / max(n, 1),
                            "lr": scheduler.get_last_lr()[0],
                            "compression_ratio": audio_frames / max(audio_tokens, 1),
                            "video_tokens": video_tokens / max(n, 1),
                            "video_compression_ratio": video_raw_tokens / max(video_tokens, 1),
                            "sequence_tokens": seq_len / max(n, 1),
                            "steps_per_sec": log_every / (time.time() - t0),
                            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
                        }
                        if target_n:
                            logs["target_ratio/mean"] = target_sum / target_n
                            logs["target_ratio/upper_half_frac"] = target_upper / target_n
                        view_counts = {}
                        offset = 10
                        for view_name in dc_cfg.views.names:
                            view_loss, view_n = values[offset : offset + 2]
                            offset += 2
                            view_counts[view_name] = view_n
                            if view_n:
                                logs[f"loss/{view_name}"] = view_loss / view_n
                        view_total = sum(view_counts.values())
                        if view_total:
                            for view_name in dc_cfg.views.names:
                                logs[f"view_frac/{view_name}"] = view_counts[view_name] / view_total
                        task_counts = values[offset : offset + len(task_names)]
                        task_total = sum(task_counts)
                        if task_total:
                            for task, count in zip(task_names, task_counts):
                                logs[f"task_frac/{task}"] = count / task_total
                        logs.update(dc_logs)
                        accelerator.log(logs, step=step)
                        print(
                            f"[step {step}/{total_steps}] "
                            + " ".join(f"{key}={value:.4g}" for key, value in logs.items()),
                            flush=True,
                        )
                    running = fresh()
                    t0 = time.time()
                if step % save_every == 0:
                    accelerator.save_state(os.path.join(cfg["output_dir"], f"state_step{step}"))
                if step >= total_steps:
                    done = True
                    break
        if done:
            break

    # ---- final export ---------------------------------------------------------------------------------------------
    accelerator.wait_for_everyone()
    if not tcfg.get("export_final", True):
        if is_main:
            print("training complete; final export disabled")
        accelerator.end_training()
        return
    unwrapped = accelerator.unwrap_model(model)
    state_dict = accelerator.get_state_dict(model)
    if is_main:
        out_dir = os.path.join(cfg["output_dir"], "final")
        os.makedirs(out_dir, exist_ok=True)
        dc_keys = {f"thinker.model.{name}": name for name in DC_PARAMS}
        thinker_sd = {k[len("thinker."):]: v for k, v in state_dict.items() if k.startswith("thinker.") and k not in dc_keys}
        unwrapped.thinker.save_pretrained(out_dir, state_dict=thinker_sd, safe_serialization=True)
        processor.save_pretrained(out_dir)
        dc_state = {"cfg": dc_cfg.to_dict(), "dc_lam": None}
        dc_state.update({name: state_dict[k].cpu() for k, name in dc_keys.items() if k in state_dict})
        torch.save(dc_state, os.path.join(out_dir, "dc_state.pt"))
        print(f"saved to {out_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
