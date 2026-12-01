"""Assemble a foundation checkpoint from joint, fast-only, and slow-only pretraining."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import torch

from .architecture import FoundationConfig, normalize_backbone_ablation


def merge_checkpoints(joint_path: Path, fast_path: Path, slow_path: Path) -> dict:
    paths = (joint_path, fast_path, slow_path)
    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    joint, fast, slow = checkpoints
    joint_config = joint["config"]
    modes = [normalize_backbone_ablation(item["config"].get("backbone_ablation", "none"))
             for item in checkpoints]
    common_mode = set() if modes[0] == "none" else set(modes[0].split("+"))
    variants = {"no-fast", "no-slow", "uniform-router"}
    if (common_mode & variants or set(modes[1].split("+")) != common_mode | {"no-slow"}
            or set(modes[2].split("+")) != common_mode | {"no-fast"}):
        raise ValueError("Expected joint, fast-only (no-slow), and slow-only (no-fast) checkpoints")
    if any("shared_router" in item["config"] for item in checkpoints):
        raise ValueError("Provide the original pretraining checkpoints before source calibration")
    for key in ("epoch", "step"):
        if key not in joint or any(item.get(key) != joint[key] for item in (fast, slow)):
            raise ValueError(f"Pretraining checkpoints disagree on {key}")
    for name in FoundationConfig.__annotations__.keys() - {"backbone_ablation"}:
        if any(item["config"].get(name) != joint_config.get(name) for item in (fast, slow)):
            raise ValueError(f"Incompatible foundation configuration for {name}")

    merged = {}
    for name, value in joint["model"].items():
        if ".router." in name:
            merged[name] = value
            continue
        sources = (fast,) if ".fast." in name else (slow,) if ".slow." in name else (slow, fast)
        if len(sources) == 2 and not value.is_floating_point():
            merged[name] = value
            continue
        tensors = [item["model"].get(name) for item in sources]
        if any(t is None or t.shape != value.shape or t.dtype != value.dtype for t in tensors):
            raise ValueError(f"Incompatible tensor {name}")
        merged[name] = tensors[0] if len(tensors) == 1 else torch.lerp(tensors[0], tensors[1], 0.5)

    config = {**joint_config, "expert_initialization": {
        label: {"path": str(path)} for label, path in zip(("baseline", "no-slow", "no-fast"), paths, strict=True)
    }}
    return {"model": merged, "config": config, "epoch": joint["epoch"], "step": joint["step"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--fast-only", type=Path, required=True)
    parser.add_argument("--slow-only", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    result = merge_checkpoints(args.joint, args.fast_only, args.slow_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "checkpoint.pt"
        torch.save(result, staged)
        args.output.hardlink_to(staged)
    print(args.output)


if __name__ == "__main__":
    main()
