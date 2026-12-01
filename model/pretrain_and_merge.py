"""Train and assemble the three FS-PHM pretraining variants in one command."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .architecture import normalize_backbone_ablation
from .merge_pretrained_branches import merge_checkpoints
from .train_pretrain import build_parser, train


def main() -> None:
    parser = build_parser()
    parser.description = "Pretrain the joint, fast-only, and slow-only models, then merge their weights"
    parser.set_defaults(
        datasets=["JNU", "PU", "IMS", "PHM2012"],
        exclude_dataset=["CWRU", "UO", "XJTU-SY"],
        sampling="task-dataset-balanced",
        backbone_ablation="no-order",
        epochs=20,
        stop_after_epoch=2,
        batch_size=512,
        workers=16,
        output="runs/fs_phm_pretrain",
    )
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Run pretrain_and_merge with python in a single process")
    if args.prepare_only or args.resume:
        parser.error("Use model.train_pretrain for --prepare-only or --resume")
    if not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error("--stop-after-epoch must be between 1 and --epochs")
    common = [] if args.backbone_ablation == "none" else args.backbone_ablation.split("+")
    if set(common) & {"no-fast", "no-slow", "uniform-router"}:
        parser.error("--backbone-ablation must retain both branches and the learned router")

    output = Path(args.output)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}")

    fast = output / "fast_only.pt"
    slow = output / "slow_only.pt"
    merged = output / "merged.pt"
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory)
        joint = scratch / "joint.pt"
        for name, ablation, checkpoint in (
            ("joint", args.backbone_ablation, joint),
            ("fast_only", normalize_backbone_ablation("+".join([*common, "no-slow"])), fast),
            ("slow_only", normalize_backbone_ablation("+".join([*common, "no-fast"])), slow),
        ):
            stage = argparse.Namespace(**vars(args))
            stage.output = str(output / name)
            stage.backbone_ablation = ablation
            print(f"Pretraining {name} ({ablation})", flush=True)
            staged = scratch / "stage.pt"
            train(stage, weights_output=staged)
            staged.replace(checkpoint)

        result = merge_checkpoints(joint, fast, slow)
        result["config"]["expert_initialization"]["baseline"] = {
            "training_config": str(output / "joint" / "config.json"),
        }
        staged = scratch / "merged.pt"
        torch.save(result, staged)
        staged.replace(merged)

    for checkpoint in (fast, slow, merged):
        print(checkpoint)


if __name__ == "__main__":
    main()
