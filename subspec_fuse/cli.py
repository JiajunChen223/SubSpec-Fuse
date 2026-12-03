"""Command-line entry points for inference, training, and scoring."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import TASKS, build_model, reconstruct, simulated_observation
from ._core.metrics import scene_scores


def read(path):
    return torch.from_numpy(np.asarray(np.load(path, allow_pickle=False), dtype=np.float32))


def save_checkpoint(output, model, updates):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    torch.save({"weights": model.state_dict(), "updates": updates}, temporary)
    temporary.replace(output)


def train(args):
    # One patch per update, interleaved PAN/RGB/MSI, with the residual stage enabled after the switch.
    if not 0 < args.updates <= 10000 or not 0 <= args.stage_switch < args.updates:
        raise ValueError("Expect 1–10000 updates and 0 ≤ stage switch < updates.")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(args.seed)
    cube = np.load(args.train_cube, mmap_mode="r", allow_pickle=False)
    rgb = read(args.rgb_response).to(args.device)
    patch = args.patch
    if (cube.ndim != 3 or min(cube.shape[:2]) < patch or patch < 8 or patch % 4
            or rgb.shape != (cube.shape[-1], 3) or not torch.isfinite(rgb).all()):
        raise ValueError("Expected a normalized HWC training cube, aligned patch size and a [bands, 3] response.")
    indices = np.load(args.positions, allow_pickle=False) if args.positions else None
    if indices is not None and (
        indices.ndim != 2 or indices.shape[1] != 2 or not len(indices)
        or not np.issubdtype(indices.dtype, np.integer) or (indices < 0).any()
        or (indices % 4).any() or (indices + patch > np.array(cube.shape[:2])).any()
    ):
        raise ValueError("Patch positions must be integer [y, x] coordinates on the aligned grid.")
    model = build_model(device=args.device)
    counts = Counter()
    # The release accepts a single cropped training region and optional archived patch grid.
    for step in range(args.updates):
        if step == 0 or step == args.stage_switch:
            model.set_residual_stage(step >= args.stage_switch)
            optimizer = torch.optim.Adam(
                (x for x in model.parameters() if x.requires_grad), lr=2e-4, betas=(.9, .999))
        offset = step if step < args.stage_switch else step - args.stage_switch
        optimizer.param_groups[0]["lr"] = 1e-6 + (2e-4 - 1e-6) * (
            1 + math.cos(math.pi * offset / 10000)) / 2
        task = TASKS[step % len(TASKS)]
        rng.integers(1)  # Retain the scene-selection call in the registered stream.
        if indices is None:
            y, x = (int(rng.integers((n - patch) // 4 + 1)) * 4 for n in cube.shape[:2])
        else:
            y, x = indices[rng.integers(len(indices))]
        arr = np.array(cube[y:y+patch, x:x+patch].transpose(2, 0, 1), dtype=np.float32, order="C")
        truth = torch.from_numpy(arr).to(args.device)
        if not torch.isfinite(truth).all():
            raise ValueError("Training patch contains nonfinite values.")
        jitter = float(rng.uniform(-.025, .025)) if task != "rgb" else 0.
        obs = simulated_observation(truth, task, rgb, jitter=jitter)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.l1_loss(obs.reconcile(model(obs)), truth)
        loss.backward()
        if not torch.isfinite(loss) or any(
            x.grad is not None and not torch.isfinite(x.grad).all() for x in model.parameters()
        ):
            raise FloatingPointError(f"Nonfinite update at step {step+1}.")
        optimizer.step()
        counts[task] += 1
        if step == 0 or (step+1) % 100 == 0 or step+1 == args.updates:
            print(f"{step + 1}/{args.updates} {task} loss={loss.item():.6g}", flush=True)
    save_checkpoint(args.output, model, dict(counts))


def main():
    parser = argparse.ArgumentParser(prog="subspec-fuse")
    sub = parser.add_subparsers(dest="action", required=True)
    infer = sub.add_parser("infer", help="Fuse LR-HSI and a registered HR guide.")
    for key in ("low", "guide", "response", "checkpoint", "output"):
        infer.add_argument(f"--{key}", type=Path, required=True)
    infer.add_argument("--device", default="cpu")
    fit = sub.add_parser("train", help="Train from one normalized training region.")
    for key in ("train-cube", "rgb-response", "output"):
        fit.add_argument(f"--{key}", type=Path, required=True)
    fit.add_argument("--positions", type=Path)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--updates", type=int, default=5000)
    fit.add_argument("--stage-switch", type=int, default=2000)
    fit.add_argument("--patch", type=int, default=64)
    fit.add_argument("--seed", type=int, default=0)
    score = sub.add_parser("score", help="Score equal-shaped CHW prediction and reference.")
    score.add_argument("--reference", type=Path, required=True)
    score.add_argument("--prediction", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        train(args)
    elif args.action == "infer":
        model = build_model(args.checkpoint, device=args.device)
        result = reconstruct(model, *(read(x) for x in (args.low, args.guide, args.response)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as handle:
            np.save(handle, result.numpy(), allow_pickle=False)
    else:
        ref, pred = (read(x).permute(1, 2, 0).numpy() for x in (args.reference, args.prediction))
        if ref.shape != pred.shape or min(ref.shape[:2]) < 11 or not all(
            np.isfinite(a).all() for a in (ref, pred)
        ):
            raise ValueError("Expected finite CHW cubes of the same size and at least 11×11 pixels.")
        print(json.dumps(scene_scores(ref, pred, 4, None)["metrics"], indent=2))


if __name__ == "__main__":
    main()
