"""Train on the normal subjects in a fixed study partition."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .data import load_patches
from .model import initialized_model
from .protocol import SEEDS, TRAINING, partition, patch_path


def atomic_save(payload, target):
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        torch.save(payload, name)
        name.replace(target)
    finally:
        name.unlink(missing_ok=True)


def train_batch(model, x):
    recon, attention = model(x)
    mse = (recon - x).square().mean()
    entropy = -(attention * attention.clamp_min(1e-12).log()).sum(-1).mean()
    loss = mse + TRAINING["entropy_weight"] * entropy
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    return mse.detach()


def train(args, directory):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requires a visible NVIDIA GPU")
    split, _ = partition(args.fold)
    seed = 200000 + 1000 * args.fold + args.seed
    model = initialized_model(seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING["learning_rate"],
                                 weight_decay=TRAINING["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAINING["epochs"], eta_min=TRAINING["min_learning_rate"])
    generator = torch.Generator().manual_seed(seed + TRAINING["shuffle_seed_offset"])
    tensors = []
    digest = hashlib.sha256()
    for case in split["train"]:
        patches = load_patches(patch_path(args.data, case))
        digest.update(case.encode())
        digest.update(memoryview(patches.numpy()).cast("B"))
        tensors.append(patches)
    training = torch.cat(tensors)
    del tensors, patches
    if device.type == "cuda":
        training = training.pin_memory()
    metadata = dict(cohort="asoca", fold=args.fold, seed=args.seed, variant="corospiral",
                    train_sha256=digest.hexdigest(), training=TRAINING)
    saved = directory / "last.pt"
    final = directory / "model.pt"
    start = 0
    if saved.exists():
        if not args.resume:
            raise FileExistsError(f"{saved} already exists. Use --resume or a different --runs directory")
        state = torch.load(saved, map_location="cpu", weights_only=True)
        previous = state["metadata"].copy()
        previous["training"] = {key: previous["training"].get(key) for key in TRAINING}
        if previous != metadata:
            raise ValueError("Training data or configuration differs from the saved run")
        start = state["epoch"]
        if start > args.epochs:
            raise ValueError("The checkpoint is later than the requested epoch")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["order_rng"])
        del state
    elif args.resume:
        raise FileNotFoundError(saved)
    elif final.exists():
        raise FileExistsError(final)
    for epoch in range(start + 1, args.epochs + 1):
        order = torch.randperm(len(training), generator=generator).tolist()
        model.train()
        total = 0.0
        batch_size = TRAINING["batch_size"]
        for first in range(0, len(order), batch_size):
            x = training[order[first:first + batch_size]].to(device)
            optimizer.zero_grad(set_to_none=True)
            mse = train_batch(model, x)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING["clip_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            total += mse.item() * len(x)
        scheduler.step()
        atomic_save(dict(metadata=metadata, epoch=epoch, model_state_dict=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         order_rng=generator.get_state()), saved)
        print(f"Epoch {epoch:3d}  MSE {total / len(training):.8f}", flush=True)
    atomic_save(dict(metadata=metadata, epoch=args.epochs, model_state_dict=model.state_dict()), final)
    print(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--fold", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--epochs", type=int, default=TRAINING["epochs"], help="Stop after this epoch of the study schedule")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.epochs <= TRAINING["epochs"]:
        parser.error(f"--epochs must be between 1 and {TRAINING['epochs']}")
    directory = args.runs / "asoca" / "corospiral" / f"fold{args.fold}_seed{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another training process is writing to {directory}")
        train(args, directory)


if __name__ == "__main__":
    main()
