"""Score a held-out partition and write per-patch and per-patient results."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import load_patches
from .model import MambaCAD
from .protocol import partition, patch_path
from .scoring import radial_maps, score_case, top5_mean


def evaluate(args):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = saved.get("metadata", {})
    if metadata.get("cohort", "asoca") != "asoca" or metadata.get("variant", "corospiral") != "corospiral":
        raise ValueError("Expected an ASOCA CoroSpiral checkpoint")
    saved_fold = metadata.get("fold", saved.get("job", {}).get("fold"))
    if args.fold is not None and saved_fold is not None and args.fold != saved_fold:
        raise ValueError("--fold conflicts with the checkpoint")
    fold = args.fold if args.fold is not None else (1 if saved_fold is None else saved_fold)
    split, labels = partition(fold)
    model = MambaCAD()
    if "model_state_dict" in saved:
        weights = saved["model_state_dict"]
    else:
        weights = saved.get("model", saved)
    model.load_state_dict(weights, strict=True)
    model.to(args.device).eval()
    maps = radial_maps(args.device)
    target = args.output
    if target.exists():
        raise FileExistsError(f"Evaluation output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        patients = []
        with (stage / "patches.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "label", "patch", "center_sse", "periphery_mse", "ratio"])
            for case in split["test"]:
                volume = load_patches(patch_path(args.data, case))
                patches = score_case(model, volume, args.device, maps)
                writer.writerows([case, labels[case], i, *p] for i, p in enumerate(patches))
                score = top5_mean([ratio for _, _, ratio in patches])
                patients.append(dict(case=case, label=labels[case], patches=len(patches), peripheral_normalized_top5=score))
        with (stage / "patients.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(patients[0]))
            writer.writeheader()
            writer.writerows(patients)
        y = [row["label"] for row in patients]
        scores = [row["peripheral_normalized_top5"] for row in patients]
        metrics = {"auroc": float(roc_auc_score(y, scores)), "ap": float(average_precision_score(y, scores))}
        result = dict(cohort="asoca", variant="corospiral", fold=fold, partition="test",
                      seed=metadata.get("seed", saved.get("job", {}).get("seed")),
                      epoch=saved.get("epoch"), patients=len(y), metrics={"peripheral_normalized_top5": metrics})
        (stage / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stage.rename(target)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this checkpoint and partition")
    parser.add_argument("--fold", type=int, choices=range(1, 5), help="Defaults to the fold stored in the checkpoint")
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
