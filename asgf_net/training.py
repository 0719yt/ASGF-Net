"""Train ASGF-Net and the ablations reported in the paper."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import network, protocol
from .models_E5_ablation import ABLATIONS, CORE_CONFIGS, PAPER_CONFIGS, CORE_ALIASES, E5Ablation, ablation_settings

PAPER_FOLD = 5
CODE_FILES = (
    "network.py", "models_E5_ablation.py", "protocol.py", "training.py",
    "utils/model_utils_unified.py",
)


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1<<19),b''):
            h.update(buf)
    return h.hexdigest()


def verify_split_lock(split_dir):
    """Verify the fixed paper split before loading it."""
    split_dir = Path(split_dir)
    lock_file = split_dir / "split_lock_sha256.json"
    if not lock_file.is_file():
        raise FileNotFoundError(f"Missing split lock manifest: {lock_file}")
    checksums = json.loads(lock_file.read_text(encoding="utf-8"))["files"]
    names = ("train.csv", "test.csv")
    legacy_names = tuple(f"fold_{PAPER_FOLD}_{part}.csv" for part in ("train", "test"))
    if set(legacy_names).issubset(checksums) and not set(names).issubset(checksums):
        names = legacy_names
    missing = set(names).difference(checksums)
    if missing:
        raise ValueError(f"{lock_file} is missing checksums for {sorted(missing)}")
    for name, expected in checksums.items():
        file = split_dir / name
        if not file.is_file():
            raise FileNotFoundError(f"Locked split file missing: {file}")
        actual = sha256_file(file)
        if actual.lower() != expected.lower():
            raise ValueError(f"SHA-256 mismatch for locked split file {file}. Restore the archived CSV.")
    print(f"[SPLIT LOCK PASS] SHA-256 verified {len(checksums)} files")
    train_name, test_name = names
    return split_dir / train_name, split_dir / test_name


def update_train_loss_stop_state(epoch, train_loss, state, args):
    """Pure, deterministic stopper; never references held-out test metrics.

    Save lowest trailing-window mean of training loss (even for small improvements),
    but reset patience only for a meaningful min_delta improvement.
    """
    state['window'].append(float(train_loss))
    if len(state['window'])>args.loss_smooth_window:
        state['window'].pop(0)
    if len(state['window'])<args.loss_smooth_window:
        return None,False,False
    smoothed=sum(state['window'])/len(state['window'])
    improved_checkpoint=smoothed < state['best_smoothed_loss']
    if improved_checkpoint:
        state['best_smoothed_loss']=smoothed
        state['best_epoch']=epoch
    if epoch < args.min_epochs:
        state['reference_loss']=min(state['reference_loss'],smoothed)
        state['bad_epochs']=0
    elif smoothed < state['reference_loss'] - args.min_delta:
        state['reference_loss']=smoothed
        state['bad_epochs']=0
    else:
        state['bad_epochs']+=1
    should_stop=epoch>=args.min_epochs and state['bad_epochs']>=args.loss_patience
    return smoothed,improved_checkpoint,should_stop


def selected_models(value):
    value = value.strip().upper()
    if value in ("DEFAULT", "ASGF-NET"):
        return ["CORE_FULL"]
    if value == "ALL":
        return list(CORE_CONFIGS)
    if value == "PAPER":
        return list(PAPER_CONFIGS)
    names = [name.strip() for name in value.split(",")]
    if any(name not in ABLATIONS and name not in CORE_ALIASES for name in names):
        raise ValueError("Unknown model configuration. Use --list-models for available names.")
    if len(names) != len(set(names)):
        raise ValueError("Model names must be unique.")
    return names


def load_split(args):
    if args.split_dir is None:
        train_csv, test_csv = args.train_csv, args.test_csv
    else:
        train_csv, test_csv = verify_split_lock(args.split_dir)
    train_transforms, test_transforms = protocol.build_transforms(args.img_size)
    train = protocol.PairedEyes(train_csv, args.data_root, *train_transforms)
    test = protocol.PairedEyes(test_csv, args.data_root, *test_transforms)
    images = protocol.validate_train_test(train, test)
    if args.split_dir is not None:
        split_counts = (len(train), len(test), train.df.patient_id.nunique(), test.df.patient_id.nunique())
        if split_counts != (975, 245, 484, 121):
            raise ValueError("The locked split does not match the paper's pair and patient counts.")
    print(f"[DATA] {len(train)} training pairs, {len(test)} test pairs, {images} image files")
    return train, test


@torch.no_grad()
def evaluate(model, loader, device, args, out, name, seed):
    model.eval()
    scores_by_batch, labels_by_batch = [], []
    total_loss = 0.0
    for cfp, oct_image, labels in loader:
        labels_by_batch.append(labels.numpy())
        labels = labels.to(device, non_blocking=True)
        logits = model(cfp.to(device, non_blocking=True), oct_image.to(device, non_blocking=True))
        loss = protocol.ce_loss(logits, labels, args.label_smoothing)
        total_loss += loss.item() * len(labels)
        scores_by_batch.append(logits.float().softmax(dim=1).cpu().numpy())
    probabilities = np.concatenate(scores_by_batch)
    labels = np.concatenate(labels_by_batch)
    scores, per_class, matrix = protocol.metric_report(probabilities, labels)

    pairs = loader.dataset.df[["patient_id", "eye_id", "label"]].copy()
    pairs["pred"] = probabilities.argmax(axis=1)
    for index, name_of_class in enumerate(protocol.CLASSES):
        pairs[f"prob_{name_of_class}"] = probabilities[:, index]
    pairs.to_csv(out / "test_pair_predictions.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "per_class_pair.csv", index=False)
    pd.DataFrame(matrix, index=protocol.CLASSES, columns=protocol.CLASSES).to_csv(out / "confusion_matrix_pair.csv")
    auc = scores["MacroAUC"]
    pd.DataFrame([{
        "model": name, "fold": PAPER_FOLD if args.split_dir is not None else 1,
        "seed": seed, "level": "pair",
        "Accuracy_percent": 100 * scores["Accuracy"],
        "MacroF1_percent": 100 * scores["MacroF1_PR"],
        "MacroAUC_percent": 100 * auc if auc is not None else None,
        "MacroPrecision_percent": 100 * scores["MacroPrecision"],
        "MacroSpecificity_percent": 100 * scores["MacroSpecificity"],
        "Kappa": scores["Kappa"],
    }]).to_csv(out / "paper_metrics.csv", index=False)
    return {"pair": scores, "test_loss_pair": total_loss / len(labels)}


def train_model(args, name, seed, train, test, device, provenance):
    config = asdict(ablation_settings(name))
    fold = PAPER_FOLD if args.split_dir is not None else 1
    split = f"fold_{fold}" if args.split_dir is not None else "split"
    out = args.save_dir / name / f"seed_{seed}" / split
    run_config = {key: value for key, value in vars(args).items()
                  if key not in {"save_dir", "check_only", "models", "seeds"}}
    run_info = {
        "model": name, "fold": fold, "train_seed": seed,
        "ablation_settings": config, "protocol_config": run_config, "code_provenance": provenance,
    }
    fingerprint = hashlib.sha256(json.dumps(run_info, sort_keys=True, default=str).encode()).hexdigest()
    result_file = out / "result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result.get("fingerprint") != fingerprint:
            raise RuntimeError(f"A run with different code or configuration exists at {out}. Use a new --save-dir.")
        print(f"[SKIP completed] {name}, seed={seed}")
        return
    if out.exists():
        raise RuntimeError(f"An incomplete run exists at {out}. Use a new --save-dir.")

    protocol.seed_everything(seed)
    model = E5Ablation(name, pretrained=args.pretrained).to(device)
    optimizer = protocol.configure_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.lr_milestones, gamma=args.lr_gamma,
    )
    loader_options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(
        train, batch_size=args.batch_size, sampler=protocol.eye_class_sampler(train, seed), **loader_options,
    )
    test_loader = DataLoader(test, batch_size=1, shuffle=False, **loader_options)
    out.mkdir(parents=True)
    state = {
        "window": [], "best_smoothed_loss": float("inf"), "best_epoch": None,
        "reference_loss": float("inf"), "bad_epochs": 0,
    }
    history = []
    best_state = None
    for epoch in range(1, args.max_epochs + 1):
        loss, accuracy = protocol.train_epoch(model, train_loader, optimizer, device, args)
        smoothed, improved, stop = update_train_loss_stop_state(epoch, loss, state, args)
        if improved:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append({
            "epoch": epoch, "train_loss": loss, "train_accuracy_pair": accuracy,
            "lr": "/".join(f'{group["lr"]:.7g}' for group in optimizer.param_groups),
            "train_loss_smooth": smoothed, "loss_non_improve_epochs": state["bad_epochs"],
            "is_best_trainloss_checkpoint": improved,
        })
        print(f"[{name} seed={seed}] epoch={epoch}/{args.max_epochs} train_loss={loss:.4f}", flush=True)
        scheduler.step()
        if stop:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint was selected. Check the training losses.")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    torch.save(best_state, out / "best_trainloss_model.pth")
    model.load_state_dict(best_state)
    scores = evaluate(model, test_loader, device, args, out, name, seed)
    result = {
        **run_info, "fingerprint": fingerprint, "epochs_trained": len(history),
        "best_epoch_trainloss": state["best_epoch"], "best_smoothed_train_loss": state["best_smoothed_loss"],
        "train_pairs": len(train), "test_pairs": len(test), "scores": scores,
    }
    pending_result = out / "result.json.tmp"
    pending_result.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    pending_result.replace(result_file)
    print(f"[RESULT] {out / 'paper_metrics.csv'}", flush=True)


def main(args):
    models = selected_models(args.models)
    train, test = load_split(args)
    if args.check_only:
        print("[CHECK ONLY] Split and image checks passed")
        return
    device = protocol.get_device(args)
    code_dir = Path(__file__).resolve().parent
    provenance = {
        "files_sha256": {name: sha256_file(code_dir / name) for name in CODE_FILES},
        "train_csv_sha256": sha256_file(train.csv_file),
        "test_csv_sha256": sha256_file(test.csv_file),
        "torch_version": str(torch.__version__),
        "entmax_backend": "entmax_package" if network.external_entmax_bisect is not None else "fallback",
    }
    for name in models:
        seeds = args.seeds or [123 if name == "CORE_GATE" else 242]
        for seed in seeds:
            train_model(args, name, seed, train, test, device, provenance)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="CORE_FULL",
                        help="A model or comma-separated list. ALL runs the eight core rows. PAPER runs every ablation.")
    parser.add_argument("--data-root", default=os.environ.get("MMC_AMD_DATA_ROOT", "."),
                        help="Base directory for relative image paths.")
    parser.add_argument("--train-csv", type=Path, help="CSV for training on a custom patient-level split.")
    parser.add_argument("--test-csv", type=Path, help="CSV for the paired held-out patients.")
    parser.add_argument("--split-dir", type=Path, help="Directory containing the locked paper split.")
    parser.add_argument("--folds-dir", dest="split_dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--folds", type=int, choices=(PAPER_FOLD,), help=argparse.SUPPRESS)
    parser.add_argument("--save-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Defaults to 242, or 123 for CORE_GATE.")
    parser.add_argument("--epochs", type=int, default=200, dest="max_epochs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained",
                        help="Initialize both encoders without ImageNet weights.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if args.list_models:
        for name in PAPER_CONFIGS:
            alias = CORE_ALIASES.get(name)
            print(f"{name} ({alias})" if alias else name)
        return
    if args.split_dir is None and (args.train_csv is None or args.test_csv is None):
        parser.error("Provide --split-dir or both --train-csv and --test-csv.")
    if args.split_dir is not None and (args.train_csv is not None or args.test_csv is not None):
        parser.error("Use either --split-dir or the two CSV arguments.")
    if args.folds is not None and args.split_dir is None:
        parser.error("--folds requires --split-dir.")
    if args.max_epochs < 1 or args.num_workers < 0:
        parser.error("--epochs must be positive and --num-workers must be nonnegative.")
    if args.seeds and (min(args.seeds) < 0 or max(args.seeds) > 2**32 - 1 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds must be unique integers from 0 to 2**32 - 1.")
    try:
        selected_models(args.models)
    except ValueError as error:
        parser.error(str(error))
    args.img_size = 224
    args.batch_size = 8
    args.backbone_lr = 1e-5
    args.head_lr = 1e-4
    args.weight_decay = 2e-4
    args.label_smoothing = 0.05
    args.grad_clip = 5.0
    args.lr_milestones = [epoch for epoch in (20, 30) if epoch <= args.max_epochs]
    args.lr_gamma = 0.5
    args.min_epochs = min(35, args.max_epochs)
    args.loss_smooth_window = min(5, args.max_epochs)
    args.loss_patience = 10
    args.min_delta = 0.003
    main(args)
