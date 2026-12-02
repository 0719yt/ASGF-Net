"""Paired data, cross-entropy training, and image-pair metrics for ASGF-Net."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

CLASSES = ["Normal", "dryAMD", "PCV", "wetAMD"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def abs_image_path(data_root: str, csv_value: str) -> Path:
    raw = str(csv_value).strip().replace("\\", "/")
    pp = Path(raw)
    if pp.is_absolute():
        return pp
    if raw.startswith("./"):
        raw = raw[2:]
    return Path(data_root) / raw


def build_transforms(img_size: int = 224):
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    face_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=.10, contrast=.10, saturation=.05, hue=.02),
        transforms.ToTensor(), norm,
    ])
    oct_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=.05, contrast=.10),
        transforms.ToTensor(), norm,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])
    return (face_train, oct_train), (eval_transform, eval_transform)


class PairedEyes(Dataset):
    def __init__(self, csv_file, data_root, face_transform, oct_transform):
        self.csv_file = str(Path(csv_file).resolve())
        self.df = pd.read_csv(csv_file, dtype={"eye_id":str, "patient_id":str})
        required = {"fundus_path", "oct_path", "label", "eye_id", "patient_id"}
        missing = required.difference(self.df.columns)
        if missing:
            raise ValueError(f"{csv_file} missing columns: {sorted(missing)}")
        if self.df.empty:
            raise ValueError(f"{csv_file} has no image pairs")
        if any(self.df[column].fillna("").astype(str).str.strip().eq("").any()
               for column in required):
            raise ValueError(f"{csv_file} contains empty key/path/label fields")
        self.df["eye_id"] = self.df["eye_id"].astype(str).str.strip()
        self.df["patient_id"] = self.df["patient_id"].astype(str).str.strip()
        labels = pd.to_numeric(self.df["label"], errors="coerce")
        if not labels.isin(range(len(CLASSES))).all():
            raise ValueError(f"{csv_file} has labels outside 0..{len(CLASSES)-1}")
        self.df["label"] = labels.astype(int)
        if (self.df.groupby("eye_id")["label"].nunique() > 1).any():
            raise ValueError(f"{csv_file} eye_id has inconsistent labels")
        if (self.df.groupby("eye_id")["patient_id"].nunique() > 1).any():
            raise ValueError(f"{csv_file} eye_id has inconsistent patient_id")
        if self.df.duplicated().any():
            raise ValueError(f"{csv_file} contains identical duplicate CSV rows")
        self.face_files = [abs_image_path(data_root, v) for v in self.df["fundus_path"]]
        self.oct_files = [abs_image_path(data_root, v) for v in self.df["oct_path"]]
        self.face_transform = face_transform
        self.oct_transform = oct_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # with-context ensures image handles are closed, including with multi-worker DataLoader
        with Image.open(self.face_files[idx]) as face_img:
            face = self.face_transform(face_img.convert("RGB"))
        with Image.open(self.oct_files[idx]) as oct_img:
            oct_tensor = self.oct_transform(oct_img.convert("RGB"))
        row = self.df.iloc[idx]
        return face, oct_tensor, int(row.label)


def validate_train_test(train, test):
    for field in ("patient_id", "eye_id"):
        if set(train.df[field]) & set(test.df[field]):
            raise ValueError(f"Training and test CSVs share {field} values.")
    train_paths = {path.resolve() for path in train.face_files + train.oct_files}
    test_paths = {path.resolve() for path in test.face_files + test.oct_files}
    if train_paths & test_paths:
        raise ValueError("Training and test CSVs reference some of the same image files.")
    all_paths = train_paths | test_paths
    missing = sorted(path for path in all_paths if not path.is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files missing. First missing file: {missing[0]}")
    return len(all_paths)


def eye_class_sampler(ds: PairedEyes, seed: int):
    df = ds.df
    per_eye = df.groupby("eye_id").size().to_dict()
    eye_labels = df.drop_duplicates("eye_id")["label"].value_counts().to_dict()
    weights = [1.0/(eye_labels[int(r.label)] * per_eye[str(r.eye_id)])
               for r in df.itertuples(index=False)]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double),
                                 num_samples=len(ds), replacement=True,
                                 generator=generator)


def split_parameters(model, prefixes):
    prefix_tuple = tuple(x+"." for x in prefixes)
    base, head = [], []
    for name, param in model.named_parameters():
        (base if name.startswith(prefix_tuple) else head).append(param)
    if not base or not head:
        raise RuntimeError("Backbone/head split failed. Please check model module names.")
    return base, head


def configure_optimizer(model, args):
    backbone, head = split_parameters(model, ("face_encoder.encoder", "ct_encoder.encoder"))
    return torch.optim.AdamW([
        {"params": backbone, "lr": args.backbone_lr},
        {"params": head, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)


def ce_loss(logits, target, smoothing=0.05):
    return F.cross_entropy(logits, target, label_smoothing=smoothing)


def metric_report(probabilities, labels):
    labels = np.asarray(labels, dtype=int)
    predictions = probabilities.argmax(axis=1)
    class_indices = list(range(len(CLASSES)))
    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    per_class = []
    for index, name in enumerate(CLASSES):
        tp = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        fn = support - tp
        fp = int(matrix[:, index].sum()) - tp
        tn = int(matrix.sum()) - tp - fn - fp
        recall = tp / support if support else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        auc = float(roc_auc_score(labels == index, probabilities[:, index])) if support and tn + fp else None
        per_class.append({
            "class": name, "support_pairs": support, "precision": precision,
            "sensitivity": recall, "specificity": specificity, "F1_PR": f1, "AUC": auc,
        })
    macro_auc = None
    if all(row["AUC"] is not None for row in per_class):
        macro_auc = float(roc_auc_score(
            labels, probabilities, multi_class="ovr", average="macro", labels=class_indices,
        ))
    kappa = None
    if np.any(labels != labels[0]) or np.any(predictions != labels[0]):
        kappa = float(cohen_kappa_score(labels, predictions))
    scores = {
        "n_pairs": len(labels),
        "Accuracy": float(accuracy_score(labels, predictions)),
        "MacroF1_PR": float(f1_score(labels, predictions, labels=class_indices, average="macro", zero_division=0)),
        "MacroAUC": macro_auc,
        "MacroPrecision": float(np.mean([row["precision"] for row in per_class])),
        "MacroSpecificity": float(np.mean([row["specificity"] for row in per_class])),
        "Kappa": kappa,
    }
    return scores, per_class, matrix


def train_epoch(model, loader, optimizer, device, args):
    model.train()
    total_loss, total_correct, total_pairs = 0.0, 0, 0
    for cfp, oct_image, labels in loader:
        cfp = cfp.to(device, non_blocking=True)
        oct_image = oct_image.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(cfp, oct_image)
        loss = ce_loss(logits, labels, args.label_smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (param for param in model.parameters() if param.requires_grad), args.grad_clip,
        )
        optimizer.step()
        total_loss += loss.item() * len(labels)
        total_correct += int((logits.detach().argmax(dim=1) == labels).sum().item())
        total_pairs += len(labels)
    return total_loss / total_pairs, total_correct / total_pairs


def get_device(args):
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=\"cuda\" selected, but CUDA is not available")
    return torch.device("cuda" if ((args.device=="auto" and torch.cuda.is_available())
                                   or args.device=="cuda") else "cpu")
