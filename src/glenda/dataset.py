"""Read-only image datasets restricted to a selected development fold."""
from __future__ import annotations

import csv
import hashlib
import inspect
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def inference_contract():
    """Versioned description of the image and score semantics for new checkpoints."""
    source = inspect.getsource(preprocessing).replace("\r\n", "\n").encode("utf-8")
    return {"version": 2, "transform_source_sha256": hashlib.sha256(source).hexdigest(),
            "color": "RGB", "orientation": "no_exif_transpose",
            "resize": [224, 224], "interpolation": "bilinear", "value_scale": "0_to_1",
            "mean": list(MEAN), "std": list(STD), "negative_label": 0, "positive_label": 1,
            "score": "uncalibrated_sigmoid", "threshold_space": "sigmoid"}


def preprocessing(training: bool):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return transforms.Compose(steps)


class DevelopmentDataset(Dataset):
    """Expose a development fold or, for final fitting, all development rows."""

    def __init__(self, root: Path, manifest: Path, fold: int | None, training: bool, balance_mode: str = "none", inventory: Path | None = None):
        if fold is None and not training:
            raise ValueError("All-development data is only available for fitting")
        if fold is not None and fold not in range(5):
            raise ValueError("Fold must be between 0 and 4")
        self.root = root.resolve()
        self.transform = preprocessing(training)
        if balance_mode not in {"none", "augmented", "shared_augmentation", "shared_source_balanced"}:
            raise ValueError("Unknown balance mode")
        if balance_mode != "none" and not training:
            raise ValueError("Balancing is only allowed on training data")
        self.positive_transform = None
        self.shared_transform = None
        if balance_mode != "none":
            if inventory is None:
                raise ValueError("Augmented balancing requires the verified inventory")
            if balance_mode == "augmented":
                self.positive_transform = transforms.Compose([
                    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(10), transforms.RandomGrayscale(p=0.1),
                    transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.6))], p=0.1),
                    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
            else:
                # Expanded rotation retains the full input canvas geometrically;
                # the final resize and interpolation can still alter small detail.
                self.shared_transform = transforms.Compose([
                    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(10, expand=True), transforms.Resize((224, 224)),
                    transforms.RandomGrayscale(p=0.1),
                    transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.6))], p=0.1),
                    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        with manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        seen_paths, group_assignments = set(), {}
        for row in rows:
            if row["path"] in seen_paths:
                raise ValueError("Duplicate path in manifest")
            seen_paths.add(row["path"])
            if row["partition"] not in {"development", "test"} or not row["group"]:
                raise ValueError("Invalid partition or group")
            fold_value = row["cv_fold"]
            if row["partition"] == "development" and fold_value not in {str(i) for i in range(5)}:
                raise ValueError("Invalid development fold")
            if row["partition"] == "test" and fold_value:
                raise ValueError("Test rows must not have a CV fold")
            assignment = (row["partition"], fold_value)
            previous = group_assignments.setdefault(row["group"], assignment)
            if previous != assignment:
                raise ValueError("Group spans partitions or validation folds")
        self.rows = [r for r in rows if r["partition"] == "development" and
                     (fold is None or ((int(r["cv_fold"]) != fold) if training else (int(r["cv_fold"]) == fold)))]
        self.original_training_count = len(self.rows)
        if balance_mode != "none":
            with inventory.open(encoding="utf-8", newline="") as handle:
                inventory_rows = list(csv.DictReader(handle))
            indexed = {r["path"]: r for r in inventory_rows}
            if len(indexed) != len(inventory_rows):
                raise ValueError("Duplicate inventory paths")
            seen_hashes, filtered = set(), []
            for row in self.rows:
                entry = indexed.get(row["path"])
                if entry is None or entry["label"] != row["label"] or len(entry.get("sha256", "")) != 64:
                    raise ValueError("Training row missing a matching inventory identity")
                digest = entry["sha256"]
                if row["label"] == "0":
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    if balance_mode == "shared_source_balanced":
                        if not entry.get("video_id"):
                            raise ValueError("Source-balanced sampling requires negative video IDs")
                        row = {**row, "video_id": entry["video_id"]}
                filtered.append(row)
            self.rows = filtered
        if not self.rows or {r["label"] for r in self.rows} != {"0", "1"}:
            raise ValueError("The selected fold must contain both labels")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["path"]).resolve()
        if self.root not in path.parents:
            raise ValueError("Image path escapes dataset root")
        with Image.open(path) as image:
            transform = self.shared_transform or (self.positive_transform if row["label"] == "1" and self.positive_transform else self.transform)
            value = transform(image.convert("RGB"))
        return value, int(row["label"]), row["path"]


class BalancedTrainingSampler(Sampler):
    """Sample three positive draws per training image and at most 3 negatives per draw."""

    def __init__(self, rows, seed):
        self.positives = [i for i, row in enumerate(rows) if row["label"] == "1"]
        self.negatives = [i for i, row in enumerate(rows) if row["label"] == "0"]
        if not self.positives or not self.negatives:
            raise ValueError("Both classes are required")
        self.positive_draws = 3 * len(self.positives)
        self.negative_draws = min(3 * self.positive_draws, len(self.negatives))
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.positive_draws + self.negative_draws

    def __iter__(self):
        # Every positive appears at least once; extra draws are with replacement.
        pos = self.positives + [self.positives[i] for i in torch.randint(len(self.positives), (self.positive_draws - len(self.positives),), generator=self.generator).tolist()]
        neg = [self.negatives[i] for i in torch.randperm(len(self.negatives), generator=self.generator)[:self.negative_draws].tolist()]
        selected = pos + neg
        return iter([selected[i] for i in torch.randperm(len(selected), generator=self.generator).tolist()])


class SourceBalancedTrainingSampler(BalancedTrainingSampler):
    """Allocate the negative draw budget evenly across available video IDs."""

    def __init__(self, rows, seed):
        super().__init__(rows, seed)
        self.sources = {}
        for i in self.negatives:
            source = rows[i].get("video_id")
            if not source:
                raise ValueError("Source-balanced sampling requires negative video IDs")
            self.sources.setdefault(source, []).append(i)

    def __iter__(self):
        pos = self.positives + [self.positives[i] for i in torch.randint(len(self.positives), (self.positive_draws - len(self.positives),), generator=self.generator).tolist()]
        pools = {name: [indices[i] for i in torch.randperm(len(indices), generator=self.generator).tolist()]
                 for name, indices in sorted(self.sources.items())}
        active, negatives = list(pools), []
        while len(negatives) < self.negative_draws and active:
            order = torch.randperm(len(active), generator=self.generator).tolist()
            for i in order:
                negatives.append(pools[active[i]].pop())
                if len(negatives) == self.negative_draws:
                    break
            active = [source for source in active if pools[source]]
        if len(negatives) != self.negative_draws:
            raise RuntimeError("Insufficient negative training rows")
        selected = pos + negatives
        return iter([selected[i] for i in torch.randperm(len(selected), generator=self.generator).tolist()])


def make_training_sampler(rows, balance_mode, seed):
    if balance_mode == "none":
        return None
    if balance_mode == "shared_source_balanced":
        return SourceBalancedTrainingSampler(rows, seed)
    if balance_mode in {"augmented", "shared_augmentation"}:
        return BalancedTrainingSampler(rows, seed)
    raise ValueError("Unknown balance mode")
