#!/usr/bin/env python3
"""V11 MR-ART real-data adaptation with raw-corrupted conditioning.

Brownian bridge endpoints stay identical to V11:
    y  = PE-low-pass(motion-corrupted MRI)
    x0 = full-band clean MRI

The denoiser additionally receives the observed full-band corrupted scan as a
second image channel. By default the second channel is the high-frequency
residual 2*(raw-lowfreq), so subject-specific anatomical detail is not discarded.
The pretrained V11 input-conv first channel is copied exactly and the new
condition channel is zero-initialized, making initialization behavior equivalent
to the original V11 before MR-ART fine-tuning learns to use the condition.

5-fold mode
-----------
With --cv_fold K (1..5):
    test = foldK
    val  = fold(K mod 5)+1
    train = the remaining three folds

The loader accepts common layouts such as:
    <dataroot>/fold1/<severity>/*.npz
    <dataroot>/<severity>/fold1/*.npz
    <dataroot>/fold1/*.npz

Every NPZ must contain `corrupted` and `clean` (configurable by CLI).
"""

from __future__ import annotations

import argparse
import zlib
import zipfile
import copy
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as skimage_ssim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_int_list(text: str) -> List[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError(f"Expected a comma-separated integer list: {text}")
    return values


def safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def ensure_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def atomic_torch_save(payload: object, path: str | Path) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def complete_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def canonical_sample_key(name_or_path: str | Path) -> str:
    """Convert corruption and clean filenames to one matching key."""
    name = complete_stem(Path(name_or_path))

    # Strip known role/severity suffixes repeatedly.
    suffixes = (
        "_heavy",
        "_moderate",
        "_minor",
        "_clean",
        "_target",
        "_gt",
        "-clean",
        "-target",
        "-gt",
    )
    changed = True
    while changed:
        changed = False
        lower = name.lower()
        for suffix in suffixes:
            if lower.endswith(suffix):
                name = name[: -len(suffix)]
                changed = True
                break
    return name


def subject_key_from_sample_key(key: str) -> str:
    """Drop generated volume/slice indices for optional NIfTI target matching."""
    return re.sub(r"_v\d+_s\d+$", "", key, flags=re.IGNORECASE)


def parse_slice_index(sample_key: str) -> Optional[int]:
    match = re.search(r"_s(\d+)$", sample_key, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


# -----------------------------------------------------------------------------
# Precomputed NPZ -> clean-target pairing
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleRecord:
    archive_path: str


SUPPORTED_TARGET_SUFFIXES = {
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".png",
    ".jpg",
    ".jpeg",
    ".nii",
    ".gz",  # checked as .nii.gz below
}


def is_supported_target(path: Path) -> bool:
    lower = path.name.lower()
    return (
        lower.endswith(".npy")
        or lower.endswith(".npz")
        or lower.endswith(".pt")
        or lower.endswith(".pth")
        or lower.endswith(".png")
        or lower.endswith(".jpg")
        or lower.endswith(".jpeg")
        or lower.endswith(".nii")
        or lower.endswith(".nii.gz")
    )


def build_target_indices(
    target_root: Optional[Path],
) -> Tuple[Dict[str, Path], Dict[str, Path], List[str]]:
    exact: Dict[str, Path] = {}
    volumes: Dict[str, Path] = {}
    duplicate_messages: List[str] = []

    if target_root is None:
        return exact, volumes, duplicate_messages
    if not target_root.is_dir():
        raise FileNotFoundError(f"Target root does not exist: {target_root}")

    for path in sorted(target_root.rglob("*")):
        if not path.is_file() or not is_supported_target(path):
            continue

        key = canonical_sample_key(path)
        if re.search(r"_s\d+$", key, flags=re.IGNORECASE):
            if key in exact and exact[key] != path:
                duplicate_messages.append(
                    f"duplicate slice key {key}: {exact[key]} / {path}"
                )
            else:
                exact[key] = path
        else:
            subject_key = subject_key_from_sample_key(key)
            if subject_key in volumes and volumes[subject_key] != path:
                duplicate_messages.append(
                    f"duplicate volume key {subject_key}: "
                    f"{volumes[subject_key]} / {path}"
                )
            else:
                volumes[subject_key] = path

    return exact, volumes, duplicate_messages


def npz_has_key(path: Path, key: str) -> bool:
    try:
        with np.load(path, allow_pickle=True) as archive:
            return key in archive.files
    except Exception:
        return False


def discover_split_records(
    split_dir: Path,
) -> List[SampleRecord]:
    """List NPZ archives without opening 100k+ files at startup."""
    if not split_dir.is_dir():
        print(f"[Data] split directory missing: {split_dir}")
        return []

    archives = sorted(split_dir.rglob("*.npz"))
    records = [
        SampleRecord(archive_path=str(path))
        for path in archives
    ]

    print(f"[Data] directory            : {split_dir}")
    print(f"[Data] NPZ same-file pairs  : {len(records)}")
    print("[Data] endpoint source      : same NPZ key 'clean'")
    return records


def discover_fold_records(
    data_root: Path,
    fold_index: int,
    severity: str,
) -> List[SampleRecord]:
    """Discover one fold while tolerating the layouts used in our IXI CV prep."""
    names = [f"fold{fold_index}", f"fold_{fold_index}", str(fold_index)]
    candidates: List[Path] = []
    for name in names:
        candidates.extend(
            [
                data_root / name / severity,
                data_root / severity / name,
                data_root / name,
            ]
        )

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        archives = sorted(candidate.rglob("*.npz"))
        if archives:
            records = [SampleRecord(archive_path=str(path)) for path in archives]
            print(
                f"[CV data] fold{fold_index}: {len(records)} NPZ files from {candidate}"
            )
            return records

    attempted = "\n    ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not locate fold{fold_index} for severity={severity}. Tried:\n    {attempted}"
    )


def build_cv_records(
    data_root: Path,
    severity: str,
    cv_fold: int,
) -> Dict[str, List[SampleRecord]]:
    if cv_fold not in {1, 2, 3, 4, 5}:
        raise ValueError("--cv_fold must be one of 1,2,3,4,5")

    test_fold = cv_fold
    val_fold = (cv_fold % 5) + 1
    train_folds = [index for index in range(1, 6) if index not in {test_fold, val_fold}]

    fold_records = {
        index: discover_fold_records(data_root, index, severity)
        for index in range(1, 6)
    }
    train: List[SampleRecord] = []
    for index in train_folds:
        train.extend(fold_records[index])
    train.sort(key=lambda record: record.archive_path)

    print("=" * 84)
    print(f"5-FOLD CV SPLIT — cv_fold={cv_fold}")
    print(f"Train folds : {train_folds} | N={len(train)}")
    print(f"Val fold    : [{val_fold}] | N={len(fold_records[val_fold])}")
    print(f"Test fold   : [{test_fold}] | N={len(fold_records[test_fold])}")
    print("=" * 84)

    return {
        "train": train,
        "val": list(fold_records[val_fold]),
        "test": list(fold_records[test_fold]),
    }


def split_records_subjectwise(
    records: Sequence[SampleRecord],
    validation_fraction: float,
    seed: int,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Split archives by subject, never by individual slice."""
    records = list(records)
    if not records or validation_fraction <= 0:
        return records, []

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            "--val_from_train_fraction must be in [0,1)"
        )

    grouped: Dict[str, List[SampleRecord]] = {}
    for record in records:
        sample_key = canonical_sample_key(record.archive_path)
        subject_key = subject_key_from_sample_key(sample_key)
        grouped.setdefault(subject_key, []).append(record)

    subjects = sorted(grouped)
    if len(subjects) < 2:
        print(
            "[Validation split warning] Fewer than two train subjects; "
            "validation remains unavailable."
        )
        return records, []

    rng = random.Random(seed)
    rng.shuffle(subjects)
    number_of_validation_subjects = max(
        1,
        int(round(len(subjects) * validation_fraction)),
    )
    number_of_validation_subjects = min(
        number_of_validation_subjects,
        len(subjects) - 1,
    )

    validation_subjects = set(
        subjects[:number_of_validation_subjects]
    )
    train_records: List[SampleRecord] = []
    validation_records: List[SampleRecord] = []

    for subject, subject_records in grouped.items():
        if subject in validation_subjects:
            validation_records.extend(subject_records)
        else:
            train_records.extend(subject_records)

    train_records.sort(key=lambda item: item.archive_path)
    validation_records.sort(key=lambda item: item.archive_path)

    print(
        "[Auto validation split] "
        f"train subjects={len(subjects) - len(validation_subjects)}, "
        f"val subjects={len(validation_subjects)}"
    )
    print(
        "[Auto validation split] "
        f"train slices={len(train_records)}, "
        f"val slices={len(validation_records)}"
    )
    return train_records, validation_records


def subject_balanced_subset_records(
    records: Sequence[SampleRecord],
    maximum_samples: int,
) -> List[SampleRecord]:
    """Spread a fixed evaluation budget deterministically across subjects."""
    records = list(records)
    if maximum_samples <= 0 or len(records) <= maximum_samples:
        return records

    grouped: Dict[str, List[SampleRecord]] = {}
    for record in records:
        sample_key = canonical_sample_key(record.archive_path)
        subject_key = subject_key_from_sample_key(sample_key)
        grouped.setdefault(subject_key, []).append(record)
    for subject_records in grouped.values():
        subject_records.sort(key=lambda item: item.archive_path)

    subjects = sorted(grouped)
    selected: List[SampleRecord] = []
    base = maximum_samples // len(subjects)
    remainder = maximum_samples % len(subjects)
    for subject_index, subject in enumerate(subjects):
        quota = base + (1 if subject_index < remainder else 0)
        quota = min(quota, len(grouped[subject]))
        if quota <= 0:
            continue
        positions = np.linspace(0, len(grouped[subject]) - 1, quota)
        indices = sorted({int(round(position)) for position in positions})
        selected.extend(grouped[subject][index] for index in indices)

    if len(selected) < maximum_samples:
        selected_paths = {record.archive_path for record in selected}
        for record in records:
            if record.archive_path not in selected_paths:
                selected.append(record)
                selected_paths.add(record.archive_path)
                if len(selected) >= maximum_samples:
                    break

    selected.sort(key=lambda item: item.archive_path)
    return selected[:maximum_samples]


# -----------------------------------------------------------------------------
# Array loading and preprocessing
# -----------------------------------------------------------------------------


def select_npz_array(
    archive: np.lib.npyio.NpzFile,
    requested_key: str,
    path: Path,
) -> np.ndarray:
    if requested_key in archive.files:
        return np.asarray(archive[requested_key])

    # The archive viewer may display "corrupted.npy", while numpy exposes
    # the key as "corrupted". Accept either representation.
    alternative = requested_key.removesuffix(".npy")
    if alternative in archive.files:
        return np.asarray(archive[alternative])

    raise KeyError(
        f"{path} does not contain key {requested_key!r}. "
        f"Available keys: {archive.files}"
    )


def squeeze_to_2d(array: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(array)

    if np.iscomplexobj(array):
        array = np.abs(array)

    array = np.squeeze(array)

    if array.ndim != 2:
        raise ValueError(
            f"{label} must reduce to a 2-D image, got shape={array.shape}"
        )

    return np.asarray(array, dtype=np.float32)


def normalize_image(
    image: np.ndarray,
    mode: str,
    label: str,
) -> np.ndarray:
    image = np.nan_to_num(
        np.asarray(image, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    minimum = float(image.min())
    maximum = float(image.max())

    if mode == "none":
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    if mode == "minus_one_one":
        return np.clip((image + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    if mode == "per_sample":
        positive = image[image > 0]
        values = positive if positive.size > 32 else image.reshape(-1)
        low, high = np.percentile(values, [0.5, 99.5])
        if high <= low + 1e-8:
            return np.zeros_like(image, dtype=np.float32)
        return np.clip((image - low) / (high - low), 0.0, 1.0).astype(
            np.float32
        )

    if mode != "auto":
        raise ValueError(f"Unknown normalization mode: {mode}")

    # Already [0,1].
    if minimum >= -1e-4 and maximum <= 1.0001:
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    # Already [-1,1].
    if minimum >= -1.0001 and maximum <= 1.0001:
        return np.clip((image + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    # Last-resort robust rescaling for preprocessed arrays with another range.
    positive = image[image > 0]
    values = positive if positive.size > 32 else image.reshape(-1)
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low + 1e-8:
        return np.zeros_like(image, dtype=np.float32)

    print(
        f"[Range warning] Robustly rescaling {label}: "
        f"original range=({minimum:.4g}, {maximum:.4g})"
    )
    return np.clip((image - low) / (high - low), 0.0, 1.0).astype(
        np.float32
    )


def load_external_target(
    target_path: Path,
    archive_target_key: str,
    sample_key: str,
    target_slice_axis: int,
) -> np.ndarray:
    lower = target_path.name.lower()

    if lower.endswith(".npy"):
        return np.asarray(np.load(target_path, allow_pickle=True))

    if lower.endswith(".npz"):
        with np.load(target_path, allow_pickle=True) as archive:
            if archive_target_key in archive.files:
                return np.asarray(archive[archive_target_key])
            if "clean" in archive.files:
                return np.asarray(archive["clean"])
            if len(archive.files) == 1:
                return np.asarray(archive[archive.files[0]])
            raise KeyError(
                f"No clean target key in {target_path}; keys={archive.files}"
            )

    if lower.endswith(".pt") or lower.endswith(".pth"):
        payload = torch.load(target_path, map_location="cpu")
        if isinstance(payload, torch.Tensor):
            return payload.detach().cpu().numpy()
        if isinstance(payload, dict):
            for key in (archive_target_key, "clean", "target", "image"):
                if key in payload:
                    value = payload[key]
                    if isinstance(value, torch.Tensor):
                        return value.detach().cpu().numpy()
                    return np.asarray(value)
        raise TypeError(f"Unsupported torch target payload: {target_path}")

    if (
        lower.endswith(".png")
        or lower.endswith(".jpg")
        or lower.endswith(".jpeg")
    ):
        from PIL import Image

        return np.asarray(Image.open(target_path).convert("F"), dtype=np.float32)

    if lower.endswith(".nii") or lower.endswith(".nii.gz"):
        import nibabel as nib

        volume = nib.load(target_path).get_fdata(dtype=np.float32)
        if volume.ndim != 3:
            raise ValueError(
                f"Expected a 3-D target NIfTI, got {volume.shape}: {target_path}"
            )
        slice_index = parse_slice_index(sample_key)
        if slice_index is None:
            raise ValueError(
                f"Cannot parse _s#### index from {sample_key} for {target_path}"
            )
        if slice_index >= volume.shape[target_slice_axis]:
            raise IndexError(
                f"Slice {slice_index} outside target shape {volume.shape}"
            )
        if target_slice_axis == 0:
            return volume[slice_index, :, :]
        if target_slice_axis == 1:
            return volume[:, slice_index, :]
        return volume[:, :, slice_index]

    raise ValueError(f"Unsupported target file: {target_path}")



def centered_pe_lowfrequency_projection(
    image: np.ndarray,
    axis: str,
    keep_ratio: float,
) -> np.ndarray:
    """Keep only the centered low-frequency PE lines of a 2-D image.

    This is an input-only projection. The clean endpoint remains the original
    full-band target. No corruption mask or mask channel is used by the model.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got {image.shape}")
    if axis not in {"row", "column"}:
        raise ValueError("PE axis must be 'row' or 'column'")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("PE keep ratio must be in (0, 1]")

    height, width = image.shape
    number_of_lines = height if axis == "row" else width
    keep_count = int(round(float(keep_ratio) * number_of_lines))
    keep_count = min(max(keep_count, 1), number_of_lines)
    start = (number_of_lines - keep_count) // 2
    end = start + keep_count

    kspace = np.fft.fftshift(
        np.fft.fft2(image.astype(np.float32), norm="ortho")
    )
    if axis == "row":
        projected_kspace = np.zeros_like(kspace)
        projected_kspace[start:end, :] = kspace[start:end, :]
    else:
        projected_kspace = np.zeros_like(kspace)
        projected_kspace[:, start:end] = kspace[:, start:end]

    projected = np.abs(
        np.fft.ifft2(np.fft.ifftshift(projected_kspace), norm="ortho")
    ).astype(np.float32)
    return np.clip(projected, 0.0, 1.0)


def centered_pe_lowfrequency_projection_torch(
    image: torch.Tensor,
    axis: str,
    keep_ratio: float,
) -> torch.Tensor:
    """GPU-batched centered PE low-frequency projection.

    image: [B,C,H,W] real image in [0,1]. The inverse FFT real component is
    returned; no magnitude nonlinearity is applied. The frequency mask is
    symmetric around DC, so the imaginary residual is numerical noise only.
    """
    if image.ndim != 4:
        raise ValueError(f"Expected BCHW image, got {tuple(image.shape)}")
    if axis not in {"row", "column"}:
        raise ValueError("PE axis must be row or column")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("PE keep ratio must be in (0,1]")

    height, width = image.shape[-2:]
    number_of_lines = height if axis == "row" else width
    frequencies = torch.fft.fftshift(
        torch.fft.fftfreq(number_of_lines, device=image.device), dim=0
    )
    keep_count = min(
        max(int(round(float(keep_ratio) * number_of_lines)), 1),
        number_of_lines,
    )
    order = torch.argsort(frequencies.abs())
    keep_vector = torch.zeros(
        number_of_lines, device=image.device, dtype=torch.float32
    )
    keep_vector[order[:keep_count]] = 1.0
    if axis == "row":
        frequency_mask = keep_vector.view(1, 1, height, 1)
    else:
        frequency_mask = keep_vector.view(1, 1, 1, width)

    with torch.autocast(device_type=image.device.type, enabled=False):
        image32 = image.float()
        kspace = torch.fft.fftshift(
            torch.fft.fft2(image32, norm="ortho"), dim=(-2, -1)
        )
        projected = torch.fft.ifft2(
            torch.fft.ifftshift(kspace * frequency_mask, dim=(-2, -1)),
            norm="ortho",
        ).real
    return projected.clamp(0.0, 1.0).to(dtype=image.dtype)


class PrecomputedBridgeDataset(Dataset):
    """Same-archive corrupted/clean pairs."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        image_size: int,
        input_key: str,
        target_key: str,
        normalization: str,
        random_flip: bool,
        pe_lowfreq_axis: str,
        pe_keep_ratio: float,
        brain_mask_key: str = "brain_mask",
        skip_corrupt: bool = False,
    ) -> None:
        self.records = list(records)
        self.image_size = int(image_size)
        self.input_key = input_key
        self.target_key = target_key
        self.normalization = normalization
        self.random_flip = bool(random_flip)
        self.pe_lowfreq_axis = str(pe_lowfreq_axis)
        self.pe_keep_ratio = float(pe_keep_ratio)
        self.brain_mask_key = str(brain_mask_key)
        self.skip_corrupt = skip_corrupt
        if self.pe_lowfreq_axis not in {"row", "column"}:
            raise ValueError("pe_lowfreq_axis must be row or column")
        if not (0.0 < self.pe_keep_ratio <= 1.0):
            raise ValueError("pe_keep_ratio must be in (0,1]")

    def __len__(self) -> int:
        return len(self.records)

    def _load_pair_and_optional(
        self,
        archive_path: Path,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        # One archive open guarantees y and x0 come from the same sample.
        # brain_mask is evaluation-only; it is never supplied to the model.
        optional: Dict[str, np.ndarray] = {}
        with np.load(archive_path, allow_pickle=True) as archive:
            corrupted = select_npz_array(
                archive,
                self.input_key,
                archive_path,
            )
            clean = select_npz_array(
                archive,
                self.target_key,
                archive_path,
            )
            if self.brain_mask_key in archive.files:
                optional[self.brain_mask_key] = np.asarray(archive[self.brain_mask_key])

        return corrupted, clean, optional

    def __getitem__(self, index: int) -> Dict[str, object]:
        if not self.skip_corrupt:
            return self._getitem_unchecked(index)

        for offset in range(5):
            idx = (index + offset) % len(self.records)
            path = self.records[idx].archive_path
            try:
                return self._getitem_unchecked(idx)
            except (zlib.error, zipfile.BadZipFile, EOFError) as e:
                print(f"[BAD NPZ] {path} | {e}", flush=True)

        raise RuntimeError(
            "Five consecutive NPZ read failures; stopping training."
        )

    def _getitem_unchecked(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        archive_path = Path(record.archive_path)
        sample_key = canonical_sample_key(archive_path)

        corrupted_array, clean_array, optional = (
            self._load_pair_and_optional(archive_path)
        )

        corrupted = squeeze_to_2d(
            corrupted_array,
            f"corrupted:{archive_path.name}",
        )
        clean = squeeze_to_2d(
            clean_array,
            f"clean:{archive_path.name}",
        )

        if corrupted.shape != clean.shape:
            raise ValueError(
                f"Same-archive shape mismatch in {archive_path}: "
                f"corrupted={corrupted.shape}, clean={clean.shape}"
            )

        corrupted = normalize_image(
            corrupted,
            self.normalization,
            f"corrupted:{archive_path.name}",
        )
        clean = normalize_image(
            clean,
            self.normalization,
            f"clean:{archive_path.name}",
        )

        corrupted_tensor = torch.from_numpy(
            np.ascontiguousarray(corrupted)
        ).unsqueeze(0)
        clean_tensor = torch.from_numpy(
            np.ascontiguousarray(clean)
        ).unsqueeze(0)

        # Identical interpolation grid for both Brownian-bridge endpoints.
        stacked = torch.cat(
            [corrupted_tensor, clean_tensor],
            dim=0,
        ).unsqueeze(0)
        stacked = F.interpolate(
            stacked,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        corrupted_tensor = stacked[0:1].clamp(0.0, 1.0)
        clean_tensor = stacked[1:2].clamp(0.0, 1.0)

        brain_mask_available = self.brain_mask_key in optional
        if brain_mask_available:
            brain_mask_array = squeeze_to_2d(
                optional[self.brain_mask_key],
                f"{self.brain_mask_key}:{archive_path.name}",
            )
            brain_mask_tensor = torch.from_numpy(
                np.ascontiguousarray(brain_mask_array.astype(np.float32))
            ).unsqueeze(0).unsqueeze(0)
            brain_mask_tensor = F.interpolate(
                brain_mask_tensor,
                size=(self.image_size, self.image_size),
                mode="nearest",
            ).squeeze(0)
            brain_mask_tensor = (brain_mask_tensor > 0.5).float()
        else:
            brain_mask_tensor = torch.zeros_like(clean_tensor)

        # Keep the original corrupted endpoint intact. The PE low-frequency
        # PE low-frequency bridge endpoint is generated later in one GPU-batched FFT.

        if self.random_flip and random.random() < 0.5:
            corrupted_tensor = torch.flip(
                corrupted_tensor,
                dims=(-1,),
            )
            clean_tensor = torch.flip(
                clean_tensor,
                dims=(-1,),
            )
            brain_mask_tensor = torch.flip(
                brain_mask_tensor,
                dims=(-1,),
            )

        line_mask_fraction = 0.0
        if "line_mask" in optional:
            mask = np.asarray(optional["line_mask"])
            if mask.size > 0:
                line_mask_fraction = float(
                    np.mean(mask > 0)
                )

        mask2d_fraction = 0.0
        if "mask2d" in optional:
            mask = np.asarray(optional["mask2d"])
            if mask.size > 0:
                mask2d_fraction = float(
                    np.mean(mask > 0)
                )

        return {
            "input": corrupted_tensor,
            "target": clean_tensor,
            "sample_key": sample_key,
            "archive_path": str(archive_path),
            "target_path": str(archive_path),
            "target_source": "same-npz-clean",
            "brain_mask": brain_mask_tensor,
            "brain_mask_available": torch.tensor(
                1 if brain_mask_available else 0, dtype=torch.uint8
            ),
            "pe_keep_ratio": torch.tensor(
                self.pe_keep_ratio, dtype=torch.float32
            ),
            "line_mask_fraction": torch.tensor(
                line_mask_fraction,
                dtype=torch.float32,
            ),
            "mask2d_fraction": torch.tensor(
                mask2d_fraction,
                dtype=torch.float32,
            ),
        }


# -----------------------------------------------------------------------------
# UNet
# -----------------------------------------------------------------------------


def valid_group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t normalized to [0,1], shape [B]
        half = self.dim // 2
        if half == 0:
            return t[:, None]
        frequencies = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(10000.0),
                half,
                device=t.device,
                dtype=t.dtype,
            )
        )
        args = t[:, None] * frequencies[None, :] * 2.0 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(valid_group_count(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(valid_group_count(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(time_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.heads = max(1, min(heads, channels))
        while channels % self.heads != 0:
            self.heads -= 1
        self.norm = nn.GroupNorm(valid_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = c // self.heads

        q = q.reshape(b, self.heads, head_dim, h * w).transpose(-2, -1)
        k = k.reshape(b, self.heads, head_dim, h * w)
        v = v.reshape(b, self.heads, head_dim, h * w).transpose(-2, -1)

        # Attention logits are especially vulnerable to fp16 overflow because
        # q @ k is formed before the scale division. Compute the score and
        # weighted-value products in float32, then cast back to the activation
        # dtype for the output projection.
        activation_dtype = q.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            q32 = q.float() * (head_dim ** -0.5)
            k32 = k.float()
            v32 = v.float()
            logits = torch.matmul(q32, k32)
            attention = torch.softmax(logits, dim=-1)
            out = torch.matmul(attention, v32)

        out = out.to(dtype=activation_dtype)
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class StageBlocks(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        num_blocks: int,
        dropout: float,
        use_attention: bool,
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        current = in_ch
        for _ in range(num_blocks):
            blocks.append(ResBlock(current, out_ch, time_dim, dropout))
            current = out_ch
            if use_attention:
                blocks.append(AttentionBlock(out_ch))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            if isinstance(block, ResBlock):
                x = block(x, time_emb)
            else:
                x = block(x)
        return x


class RawConditionUNet(nn.Module):
    def __init__(
        self,
        base_channels: int,
        channel_mults: Sequence[int],
        num_res_blocks: int,
        attention_downsample_factors: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()
        if not channel_mults:
            raise ValueError("channel_mults must not be empty")

        time_dim = base_channels * 4
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input_conv = nn.Conv2d(2, base_channels, 3, padding=1)

        stage_channels = [base_channels * m for m in channel_mults]
        attention_factors = set(attention_downsample_factors)

        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = base_channels
        for i, out_ch in enumerate(stage_channels):
            factor = 2**i
            self.down_stages.append(
                StageBlocks(
                    current,
                    out_ch,
                    time_dim,
                    num_res_blocks,
                    dropout,
                    factor in attention_factors,
                )
            )
            current = out_ch
            if i < len(stage_channels) - 1:
                self.downsamples.append(Downsample(current))

        self.middle1 = ResBlock(current, current, time_dim, dropout)
        self.middle_attn = AttentionBlock(current)
        self.middle2 = ResBlock(current, current, time_dim, dropout)

        self.up_stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for rev_position, i in enumerate(reversed(range(len(stage_channels)))):
            skip_ch = stage_channels[i]
            out_ch = stage_channels[i]
            factor = 2**i
            if rev_position > 0:
                self.upsamples.append(Upsample(current))
            self.up_stages.append(
                StageBlocks(
                    current + skip_ch,
                    out_ch,
                    time_dim,
                    num_res_blocks,
                    dropout,
                    factor in attention_factors,
                )
            )
            current = out_ch

        self.output_norm = nn.GroupNorm(valid_group_count(current), current)
        self.output_conv = nn.Conv2d(current, 1, 3, padding=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t_normalized: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        if condition.shape != x_t.shape:
            raise ValueError(
                f"condition shape {tuple(condition.shape)} != x_t {tuple(x_t.shape)}"
            )
        time_emb = self.time_embedding(t_normalized)
        x = self.input_conv(torch.cat([x_t, condition], dim=1))

        skips: List[torch.Tensor] = []
        for i, stage in enumerate(self.down_stages):
            x = stage(x, time_emb)
            skips.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)

        x = self.middle1(x, time_emb)
        x = self.middle_attn(x)
        x = self.middle2(x, time_emb)

        upsample_index = 0
        for stage_index, stage in enumerate(self.up_stages):
            if stage_index > 0:
                x = self.upsamples[upsample_index](x)
                upsample_index += 1
            skip = skips[-1 - stage_index]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = stage(x, time_emb)

        return self.output_conv(F.silu(self.output_norm(x)))


# -----------------------------------------------------------------------------
# Brownian bridge diffusion
# -----------------------------------------------------------------------------


class BrownianBridgeDiffusion(nn.Module):
    """
    BBDM-style bridge from endpoint x0=full clean to endpoint y=low-frequency corrupted input.

    Forward bridge:
        x_t = (1-m_t) * x0 + m_t * y + sqrt(var_t) * eps
        m_t = t/(T-1)
        var_t = noise_scale^2 * 2*m_t*(1-m_t)

    For objective='grad', the model predicts x_t - x0. Therefore:
        x0_pred = x_t - model(...)

    The denoiser receives x_t, time, and a full-band raw-corrupted condition.
    The model output is the complete clean x0 image.
    """

    def __init__(
        self,
        model: RawConditionUNet,
        timesteps: int,
        bridge_noise_scale: float,
        objective: str,
    ) -> None:
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be >= 2")
        if objective not in {"grad", "x0", "noise"}:
            raise ValueError("objective must be grad, x0, or noise")
        self.model = model
        self.timesteps = int(timesteps)
        self.bridge_noise_scale = float(bridge_noise_scale)
        self.objective = objective

    def m_from_t(self, t: torch.Tensor) -> torch.Tensor:
        return t.float() / float(self.timesteps - 1)

    def variance_from_m(self, m: torch.Tensor) -> torch.Tensor:
        return (
            self.bridge_noise_scale**2
            * 2.0
            * m
            * (1.0 - m)
        ).clamp_min(0.0)

    def q_sample(
        self,
        x0: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x0)
        m = self.m_from_t(t).view(-1, 1, 1, 1)
        var = self.variance_from_m(m)
        x_t = (1.0 - m) * x0 + m * y + torch.sqrt(var + 1e-12) * noise
        return x_t, noise, m

    def prediction_to_x0(
        self,
        prediction: torch.Tensor,
        x_t: torch.Tensor,
        y: torch.Tensor,
        m: torch.Tensor,
    ) -> torch.Tensor:
        if self.objective == "grad":
            return x_t - prediction
        if self.objective == "x0":
            return prediction
        var = self.variance_from_m(m)
        denom = (1.0 - m).clamp_min(1e-4)
        return (x_t - m * y - torch.sqrt(var + 1e-12) * prediction) / denom

    def training_targets(
        self,
        x0: torch.Tensor,
        x_t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        if self.objective == "grad":
            return x_t - x0
        if self.objective == "x0":
            return x0
        return noise

    def forward(
        self,
        x0: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_t, noise, m = self.q_sample(x0, y, t)
        t_norm = self.m_from_t(t)
        prediction = self.model(x_t, t_norm, condition)
        target = self.training_targets(x0, x_t, noise)
        x0_pred = self.prediction_to_x0(prediction, x_t, y, m)
        return prediction, target, x0_pred

    def direct_endpoint(
        self,
        y: torch.Tensor,
        condition: torch.Tensor,
        clamp: bool = True,
    ) -> torch.Tensor:
        t = torch.full(
            (y.shape[0],), self.timesteps - 1, device=y.device, dtype=torch.long
        )
        m = self.m_from_t(t).view(-1, 1, 1, 1)
        prediction = self.model(y, self.m_from_t(t), condition)
        x0_pred = self.prediction_to_x0(prediction, y, y, m)
        return x0_pred.clamp(-1.0, 1.0) if clamp else x0_pred

    @torch.no_grad()
    def sample(
        self,
        y: torch.Tensor,
        condition: torch.Tensor,
        sample_steps: int,
        clamp: bool = True,
    ) -> torch.Tensor:
        sample_steps = max(2, min(int(sample_steps), self.timesteps))
        indices = torch.linspace(
            self.timesteps - 1,
            0,
            sample_steps,
            device=y.device,
        ).round().long()
        indices = torch.unique_consecutive(indices)
        if indices[-1].item() != 0:
            indices = torch.cat([indices, indices.new_tensor([0])])

        x_t = y.clone()
        x0_pred = y.clone()
        b = y.shape[0]

        for step_index, t_scalar in enumerate(indices):
            t = torch.full(
                (b,), int(t_scalar.item()), device=y.device, dtype=torch.long
            )
            m = self.m_from_t(t).view(-1, 1, 1, 1)
            prediction = self.model(x_t, self.m_from_t(t), condition)
            x0_pred = self.prediction_to_x0(prediction, x_t, y, m)
            if clamp:
                x0_pred = x0_pred.clamp(-1.0, 1.0)

            if step_index == len(indices) - 1:
                x_t = x0_pred
                break

            next_t = torch.full(
                (b,),
                int(indices[step_index + 1].item()),
                device=y.device,
                dtype=torch.long,
            )
            next_m = self.m_from_t(next_t).view(-1, 1, 1, 1)
            x_t = (1.0 - next_m) * x0_pred + next_m * y

        return x_t





# -----------------------------------------------------------------------------
# Losses and metrics
# -----------------------------------------------------------------------------


def reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    if loss_type == "l1":
        return F.l1_loss(prediction, target)
    if loss_type == "l2":
        return F.mse_loss(prediction, target)
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(prediction, target)
    raise ValueError(f"Unknown loss type: {loss_type}")


def image_gradients(
    image: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = image[:, :, :, 1:] - image[:, :, :, :-1]
    dy = image[:, :, 1:, :] - image[:, :, :-1, :]
    return dx, dy


def edge_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    prediction_dx, prediction_dy = image_gradients(prediction)
    target_dx, target_dy = image_gradients(target)
    return F.l1_loss(
        prediction_dx,
        target_dx,
    ) + F.l1_loss(
        prediction_dy,
        target_dy,
    )


def to_zero_one(image: torch.Tensor) -> torch.Tensor:
    return ((image + 1.0) * 0.5).clamp(0.0, 1.0)


def batch_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    mse = torch.mean(
        (prediction - target) ** 2,
        dim=(1, 2, 3),
    ).clamp_min(1e-8)
    return -10.0 * torch.log10(mse)


def batch_foreground_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    error2 = (prediction - target) ** 2
    foreground = target > float(threshold)
    values: List[torch.Tensor] = []

    for index in range(prediction.shape[0]):
        sample_mask = foreground[index]
        if int(sample_mask.sum().item()) >= 64:
            mse = error2[index][sample_mask].mean()
        else:
            mse = error2[index].mean()
        values.append(-10.0 * torch.log10(mse.clamp_min(1e-8)))

    return torch.stack(values)


def gaussian_kernel_2d(
    window_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coordinates = torch.arange(
        window_size,
        device=device,
        dtype=dtype,
    )
    coordinates = coordinates - (window_size - 1) / 2.0
    one_dimensional = torch.exp(
        -(coordinates**2) / (2.0 * sigma**2)
    )
    one_dimensional = one_dimensional / one_dimensional.sum()
    kernel = (
        one_dimensional[:, None]
        * one_dimensional[None, :]
    )
    return kernel[None, None]


def batch_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    kernel = gaussian_kernel_2d(
        window_size,
        sigma,
        prediction.device,
        prediction.dtype,
    )
    padding = window_size // 2
    mean_x = F.conv2d(prediction, kernel, padding=padding)
    mean_y = F.conv2d(target, kernel, padding=padding)
    mean_x2 = mean_x.square()
    mean_y2 = mean_y.square()
    mean_xy = mean_x * mean_y

    variance_x = (
        F.conv2d(prediction.square(), kernel, padding=padding)
        - mean_x2
    )
    variance_y = (
        F.conv2d(target.square(), kernel, padding=padding)
        - mean_y2
    )
    covariance = (
        F.conv2d(prediction * target, kernel, padding=padding)
        - mean_xy
    )

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = (
        (2.0 * mean_xy + c1)
        * (2.0 * covariance + c2)
    ) / (
        (mean_x2 + mean_y2 + c1)
        * (variance_x + variance_y + c2)
        + 1e-12
    )
    return ssim_map.mean(dim=(1, 2, 3))


def foreground_crop_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    margin: int,
) -> List[float]:
    prediction_cpu = prediction.detach().float().cpu().numpy()
    target_cpu = target.detach().float().cpu().numpy()
    values: List[float] = []

    for index in range(prediction_cpu.shape[0]):
        prediction_image = prediction_cpu[index, 0]
        target_image = target_cpu[index, 0]
        mask = target_image > float(threshold)
        positions = np.argwhere(mask)

        if positions.size > 0:
            y0 = max(0, int(positions[:, 0].min()) - margin)
            y1 = min(
                target_image.shape[0],
                int(positions[:, 0].max()) + 1 + margin,
            )
            x0 = max(0, int(positions[:, 1].min()) - margin)
            x1 = min(
                target_image.shape[1],
                int(positions[:, 1].max()) + 1 + margin,
            )
            prediction_image = prediction_image[y0:y1, x0:x1]
            target_image = target_image[y0:y1, x0:x1]

        minimum_side = min(target_image.shape)
        if minimum_side < 7:
            value = (
                1.0
                if np.allclose(prediction_image, target_image)
                else 0.0
            )
        else:
            window_size = min(11, minimum_side)
            if window_size % 2 == 0:
                window_size -= 1
            value = skimage_ssim(
                target_image,
                prediction_image,
                data_range=1.0,
                win_size=max(7, window_size),
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        values.append(float(value))

    return values



def erode_binary_mask_2d(mask: torch.Tensor, iterations: int) -> torch.Tensor:
    """Binary erosion in final 256x256 image space using a square kernel."""
    binary = (mask > 0.5).float()
    if iterations <= 0:
        return binary
    kernel = 2 * int(iterations) + 1
    # min-pooling implemented as negative max-pooling.
    return -F.max_pool2d(-binary, kernel_size=kernel, stride=1, padding=iterations)


def masked_psnr_values(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    available: torch.Tensor,
    min_pixels: int = 64,
) -> List[float]:
    values: List[float] = []
    error2 = (prediction - target).float().square()
    mask = mask > 0.5
    available = available.view(-1).bool()
    for i in range(prediction.shape[0]):
        if not bool(available[i]):
            continue
        m = mask[i]
        if int(m.sum().item()) < min_pixels:
            continue
        mse = error2[i][m].mean().clamp_min(1e-8)
        values.append(float((-10.0 * torch.log10(mse)).item()))
    return values


def masked_nmse_values(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    available: torch.Tensor,
    min_pixels: int = 64,
) -> List[float]:
    values: List[float] = []
    error2 = (prediction - target).float().square()
    target2 = target.float().square()
    mask = mask > 0.5
    available = available.view(-1).bool()
    for i in range(prediction.shape[0]):
        if not bool(available[i]):
            continue
        m = mask[i]
        if int(m.sum().item()) < min_pixels:
            continue
        numerator = error2[i][m].sum()
        denominator = target2[i][m].sum().clamp_min(1e-8)
        values.append(float((numerator / denominator).item()))
    return values


def ssim_map_2d(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    kernel = gaussian_kernel_2d(
        window_size, sigma, prediction.device, prediction.dtype
    )
    padding = window_size // 2
    mean_x = F.conv2d(prediction, kernel, padding=padding)
    mean_y = F.conv2d(target, kernel, padding=padding)
    mean_x2, mean_y2 = mean_x.square(), mean_y.square()
    mean_xy = mean_x * mean_y
    variance_x = F.conv2d(prediction.square(), kernel, padding=padding) - mean_x2
    variance_y = F.conv2d(target.square(), kernel, padding=padding) - mean_y2
    covariance = F.conv2d(prediction * target, kernel, padding=padding) - mean_xy
    c1, c2 = 0.01**2, 0.03**2
    return ((2.0 * mean_xy + c1) * (2.0 * covariance + c2)) / (
        (mean_x2 + mean_y2 + c1) * (variance_x + variance_y + c2) + 1e-12
    )


def masked_ssim_values(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    available: torch.Tensor,
    min_pixels: int = 64,
) -> List[float]:
    values: List[float] = []
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        smap = ssim_map_2d(prediction.float(), target.float())
    mask = mask > 0.5
    available = available.view(-1).bool()
    for i in range(prediction.shape[0]):
        if not bool(available[i]):
            continue
        m = mask[i]
        if int(m.sum().item()) < min_pixels:
            continue
        values.append(float(smap[i][m].mean().item()))
    return values


@dataclass
class EpochStats:
    loss: float
    objective_loss: float
    x0_loss: float
    edge_loss: float
    endpoint_loss: float
    intensity_loss: float
    ssim_loss: float
    input_full_psnr: float
    input_foreground_psnr: float
    input_full_ssim: float
    input_foreground_ssim: float
    output_full_psnr: float
    output_foreground_psnr: float
    output_full_ssim: float
    output_foreground_ssim: float
    input_brain_psnr: float
    input_brain_ssim: float
    input_brain_nmse: float
    output_brain_psnr: float
    output_brain_ssim: float
    output_brain_nmse: float
    input_eroded_brain_psnr: float
    input_eroded_brain_ssim: float
    input_eroded_brain_nmse: float
    output_eroded_brain_psnr: float
    output_eroded_brain_ssim: float
    output_eroded_brain_nmse: float
    brain_metric_samples: int
    eroded_brain_metric_samples: int
    line_mask_fraction: float
    mask2d_fraction: float
    number_of_samples: int


def empty_epoch_stats() -> EpochStats:
    return EpochStats(
        loss=float("nan"),
        objective_loss=float("nan"),
        x0_loss=float("nan"),
        edge_loss=float("nan"),
        endpoint_loss=float("nan"),
        intensity_loss=float("nan"),
        ssim_loss=float("nan"),
        input_full_psnr=float("nan"),
        input_foreground_psnr=float("nan"),
        input_full_ssim=float("nan"),
        input_foreground_ssim=float("nan"),
        output_full_psnr=float("nan"),
        output_foreground_psnr=float("nan"),
        output_full_ssim=float("nan"),
        output_foreground_ssim=float("nan"),
        input_brain_psnr=float("nan"),
        input_brain_ssim=float("nan"),
        input_brain_nmse=float("nan"),
        output_brain_psnr=float("nan"),
        output_brain_ssim=float("nan"),
        output_brain_nmse=float("nan"),
        input_eroded_brain_psnr=float("nan"),
        input_eroded_brain_ssim=float("nan"),
        input_eroded_brain_nmse=float("nan"),
        output_eroded_brain_psnr=float("nan"),
        output_eroded_brain_ssim=float("nan"),
        output_eroded_brain_nmse=float("nan"),
        brain_metric_samples=0,
        eroded_brain_metric_samples=0,
        line_mask_fraction=float("nan"),
        mask2d_fraction=float("nan"),
        number_of_samples=0,
    )


def make_amp_context(
    device: torch.device,
    enabled: bool,
    amp_dtype: str,
):
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=enabled and device.type == "cuda",
    )


def finite_parameter_check(module: nn.Module) -> bool:
    return all(
        torch.isfinite(parameter).all().item()
        for parameter in module.parameters()
    )


class ModelEMA:
    def __init__(self, module: nn.Module, decay: float) -> None:
        self.module = copy.deepcopy(module).eval()
        self.decay = float(decay)
        self.updates = 0
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ema_parameter, parameter in zip(
            self.module.parameters(), module.parameters()
        ):
            ema_parameter.mul_(decay).add_(
                parameter.detach(), alpha=1.0 - decay
            )
        for ema_buffer, buffer in zip(self.module.buffers(), module.buffers()):
            ema_buffer.copy_(buffer.detach())


def intensity_weighted_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_01: torch.Tensor,
    strength: float,
    gamma: float,
) -> torch.Tensor:
    # Continuous weighting over the complete image; this is not a binary mask.
    weights = 1.0 + float(strength) * target_01.clamp(0.0, 1.0).pow(gamma)
    return (weights * (prediction - target).square()).mean()


def differentiable_ssim_loss(
    prediction_01: torch.Tensor,
    target_01: torch.Tensor,
) -> torch.Tensor:
    """1-SSIM in float32 for stable MR-ART adaptation.

    This is a TRAINING loss only. Reported PSNR/SSIM metrics below are unchanged.
    """
    with torch.autocast(device_type=prediction_01.device.type, enabled=False):
        prediction32 = prediction_01.float()
        target32 = target_01.float()
        return 1.0 - batch_ssim(prediction32, target32).mean()


def train_one_epoch(
    bridge: BrownianBridgeDiffusion,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
    ema: Optional[ModelEMA] = None,
) -> EpochStats:
    bridge.train()

    losses: Dict[str, List[float]] = {
        "loss": [],
        "objective": [],
        "x0": [],
        "edge": [],
        "endpoint": [],
        "intensity": [],
        "ssim": [],
    }

    for batch_index, batch in enumerate(loader):
        if (
            args.max_train_batches > 0
            and batch_index >= args.max_train_batches
        ):
            break

        input_01 = batch["input"].to(
            device,
            non_blocking=True,
        )
        target_01 = batch["target"].to(
            device,
            non_blocking=True,
        )

        lowfreq_01 = centered_pe_lowfrequency_projection_torch(
            input_01, args.pe_lowfreq_axis, args.pe_keep_ratio
        )

        # Bridge endpoints remain V11: low-frequency corrupted -> full clean.
        y = lowfreq_01 * 2.0 - 1.0
        x0 = target_01 * 2.0 - 1.0

        # Keep observed subject-specific full-band information as an auxiliary
        # condition instead of forcing the network to hallucinate it from y.
        if args.raw_condition_mode == "raw":
            condition = input_01 * 2.0 - 1.0
        elif args.raw_condition_mode == "residual":
            condition = 2.0 * (input_01 - lowfreq_01)
        else:
            raise ValueError(f"Unknown raw_condition_mode={args.raw_condition_mode}")

        # Favor the corrupted endpoint region because inference always starts
        # from y at t=T-1. This changes only timestep sampling, not the input.
        batch_size = x0.shape[0]
        time_index = torch.randint(
            1, bridge.timesteps, (batch_size,), device=device
        )
        if args.high_t_probability > 0:
            high_start = max(
                1,
                int(round(args.high_t_min_fraction * (bridge.timesteps - 1))),
            )
            high_time = torch.randint(
                high_start, bridge.timesteps, (batch_size,), device=device
            )
            choose_high = torch.rand(batch_size, device=device) < args.high_t_probability
            time_index = torch.where(choose_high, high_time, time_index)

        optimizer.zero_grad(set_to_none=True)

        with make_amp_context(device, args.amp, args.amp_dtype):
            prediction, objective_target, x0_prediction = bridge(
                x0=x0,
                y=y,
                t=time_index,
                condition=condition,
            )
            # MR-ART adaptation objective:
            #   - robust L1/SmoothL1 bridge reconstruction across random t
            #   - direct-endpoint L1 for the actual inference path
            #   - SSIM + edge terms on the direct endpoint to reduce sensitivity
            #     to small residual registration/intensity mismatch.
            objective = reconstruction_loss(
                prediction, objective_target, args.loss_type
            )
            x0_reconstruction = reconstruction_loss(
                x0_prediction, x0, args.loss_type
            )
            intensity = (
                intensity_weighted_l2(
                    x0_prediction, x0, target_01,
                    args.intensity_loss_strength,
                    args.intensity_loss_gamma,
                )
                if args.intensity_loss_weight > 0
                else x0.new_zeros(())
            )

            endpoint = x0.new_zeros(())
            structural = x0.new_zeros(())
            edges = x0.new_zeros(())
            if (
                args.endpoint_loss_weight > 0
                or args.ssim_loss_weight > 0
                or args.edge_loss_weight > 0
            ):
                endpoint_count = max(
                    1, int(round(x0.shape[0] * args.endpoint_batch_fraction))
                )
                endpoint_prediction = bridge.direct_endpoint(
                    y[:endpoint_count],
                    condition[:endpoint_count],
                    clamp=False,
                )
                endpoint_target = x0[:endpoint_count]
                endpoint_target_01 = target_01[:endpoint_count]
                endpoint_prediction_01 = to_zero_one(endpoint_prediction)

                if args.endpoint_loss_weight > 0:
                    endpoint = reconstruction_loss(
                        endpoint_prediction,
                        endpoint_target,
                        args.endpoint_loss_type,
                    )
                if args.ssim_loss_weight > 0:
                    structural = differentiable_ssim_loss(
                        endpoint_prediction_01, endpoint_target_01
                    )
                if args.edge_loss_weight > 0:
                    edges = edge_loss(
                        endpoint_prediction_01, endpoint_target_01
                    )

            total = (
                objective
                + args.x0_loss_weight * x0_reconstruction
                + args.intensity_loss_weight * intensity
                + args.endpoint_loss_weight * endpoint
                + args.ssim_loss_weight * structural
                + args.edge_loss_weight * edges
            )

        if not torch.isfinite(total):
            sample_keys = batch.get("sample_key", [])
            print(
                f"[Non-finite forward] epoch={epoch:03d} "
                f"batch={batch_index:05d} keys={list(sample_keys)[:4]} "
                f"pred_finite={bool(torch.isfinite(prediction).all())} "
                f"x0_pred_finite={bool(torch.isfinite(x0_prediction).all())}; "
                "skipping batch"
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(total).backward()
        scaler.unscale_(optimizer)

        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                bridge.parameters(),
                args.grad_clip,
            )
        else:
            gradient_squares = [
                parameter.grad.detach().float().square().sum()
                for parameter in bridge.parameters()
                if parameter.grad is not None
            ]
            grad_norm = (
                torch.sqrt(torch.stack(gradient_squares).sum())
                if gradient_squares
                else total.new_zeros(())
            )

        if not torch.isfinite(grad_norm):
            sample_keys = batch.get("sample_key", [])
            print(
                f"[Non-finite gradient] epoch={epoch:03d} "
                f"batch={batch_index:05d} keys={list(sample_keys)[:4]}; "
                "optimizer step skipped"
            )
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
            continue

        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(bridge)

        if args.check_parameters_every > 0 and batch_index % args.check_parameters_every == 0:
            if not finite_parameter_check(bridge):
                raise FloatingPointError(
                    f"Non-finite model parameter after epoch={epoch}, "
                    f"batch={batch_index}. Stop instead of continuing with NaNs."
                )

        losses["loss"].append(float(total.detach().item()))
        losses["objective"].append(float(objective.detach().item()))
        losses["x0"].append(
            float(x0_reconstruction.detach().item())
        )
        losses["edge"].append(float(edges.detach().item()))
        losses["endpoint"].append(float(endpoint.detach().item()))
        losses["intensity"].append(float(intensity.detach().item()))
        losses["ssim"].append(float(structural.detach().item()))

        if batch_index % args.log_every == 0:
            print(
                f"[Train] epoch={epoch:03d} "
                f"batch={batch_index:05d}/{len(loader):05d} "
                f"loss={total.item():.6f} "
                f"obj={objective.item():.6f} "
                f"x0={x0_reconstruction.item():.6f} "
                f"end={endpoint.item():.6f} "
                f"ssimL={structural.item():.6f} "
                f"edge={edges.item():.6f} "
                f"iw={intensity.item():.6f}"
            )

    stats = empty_epoch_stats()
    stats.loss = safe_mean(losses["loss"])
    stats.objective_loss = safe_mean(losses["objective"])
    stats.x0_loss = safe_mean(losses["x0"])
    stats.edge_loss = safe_mean(losses["edge"])
    stats.endpoint_loss = safe_mean(losses["endpoint"])
    stats.intensity_loss = safe_mean(losses["intensity"])
    stats.ssim_loss = safe_mean(losses["ssim"])
    return stats


@torch.no_grad()
def evaluate(
    bridge: BrownianBridgeDiffusion,
    loader: Optional[DataLoader],
    device: torch.device,
    args: argparse.Namespace,
    split_name: str,
    sample_dir: Path,
    epoch: int,
) -> EpochStats:
    if loader is None or len(loader.dataset) == 0:
        return empty_epoch_stats()

    bridge.eval()

    values: Dict[str, List[float]] = {
        "loss": [],
        "objective": [],
        "x0": [],
        "edge": [],
        "endpoint": [],
        "intensity": [],
        "ssim": [],
        "input_full_psnr": [],
        "input_foreground_psnr": [],
        "input_full_ssim": [],
        "input_foreground_ssim": [],
        "output_full_psnr": [],
        "output_foreground_psnr": [],
        "output_full_ssim": [],
        "output_foreground_ssim": [],
        "input_brain_psnr": [],
        "input_brain_ssim": [],
        "input_brain_nmse": [],
        "output_brain_psnr": [],
        "output_brain_ssim": [],
        "output_brain_nmse": [],
        "input_eroded_brain_psnr": [],
        "input_eroded_brain_ssim": [],
        "input_eroded_brain_nmse": [],
        "output_eroded_brain_psnr": [],
        "output_eroded_brain_ssim": [],
        "output_eroded_brain_nmse": [],
        "line_mask_fraction": [],
        "mask2d_fraction": [],
    }

    validation_generator = torch.Generator(device=device)
    offset = {
        "val": 10_000,
        "test": 20_000,
    }.get(split_name, 30_000)
    validation_generator.manual_seed(args.seed + offset)

    first_visual: Optional[Dict[str, torch.Tensor]] = None
    number_of_samples = 0

    for batch_index, batch in enumerate(loader):
        maximum_batches = (
            args.max_val_batches
            if split_name == "val"
            else args.max_test_batches
        )
        if maximum_batches > 0 and batch_index >= maximum_batches:
            break

        input_01 = batch["input"].to(
            device,
            non_blocking=True,
        )
        target_01 = batch["target"].to(
            device,
            non_blocking=True,
        )
        brain_mask = batch["brain_mask"].to(device, non_blocking=True).float()
        brain_available = batch["brain_mask_available"].to(device, non_blocking=True)
        eroded_brain_mask = erode_binary_mask_2d(brain_mask, args.brain_erode)

        lowfreq_01 = centered_pe_lowfrequency_projection_torch(
            input_01, args.pe_lowfreq_axis, args.pe_keep_ratio
        )
        y = lowfreq_01 * 2.0 - 1.0
        x0 = target_01 * 2.0 - 1.0
        if args.raw_condition_mode == "raw":
            condition = input_01 * 2.0 - 1.0
        elif args.raw_condition_mode == "residual":
            condition = 2.0 * (input_01 - lowfreq_01)
        else:
            raise ValueError(f"Unknown raw_condition_mode={args.raw_condition_mode}")

        if args.sampling_mode == "direct":
            output = bridge.direct_endpoint(y, condition)
        else:
            output = bridge.sample(
                y, condition, sample_steps=args.sample_steps
            )
        output_01 = to_zero_one(output)

        # Deterministic endpoint loss for monitoring.
        time_index = torch.randint(
            1,
            bridge.timesteps,
            (x0.shape[0],),
            device=device,
            generator=validation_generator,
        )
        prediction, objective_target, x0_prediction = bridge(
            x0=x0, y=y, t=time_index, condition=condition
        )
        objective = reconstruction_loss(
            prediction, objective_target, args.loss_type
        )
        x0_reconstruction = reconstruction_loss(
            x0_prediction, x0, args.loss_type
        )
        intensity = (
            intensity_weighted_l2(
                x0_prediction, x0, target_01,
                args.intensity_loss_strength,
                args.intensity_loss_gamma,
            )
            if args.intensity_loss_weight > 0
            else x0.new_zeros(())
        )
        endpoint_prediction = bridge.direct_endpoint(y, condition, clamp=False)
        endpoint_prediction_01 = to_zero_one(endpoint_prediction)
        endpoint = reconstruction_loss(
            endpoint_prediction, x0, args.endpoint_loss_type
        )
        structural = (
            differentiable_ssim_loss(endpoint_prediction_01, target_01)
            if args.ssim_loss_weight > 0
            else x0.new_zeros(())
        )
        edges = (
            edge_loss(endpoint_prediction_01, target_01)
            if args.edge_loss_weight > 0
            else x0.new_zeros(())
        )
        total = (
            objective
            + args.x0_loss_weight * x0_reconstruction
            + args.intensity_loss_weight * intensity
            + args.endpoint_loss_weight * endpoint
            + args.ssim_loss_weight * structural
            + args.edge_loss_weight * edges
        )

        values["loss"].append(float(total.item()))
        values["objective"].append(float(objective.item()))
        values["x0"].append(float(x0_reconstruction.item()))
        values["edge"].append(float(edges.item()))
        values["endpoint"].append(float(endpoint.item()))
        values["intensity"].append(float(intensity.item()))
        values["ssim"].append(float(structural.item()))

        values["input_full_psnr"].extend(
            batch_psnr(lowfreq_01, target_01).cpu().tolist()
        )
        values["input_foreground_psnr"].extend(
            batch_foreground_psnr(
                lowfreq_01,
                target_01,
                args.metric_mask_threshold,
            ).cpu().tolist()
        )
        values["input_full_ssim"].extend(
            batch_ssim(lowfreq_01, target_01).cpu().tolist()
        )
        values["input_foreground_ssim"].extend(
            foreground_crop_ssim(
                lowfreq_01,
                target_01,
                args.metric_mask_threshold,
                args.metric_crop_margin,
            )
        )

        values["output_full_psnr"].extend(
            batch_psnr(output_01, target_01).cpu().tolist()
        )
        values["output_foreground_psnr"].extend(
            batch_foreground_psnr(
                output_01,
                target_01,
                args.metric_mask_threshold,
            ).cpu().tolist()
        )
        values["output_full_ssim"].extend(
            batch_ssim(output_01, target_01).cpu().tolist()
        )
        values["output_foreground_ssim"].extend(
            foreground_crop_ssim(
                output_01,
                target_01,
                args.metric_mask_threshold,
                args.metric_crop_margin,
            )
        )

        # Brain-only diagnostics intentionally compare RAW corrupted input to GT,
        # not the low-frequency bridge endpoint, so the gain reflects actual
        # motion-correction performance. Masks come only from the standard GT.
        values["input_brain_psnr"].extend(
            masked_psnr_values(input_01, target_01, brain_mask, brain_available)
        )
        values["input_brain_ssim"].extend(
            masked_ssim_values(input_01, target_01, brain_mask, brain_available)
        )
        values["input_brain_nmse"].extend(
            masked_nmse_values(input_01, target_01, brain_mask, brain_available)
        )
        values["output_brain_psnr"].extend(
            masked_psnr_values(output_01, target_01, brain_mask, brain_available)
        )
        values["output_brain_ssim"].extend(
            masked_ssim_values(output_01, target_01, brain_mask, brain_available)
        )
        values["output_brain_nmse"].extend(
            masked_nmse_values(output_01, target_01, brain_mask, brain_available)
        )

        values["input_eroded_brain_psnr"].extend(
            masked_psnr_values(input_01, target_01, eroded_brain_mask, brain_available)
        )
        values["input_eroded_brain_ssim"].extend(
            masked_ssim_values(input_01, target_01, eroded_brain_mask, brain_available)
        )
        values["input_eroded_brain_nmse"].extend(
            masked_nmse_values(input_01, target_01, eroded_brain_mask, brain_available)
        )
        values["output_eroded_brain_psnr"].extend(
            masked_psnr_values(output_01, target_01, eroded_brain_mask, brain_available)
        )
        values["output_eroded_brain_ssim"].extend(
            masked_ssim_values(output_01, target_01, eroded_brain_mask, brain_available)
        )
        values["output_eroded_brain_nmse"].extend(
            masked_nmse_values(output_01, target_01, eroded_brain_mask, brain_available)
        )

        values["line_mask_fraction"].extend(
            batch["line_mask_fraction"].cpu().tolist()
        )
        values["mask2d_fraction"].extend(
            batch["mask2d_fraction"].cpu().tolist()
        )

        number_of_samples += int(input_01.shape[0])

        if first_visual is None:
            count = min(4, input_01.shape[0])
            first_visual = {
                "input": input_01[:count].cpu(),
                "lowfreq": lowfreq_01[:count].cpu(),
                "target": target_01[:count].cpu(),
                "output": output_01[:count].cpu(),
            }

    if first_visual is not None:
        save_visual_grid(
            first_visual,
            sample_dir / f"{split_name}_epoch_{epoch:04d}.png",
        )

    stats = EpochStats(
        loss=safe_mean(values["loss"]),
        objective_loss=safe_mean(values["objective"]),
        x0_loss=safe_mean(values["x0"]),
        edge_loss=safe_mean(values["edge"]),
        endpoint_loss=safe_mean(values["endpoint"]),
        intensity_loss=safe_mean(values["intensity"]),
        ssim_loss=safe_mean(values["ssim"]),
        input_full_psnr=safe_mean(
            values["input_full_psnr"]
        ),
        input_foreground_psnr=safe_mean(
            values["input_foreground_psnr"]
        ),
        input_full_ssim=safe_mean(
            values["input_full_ssim"]
        ),
        input_foreground_ssim=safe_mean(
            values["input_foreground_ssim"]
        ),
        output_full_psnr=safe_mean(
            values["output_full_psnr"]
        ),
        output_foreground_psnr=safe_mean(
            values["output_foreground_psnr"]
        ),
        output_full_ssim=safe_mean(
            values["output_full_ssim"]
        ),
        output_foreground_ssim=safe_mean(
            values["output_foreground_ssim"]
        ),
        input_brain_psnr=safe_mean(values["input_brain_psnr"]),
        input_brain_ssim=safe_mean(values["input_brain_ssim"]),
        input_brain_nmse=safe_mean(values["input_brain_nmse"]),
        output_brain_psnr=safe_mean(values["output_brain_psnr"]),
        output_brain_ssim=safe_mean(values["output_brain_ssim"]),
        output_brain_nmse=safe_mean(values["output_brain_nmse"]),
        input_eroded_brain_psnr=safe_mean(values["input_eroded_brain_psnr"]),
        input_eroded_brain_ssim=safe_mean(values["input_eroded_brain_ssim"]),
        input_eroded_brain_nmse=safe_mean(values["input_eroded_brain_nmse"]),
        output_eroded_brain_psnr=safe_mean(values["output_eroded_brain_psnr"]),
        output_eroded_brain_ssim=safe_mean(values["output_eroded_brain_ssim"]),
        output_eroded_brain_nmse=safe_mean(values["output_eroded_brain_nmse"]),
        brain_metric_samples=len(values["output_brain_psnr"]),
        eroded_brain_metric_samples=len(values["output_eroded_brain_psnr"]),
        line_mask_fraction=safe_mean(
            values["line_mask_fraction"]
        ),
        mask2d_fraction=safe_mean(
            values["mask2d_fraction"]
        ),
        number_of_samples=number_of_samples,
    )

    print(
        f"[{split_name.upper()}] loss={stats.loss:.6f} | "
        f"end={stats.endpoint_loss:.6f} | "
        f"iw={stats.intensity_loss:.6f} | "
        f"sampler={args.sampling_mode} | N={stats.number_of_samples}"
    )
    print(
        "    full metric LOWFREQ input->target: "
        f"PSNR={stats.input_full_psnr:.3f} dB, "
        f"SSIM={stats.input_full_ssim:.5f}"
    )
    print(
        "    full metric output->target: "
        f"PSNR={stats.output_full_psnr:.3f} dB, "
        f"SSIM={stats.output_full_ssim:.5f}"
    )
    print(
        "    foreground metric LOWFREQ input->target: "
        f"PSNR={stats.input_foreground_psnr:.3f} dB, "
        f"crop SSIM={stats.input_foreground_ssim:.5f}"
    )
    print(
        "    foreground metric output->target: "
        f"PSNR={stats.output_foreground_psnr:.3f} dB, "
        f"crop SSIM={stats.output_foreground_ssim:.5f}"
    )
    if stats.brain_metric_samples > 0:
        print(
            "    BRAIN RAW input->target: "
            f"PSNR={stats.input_brain_psnr:.3f} dB, "
            f"SSIM={stats.input_brain_ssim:.5f}, "
            f"NMSE={stats.input_brain_nmse:.6f}"
        )
        print(
            "    BRAIN output->target:    "
            f"PSNR={stats.output_brain_psnr:.3f} dB, "
            f"SSIM={stats.output_brain_ssim:.5f}, "
            f"NMSE={stats.output_brain_nmse:.6f}, "
            f"gain={stats.output_brain_psnr-stats.input_brain_psnr:+.3f} dB, "
            f"N={stats.brain_metric_samples}"
        )
        print(
            f"    ERODED-BRAIN({args.brain_erode}px) RAW input->target: "
            f"PSNR={stats.input_eroded_brain_psnr:.3f} dB, "
            f"SSIM={stats.input_eroded_brain_ssim:.5f}, "
            f"NMSE={stats.input_eroded_brain_nmse:.6f}"
        )
        print(
            f"    ERODED-BRAIN({args.brain_erode}px) output->target:    "
            f"PSNR={stats.output_eroded_brain_psnr:.3f} dB, "
            f"SSIM={stats.output_eroded_brain_ssim:.5f}, "
            f"NMSE={stats.output_eroded_brain_nmse:.6f}, "
            f"gain={stats.output_eroded_brain_psnr-stats.input_eroded_brain_psnr:+.3f} dB, "
            f"N={stats.eroded_brain_metric_samples}"
        )
    else:
        print("    [Brain metric] no brain_mask found in evaluated NPZs")

    return stats


def save_visual_grid(
    items: Dict[str, torch.Tensor],
    output_path: Path,
) -> None:
    input_images = items["input"].numpy()
    lowfreq_images = items["lowfreq"].numpy()
    targets = items["target"].numpy()
    outputs = items["output"].numpy()
    count = input_images.shape[0]

    figure, axes = plt.subplots(
        count,
        5,
        figsize=(15, 3 * count),
        squeeze=False,
    )
    titles = [
        "Original corrupted",
        "PE low-frequency bridge y",
        "Clean target",
        "Full-image output",
        "|output-target|",
    ]
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)

    for row in range(count):
        images = [
            input_images[row, 0],
            lowfreq_images[row, 0],
            targets[row, 0],
            outputs[row, 0],
            np.abs(outputs[row, 0] - targets[row, 0]),
        ]
        for column, image in enumerate(images):
            axes[row, column].imshow(
                image,
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
            )
            axes[row, column].axis("off")

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)


def build_subject_balanced_sampler(
    dataset: PrecomputedBridgeDataset,
) -> WeightedRandomSampler:
    subject_keys = [
        subject_key_from_sample_key(canonical_sample_key(record.archive_path))
        for record in dataset.records
    ]
    counts: Dict[str, int] = {}
    for key in subject_keys:
        counts[key] = counts.get(key, 0) + 1
    weights = torch.tensor(
        [1.0 / counts[key] for key in subject_keys],
        dtype=torch.double,
    )
    print(
        f"[Train sampler] subject-balanced: subjects={len(counts)}, "
        f"samples/epoch={len(weights)}"
    )
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )


def make_loader(
    dataset: Optional[PrecomputedBridgeDataset],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    sampler: Optional[WeightedRandomSampler] = None,
) -> Optional[DataLoader]:
    if dataset is None:
        return None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(shuffle or sampler is not None) and len(dataset) >= batch_size,
        persistent_workers=num_workers > 0,
    )


def save_checkpoint(
    path: Path,
    bridge: BrownianBridgeDiffusion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_psnr: float,
    args: argparse.Namespace,
    ema: Optional[ModelEMA] = None,
) -> None:
    atomic_torch_save(
        {
            "epoch": epoch,
            "model": bridge.state_dict(),
            "ema_model": ema.module.state_dict() if ema is not None else None,
            "ema_updates": ema.updates if ema is not None else 0,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_psnr": best_val_psnr,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        },
        path,
    )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Precomputed same-NPZ data.
    parser.add_argument(
        "--data_root", "--dataroot",
        dest="data_root",
        type=Path,
        required=True,
        help="Root containing fold1..fold5 or legacy train/val/test folders",
    )
    parser.add_argument(
        "--cv_fold",
        type=int,
        default=0,
        help=(
            "5-fold split index (1..5). test=foldK, val=next fold, "
            "train=remaining three. 0 uses legacy train/val/test layout."
        ),
    )
    parser.add_argument(
        "--severity",
        choices=["minor", "moderate", "heavy", "severe", "extreme"],
        default="heavy",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_key", type=str, default="corrupted")
    parser.add_argument("--target_key", type=str, default="clean")
    parser.add_argument(
        "--normalization",
        choices=["auto", "none", "minus_one_one", "per_sample"],
        default="auto",
        help=(
            "auto leaves [0,1] NPZ arrays unchanged; use none to require "
            "and clip directly to [0,1]"
        ),
    )
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--random_flip", action="store_true")
    parser.add_argument(
        "--pe_lowfreq_axis",
        choices=["row", "column"],
        default="row",
        help="PE direction used for centered low-frequency line retention",
    )
    parser.add_argument(
        "--pe_keep_ratio",
        type=float,
        default=0.80,
        help="Fraction of centered PE lines retained to construct bridge endpoint y",
    )
    parser.add_argument(
        "--val_from_train_fraction",
        type=float,
        default=0.10,
        help=(
            "Subjectwise validation fraction used only when "
            "val/<severity> does not exist"
        ),
    )

    # Model / bridge.
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument(
        "--sampling_mode", choices=["direct", "iterative"], default="direct",
        help="direct predicts the complete clean image from the bridge endpoint",
    )
    parser.add_argument("--bridge_noise_scale", type=float, default=0.06)
    parser.add_argument(
        "--objective",
        choices=["grad", "x0", "noise"],
        default="x0",
    )
    parser.add_argument(
        "--high_t_probability",
        type=float,
        default=0.75,
        help="Probability of drawing t from the high-t endpoint interval",
    )
    parser.add_argument(
        "--high_t_min_fraction",
        type=float,
        default=0.70,
        help="Lower bound of the high-t interval as a fraction of T-1",
    )
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--channel_mults", type=str, default="1,2,4,8")
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument(
        "--attention_downsample_factors",
        type=str,
        default="8",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--raw_condition_mode",
        choices=["raw", "residual"],
        default="residual",
        help=(
            "Second U-Net image channel: raw full-band corrupted MRI or "
            "2*(raw-lowfreq) high-frequency residual"
        ),
    )
    parser.add_argument(
        "--train_mrart_only",
        type=str2bool,
        default=False,
        help="Filter train split to paths under an mrart directory; val/test unchanged",
    )
    parser.add_argument(
        "--subject_balanced_train",
        type=str2bool,
        default=False,
        help="Sample train subjects approximately uniformly instead of slice-uniformly",
    )

    # Optimization.
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--val_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument(
        "--loss_type",
        choices=["l1", "l2", "smooth_l1"],
        default="l1",
        help="Bridge reconstruction loss used during MR-ART adaptation",
    )
    parser.add_argument("--x0_loss_weight", type=float, default=0.0)
    parser.add_argument(
        "--endpoint_loss_type",
        choices=["l1", "l2", "smooth_l1"],
        default="l1",
        help="Direct inference-endpoint reconstruction loss",
    )
    parser.add_argument("--endpoint_loss_weight", type=float, default=0.25)
    parser.add_argument("--endpoint_batch_fraction", type=float, default=0.50)
    parser.add_argument(
        "--ssim_loss_weight",
        type=float,
        default=0.10,
        help="Weight on differentiable 1-SSIM at the direct endpoint",
    )
    parser.add_argument(
        "--edge_loss_weight",
        type=float,
        default=0.02,
        help="Weight on endpoint gradient L1 in [0,1]",
    )
    parser.add_argument("--intensity_loss_weight", type=float, default=0.0)
    parser.add_argument("--intensity_loss_strength", type=float, default=2.0)
    parser.add_argument("--intensity_loss_gamma", type=float, default=0.5)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", type=str2bool, default=True)
    parser.add_argument(
        "--amp_dtype",
        choices=["bf16", "fp16"],
        default="bf16",
        help="bf16 is recommended on Ampere/Ada GPUs to avoid fp16 overflow",
    )
    parser.add_argument(
        "--check_parameters_every",
        type=int,
        default=100,
        help="Abort immediately if model parameters become non-finite",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument(
        "--init_checkpoint",
        type=Path,
        default=None,
        help=(
            "Initialize MODEL WEIGHTS ONLY from a pretrained v11 checkpoint. "
            "Optimizer, scheduler, epoch, and best validation metric are reset."
        ),
    )
    parser.add_argument(
        "--init_state",
        choices=["ema", "model"],
        default="ema",
        help="Pretrained state used for fine-tuning initialization",
    )
    parser.add_argument("--resume", type=Path, default=None)

    # Metrics.
    parser.add_argument(
        "--metric_mask_threshold",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--metric_crop_margin",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--brain_mask_key",
        type=str,
        default="brain_mask",
        help="Evaluation-only binary mask stored inside MR-ART NPZ",
    )
    parser.add_argument(
        "--brain_erode",
        type=int,
        default=3,
        help="2-D erosion radius in final image pixels for boundary-robust metrics",
    )

    # Pair verification and fast checks.
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Verify same-NPZ corrupted/clean pairing and exit",
    )
    parser.add_argument(
        "--verify_samples",
        type=int,
        default=256,
        help=(
            "Number of evenly distributed archives checked per split; "
            "0 verifies every archive"
        ),
    )
    parser.add_argument(
        "--inspect_only",
        action="store_true",
        help="Alias-like quick inspection; verification is still performed",
    )
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--eval_samples", type=int, default=400)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--max_test_batches", type=int, default=0)

    return parser


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return

    args.epochs = min(args.epochs, 2)
    args.timesteps = min(args.timesteps, 100)
    args.sample_steps = min(args.sample_steps, 10)
    args.num_workers = 0

    if args.max_train_batches <= 0:
        args.max_train_batches = 5
    if args.max_val_batches <= 0:
        args.max_val_batches = 2
    if args.max_test_batches <= 0:
        args.max_test_batches = 2

    print("[Smoke test] Applied compact defaults")


def verification_indices(
    total: int,
    requested: int,
) -> List[int]:
    if total <= 0:
        return []
    if requested == 0 or requested >= total:
        return list(range(total))
    if requested < 0:
        raise ValueError("--verify_samples must be >= 0")
    positions = np.linspace(0, total - 1, requested)
    return sorted({int(round(position)) for position in positions})


def verify_same_npz_records(
    split_name: str,
    records: Sequence[SampleRecord],
    input_key: str,
    target_key: str,
    normalization: str,
    image_size: int,
    metric_threshold: float,
    requested_samples: int,
    pe_lowfreq_axis: str,
    pe_keep_ratio: float,
) -> Dict[str, object]:
    indices = verification_indices(
        len(records),
        requested_samples,
    )

    report: Dict[str, object] = {
        "split": split_name,
        "total_archives": len(records),
        "checked_archives": len(indices),
        "valid_archives": 0,
        "missing_input_key": 0,
        "missing_target_key": 0,
        "shape_mismatches": 0,
        "nonfinite_archives": 0,
        "exactly_equal_pairs": 0,
        "full_psnr": [],
        "foreground_psnr": [],
        "input_ranges": [],
        "target_ranges": [],
        "errors": [],
    }

    for index in indices:
        archive_path = Path(records[index].archive_path)

        try:
            with np.load(archive_path, allow_pickle=True) as archive:
                input_name = (
                    input_key
                    if input_key in archive.files
                    else input_key.removesuffix(".npy")
                )
                target_name = (
                    target_key
                    if target_key in archive.files
                    else target_key.removesuffix(".npy")
                )

                if input_name not in archive.files:
                    report["missing_input_key"] += 1
                    continue
                if target_name not in archive.files:
                    report["missing_target_key"] += 1
                    continue

                corrupted = squeeze_to_2d(
                    archive[input_name],
                    f"verify-corrupted:{archive_path.name}",
                )
                clean = squeeze_to_2d(
                    archive[target_name],
                    f"verify-clean:{archive_path.name}",
                )

            if corrupted.shape != clean.shape:
                report["shape_mismatches"] += 1
                continue

            if (
                not np.isfinite(corrupted).all()
                or not np.isfinite(clean).all()
            ):
                report["nonfinite_archives"] += 1
                continue

            corrupted = normalize_image(
                corrupted,
                normalization,
                f"verify-corrupted:{archive_path.name}",
            )
            clean = normalize_image(
                clean,
                normalization,
                f"verify-clean:{archive_path.name}",
            )

            report["input_ranges"].append(
                [float(corrupted.min()), float(corrupted.max())]
            )
            report["target_ranges"].append(
                [float(clean.min()), float(clean.max())]
            )

            stacked = torch.from_numpy(
                np.stack([corrupted, clean], axis=0)
            ).unsqueeze(0)
            stacked = F.interpolate(
                stacked,
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)

            input_tensor = stacked[:, 0:1]
            target_tensor = stacked[:, 1:2]
            projected = centered_pe_lowfrequency_projection(
                input_tensor[0, 0].numpy(),
                axis=pe_lowfreq_axis,
                keep_ratio=pe_keep_ratio,
            )
            input_tensor = torch.from_numpy(projected).view(1, 1, image_size, image_size)

            if torch.equal(input_tensor, target_tensor):
                report["exactly_equal_pairs"] += 1

            full_psnr = batch_psnr(
                input_tensor,
                target_tensor,
            ).item()
            foreground_psnr = batch_foreground_psnr(
                input_tensor,
                target_tensor,
                metric_threshold,
            ).item()

            report["full_psnr"].append(float(full_psnr))
            report["foreground_psnr"].append(
                float(foreground_psnr)
            )
            report["valid_archives"] += 1

        except Exception as error:
            errors = report["errors"]
            assert isinstance(errors, list)
            if len(errors) < 20:
                errors.append(
                    {
                        "archive": str(archive_path),
                        "error": repr(error),
                    }
                )

    def summarize(values: object) -> Dict[str, float]:
        assert isinstance(values, list)
        numeric = np.asarray(values, dtype=np.float64)
        if numeric.size == 0:
            return {
                "mean": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
            }
        return {
            "mean": float(np.mean(numeric)),
            "min": float(np.min(numeric)),
            "max": float(np.max(numeric)),
        }

    report["full_psnr_summary"] = summarize(
        report["full_psnr"]
    )
    report["foreground_psnr_summary"] = summarize(
        report["foreground_psnr"]
    )

    print("\n" + "-" * 76)
    print(f"[Verify {split_name}] PE low-frequency bridge y -> full clean x0")
    print(
        f"  total={report['total_archives']}, "
        f"checked={report['checked_archives']}, "
        f"valid={report['valid_archives']}"
    )
    print(
        f"  missing corrupted={report['missing_input_key']}, "
        f"missing clean={report['missing_target_key']}, "
        f"shape mismatch={report['shape_mismatches']}, "
        f"nonfinite={report['nonfinite_archives']}"
    )
    print(
        "  exact corrupted==clean pairs="
        f"{report['exactly_equal_pairs']}"
    )

    full_summary = report["full_psnr_summary"]
    foreground_summary = report["foreground_psnr_summary"]
    assert isinstance(full_summary, dict)
    assert isinstance(foreground_summary, dict)

    print(
        "  PE-lowfreq y full PSNR: "
        f"mean={full_summary['mean']:.3f}, "
        f"min={full_summary['min']:.3f}, "
        f"max={full_summary['max']:.3f} dB"
    )
    print(
        "  PE-lowfreq y foreground PSNR: "
        f"mean={foreground_summary['mean']:.3f}, "
        f"min={foreground_summary['min']:.3f}, "
        f"max={foreground_summary['max']:.3f} dB"
    )
    print("-" * 76)

    # Avoid writing huge raw arrays into JSON.
    report.pop("full_psnr", None)
    report.pop("foreground_psnr", None)
    report.pop("input_ranges", None)
    report.pop("target_ranges", None)
    return report


def inspect_dataset(
    name: str,
    dataset: Optional[PrecomputedBridgeDataset],
) -> None:
    if dataset is None:
        print(f"[Inspect] {name}: unavailable")
        return

    print(f"[Inspect] {name}: {len(dataset)} samples")
    if len(dataset) == 0:
        return

    sample = dataset[0]
    input_image = sample["input"]
    target_image = sample["target"]

    print(f"  sample key    : {sample['sample_key']}")
    print(f"  archive       : {sample['archive_path']}")
    print(f"  clean target  : same archive key")
    print(f"  target source : {sample['target_source']}")
    print(
        "  input         : "
        f"shape={tuple(input_image.shape)}, "
        f"range=({input_image.min().item():.5f}, "
        f"{input_image.max().item():.5f})"
    )
    print(
        "  target        : "
        f"shape={tuple(target_image.shape)}, "
        f"range=({target_image.min().item():.5f}, "
        f"{target_image.max().item():.5f})"
    )
    print(
        "  raw corrupted full PSNR: "
        f"{batch_psnr(input_image[None], target_image[None]).item():.3f} dB"
    )
    print(
        "  raw corrupted foreground PSNR: "
        f"{batch_foreground_psnr(input_image[None], target_image[None], 0.02).item():.3f} dB"
    )
    lowfreq = centered_pe_lowfrequency_projection_torch(
        input_image[None], dataset.pe_lowfreq_axis, dataset.pe_keep_ratio
    )
    print(
        "  ACTUAL bridge y full PSNR: "
        f"{batch_psnr(lowfreq, target_image[None]).item():.3f} dB"
    )
    print(
        "  ACTUAL bridge y foreground PSNR: "
        f"{batch_foreground_psnr(lowfreq, target_image[None], 0.02).item():.3f} dB"
    )


def main() -> None:
    args = build_parser().parse_args()

    if args.init_checkpoint is not None and args.resume is not None:
        raise ValueError(
            "--init_checkpoint and --resume cannot be used together. "
            "Use --init_checkpoint for MR-ART fine-tuning."
        )
    if not (0.0 < args.pe_keep_ratio <= 1.0):
        raise ValueError("--pe_keep_ratio must be in (0,1]")
    if args.cv_fold not in {0, 1, 2, 3, 4, 5}:
        raise ValueError("--cv_fold must be 0 or one of 1..5")
    if not (0.0 <= args.high_t_probability <= 1.0):
        raise ValueError("--high_t_probability must be in [0,1]")
    if not (0.0 < args.high_t_min_fraction < 1.0):
        raise ValueError("--high_t_min_fraction must be in (0,1)")
    if not (0.0 < args.endpoint_batch_fraction <= 1.0):
        raise ValueError("--endpoint_batch_fraction must be in (0,1]")
    if not (0.0 < args.ema_decay < 1.0):
        raise ValueError("--ema_decay must be in (0,1)")
    if args.brain_erode < 0:
        raise ValueError("--brain_erode must be >= 0")
    apply_smoke_test_defaults(args)
    set_global_seed(args.seed)

    data_root = args.data_root.expanduser().resolve()
    output_dir = ensure_dir(args.output_dir)
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    sample_dir = ensure_dir(output_dir / "samples")

    print("=" * 84)
    print("LOW-FREQUENCY-ENDPOINT RAW-CONDITION BBDM FULL-X0")
    print(f"source NPZ   : '{args.input_key}' -> PE low-pass -> bridge y")
    print(f"endpoint x0  : SAME NPZ key '{args.target_key}' (full clean)")
    print("External NIfTI targets: DISABLED")
    print("Online motion corruption: DISABLED")
    print(
        f"PE bridge endpoint: axis={args.pe_lowfreq_axis}, "
        f"centered keep ratio={args.pe_keep_ratio:.3f}"
    )
    print("Bridge: PE-low-pass(corrupted) <-> full clean x0")
    print(f"Auxiliary image condition: RAW CORRUPTED ({args.raw_condition_mode})")
    print("U-Net image input: concat[x_t, raw-condition] (+ timestep embedding)")
    print(
        "MR-ART adaptation loss: "
        f"bridge={args.loss_type}, endpoint={args.endpoint_loss_type}*{args.endpoint_loss_weight}, "
        f"SSIM={args.ssim_loss_weight}, edge={args.edge_loss_weight}, "
        f"intensity={args.intensity_loss_weight}"
    )
    print("Original full corrupted image is RETAINED as auxiliary condition")
    print("Network output: complete full-band clean image (not residual)")
    print(f"Inference sampler: {args.sampling_mode}")
    print("Brain mask conditioning: DISABLED; masks are evaluation-only")
    print("Checkpoint loading: PyTorch 2.6 compatible (weights_only=False)")
    print("=" * 84)

    if args.cv_fold != 0:
        records = build_cv_records(
            data_root=data_root,
            severity=args.severity,
            cv_fold=args.cv_fold,
        )
    else:
        records: Dict[str, List[SampleRecord]] = {}
        for split_name in ("train", "val", "test"):
            split_dir = data_root / split_name / args.severity
            records[split_name] = discover_split_records(
                split_dir=split_dir,
            )

        if not records["val"] and records["train"]:
            print(
                "[Data] val folder unavailable; creating a subjectwise "
                "validation split from train."
            )
            records["train"], records["val"] = (
                split_records_subjectwise(
                    records["train"],
                    validation_fraction=args.val_from_train_fraction,
                    seed=args.seed,
                )
            )

    if args.train_mrart_only:
        before = len(records["train"])
        records["train"] = [
            record for record in records["train"]
            if "mrart" in Path(record.archive_path).as_posix().lower().split("/")
        ]
        print(f"[Train filter] MR-ART only: {before} -> {len(records['train'])} samples")
        if not records["train"]:
            raise RuntimeError("--train_mrart_only removed every training sample")

    verification_report: Dict[str, object] = {}
    for split_name in ("train", "val", "test"):
        verification_report[split_name] = (
            verify_same_npz_records(
                split_name=split_name,
                records=records[split_name],
                input_key=args.input_key,
                target_key=args.target_key,
                normalization=args.normalization,
                image_size=args.image_size,
                metric_threshold=args.metric_mask_threshold,
                requested_samples=args.verify_samples,
                pe_lowfreq_axis=args.pe_lowfreq_axis,
                pe_keep_ratio=args.pe_keep_ratio,
            )
        )

    with open(
        output_dir / "pair_verification.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            verification_report,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    train_records_for_dataset = records["train"]
    val_records_for_dataset = subject_balanced_subset_records(
        records["val"], args.eval_samples
    )
    test_records_for_dataset = subject_balanced_subset_records(
        records["test"], args.eval_samples
    )
    print(
        f"[Eval subset] val={len(val_records_for_dataset)} / "
        f"test={len(test_records_for_dataset)} samples, subject-balanced"
    )

    common_dataset_arguments = dict(
        image_size=args.image_size,
        input_key=args.input_key,
        target_key=args.target_key,
        normalization=args.normalization,
        pe_lowfreq_axis=args.pe_lowfreq_axis,
        pe_keep_ratio=args.pe_keep_ratio,
        brain_mask_key=args.brain_mask_key,
    )

    train_dataset = PrecomputedBridgeDataset(
        train_records_for_dataset,
        random_flip=args.random_flip,
        skip_corrupt=True,
        **common_dataset_arguments,
    )
    val_dataset = (
        PrecomputedBridgeDataset(
            val_records_for_dataset,
            random_flip=False,
            **common_dataset_arguments,
        )
        if val_records_for_dataset
        else None
    )
    test_dataset = (
        PrecomputedBridgeDataset(
            test_records_for_dataset,
            random_flip=False,
            **common_dataset_arguments,
        )
        if test_records_for_dataset
        else None
    )

    inspect_dataset("train", train_dataset)
    inspect_dataset("val", val_dataset)
    inspect_dataset("test", test_dataset)

    if val_records_for_dataset:
        mask_present = 0
        for record in val_records_for_dataset:
            try:
                with np.load(record.archive_path, allow_pickle=True) as z:
                    mask_present += int(args.brain_mask_key in z.files)
            except Exception:
                pass
        print(
            f"[Brain mask coverage] val={mask_present}/{len(val_records_for_dataset)} "
            f"key='{args.brain_mask_key}'"
        )
        if mask_present == 0 and not (args.verify_only or args.inspect_only):
            print("[IXI smoke] No brain_mask; using full-image metrics.")

    split_manifest = {
        split_name: [asdict(record) for record in split_records]
        for split_name, split_records in records.items()
    }
    with open(
        output_dir / "paired_samples.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            split_manifest,
            handle,
            indent=2,
            ensure_ascii=False,
        )
    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    if args.verify_only or args.inspect_only:
        print(
            "[Done] pairing verification completed; "
            "training not started."
        )
        print(
            f"  report: {output_dir / 'pair_verification.json'}"
        )
        return

    if len(train_dataset) == 0:
        raise RuntimeError("Training dataset is empty")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")

    pin_memory = device.type == "cuda"
    train_sampler = (
        build_subject_balanced_sampler(train_dataset)
        if args.subject_balanced_train
        else None
    )
    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        sampler=train_sampler,
    )
    val_loader = make_loader(
        val_dataset,
        args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = make_loader(
        test_dataset,
        args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    channel_mults = parse_int_list(args.channel_mults)
    attention_factors = parse_int_list(
        args.attention_downsample_factors
    )

    network = RawConditionUNet(
        base_channels=args.base_channels,
        channel_mults=channel_mults,
        num_res_blocks=args.num_res_blocks,
        attention_downsample_factors=attention_factors,
        dropout=args.dropout,
    )
    bridge = BrownianBridgeDiffusion(
        model=network,
        timesteps=args.timesteps,
        bridge_noise_scale=args.bridge_noise_scale,
        objective=args.objective,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in bridge.parameters()
    )
    print(f"[Model] parameters={parameter_count / 1e6:.2f}M")

    # ------------------------------------------------------------------
    # Fine-tuning initialization.
    # Load only pretrained v11 weights; do NOT inherit optimizer/scheduler
    # state, source epoch, or source best-validation metric.
    # ------------------------------------------------------------------
    if args.init_checkpoint is not None:
        init_path = args.init_checkpoint.expanduser().resolve()
        if not init_path.is_file():
            raise FileNotFoundError(
                f"Initialization checkpoint not found: {init_path}"
            )

        init_checkpoint = torch.load(
            init_path,
            map_location=device,
            weights_only=False,
        )

        if args.init_state == "ema":
            source_state = init_checkpoint.get("ema_model")
            source_name = "ema_model"
            if source_state is None:
                print(
                    "[Init warning] ema_model is unavailable; "
                    "falling back to model"
                )
                source_state = init_checkpoint.get("model")
                source_name = "model"
        else:
            source_state = init_checkpoint.get("model")
            source_name = "model"

        if source_state is None:
            raise KeyError(
                f"No usable model state in checkpoint: {init_path}"
            )

        # V11 has a 1-channel input conv; this real-data variant has 2 channels.
        # Copy the pretrained x_t channel exactly and zero-init the new raw
        # condition channel. All other tensors must remain shape-compatible.
        current_state = bridge.state_dict()
        adapted_state = {}
        for key, current_tensor in current_state.items():
            if key not in source_state:
                raise KeyError(f"Missing pretrained key: {key}")
            source_tensor = source_state[key]
            if source_tensor.shape == current_tensor.shape:
                adapted_state[key] = source_tensor
                continue
            if (
                key == "model.input_conv.weight"
                and source_tensor.ndim == 4
                and source_tensor.shape[1] == 1
                and current_tensor.shape[1] == 2
                and source_tensor.shape[0] == current_tensor.shape[0]
                and source_tensor.shape[2:] == current_tensor.shape[2:]
            ):
                expanded = torch.zeros_like(current_tensor)
                expanded[:, :1] = source_tensor
                adapted_state[key] = expanded
                print(
                    "[Init] expanded model.input_conv.weight 1->2 channels; "
                    "new raw-condition channel zero-initialized"
                )
                continue
            raise RuntimeError(
                f"Incompatible pretrained tensor {key}: "
                f"source={tuple(source_tensor.shape)} current={tuple(current_tensor.shape)}"
            )
        bridge.load_state_dict(adapted_state, strict=True)

        print("=" * 84)
        print("V11 -> MR-ART FINE-TUNE INITIALIZATION")
        print(f"checkpoint : {init_path}")
        print(f"state      : {source_name}")
        print(f"src epoch  : {init_checkpoint.get('epoch', 'unknown')}")
        print(
            "src best   : "
            f"{init_checkpoint.get('best_val_psnr', 'unknown')}"
        )

        source_args = init_checkpoint.get("args", {})
        if isinstance(source_args, dict):
            keys_to_report = (
                "image_size",
                "pe_lowfreq_axis",
                "pe_keep_ratio",
                "timesteps",
                "bridge_noise_scale",
                "objective",
                "base_channels",
                "channel_mults",
                "num_res_blocks",
                "attention_downsample_factors",
                "raw_condition_mode",
            )
            for key in keys_to_report:
                if key in source_args:
                    print(f"src {key:<28}: {source_args[key]}")

        print("optimizer  : RESET")
        print("scheduler  : RESET")
        print("epoch      : RESET -> 1")
        print("best val   : RESET")
        print("=" * 84)

    optimizer = torch.optim.AdamW(
        bridge.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            args.amp
            and args.amp_dtype == "fp16"
            and device.type == "cuda"
        ),
    )
    print(
        f"[AMP] enabled={args.amp and device.type == 'cuda'}, "
        f"dtype={args.amp_dtype}, grad_scaler={scaler.is_enabled()}"
    )
    ema = ModelEMA(bridge, decay=args.ema_decay)
    print(f"[EMA] decay={args.ema_decay}")

    start_epoch = 1
    best_val_psnr = -float("inf")

    if args.resume is not None:
        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )
        bridge.load_state_dict(checkpoint["model"])
        if checkpoint.get("ema_model") is not None:
            ema.module.load_state_dict(checkpoint["ema_model"])
            ema.updates = int(checkpoint.get("ema_updates", 0))
        else:
            ema.module.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_psnr = float(
            checkpoint.get(
                "best_val_psnr",
                -float("inf"),
            )
        )
        print(
            f"[Resume] {args.resume} -> epoch {start_epoch}"
        )

    history_path = output_dir / "history.jsonl"

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        assert train_loader is not None
        train_stats = train_one_epoch(
            bridge,
            train_loader,
            optimizer,
            scaler,
            device,
            args,
            epoch,
            ema=ema,
        )
        val_stats = evaluate(
            ema.module,
            val_loader,
            device,
            args,
            split_name="val",
            sample_dir=sample_dir,
            epoch=epoch,
        )

        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - epoch_start,
            "train": asdict(train_stats),
            "val": asdict(val_stats),
        }
        with open(
            history_path,
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_stats.loss:.6f} "
            f"val_brain_psnr="
            f"{val_stats.output_brain_psnr:.3f} "
            f"time={record['seconds']:.1f}s"
        )

        save_checkpoint(
            checkpoint_dir / "last.pt",
            bridge,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_val_psnr,
            args,
            ema=ema,
        )

        # Primary model selection is FreeSurfer brain-only validation PSNR.
        # Keep best_val_psnr.pt as a compatibility alias for existing test scripts.
        metric = val_stats.output_full_psnr
        if np.isfinite(metric) and metric > best_val_psnr:
            best_val_psnr = metric
            for best_name in ("best_val_psnr.pt", "best_val_brain_psnr.pt"):
                save_checkpoint(
                    checkpoint_dir / best_name,
                    bridge,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_val_psnr,
                    args,
                    ema=ema,
                )
            print(
                f"[Best] FULL val PSNR="
                f"{best_val_psnr:.3f} dB"
            )

        if epoch % args.save_every == 0:
            save_checkpoint(
                checkpoint_dir / f"epoch_{epoch:04d}.pt",
                bridge,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_psnr,
                args,
                ema=ema,
            )

    best_path = checkpoint_dir / "best_val_psnr.pt"
    if best_path.is_file():
        checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False,
        )
        bridge.load_state_dict(checkpoint["model"])
        if checkpoint.get("ema_model") is not None:
            ema.module.load_state_dict(checkpoint["ema_model"])
            ema.updates = int(checkpoint.get("ema_updates", 0))
        else:
            ema.module.load_state_dict(checkpoint["model"])
        print(f"[Test] Loaded best EMA checkpoint: {best_path}")

    test_stats = evaluate(
        ema.module,
        test_loader,
        device,
        args,
        split_name="test",
        sample_dir=sample_dir,
        epoch=args.epochs,
    )
    with open(
        output_dir / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            asdict(test_stats),
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print("[Done]")
    print(f"  output       : {output_dir}")
    print(f"  best ckpt    : {best_path}")
    print(f"  test metrics : {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
