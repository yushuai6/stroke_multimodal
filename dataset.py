# dataset.py

import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold

import config


def _normalize_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def _normalize_split_value(x):
    return _normalize_text(x).lower()


def _resolve_column(df, candidates, required_name):
    """Resolve a column name from candidate names."""
    col_map = {str(c).strip().lower(): c for c in df.columns}

    for cand in candidates:
        key = str(cand).strip().lower()
        if key in col_map:
            return col_map[key]

    raise ValueError(
        f"Excel missing required column for {required_name}. "
        f"Tried: {candidates}. Available columns: {list(df.columns)}"
    )


def _caseid_to_npy_filename(caseid):
    """Convert case ID to NPY filename."""
    caseid = _normalize_text(caseid)

    if caseid.endswith(".npy"):
        return caseid

    return caseid + ".npy"


def _parse_raw_mrs(x):
    """Parse raw mRS from 0 to 6."""
    val = pd.to_numeric(x, errors="coerce")

    if pd.isna(val):
        return None

    val = int(val)

    if val < 0 or val > 6:
        return None

    return val


def raw_mrs_to_binary(raw_mrs):
    # mRS 0-2: favorable; mRS 3-6: unfavorable
    return int(raw_mrs >= config.POSITIVE_MRS_THRESHOLD)


def get_npy_path(case_name):
    return os.path.join(config.PREPROCESSED_NPY_ROOT, case_name)


def case_exists_npy(case_name):
    return os.path.exists(get_npy_path(case_name))


def load_metadata():
    """Load labels, raw mRS, and split information."""
    df = pd.read_excel(config.LABEL_XLSX)

    col_caseid = _resolve_column(
        df,
        config.COL_CASEID_CANDIDATES,
        "case ID",
    )
    col_raw_mrs = _resolve_column(
        df,
        config.COL_RAW_MRS_CANDIDATES,
        "raw 90-day mRS",
    )
    col_split = _resolve_column(
        df,
        config.COL_SPLIT_CANDIDATES,
        "split",
    )

    label_dict = {}
    raw_mrs_dict = {}
    split_dict = {}

    skipped_missing_caseid = 0
    skipped_missing_mrs = 0

    for _, row in df.iterrows():
        caseid = _normalize_text(row[col_caseid])

        if caseid == "":
            skipped_missing_caseid += 1
            continue

        raw_mrs = _parse_raw_mrs(row[col_raw_mrs])

        if raw_mrs is None:
            skipped_missing_mrs += 1
            continue

        case_name = _caseid_to_npy_filename(caseid)
        split = _normalize_split_value(row[col_split])
        binary_label = raw_mrs_to_binary(raw_mrs)

        label_dict[case_name] = binary_label
        raw_mrs_dict[case_name] = raw_mrs
        split_dict[case_name] = split

    print(f"[INFO] Loaded metadata cases: {len(label_dict)}")
    print(f"[INFO] Skipped missing/invalid case ID: {skipped_missing_caseid}")
    print(f"[INFO] Skipped missing/invalid raw mRS: {skipped_missing_mrs}")

    return label_dict, raw_mrs_dict, split_dict


def collect_cases_by_split(label_dict, raw_mrs_dict, split_dict):
    train_cases = []
    external_cases = []
    missing_cases = []

    for case_name in label_dict:
        split = split_dict.get(case_name, "")

        if split in config.TRAIN_POOL_SPLITS:
            if case_exists_npy(case_name):
                train_cases.append(case_name)
            else:
                missing_cases.append(case_name)

        elif split in config.EXTERNAL_TEST_SPLITS:
            if case_exists_npy(case_name):
                external_cases.append(case_name)
            else:
                missing_cases.append(case_name)

    train_cases = sorted(train_cases)
    external_cases = sorted(external_cases)

    print(f"[INFO] Train-pool NPY cases: {len(train_cases)}")
    print(f"[INFO] External-test NPY cases: {len(external_cases)}")
    print(f"[INFO] Cases skipped due to missing NPY file: {len(missing_cases)}")

    print("[INFO] Train raw mRS distribution:")
    print(
        dict(
            sorted(
                Counter(
                    raw_mrs_dict[c]
                    for c in train_cases
                ).items()
            )
        )
    )

    print("[INFO] Train binary label distribution:")
    print(
        dict(
            sorted(
                Counter(
                    label_dict[c]
                    for c in train_cases
                ).items()
            )
        )
    )

    print("[INFO] External raw mRS distribution:")
    print(
        dict(
            sorted(
                Counter(
                    raw_mrs_dict[c]
                    for c in external_cases
                ).items()
            )
        )
    )

    print("[INFO] External binary label distribution:")
    print(
        dict(
            sorted(
                Counter(
                    label_dict[c]
                    for c in external_cases
                ).items()
            )
        )
    )

    return train_cases, external_cases


def create_folds():
    """Create raw-mRS-stratified cross-validation folds."""
    label_dict, raw_mrs_dict, split_dict = load_metadata()

    train_cases, external_cases = collect_cases_by_split(
        label_dict,
        raw_mrs_dict,
        split_dict,
    )

    if len(train_cases) == 0:
        raise RuntimeError(
            "No train cases found. Check split labels and NPY root."
        )

    if len(external_cases) == 0:
        print(
            "[WARNING] No external cases found. "
            "Check split labels and NPY root."
        )

    raw_mrs_labels = np.array(
        [raw_mrs_dict[c] for c in train_cases],
        dtype=np.int64,
    )

    raw_counts = Counter(raw_mrs_labels)
    min_raw_count = min(raw_counts.values())

    if min_raw_count < config.NUM_FOLDS:
        raise ValueError(
            f"Cannot perform {config.NUM_FOLDS}-fold StratifiedKFold "
            f"using raw mRS. At least one raw mRS class has only "
            f"{min_raw_count} cases. Raw mRS counts: "
            f"{dict(sorted(raw_counts.items()))}. "
            f"Reduce NUM_FOLDS or merge rare mRS classes."
        )

    skf = StratifiedKFold(
        n_splits=config.NUM_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )

    folds = []

    for tr_idx, va_idx in skf.split(
        train_cases,
        raw_mrs_labels,
    ):
        fold_train_cases = [
            train_cases[i]
            for i in tr_idx
        ]
        fold_val_cases = [
            train_cases[i]
            for i in va_idx
        ]

        folds.append(
            (
                fold_train_cases,
                fold_val_cases,
            )
        )

    return (
        folds,
        label_dict,
        raw_mrs_dict,
        train_cases,
        external_cases,
    )


class StrokeDataset(Dataset):
    def __init__(
        self,
        case_list,
        label_dict,
        raw_mrs_dict,
    ):
        self.case_list = case_list
        self.label_dict = label_dict
        self.raw_mrs_dict = raw_mrs_dict
        self.root = config.PREPROCESSED_NPY_ROOT

    def __len__(self):
        return len(self.case_list)

    def __getitem__(self, idx):
        case = self.case_list[idx]
        path = os.path.join(self.root, case)

        arr = np.load(path).astype(np.float32)

        if arr.shape != config.EXPECTED_NPY_SHAPE:
            raise ValueError(
                f"Unexpected NPY shape for {case}: "
                f"got {arr.shape}, expected {config.EXPECTED_NPY_SHAPE}. "
                f"Expected tensor format is [C, Z, Y, X]."
            )

        if not np.isfinite(arr).all():
            arr = np.nan_to_num(
                arr,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32)

        x = torch.from_numpy(arr).float()

        y = torch.tensor(
            [self.label_dict[case]],
            dtype=torch.float32,
        )

        raw_mrs = torch.tensor(
            [self.raw_mrs_dict[case]],
            dtype=torch.long,
        )

        return x, y, raw_mrs, case