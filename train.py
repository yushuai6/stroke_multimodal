# train.py

import os
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_curve,
)

import config
from dataset import create_folds, StrokeDataset
from model import CNNTransformerHybrid


def get_pos_weight(labels):
    """Calculate fold-specific positive-class weight."""
    labels = np.asarray(labels, dtype=np.float32)

    pos = labels.sum()
    neg = len(labels) - pos

    if pos == 0:
        print("[WARNING] No positive cases. pos_weight set to 1.")
        return torch.tensor(
            [1.0],
            device=config.DEVICE,
        )

    return torch.tensor(
        [neg / (pos + 1e-6)],
        device=config.DEVICE,
    )


def make_ordinal_targets(raw_mrs, device):
    """Create cumulative mRS > 0 to mRS > 5 targets."""
    raw_mrs = raw_mrs.view(-1).long().to(device)

    thresholds = torch.arange(
        config.ORDINAL_NUM_THRESHOLDS,
        device=device,
        dtype=torch.long,
    ).view(1, -1)

    return (
        raw_mrs.view(-1, 1) > thresholds
    ).float()


def auc_safe(y_true, y_prob):
    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)

    if len(np.unique(y_true)) < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y_true,
            y_prob,
        )
    )


def get_youden_threshold(y_true, y_prob):
    """Return the threshold maximizing the Youden index."""
    y_true = np.asarray(
        y_true
    ).reshape(-1).astype(int)

    y_prob = np.asarray(
        y_prob
    ).reshape(-1)

    if len(np.unique(y_true)) < 2:
        return 0.5, float("nan")

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob,
    )

    youden_values = tpr - fpr

    finite_mask = np.isfinite(thresholds)

    if not np.any(finite_mask):
        return 0.5, float("nan")

    finite_indices = np.where(
        finite_mask
    )[0]

    best_local_idx = np.argmax(
        youden_values[finite_mask]
    )

    best_idx = finite_indices[
        best_local_idx
    ]

    return (
        float(thresholds[best_idx]),
        float(youden_values[best_idx]),
    )


def binary_metrics(
    y_true,
    y_prob,
    threshold=None,
):
    y_true = np.asarray(
        y_true
    ).reshape(-1).astype(int)

    y_prob = np.asarray(
        y_prob
    ).reshape(-1)

    if threshold is None:
        threshold, youden_index = (
            get_youden_threshold(
                y_true,
                y_prob,
            )
        )
    else:
        threshold = float(threshold)
        youden_index = float("nan")

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    auc = auc_safe(
        y_true,
        y_prob,
    )

    acc = accuracy_score(
        y_true,
        y_pred,
    )

    bacc = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (
        tp + fn + 1e-6
    )

    specificity = tn / (
        tn + fp + 1e-6
    )

    return {
        "auc": float(auc),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "threshold": float(threshold),
        "youden_index": float(youden_index),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def print_metrics(prefix, metrics):
    print(
        f"{prefix} | "
        f"AUC {metrics['auc']:.4f} | "
        f"ACC {metrics['accuracy']:.4f} | "
        f"BACC {metrics['balanced_accuracy']:.4f} | "
        f"SEN {metrics['sensitivity']:.4f} | "
        f"SPE {metrics['specificity']:.4f} | "
        f"THR {metrics['threshold']:.4f} | "
        f"TN {metrics['tn']} "
        f"FP {metrics['fp']} "
        f"FN {metrics['fn']} "
        f"TP {metrics['tp']}"
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    binary_criterion,
    ordinal_criterion,
    scaler=None,
):
    model.train()
    total_loss = 0.0

    use_amp = bool(
        config.USE_AMP
        and config.DEVICE.type == "cuda"
    )

    for x, y, raw_mrs, _ in loader:
        x = x.to(
            config.DEVICE,
            non_blocking=True,
        )

        y = y.to(
            config.DEVICE,
            non_blocking=True,
        )

        raw_mrs = raw_mrs.to(
            config.DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        if use_amp:
            with torch.amp.autocast("cuda"):
                if config.USE_ORDINAL_AUX:
                    logits, ordinal_logits = model(
                        x,
                        return_ordinal=True,
                    )

                    binary_loss = binary_criterion(
                        logits,
                        y,
                    )

                    ordinal_targets = make_ordinal_targets(
                        raw_mrs,
                        ordinal_logits.device,
                    )

                    ordinal_loss = ordinal_criterion(
                        ordinal_logits,
                        ordinal_targets,
                    )

                    loss = (
                        binary_loss
                        + config.ORDINAL_LOSS_WEIGHT
                        * ordinal_loss
                    )

                else:
                    logits = model(x)

                    loss = binary_criterion(
                        logits,
                        y,
                    )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected."
                )

            scaler.scale(loss).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.GRAD_CLIP_NORM,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

        else:
            if config.USE_ORDINAL_AUX:
                logits, ordinal_logits = model(
                    x,
                    return_ordinal=True,
                )

                binary_loss = binary_criterion(
                    logits,
                    y,
                )

                ordinal_targets = make_ordinal_targets(
                    raw_mrs,
                    ordinal_logits.device,
                )

                ordinal_loss = ordinal_criterion(
                    ordinal_logits,
                    ordinal_targets,
                )

                loss = (
                    binary_loss
                    + config.ORDINAL_LOSS_WEIGHT
                    * ordinal_loss
                )

            else:
                logits = model(x)

                loss = binary_criterion(
                    logits,
                    y,
                )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.GRAD_CLIP_NORM,
            )

            optimizer.step()

        total_loss += loss.item()

    return total_loss / max(
        len(loader),
        1,
    )


@torch.no_grad()
def predict_probs(model, loader):
    model.eval()

    probs = []
    targets = []
    raw_mrs_all = []
    case_names_all = []

    for x, y, raw_mrs, case_names in loader:
        x = x.to(
            config.DEVICE,
            non_blocking=True,
        )

        logits = model(x)
        p = torch.sigmoid(logits)

        probs.append(
            p.cpu().numpy()
        )

        targets.append(
            y.numpy()
        )

        raw_mrs_all.append(
            raw_mrs.numpy()
        )

        case_names_all.extend(
            list(case_names)
        )

    probs = np.concatenate(
        probs
    ).reshape(-1)

    targets = np.concatenate(
        targets
    ).reshape(-1)

    raw_mrs_all = np.concatenate(
        raw_mrs_all
    ).reshape(-1)

    return (
        probs,
        targets,
        raw_mrs_all,
        case_names_all,
    )


def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=(
            config.DEVICE.type == "cuda"
        ),
        drop_last=False,
    )


def main():
    config.set_seed(
        config.RANDOM_SEED
    )

    (
        folds,
        label_dict,
        raw_mrs_dict,
        train_cases,
        external_cases,
    ) = create_folds()

    fold_best_aucs = []
    fold_states = []
    external_predictions_all_folds = []

    oof_records = []
    fold_metric_records = []

    print(
        "\n========== 5-FOLD TRAINING ==========\n"
    )

    print(
        f"[INFO] Modalities: "
        f"{config.MODALITIES}"
    )

    print(
        f"[INFO] Input shape [C,Z,Y,X]: "
        f"{config.EXPECTED_NPY_SHAPE}"
    )

    print(
        f"[INFO] Train cases: "
        f"{len(train_cases)}"
    )

    print(
        f"[INFO] External cases: "
        f"{len(external_cases)}"
    )

    print(
        f"[INFO] Ordinal auxiliary loss: "
        f"{config.USE_ORDINAL_AUX}"
    )

    print(
        f"[INFO] Ordinal loss weight: "
        f"{config.ORDINAL_LOSS_WEIGHT}"
    )

    external_loader = None

    if external_cases:
        external_ds = StrokeDataset(
            external_cases,
            label_dict,
            raw_mrs_dict,
        )

        external_loader = make_loader(
            external_ds,
            shuffle=False,
        )

    for fold_idx, (
        fold_train_cases,
        fold_val_cases,
    ) in enumerate(
        folds,
        start=1,
    ):
        print(
            f"\n----- Fold "
            f"{fold_idx}/{len(folds)} -----"
        )

        print(
            f"Train: {len(fold_train_cases)} | "
            f"Val: {len(fold_val_cases)}"
        )

        train_labels = [
            label_dict[c]
            for c in fold_train_cases
        ]

        val_labels = [
            label_dict[c]
            for c in fold_val_cases
        ]

        print(
            f"Train counts: "
            f"neg={train_labels.count(0)}, "
            f"pos={train_labels.count(1)}"
        )

        print(
            f"Val counts: "
            f"neg={val_labels.count(0)}, "
            f"pos={val_labels.count(1)}"
        )

        pos_w = get_pos_weight(
            train_labels
        )

        print(
            f"pos_weight: "
            f"{pos_w.item():.4f}"
        )

        train_ds = StrokeDataset(
            fold_train_cases,
            label_dict,
            raw_mrs_dict,
        )

        val_ds = StrokeDataset(
            fold_val_cases,
            label_dict,
            raw_mrs_dict,
        )

        train_loader = make_loader(
            train_ds,
            shuffle=True,
        )

        val_loader = make_loader(
            val_ds,
            shuffle=False,
        )

        model = CNNTransformerHybrid().to(
            config.DEVICE
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LR,
            weight_decay=config.WEIGHT_DECAY,
        )

        binary_criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_w
        )

        ordinal_criterion = (
            nn.BCEWithLogitsLoss()
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(
                config.USE_AMP
                and config.DEVICE.type == "cuda"
            ),
        )

        best_auc = -1.0
        best_state = None
        best_epoch = -1
        patience_counter = 0

        for epoch in range(
            1,
            config.EPOCHS + 1,
        ):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                binary_criterion=binary_criterion,
                ordinal_criterion=ordinal_criterion,
                scaler=scaler,
            )

            (
                val_probs,
                val_targets,
                _,
                _,
            ) = predict_probs(
                model,
                val_loader,
            )

            val_metrics = binary_metrics(
                val_targets,
                val_probs,
            )

            print(
                f"Epoch {epoch:03d} | "
                f"Loss {train_loss:.4f} | "
                f"Val AUC {val_metrics['auc']:.4f}"
            )

            val_auc = val_metrics[
                "auc"
            ]

            if (
                val_auc
                > best_auc
                + config.MIN_DELTA
            ):
                best_auc = val_auc
                best_state = copy.deepcopy(
                    model.state_dict()
                )

                best_epoch = epoch
                patience_counter = 0

            else:
                patience_counter += 1

            if (
                config.EARLY_STOPPING
                and patience_counter
                >= config.PATIENCE
            ):
                print(
                    f"Early stopping at "
                    f"epoch {epoch}."
                )
                break

        if best_state is None:
            raise RuntimeError(
                f"Fold {fold_idx}: "
                "best_state is None."
            )

        fold_best_aucs.append(
            best_auc
        )

        fold_states.append(
            best_state
        )

        model.load_state_dict(
            best_state
        )

        (
            val_probs,
            val_targets,
            val_raw_mrs,
            val_case_names,
        ) = predict_probs(
            model,
            val_loader,
        )

        val_metrics = binary_metrics(
            val_targets,
            val_probs,
        )

        print_metrics(
            f"Fold {fold_idx} "
            f"best epoch {best_epoch} OOF",
            val_metrics,
        )

        fold_metric_records.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_auc": best_auc,
                **val_metrics,
            }
        )

        for (
            case,
            raw_mrs,
            label,
            prob,
        ) in zip(
            val_case_names,
            val_raw_mrs,
            val_targets,
            val_probs,
        ):
            oof_records.append(
                {
                    "caseid": case.replace(
                        ".npy",
                        "",
                    ),
                    "raw_mrs": int(raw_mrs),
                    "label": int(label),
                    "dl_prob": float(prob),
                    "fold": fold_idx,
                }
            )

        if external_loader is not None:
            (
                ext_probs,
                _,
                _,
                _,
            ) = predict_probs(
                model,
                external_loader,
            )

            external_predictions_all_folds.append(
                ext_probs
            )

    print(
        "\n========== OOF EVALUATION ==========\n"
    )

    oof_df = pd.DataFrame(
        oof_records
    )

    oof_df = oof_df.sort_values(
        "caseid"
    ).reset_index(
        drop=True
    )

    oof_metrics = binary_metrics(
        oof_df["label"].values,
        oof_df["dl_prob"].values,
    )

    print_metrics(
        "OOF",
        oof_metrics,
    )

    oof_path = os.path.join(
        config.SAVE_DIR,
        "image_oof_predictions.csv",
    )

    oof_df.to_csv(
        oof_path,
        index=False,
    )

    print(
        "Saved OOF predictions:",
        oof_path,
    )

    external_metrics = None

    if (
        external_loader is not None
        and external_predictions_all_folds
    ):
        print(
            "\n========== EXTERNAL EVALUATION ==========\n"
        )

        external_predictions_all_folds = (
            np.stack(
                external_predictions_all_folds,
                axis=0,
            )
        )

        ensemble_external_probs = np.mean(
            external_predictions_all_folds,
            axis=0,
        )

        (
            _,
            external_targets,
            external_raw_mrs,
            external_case_names,
        ) = predict_probs(
            model,
            external_loader,
        )

        # Apply the OOF-derived threshold unchanged.
        external_metrics = binary_metrics(
            external_targets,
            ensemble_external_probs,
            threshold=oof_metrics["threshold"],
        )

        print_metrics(
            "External ensemble",
            external_metrics,
        )

        external_df = pd.DataFrame(
            {
                "caseid": [
                    c.replace(".npy", "")
                    for c in external_case_names
                ],
                "raw_mrs": (
                    external_raw_mrs.astype(int)
                ),
                "label": (
                    external_targets.astype(int)
                ),
                "dl_prob": (
                    ensemble_external_probs.astype(
                        float
                    )
                ),
            }
        )

        external_path = os.path.join(
            config.SAVE_DIR,
            "image_external_predictions.csv",
        )

        external_df.to_csv(
            external_path,
            index=False,
        )

        print(
            "Saved external predictions:",
            external_path,
        )

    fold_metrics_df = pd.DataFrame(
        fold_metric_records
    )

    fold_metrics_path = os.path.join(
        config.SAVE_DIR,
        "fold_metrics.csv",
    )

    fold_metrics_df.to_csv(
        fold_metrics_path,
        index=False,
    )

    print(
        "Saved fold metrics:",
        fold_metrics_path,
    )

    ensemble_path = os.path.join(
        config.SAVE_DIR,
        "ensemble_model.pth",
    )

    torch.save(
        {
            "model_type": "CNNTransformerHybrid",
            "trained_from_scratch": True,
            "use_ordinal_aux": config.USE_ORDINAL_AUX,
            "ordinal_num_thresholds": (
                config.ORDINAL_NUM_THRESHOLDS
            ),
            "ordinal_loss_weight": (
                config.ORDINAL_LOSS_WEIGHT
            ),
            "num_folds": len(
                fold_states
            ),
            "modalities": config.MODALITIES,
            "channel_order": config.CHANNEL_ORDER,
            "expected_npy_shape": (
                config.EXPECTED_NPY_SHAPE
            ),
            "positive_mrs_threshold": (
                config.POSITIVE_MRS_THRESHOLD
            ),
            "fold_states": fold_states,
            "fold_best_aucs": fold_best_aucs,
            "oof_threshold": (
                oof_metrics["threshold"]
            ),
            "oof_metrics": oof_metrics,
            "external_metrics": external_metrics,
        },
        ensemble_path,
    )

    print(
        "Saved ensemble model:",
        ensemble_path,
    )

    return {
        "mean_fold_auc": float(
            np.nanmean(
                fold_best_aucs
            )
        ),
        "fold_aucs": fold_best_aucs,
        "oof_auc": oof_metrics["auc"],
        "oof_youden_threshold": (
            oof_metrics["threshold"]
        ),
        "external_auc": (
            None
            if external_metrics is None
            else external_metrics["auc"]
        ),
        "external_threshold": (
            None
            if external_metrics is None
            else external_metrics["threshold"]
        ),
        "num_train_cases": len(
            train_cases
        ),
        "num_external_cases": len(
            external_cases
        ),
    }


if __name__ == "__main__":
    main()