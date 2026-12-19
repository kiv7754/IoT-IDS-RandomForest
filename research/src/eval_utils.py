"""Các hàm đánh giá toàn diện mô hình IDS (34 lớp, 7 nhóm tấn công, Nhị phân, 3 loại lỗi, biểu đồ 300 DPI)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from .attack_groups import GROUP_ORDER, is_benign_label, map_label_to_group


def measure_inference_time(
    model: Any,
    X: pd.DataFrame,
    n_repeats: int = 5,
    warmup: bool = True,
) -> dict[str, float]:
    """Đo thời gian suy luận chính xác: có khởi động (warmup) và chạy lặp nhiều lần."""
    if warmup:
        _ = model.predict(X.iloc[: min(1000, len(X))])

    times = []
    for _ in range(n_repeats):
        t0 = perf_counter()
        _ = model.predict(X)
        times.append(perf_counter() - t0)

    mean_sec = float(np.mean(times))
    std_sec = float(np.std(times))
    ms_per_1k = mean_sec * 1000.0 / (len(X) / 1000.0)
    return {
        "n_samples": int(len(X)),
        "n_repeats": int(n_repeats),
        "mean_sec": round(mean_sec, 4),
        "std_sec": round(std_sec, 4),
        "ms_per_1000_samples": round(ms_per_1k, 4),
        "samples_per_sec": round(len(X) / max(mean_sec, 1e-9), 1),
    }


def evaluate_ids_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, Any]:
    """
    Đánh giá đầy đủ bài toán phát hiện xâm nhập (IDS):
    - Đa lớp (34 lớp): Accuracy, Macro/Weighted Precision/Recall/F1, bảng từng lớp kèm Support.
    - Nhóm tấn công (7 nhóm + BENIGN): tổng hợp độ chính xác từng nhóm theo đề cương.
    - Nhị phân (BENIGN vs ATTACK): Binary Accuracy, Detection Rate, False Positive Rate (FPR).
    - Phân tách 3 dạng lỗi:
        1) Đúng là tấn công nhưng sai loại tấn công (Attack-to-Attack Misclassification)
        2) Bỏ sót tấn công thành BENIGN (Missed Attack / False Negative)
        3) Báo động giả BENIGN thành tấn công (False Alarm / False Positive)
    """
    classes = list(label_encoder.classes_)
    true_names = label_encoder.inverse_transform(y_true)
    pred_names = label_encoder.inverse_transform(y_pred)

    # 1. Chỉ số đa lớp (34 lớp)
    multiclass_metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro_Precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Macro_Recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Weighted_Precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Weighted_Recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Weighted_F1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    rep_dict = classification_report(
        y_true,
        y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for cname in classes:
        r = rep_dict[cname]
        per_class_rows.append(
            {
                "Label": cname,
                "Group": map_label_to_group(cname),
                "Precision": round(float(r["precision"]), 4),
                "Recall": round(float(r["recall"]), 4),
                "F1_Score": round(float(r["f1-score"]), 4),
                "Support": int(r["support"]),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    # 2. Quy đổi sang 7 nhóm tấn công + BENIGN
    true_groups = np.array([map_label_to_group(n) for n in true_names])
    pred_groups = np.array([map_label_to_group(n) for n in pred_names])
    present_groups = [g for g in GROUP_ORDER if g in set(true_groups) | set(pred_groups)]

    group_rep = classification_report(
        true_groups,
        pred_groups,
        labels=present_groups,
        output_dict=True,
        zero_division=0,
    )
    per_group_rows = []
    for g in present_groups:
        r = group_rep[g]
        per_group_rows.append(
            {
                "Group": g,
                "Precision": round(float(r["precision"]), 4),
                "Recall": round(float(r["recall"]), 4),
                "F1_Score": round(float(r["f1-score"]), 4),
                "Support": int(r["support"]),
            }
        )
    per_group_df = pd.DataFrame(per_group_rows)
    group_accuracy = float(accuracy_score(true_groups, pred_groups))
    group_macro_f1 = float(f1_score(true_groups, pred_groups, labels=present_groups, average="macro", zero_division=0))

    # 3. Đánh giá nhị phân: 0 = BENIGN, 1 = ATTACK
    y_true_bin = np.array([0 if is_benign_label(n) else 1 for n in true_names], dtype=np.int32)
    y_pred_bin = np.array([0 if is_benign_label(n) else 1 for n in pred_names], dtype=np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    binary_acc = float((tp + tn) / (tp + tn + fp + fn))
    detection_rate = float(tp / max(tp + fn, 1))
    fpr = float(fp / max(fp + tn, 1))
    binary_precision = float(tp / max(tp + fp, 1))
    binary_f1 = float(2 * tp / max(2 * tp + fp + fn, 1))

    binary_metrics = {
        "Binary_Accuracy": binary_acc,
        "Detection_Rate_Recall_Attack": detection_rate,
        "False_Positive_Rate_FPR": fpr,
        "Binary_Precision_Attack": binary_precision,
        "Binary_F1_Attack": binary_f1,
        "TN_Benign_Correct": int(tn),
        "FP_False_Alarm": int(fp),
        "FN_Missed_Attack": int(fn),
        "TP_Attack_Detected": int(tp),
    }

    # 4. Phân tách 3 dạng lỗi trong bài toán IDS
    total_n = len(y_true)
    wrong_mask = y_true != y_pred
    total_errors = int(wrong_mask.sum())

    attack_to_attack_err = int(((y_true_bin == 1) & (y_pred_bin == 1) & wrong_mask).sum())
    missed_attack_err = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    false_alarm_err = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    assert attack_to_attack_err + missed_attack_err + false_alarm_err == total_errors

    error_breakdown = {
        "Total_Samples": int(total_n),
        "Total_Errors": total_errors,
        "Attack_Detected_Wrong_Type": attack_to_attack_err,
        "Attack_Detected_Wrong_Type_Pct": round(attack_to_attack_err * 100.0 / total_n, 4),
        "Missed_Attack_As_Benign": missed_attack_err,
        "Missed_Attack_As_Benign_Pct": round(missed_attack_err * 100.0 / total_n, 4),
        "False_Alarm_Benign_As_Attack": false_alarm_err,
        "False_Alarm_Benign_As_Attack_Pct": round(false_alarm_err * 100.0 / total_n, 4),
    }

    # 5. Top các cặp lớp bị nhầm lẫn nhiều nhất
    err_df = pd.DataFrame({"True_Label": true_names[wrong_mask], "Pred_Label": pred_names[wrong_mask]})
    if len(err_df) > 0:
        top_confusions = (
            err_df.groupby(["True_Label", "Pred_Label"])
            .size()
            .reset_index(name="Count")
            .sort_values("Count", ascending=False)
            .head(20)
            .reset_index(drop=True)
        )
    else:
        top_confusions = pd.DataFrame(columns=["True_Label", "Pred_Label", "Count"])

    return {
        "multiclass_metrics": multiclass_metrics,
        "group_accuracy": group_accuracy,
        "group_macro_f1": group_macro_f1,
        "binary_metrics": binary_metrics,
        "error_breakdown": error_breakdown,
        "per_class_df": per_class_df,
        "per_group_df": per_group_df,
        "top_confusions_df": top_confusions,
        "group_labels": present_groups,
        "group_cm": confusion_matrix(true_groups, pred_groups, labels=present_groups),
        "binary_cm": np.array([[tn, fp], [fn, tp]], dtype=np.int64),
    }


def plot_binary_and_group_cm(
    binary_cm: np.ndarray,
    group_cm: np.ndarray,
    group_labels: list[str],
    out_binary_path: Path,
    out_group_path: Path,
) -> None:
    """Vẽ và lưu Confusion Matrix nhị phân và theo 7 nhóm tấn công + BENIGN ở 300 DPI."""
    # Biểu đồ 1: Nhị phân
    fig, ax = plt.subplots(figsize=(6, 5))
    bin_norm = binary_cm.astype(float) / np.maximum(binary_cm.sum(axis=1, keepdims=True), 1)
    annot = np.array(
        [[f"{binary_cm[i, j]:,}\n({bin_norm[i, j]*100:.2f}%)" for j in range(2)] for i in range(2)]
    )
    sns.heatmap(
        bin_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=["BENIGN", "ATTACK"],
        yticklabels=["BENIGN", "ATTACK"],
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Ma trận nhầm lẫn nhị phân — Random Forest (Tập Test)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    fig.tight_layout()
    out_binary_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_binary_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Biểu đồ 2: 7 nhóm tấn công + BENIGN (chuẩn hóa theo hàng)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    grp_norm = group_cm.astype(float) / np.maximum(group_cm.sum(axis=1, keepdims=True), 1)
    annot_g = np.array(
        [
            [f"{grp_norm[i, j]*100:.1f}%\n({group_cm[i, j]:,})" if group_cm[i, j] > 0 else "0" for j in range(len(group_labels))]
            for i in range(len(group_labels))
        ]
    )
    sns.heatmap(
        grp_norm,
        annot=annot_g,
        fmt="",
        cmap="YlGnBu",
        xticklabels=group_labels,
        yticklabels=group_labels,
        vmin=0,
        vmax=1,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Ma trận nhầm lẫn theo nhóm tấn công — Random Forest (Tập Test)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Nhóm dự đoán")
    ax.set_ylabel("Nhóm thực tế")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    out_group_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_group_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
    value_col: str = "Importance_MDI",
    title: str = "Top 15 đặc trưng quan trọng nhất — Random Forest (Gini / MDI)",
) -> None:
    """Vẽ biểu đồ cột ngang Top-N đặc trưng quan trọng nhất ở 300 DPI."""
    top_df = importance_df.sort_values(value_col, ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    sns.barplot(data=top_df, x=value_col, y="Feature", hue="Feature", palette="viridis", legend=False, ax=ax)
    for idx, val in enumerate(top_df[value_col].values):
        ax.text(val + top_df[value_col].max() * 0.01, idx, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Mức độ quan trọng")
    ax.set_ylabel("Đặc trưng lưu lượng mạng IoT")
    ax.set_xlim(0, top_df[value_col].max() * 1.15)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tuning_curve(
    sweep_df: pd.DataFrame,
    param_col: str,
    out_path: Path,
    title: str,
) -> None:
    """Vẽ đường ảnh hưởng siêu tham số tới Train vs Validation Macro-F1 và Accuracy."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x_labels = [str(v) for v in sweep_df[param_col]]
    x_pos = np.arange(len(x_labels))

    ax.plot(x_pos, sweep_df["Train_Macro_F1"], marker="o", linestyle="--", label="Train Macro-F1")
    ax.plot(x_pos, sweep_df["Val_Macro_F1"], marker="s", linewidth=2.2, label="Validation Macro-F1")
    ax.plot(x_pos, sweep_df["Val_Accuracy"], marker="^", linewidth=1.8, alpha=0.8, label="Validation Accuracy")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(param_col)
    ax.set_ylabel("Điểm đánh giá")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
