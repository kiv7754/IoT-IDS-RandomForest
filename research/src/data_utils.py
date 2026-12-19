"""Các hàm kiểm toán, lấy mẫu phân tầng, làm sạch và chia dữ liệu chuẩn NCKH cho CICIoT2023."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .attack_groups import map_label_to_group

LABEL_COL = "Label"


def audit_raw_csv_files(
    raw_dir: Path,
    chunksize: int = 200_000,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """
    Kiểm toán toàn bộ các tệp CSV gốc theo chunksize để không quá tải RAM.

    Trả về:
        summary: từ điển thống kê tổng quan
        label_df: bảng thống kê từng lớp (số mẫu, tỷ lệ %, nhóm tấn công)
        file_df: bảng thống kê từng file CSV
    """
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy tệp CSV nào trong {raw_dir}")

    expected_cols: list[str] | None = None
    schema_consistent = True
    total_rows = 0
    total_nan_cells = 0
    total_inf_cells = 0
    rows_with_invalid = 0
    label_counter: Counter[str] = Counter()
    file_records: list[dict[str, Any]] = []

    for csv_path in csv_files:
        file_rows = 0
        file_nan = 0
        file_inf = 0
        file_invalid_rows = 0

        for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
            cols = list(chunk.columns)
            if expected_cols is None:
                expected_cols = cols
            elif cols != expected_cols:
                schema_consistent = False

            file_rows += len(chunk)
            if LABEL_COL not in chunk.columns:
                raise KeyError(f"Thiếu cột nhãn '{LABEL_COL}' trong {csv_path.name}")

            feature_cols = [c for c in cols if c != LABEL_COL]
            numeric_vals = chunk[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(
                dtype=np.float64, copy=False
            )
            nan_mask = np.isnan(numeric_vals)
            inf_mask = np.isinf(numeric_vals)
            label_na = chunk[LABEL_COL].isna().to_numpy()

            file_nan += int(nan_mask.sum()) + int(label_na.sum())
            file_inf += int(inf_mask.sum())
            invalid_row_mask = nan_mask.any(axis=1) | inf_mask.any(axis=1) | label_na
            file_invalid_rows += int(invalid_row_mask.sum())

            vc = chunk[LABEL_COL].dropna().astype(str).value_counts()
            for lbl, cnt in vc.items():
                label_counter[lbl] += int(cnt)

        total_rows += file_rows
        total_nan_cells += file_nan
        total_inf_cells += file_inf
        rows_with_invalid += file_invalid_rows
        file_records.append(
            {
                "file": csv_path.name,
                "rows": file_rows,
                "nan_cells": file_nan,
                "inf_cells": file_inf,
                "invalid_rows": file_invalid_rows,
                "size_mb": round(csv_path.stat().st_size / (1024**2), 2),
            }
        )

    assert expected_cols is not None
    feature_cols = [c for c in expected_cols if c != LABEL_COL]

    label_rows = []
    for lbl, cnt in label_counter.most_common():
        label_rows.append(
            {
                "Label": lbl,
                "Group": map_label_to_group(lbl),
                "Raw_Count": cnt,
                "Raw_Ratio_Pct": round(cnt * 100.0 / total_rows, 6),
            }
        )
    label_df = pd.DataFrame(label_rows)
    file_df = pd.DataFrame(file_records)

    max_cnt = int(label_df["Raw_Count"].max())
    min_cnt = int(label_df["Raw_Count"].min())

    summary = {
        "num_files": len(csv_files),
        "schema_consistent": schema_consistent,
        "num_columns": len(expected_cols),
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "label_column": LABEL_COL,
        "total_rows": total_rows,
        "total_nan_cells": total_nan_cells,
        "total_inf_cells": total_inf_cells,
        "rows_with_invalid": rows_with_invalid,
        "num_classes": len(label_df),
        "largest_class": str(label_df.iloc[0]["Label"]),
        "largest_class_count": max_cnt,
        "smallest_class": str(label_df.iloc[-1]["Label"]),
        "smallest_class_count": min_cnt,
        "imbalance_ratio": round(max_cnt / max(min_cnt, 1), 2),
    }
    return summary, label_df, file_df


def compute_stratified_quotas(
    label_df: pd.DataFrame,
    target_total: int = 300_000,
    min_per_class: int = 500,
) -> dict[str, int]:
    """
    Tính hạn mức lấy mẫu phân tầng giữ sát phân bố tự nhiên của CICIoT2023,
    đồng thời đảm bảo ngưỡng sàn tối thiểu (min_per_class) cho các lớp cực hiếm
    để có đủ mẫu khi chia 64% Train / 16% Val / 20% Test.

    Nếu tổng số mẫu gốc của lớp hiếm nhỏ hơn min_per_class, giữ toàn bộ mẫu gốc.
    """
    counts = dict(zip(label_df["Label"], label_df["Raw_Count"]))
    total_raw = sum(counts.values())

    quotas: dict[str, int] = {}
    fixed_labels: set[str] = set()

    # Bước 1: Tính tỷ lệ tự nhiên và cố định các lớp hiếm dưới ngưỡng sàn
    for lbl, raw_cnt in counts.items():
        natural = int(round(raw_cnt / total_raw * target_total))
        if raw_cnt <= min_per_class:
            quotas[lbl] = raw_cnt
            fixed_labels.add(lbl)
        elif natural < min_per_class:
            quotas[lbl] = min_per_class
            fixed_labels.add(lbl)

    # Bước 2: Phân bổ phần ngân sách còn lại theo đúng tỷ lệ tự nhiên cho các lớp lớn
    used = sum(quotas.values())
    remaining_budget = max(target_total - used, 0)
    remaining_raw = sum(cnt for lbl, cnt in counts.items() if lbl not in fixed_labels)

    for lbl, raw_cnt in counts.items():
        if lbl in fixed_labels:
            continue
        alloc = int(round(raw_cnt / remaining_raw * remaining_budget))
        quotas[lbl] = min(raw_cnt, max(min_per_class, alloc))

    return quotas


def sample_raw_dataset_stratified(
    raw_dir: Path,
    quotas: dict[str, int],
    random_state: int = 42,
    chunksize: int = 200_000,
    oversample_factor: float = 1.25,
) -> pd.DataFrame:
    """
    Đọc toàn bộ 63 file CSV gốc một lượt bằng Reservoir/Priority Sampling theo từng lớp
    (đảm bảo lấy mẫu đều trên cả 63 file, tránh thiên lệch theo file đầu tiên).

    oversample_factor > 1.0 giúp dự phòng hao hụt nhẹ khi loại bản ghi trùng lặp hoặc NaN/Inf.
    """
    rng = np.random.default_rng(random_state)
    csv_files = sorted(raw_dir.glob("*.csv"))

    # Tính xác suất lấy mẫu cần thiết cho từng lớp dựa trên tổng thực tế chưa biết trước:
    # Dùng kỹ thuật gắn khóa ngẫu nhiên U(0,1) và giữ top-k mỗi lớp theo từng chunk (streaming top-k).
    target_k = {lbl: int(np.ceil(q * oversample_factor)) for lbl, q in quotas.items()}
    reservoirs: dict[str, list[pd.DataFrame]] = {lbl: [] for lbl in quotas}
    reservoir_sizes: dict[str, int] = {lbl: 0 for lbl in quotas}

    def compact_label(lbl: str) -> None:
        if not reservoirs[lbl]:
            return
        combined = pd.concat(reservoirs[lbl], ignore_index=True)
        k = target_k[lbl]
        if len(combined) > k:
            combined = combined.nsmallest(k, "_rand_key")
        reservoirs[lbl] = [combined]
        reservoir_sizes[lbl] = len(combined)

    for csv_path in csv_files:
        for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
            chunk = chunk.dropna(subset=[LABEL_COL])
            chunk["_rand_key"] = rng.random(len(chunk))

            for lbl, grp in chunk.groupby(LABEL_COL, sort=False):
                if lbl not in target_k:
                    continue
                k = target_k[lbl]
                if len(grp) > k:
                    grp = grp.nsmallest(k, "_rand_key")
                reservoirs[lbl].append(grp)
                reservoir_sizes[lbl] += len(grp)
                if reservoir_sizes[lbl] >= 2 * k:
                    compact_label(lbl)

    final_parts: list[pd.DataFrame] = []
    for lbl in quotas:
        compact_label(lbl)
        if reservoirs[lbl]:
            df_lbl = reservoirs[lbl][0].drop(columns=["_rand_key"])
            final_parts.append(df_lbl)

    sampled_df = pd.concat(final_parts, ignore_index=True)
    return sampled_df


def hash_feature_rows(df_features: pd.DataFrame) -> np.ndarray:
    """Tính mã băm 64-bit cho từng dòng đặc trưng để kiểm tra trùng lặp & chống rò rỉ."""
    return pd.util.hash_pandas_object(df_features, index=False).to_numpy()


def clean_and_prepare_dataset(
    raw_sampled_df: pd.DataFrame,
    quotas: dict[str, int],
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], LabelEncoder, list[str]]:
    """
    Thực hiện tuần tự quy trình tiền xử lý dữ liệu chuẩn khoa học:
    1. Chuyển đặc trưng sang float64 để khảo sát sai số & kiểm tra NaN/Inf/-Inf.
    2. Chuyển Inf/-Inf -> NaN và loại dòng không hợp lệ.
    3. Kiểm tra & loại bản ghi trùng đặc trưng; kiểm tra & loại bản ghi xung đột nhãn.
    4. Cắt về đúng hạn mức quota từng lớp (nếu dư sau khi dự phòng).
    5. Kiểm tra an toàn khi chuyển kiểu sang float32 (số trùng phát sinh, Inf phát sinh).
    6. Mã hóa nhãn bằng LabelEncoder.
    7. Chia 80% Dev / 20% Test, rồi 80% Train / 20% Val trên Dev (tức 64 / 16 / 20), stratify=y.
    8. Kiểm tra assert 0 bản ghi trùng đặc trưng giữa Train - Val - Test.
    """
    stats: dict[str, Any] = {}
    df = raw_sampled_df.copy()
    stats["initial_sampled_rows"] = int(len(df))

    feature_cols = [c for c in df.columns if c != LABEL_COL]
    assert len(feature_cols) == 39, f"Kỳ vọng 39 đặc trưng, nhận được {len(feature_cols)}"

    # Ép kiểu float64 để kiểm tra chính xác số học
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    inf_mask = np.isinf(df[feature_cols].to_numpy())
    stats["inf_cells_found"] = int(inf_mask.sum())
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    nan_rows_mask = df[feature_cols].isna().any(axis=1) | df[LABEL_COL].isna()
    stats["invalid_rows_dropped"] = int(nan_rows_mask.sum())
    df = df.loc[~nan_rows_mask].reset_index(drop=True)
    stats["after_invalid_drop"] = int(len(df))

    # Kiểm tra trùng lặp hoàn toàn (cả đặc trưng và nhãn)
    exact_dup_count = int(df.duplicated().sum())
    stats["exact_duplicates_dropped"] = exact_dup_count
    df = df.drop_duplicates().reset_index(drop=True)
    stats["after_exact_dup_drop"] = int(len(df))

    # Kiểm tra bản ghi xung đột nhãn (cùng đặc trưng nhưng khác nhãn)
    feat_hashes = hash_feature_rows(df[feature_cols])
    df["_fhash"] = feat_hashes
    label_nunique_per_hash = df.groupby("_fhash")[LABEL_COL].transform("nunique")
    conflict_mask = label_nunique_per_hash > 1
    stats["label_conflict_rows_dropped"] = int(conflict_mask.sum())
    df = df.loc[~conflict_mask].drop(columns=["_fhash"]).reset_index(drop=True)
    stats["after_conflict_drop"] = int(len(df))

    # Chuyển sang float32 và kiểm tra có phát sinh Inf hoặc bản ghi trùng mới không
    dup_before_f32 = int(df.duplicated(subset=feature_cols).sum())
    X_f64 = df[feature_cols].to_numpy(dtype=np.float64)
    X_f32 = X_f64.astype(np.float32)
    f32_inf_count = int(np.isinf(X_f32).sum())
    max_abs_err = float(np.max(np.abs(X_f64 - X_f32.astype(np.float64))))
    rel_denom = np.maximum(np.abs(X_f64), 1e-12)
    max_rel_err = float(np.max(np.abs(X_f64 - X_f32.astype(np.float64)) / rel_denom))

    assert f32_inf_count == 0, f"Phát sinh {f32_inf_count} giá trị Inf khi chuyển sang float32!"
    df_f32 = pd.DataFrame(X_f32, columns=feature_cols)
    df_f32[LABEL_COL] = df[LABEL_COL].values

    dup_after_f32 = int(df_f32.duplicated(subset=feature_cols).sum())
    f32_extra_dups = dup_after_f32 - dup_before_f32
    stats["float32_check"] = {
        "dup_before_float32": dup_before_f32,
        "dup_after_float32": dup_after_f32,
        "extra_dups_from_float32": f32_extra_dups,
        "inf_generated_by_float32": f32_inf_count,
        "max_abs_conversion_error": max_abs_err,
        "max_rel_conversion_error": max_rel_err,
    }

    if dup_after_f32 > 0:
        # Loại bỏ các dòng trùng sinh ra sau khi làm tròn float32 để đảm bảo 0 rò rỉ
        df_f32 = df_f32.drop_duplicates(subset=feature_cols).reset_index(drop=True)
    stats["after_float32_dedup"] = int(len(df_f32))

    # Cắt về đúng hạn mức quota cho mỗi lớp (nếu sau lọc vẫn lớn hơn quota)
    trimmed_parts = []
    for lbl, grp in df_f32.groupby(LABEL_COL, sort=True):
        q = quotas.get(str(lbl), len(grp))
        if len(grp) > q:
            grp = grp.sample(n=q, random_state=random_state)
        trimmed_parts.append(grp)
    df_final = (
        pd.concat(trimmed_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    stats["final_clean_rows"] = int(len(df_final))
    stats["num_classes"] = int(df_final[LABEL_COL].nunique())

    # Kiểm tra đặc trưng hằng số (zero-variance)
    stds = df_final[feature_cols].std()
    constant_features = stds[stds == 0].index.tolist()
    stats["constant_features"] = constant_features

    # Kiểm tra chất lượng cuối cùng
    assert not df_final[feature_cols].isna().any().any(), "Vẫn còn NaN sau làm sạch!"
    assert np.isfinite(df_final[feature_cols].to_numpy()).all(), "Vẫn còn Inf sau làm sạch!"

    # Mã hóa nhãn
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df_final[LABEL_COL].astype(str))
    X = df_final[feature_cols].copy()

    # Chia 80% Dev / 20% Test, sau đó 80% Train / 20% Validation (64 / 16 / 20)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.20,
        random_state=random_state,
        stratify=y_dev,
    )

    # Kiểm tra chống rò rỉ dữ liệu giữa 3 tập bằng hash toàn bộ 39 đặc trưng
    h_train = set(hash_feature_rows(X_train))
    h_val = set(hash_feature_rows(X_val))
    h_test = set(hash_feature_rows(X_test))

    overlap_tv = len(h_train & h_val)
    overlap_tt = len(h_train & h_test)
    overlap_vt = len(h_val & h_test)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, (
        f"Phát hiện rò rỉ đặc trưng giữa các tập: TV={overlap_tv}, TT={overlap_tt}, VT={overlap_vt}"
    )

    assert len(np.unique(y_train)) == len(label_encoder.classes_)
    assert len(np.unique(y_val)) == len(label_encoder.classes_)
    assert len(np.unique(y_test)) == len(label_encoder.classes_)

    stats["splits"] = {
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "overlap_train_val": overlap_tv,
        "overlap_train_test": overlap_tt,
        "overlap_val_test": overlap_vt,
    }

    # Bảng phân bố từng lớp trên tập cuối cùng
    class_dist = []
    train_vc = pd.Series(y_train).value_counts().to_dict()
    val_vc = pd.Series(y_val).value_counts().to_dict()
    test_vc = pd.Series(y_test).value_counts().to_dict()
    for cid, cname in enumerate(label_encoder.classes_):
        tr = int(train_vc.get(cid, 0))
        va = int(val_vc.get(cid, 0))
        te = int(test_vc.get(cid, 0))
        class_dist.append(
            {
                "Class_ID": cid,
                "Label": cname,
                "Group": map_label_to_group(cname),
                "Total": tr + va + te,
                "Train": tr,
                "Validation": va,
                "Test": te,
            }
        )
    stats["class_distribution"] = class_dist

    prepared = {
        "X_train": X_train.reset_index(drop=True),
        "X_val": X_val.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_train": np.asarray(y_train, dtype=np.int32),
        "y_val": np.asarray(y_val, dtype=np.int32),
        "y_test": np.asarray(y_test, dtype=np.int32),
    }
    return prepared, stats, label_encoder, feature_cols


def save_json(data: Any, path: Path) -> None:
    """Lưu từ điển hoặc danh sách ra tệp JSON UTF-8 dễ đọc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
