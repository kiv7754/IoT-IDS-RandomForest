"""Pipeline kiểm toán toàn bộ 63 file CSV gốc CICIoT2023 và tiền xử lý chuẩn NCKH."""

from __future__ import annotations

import platform
import sys
from datetime import datetime
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
import sklearn

from research.src.attack_groups import GROUP_ORDER
from research.src.data_utils import (
    audit_raw_csv_files,
    clean_and_prepare_dataset,
    compute_stratified_quotas,
    sample_raw_dataset_stratified,
    save_json,
)
from research.src.paths import (
    ARTIFACTS_DIR,
    EDA_FIGURES_DIR,
    EDA_RESULTS_DIR,
    RAW_CSV_DIR,
    ensure_output_dirs,
)

RANDOM_STATE = 42
TARGET_TOTAL = 300_000
MIN_PER_CLASS = 500


def plot_raw_distributions(label_df: pd.DataFrame) -> None:
    """Vẽ 2 biểu đồ phân bố dữ liệu gốc CICIoT2023 ở 300 DPI phục vụ Chương 3 báo cáo."""
    # 1. Phân bố 34 lớp gốc (thang log)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    df_sorted = label_df.sort_values("Raw_Count", ascending=True)
    ax.barh(df_sorted["Label"], df_sorted["Raw_Count"], color="#2b5c8f")
    ax.set_xscale("log")
    ax.set_xlabel("Số lượng mẫu (thang đo logarit)")
    ax.set_ylabel("Lớp lưu lượng (34 lớp)")
    ax.set_title("Phân bố 34 lớp trên toàn bộ bộ dữ liệu gốc CICIoT2023 (thang log)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    for idx, cnt in enumerate(df_sorted["Raw_Count"].values):
        ax.text(cnt * 1.08, idx, f"{cnt:,}", va="center", fontsize=7.5)
    ax.set_xlim(right=df_sorted["Raw_Count"].max() * 4.5)
    fig.tight_layout()
    fig.savefig(EDA_FIGURES_DIR / "raw_class_distribution_log.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Phân bố theo 7 nhóm tấn công + BENIGN
    grp_df = (
        label_df.groupby("Group", as_index=False)["Raw_Count"]
        .sum()
    )
    grp_df["Ratio_Pct"] = grp_df["Raw_Count"] * 100.0 / grp_df["Raw_Count"].sum()
    grp_df["Order"] = grp_df["Group"].apply(lambda g: GROUP_ORDER.index(g) if g in GROUP_ORDER else 99)
    grp_df = grp_df.sort_values("Order")
    grp_df.drop(columns=["Order"]).to_csv(EDA_RESULTS_DIR / "raw_group_distribution.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.barplot(data=grp_df, x="Group", y="Raw_Count", hue="Group", palette="crest", legend=False, ax=ax)
    ax.set_yscale("log")
    ax.set_title("Phân bố lưu lượng theo 7 nhóm tấn công và BENIGN (CICIoT2023 gốc)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Nhóm lưu lượng")
    ax.set_ylabel("Số lượng mẫu (thang đo logarit)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    for idx, row in enumerate(grp_df.itertuples()):
        ax.text(idx, row.Raw_Count * 1.15, f"{row.Raw_Count:,}\n({row.Ratio_Pct:.2f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=grp_df["Raw_Count"].max() * 4.0)
    fig.tight_layout()
    fig.savefig(EDA_FIGURES_DIR / "raw_group_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    t_all = perf_counter()

    print("=== BƯỚC 1: KIỂM TOÁN TOÀN BỘ 63 FILE CSV GỐC ===")
    t0 = perf_counter()
    summary, label_df, file_df = audit_raw_csv_files(RAW_CSV_DIR, chunksize=250_000)
    audit_time = round(perf_counter() - t0, 2)
    summary["audit_time_sec"] = audit_time

    save_json(summary, EDA_RESULTS_DIR / "raw_audit_summary.json")
    label_df.to_csv(EDA_RESULTS_DIR / "raw_label_distribution.csv", index=False, encoding="utf-8-sig")
    file_df.to_csv(EDA_RESULTS_DIR / "raw_file_summary.csv", index=False, encoding="utf-8-sig")
    plot_raw_distributions(label_df)

    print(f"Hoàn tất kiểm toán trong {audit_time}s:")
    print(f"  - Số file CSV: {summary['num_files']} | Schema đồng nhất: {summary['schema_consistent']}")
    print(f"  - Tổng số dòng gốc: {summary['total_rows']:,} | Số lớp: {summary['num_classes']}")
    print(f"  - Ô NaN: {summary['total_nan_cells']:,} | Ô Inf: {summary['total_inf_cells']:,} | Dòng lỗi: {summary['rows_with_invalid']:,}")
    print(f"  - Lớp lớn nhất: {summary['largest_class']} ({summary['largest_class_count']:,})")
    print(f"  - Lớp nhỏ nhất: {summary['smallest_class']} ({summary['smallest_class_count']:,})")
    print(f"  - Tỷ lệ mất cân bằng (Max/Min): {summary['imbalance_ratio']:,.2f} lần")

    print("\n=== BƯỚC 2: LẤY MẪU PHÂN TẦNG ĐỀU TRÊN CẢ 63 FILE CSV ===")
    t1 = perf_counter()
    quotas = compute_stratified_quotas(label_df, target_total=TARGET_TOTAL, min_per_class=MIN_PER_CLASS)
    raw_sampled_df = sample_raw_dataset_stratified(
        RAW_CSV_DIR,
        quotas=quotas,
        random_state=RANDOM_STATE,
        chunksize=250_000,
        oversample_factor=1.30,
    )
    sample_time = round(perf_counter() - t1, 2)
    print(f"Hoàn tất lấy mẫu dự phòng trong {sample_time}s: {len(raw_sampled_df):,} dòng")

    print("\n=== BƯỚC 3: LÀM SẠCH, KIỂM TRA FLOAT32 & CHIA 64/16/20 ===")
    t2 = perf_counter()
    prepared, prep_stats, label_encoder, feature_cols = clean_and_prepare_dataset(
        raw_sampled_df,
        quotas=quotas,
        random_state=RANDOM_STATE,
    )
    prep_time = round(perf_counter() - t2, 2)
    prep_stats["sampling_time_sec"] = sample_time
    prep_stats["preprocessing_time_sec"] = prep_time
    prep_stats["total_pipeline_time_sec"] = round(perf_counter() - t_all, 2)
    prep_stats["sampling_config"] = {
        "strategy": "Stratified sampling proportional to natural CICIoT2023 distribution with minimum floor for rare classes",
        "target_total": TARGET_TOTAL,
        "min_per_class": MIN_PER_CLASS,
        "random_state": RANDOM_STATE,
        "scaler_used": False,
        "scaler_reason": "Random Forest và XGBoost là thuật toán dựa trên cây quyết định, bất biến với phép biến đổi đơn điệu của đặc trưng nên không cần StandardScaler.",
    }
    prep_stats["environment"] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "os": platform.platform(),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    # Lưu artifacts chuẩn vào research/artifacts/data_v1
    data_out_dir = ARTIFACTS_DIR / "data_v1"
    data_out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(prepared, data_out_dir / "prepared_data.joblib", compress=3)
    joblib.dump(label_encoder, data_out_dir / "label_encoder.joblib")
    save_json(feature_cols, data_out_dir / "feature_columns.json")
    save_json(prep_stats, data_out_dir / "metadata.json")

    # Lưu bảng thống kê phục vụ báo cáo
    save_json(prep_stats, EDA_RESULTS_DIR / "preprocessing_summary.json")
    split_dist_df = pd.DataFrame(prep_stats["class_distribution"])
    split_dist_df.to_csv(EDA_RESULTS_DIR / "split_class_distribution.csv", index=False, encoding="utf-8-sig")

    print(f"Hoàn tất tiền xử lý trong {prep_time}s:")
    print(f"  - Mẫu cuối cùng sạch 100%: {prep_stats['final_clean_rows']:,} ({prep_stats['num_classes']} lớp)")
    print(f"  - Trùng bị loại: {prep_stats['exact_duplicates_dropped']:,} | Xung đột nhãn bị loại: {prep_stats['label_conflict_rows_dropped']:,}")
    print(f"  - Float32 check: trùng phát sinh = {prep_stats['float32_check']['extra_dups_from_float32']}, Inf phát sinh = {prep_stats['float32_check']['inf_generated_by_float32']}")
    print(f"  - Chia tập: Train={prep_stats['splits']['train_rows']:,} | Val={prep_stats['splits']['val_rows']:,} | Test={prep_stats['splits']['test_rows']:,}")
    print(f"  - Rò rỉ giữa các tập: TV={prep_stats['splits']['overlap_train_val']}, TT={prep_stats['splits']['overlap_train_test']}, VT={prep_stats['splits']['overlap_val_test']}")
    print(f"  - Đặc trưng hằng số: {prep_stats['constant_features']}")
    print(f"  - Đã lưu artifacts tại: {data_out_dir}")


if __name__ == "__main__":
    main()
