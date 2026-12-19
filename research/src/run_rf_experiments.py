"""
Thực nghiệm đầy đủ thuật toán Random Forest trên CICIoT2023 (E1 -> E2 -> E3 -> E4):
- E1: Baseline mặc định
- E2: Xử lý mất cân bằng dữ liệu (class_weight)
- E3: Tinh chỉnh siêu tham số (max_depth, min_samples_leaf, max_features, n_estimators) + Stratified 3-Fold CV
- E4: Đánh giá cuối cùng trên tập Test (chỉ 1 lần), phân tích 3 dạng lỗi, Feature Importance (MDI & Permutation),
      kiểm chứng lưu/nạp mô hình và xuất toàn bộ bảng/biểu đồ 300 DPI cho báo cáo.
"""

from __future__ import annotations

import gc
import platform
import sys
from datetime import datetime
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from research.src.data_utils import save_json
from research.src.eval_utils import (
    evaluate_ids_predictions,
    measure_inference_time,
    plot_binary_and_group_cm,
    plot_feature_importance,
    plot_tuning_curve,
)
from research.src.paths import (
    ARTIFACTS_DIR,
    RF_FIGURES_DIR,
    RF_RESULTS_DIR,
    ensure_output_dirs,
)

RANDOM_STATE = 42
N_JOBS = 4


def fit_and_eval_val(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    label_encoder: Any,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Huấn luyện Random Forest với cấu hình params và đánh giá trên Train + Validation."""
    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        **params,
    )
    t0 = perf_counter()
    model.fit(X_train, y_train)
    train_time = perf_counter() - t0

    y_tr_pred = model.predict(X_train)
    t1 = perf_counter()
    y_val_pred = model.predict(X_val)
    val_pred_time = perf_counter() - t1

    val_eval = evaluate_ids_predictions(y_val, y_val_pred, label_encoder)
    train_acc = float(accuracy_score(y_train, y_tr_pred))
    train_macro_f1 = float(f1_score(y_train, y_tr_pred, average="macro", zero_division=0))

    row = {
        **params,
        "Train_Accuracy": round(train_acc, 4),
        "Train_Macro_F1": round(train_macro_f1, 4),
        "Val_Accuracy": round(val_eval["multiclass_metrics"]["Accuracy"], 4),
        "Val_Macro_F1": round(val_eval["multiclass_metrics"]["Macro_F1"], 4),
        "Val_Weighted_F1": round(val_eval["multiclass_metrics"]["Weighted_F1"], 4),
        "Overfit_Gap_F1": round(train_macro_f1 - val_eval["multiclass_metrics"]["Macro_F1"], 4),
        "Val_Binary_DR": round(val_eval["binary_metrics"]["Detection_Rate_Recall_Attack"], 4),
        "Val_Binary_FPR": round(val_eval["binary_metrics"]["False_Positive_Rate_FPR"], 4),
        "Train_Time_Sec": round(train_time, 2),
        "Val_Pred_Time_Sec": round(val_pred_time, 3),
    }
    return model, row


def main() -> None:
    ensure_output_dirs()
    data_dir = ARTIFACTS_DIR / "data_v1"
    assert (data_dir / "prepared_data.joblib").exists(), "Chưa có dữ liệu data_v1. Hãy chạy run_data_pipeline.py trước!"

    data = joblib.load(data_dir / "prepared_data.joblib")
    label_encoder = joblib.load(data_dir / "label_encoder.joblib")
    X_train: pd.DataFrame = data["X_train"]
    X_val: pd.DataFrame = data["X_val"]
    X_test: pd.DataFrame = data["X_test"]
    y_train: np.ndarray = data["y_train"]
    y_val: np.ndarray = data["y_val"]
    y_test: np.ndarray = data["y_test"]
    feature_cols = list(X_train.columns)

    print(f"Đã nạp data_v1: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}, Classes={len(label_encoder.classes_)}")

    # =========================================================================
    # E1 & E2: BASELINE VÀ XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU (class_weight)
    # =========================================================================
    print("\n=== E1 & E2: SO SÁNH BASELINE VÀ CLASS_WEIGHT TRÊN VALIDATION ===")
    imbalance_rows = []
    for cw in [None, "balanced", "balanced_subsample"]:
        tag = "none (Baseline)" if cw is None else str(cw)
        print(f"  -> Đang chạy class_weight={tag}...")
        model, row = fit_and_eval_val(
            {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": cw},
            X_train, y_train, X_val, y_val, label_encoder,
        )
        row["Experiment"] = "E1_Baseline" if cw is None else f"E2_class_weight_{cw}"
        row["class_weight_label"] = "None" if cw is None else str(cw)
        imbalance_rows.append(row)
        print(
            f"     Val Acc={row['Val_Accuracy']:.4f} | Val Macro-F1={row['Val_Macro_F1']:.4f} | "
            f"Gap F1={row['Overfit_Gap_F1']:.4f} | DR={row['Val_Binary_DR']:.4f} | FPR={row['Val_Binary_FPR']:.4f} | {row['Train_Time_Sec']}s"
        )
        del model
        gc.collect()

    imbalance_df = pd.DataFrame(imbalance_rows)
    imbalance_df.to_csv(RF_RESULTS_DIR / "e1_e2_imbalance_comparison.csv", index=False, encoding="utf-8-sig")

    # Chọn class_weight tốt nhất theo Val_Macro_F1
    best_cw_idx = int(imbalance_df["Val_Macro_F1"].idxmax())
    best_cw_raw = imbalance_df.loc[best_cw_idx, "class_weight"]
    best_cw = None if pd.isna(best_cw_raw) else best_cw_raw
    print(f"==> Chọn class_weight tối ưu theo Val Macro-F1: {best_cw}")

    # =========================================================================
    # E3a: KHẢO SÁT max_depth
    # =========================================================================
    print("\n=== E3a: KHẢO SÁT max_depth TRÊN VALIDATION ===")
    depth_rows = []
    for depth in [10, 15, 20, 25, 30, None]:
        print(f"  -> Đang chạy max_depth={depth}...")
        model, row = fit_and_eval_val(
            {"n_estimators": 100, "max_depth": depth, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": best_cw},
            X_train, y_train, X_val, y_val, label_encoder,
        )
        row["max_depth_label"] = "None" if depth is None else str(depth)
        depth_rows.append(row)
        print(
            f"     Train F1={row['Train_Macro_F1']:.4f} | Val F1={row['Val_Macro_F1']:.4f} | "
            f"Val Acc={row['Val_Accuracy']:.4f} | {row['Train_Time_Sec']}s"
        )
        del model
        gc.collect()

    depth_df = pd.DataFrame(depth_rows)
    depth_df.to_csv(RF_RESULTS_DIR / "e3a_max_depth_sweep.csv", index=False, encoding="utf-8-sig")
    plot_tuning_curve(
        depth_df,
        param_col="max_depth_label",
        out_path=RF_FIGURES_DIR / "rf_tuning_max_depth.png",
        title="Ảnh hưởng của max_depth tới hiệu năng Random Forest (Train vs Validation)",
    )

    best_depth_idx = int(depth_df["Val_Macro_F1"].idxmax())
    best_depth_raw = depth_df.loc[best_depth_idx, "max_depth"]
    best_depth = None if pd.isna(best_depth_raw) else int(best_depth_raw)
    print(f"==> Chọn max_depth tối ưu: {best_depth}")

    # =========================================================================
    # E3b: KHẢO SÁT min_samples_leaf & max_features
    # =========================================================================
    print("\n=== E3b: KHẢO SÁT min_samples_leaf VÀ max_features TRÊN VALIDATION ===")
    grid_rows = []
    for msl in [1, 2, 4]:
        for mf in ["sqrt", 0.3, 0.5]:
            print(f"  -> Đang chạy min_samples_leaf={msl}, max_features={mf}...")
            model, row = fit_and_eval_val(
                {
                    "n_estimators": 100,
                    "max_depth": best_depth,
                    "min_samples_leaf": msl,
                    "max_features": mf,
                    "class_weight": best_cw,
                },
                X_train, y_train, X_val, y_val, label_encoder,
            )
            grid_rows.append(row)
            print(
                f"     Val Acc={row['Val_Accuracy']:.4f} | Val Macro-F1={row['Val_Macro_F1']:.4f} | "
                f"Gap F1={row['Overfit_Gap_F1']:.4f} | {row['Train_Time_Sec']}s"
            )
            del model
            gc.collect()

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RF_RESULTS_DIR / "e3b_leaf_features_grid.csv", index=False, encoding="utf-8-sig")
    best_grid_idx = int(grid_df["Val_Macro_F1"].idxmax())
    best_msl = int(grid_df.loc[best_grid_idx, "min_samples_leaf"])
    best_mf_raw = grid_df.loc[best_grid_idx, "max_features"]
    best_mf = best_mf_raw if isinstance(best_mf_raw, str) else float(best_mf_raw)
    print(f"==> Chọn min_samples_leaf={best_msl}, max_features={best_mf}")

    # =========================================================================
    # E3c: KHẢO SÁT n_estimators
    # =========================================================================
    print("\n=== E3c: KHẢO SÁT n_estimators TRÊN VALIDATION ===")
    est_rows = []
    for n_est in [50, 100, 150, 200, 300]:
        print(f"  -> Đang chạy n_estimators={n_est}...")
        model, row = fit_and_eval_val(
            {
                "n_estimators": n_est,
                "max_depth": best_depth,
                "min_samples_leaf": best_msl,
                "max_features": best_mf,
                "class_weight": best_cw,
            },
            X_train, y_train, X_val, y_val, label_encoder,
        )
        est_rows.append(row)
        print(
            f"     Val Acc={row['Val_Accuracy']:.4f} | Val Macro-F1={row['Val_Macro_F1']:.4f} | {row['Train_Time_Sec']}s"
        )
        del model
        gc.collect()

    est_df = pd.DataFrame(est_rows)
    est_df.to_csv(RF_RESULTS_DIR / "e3c_n_estimators_sweep.csv", index=False, encoding="utf-8-sig")
    plot_tuning_curve(
        est_df,
        param_col="n_estimators",
        out_path=RF_FIGURES_DIR / "rf_tuning_n_estimators.png",
        title="Ảnh hưởng của n_estimators tới hiệu năng Random Forest (Train vs Validation)",
    )

    best_est_idx = int(est_df["Val_Macro_F1"].idxmax())
    best_n_est = int(est_df.loc[best_est_idx, "n_estimators"])

    best_params = {
        "n_estimators": best_n_est,
        "max_depth": best_depth,
        "min_samples_leaf": best_msl,
        "max_features": best_mf,
        "class_weight": best_cw,
    }
    print(f"==> CHỐT CẤU HÌNH RANDOM FOREST TỐI ƯU: {best_params}")

    # =========================================================================
    # E3d: STRATIFIED 3-FOLD CROSS VALIDATION TRÊN TẬP DEV (X_train + X_val)
    # =========================================================================
    print("\n=== E3d: STRATIFIED 3-FOLD CROSS VALIDATION TRÊN TẬP DEV ===")
    X_dev = pd.concat([X_train, X_val], ignore_index=True)
    y_dev = np.concatenate([y_train, y_val])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_dev, y_dev), start=1):
        t0 = perf_counter()
        cv_model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS, **best_params)
        cv_model.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        fit_t = perf_counter() - t0
        preds = cv_model.predict(X_dev.iloc[va_idx])
        acc = float(accuracy_score(y_dev[va_idx], preds))
        mf1 = float(f1_score(y_dev[va_idx], preds, average="macro", zero_division=0))
        wf1 = float(f1_score(y_dev[va_idx], preds, average="weighted", zero_division=0))
        cv_rows.append(
            {"Fold": fold_idx, "Accuracy": round(acc, 4), "Macro_F1": round(mf1, 4), "Weighted_F1": round(wf1, 4), "Train_Time_Sec": round(fit_t, 2)}
        )
        print(f"  Fold {fold_idx}: Acc={acc:.4f} | Macro-F1={mf1:.4f} | Weighted-F1={wf1:.4f} | {fit_t:.2f}s")
        del cv_model
        gc.collect()

    cv_df = pd.DataFrame(cv_rows)
    cv_summary = {
        "n_splits": 3,
        "Accuracy_mean": round(float(cv_df["Accuracy"].mean()), 4),
        "Accuracy_std": round(float(cv_df["Accuracy"].std(ddof=1)), 4),
        "Macro_F1_mean": round(float(cv_df["Macro_F1"].mean()), 4),
        "Macro_F1_std": round(float(cv_df["Macro_F1"].std(ddof=1)), 4),
        "Weighted_F1_mean": round(float(cv_df["Weighted_F1"].mean()), 4),
        "Weighted_F1_std": round(float(cv_df["Weighted_F1"].std(ddof=1)), 4),
        "folds": cv_rows,
    }
    cv_df.to_csv(RF_RESULTS_DIR / "e3d_stratified_cv.csv", index=False, encoding="utf-8-sig")
    save_json(cv_summary, RF_RESULTS_DIR / "e3d_stratified_cv_summary.json")

    # =========================================================================
    # E4: HUẤN LUYỆN MÔ HÌNH CUỐI CÙNG (BASELINE & TUNED) & ĐÁNH GIÁ TRÊN TEST
    # =========================================================================
    print("\n=== E4: HUẤN LUYỆN MÔ HÌNH CUỐI CÙNG & ĐÁNH GIÁ 1 LẦN TRÊN TẬP TEST ===")
    process = psutil.Process()

    # Huấn luyện Baseline để so sánh trực tiếp với Tuned trên cùng tập Test (sau khi đã chốt cấu hình)
    t_b0 = perf_counter()
    rf_baseline = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=N_JOBS)
    rf_baseline.fit(X_train, y_train)
    baseline_train_time = perf_counter() - t_b0
    y_test_pred_base = rf_baseline.predict(X_test)
    base_test_eval = evaluate_ids_predictions(y_test, y_test_pred_base, label_encoder)
    base_inf = measure_inference_time(rf_baseline, X_test, n_repeats=5, warmup=True)

    # Huấn luyện mô hình Tuned tốt nhất trên X_train
    ram_before_mb = process.memory_info().rss / (1024**2)
    t_f0 = perf_counter()
    rf_final = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS, **best_params)
    rf_final.fit(X_train, y_train)
    final_train_time = perf_counter() - t_f0
    ram_after_mb = process.memory_info().rss / (1024**2)

    y_train_pred_final = rf_final.predict(X_train)
    y_val_pred_final = rf_final.predict(X_val)
    y_test_pred_final = rf_final.predict(X_test)

    final_val_eval = evaluate_ids_predictions(y_val, y_val_pred_final, label_encoder)
    final_test_eval = evaluate_ids_predictions(y_test, y_test_pred_final, label_encoder)
    final_inf = measure_inference_time(rf_final, X_test, n_repeats=5, warmup=True)

    # Lưu mô hình và kiểm chứng tải lại khớp 100%
    rf_art_dir = ARTIFACTS_DIR / "rf_final"
    rf_art_dir.mkdir(parents=True, exist_ok=True)
    model_path = rf_art_dir / "random_forest_tuned.joblib"
    base_model_path = rf_art_dir / "random_forest_baseline.joblib"

    joblib.dump(rf_final, model_path, compress=3)
    joblib.dump(rf_baseline, base_model_path, compress=3)

    model_size_mb = round(model_path.stat().st_size / (1024**2), 2)
    base_size_mb = round(base_model_path.stat().st_size / (1024**2), 2)

    # Kiểm chứng nạp lại mô hình
    reloaded_rf = joblib.load(model_path)
    reloaded_pred = reloaded_rf.predict(X_test)
    assert np.array_equal(y_test_pred_final, reloaded_pred), "Lỗi: Dự đoán sau khi nạp lại .joblib KHÔNG khớp!"
    print(f"Kiểm chứng nạp lại mô hình thành công (khớp 100% trên {len(X_test):,} mẫu Test, kích thước {model_size_mb} MB).")

    # Lưu bảng so sánh Baseline vs Tuned trên tập Test
    comp_df = pd.DataFrame(
        [
            {
                "Model": "Random Forest (Baseline)",
                "Accuracy": round(base_test_eval["multiclass_metrics"]["Accuracy"], 4),
                "Macro_Precision": round(base_test_eval["multiclass_metrics"]["Macro_Precision"], 4),
                "Macro_Recall": round(base_test_eval["multiclass_metrics"]["Macro_Recall"], 4),
                "Macro_F1": round(base_test_eval["multiclass_metrics"]["Macro_F1"], 4),
                "Weighted_F1": round(base_test_eval["multiclass_metrics"]["Weighted_F1"], 4),
                "Group_Accuracy": round(base_test_eval["group_accuracy"], 4),
                "Group_Macro_F1": round(base_test_eval["group_macro_f1"], 4),
                "Binary_Accuracy": round(base_test_eval["binary_metrics"]["Binary_Accuracy"], 4),
                "Detection_Rate": round(base_test_eval["binary_metrics"]["Detection_Rate_Recall_Attack"], 4),
                "FPR": round(base_test_eval["binary_metrics"]["False_Positive_Rate_FPR"], 4),
                "Train_Time_Sec": round(baseline_train_time, 2),
                "Inference_ms_per_1k": base_inf["ms_per_1000_samples"],
                "Model_Size_MB": base_size_mb,
            },
            {
                "Model": "Random Forest (Tuned)",
                "Accuracy": round(final_test_eval["multiclass_metrics"]["Accuracy"], 4),
                "Macro_Precision": round(final_test_eval["multiclass_metrics"]["Macro_Precision"], 4),
                "Macro_Recall": round(final_test_eval["multiclass_metrics"]["Macro_Recall"], 4),
                "Macro_F1": round(final_test_eval["multiclass_metrics"]["Macro_F1"], 4),
                "Weighted_F1": round(final_test_eval["multiclass_metrics"]["Weighted_F1"], 4),
                "Group_Accuracy": round(final_test_eval["group_accuracy"], 4),
                "Group_Macro_F1": round(final_test_eval["group_macro_f1"], 4),
                "Binary_Accuracy": round(final_test_eval["binary_metrics"]["Binary_Accuracy"], 4),
                "Detection_Rate": round(final_test_eval["binary_metrics"]["Detection_Rate_Recall_Attack"], 4),
                "FPR": round(final_test_eval["binary_metrics"]["False_Positive_Rate_FPR"], 4),
                "Train_Time_Sec": round(final_train_time, 2),
                "Inference_ms_per_1k": final_inf["ms_per_1000_samples"],
                "Model_Size_MB": model_size_mb,
            },
        ]
    )
    comp_df.to_csv(RF_RESULTS_DIR / "e4_test_baseline_vs_tuned.csv", index=False, encoding="utf-8-sig")

    # Lưu bảng chi tiết 34 lớp, 7 nhóm và top nhầm lẫn
    final_test_eval["per_class_df"].to_csv(RF_RESULTS_DIR / "e4_test_per_class_34.csv", index=False, encoding="utf-8-sig")
    final_test_eval["per_group_df"].to_csv(RF_RESULTS_DIR / "e4_test_per_group_8.csv", index=False, encoding="utf-8-sig")
    final_test_eval["top_confusions_df"].to_csv(RF_RESULTS_DIR / "e4_test_top_confusions.csv", index=False, encoding="utf-8-sig")

    # Vẽ Confusion Matrix (nhị phân & 7 nhóm tấn công)
    plot_binary_and_group_cm(
        final_test_eval["binary_cm"],
        final_test_eval["group_cm"],
        final_test_eval["group_labels"],
        RF_FIGURES_DIR / "rf_cm_binary_test.png",
        RF_FIGURES_DIR / "rf_cm_groups_test.png",
    )

    # Feature Importance: MDI (Gini) + Permutation Importance trên mẫu con Validation (15.000 mẫu, 5 lần lặp)
    print("\n=== TÍNH FEATURE IMPORTANCE (MDI & PERMUTATION IMPORTANCE) ===")
    val_sub_n = min(15_000, len(X_val))
    rng = np.random.default_rng(RANDOM_STATE)
    sub_idx = rng.choice(len(X_val), size=val_sub_n, replace=False)
    perm_res = permutation_importance(
        rf_final,
        X_val.iloc[sub_idx],
        y_val[sub_idx],
        scoring="f1_macro",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    importance_df = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Importance_MDI": rf_final.feature_importances_,
            "Importance_Perm_MacroF1_Mean": perm_res.importances_mean,
            "Importance_Perm_MacroF1_Std": perm_res.importances_std,
        }
    ).sort_values("Importance_MDI", ascending=False).reset_index(drop=True)
    importance_df.to_csv(RF_RESULTS_DIR / "e4_feature_importance.csv", index=False, encoding="utf-8-sig")

    plot_feature_importance(
        importance_df,
        out_path=RF_FIGURES_DIR / "rf_feature_importance_mdi.png",
        top_n=15,
        value_col="Importance_MDI",
        title="Top 15 đặc trưng quan trọng nhất — Random Forest (Gini / MDI)",
    )
    plot_feature_importance(
        importance_df,
        out_path=RF_FIGURES_DIR / "rf_feature_importance_perm.png",
        top_n=15,
        value_col="Importance_Perm_MacroF1_Mean",
        title="Top 15 đặc trưng quan trọng nhất — Random Forest (Permutation Macro-F1)",
    )

    # Tổng hợp JSON đầy đủ cho báo cáo và tái lập
    full_summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "cpu_threads_total": psutil.cpu_count(logical=True),
            "n_jobs_used": N_JOBS,
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "process_rss_before_mb": round(ram_before_mb, 2),
            "process_rss_after_mb": round(ram_after_mb, 2),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "random_state": RANDOM_STATE,
        "best_params": best_params,
        "stratified_cv_dev": cv_summary,
        "final_tuned_train_accuracy": round(float(accuracy_score(y_train, y_train_pred_final)), 4),
        "final_tuned_train_macro_f1": round(float(f1_score(y_train, y_train_pred_final, average="macro", zero_division=0)), 4),
        "final_tuned_val_metrics": final_val_eval["multiclass_metrics"],
        "final_tuned_test_multiclass": final_test_eval["multiclass_metrics"],
        "final_tuned_test_group_accuracy": round(final_test_eval["group_accuracy"], 4),
        "final_tuned_test_group_macro_f1": round(final_test_eval["group_macro_f1"], 4),
        "final_tuned_test_binary": final_test_eval["binary_metrics"],
        "final_tuned_test_errors": final_test_eval["error_breakdown"],
        "final_tuned_timing": {
            "train_time_sec": round(final_train_time, 2),
            "inference_test": final_inf,
            "model_size_mb": model_size_mb,
        },
        "baseline_test_multiclass": base_test_eval["multiclass_metrics"],
        "baseline_test_binary": base_test_eval["binary_metrics"],
        "baseline_timing": {
            "train_time_sec": round(baseline_train_time, 2),
            "inference_test": base_inf,
            "model_size_mb": base_size_mb,
        },
        "model_reload_verified": True,
    }
    save_json(full_summary, RF_RESULTS_DIR / "rf_final_summary.json")
    save_json(
        {
            "best_params": best_params,
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,
            "feature_columns": feature_cols,
            "classes": list(label_encoder.classes_),
            "model_file": model_path.name,
        },
        rf_art_dir / "rf_config.json",
    )

    print("\n================ TỔNG KẾT RANDOM FOREST (TẬP TEST) ================")
    print(comp_df.to_string(index=False))
    print("\nPhân tách 3 dạng lỗi trên tập Test (Random Forest Tuned):")
    for k, v in final_test_eval["error_breakdown"].items():
        print(f"  - {k}: {v}")
    print("\nTop 10 đặc trưng quan trọng nhất (MDI):")
    print(importance_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
