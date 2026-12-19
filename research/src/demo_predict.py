"""Script Demo trực tiếp trước giảng viên: nạp mô hình Random Forest đã lưu và dự đoán lưu lượng mạng IoT."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from research.src.attack_groups import is_benign_label, map_label_to_group
from research.src.paths import ARTIFACTS_DIR, DEMO_CSV_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo phát hiện xâm nhập IoT bằng Random Forest (CICIoT2023)")
    parser.add_argument("--n", type=int, default=10, help="Số bản ghi cần dự đoán (mặc định: 10)")
    parser.add_argument(
        "--source",
        choices=["demo", "test"],
        default="test",
        help="Nguồn dữ liệu: 'test' (tập Test có nhãn thật để đối chiếu) hoặc 'demo' (demo_traffic.csv)",
    )
    args = parser.parse_args()

    data_dir = ARTIFACTS_DIR / "data_v1"
    rf_dir = ARTIFACTS_DIR / "rf_final"

    t0 = perf_counter()
    model = joblib.load(rf_dir / "random_forest_tuned.joblib")
    label_encoder = joblib.load(data_dir / "label_encoder.joblib")
    with open(data_dir / "feature_columns.json", encoding="utf-8") as f:
        feature_cols = json.load(f)
    load_time = perf_counter() - t0

    print("=" * 92)
    print(" DEMO MÔ HÌNH PHÁT HIỆN XÂM NHẬP MẠNG IoT — RANDOM FOREST (CICIoT2023)")
    print("=" * 92)
    print(f"• Mô hình        : {rf_dir / 'random_forest_tuned.joblib'}")
    print(f"• Thời gian nạp  : {load_time:.3f} giây | Số cây: {model.n_estimators} | max_depth: {model.max_depth}")
    print(f"• Số đặc trưng   : {len(feature_cols)} | Số lớp: {len(label_encoder.classes_)}")

    if args.source == "test":
        data = joblib.load(data_dir / "prepared_data.joblib")
        X_full = data["X_test"]
        y_full = data["y_test"]
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_full), size=min(args.n, len(X_full)), replace=False)
        X_sample = X_full.iloc[idx].reset_index(drop=True)
        y_true_names = label_encoder.inverse_transform(y_full[idx])
        print(f"• Nguồn dữ liệu  : {len(X_sample)} bản ghi ngẫu nhiên từ Tập Test độc lập (55.973 mẫu)")
    else:
        df = pd.read_csv(DEMO_CSV_PATH)
        label_col = "label" if "label" in df.columns else ("Label" if "Label" in df.columns else None)
        df = df.dropna(subset=feature_cols).head(args.n).reset_index(drop=True)
        X_sample = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
        y_true_names = df[label_col].astype(str).to_numpy() if label_col else None
        print(f"• Nguồn dữ liệu  : {len(X_sample)} bản ghi đầu từ {DEMO_CSV_PATH.name}")

    t1 = perf_counter()
    y_pred_ids = model.predict(X_sample)
    probs = model.predict_proba(X_sample)
    pred_ms = (perf_counter() - t1) * 1000.0

    pred_names = label_encoder.inverse_transform(y_pred_ids)
    print(f"• Thời gian dự đoán {len(X_sample)} mẫu: {pred_ms:.2f} ms ({pred_ms/len(X_sample):.2f} ms/mẫu)")
    print("-" * 92)

    correct = 0
    bin_correct = 0
    for i in range(len(X_sample)):
        pred_lbl = pred_names[i]
        grp = map_label_to_group(pred_lbl)
        status = "BÌNH THƯỜNG" if is_benign_label(pred_lbl) else f"CẢNH BÁO TẤN CÔNG [{grp}]"
        conf = float(np.max(probs[i])) * 100.0
        top2_idx = np.argsort(probs[i])[::-1][:2]
        top2_str = ", ".join(
            f"{label_encoder.classes_[j]} ({probs[i][j]*100:.1f}%)" for j in top2_idx
        )

        if y_true_names is not None:
            true_lbl = y_true_names[i]
            match = str(true_lbl).upper() == str(pred_lbl).upper()
            bin_match = is_benign_label(true_lbl) == is_benign_label(pred_lbl)
            if match:
                correct += 1
            if bin_match:
                bin_correct += 1
            mark = "ĐÚNG" if match else "SAI"
            print(f"#{i+1:02d} | Thực tế: {true_lbl:<24s} | Dự đoán: {pred_lbl:<24s} | {mark:<4s} | {conf:5.1f}% | {status}")
        else:
            print(f"#{i+1:02d} | Dự đoán: {pred_lbl:<24s} | Tin cậy: {conf:5.1f}% | {status}")
        print(f"     ↳ Top-2 xác suất: {top2_str}")

    print("-" * 92)
    if y_true_names is not None:
        print(f"• Khớp nhãn cụ thể (34 lớp)        : {correct}/{len(X_sample)} ({correct*100.0/len(X_sample):.1f}%)")
        print(f"• Khớp trạng thái nhị phân (IDS)   : {bin_correct}/{len(X_sample)} ({bin_correct*100.0/len(X_sample):.1f}%)")
    print("=" * 92)


if __name__ == "__main__":
    main()
