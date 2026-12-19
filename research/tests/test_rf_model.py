"""Kiểm thử tự động xác minh mô hình Random Forest đã lưu, thứ tự 39 đặc trưng và suy luận trên dữ liệu mẫu."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.src.attack_groups import is_benign_label, map_label_to_group
from research.src.paths import ARTIFACTS_DIR, DEMO_CSV_PATH


def main() -> None:
    data_dir = ARTIFACTS_DIR / "data_v1"
    rf_dir = ARTIFACTS_DIR / "rf_final"

    model = joblib.load(rf_dir / "random_forest_tuned.joblib")
    label_encoder = joblib.load(data_dir / "label_encoder.joblib")
    data = joblib.load(data_dir / "prepared_data.joblib")

    with open(data_dir / "feature_columns.json", encoding="utf-8") as f:
        feature_cols = json.load(f)
    with open(rf_dir / "rf_config.json", encoding="utf-8") as f:
        rf_cfg = json.load(f)

    # 1. Kiểm tra số lượng & thứ tự đặc trưng
    assert len(feature_cols) == 39, f"Kỳ vọng 39 đặc trưng, nhận được {len(feature_cols)}"
    assert rf_cfg["feature_columns"] == feature_cols, "Thứ tự đặc trưng trong rf_config không khớp!"
    assert model.n_features_in_ == 39, f"Mô hình nhận {model.n_features_in_} đặc trưng thay vì 39!"
    assert list(label_encoder.classes_) == rf_cfg["classes"], "Danh sách lớp không khớp!"

    # 2. Kiểm tra tính nhất quán dự đoán trên 100 mẫu đầu của tập Test
    X_test_sample = data["X_test"].iloc[:100]
    preds_1 = model.predict(X_test_sample)
    preds_2 = model.predict(X_test_sample)
    assert np.array_equal(preds_1, preds_2), "Dự đoán không nhất quán giữa 2 lần gọi!"

    probs = model.predict_proba(X_test_sample)
    assert probs.shape == (100, len(label_encoder.classes_)), "Kích thước ma trận xác suất sai!"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), "Tổng xác suất mỗi mẫu không bằng 1!"

    # 3. Kiểm tra suy luận trên dữ liệu demo (data/demo/demo_traffic.csv) nếu tồn tại
    if DEMO_CSV_PATH.exists():
        demo_df = pd.read_csv(DEMO_CSV_PATH)
        missing_cols = [c for c in feature_cols if c not in demo_df.columns]
        assert not missing_cols, f"Thiếu đặc trưng trong demo_traffic.csv: {missing_cols}"

        X_demo = demo_df[feature_cols].replace([np.inf, -np.inf], np.nan).dropna().astype(np.float32)
        demo_preds = model.predict(X_demo.iloc[:5])
        demo_probs = model.predict_proba(X_demo.iloc[:5])
        print("Kiểm thử suy luận 5 mẫu đầu từ data/demo/demo_traffic.csv:")
        for i, (pid, prob_vec) in enumerate(zip(demo_preds, demo_probs)):
            cname = label_encoder.inverse_transform([pid])[0]
            grp = map_label_to_group(cname)
            status = "Bình thường (BENIGN)" if is_benign_label(cname) else f"Tấn công ({grp})"
            conf = float(np.max(prob_vec)) * 100.0
            print(f"  Mẫu {i}: Dự đoán={cname} | Trạng thái={status} | Độ tin cậy={conf:.2f}%")

    print("\nTẤT CẢ KIỂM THỬ MÔ HÌNH RANDOM FOREST ĐỀU ĐẠT (PASSED)!")


if __name__ == "__main__":
    main()
