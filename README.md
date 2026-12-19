# Nghiên cứu Xây dựng Mô hình Phát hiện Xâm nhập Mạng IoT (IoT IDS)

**Đề tài NCKH sinh viên — Học viện Kỹ thuật Mật mã**  
*“Nghiên cứu xây dựng mô hình phát hiện xâm nhập mạng IoT dựa trên các thuật toán Random Forest và XGBoost sử dụng bộ dữ liệu CICIoT2023.”*

## Cấu trúc thư mục

```text
IoT_IDS_Project/
├── .gitignore                 # Loại trừ dữ liệu lớn, .venv, artifacts khỏi Git
├── README.md                  # Tài liệu hướng dẫn dự án
├── requirements.txt           # Phiên bản các thư viện Python đã kiểm chứng
├── data/
│   ├── raw/MERGED_CSV/        # 63 tệp CSV gốc của CICIoT2023 (chỉ đọc, không đưa lên Git)
│   └── demo/demo_traffic.csv  # Dữ liệu mẫu kiểm thử suy luận
└── research/                  # Không gian mã nguồn & thực nghiệm chính
    ├── src/                   # Mã nguồn Python dùng chung (paths, data_utils, eval_utils...)
    ├── notebooks/             # Jupyter Notebooks chạy tuần tự từ trên xuống dưới
    │   ├── 00_environment.ipynb
    │   ├── 01_data_audit.ipynb
    │   ├── 02_preprocessing.ipynb
    │   └── 03_random_forest.ipynb
    ├── artifacts/             # Dữ liệu đã chia và mô hình đã huấn luyện (.joblib, local)
    ├── results/               # Bảng kết quả thực nghiệm (.csv, .json)
    ├── figures/               # Biểu đồ độ phân giải cao (300 DPI)
    └── tests/                 # Kiểm thử tự động mô hình & quy trình
```

## Hướng dẫn tái lập (Reproducibility)

1. Kích hoạt môi trường ảo `.venv`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. (Nếu cài trên máy mới) Cài đặt thư viện:
   ```powershell
   pip install -r requirements.txt
   ```
3. Đảm bảo đã giải nén 63 tệp CSV gốc của CICIoT2023 vào `data/raw/MERGED_CSV/`.
4. Chạy tuần tự các notebook trong `research/notebooks/` từ `00_environment.ipynb` đến `03_random_forest.ipynb`, hoặc chạy trực tiếp pipeline kiểm thử:
   ```powershell
   python research/tests/test_rf_model.py
   ```
