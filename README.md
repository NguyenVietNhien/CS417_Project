# Phân cụm và Dự đoán Giá Nhà trọ quanh ĐH Duy Tân (Đà Nẵng)

## 1. Thành viên nhóm
- [Họ tên 1 - MSSV]
- [Họ tên 2 - MSSV]
- [Họ tên 3 - MSSV]
- [Họ tên 4 - MSSV]

## 2. Cấu trúc thư mục
- `data/raw/`: Dữ liệu thô đã ẩn danh thông tin cá nhân (`DTU-Rent2026 - thu thập dữ liệu.csv`)
- `data/processed/`: Dữ liệu đã làm sạch (`rent_clean.csv`)
- `notebooks/`: Mã nguồn phân tích và huấn luyện theo thứ tự `01` -> `05`
- `models/`: Mô hình tốt nhất đã lưu (`best_rent_model.joblib`)
- `results/`: Các biểu đồ EDA, phân cụm, Feature Importance, Ablation Study

## 3. Hướng dẫn cài đặt môi trường
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
