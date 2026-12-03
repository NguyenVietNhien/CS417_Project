# Phân cụm và Dự đoán Giá Nhà trọ quanh ĐH Duy Tân (Đà Nẵng)

## 1. Thành viên nhóm
- Nguyễn Viết Nhiên - 30211134380
- Phạm Phú Tấn 30211164507
- Võ Thái Kiệt 30211140381
- Trần Duy Thuận 30216554750

## 2. Cấu trúc thư mục
- `data/`: Dữ liệu thô đã ẩn danh thông tin cá nhân (`DTU-Rent2026 - thu thập dữ liệu.csv`)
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
