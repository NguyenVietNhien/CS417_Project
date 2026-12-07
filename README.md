# Phân cụm và Dự đoán Giá Nhà trọ quanh ĐH Duy Tân (Đà Nẵng)

## 1. Thành viên nhóm
	1. VÕ THÁI KIỆT				MSSV: 30211140381
	2. NGUYỄN VIẾT NHIÊN		MSSV: 30211134380
	3. PHẠM PHÚ TẤN				MSSV: 30211164507
	4. TRẦN DUY THUẬN			MSSV: 30216554750


## 2. Cấu trúc thư mục
- `data/raw/`: Dữ liệu thô đã ẩn danh thông tin cá nhân (`DTU-Rent2026 - thu thập dữ liệu.csv`)
- `data/processed/`: Dữ liệu đã làm sạch (`rent_clean.csv`)
- `notebooks/`: Mã nguồn phân tích và huấn luyện theo thứ tự `01` -> `05`
- `models/`: Mô hình tốt nhất đã lưu (`best_rent_model.joblib`)
- `results/`: Các biểu đồ EDA, phân cụm, Feature Importance, Ablation Study

## 3. Hướng dẫn cài đặt môi trường
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

## 4. Chạy giao diện dự đoán
Từ thư mục gốc của dự án, chạy:

```powershell
streamlit run src/app.py
```

Ứng dụng sẽ mở giao diện trong trình duyệt. Nhập thông tin phòng và chọn **Dự đoán giá thuê** để xem giá ước tính. Giá điện được nhập theo đồng/kWh và tự quy đổi theo đơn vị dữ liệu huấn luyện.
