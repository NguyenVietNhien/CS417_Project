from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_rent_model.joblib"


def predict_rooms(rooms: list[dict]) -> pd.DataFrame:
    """Nạp mô hình đã lưu và dự đoán giá cho danh sách phòng mới."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Chưa thấy file mô hình tại {MODEL_PATH}. Hãy chạy 'python src/train.py' trước."
        )

    model = joblib.load(MODEL_PATH)
    df_new = pd.DataFrame(rooms)
    df_new["predicted_price_million"] = model.predict(df_new).round(2)
    return df_new


if __name__ == "__main__":
    # Ví dụ 2 phòng mẫu quanh ĐH Duy Tân (có thể sửa thông số trực tiếp khi demo bảo vệ)
    sample_rooms = [
        {
            "distance_km": 1.5,
            "electricity_price": 3500,
            "has_mezzanine": 1,
            "has_ac": 1,
            "free_hours": 1,
            "shared_owner": 0,
            "district": "LienChieu",
            "campus": "HoaKhanh",
            "room_type": "PhongTro",
        },
        {
            "distance_km": 1.0,
            "electricity_price": 4000,
            "has_mezzanine": 0,
            "has_ac": 1,
            "free_hours": 1,
            "shared_owner": 0,
            "district": "HaiChau",
            "campus": "NguyenVanLinh",
            "room_type": "CCMN",
        },
    ]

    result = predict_rooms(sample_rooms)
    cols_show = ["room_type", "district", "campus", "distance_km", "has_ac", "predicted_price_million"]
    print("=== KẾT QUẢ DỰ ĐOÁN GIÁ PHÒNG MỚI ===")
    print(result[cols_show].to_string(index=False))