from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Xác định đường dẫn tuyệt đối từ thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "rent_clean.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_rent_model.joblib"

NUM_COLS = ["distance_km", "electricity_price"]
BIN_COLS = ["has_mezzanine", "has_ac", "free_hours", "shared_owner"]
CAT_COLS = ["district", "campus", "room_type"]
TARGET_COL = "price_million"
SEED = 42


def build_pipeline() -> Pipeline:
    """Tạo Pipeline tiền xử lý + Gradient Boosting đã tinh chỉnh."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUM_COLS),
            ("bin", SimpleImputer(strategy="most_frequent"), BIN_COLS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), CAT_COLS),
        ]
    )

    model = GradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=2,
        n_estimators=100,
        random_state=SEED,
    )

    return Pipeline([("prep", preprocessor), ("model", model)])


def main():
    # 2. Đọc dữ liệu sạch và chia Train/Test (80/20, cố định seed = 42)
    df = pd.read_csv(DATA_PATH)
    X = df[NUM_COLS + BIN_COLS + CAT_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    pipe = build_pipeline()

    # 3. Đánh giá 5-Fold Cross-Validation trên tập Train (tránh data leakage)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_validate(
        pipe, X_train, y_train, cv=cv,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
    )
    cv_rmse = -cv_scores["test_rmse"].mean()
    cv_r2 = cv_scores["test_r2"].mean()

    # 4. Huấn luyện trên toàn bộ Train và chấm điểm trên tập Test
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)

    # 5. Lưu mô hình
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)

    print("=== HUẤN LUYỆN HOÀN TẤT (Gradient Boosting Tuned, seed=42) ===")
    print(f"5-Fold CV  | RMSE: {cv_rmse:.3f} triệu | R2: {cv_r2:.3f}")
    print(f"Tập Test   | MAE:  {test_mae:.3f} triệu | RMSE: {test_rmse:.3f} triệu | R2: {test_r2:.3f}")
    print(f"Đã lưu mô hình tại: {MODEL_PATH}")


if __name__ == "__main__":
    main()