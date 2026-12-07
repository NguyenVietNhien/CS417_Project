from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict_rooms

st.set_page_config(
    page_title="Dự đoán giá phòng trọ",
    page_icon="🏠",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "rent_clean.csv"

CATEGORICAL_COLUMNS = ["district", "campus", "room_type"]
NUMERIC_COLUMNS = ["distance_km", "electricity_price"]


@st.cache_data
def load_form_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện tại {DATA_PATH}.")

    data = pd.read_csv(DATA_PATH)
    required_columns = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Dữ liệu huấn luyện thiếu các cột: " + ", ".join(missing_columns)
        )

    options = {
        column: sorted(data[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }
    if any(not values for values in options.values()):
        raise ValueError("Không tìm thấy đủ giá trị quận, cơ sở và loại phòng trong dữ liệu.")

    empty_numeric_columns = [
        column for column in NUMERIC_COLUMNS if not data[column].notna().any()
    ]
    if empty_numeric_columns:
        raise ValueError(
            "Dữ liệu huấn luyện không có giá trị cho: "
            + ", ".join(empty_numeric_columns)
        )

    ranges = {
        column: (float(data[column].min()), float(data[column].median()), float(data[column].max()))
        for column in NUMERIC_COLUMNS
    }
    return options, ranges


st.title("Dự đoán giá phòng trọ quanh ĐH Duy Tân")
st.caption(
    "Nhập thông tin phòng để ước tính giá thuê theo mô hình đã huấn luyện. "
    "Kết quả chỉ mang tính tham khảo."
)

try:
    form_options, training_ranges = load_form_data()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.form("rent_prediction_form"):
    location_column, details_column = st.columns(2)

    with location_column:
        st.subheader("Vị trí và loại phòng")
        district = st.selectbox("Quận", form_options["district"])
        campus = st.selectbox("Cơ sở", form_options["campus"])
        room_type = st.selectbox("Loại phòng", form_options["room_type"])
        distance_km = st.number_input(
            "Khoảng cách đến trường (km)",
            min_value=0.0,
            max_value=100.0,
            value=training_ranges["distance_km"][1],
            step=0.1,
        )
        distance_min, _, distance_max = training_ranges["distance_km"]
        st.caption(
            f"Dữ liệu huấn luyện: {distance_min:g}–{distance_max:g} km."
        )

    with details_column:
        st.subheader("Chi phí và tiện ích")
        electricity_price_vnd = st.number_input(
            "Giá điện (đồng/kWh)",
            min_value=0,
            max_value=100000,
            value=int(training_ranges["electricity_price"][1] * 1000),
            step=100,
        )
        electricity_min, _, electricity_max = training_ranges["electricity_price"]
        st.caption(
            f"Dữ liệu huấn luyện: {electricity_min * 1000:g}–"
            f"{electricity_max * 1000:g} đồng/kWh."
        )

        has_mezzanine = st.checkbox("Có gác lửng")
        has_ac = st.checkbox("Có máy lạnh", value=True)
        free_hours = st.checkbox("Giờ giấc tự do", value=True)
        shared_owner = st.checkbox("Ở chung chủ")

    submitted = st.form_submit_button(
        "Dự đoán giá thuê",
        type="primary",
        use_container_width=True,
    )

if submitted:
    room = {
        "distance_km": distance_km,
        "electricity_price": electricity_price_vnd / 1000,
        "has_mezzanine": int(has_mezzanine),
        "has_ac": int(has_ac),
        "free_hours": int(free_hours),
        "shared_owner": int(shared_owner),
        "district": district,
        "campus": campus,
        "room_type": room_type,
    }

    try:
        result = predict_rooms([room])
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        if not (
            training_ranges["distance_km"][0]
            <= distance_km
            <= training_ranges["distance_km"][2]
        ) or not (
            training_ranges["electricity_price"][0]
            <= room["electricity_price"]
            <= training_ranges["electricity_price"][2]
        ):
            st.warning(
                "Khoảng cách hoặc giá điện nằm ngoài phạm vi dữ liệu huấn luyện; "
                "kết quả có thể kém tin cậy hơn."
            )

        predicted_price = result.loc[0, "predicted_price_million"]
        st.divider()
        st.subheader("Kết quả dự đoán")
        st.metric(
            "Giá thuê ước tính",
            f"{predicted_price:.2f} triệu đồng/tháng",
        )
        st.write(
            f"{room_type} tại {district}, cách cơ sở {campus} "
            f"{distance_km:g} km."
        )
