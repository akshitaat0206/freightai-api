import pandas as pd
import joblib


# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

model_package = joblib.load("freight_model.pkl")

model = model_package["model"]
feature_names = model_package["feature_names"]


# ==========================================
# 2. PREDICTION FUNCTION
# ==========================================

def predict_freight_rate(
    route,
    vessel_type,
    cargo_type,
    cargo_quantity,
    distance,
    fuel_price,
    port_congestion,
    weather,
    date
):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "Date": pd.to_datetime(date),
        "Route_Origin_Destination": route,
        "Vessel_Type": vessel_type,
        "Cargo_Type": cargo_type,
        "Cargo_Quantity_Tonnes": cargo_quantity,
        "Distance_Nautical_Miles": distance,
        "Fuel_Price_USD_per_MT": fuel_price,
        "Port_Congestion": port_congestion,
        "Weather": weather
    }])


    # ==========================================
    # 3. DATE FEATURE ENGINEERING
    # ==========================================

    input_data["Year"] = input_data["Date"].dt.year
    input_data["Month"] = input_data["Date"].dt.month
    input_data["Day"] = input_data["Date"].dt.day
    input_data["DayOfWeek"] = input_data["Date"].dt.dayofweek

    input_data = input_data.drop(columns=["Date"])


    # ==========================================
    # 4. ENCODE CATEGORICAL FEATURES
    # ==========================================

    categorical_columns = [
        "Route_Origin_Destination",
        "Vessel_Type",
        "Cargo_Type",
        "Port_Congestion",
        "Weather"
    ]

    input_data = pd.get_dummies(
        input_data,
        columns=categorical_columns,
        drop_first=True
    )


    # ==========================================
    # 5. MATCH TRAINING FEATURES
    # ==========================================

    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=False
    )


    # ==========================================
    # 6. MAKE PREDICTION
    # ==========================================

    prediction = model.predict(input_data)[0]

    return prediction


# ==========================================
# 7. TEST PREDICTION
# ==========================================

if __name__ == "__main__":

    predicted_rate = predict_freight_rate(
        route="Gladstone-Vizag",
        vessel_type="Capesize",
        cargo_type="Iron Ore",
        cargo_quantity=150000,
        distance=4000,
        fuel_price=520,
        port_congestion="High",
        weather="Moderate",
        date="2026-08-29"
    )

    print("\n==========================================")
    print("       FREIGHTAI RATE PREDICTION")
    print("==========================================")
    print(f"Predicted Freight Rate: ${predicted_rate:.2f} per tonne")
    print("==========================================")

