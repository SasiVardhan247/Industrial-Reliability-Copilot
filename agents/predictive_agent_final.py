import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from tensorflow.keras.models import load_model

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================
# CONFIG
# ==============================
WINDOW_SIZE = 30

SCALER_PATH = os.path.join(BASE_DIR, "../models/scaler.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "../models/final_lstm_rul.keras")


#Adding sensors name and unit measure from the paper
columns = ['unit_number','time_(cycles)','operational_setting_1','operational_setting_2','operational_setting_3','T2_Total_temperature_at_fan_inlet_(°R)','T24_Total_temperature_at_LPC_outlet_(°R)','T30_Total_temperature_at_HPC_outlet_(°R)','T50_Total_temperature_at_LPT_outlet_(°R)','P2_Pressure_at_fan_inlet_(psia)','P15_Total_pressure_in_bypass-duct_(psia)','P30_Total_pressure_at_HPC_outlet_(psia)','Nf_Physical_fan_speed_(rpm)',
           'Nc_Physical_core_speed_(rpm)','epr_Engine_pressure_ratio_(P50/P2)','Ps30_Static_pressure_at_HPC_outlet_(psia)','phi_Ratio_of_fuel_flow_to_Ps30_(pps/psi)','NRf_Corrected_fan_speed_(rpm)','NRc_Corrected_core_speed_(rpm)','BPR_Bypass_Ratio','farB_Burner_fuel-air_ratio','htBleed_Bleed_Enthalpy','Nf_dmd_Demanded_fan_speed_(rpm)','PCNfR_dmd_Demanded_corrected_fan_speed_(rpm)','W31_HPT_coolant_bleed_(lbm/s)','W32_LPT_coolant_bleed_(lbm/s)', 26, 27 ]

nu_column = ['operational_setting_3', 'T2_Total_temperature_at_fan_inlet_(°R)', 'P2_Pressure_at_fan_inlet_(psia)', "P15_Total_pressure_in_bypass-duct_(psia)",
            'epr_Engine_pressure_ratio_(P50/P2)', 'farB_Burner_fuel-air_ratio', 'Nf_dmd_Demanded_fan_speed_(rpm)', 
            'PCNfR_dmd_Demanded_corrected_fan_speed_(rpm)',26,27,'NRc_Corrected_core_speed_(rpm)']

# All usable sensors after preprocessing
selected_sensors = [
    col for col in columns
    if col not in nu_column and col not in ["unit_number", "time_(cycles)"]
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# LOAD MODEL + SCALER
# ==============================
scaler = joblib.load(SCALER_PATH)
model = load_model(MODEL_PATH,compile=False)

# ==============================
# PREPROCESS FUNCTION
# ==============================
def preprocess_input(telemetry_df):

    # ✅ assign correct column names
    telemetry_df.columns = columns

    # ✅ drop unused features
    telemetry_df.drop(columns=nu_column, inplace=True)
    
    test_scaled = pd.DataFrame(np.c_[telemetry_df[["unit_number"]], scaler.transform(telemetry_df.drop(["unit_number","time_(cycles)"], axis=1))])
    
    return test_scaled


def test_preprocessing(data, feature_to_split, feature_to_drop, window_size = 30):
    """
    A preprocessing function for generating LSTM 3D data input for test, where output first dimension is the number of batches made from data, second dimension is window size (timesteps),
    and the third dimension is the number of features.
    This function will take only the last window data from every feature_to_split in order to make predictions.
    
    input: 
    -data: array, data to process in windows (DataFrame)
    -feature_to_split: the single feature which is used as index, list/str/int
    -feature_to_drop: self explanatory (list)
    
    output: a 3D array which contains the last window of data for each feature_to_split
    """
    assert(type(feature_to_drop) == list), f"feature_to_drop must be a list" 
    
    num_split = np.unique(data[feature_to_split])
    num_features = data.shape[1]-len(feature_to_drop)
    processed_data = np.zeros([0, window_size,num_features])
    
    for i in num_split:
        data_temp = data[data[feature_to_split] == i].drop(feature_to_drop, axis=1)
        singular_output_data = np.zeros([1, window_size,num_features])
        
        singular_output_data[0] = data_temp[-window_size:]
                
        processed_data = np.append(processed_data, singular_output_data, axis=0)

    return processed_data


def calculate_health_score(rul, max_rul=150):   # adjust max_rul if needed
    health = (rul / max_rul) * 100
    return float(round(max(0, min(100, health)), 2))


def evaluate_risk(rul):
    health = calculate_health_score(rul)
    risk_score = 100 - health

    if risk_score > 80:
        risk = "CRITICAL"
    elif risk_score > 60:
        risk = "HIGH"
    elif risk_score > 40:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "health_score": health,
        "risk_score": float(round(risk_score, 2)),
        "risk": risk
    }

def explain_prediction(sequence):
    """
    sequence shape: (WINDOW_SIZE, num_features)
    """
    # variability-based importance
    sensor_variation = np.std(sequence, axis=0)

    # rank sensors by variation (descending)
    ranking = np.argsort(sensor_variation)[::-1]

    # map indices → sensor names
    top_sensors = [selected_sensors[i] for i in ranking[:3]]

    return top_sensors

def generate_recommendation(rul):
    if rul < 20:
        return "Immediate maintenance required"
    elif rul < 50:
        return "Schedule maintenance soon"
    elif rul < 100:
        return "Monitor closely"
    else:
        return "System operating normally"

def check_alert(risk):
    return risk in ["CRITICAL", "HIGH"]
    
# ==============================
# MAIN PREDICT FUNCTION
# ==============================
def predict_rul(telemetry_df):
    
    telemetry_df_scaled = preprocess_input(telemetry_df)
    test_processed = test_preprocessing(telemetry_df_scaled, 0, [0], window_size=WINDOW_SIZE)
    
    predictions = model.predict(test_processed)
    
    # Return flat float values
    return predictions.flatten()


def predictive_agent(telemetry_df):
    # Step 1: Predict RUL
    rul_predictions = predict_rul(telemetry_df)

    results = []

    # Step 2: Process each unit separately
    units = telemetry_df["unit_number"].unique()

    for i, unit in enumerate(units):
        rul = float(rul_predictions[i])

        # Extract sequence for explainability
        unit_df = telemetry_df[telemetry_df["unit_number"] == unit]
        sequence = unit_df.drop(["unit_number", "time_(cycles)"], axis=1).values[-WINDOW_SIZE:]

        # Step 3: Health & Risk
        risk_data = evaluate_risk(rul)

        # Step 4: Top sensors
        top_sensors = explain_prediction(sequence)

        # Step 5: Recommendation
        recommendation = generate_recommendation(rul)

        # Step 6: Alert flag
        alert_required = check_alert(risk_data["risk"])

        # ✅ Final Output Format
        result = {
            "unit": int(unit),
            "predicted_rul": rul,
            "health_score": risk_data["health_score"],
            "risk": risk_data["risk"],
            "alert_required": alert_required,
            "top_sensors": top_sensors,
            "recommendation": recommendation
        }


        results.append(result)
        
    # ✅ Risk priority sorting
    risk_priority = {
        "CRITICAL": 4,
        "HIGH": 3,
        "MEDIUM": 2,
        "LOW": 1
    }

    results = sorted(
        results,
        key=lambda x: (
            risk_priority[x["risk"]],
            -x["predicted_rul"]
        ),
        reverse=True
    )

    return results
    