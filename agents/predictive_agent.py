
import torch
import joblib
import numpy as np
import pandas as pd
import torch.nn as nn

selected_sensors = [
'sensor_2','sensor_3','sensor_4','sensor_7','sensor_8',
'sensor_11','sensor_12','sensor_13','sensor_15','sensor_17','sensor_20','sensor_21'
]

device = "cuda" if torch.cuda.is_available() else "cpu"

class TransformerRUL(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=12,
                nhead=4,
                batch_first=True,
                dropout=0.2
            ),
            num_layers=3
        )

        self.fc = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x[:, -1, :]
        return self.fc(x).squeeze()

model = TransformerRUL().to(device)
model.load_state_dict(torch.load("../models/predictive_model.pth", map_location=device))
model.eval()

scaler = joblib.load("../models/scaler_predictive.pkl")
MAX_RUL = 125

def predict_rul(sequence):

    model.eval()

    if isinstance(sequence, list):
        sequence = np.array(sequence)

    scaled_seq = scaler.transform(sequence)

    seq = torch.tensor(
        scaled_seq,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(seq)

    # ✅ CORRECT NOW
    rul = float(pred.item()) * 125

    return max(0, min(125, rul))

def calculate_health_score(rul, max_rul=MAX_RUL):   
    health = (rul / max_rul) * 100
    # Clamp + convert to float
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
        "health_score": float(health),
        "risk_score": float(round(risk_score, 2)),
        "risk": risk
    }

def explain_prediction(sequence):

    # ✅ Use variability instead of mean (better signal)
    sensor_variation = sequence.std(axis=0)

    ranking = np.argsort(sensor_variation)[::-1]

    return [
        selected_sensors[i]
        for i in ranking[:3]
    ]

def generate_recommendation(rul):

    if rul < 20:
        return "Immediate maintenance required"

    elif rul < 50:
        return "Schedule maintenance soon"

    elif rul < 100:
        return "Monitor closely"

    else:
        return "System operating normally"


def predictive_agent(sequence):

    rul = predict_rul(sequence)

    risk_result = evaluate_risk(rul)

    top_sensors = explain_prediction(sequence)

    recommendation = generate_recommendation(rul)

    return {
        "predicted_rul": float(round(rul, 2)),

        "top_sensors": top_sensors,

        "recommendation": recommendation,

        **risk_result
    }

def fleet_predictive_agent(
        telemetry_df,
        seq_len=30
):

    results = []

    units = telemetry_df["unit"].unique()

    for unit in units:

        machine_data = telemetry_df[
            telemetry_df["unit"] == unit
        ]
        

        if len(machine_data) < seq_len:
            continue

        # ✅ RAW sequence only
        sequence = machine_data[
            selected_sensors
        ].tail(seq_len).values
        
        prediction = predictive_agent(sequence)

        alert_required = (
            prediction["risk"] in ["CRITICAL", "HIGH"]
        )

        results.append({
            "unit": int(unit),
            "predicted_rul": prediction["predicted_rul"],
            "health_score": prediction["health_score"],
            "risk": prediction["risk"],
            "alert_required": alert_required,
            "top_sensors": prediction["top_sensors"],
            "recommendation": prediction["recommendation"]
        })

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

def fleet_dashboard(telemetry_df):

    results = fleet_predictive_agent(telemetry_df)

    df = pd.DataFrame(results)

    return df[
        [
            "unit",
            "predicted_rul",
            "health_score",
            "risk",
            "alert_required"
        ]
    ]


