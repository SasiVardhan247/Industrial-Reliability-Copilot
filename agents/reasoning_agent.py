import json


# ✅ SENSOR KNOWLEDGE
SENSOR_KNOWLEDGE = {
    "sensor_2": "Fan inlet flow",
    "sensor_3": "Low pressure compressor temperature",
    "sensor_4": "Compressor pressure",
    "sensor_7": "Core engine temperature",
    "sensor_8": "Bypass airflow",
    "sensor_11": "Air flow efficiency",
    "sensor_12": "High pressure compressor efficiency",
    "sensor_13": "Compressor discharge temperature",
    "sensor_15": "Rotor vibration",
    "sensor_17": "Turbine temperature",
    "sensor_20": "Pressure ratio",
    "sensor_21": "Fuel flow rate"
}

# ✅ ROOT CAUSE MAP
ROOT_CAUSE_MAP = {
    "sensor_2": "Air intake inefficiency",
    "sensor_3": "Low pressure compressor degradation",
    "sensor_4": "Pressure instability",
    "sensor_7": "Thermal stress",
    "sensor_8": "Airflow imbalance",
    "sensor_11": "Efficiency loss",
    "sensor_12": "Compressor degradation",
    "sensor_13": "Overheating in compressor stage",
    "sensor_15": "Bearing wear",
    "sensor_17": "Turbine overheating",
    "sensor_20": "Seal leakage",
    "sensor_21": "Fuel imbalance"
}

# ✅ DOWNTIME MAP
DOWNTIME_MAP = {
    "Bearing wear": "2-4 hours",
    "Compressor degradation": "4-8 hours",
    "Seal leakage": "3-5 hours",
    "Fuel imbalance": "1-2 hours",
    "Pressure instability": "2-3 hours",
    "Thermal stress": "3-6 hours",
    "Turbine overheating": "6-10 hours",
    "Corrosion": "6-12 hours"   # ✅ ADD THIS
}

# ✅ SENSOR EXPLANATION
def explain_sensors(sensor_list):
    return [
        {"sensor": s, "meaning": SENSOR_KNOWLEDGE[s]}
        for s in sensor_list if s in SENSOR_KNOWLEDGE
    ]


# ✅ ROOT CAUSES
def identify_root_causes(sensor_list):
    return list(set(
        ROOT_CAUSE_MAP[s]
        for s in sensor_list if s in ROOT_CAUSE_MAP
    ))


# ✅ PRIORITY
def get_priority(risk):
    return {
        "CRITICAL": "P1",
        "HIGH": "P2",
        "MEDIUM": "P3"
    }.get(risk, "P4")


# ✅ DOWNTIME
def estimate_downtime(causes):
    for c in causes:
        if c in DOWNTIME_MAP:
            return DOWNTIME_MAP[c]
    return "Unknown"


# ✅ MAIN AGENT
def reasoning_agent(predictive_output, document_output,vision_output,reasoning_llm):

    # ✅ Step A: Convert sensors & causes to clean text
    sensors = explain_sensors(predictive_output["top_sensors"])
    causes = identify_root_causes(predictive_output["top_sensors"])

    equipment = vision_output.get("equipment", "Unknown")
    fault = vision_output.get("fault", "Unknown")
    severity = vision_output.get("severity", "Unknown")
    visual_symptoms = vision_output.get("symptoms", [])

    sensor_text = ", ".join([s["meaning"] for s in sensors])
    cause_text = ", ".join(causes)
    symptom_text = ", ".join(visual_symptoms) if visual_symptoms else "None"

    priority = get_priority(predictive_output["risk"])

    if fault in DOWNTIME_MAP:
        downtime = DOWNTIME_MAP[fault]
    else:
        downtime = estimate_downtime(causes)


    # ✅ Step B: Clean and limit context
    context = "\n".join(document_output["context"].split("\n")[:3])

    # ✅ Step C: Build proper prompt
    prompt = f"""
You are a senior industrial maintenance expert.

Equipment:
- Type: {equipment}

Machine Status:
- RUL: {predictive_output['predicted_rul']}
- Health: {predictive_output['health_score']}
- Risk: {predictive_output['risk']}

Visual Inspection:
- Fault Detected: {fault}
- Severity: {severity}
- Observed Symptoms: {symptom_text}

Sensor Observations:
{sensor_text}

Possible Root Causes:
{cause_text}

Maintenance Reference:
{context}

Task:
Provide:

1. Most likely root cause (combine sensors + vision)
2. Recommended maintenance action
3. Safety precautions

Keep under 120 words.
Be precise and actionable.
Do not repeat input.
"""

    prompt += "\nLimit response to under 120 words."


    response = reasoning_llm(prompt)[0]["generated_text"]

    clean_response = response[len(prompt):].strip()

    clean_response = clean_response.replace("```markdown", "").strip()
    clean_response = clean_response.replace("```", "").strip()
    # ✅ Remove 'plaintext' keyword
    clean_response = clean_response.replace("plaintext", "").strip()

    # ✅ Remove duplicated numbered sections
    if "1." in clean_response:
        clean_response = clean_response.split("1.")[0].strip()
        clean_response = clean_response.strip()

    # ✅ Keep only first 3 sections (FINAL CLEANING)
    lines = clean_response.split("\n")

    filtered = []
    for line in lines:
        if line.strip() != "":
            filtered.append(line)
        if len(filtered) >= 6:   # stops extra garbage / repetition
            break

    clean_response = "\n".join(filtered)

    parts = clean_response.split("Safety precautions:")
    if len(parts) > 2:
        clean_response = parts[0] + "Safety precautions:" + parts[1]

    # ✅ Final structured result
    return {
        "equipment": equipment,
        "visual_fault": fault,
        "severity": severity,
        "visual_symptoms": visual_symptoms,   # ✅ NEW
        "predicted_rul": predictive_output["predicted_rul"],
        "risk": predictive_output["risk"],
        "sensor_analysis": sensors,
        "possible_root_causes": causes,
        "maintenance_priority": priority,
        "estimated_downtime": downtime,
        "llm_recommendation": clean_response,
        "sources": document_output["sources"],
    }
