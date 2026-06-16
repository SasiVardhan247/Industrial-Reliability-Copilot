import json
import re
from PIL import Image

def parse_vision_output(text):

    matches = re.findall(r'\{.*?\}', text, re.DOTALL)

    if matches:
        try:
            return json.loads(matches[-1])
        except:
            pass

    return {
        "equipment": "Unknown",
        "fault": "Unknown",
        "severity": "Unknown",
        "symptoms": []
    }


def describe_image(image,model,processor):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": """
Describe the industrial object focusing on:

1. Object type (pipe, motor, gear, bearing, etc.)
2. Visible damage or defects
3. VERY IMPORTANT: dynamic signals (fluid, steam, heat)

----------------------------------------
OBJECT IDENTIFICATION:

Common types:
- Pipeline → long pipes, joints, flanges
- Bearing Assembly → circular ring with rollers inside
- Motor → cylindrical machine housing (may have fins)
- Gearbox → visible gears or mechanical teeth

IMPORTANT:
- Use shape + internal structure + context
- Do NOT rely on shape alone

----------------------------------------
LEAKAGE DETECTION (HIGHEST PRIORITY):

Leakage = ANY uncontrolled release of fluid (liquid OR gas OR steam)

Look for:

LIQUID LEAKAGE:
- water or liquid dripping, spraying, or flowing
- thin continuous streams or droplets
- vertical streaks caused by gravity
- wet surfaces or pooling

STEAM / GAS LEAKAGE:
- white or gray cloud coming from pipe
- vapor spreading outward in air
- continuous discharge from pipe joint

→ If liquid OR steam is escaping from pipe → it is LEAKAGE

----------------------------------------
VISUAL DISTINCTION:

LIQUID:
- sharp lines, droplets, downward flow
- clear or reflective streaks
- forms wet surfaces

STEAM:
- cloudy, diffuse, fog-like
- spreads outward, not downward lines
- no sharp edges

----------------------------------------
OVERHEATING DETECTION:

Overheating is present ONLY if:

- metal is glowing red or orange
- burn marks or charred surface
- thermal discoloration (blue/brown heat tint)
- heat distortion visible

IMPORTANT:
- steam leaking from pipe ≠ overheating
- overheating requires hot equipment itself

DO NOT:
- treat shine/reflection as heat
- treat rust or red color as overheating

----------------------------------------
PRIORITY LOGIC:

1. If fluid (liquid OR steam) is escaping → LEAKAGE ✅
2. Else if strong heat signs exist → OVERHEATING ✅
3. Else visible surface damage → CORROSION / WEAR ✅
4. Use shape only if no strong signals exist

----------------------------------------
FINAL INSTRUCTIONS:

- Describe clearly and factually
- Mention leakage if fluid or steam is escaping
- Mention overheating ONLY if true thermal signs exist
- Do NOT mention people
- Keep it short and precise
"""}
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.6,
        repetition_penalty=1.1
    )

    output = processor.batch_decode(
        output_ids,
        skip_special_tokens=True
    )[0]

    if "assistant" in output.lower():
        output = output.split("assistant")[-1].strip()

    return output

def convert_to_json(description,model,processor):

    prompt = f"""
Convert this industrial inspection into JSON.

Description:
{description}

Choose ONLY ONE value for each field.

Equipment options:
Compressor, Pump, Motor, Bearing Assembly, Pipeline, Gearbox

Fault options:
Bearing Wear, Corrosion, Crack, Leakage, Overheating

Fault Mapping Priority:

- If glowing, steam, or heat → Overheating (HIGH priority)
- If fluid spray or dripping → Leakage
- If rust or discoloration → Corrosion
- If cracks visible → Crack
- If smooth wear or damage → Bearing Wear

Overheating rules:
- Use ONLY if clear heat signs exist:
  red/orange glow, steam, burn marks, thermal discoloration

- Do NOT use if:
  surface is only shiny or reflective without heat effects

Severity options:
LOW, MEDIUM, HIGH, CRITICAL

Severity rules:
- Small localized issue → LOW
- Single minor leak → MEDIUM
- Multiple leaks or corrosion spread → HIGH
- Explosive failure or major rupture → CRITICAL

Return ONLY JSON:

{{
  "equipment": "",
  "fault": "",
  "severity": "",
  "symptoms": ["", "", ""]
}}

Rules:
- Select ONE value from each list
- Do NOT write all options
- Fill all fields
- No explanation
"""

    inputs = processor(
        text=[prompt],
        return_tensors="pt"
    ).to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        temperature=0.0
    )

    output = processor.batch_decode(
        output_ids,
        skip_special_tokens=True
    )[0]

    return output

def safe_json(result, description):

    desc = description.lower()

    if result["equipment"] == "Unknown":

        if "pipe" in desc:
            return {
                "equipment": "Pipeline",
                "fault": "Leakage",
                "severity": "CRITICAL",
                "symptoms": ["fluid leakage", "pipe rupture", "spray"]
            }

        if "wheel" in desc or "ring" in desc:
            result["equipment"] = "Bearing Assembly"

    return result

def clean_output(text):

    if "{" in text:
        text = text[text.find("{"):]
    return text


def vision_agent(image_path,model,processor):

    image = Image.open(image_path).convert("RGB")

    # ✅ Step 1
    desc = describe_image(image,model,processor)
    print("\nSTEP 1:\n", desc)

    # ✅ Step 2
    raw_json = convert_to_json(desc,model,processor)
    raw_json = clean_output(raw_json)

    print("\nSTEP 2 RAW:\n", raw_json)

    # ✅ Parse
    result = parse_vision_output(raw_json)

    # ✅ Safety layer
    result = safe_json(result, desc)

    return result



