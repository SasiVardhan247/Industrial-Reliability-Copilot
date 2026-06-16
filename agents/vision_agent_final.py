import re
import json
import base64
import cv2
import numpy as np
from PIL import Image

VISION_PROMPT = """
You are an industrial equipment inspection expert.

Analyze the image and return ONLY valid JSON.

Schema:

{
  "equipment":"",
  "component_type":"",
  "condition":"",
  "fault_detected":false,
  "fault":"",
  "severity":"",
  "confidence":0.0,
  "visual_observations":[],
  "image_summary":""
}

Rules:

- Identify equipment if visible.
- Identify visible faults if present.
- Do not guess hidden damage.
- Explain observations.
- Confidence must be between 0 and 1.
- Return JSON only.
"""
def preprocess_image(image_path):
    img = Image.open(image_path)
    img = img.resize((512, 512))   # ✅ reduce token usage
    return img

def encode_image(image_input):

    if isinstance(image_input, str):

        img = preprocess_image(image_input)  # ✅ APPLY RESIZE

        import io
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")

        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    elif isinstance(image_input, np.ndarray):

        image_input = cv2.resize(image_input, (512, 512))  # ✅ resize

        _, buffer = cv2.imencode(".jpg", image_input)
        return base64.b64encode(buffer).decode("utf-8")

    else:
        raise ValueError(f"Unsupported type: {type(image_input)}")

def analyze_image(image_path,client,MODEL_NAME):

    image_b64 = encode_image(image_path)

    response = client.chat.completions.create(
        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": VISION_PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    }
                ]
            }
        ],

        temperature=0.1,
        max_tokens=512
    )

    return response.choices[0].message.content


def extract_json(text):

    # Try to extract JSON block
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Fallback safe structure
    return {
        "equipment": "Unknown",
        "component_type": "Unknown",
        "condition": "Unknown",
        "fault_detected": False,
        "fault": "",
        "severity": "",
        "confidence": 0.0,
        "visual_observations": [],
        "image_summary": "",
        "error": "Parsing failed"
    }

def vision_agent(image_path,client,model_name):

    raw_response = analyze_image(image_path,client,model_name)

    result = extract_json(raw_response)

    return result