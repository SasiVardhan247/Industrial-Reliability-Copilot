# config/settings.py

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

TEMPERATURE = 0.2
TOP_P = 0.9
MAX_TOKENS = 768   # ✅ increase

#TEXT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
TEXT_MODEL = "Qwen/Qwen3-30B-A3B"
VISION_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

TEXT_URL= "http://127.0.0.1:8001/v1"
VISION_URL = "http://127.0.0.1:8000/v1"