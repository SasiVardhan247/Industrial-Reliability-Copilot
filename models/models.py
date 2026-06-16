import whisper
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration
)

def load_reasoning_llm():
    model_name = "Qwen/Qwen2.5-3B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto"
    )

    reasoning_llm = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=300,
        do_sample=False
    )

    return reasoning_llm

def load_vision_model():
    model_name = "Qwen/Qwen2.5-VL-7B-Instruct"

    processor = AutoProcessor.from_pretrained(model_name)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    return processor, model


def load_speech_model():
    return whisper.load_model("medium")


_REASONING_LLM = None
_VISION_MODEL = None
_VISION_PROCESSOR = None
_SPEECH_MODEL = None


def get_reasoning_llm():
    global _REASONING_LLM

    if _REASONING_LLM is None:
        print("Loading Reasoning LLM...")
        _REASONING_LLM = load_reasoning_llm()

    return _REASONING_LLM


def get_vision_model():
    global _VISION_MODEL
    global _VISION_PROCESSOR

    if _VISION_MODEL is None:
        print("Loading Vision Model...")
        _VISION_PROCESSOR, _VISION_MODEL = load_vision_model()

    return _VISION_PROCESSOR, _VISION_MODEL


def get_speech_model():
    global _SPEECH_MODEL

    if _SPEECH_MODEL is None:
        print("Loading Speech Model...")
        _SPEECH_MODEL = load_speech_model()

    return _SPEECH_MODEL




