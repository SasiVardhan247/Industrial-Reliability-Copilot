# utils/llm.py

from vllm import LLM, SamplingParams
from config.settings import *

def load_llm():
    print("=" * 50)
    print("Loading LLM...")
    print("=" * 50)

    llm = LLM(
        model=MODEL_NAME,
        dtype="float16",
    
        # ✅ HARD LIMITS
        max_model_len=1024,
        gpu_memory_utilization=0.4,
    
        # ✅ ABSOLUTE CONTROL (CRITICAL FIX)
        kv_cache_memory_bytes=10 * 1024**3,  # ~10GB KV cache ONLY
    
        # ✅ Stability
        enforce_eager=True,
        max_num_seqs=2,
        max_num_batched_tokens=2048,
        swap_space=2,
    )

    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS
    )

    print("=" * 50)
    print("LLM Loaded Successfully")
    print("=" * 50)

    return llm, sampling_params