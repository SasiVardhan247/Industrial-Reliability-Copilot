# -----------------------------
# INTENT CLASSIFICATION
# -----------------------------
def classify_voice_intent(text):

    q = text.lower()

    keywords = {
        "maintenance_procedure": ["how", "replace", "repair", "fix"],
        "root_cause_analysis": ["why", "cause", "reason"],
        "safety_guidance": ["safe", "safety", "precaution"],
        "downtime_estimation": ["downtime", "shutdown"]
    }

    for intent, words in keywords.items():
        if any(w in q for w in words):
            return intent

    return "general_query"


# -----------------------------
# MAIN SPEECH AGENT
# -----------------------------
def speech_agent(audio_file,model):
    """
    Input:
        audio_file → filepath from Gradio (wav/mp3)

    Output:
        {
            "query": transcribed text,
            "intent": detected intent,
            "source": "voice"
        }
    """

    # ✅ Transcribe
    result = model.transcribe(audio_file)

    transcript = result["text"].strip()

    # ✅ Intent detection
    intent = classify_voice_intent(transcript)

    return {
        "query": transcript,
        "intent": intent,
        "source": "voice"
    }