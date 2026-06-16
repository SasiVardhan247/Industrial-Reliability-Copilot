from agents.copilot_agent import TechnicianCopilot
from utils.llm import load_llm


def vision_agent(image_path):
    return {
        "equipment": "Bearing",
        "fault": "Overheating",
        "severity": "High",
        "confidence": 0.92
    }


def rag_agent(query):
    return "Step 1: Shutdown\nStep 2: Replace bearing"


def run():

    # ✅ Load LLM INSIDE main
    llm, sampling_params = load_llm()

    machine_info = {
        "machine_id": "M3",
        "predicted_rul": 18,
        "risk": "HIGH"
    }

    copilot = TechnicianCopilot(
        machine_info=machine_info,
        vision_agent=vision_agent,
        rag_agent=rag_agent,
        llm=llm,
        sampling_params=sampling_params
    )

    copilot.upload_image("/data/images/bearing_wear/bw_006.jpg")

    print("Running first query...")
    print(copilot.ask("Analyze this machine"))
    print(copilot.ask("How do I repair it?"))


# ✅ CRITICAL
if __name__ == "__main__":
    run()