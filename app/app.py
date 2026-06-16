import gradio as gr
import json

# Agents
from agents.predictive_agent import predictive_agent
from agents.document_agent import document_agent
from agents.reasoning_agent import reasoning_agent
from agents.vision_agent import vision_agent
from agents.speech_agent import speech_agent


# -----------------------------
# Global State
# -----------------------------
machine_state = {}
inspection_state = {}
chat_history = []


# -----------------------------
# Telemetry Step
# -----------------------------
def telemetry_workflow(sequence):
    global machine_state

    result = predictive_agent(sequence)
    machine_state = result

    report = f"""
Predicted RUL: {result.get('predicted_rul')}

Risk: {result.get('risk')}

Health Score: {result.get('health_score')}

Top Sensors:
{result.get('top_sensors')}

Recommendation:
{result.get('recommendation')}
"""
    return report


# -----------------------------
# Vision Step
# -----------------------------
def inspection_workflow(image):
    global inspection_state

    result = vision_agent(image)
    inspection_state = result

    report = f"""
Equipment:
{result.get('equipment')}

Fault:
{result.get('fault')}

Severity:
{result.get('severity')}

Symptoms:
{result.get('symptoms')}
"""
    return report


# -----------------------------
# Copilot Chat
# -----------------------------
def maintenance_chat(user_message, history):
    global machine_state
    global inspection_state

    rag_context = document_agent(user_message)

    response = reasoning_agent(
        machine_state,
        inspection_state,
        rag_context,
        user_message
    )

    history.append((user_message, str(response)))
    return history, history


# -----------------------------
# Voice Chat
# -----------------------------
def voice_chat(audio_file, history):
    global machine_state
    global inspection_state

    voice_result = speech_agent(audio_file)
    query = voice_result.get("query")

    rag_context = document_agent(query)

    response = reasoning_agent(
        machine_state,
        inspection_state,
        rag_context,
        query
    )

    history.append((query, str(response)))
    return history, history


# -----------------------------
# UI
# -----------------------------
with gr.Blocks(title="Industrial Reliability Copilot") as demo:

    gr.Markdown("# Industrial Reliability Copilot")

    # -------------------------
    # Tab 1: Predictive Monitoring
    # -------------------------
    with gr.Tab("Predictive Monitoring"):

        telemetry_input = gr.Textbox(label="Telemetry Sequence")

        telemetry_btn = gr.Button("Analyze")

        telemetry_output = gr.Textbox(
            lines=15,
            label="Prediction"
        )

        telemetry_btn.click(
            telemetry_workflow,
            inputs=telemetry_input,
            outputs=telemetry_output
        )

    # -------------------------
    # Tab 2: Visual Inspection
    # -------------------------
    with gr.Tab("Visual Inspection"):

        image_input = gr.Image(type="filepath")

        inspect_btn = gr.Button("Inspect Equipment")

        image_output = gr.Textbox(lines=15)

        inspect_btn.click(
            inspection_workflow,
            inputs=image_input,
            outputs=image_output
        )

    # -------------------------
    # Tab 3: Maintenance Copilot
    # -------------------------
    with gr.Tab("Maintenance Copilot"):

        chatbot = gr.Chatbot(height=500)

        state = gr.State([])

        user_input = gr.Textbox(label="Ask a Question")

        ask_btn = gr.Button("Ask")

        audio_input = gr.Audio(type="filepath")

        voice_btn = gr.Button("Ask via Voice")

        # Text chat
        ask_btn.click(
            maintenance_chat,
            inputs=[user_input, state],
            outputs=[chatbot, state]
        )

        # Voice chat
        voice_btn.click(
            voice_chat,
            inputs=[audio_input, state],
            outputs=[chatbot, state]
        )

# -----------------------------
# Launch
# -----------------------------
if __name__ == "__main__":
    demo.launch(share=True)
