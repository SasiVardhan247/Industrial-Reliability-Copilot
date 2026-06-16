import gradio as gr
import pandas as pd    
import re
import matplotlib.pyplot as plt

from huggingface_hub import login


import whisper
from gtts import gTTS
import tempfile

from agents.copilot_agent import TechnicianCopilot
from agents.predictive_agent_final import predictive_agent
from agents.vision_agent_final import vision_agent
from agents.document_intelligence_agent_final import rag_agent
from agents.speech_agent import speech_agent
# from utils.llm import load_llm
from utils.llms import router


# -----------------------------
# GLOBAL
# -----------------------------
copilot = None
telemetry_df = None
predictions = None
selected_machine = None
speech_model = None

# -----------------------------
# INIT
# -----------------------------
def init_copilot():
    global copilot
    global speech_model
    
    speech_model = whisper.load_model("medium")

    vision_client,vision_model = router.get_vision()
    text_client,text_model = router.get_text()
    
    copilot = TechnicianCopilot(
        vision_agent,
        rag_agent,
        text_client,text_model,
        vision_client,vision_model
    )

def text_to_speech(text):

    # ✅ Convert text → speech
    tts = gTTS(text)

    # ✅ Save temporary file
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")

    tts.save(temp_audio.name)

    return temp_audio.name



# -----------------------------
# CHAT HANDLER (STREAM)
# -----------------------------
def prepare_voice_text(text):
    # ✅ keep it short and natural
    lines = text.split("\n")

    if len(lines) > 0:
        return lines[0][:250]   # speak first line
    return text[:250]

def mic_handler(history, image):

    # ✅ record audio automatically
    audio = None  # (gradio will pass input later when streaming is supported)

    voice_data = speech_agent(audio)

    transcript = voice_data["query"]

    return transcript

# def show_toast(message):
#     return gr.update(
#         value=f"""
#         <div style="
#             position: fixed;
#             top: 20px;
#             right: 20px;
#             background-color: #ff4d4f;
#             color: white;
#             padding: 10px 20px;
#             border-radius: 5px;
#             font-weight: bold;
#             z-index: 9999;">
#             {message}
#         </div>

#         <script>
#         setTimeout(() => {{
#             const el = document.querySelector('[id^="component"]');
#             if(el) el.innerHTML="";
#         }}, 3000);
#         </script>
#         """,
#         visible=True
#     )


def chat_fn(message, history, image):
    # if not copilot.context.get("machine_id"):
    #     toast_update = show_toast("Please select a machine first")
    
    #     # ✅ no change in chat history
    #     history = history or []
    
    #     yield (
    #         history,
    #         get_debug_info(),
    #         render_workflow(),
    #         "",
    #         None,
    #         toast_update   # ✅ ADD THIS
    #     )
    #     return

    if history is None:
        history = []

    # ✅ Add user message
    if message:
        history.append({
            "role": "user",
            "content": message
        })


    

    response = ""
    buffer = ""   # ✅ speech buffer

    for token in copilot.stream(message):

        response += token
        buffer += token

        # ✅ Update chat UI
        if len(history) == 0 or history[-1]["role"] != "assistant":
            history.append({
                "role": "assistant",
                "content": response
            })
        else:
            history[-1]["content"] = response

        # ✅ STREAM TEXT ONLY
        yield history, get_debug_info(), render_workflow(), None

        # ✅ ✅ Sentence-based speech trigger
        sentences = re.split(r'(?<=[.!?])\s+', buffer)

        for sentence in sentences[:-1]:

            sentence = sentence.strip()

            if len(sentence) > 25:   # ✅ avoid tiny audio chunks
                audio_file = text_to_speech(sentence)

                # ✅ PLAY THIS CHUNK
                yield history, get_debug_info(), render_workflow(),  audio_file

        # ✅ keep incomplete part
        buffer = sentences[-1]

    # ✅ Final leftover buffer
    if buffer.strip():
        audio_file = text_to_speech(buffer.strip())
        yield history, get_debug_info(), render_workflow(),  audio_file

def voice_chat_fn(audio, history, image):
    
    # if not copilot.context.get("machine_id"):

    #     yield (
    #         history,
    #         get_debug_info(),
    #         render_workflow(),
    #         "",
    #         None,
    #         show_toast("Please select a machine first")
    #     )
    #     return

    if history is None:
        history = []

    if audio is None:
        yield history, {}, "", "", None
        return

    # ✅ Speech → Text
    voice_data = speech_agent(audio, speech_model)
    transcript = voice_data["query"]

    # ✅ Add to chat
    history.append({
        "role": "user",
        "content": f"🎤 {transcript}"
    })

    response = ""
    buffer = ""


    for token in copilot.stream(transcript):

        response += token
        buffer += token

        # ✅ Update UI
        if history[-1]["role"] != "assistant":
            history.append({
                "role": "assistant",
                "content": response
            })
        else:
            history[-1]["content"] = response

        # ✅ stream text
        yield history, get_debug_info(), render_workflow(), None

        # ✅ ✅ sentence detection
        sentences = re.split(r'(?<=[.!?])\s+', buffer)

        for sentence in sentences[:-1]:

            sentence = sentence.strip()

            if len(sentence) > 25:
                audio_file = text_to_speech(sentence)

                yield (
                    history,
                    get_debug_info(),
                    render_workflow(),
                    
                    audio_file
                )

        buffer = sentences[-1]

    # ✅ final remaining speech
    if buffer.strip():
        audio_file = text_to_speech(buffer.strip())

        yield (
            history,
            get_debug_info(),
            render_workflow(),
            audio_file
        )
    
# -----------------------------
# DEBUG PANEL
# -----------------------------
def get_debug_info():
    return {
        "context": copilot.get_context(),
        "history": copilot.get_history()[-3:]
    }


# -----------------------------
# WORKFLOW TRACKER
# -----------------------------
def get_workflow():
    ctx = copilot.get_context()

    return {
        "Inspection Completed": ctx["inspection_completed"],
        "Fault": ctx["fault"],
        "Severity": ctx["severity"],
        "Confidence": ctx["confidence"],
        "Repair Plan Available": ctx["repair_plan"] is not None
    }


# -----------------------------
# MACHINE DASHBOARD
# -----------------------------
def create_risk_plot(df):

    counts = df["risk"].value_counts()

    labels = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    values = [counts.get(x, 0) for x in labels]

    colors = ["#ff4d4f", "#fa8c16", "#fadb14", "#52c41a"]

    fig, ax = plt.subplots()

    bars = ax.bar(labels, values, color=colors)

    ax.set_title("Fleet Risk Distribution")
    ax.set_xlabel("Risk Level")
    ax.set_ylabel("Number of Machines")

    # ✅ ADD THIS → numbers on top
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f'{int(height)}',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )

    return fig
    
def style_risk(val):
    val = str(val).lower()

    if val == "critical":
        return """
        background-color: #ff4d4f;
        color: white;
        font-weight: bold;
        border: 2px solid black;
        """
    elif val == "high":
        return "background-color: #fa8c16; color: white; font-weight: bold;"
    elif val == "medium":
        return "background-color: #fadb14; color: black; font-weight: bold;"
    elif val == "low":
        return "background-color: #52c41a; color: white; font-weight: bold;"
    return ""

def create_summary(df):

    counts = df["risk"].value_counts().to_dict()

    return f"""
### 🚨 Fleet Risk Summary

🔴 **Critical:** {counts.get("CRITICAL", 0)}  
🟠 **High:** {counts.get("HIGH", 0)}  
🟡 **Medium:** {counts.get("MEDIUM", 0)}  
🟢 **Low:** {counts.get("LOW", 0)}
"""

def handle_csv_upload(file):

    global telemetry_df, predictions

    telemetry_df = pd.read_csv(file.name, sep=" ", header=None)

    results = predictive_agent(telemetry_df)
    predictions = results

    df = pd.DataFrame(results)

    priority = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    df["priority"] = df["risk"].map(priority)

    df = df.sort_values("priority")
    df.drop(columns=["priority"], inplace=True)

    styled_df = df.style.applymap(style_risk, subset=["risk"])

    # ✅ NEW: graph
    plot = create_risk_plot(df)

    return styled_df, plot

# def handle_csv_upload(file):

#     global telemetry_df, predictions

#     telemetry_df = pd.read_csv(file.name,sep=" ",header=None)

#     results = predictive_agent(telemetry_df)

#     predictions = results

#     # Convert to table
#     df = pd.DataFrame(results)
#     styled_df = df.style.applymap(style_risk, subset=["risk"])

#     return styled_df
    
def select_machine(unit):

    global selected_machine

    selected_machine = int(unit)

    # get selected machine data
    for r in predictions:
        if r["unit"] == selected_machine:

            # ✅ update copilot context
            copilot.context["machine_id"] = f"M{r['unit']}"
            copilot.context["predicted_rul"] = r["predicted_rul"]
            copilot.context["risk"] = r["risk"]

            return (
                r["predicted_rul"],
                r["risk"],
                r["top_sensors"],
                r["recommendation"]
            )

    return None, None, None, None


# -----------------------------
# UI
# -----------------------------

def get_workflow_progress():
    ctx = copilot.get_context()

    steps = [
        ("Inspection", ctx["inspection_completed"]),
        ("Fault Detection", ctx["fault"] is not None),
        ("Severity Analysis", ctx["severity"] is not None),
        ("Repair Plan", ctx["repair_plan"] is not None),
    ]

    progress = sum([1 for _, done in steps if done]) / len(steps)

    return steps, progress

def render_workflow():

    steps, progress = get_workflow_progress()

    md = "### 🔧 Repair Workflow Progress\n\n"

    # ✅ Progress bar
    percent = int(progress * 100)
    md += f"**Overall Progress: {percent}%**\n\n"

    md += f"[{'█' * (percent // 10)}{'░' * (10 - percent // 10)}]\n\n"

    # ✅ Step status
    for name, done in steps:
        status = "✅" if done else "⏳"
        md += f"{status} {name}\n\n"

    return md

def format_list(items):

    if not items:
        return "- None"

    return "\n".join([f"- {item}" for item in items])
    

def format_vision(result):

    if not result:
        return "No vision analysis available."

    return f"""
### 🔍 Vision Analysis

**Equipment:** {result.get("equipment", "Unknown")}  
**Component Type:** {result.get("component_type", "Unknown")}  

**Condition:** {result.get("condition", "Unknown")}  

**Fault Detected:** {"✅ Yes" if result.get("fault_detected") else "❌ No"}  
**Fault:** {result.get("fault") or "None Detected"}  
**Severity:** {result.get("severity") or "N/A"}  

**Confidence:** {result.get("confidence", 0):.2f}  

---

### 👁️ Visual Observations
{format_list(result.get("visual_observations"))}

---

### 📝 Image Summary
{result.get("image_summary", "No summary available.")}

"""


def check_machine_selected():

    if not copilot.context.get("machine_id"):
        return False
    
    return True
    
# # def run_vision(img):

# #     # ✅ No image case
# #     if img is None:
# #         return "", []

# #     # ✅ Upload image to copilot
# #     copilot.upload_image(img)

# #     # ✅ Run vision agent
# #     result = copilot._vision_tool()

# #     # ✅ Format UI output
# #     vision_md = format_vision(result)

# #     history = []

# #     # ✅ If fault detected → auto trigger repair
# #     if result.get("fault_detected"):

# #         response = ""

# #         for token in copilot.stream("How do I fix this issue?"):
# #             response += token

# #         history.append({
# #             "role": "assistant",
# #             "content": response
# #         })

# #     return vision_md, history

def run_vision(img):

    if img is None:
        return "⚠️ Please upload an image."

    copilot.upload_image(img)

    result = copilot._vision_tool()

    vision_md = format_vision(result)

    # ✅ DO NOT TOUCH CHAT HERE
    return vision_md

def trigger_repair_chat(history):

    if not copilot.context.get("fault_detected"):
        return history

    response = ""

    for token in copilot.stream("How do I fix this issue?"):
        response += token

    history = history or []
    history.append({
        "role": "assistant",
        "content": response
    })

    return history

def build_ui():

    with gr.Blocks(
        css="""
            .dataframe {
                max-height: 400px;
                overflow-y: auto;
            }
            
            .left-panel {
                position: sticky;
                top: 10px;
                height: 90vh;
                display: flex;                /* ✅ REQUIRED */
                flex-direction: column;
                gap: 10px;
            }
            
            .vision-scroll {
                flex: 1;                      /* ✅ takes remaining space */
                overflow-y: auto;             /* ✅ scrolls */
                border: 1px solid #ddd;
                padding: 10px;
                border-radius: 10px;
                background: white;
                min-height: 150px;
            }
            
            /* ✅ CHAT STYLE */
            .gr-chatbot {
                border-radius: 12px;
                background: #ffffff;
            }
            
            /* ✅ INPUT BAR (GOOGLE STYLE) */
            .input-row {
                position: relative;
            }
            
            /* Textbox padding for mic */
            textarea {
                padding-right: 50px !important;
                border-radius: 20px !important;
                font-size: 14px;
            }
            
            /* ✅ MIC INSIDE TEXTBOX */
            .gr-audio {
                position: absolute !important;
                right: 10px;
                top: 6px;
                width: 40px !important;
            }
            
            /* ✅ CLEAN BACKGROUND */
            .gradio-container {
                background-color: #f5f7fa;
            }
            .gr-chatbot .message {
                max-width: 70% !important;
                border-radius: 12px !important;
            }
"""
    ) as demo:

        gr.Markdown("# 🏭 Industrial Copilot")

        # ✅ FIX: add ()
        with gr.Tabs():

            # -----------------------------
            # TAB 1: PREDICTIVE
            # -----------------------------
            with gr.Tab("📊 Predictive Dashboard"):

                file_input = gr.File(label="Upload CSV")
                risk_plot = gr.Plot(label="Risk Distribution")
                output_table = gr.Dataframe(
                                    wrap=True,
                                    interactive=False
                                )
                unit_dropdown = gr.Dropdown(label="Select Machine")

                rul = gr.Number(label="RUL")
                risk = gr.Textbox(label="Risk")

                gr.Markdown("➡️ After selecting a machine, switch to the next tab")

                # ✅ Upload CSV → Predictions
                file_input.change(
                    handle_csv_upload,
                    inputs=file_input,
                    outputs=[output_table, risk_plot]
                )


                # ✅ Populate dropdown
                def update_units(df):
                    if df is not None:
                        return gr.update(choices=df["unit"].tolist())
                    return gr.update(choices=[])

                output_table.change(
                    update_units,
                    inputs=output_table,
                    outputs=unit_dropdown
                )

                # ✅ Select machine
                unit_dropdown.change(
                    select_machine,
                    inputs=unit_dropdown,
                    outputs=[rul, risk]
                )

            # -----------------------------
            # TAB 2: INSPECTION + CHAT
            # -----------------------------
            # -----------------------------
            with gr.Tab("🔍 Inspection & Copilot"):

                # gr.Markdown("## 🔧 Inspection Assistant")
            
                # ✅ ✅ THIS IS THE KEY FIX
                with gr.Row():
            
                    # ---------------- LEFT PANEL ----------------
                    with gr.Column(scale=2, elem_classes="left-panel"):
            
                        image_input = gr.Image(
                            label="🔧 Machine Image",
                            height=300
                        )
            
                        vision_output = gr.Markdown(
                            elem_classes="vision-scroll"
                        )
            
                        audio_auto = gr.Audio(
                            visible=False,
                            autoplay=True,
                            interactive=False
                        )
            
                    # ---------------- RIGHT PANEL ----------------
                    with gr.Column(scale=3):
            
                        chatbot = gr.Chatbot(height=450)
            
                        # # with gr.Row(elem_classes="input-row"):
            
                        msg = gr.Textbox(
                            placeholder="Ask Copilot...",
                            show_label=False,
                            scale=9
                        )
        
                        audio_input = gr.Audio(
                            type="filepath",
                            label="",
                            scale=1
                        )
            
                # ✅ BELOW FULL WIDTH
                workflow_output = gr.Markdown()
                debug_output = gr.JSON()
            
                
                # ✅ ONLY VISION
                image_input.change(
                    run_vision,
                    inputs=image_input,
                    outputs=vision_output
                )


                
                image_input.change(
                    trigger_repair_chat,
                    inputs=chatbot,
                    outputs=chatbot
                )

            
                msg.submit(
                    chat_fn,
                    inputs=[msg,  chatbot, image_input],
                    outputs=[
                        chatbot,
                        debug_output,
                        workflow_output,        
                        audio_auto
                    ]
                )

            
                audio_input.change(
                    voice_chat_fn,
                    inputs=[audio_input, chatbot, image_input],
                    outputs=[
                        chatbot,
                        debug_output,
                        workflow_output,
                        audio_auto
                    ]
                )

    return demo


# -----------------------------
# MAIN ENTRY
# -----------------------------
if __name__ == "__main__":

    init_copilot()

    demo = build_ui()

    demo.launch(share=True)