# utils/prompts.py

import json


def router_prompt(question: str) -> str:
    return f"""
You are a maintenance tool router.

Available Tools:

1. vision
Use when image inspection or visual diagnosis is required.

2. rag
Use when:
- repair procedure
- maintenance guide
- troubleshooting
- SOP
- root cause

3. direct
Use when no tool required.

Return ONLY JSON.

Examples:
{{"tool":"vision"}}
{{"tool":"rag"}}
{{"tool":"direct"}}

Instructions:

- Be practical.
- Be concise.
- Focus on maintenance.
- Explain clearly.
- Use available context.

Ensure the response is complete and structured with numbered steps.
ONLY return the answer. Do not repeat instructions


Question:
{question}
"""


def rag_prompt(context: dict, question: str) -> str:
    return f"""
Machine Context:

{json.dumps(context, indent=2)}

Question:

{question}
"""

def format_history(history):

    lines = []

    for h in history[-2:]:   # ✅ keep only last 2
        q = h["question"][:150]
        a = h["answer"][:200]

        lines.append(f"Q: {q}")
        lines.append(f"A: {a}")

    return "\n".join(lines)

def final_response_prompt(context, chat_history, question):
    return f"""
You are an Industrial Maintenance Copilot.

Machine Context:

Machine: {context.get("machine_id")}
Equipment: {context.get("equipment")}
Fault: {context.get("fault")}
Severity: {context.get("severity")}
RUL: {context.get("predicted_rul")}

Recent Context:

{format_history(chat_history)}

Technician Question:

{question}

Instructions:

- Be practical.
- Be concise.
- Focus on maintenance.
- Explain clearly.
- Use available context.
"""