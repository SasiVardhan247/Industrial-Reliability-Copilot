from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import re
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5"
)

VECTOR_DB_PATH = os.path.join(BASE_DIR, "../vector_store/maintenance_faiss")

# Load vector DB once
vectorstore = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

def parse_steps(plan_text):
    pattern = r"\n\s*(\d+)\.\s*(.*?)(?=\n\s*\d+\.|\Z)"
    matches = re.findall(pattern, plan_text, re.DOTALL)

    steps = {}
    for num, content in matches:
        steps[int(num)] = content.strip()

    return steps


def extract_step(question):
    question = question.lower()

    # Try explicit patterns first
    patterns = [
        r"step\s*(\d+)",
        r"in\s*step\s*(\d+)",
        r"at\s*step\s*(\d+)",
        r"step\s*(\d+)\w*",       # step 4th
        r"(\d+)\s*step"           # "4 step"
    ]

    for pattern in patterns:
        match = re.search(pattern, question)
        if match:
            return int(match.group(1))

    return None

def resolve_query(context, question):

    equipment = context.get("equipment")
    fault = context.get("fault")
    severity = context.get("severity")
    rul = context.get("predicted_rul")
    risk = context.get("risk")

    step_num = extract_step(question)
    repair_plan = context.get("repair_plan")

    steps = {}
    step_context = ""

    print("resolve_query",repair_plan)
    print("step_num",step_num)
    
    # ✅ Only parse if repair plan exists
    if repair_plan:
        steps = parse_steps(repair_plan)
    
        if step_num and step_num in steps:
            step_context = steps[step_num]   # ✅ precise step

    print("step_context",step_context,len(step_context))
    query = f"""
            Equipment: {equipment}
             
            Fault: {fault}
             
            Severity: {severity}
             
            Predicted RUL: {rul}
             
            Risk Level: {risk}

            {f"Relevant Step {step_num}:{step_context}" if len(step_context)>0 else ""}
            
            Technician Question:
             
            {question}
            """ 

    return query,step_context

def get_retriever():
    return vectorstore.as_retriever(
        search_kwargs={
            "k": 5,
            # Optional filter (works only if metadata exists)
            # "filter": {
            #     "equipment": equipment,
            #     "fault": fault
            # }
        }
    )
    
def retrieve_context(context, question):

    query, step_context = resolve_query(context, question)

    retriever = get_retriever()
    docs = retriever.invoke(query)

    return docs, step_context


def generate_answer(context, question, docs, client, MODEL_NAME, step_context=""):

    equipment = context.get("equipment")
    fault = context.get("fault")
    severity = context.get("severity")
    rul = context.get("predicted_rul")
    risk = context.get("risk")
    
    # ✅ Flatten nested lists if present
    flat_docs = []
    
    for d in docs:
        if isinstance(d, list):
            flat_docs.extend(d)
        else:
            flat_docs.append(d)
    
    MAX_CHARS = 3000  # ✅ adjust as needed

    doc_text = ""
    for d in flat_docs:
        content = d.page_content if hasattr(d, "page_content") else str(d)
    
        if len(doc_text) + len(content) > MAX_CHARS:
            break
    
        doc_text += content + "\n\n"

    prompt=""

    q = question.lower()

    is_tool_query = any(k in q for k in ["tool", "equipment", "required"])
    is_precaution_query = "precaution" in q

    if step_context:
        prompt = f"""
        You are an industrial maintenance expert.
        
        Machine Context:
        - Equipment: {equipment}
        - Fault: {fault}
        - Severity: {severity}
        - RUL: {rul}
        - Risk: {risk}
        
        Current Step:
        {step_context}
        
        Technician Question:
        {question}
        
        STRICT RULES:
        - Answer ONLY about this step
        - DO NOT generate full repair plan
        - DO NOT introduce new steps
        - Use documentation if relevant
        - Provide tools, precautions, clarification
        
        Documentation:
        {doc_text}
        
        Answer concisely.
        """
    elif is_tool_query:

        prompt = f"""
        You are an industrial maintenance expert.
        
        Machine Context:
        - Equipment: {equipment}
        - Fault: {fault}
        
        Documentation:
        {doc_text}
        
        Question:
        {question}
        
        STRICT RULES:
        - Provide ONLY required tools
        - DO NOT generate repair steps
        - DO NOT explain full workflow
        - List tools concisely
        """
    elif is_precaution_query:

        prompt = f"""
            You are an industrial maintenance expert.
            
            Machine Context:
            - Equipment: {equipment}
            - Fault: {fault}
            
            Documentation:
            {doc_text}
            
            Question:
            {question}
            
            STRICT RULES:
            - Provide ONLY required tools
            - DO NOT generate repair steps
            - DO NOT explain full workflow
            - Provide ONLY precautions
            - DO NOT generate full repair plan
            """

    else:
        prompt = f"""
    You are an industrial maintenance expert.
    
    Current Machine State:
    - Equipment: {equipment}
    - Fault: {fault}
    - Severity: {severity}
    - Remaining Useful Life: {rul}
    - Risk Level: {risk}
    
    Documentation:
    {doc_text}
    
    Technician Question:
    {question}
    
    Instructions:
    - Use provided documentation as primary evidence.
    - Use machine context:
      * Equipment
      * Fault
      * Severity
      * Predicted RUL
      * Risk Level
    - Understand that "this" refers to the detected fault.
    - Explain the issue.
    - Explain likely cause.
    - Provide step-by-step repair instructions.
    - Mention required safety precautions.
    - If severity is HIGH,highlight urgency.
    - If predicted RUL is below 20,recommend immediate maintenance.
    - Cite supporting document sources.
    - Be concise and technician friendly.
     
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024
    )

    return response.choices[0].message.content


def rag_agent(context, question, client, MODEL_NAME):

    docs, step_context = retrieve_context(context, question)

    answer = generate_answer(
        context,
        question,
        docs,
        client,
        MODEL_NAME,
        step_context=step_context
    )
    
    print("answer",answer)
    flat_docs = []

    for d in docs:
        if isinstance(d, list):
            flat_docs.extend(d)
        else:
            flat_docs.append(d)

    return {
        "answer": answer,
        "sources": [
            doc.metadata.get("source", "unknown")
            if hasattr(doc, "metadata") else "unknown"
            for doc in flat_docs
        ]
    }