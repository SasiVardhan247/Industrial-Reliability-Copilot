# agents/copilot_agent.py
import re
import json
from datetime import datetime

from utils.prompts import (
    router_prompt,
    rag_prompt,
    final_response_prompt
)


class TechnicianCopilot:

    def __init__(
        self,
        vision_agent,
        rag_agent,
        text_client,text_model,
        vision_client,vision_model
    ):
        # ✅ Inject LLM instead of importing globally
        # self.llm = llm
        # self.sampling_params = sampling_params
        self.text_client = text_client
        self.text_model = text_model

        self.vision_agent = vision_agent
        self.rag_agent = rag_agent

        self.current_image = None
        self.chat_history = []

        self.vision_client = vision_client
        self.vision_model = vision_model

        self.context = {
            "machine_id": None,
            "predicted_rul": None,
            "risk": None,

            "equipment": None,
            "fault": None,
            "fault_detected":False,
            "severity": None,
            "confidence": None,

            "repair_plan": None,
            "inspection_completed": False,
            "current_step": None,
            "created_at": str(datetime.now())
        }

    # -------------------------------
    # Image Upload
    # -------------------------------
    def upload_image(self, image_path):
        self.current_image = image_path
        return {"status": "success"}

    # -------------------------------
    # Router
    # -------------------------------

 
    def _llm_needs_rag(self, question):
        prompt = f"""
    You are a routing assistant for an industrial maintenance AI system.
    
    Task:
    Decide whether the question requires external technical knowledge 
    (from manuals, documentation, or knowledge base).
    
    Answer only:
    YES or NO
    
    Rules:
    - Answer NO if the question can be answered using:
      - machine context (fault, RUL, severity)
      - current repair plan
      - current step clarification
    - Answer YES if the question asks about:
      - materials
      - tools not already mentioned
      - methods or techniques (e.g., welding type)
      - alternatives or recommendations
      - technical procedures not in current context
    
    Question:
    {question}
    """
    
        response = self.text_client.chat.completions.create(
            model=self.text_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5
        )
    
        answer = response.choices[0].message.content.strip().lower()
    
        return answer.startswith("yes")

        
    # -------------------------------
    # Vision Tool
    # -------------------------------
    def _vision_tool(self):

        if self.current_image is None:
            return {"error": "No image uploaded"}
    
        result = self.vision_agent(self.current_image,self.vision_client,self.vision_model)
    
        # ✅ Update context
        self.context["equipment"] = result.get("equipment")
        self.context["fault"] = result.get("fault")
        self.context["severity"] = result.get("severity")
        self.context["confidence"] = result.get("confidence")
        self.context["symptoms"] = result.get("symptoms", [])
        self.context["fault_detected"] = (result.get("fault_detected",False))
        self.context["inspection_completed"] = True
    
        return result

    # -------------------------------
    # RAG Tool
    # -------------------------------

    # def _rag_followup(self, question):

    #     repair_plan = self.context.get("repair_plan", "")
    #     step_num = self.extract_step(question)
    
    #     step_context = ""
    
    #     # ✅ If step mentioned → extract only that step
    #     if repair_plan and step_num:
    
    #         steps = self.parse_steps(repair_plan)
    
    #         if step_num in steps:
    #             step_context = steps[step_num]
    
    #     # ✅ fallback (small context only)
    #     if not step_context and repair_plan:
    #         step_context = repair_plan[:800]
    
    #     enriched_query = f"""
    # Relevant Context:
    # {step_context}
    
    # Question:
    # {question}
    
    # IMPORTANT RULES:
    # - Answer ONLY the question
    # - DO NOT generate full plan
    # - If user asks for "repair instructions", return ONLY that section
    # """
    
    #     result = self.rag_agent(
    #         context=self.context,
    #         question=enriched_query,
    #         client=self.text_client,
    #         MODEL_NAME=self.text_model
    #     )
    
    #     answer = result["answer"]
    
    #     # ✅ ✅ FIX: extract only repair instructions
    #     if "repair instructions" in question.lower():
    #         answer = self.extract_repair_instructions(answer)
    
    #     return answer

    def _rag_followup(self, question):

        repair_plan = self.context.get("repair_plan", "")
        current_step = self.context.get("current_step")
    
        step_context = ""
    
        # ✅ ✅ ALWAYS USE CURRENT STEP CONTEXT FIRST
        if repair_plan and current_step:
            steps = self.parse_steps(repair_plan)
    
            if current_step in steps:
                step_context = steps[current_step]
    
        # ✅ fallback (small part of plan)
        if not step_context and repair_plan:
            step_context = repair_plan[:800]
    
        enriched_query = f"""
            You are assisting a technician.
            
            Current Step ({current_step}):
            {step_context}
            
            User Question:
            {question}
            
            STRICT RULES:
            - Answer ONLY for this step
            - Be concise (3–5 bullet points max)
            - Do NOT generate full report
            - Do NOT add sections like "Issue", "Cause", "Conclusion"
            - Focus only on actionable alternatives
            """
    
        result = self.rag_agent(
            context=self.context,
            question=enriched_query,
            client=self.text_client,
            MODEL_NAME=self.text_model
        )
    
        return result["answer"]

    def _rag_tool(self, question):

        result = self.rag_agent(
            context=self.context,
            question=question,
            client=self.text_client,
            MODEL_NAME=self.text_model
        )

        print("rag tool",self.context.get("repair_plan"))
        # ✅ Only initialize repair plan IF not already set
        if not self.context.get("repair_plan"):
    
            self.context["repair_plan"] = result["answer"]
    
            # ✅ FIX 1: detect actual first step
            steps = self.parse_steps(result["answer"])
    
            if steps:
                self.context["current_step"] = min(steps.keys())
            else:
                self.context["current_step"] = 1
    
            # ✅ ✅ FIX 2: RETURN ONLY FIRST STEP (THIS IS YOUR LINE ✅)
            # if steps and self.context["current_step"] in steps:
            #     result["answer"] = f"Step {self.context['current_step']}: {steps[self.context['current_step']]}"
    
        return result

    def _answer_from_context(self, question):

        q = question.lower().strip()
    
        def is_simple(keyword):
            return q == keyword or q == f"what is {keyword}"
    
        if is_simple("rul"):
            return f"The predicted RUL is {self.context['predicted_rul']} cycles."
    
        if is_simple("risk"):
            return f"Risk level is {self.context['risk']}."
    
        if is_simple("fault") and self.context["fault"]:
            return f"Detected fault: {self.context['fault']}"
    
        if is_simple("severity") and self.context["severity"]:
            return f"Fault severity is {self.context['severity']}"
    
        if is_simple("equipment") and self.context["equipment"]:
            return f"Equipment identified: {self.context['equipment']}"
    
        if re.search(r"repair\s*plan", q) and self.context["repair_plan"]:
            return self.context["repair_plan"]
    
        # ✅ CURRENT STEP
        if "what step" in q or "current step" in q:
        
            step = self.context.get("current_step")
            plan = self.context.get("repair_plan")
    
            if step and plan:
                steps = self.parse_steps(plan)
    
                if step in steps:
                    return f"You are in Step {step}: {steps[step]}"
    
            return "Step not initialized yet."
    
        # ✅ ✅ ADD THIS BLOCK (WHAT NEXT ✅)
        if "what next" in q or "next step" in q:
    
            return self._get_next_step()
    
        return None

    # -------------------------------
    # Final Response
    # -------------------------------
    MAX_HISTORY_CHARS = 2000

    def trim_history(history):
        trimmed = []
        total = 0
    
        for item in reversed(history):
            text = item["question"] + item["answer"]
    
            if total + len(text) > MAX_HISTORY_CHARS:
                break
    
            trimmed.insert(0, item)
            total += len(text)
    
        return trimmed
    
    def _generate_response(self, question):

        trimmed_history = self.chat_history[-2:]  
        prompt = final_response_prompt(
            self.context,
            trimmed_history,
            question
        )

        response = self.text_client.chat.completions.create(
                model=self.text_model,
                messages=[{"role":"user","content":prompt}],
                temperature=0.1,
                max_tokens=1024
            )

        answer = response.choices[0].message.content

        return answer

    def extract_step(self, question):
        match = re.search(r"step\s*(\d+)", question.lower())
        return int(match.group(1)) if match else None
    

    def parse_steps(self, plan_text):

        steps = {}
    
        # ✅ Pattern 1: 1. Step
        # pattern1 = r"\n?\s*(\d+)\.\s*(.*?)(?=\n\s*\d+\.|\Z)"
    
        # # ✅ Pattern 2: Step 1:
        # pattern2 = r"Step\s*(\d+)\s*:\s*(.*?)(?=Step\s*\d+\s*:|\Z)"
    
        pattern = r"(?:Step\s*)?(\d+)[\.\):\-]\s*(.*?)(?=(?:Step\s*)?\d+[\.\):\-]|\Z)"
        matches = re.findall(pattern, plan_text, re.DOTALL)
        # matches2 = re.findall(pattern2, plan_text, re.DOTALL)
    
        for num, content in matches:
            steps[int(num)] = content.strip()
    
        return steps

    
    
    def _is_step_query(self, question):
        q = question.lower()
    
        # ✅ Only true step queries (not navigation)
        STEP_PATTERNS = [
            "step",
            "current step",
            "this step",
            "perform step",
            "explain step",
            "how do i do"
        ]
         
        return any(p in q for p in STEP_PATTERNS)
 

    def _get_next_step(self):
        repair_plan = self.context.get("repair_plan")
        current_step = self.context.get("current_step")
    
        if not repair_plan or not current_step:
            return "Step tracking not initialized."
    
        steps = self.parse_steps(repair_plan)
        next_step = current_step + 1
    
        if next_step in steps:
            # ✅ update state
            self.context["current_step"] = next_step
            return f"Next Step {next_step}: {steps[next_step]}"
        else:
            return "✅ You have completed all steps."
    

    def _is_step_completion(self, question):
        q = question.lower().strip()
     
        completion_patterns = [
            "step completed",
            "completed step",
            "step done",
            "finished step",
            "i completed",
            "i finished"
        ]
     
        return any(p in q for p in completion_patterns)
 
        
    def _update_step_progress(self, question):

        if self._is_step_completion(question):
            return   # ✅ let completion handler manage it
    
        step_num = self.extract_step(question)
    
        if step_num and self.context.get("repair_plan"):
            self.context["current_step"] = step_num
        
    def _answer_step(self, question):

        repair_plan = self.context.get("repair_plan")
        step_num = self.extract_step(question)
    
        if not repair_plan:
            return "Repair plan not available."
    
        steps = self.parse_steps(repair_plan)
    
        # ✅ If no step mentioned → use current step
        if not step_num:
            step_num = self.context.get("current_step")
    
        if not step_num:
            return "No step specified or active."
    
        if step_num not in steps:
            return f"Step {step_num} not found in repair plan."
    
        step_text = steps[step_num]
    
        # ✅ Update current step ONLY here
        # self.context["current_step"] = step_num
    
        prompt = f"""
    You are assisting a technician.
    
    Step {step_num} details:
    {step_text}
    
    User Question:
    {question}
    
    STRICT RULES:
    - Answer ONLY using this step
    - Do NOT refer to other steps
    - Do NOT say "step not found"
    - Be clear and precise
    """
    
        res = self.text_client.chat.completions.create(
            model=self.text_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=300
        )
    
        return res.choices[0].message.content


    def _handle_navigation(self, question):

        q = question.lower()
        repair_plan = self.context.get("repair_plan")
        current_step = self.context.get("current_step")
    
        if not repair_plan:
            return None
    
        steps = self.parse_steps(repair_plan)
    
        # ✅ ✅ 1. ONLY treat as navigation if it's a command (NOT a question)
        if not any(q.startswith(x) for x in [
            "go to", "move to", "jump to", "switch to"
        ]):
            step_num = None
        else:
            step_num = self.extract_step(q)
    
        if step_num:
            if step_num in steps:
                self.context["current_step"] = step_num
                return f"Moved to Step {step_num}: {steps[step_num]}"
            else:
                return f"Step {step_num} does not exist."
    
        # ✅ NEXT
        if re.search(r"\b(next|what next|continue)\b", q):
            if not current_step:
                return "Step tracking not initialized."
    
            next_step = current_step + 1
    
            if next_step in steps:
                self.context["current_step"] = next_step
                return f"Next Step {next_step}: {steps[next_step]}"
            else:
                return "✅ You have completed all steps."
    
        # ✅ PREVIOUS
        if any(x in q for x in ["go back", "previous step", "step before"]):
            if current_step and current_step > 1:
                prev_step = current_step - 1
                self.context["current_step"] = prev_step
                return f"Going back to Step {prev_step}: {steps.get(prev_step, '')}"
            else:
                return "You are already at the first step."
    
        return None

    def extract_repair_instructions(self, text):
        patterns = [
            r"\*\*Repair Instructions.*?\*\*(.*?)(?=\*\*|\Z)",   # ✅ handles variations
            r"Repair Instructions.*?(?:\n|\r)(.*)",              # ✅ fallback (no bold)
        ]
    
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(1).strip()
    
        # ✅ FINAL fallback: return numbered steps only
        steps = re.findall(r"\d+\.\s+.*", text)
        if steps:
            return "\n".join(steps)
    
        return text
    
    def reset_repair_state(self):
        self.context["repair_plan"] = None
        self.context["current_step"] = None
 
    def stream(self, question):

        q = question.lower()
    
        # -------------------------------
        # ✅ 0. STEP COMPLETION
        # -------------------------------
        if self._is_step_completion(q):
    
            step_num = self.extract_step(q)
    
            if step_num:
                self.context["current_step"] = step_num
            elif self.context.get("current_step"):
                step_num = self.context["current_step"]
            else:
                full_text = "No active step found. Please specify step number."
    
                for ch in full_text:
                    yield ch
    
                self.chat_history.append({
                    "question": question,
                    "answer": full_text
                })
                return
    
            # ✅ move to next step
            # full_text = self._handle_navigation("next")
            self.context["completed_steps"].append(step_num)
 
            full_text = (
                f"Step {step_num} marked complete. "
                f"Ask 'next step' to continue."
            )
    
            for ch in full_text:
                yield ch
    
            self.chat_history.append({
                "question": question,
                "answer": full_text
            })
            return
    
    
        # -------------------------------
        # ✅ 1. START FIXING MODE
        # -------------------------------
        if any(x in q for x in ["start fixing", "let's start", "begin repair", "guide me"]):
    
            repair_plan = self.context.get("repair_plan")
    
            if not repair_plan:
                full_text = "No repair plan available."
            else:
                steps = self.parse_steps(repair_plan)
    
                if steps:
                    first_step = min(steps.keys())
                    self.context["current_step"] = first_step
    
                    full_text = f"Step {first_step}: {steps[first_step]}"
                else:
                    full_text = "No steps found in repair plan."
    
            for ch in full_text:
                yield ch
    
            self.chat_history.append({
                "question": question,
                "answer": full_text
            })
            return
    
    
        # -------------------------------
        # ✅ 2. ONLY REPAIR INSTRUCTIONS
        # -------------------------------
        if "repair instructions" in q and "only" in q:
    
            repair_plan = self.context.get("repair_plan", "")
            steps = self.parse_steps(repair_plan)
    
            if steps:
                full_text = "\n\n".join(
                    [f"{i}. {steps[i]}" for i in sorted(steps.keys())]
                )
            else:
                full_text = "No repair steps found."
    
            for ch in full_text:
                yield ch
    
            self.chat_history.append({
                "question": question,
                "answer": full_text
            })
            return
    
    
        # -------------------------------
        # ✅ 3. NAVIGATION
        # -------------------------------
        nav_ans = self._handle_navigation(question)
    
        if nav_ans:
            full_text = nav_ans
    
            for ch in full_text:
                yield ch
    
            self.chat_history.append({
                "question": question,
                "answer": full_text
            })
            return
    
    
        # -------------------------------
        # ✅ 4. CONTEXT ANSWERS
        # -------------------------------
        context_ans = self._answer_from_context(question)
 
        if context_ans:
            for ch in context_ans:
                yield ch
         
            self.chat_history.append({
                "question": question,
                "answer": context_ans
            })
            return
         
    
        if context_ans:
            full_text = context_ans
    
    
        # -------------------------------
        # ✅ 5. STEP-AWARE QUESTIONS ✅ FIXED
        # -------------------------------
        elif self._is_step_query(q):
    
            if not self._llm_needs_rag(question):
    
                # ✅ DO NOT MODIFY QUESTION
                # ✅ LET _answer_step HANDLE STEP EXTRACTION
    
                step_ans = self._answer_step(question)
    
                if step_ans:
                    full_text = step_ans
                else:
                    full_text = self._generate_response(question)
    
            else:
                full_text = self._rag_followup(question)
    
    
        # -------------------------------
        # ✅ 6. GENERAL KNOWLEDGE
        # -------------------------------
        elif self._llm_needs_rag(question):
    
            if not self.context.get("repair_plan"):
                data = self._rag_tool(question)
                full_text = data["answer"]
            else:
                full_text = self._rag_followup(question)
    
    
        # -------------------------------
        # ✅ 7. DEFAULT
        # -------------------------------
        else:
            full_text = self._generate_response(question)
    
    
        # -------------------------------
        # ✅ STREAM OUTPUT
        # -------------------------------
        for ch in full_text:
            yield ch
    
        self.chat_history.append({
            "question": question,
            "answer": full_text
        })

    
    # # -------------------------------
    # # Utilities
    # # -------------------------------
    def get_context(self):
        return self.context

    def get_history(self):
        return self.chat_history
