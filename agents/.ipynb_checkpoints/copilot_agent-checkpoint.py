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
        machine_info,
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
            "machine_id": machine_info.get("machine_id"),
            "predicted_rul": machine_info.get("predicted_rul"),
            "risk": machine_info.get("risk"),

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

    # ✅ Knowledge-required questions
        # knowledge_patterns = [
        #     "what type", "which type",
        #     "what should i use",
        #     "which should i use",
        #     "material",
        #     "method",
        #     "process",
        #     "recommended",
        #     "best way"
        # ]

    # def _has_domain_intent(self, question):
        
    #     indicators = [
    #         "type", "which", "what kind",
    #         "should i use",
    #         "recommended",
    #         "best",
    #         "material",
    #         "method",
    #         "process"
    #     ]
    
    #     return any(i in question.lower() for i in indicators)

    # def _needs_rag(self, question):
    #     q = question.lower()
    
    #     # ✅ Step clarification → NO RAG
    #     if "step" in q and not any(k in q for k in ["alternative", "type", "which", "material"]):
    #         return False
    
    #     # ✅ Context-only
    #     simple = ["rul", "risk", "fault", "severity"]
    #     if any(q.strip() == s or q.startswith(f"what is {s}") for s in simple):
    #         return False
        
    #     if self._has_domain_intent(question):
    #         return True
    
    #     # ✅ fallback: unknown → use LLM first (safe)
    #     return False

 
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
    
    # def _rag_tool(self, question):

    #     # prompt = rag_prompt(self.context, question)

    #     docs = self.rag_agent(
    #                 context=self.context,
    #                 question=question,
    #                 client=self.text_client,
    #                 MODEL_NAME=self.text_model
    #             )
        
    #     # ✅ ONLY set repair plan if not already exists
    #     if not self.context.get("repair_plan"):
    
    #         self.context["repair_plan"] = docs["answer"]
    
    #         # ✅ initialize step only once
    #         self.context["current_step"] = 1

    #     return docs

    # def _rag_followup(self, question):

    #     repair_plan = self.context.get("repair_plan", "")
    
    #     enriched_query = f"""
    # Current Repair Plan:
    # {repair_plan}
    
    # User Question:
    # {question}
    
    # IMPORTANT:
    # - DO NOT generate full repair plan
    # - Answer only the specific question
    # """
    
    #     result = self.rag_agent(
    #         context=self.context,
    #         question=enriched_query,
    #         client=self.text_client,
    #         MODEL_NAME=self.text_model
    #     )
    
    #     return result["answer"]

    def _rag_followup(self, question):

        repair_plan = self.context.get("repair_plan", "")
        step_num = self.extract_step(question)
    
        step_context = ""
    
        # ✅ If step mentioned → extract only that step
        if repair_plan and step_num:
    
            steps = self.parse_steps(repair_plan)
    
            if step_num in steps:
                step_context = steps[step_num]
    
        # ✅ fallback (small context only)
        if not step_context and repair_plan:
            step_context = repair_plan[:800]
    
        enriched_query = f"""
    Relevant Context:
    {step_context}
    
    Question:
    {question}
    
    IMPORTANT RULES:
    - Answer ONLY the question
    - DO NOT generate full plan
    - If user asks for "repair instructions", return ONLY that section
    """
    
        result = self.rag_agent(
            context=self.context,
            question=enriched_query,
            client=self.text_client,
            MODEL_NAME=self.text_model
        )
    
        answer = result["answer"]
    
        # ✅ ✅ FIX: extract only repair instructions
        if "repair instructions" in question.lower():
            answer = self.extract_repair_instructions(answer)
    
        return answer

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
    
    
    # def parse_steps(self, plan_text):

    #     steps = {}
    
    #     # ✅ Match numbered steps robustly
    #     pattern = r"\n?\s*(\d+)\.\s*(.*?)(?=\n\s*\d+\.|\Z)"
    
    #     matches = re.findall(pattern, plan_text, re.DOTALL)
    
    #     for num, content in matches:
    #         steps[int(num)] = content.strip()
    
    #     return steps

    def parse_steps(self, plan_text):

        steps = {}
    
        # ✅ Pattern 1: 1. Step
        pattern1 = r"\n?\s*(\d+)\.\s*(.*?)(?=\n\s*\d+\.|\Z)"
    
        # ✅ Pattern 2: Step 1:
        pattern2 = r"Step\s*(\d+)\s*:\s*(.*?)(?=Step\s*\d+\s*:|\Z)"
    
        matches1 = re.findall(pattern1, plan_text, re.DOTALL)
        matches2 = re.findall(pattern2, plan_text, re.DOTALL)
    
        for num, content in matches1 + matches2:
            steps[int(num)] = content.strip()
    
        return steps

    
    
    def _is_step_query(self, question):
        q = question.lower()
    
        # ✅ Only true step queries (not navigation)
        return (
            "step" in q and
            not any(x in q for x in [
                "next", "previous", "go", "back",
                "repeat", "restart", "continue"
            ])
        )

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
        q = question.lower()
        return "completed" in q or "done" in q or "finished" in q
        
    def _update_step_progress(self, question):

        if self._is_step_completion(question):
            return   # ✅ let completion handler manage it
    
        step_num = self.extract_step(question)
    
        if step_num and self.context.get("repair_plan"):
            self.context["current_step"] = step_num
        
    def _answer_step(self, question):

        repair_plan = self.context.get("repair_plan")
        step_num = self.extract_step(question)
    
        if not repair_plan or not step_num:
            return None
    
        steps = self.parse_steps(repair_plan)
    
        if step_num not in steps:
            return f"Step {step_num} exists in plan but could not be parsed properly. Please check format."
    
        step_text = steps[step_num]
    
        # ✅ Update state
        self.context["current_step"] = step_num
    
        prompt = f"""
        Step {step_num}:
        {step_text}
        
        User Question:
        {question}
        
        STRICT RULES:
        - Answer ONLY using this step
        - DO NOT say "step not found"
        - DO NOT use external knowledge
        - Be precise and relevant
        """

    
        res = self.text_client.chat.completions.create(
            model=self.text_model,
            messages=[{"role":"user","content":prompt}],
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
            nav_ans = self._handle_navigation("next")
    
            full_text = nav_ans
    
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
        # ✅ 3. NAVIGATION (next, prev, go to step)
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
            full_text = context_ans
    
    
        # -------------------------------
        # ✅ 5. STEP-AWARE QUESTIONS
        # -------------------------------
        elif self._is_step_query(q):
    
            if not self._llm_needs_rag(question):
    
                step_num = self.context.get("current_step")
    
                if step_num:
                    question = f"In step {step_num}: {question}"
    
                step_ans = self._answer_step(question)
    
                if step_ans:
                    full_text = step_ans
                else:
                    full_text = self._generate_response(question)
    
            else:
                full_text = self._rag_followup(question)
    
    
        # -------------------------------
        # ✅ 6. GENERAL KNOWLEDGE (RAG)
        # -------------------------------
        elif self._llm_needs_rag(question):
            if not self.context.get("repair_plan"):
                data = self._rag_tool(question)
                full_text = data["answer"]
            else:
                full_text = self._rag_followup(question)
    
    
        # -------------------------------
        # ✅ 7. DEFAULT RESPONSE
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

    # def stream(self, question):

    #     q = question.lower()
    #     self._update_step_progress(question)
    #     # ✅ ✅ 0. STEP COMPLETION HANDLING (MUST BE FIRST ✅)
    #     # ✅ ✅ STEP COMPLETION HANDLING (IMPROVED ✅)
    #     if self._is_step_completion(q):
        
    #         step_num = self.extract_step(q)
        
    #         # ✅ Case 1: user specifies step
    #         if step_num:
    #             self.context["current_step"] = step_num
        
    #         # ✅ Case 2: user just says "done"
    #         elif self.context.get("current_step"):
    #             step_num = self.context["current_step"]
        
    #         else:
    #             full_text = "No active step found. Please specify step number."
        
    #             for ch in full_text:
    #                 yield ch
        
    #             self.chat_history.append({
    #                 "question": question,
    #                 "answer": full_text
    #             })
        
    #             return
        
    #         # ✅ Now safely go to next step
    #         full_text = self._get_next_step()
        
    #         for ch in full_text:
    #             yield ch
        
    #         self.chat_history.append({
    #             "question": question,
    #             "answer": full_text
    #         })
        
    #         return # ✅ VERY IMPORTANT — stop further processing
    
    
    #     # ✅ ✅ 1. Context answers
    #     context_ans = self._answer_from_context(question)
    #     if context_ans:
    #         full_text = context_ans
    
    #     # ✅ ✅ 2. First time → generate repair plan
    #     elif not self.context.get("repair_plan"):
    #         data = self._rag_tool(question)
    #         full_text = data["answer"]
    
    #     # ✅ ✅ 3. Step-based queries
    #     elif self._is_step_query(q):
    
    #         if not self._llm_needs_rag(question):
    #             step_ans = self._answer_step(question)
    
    #             if step_ans:
    #                 full_text = step_ans
    #             else:
    #                 full_text = self._generate_response(question)
    
    #         else:
    #             full_text = self._rag_followup(question)
    
    #     # ✅ ✅ 4. General knowledge queries
    #     elif self._llm_needs_rag(question):
    #         full_text = self._rag_followup(question)
    
    #     # ✅ ✅ 5. Default
    #     else:
    #         full_text = self._generate_response(question)
    
    #     # ✅ stream
    #     for ch in full_text:
    #         yield ch
    
    #     self.chat_history.append({
    #         "question": question,
    #         "answer": full_text
    #     })
    
    # # -------------------------------
    # # Utilities
    # # -------------------------------
    def get_context(self):
        return self.context

    def get_history(self):
        return self.chat_history
