from transformers import pipeline

class AlertAgent:
    def __init__(self):
        self.llm = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=80
        )
    
    def evaluate(self, context_text):
        prompt = f"""
You are a security monitoring AI.

Event timeline:
{context_text}

Task:
1. Decide if the activity is suspicious.
2. If YES, respond in this format:
   ALERT: <one clear sentence>
3. If NO, respond exactly:
   No alert.
"""

        result = self.llm(prompt)[0]["generated_text"]
        return result.strip()

